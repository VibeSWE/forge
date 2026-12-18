//! `forge` as cargo's `RUSTC_WRAPPER`: every rustc invocation of a
//! `forge build` goes through [`run`].
//!
//! For each compilation it
//!
//! 1. picks the backend: Forge for target code (`-C panic=abort`, not a
//!    proc-macro), LLVM for what runs inside the compiler or needs unwinding
//!    (on macOS and glibc Linux hosts, unless `--no-host-macros` or
//!    `FORGE_HOST_MACROS=0`, Forge for proc-macros and the host libraries
//!    too: see "Host code" below);
//! 2. computes a key from everything that determines the output;
//! 3. on a hit, clones the outputs from the store into `--out-dir` and
//!    replays rustc's messages; on a miss, runs rustc and stores the result.
//!
//! ## The key
//!
//! Level 1 (`K1`), known before compiling: rustc version, backend (plugin
//! content hash) and whether this unit uses it, the working directory, every
//! argument (features and cfgs, opt flags, `-C metadata`, RUSTFLAGS, ...),
//! the environment cargo sets (`CARGO_PKG_*`, ...), the contents of the
//! build script's `OUT_DIR` and watched directories, and the identity of
//! every `--extern`.
//!
//! Level 2: the source files and `env!` variables rustc actually read. They
//! are only known after a compilation (from its dep-info), so each stored
//! unit keeps that list in its manifest, and a lookup re-hashes the files of
//! every manifest under `K1` until one matches. A crate is never identified
//! by its name or version: only by the bytes rustc read.
//!
//! ## Dependency identity
//!
//! Next to a Rust dependency artifact `F` the wrapper leaves a small id file holding
//! `K1` and `blake3(F)`. A dependent verifies the bytes before using
//! `H(K1, blake3(F))` as the id of its `--extern`. Since
//! `K1` contains the ids of the unit's own dependencies, an id covers the
//! whole dependency graph below it, object code included; that is what
//! makes caching a link step (a binary, a proc-macro) sound. An extern
//! without a valid id file (built by plain cargo, or modified since) is
//! hashed by content instead, and nothing linking against it is cached.
//!
//! What rustc printed is replayed as it was, so a unit that printed
//! diagnostics is stored under `K1` and the flags they were rendered with
//! (`--color`, `--diagnostic-width`; see [`rendered_key`]). Its id stays
//! `K1`'s: the width of a terminal does not change what dependents read.
//!
//! Paths inside the project's target directory are replaced by placeholders
//! in keys, dep-info and messages, so a unit built in one project is found
//! from another. An output that embeds the target directory's path is not
//! stored.
//!
//! ## Clippy
//!
//! Cargo runs `forge clippy-driver rustc <args>` for the crates of the
//! workspace ([`split_compiler`]). These units are stored like any other,
//! under a key that also holds the driver, the environment it reads and its
//! configuration files ([`clippy_key`]). Any other `RUSTC_WORKSPACE_WRAPPER`
//! is wrapped the same way, but is opaque: its units are not stored and its
//! probes are not cached.
//!
//! ## Workspace crates
//!
//! The front-end names the workspace root (`__FORGE_WORKSPACE_ROOT`, unless
//! `FORGE_RELOCATE_WORKSPACE=0`). In the key of a unit that can be stored,
//! the root becomes [`WORKSPACE_KEY`] in the working directory, the manifest
//! path and the source path, and rustc is told to remap the root to `.` when
//! run from the workspace root (or [`WORKSPACE_KEY`] from a subdirectory):
//! another checkout of the workspace (a git worktree) finds the unit, gets
//! dep-info and diagnostics with valid paths, and gets zero-config relative
//! debug paths. Three things keep a unit in its checkout:
//!
//! * an output that still holds the root's path is not stored;
//! * a crate that read `env!("CARGO_MANIFEST_DIR")` has the value in its
//!   manifest, which no other checkout matches;
//! * so does a crate that could load a proc-macro which looks for the
//!   package's directory itself ([`Invocation::loads_manifest_reader`]): the
//!   files it read are in no dep-info.
//!
//! ## Host code (`__FORGE_HOST_MACROS`, on by default)
//!
//! A proc-macro is code rustc loads and runs while it compiles another
//! crate, so a bad one does not fail where it was compiled. With the
//! option (the front-end's default on macOS and glibc Linux hosts; off
//! with `--no-host-macros` or `FORGE_HOST_MACROS=0`), Forge compiles the
//! proc-macros and the libraries of the host side
//! ([`Invocation::host_code`]), and the wrapper keeps, next to each
//! such artifact, a record of the unit and of what it links
//! ([`HostRecord`]). When rustc then fails on a crate that can load such a
//! proc-macro, three failures make one a suspect ([`note_host_failure`]):
//!
//! * rustc says it cannot load the proc-macro: that one;
//! * rustc crashes before macro expansion is over (no dep-info yet), and
//!   crashes again when the wrapper runs it a second time: the ones its
//!   backtrace names, or every Forge-compiled proc-macro it could load;
//! * the proc-macro does not link: that one.
//!
//! A suspect goes back to LLVM with every host library Forge compiled for
//! it (their LLVM-only markers, as for a crate the backend cannot
//! compile), and the front-end runs cargo again with another configuration
//! id: cargo holds those units for up to date, they did compile. The
//! second attempt decides. The crate that failed gets further with LLVM's
//! proc-macros: the fallback stays, and later builds say so. It fails the
//! same way: Forge was not to blame, the markers are removed, and rustc's
//! failure is the build's.
//!
//! A panic or an error of the proc-macro is its own behavior, and what
//! rustc says of it goes to the user as it is.
//!
//! Target code the backend itself fails on is still compiled with LLVM
//! within the same call ([`retries_inline`]), unless the failure is one a
//! proc-macro of Forge's may have caused: that one takes the two builds
//! above.

use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::ffi::{OsStr, OsString};
use std::fs;
use std::io::{self, BufRead, BufReader, Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use crate::explain;
use crate::hash::{self, Hasher};
use crate::store::{self, Manifest, Method, Output, Store};

#[cfg(not(any(
    all(windows, target_arch = "x86_64", any(target_env = "gnu", target_env = "msvc")),
    all(target_os = "linux", target_env = "gnu", any(target_arch = "aarch64", target_arch = "x86_64")),
    all(target_os = "macos", target_arch = "x86_64"),
)))]
pub const HOST_TARGET: &str = "aarch64-apple-darwin";
#[cfg(all(target_os = "macos", target_arch = "x86_64"))]
pub const HOST_TARGET: &str = "x86_64-apple-darwin";
#[cfg(all(target_os = "linux", target_env = "gnu", target_arch = "aarch64"))]
pub const HOST_TARGET: &str = "aarch64-unknown-linux-gnu";
#[cfg(all(target_os = "linux", target_env = "gnu", target_arch = "x86_64"))]
pub const HOST_TARGET: &str = "x86_64-unknown-linux-gnu";
#[cfg(all(windows, target_arch = "x86_64", target_env = "gnu"))]
pub const HOST_TARGET: &str = "x86_64-pc-windows-gnu";
#[cfg(all(windows, target_arch = "x86_64", target_env = "msvc"))]
pub const HOST_TARGET: &str = "x86_64-pc-windows-msvc";

/// Rust target names accepted by both the front-end and the per-crate wrapper.
pub const FORGE_TARGETS: &[&str] = &[
    "aarch64-apple-darwin", "x86_64-apple-darwin",
    "aarch64-unknown-linux-gnu", "x86_64-unknown-linux-gnu",
    "aarch64-unknown-linux-musl", "x86_64-unknown-linux-musl",
    "aarch64-linux-android",
    "aarch64-apple-ios", "aarch64-apple-ios-sim", "aarch64-apple-ios-macabi",
    "aarch64-apple-tvos", "aarch64-apple-tvos-sim",
    "aarch64-apple-watchos", "aarch64-apple-watchos-sim",
    "aarch64-apple-visionos", "aarch64-apple-visionos-sim",
    "wasm32-unknown-unknown", "wasm32-wasip1", "wasm32-wasip1-threads", "wasm32-wasip2",
];

/// Linux musl targets that ship self-contained CRT/libc/libunwind in rustup
/// and can be cross-linked directly with `rust-lld`.
pub const LINUX_MUSL_TARGETS: &[&str] = &[
    "aarch64-unknown-linux-musl",
    "x86_64-unknown-linux-musl",
];

/// Accepted with `FORGE_EXPERIMENTAL_WINDOWS=1` only.
pub const WINDOWS_GNU: &str = "x86_64-pc-windows-gnu";
pub const WINDOWS_MSVC: &str = "x86_64-pc-windows-msvc";
pub const WINDOWS_OPT_IN: &str = "enable the experimental x64 Windows backend with FORGE_EXPERIMENTAL_WINDOWS=1";

pub fn is_experimental_windows(target: &str) -> bool {
    matches!(target, WINDOWS_GNU | WINDOWS_MSVC)
}

pub(super) fn is_wasm32(target: &str) -> bool {
    target.starts_with("wasm32-")
}

/// Does a `-C panic=<value>` / profile `panic` strategy abort without unwinding?
pub(super) fn is_panic_abort(value: &str) -> bool {
    matches!(value, "abort" | "immediate-abort")
}

/// Does `target` default to `panic-strategy = "abort"` in `rustc`?
/// All four supported `wasm32-*` targets do, so Cargo omits `-C panic=abort`
/// on default builds and `rustc` only unwinds when `-C panic=unwind` is
/// passed explicitly.
pub(super) fn default_panic_abort(target: &str) -> bool {
    is_wasm32(target)
}

/// May Forge compile a unit for `target` that panics this way? wasm32
/// targets default to `panic = "abort"` in `rustc` and only unwind when
/// `-C panic=unwind` is passed explicitly; unwinding on wasm32 requires
/// WebAssembly exception handling (`wasm_eh`,
/// [`wasm_exception_handling`]), otherwise the unit goes to LLVM.
pub(super) fn allows_forge_unwind(target: &str, explicit_panic: Option<&str>, wasm_eh: bool) -> bool {
    let panic_abort = match explicit_panic {
        Some(value) => is_panic_abort(value),
        None => default_panic_abort(target),
    };
    panic_abort || !is_wasm32(target) || wasm_eh
}

/// Do the `-C target-cpu` and `-C target-feature` among `args` turn the
/// `exception-handling` feature on for wasm32? `-C target-cpu=bleeding-edge`
/// has it; the last `+exception-handling` or `-exception-handling` wins, as
/// with LLVM. Forge then compiles the unit's landing pads to `try_table`s.
pub(super) fn wasm_exception_handling<'a>(args: impl Iterator<Item = (&'a str, &'a str)>) -> bool {
    let mut cpu = "generic";
    let mut flag = None;
    for (key, value) in codegen_options(args) {
        match key.as_ref() {
            "target-cpu" => cpu = value.unwrap_or_default(),
            "target-feature" => {
                for feature in value.unwrap_or_default().split(',') {
                    match feature.trim() {
                        "+exception-handling" => flag = Some(true),
                        "-exception-handling" => flag = Some(false),
                        _ => {}
                    }
                }
            }
            _ => {}
        }
    }
    flag.unwrap_or(cpu == "bleeding-edge")
}

/// The WebAssembly 2.0 feature Forge's wasm32 code always uses that the
/// `-C target-cpu` and `-C target-feature` among `args` turn off, if any
/// (`forge::wasm_features`): `-C target-cpu=mvp`, `lime1` or a name LLVM
/// does not know (`native`), or a `-bulk-memory`, `-sign-ext`, ... that no
/// later `+` brings back. rustc takes the last
/// `-C target-cpu`, and the `-C target-feature` lists in order. Such a unit
/// asks for WebAssembly 1.0 (MVP) code, which only LLVM generates. The
/// wasm32 targets Forge compiles are `generic` with no features of their own.
pub(super) fn wasm1_feature<'a>(args: impl Iterator<Item = (&'a str, &'a str)>) -> Option<&'static str> {
    let mut cpu = "generic";
    let mut features = Vec::new();
    for (key, value) in codegen_options(args) {
        match key.as_ref() {
            "target-cpu" => cpu = value.unwrap_or_default(),
            "target-feature" => features.push(value.unwrap_or_default()),
            _ => {}
        }
    }
    forge::wasm_features::resolve(cpu, features).missing()
}

/// Hosts the Forge plugin runs on: rustc for that machine loads it.
/// macOS and glibc Linux (Arm64, x64) natively; x64 Windows behind
/// `FORGE_EXPERIMENTAL_WINDOWS=1`.
pub const NATIVE_HOSTS: &[&str] =
    &["aarch64-apple-darwin", "x86_64-apple-darwin", "aarch64-unknown-linux-gnu", "x86_64-unknown-linux-gnu"];

/// Can the plugin be loaded by a rustc whose host is `host`?
pub fn host_supported(host: &str) -> bool {
    NATIVE_HOSTS.contains(&host) || is_experimental_windows(host)
}

/// Can a build with these `FORGE_LTO` and `FORGE_LAZY_LIBS` have libraries
/// without native code ([`Invocation::deferred_side`])? Otherwise
/// `FORGE_LAZY_LIBS=0` changes nothing in what is compiled.
pub(crate) fn defers_native_code(lto: Option<&str>, lazy_libs: Option<&str>) -> bool {
    (lto == Some("auto") && lazy_libs != Some("0")) || (lto == Some("1") && lazy_libs == Some("1"))
}

pub fn is_linux_gnu_host(host: &str) -> bool {
    matches!(host, "aarch64-unknown-linux-gnu" | "x86_64-unknown-linux-gnu")
}

pub fn supported_target(target: &str) -> bool {
    FORGE_TARGETS.contains(&target)
        || (is_experimental_windows(target) && std::env::var("FORGE_EXPERIMENTAL_WINDOWS").as_deref() == Ok("1"))
}

/// What the `forge` front-end decided, passed through the environment.
#[derive(Clone)]
pub struct Ctx {
    pub store_root: PathBuf,
    pub no_store: bool,
    pub rustc_id: String,
    /// The Forge plugin, when this build uses it.
    pub backend: Option<String>,
    pub backend_id: String,
    /// The build unwinds on panic (cargo's default profile, tests,
    /// benches): units without `-C panic=abort` go through Forge too.
    /// When false, such units are host code of a `panic = "abort"` build
    /// (build scripts, proc-macro dependencies) and stay on LLVM.
    pub unwind: bool,
    pub cross: bool,
    /// Host triple reported by `rustc -vV` (defaults to [`HOST_TARGET`]).
    pub host: String,
    /// `__FORGE_HOST_MACROS` (the front-end's default where it can, see
    /// `front::host_macros`): proc-macros and host libraries go through
    /// Forge too (see the module doc).
    pub host_macros: bool,
    /// Value for `-Zthreads`, if the front-end wants the parallel frontend
    /// (on a stable toolchain, for the units Forge compiles only:
    /// [`Ctx::can_use_frontend_threads`]).
    pub threads: Option<String>,
    /// The same for a unit LLVM generates code for.
    pub llvm_threads: Option<String>,
    /// Adaptive policy governing which units drop to one front-end thread
    /// ([`one_frontend_thread`]): `Some(..)` when `FORGE_THREADS` is not set,
    /// `None` when the user fixed the thread count.
    pub adaptive_threads: Option<AdaptiveThreads>,
    pub session: Option<PathBuf>,
    /// The canonical workspace root, when its crates are shared between
    /// checkouts.
    pub workspace_root: Option<PathBuf>,
    /// The first build of a target directory: nothing to reuse from an
    /// incremental cache, so units are compiled without one and stored.
    pub cold: bool,
    /// True only when the front-end verified before Cargo started that every
    /// target profile directory for this invocation had absent or empty
    /// `.fingerprint/`, `deps/`, and `build/` directories (`__FORGE_FRESH_PROFILE`).
    ///
    /// Fail-closed: absent (raw wrapper calls, `cargo clean -p X`, incremental
    /// rebuilds, or unresolvable target/build dirs) forces fresh (`>= now`)
    /// output mtimes so downstream fingerprints are never left stale.
    pub fresh_profile: bool,
    /// Set `RUSTC_BOOTSTRAP=1` ONLY on the wrapped `rustc` invocation that
    /// passes `-Zcodegen-backend=...` (when compiling with a stable toolchain
    /// that matches a Forge plugin).
    pub rustc_bootstrap: bool,
    /// Active toolchain is a nightly / dev `rustc` (`__FORGE_RUSTC_NIGHTLY`),
    /// which accepts `-Zremap-cwd-prefix` without `RUSTC_BOOTSTRAP=1`.
    pub rustc_nightly: bool,
    /// Front-end allows `-Zremap-cwd-prefix` for portable workspace incremental
    /// sessions (unset when `RUSTC_BOOTSTRAP=-1` or in unit-test fixtures).
    pub allow_unstable_remap: bool,
    /// Toolchain sysroot (`__FORGE_SYSROOT`), used to locate rustup's bundled
    /// `gcc-ld/ld.lld` on native Linux GNU hosts.
    pub sysroot: Option<PathBuf>,
    /// Opt-out of rustup's bundled `rust-lld` default on native Linux GNU
    /// hosts (`FORGE_NO_LLD=1`).
    pub no_lld: NoLld,
    /// Active linker override forwarded from the front-end (`__FORGE_LINKER`).
    pub linker: ForgeLinker,
    /// `--no-llvm-fallback`: Forge compiles every unit it would (target code,
    /// and proc-macros / host libraries when `host_macros` is active), even
    /// one an earlier build gave to LLVM, and a unit it fails on fails the
    /// build instead of being given to LLVM (no marker is written). See
    /// [`refuses_llvm`].
    pub no_llvm_fallback: bool,
    /// `--explain-misses`: record what went into each unit's key, and say
    /// why each unit was compiled (see `explain.rs`).
    pub explain: bool,
}

/// How `FORGE_NO_LLD=1` controls Linux GNU linker selection in the wrapper.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum NoLld {
    #[default]
    Off,
    /// Skip Forge's bundled `rust-lld` injection.
    SkipForge,
    /// Skip Forge's injection and also pass `-Clinker-features=-lld` on
    /// `x86_64-unknown-linux-gnu` (Rust 1.90+, where `rustc` defaults to `lld`).
    DisableRustc,
}

/// User-requested linker mode from `FORGE_LINKER` or `[build] linker`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LinkerPreference {
    Auto,
    Wild,
    Mold,
    Lld,
    System,
}

impl LinkerPreference {
    pub fn parse(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "auto" => Some(Self::Auto),
            "wild" => Some(Self::Wild),
            "mold" => Some(Self::Mold),
            "lld" => Some(Self::Lld),
            "system" => Some(Self::System),
            _ => None,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Wild => "wild",
            Self::Mold => "mold",
            Self::Lld => "lld",
            Self::System => "system",
        }
    }
}

/// External Linux GNU linker resolved by the front-end into a shim directory.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ExternalLinkerKind {
    Wild,
    Mold,
}

impl ExternalLinkerKind {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Wild => "wild",
            Self::Mold => "mold",
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        match s {
            "wild" => Some(Self::Wild),
            "mold" => Some(Self::Mold),
            _ => None,
        }
    }
}

/// Active linker override passed from the front-end to the wrapper via `__FORGE_LINKER`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub enum ForgeLinker {
    /// Host default (Linux GNU: bundled `rust-lld`; Windows MSVC: `link.exe`; macOS: `ld-prime`).
    #[default]
    Default,
    /// Opt-in bundled `rust-lld` (`lld-link` on Windows MSVC; bundled `gcc-ld/ld.lld` on Linux GNU).
    Lld,
    /// Disable Forge's linker injection (same as `FORGE_NO_LLD=1`).
    System { disable_rustc_lld: bool },
    /// External Linux GNU linker (`wild` or `mold`) resolved into a shim directory containing `ld`.
    External {
        kind: ExternalLinkerKind,
        shim_dir: PathBuf,
        version: String,
        disable_rustc_lld: bool,
    },
}

const DISABLE_RUSTC_LLD_FLAG: &str = "disable-rustc-lld";

impl ForgeLinker {
    pub fn encode_env(&self) -> Option<String> {
        match self {
            Self::Default => None,
            Self::Lld => Some("lld".to_string()),
            Self::System { disable_rustc_lld: false } => Some("system".to_string()),
            Self::System { disable_rustc_lld: true } => Some(format!("system\t{DISABLE_RUSTC_LLD_FLAG}")),
            Self::External { kind, shim_dir, version, disable_rustc_lld } => {
                let dir = shim_dir.to_str()?;
                if *disable_rustc_lld {
                    Some(format!("{}\t{dir}\t{version}\t{DISABLE_RUSTC_LLD_FLAG}", kind.as_str()))
                } else {
                    Some(format!("{}\t{dir}\t{version}", kind.as_str()))
                }
            }
        }
    }

    pub fn parse_env(raw: &str) -> Option<Self> {
        let mut parts = raw.split('\t');
        let head = parts.next()?;
        match head {
            "lld" => (parts.next().is_none()).then_some(Self::Lld),
            "system" => match parts.next() {
                None => Some(Self::System { disable_rustc_lld: false }),
                Some(DISABLE_RUSTC_LLD_FLAG) if parts.next().is_none() => Some(Self::System { disable_rustc_lld: true }),
                _ => None,
            },
            kind_str => {
                let kind = ExternalLinkerKind::parse(kind_str)?;
                let shim_dir = parts.next().filter(|s| !s.is_empty())?;
                let version = parts.next().filter(|s| !s.is_empty())?;
                let disable_rustc_lld = match parts.next() {
                    None => false,
                    Some(DISABLE_RUSTC_LLD_FLAG) if parts.next().is_none() => true,
                    _ => return None,
                };
                Some(Self::External {
                    kind,
                    shim_dir: PathBuf::from(shim_dir),
                    version: version.to_owned(),
                    disable_rustc_lld,
                })
            }
        }
    }
}

/// Whether the caller explicitly disabled unstable `-Z` flags via
/// `RUSTC_BOOTSTRAP=-1` (which forces even a nightly `rustc` to act like
/// stable and reject `-Zcodegen-backend` / `-Zthreads`).
pub(crate) fn rustc_bootstrap_disabled() -> bool {
    std::env::var("RUSTC_BOOTSTRAP").as_deref() == Ok("-1")
}

fn parse_bool_opt_in(v: &str) -> bool {
    let v = v.trim();
    v == "1"
        || v.eq_ignore_ascii_case("true")
        || v.eq_ignore_ascii_case("yes")
        || v.eq_ignore_ascii_case("on")
}

/// Whether bounded solid-zstd workspace incremental session caching
/// (`v2/incr-packs/`) is enabled given `incr_max_size` and env lookup `var`.
///
/// - Explicit `FORGE_STORE_INCREMENTAL=1|true|yes|on`: enabled (even in CI),
///   unless `incr_max_size == 0`.
/// - Explicit `FORGE_STORE_INCREMENTAL=0|false|no|off` (or any non-truthy
///   value): disabled.
/// - Unset: enabled outside CI (`!power::ci_env`) when `incr_max_size > 0`;
///   disabled in CI so CI pays zero extra compression or storage overhead.
pub(crate) fn store_incremental_enabled_with(
    incr_max_size: u64,
    var: impl Fn(&str) -> Option<OsString>,
) -> bool {
    if incr_max_size == 0 {
        return false;
    }
    match var("FORGE_STORE_INCREMENTAL") {
        Some(v) => v.to_str().is_some_and(parse_bool_opt_in),
        None => !crate::power::ci_env(|name| var(name).and_then(|v| v.into_string().ok())),
    }
}

/// Decide `(incr_enabled, portable)` from `FORGE_STORE_INCREMENTAL`, whether
/// the unit uses the Forge backend, `incr_max_size`, and CI detection
/// (`power::ci_env`).
///
/// Outside CI with `incr_max_size > 0`, portable bounded zstd incremental
/// caching is ON by default for eligible workspace crates (gated by
/// `can_use_remap_cwd_prefix` so stable `--llvm` never sets
/// `RUSTC_BOOTSTRAP=1`). In CI, both warming and session caching stay OFF
/// unless explicitly opted in with `FORGE_STORE_INCREMENTAL=1|true|yes|on`.
fn resolve_incremental_warming(
    uses_forge: bool,
    incr_max_size: u64,
    var: impl Fn(&str) -> Option<OsString>,
) -> (bool, bool) {
    let setting = var("FORGE_STORE_INCREMENTAL");
    let portable = store_incremental_enabled_with(incr_max_size, &var);
    let in_ci = || crate::power::ci_env(|name| var(name).and_then(|v| v.into_string().ok()));
    // Outside CI, Forge dev builds still warm checkout-local incremental
    // sessions when `incr_max_size == 0` disables store pack caching (unless
    // `FORGE_STORE_INCREMENTAL` explicitly opted out).
    let incr_enabled = portable || (uses_forge && setting.is_none() && !in_ci());
    (incr_enabled, portable)
}

impl Ctx {
    /// Only allow `-Zremap-cwd-prefix` when `rustc` is nightly OR when Forge is
    /// already enabling `RUSTC_BOOTSTRAP=1` for its own codegen backend.
    /// Ordinary stable `--llvm` builds must never inject `RUSTC_BOOTSTRAP=1`.
    fn can_use_remap_cwd_prefix(&self, uses_forge: bool) -> bool {
        if rustc_bootstrap_disabled() || !self.allow_unstable_remap {
            return false;
        }
        self.rustc_nightly || (uses_forge && self.rustc_bootstrap)
    }

    /// May a unit get `-Zthreads`? On a nightly `rustc`, yes. On a stable
    /// one only where Forge sets `RUSTC_BOOTSTRAP=1` anyway: the units its
    /// backend compiles. LLVM's units and checks on stable never get it, and
    /// `RUSTC_BOOTSTRAP=-1` turns it off everywhere.
    fn can_use_frontend_threads(&self, uses_forge: bool) -> bool {
        !rustc_bootstrap_disabled() && (self.rustc_nightly || (uses_forge && self.rustc_bootstrap))
    }

    pub fn from_env() -> Option<Ctx> {
        let var = |k: &str| std::env::var(k).ok().filter(|v| !v.is_empty());
        let bootstrap_disabled = rustc_bootstrap_disabled();
        Some(Ctx {
            store_root: PathBuf::from(var("__FORGE_STORE")?),
            no_store: var("__FORGE_NO_STORE").is_some(),
            rustc_id: var("__FORGE_RUSTC_ID")?,
            backend: (!bootstrap_disabled).then(|| var("__FORGE_BACKEND")).flatten(),
            backend_id: if bootstrap_disabled { "llvm".into() } else { var("__FORGE_BACKEND_ID").unwrap_or_else(|| "llvm".into()) },
            unwind: var("__FORGE_UNWIND").is_some(),
            cross: var("__FORGE_CROSS").is_some(),
            host: var("__FORGE_HOST").unwrap_or_else(|| HOST_TARGET.to_string()),
            host_macros: var("__FORGE_HOST_MACROS").is_some(),
            threads: (!bootstrap_disabled).then(|| var("__FORGE_THREADS")).flatten(),
            llvm_threads: (!bootstrap_disabled).then(|| var("__FORGE_LLVM_THREADS")).flatten(),
            adaptive_threads: parse_adaptive_threads(var("__FORGE_ADAPTIVE_THREADS").as_deref()),
            session: var("__FORGE_SESSION").map(PathBuf::from),
            workspace_root: var("__FORGE_WORKSPACE_ROOT").map(PathBuf::from),
            cold: var("__FORGE_COLD_TARGET").is_some(),
            fresh_profile: var("__FORGE_FRESH_PROFILE").is_some(),
            rustc_bootstrap: !bootstrap_disabled && var("__FORGE_RUSTC_BOOTSTRAP").is_some(),
            rustc_nightly: var("__FORGE_RUSTC_NIGHTLY").is_some(),
            allow_unstable_remap: !bootstrap_disabled && var("__FORGE_ALLOW_UNSTABLE_REMAP").is_some(),
            sysroot: var("__FORGE_SYSROOT").map(PathBuf::from),
            explain: var("__FORGE_EXPLAIN").is_some(),
            no_lld: match var("__FORGE_NO_LLD").as_deref() {
                Some("disable-rustc") => NoLld::DisableRustc,
                Some(_) => NoLld::SkipForge,
                None if std::env::var_os("FORGE_NO_LLD").is_some_and(|v| !v.is_empty() && v != "0") => NoLld::SkipForge,
                None => NoLld::Off,
            },
            linker: match var("__FORGE_LINKER").as_deref().and_then(ForgeLinker::parse_env) {
                Some(linker) => linker,
                None => match var("FORGE_LINKER").as_deref().and_then(LinkerPreference::parse) {
                    Some(LinkerPreference::Lld) => ForgeLinker::Lld,
                    Some(LinkerPreference::System) => ForgeLinker::System { disable_rustc_lld: false },
                    _ => ForgeLinker::Default,
                },
            },
            no_llvm_fallback: var("__FORGE_NO_LLVM_FALLBACK").is_some(),
        })
    }
}

/// Which of the front-end's settings a unit's compilation depends on. The
/// wrapper records the matching configuration id (`front::compilation_config`)
/// in the unit's dep-info, and cargo compiles the unit again when that id
/// changes: a unit only depends on the settings of its own scope, so that a
/// change of the others leaves its fingerprint alone.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ConfigScope {
    /// Target code, and any unit of a build without the Forge backend:
    /// every setting.
    Target,
    /// The host code of a Forge build that LLVM compiles (proc-macros; the
    /// build scripts and host libraries of a cross or `panic = "abort"`
    /// build): what decides that it is host code, and what LLVM is told.
    /// Not the plugin, nor its settings.
    Host,
    /// A unit that only writes metadata (`cargo check`): what changes the
    /// paths rustc writes. No backend sees it.
    Check,
}

impl ConfigScope {
    pub(crate) const ALL: [ConfigScope; 3] = [ConfigScope::Target, ConfigScope::Host, ConfigScope::Check];

    /// The variable that holds this scope's configuration id.
    pub(crate) fn env(self) -> &'static str {
        match self {
            ConfigScope::Target => "__FORGE_CONFIG_ID",
            ConfigScope::Host => "__FORGE_HOST_CONFIG_ID",
            ConfigScope::Check => "__FORGE_CHECK_CONFIG_ID",
        }
    }

    /// Does this encoded dep-info of cargo's (a fingerprint's `dep-*` file)
    /// say that `forge` compiled the unit, under any scope?
    pub(crate) fn recorded_in(dep_info: &[u8]) -> bool {
        Self::ALL.iter().any(|scope| contains(dep_info, scope.env().as_bytes()))
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Extern<'a> {
    /// `name` or `opts:name`.
    pub spec: &'a str,
    pub path: Option<&'a str>,
}

/// One rustc compilation, as cargo asked for it.
#[derive(Debug, Clone)]
pub struct Invocation<'a> {
    pub crate_name: &'a str,
    pub crate_types: Vec<&'a str>,
    pub emit: Vec<&'a str>,
    pub out_dir: &'a Path,
    pub extra_filename: &'a str,
    pub externs: Vec<Extern<'a>>,
    /// `-L` directories other than `dependency=` ones: (kind, path).
    pub search_dirs: Vec<(&'a str, &'a str)>,
    /// The `-L dependency=` directories: where rustc finds the crates no
    /// `--extern` names (a proc-macro another crate re-exports).
    pub dep_dirs: Vec<&'a str>,
    pub target: Option<&'a str>,
    pub panic_abort: bool,
    /// The last explicit `-C panic=<value>` flag passed to `rustc`, if any.
    pub explicit_panic: Option<&'a str>,
    /// A `-C panic=abort` (cargo's, from the profile) came before the
    /// final `-C panic=unwind` (RUSTFLAGS come after cargo's flags): the
    /// unit is target code, even without `--target`.
    pub abort_overridden: bool,
    pub is_test: bool,
    /// Every argument that goes into the key verbatim, as (flag, value).
    pub hashed: Vec<(&'a str, &'a str)>,
    /// The flags that only change how diagnostics are printed.
    pub rendering: Vec<(&'a str, &'a str)>,
    /// Why this unit must not be stored, if so.
    pub uncacheable: Option<&'static str>,
    /// Memoized result of [`Invocation::loads_manifest_reader`].
    loads_manifest_reader: OnceLock<bool>,
    /// Memoized result of [`Invocation::loads_impure_macro`].
    loads_impure_macro: OnceLock<ImpureDep>,
}

/// Whether a compilation unit can load an impure proc-macro (directly or
/// transitively through a re-exporting library).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ImpureDep {
    Clean,
    /// Detected via a verified `--extern` sidecar or direct dylib inspection;
    /// propagates a `1` sidecar onto this unit's extern-able outputs.
    VerifiedImpure,
    /// Detected conservatively via `-L` fallback because an `--extern` lacked
    /// a Forge sidecar; bypasses the shared store for this unit without
    /// persisting a `1` sidecar onto unrelated non-dylib artifacts.
    FallbackImpure,
}

impl ImpureDep {
    fn is_impure(self) -> bool {
        self != ImpureDep::Clean
    }

    fn is_verified_impure(self) -> bool {
        self == ImpureDep::VerifiedImpure
    }
}

/// Matches a `-C` / `-Z` option name against a hyphenated canonical name,
/// accepting `_` in `actual` wherever `canonical_dash` has `-` (as rustc does).
pub(crate) fn same_flag_name(actual: &str, canonical_dash: &str) -> bool {
    actual.len() == canonical_dash.len()
        && actual.bytes().zip(canonical_dash.bytes()).all(|(a, b)| a == b || (a == b'_' && b == b'-'))
}

/// The long rustc options that take their value as the next argument, from
/// `rustc_optgroups` in rustc_session's `config.rs`. The regression test
/// `every_rustc_option_with_a_separate_value_is_read_as_its_option` holds the
/// same table, so an option missing here fails it. `--env-set` is not in the
/// pinned rustc's table but stays for versions that have it.
const LONG_WITH_VALUE: &[&str] = &[
    "--cfg", "--check-cfg", "--crate-name", "--crate-type", "--edition", "--emit", "--print", "--extern", "--sysroot",
    "--error-format", "--json", "--color", "--diagnostic-width", "--remap-path-prefix", "--remap-path-scope", "--cap-lints",
    "--codegen", "--out-dir", "--explain", "--target", "--jobs", "--jobs-frontend", "--jobs-backend", "--jobs-linker",
    "--allow", "--warn", "--deny", "--forbid", "--force-warn", "--env-set",
];

/// The short rustc options that take their value as the next argument
/// (`-j 2`); an attached value (`-j2`) is split off by the flag's own length.
const SHORT_WITH_VALUE: &[&str] = &["-C", "-Z", "-L", "-l", "-A", "-W", "-D", "-F", "-o", "-j"];

impl<'a> Invocation<'a> {
    /// `None` when `args` is not a compilation the wrapper understands
    /// (`rustc -vV`, `--print`, stdin input, ...): those run untouched.
    pub fn parse(args: impl IntoIterator<Item = &'a str>) -> Option<Self> {
        let mut args = args.into_iter();
        let mut inv = Invocation {
            crate_name: "",
            crate_types: Vec::new(),
            emit: Vec::new(),
            out_dir: Path::new(""),
            extra_filename: "",
            externs: Vec::new(),
            search_dirs: Vec::new(),
            dep_dirs: Vec::new(),
            target: None,
            panic_abort: false,
            explicit_panic: None,
            abort_overridden: false,
            is_test: false,
            hashed: Vec::with_capacity(args.size_hint().0),
            rendering: Vec::new(),
            uncacheable: None,
            loads_manifest_reader: OnceLock::new(),
            loads_impure_macro: OnceLock::new(),
        };
        let mut input = None;
        let mut incremental = false;
        // getopts: `--` ends the options, every argument after it is a free one.
        let mut positional_only = false;
        while let Some(a) = args.next() {
            if a.starts_with('@') || a == "-" {
                return None;
            }
            if positional_only || !a.starts_with('-') {
                if input.replace(a).is_some() {
                    return None;
                }
                inv.hashed.push(("input", a));
                continue;
            }
            if a == "--" {
                // Not an option and nothing rustc reads: it is not in the key.
                positional_only = true;
                continue;
            }
            let (flag, value) = if a.starts_with("--") {
                match a.split_once('=') {
                    Some(pair) => pair,
                    None if LONG_WITH_VALUE.contains(&a) => (a, args.next()?),
                    None => (a, ""),
                }
            } else {
                let (f, rest) = a.split_at_checked(2)?;
                if !rest.is_empty() {
                    (f, rest)
                } else if SHORT_WITH_VALUE.contains(&f) {
                    (f, args.next()?)
                } else {
                    (f, "")
                }
            };
            match flag {
                "--print" | "--explain" | "--version" | "-V" | "-h" | "--help" | "-o" => return None,
                "--crate-name" => inv.crate_name = value,
                "--crate-type" => inv.crate_types.extend(value.split(',')),
                "--emit" => {
                    if value.contains('=') {
                        return None;
                    }
                    inv.emit.extend(value.split(','));
                }
                "--target" => inv.target = Some(value),
                "--test" => inv.is_test = true,
                "--out-dir" => {
                    inv.out_dir = Path::new(value);
                    continue;
                }
                "--extern" => {
                    let (spec, path) = match value.split_once('=') {
                        Some((s, p)) => (s, Some(p)),
                        None => (value, None),
                    };
                    inv.externs.push(Extern { spec, path });
                    continue;
                }
                "-L" => {
                    let (kind, path) = match value.split_once('=') {
                        Some((k, p)) => (k, p),
                        None => ("all", value),
                    };
                    // The crates found through `dependency=` directories are
                    // covered by the ids of the `--extern`s (see module doc).
                    if kind != "dependency" {
                        inv.search_dirs.push((kind, path));
                    } else {
                        inv.dep_dirs.push(path);
                    }
                    continue;
                }
                "--diagnostic-width" | "--color" => {
                    inv.rendering.push((flag, value));
                    continue;
                }
                "-C" | "--codegen" => {
                    let (k, v) = value.split_once('=').unwrap_or((value, ""));
                    match k {
                        _ if same_flag_name(k, "extra-filename") => inv.extra_filename = v,
                        "panic" => {
                            let abort_before = inv.panic_abort || inv.abort_overridden;
                            inv.explicit_panic = Some(v);
                            inv.panic_abort = is_panic_abort(v);
                            inv.abort_overridden = abort_before && !inv.panic_abort;
                        }
                        "incremental" => {
                            // The incremental directory is per project.
                            incremental = true;
                            continue;
                        }
                        _ => {}
                    }
                }
                _ => {}
            }
            inv.hashed.push((flag, value));
        }
        input?;
        if inv.crate_name.is_empty() || inv.out_dir.as_os_str().is_empty() || !inv.out_dir.is_absolute() {
            return None;
        }
        // How incremental compilation splits the code makes the objects
        // depend on the previous builds. Metadata has no such part.
        if incremental && !inv.is_check() {
            inv.uncacheable = Some("incremental");
        }
        if !inv.emit.contains(&"dep-info") {
            inv.uncacheable = Some("no dep-info");
        }
        Some(inv)
    }

    /// Does this unit only check (`cargo check`, `cargo clippy`)? It writes
    /// metadata and messages, and generates no code.
    fn is_check(&self) -> bool {
        self.emit.contains(&"metadata") && self.emit.iter().all(|e| matches!(*e, "dep-info" | "metadata"))
    }

    /// Does this unit run the linker (so its output depends on the object
    /// code of every crate below it, not just their metadata)?
    pub fn is_link(&self) -> bool {
        let links = self.is_test || self.crate_types.is_empty() || self.crate_types.iter().any(|t| !matches!(*t, "lib" | "rlib"));
        links && self.emit.contains(&"link")
    }

    fn effective_target(&self) -> &str {
        self.target.unwrap_or(HOST_TARGET)
    }

    fn panic_allows_forge(&self) -> bool {
        let target = self.effective_target();
        let wasm_eh = is_wasm32(target) && wasm_exception_handling(self.hashed.iter().copied());
        allows_forge_unwind(target, self.explicit_panic, wasm_eh)
    }

    /// The feature that makes this wasm32 unit WebAssembly 1.0 (MVP) code,
    /// which is LLVM's ([`wasm1_feature`]). `None` for any other target.
    fn wasm1_feature(&self) -> Option<&'static str> {
        is_wasm32(self.effective_target()).then(|| wasm1_feature(self.hashed.iter().copied())).flatten()
    }

    /// Returns `true` when the effective `-C target-cpu` option is `native`.
    /// Such outputs depend on the host CPU model and must never be fetched from
    /// or uploaded to a shared remote S3 cache.
    pub fn is_target_cpu_native(&self) -> bool {
        let mut last: Option<&str> = None;
        for (key, value) in codegen_options(self.hashed.iter().copied()) {
            if key.as_ref() == "target-cpu" {
                last = value;
            }
        }
        last == Some("native")
    }

    /// Returns `true` when the effective `-C strip` option drops debuginfo
    /// (`debuginfo` or `symbols`), so Mach-O `N_OSO` debug map entries are
    /// stripped from linked outputs.
    fn strips_debuginfo(&self) -> bool {
        let mut last: Option<&str> = None;
        for (key, value) in codegen_options(self.hashed.iter().copied()) {
            if key.as_ref() == "strip" {
                last = value;
            }
        }
        matches!(last, Some("debuginfo" | "symbols"))
    }

    /// Does this unit panic as the build's target code does? Any unit of an
    /// unwinding build does; in a `panic = "abort"` build, a unit with
    /// cargo's `-C panic=abort`, even when a `-C panic=unwind` from RUSTFLAGS
    /// overrides it. The host code of that build has neither.
    fn target_panic(&self, ctx: &Ctx) -> bool {
        self.panic_abort || self.abort_overridden || ctx.unwind
    }

    /// Target code: not a proc-macro, built for `--target` in a cross
    /// build, and panicking as the build's target code does.
    fn target_code(&self, ctx: &Ctx) -> bool {
        !self.crate_types.contains(&"proc-macro") && (!ctx.cross || self.target.is_some()) && self.target_panic(ctx)
    }

    /// `--no-llvm-fallback`: why this unit of target code, which Forge would
    /// compile but for how it panics, the WebAssembly features it turns off
    /// or the backend its flags select, goes to another backend (completes
    /// "`crate` ..."). The front-end refuses a wasm32 build whose rustflags
    /// pass `-C panic=unwind` before cargo runs, unless its flags may turn
    /// `exception-handling` on; any remaining per-unit flags (`-C panic=unwind`,
    /// `-C target-cpu=mvp`, `-Zcodegen-backend`) are caught here.
    /// The standard library's crates that [`Invocation::uses_forge`] leaves
    /// to LLVM under `-Zbuild-std` are not refused: the prebuilt standard
    /// library a build without it links is LLVM's too.
    fn refused(&self, ctx: &Ctx) -> Option<String> {
        let covered = self.target_code(ctx) || (ctx.host_macros && self.host_code(ctx));
        if !(ctx.no_llvm_fallback && covered && self.target.is_none_or(supported_target) && self.emit.contains(&"link")) {
            return None;
        }
        let forge = ctx.backend.as_deref()?;
        // A wasm32 unit whose own link arguments ask for a
        // position-independent link is LLVM's ([`wasm_pic_link_arg`]).
        if let (None, Some(arg)) = (self.explicit_codegen_backend(), self.wasm_pic_link_arg()) {
            return Some(format!(
                "would be compiled with LLVM, as its link arguments ask for a position-independent link (`{arg}`) and Forge compiles wasm32 code only for a static link"
            ));
        }
        match self.explicit_codegen_backend() {
            Some(backend) if backend != forge => {
                Some(format!("would be compiled with the codegen backend its flags select (-Zcodegen-backend={backend})"))
            }
            // The user's own `-Zcodegen-backend=<Forge's plugin>`.
            Some(_) => None,
            // Only wasm32 code that unwinds without exception handling, or
            // that is not WebAssembly 2.0, is LLVM's.
            None if !self.panic_allows_forge() => Some(
                "would be compiled with LLVM, as it unwinds (-C panic=unwind) and Forge compiles wasm32 code that unwinds only with -Ctarget-feature=+exception-handling"
                    .into(),
            ),
            None => self.wasm1_feature().map(|feature| {
                format!(
                    "would be compiled with LLVM, as its flags turn `{feature}` off (-C target-cpu or -C target-feature) and Forge compiles wasm32 code only for WebAssembly 2.0"
                )
            }),
        }
    }

    fn has_explicit_linker(&self) -> bool {
        has_linker_or_flavor(self.hashed.iter().copied())
    }

    fn has_explicit_codegen_backend(&self) -> bool {
        self.explicit_codegen_backend().is_some()
    }

    /// The backend `-Zcodegen-backend` selects: rustc takes the last one.
    fn explicit_codegen_backend(&self) -> Option<&'a str> {
        self.hashed.iter().rev().find_map(|&(flag, value)| {
            let (name, backend) = value.split_once('=').unwrap_or((value, ""));
            (flag == "-Z" && same_flag_name(name, "codegen-backend")).then_some(backend)
        })
    }

    fn input_is_relative(&self) -> bool {
        self.hashed.iter().any(|&(flag, value)| flag == "input" && Path::new(value).is_relative())
    }

    fn has_explicit_lto(&self) -> bool {
        codegen_options(self.hashed.iter().copied()).any(|(key, val)| {
            key == "lto" && !matches!(val, Some("false" | "off" | "no" | "n"))
        })
    }

    /// True when the last `-C opt-level` requests release/size optimization
    /// (`2`, `3`, `s`, or `z`).
    fn is_optimized(&self) -> bool {
        let mut last: Option<&str> = None;
        for (key, value) in codegen_options(self.hashed.iter().copied()) {
            if key.as_ref() == "opt-level" {
                last = value;
            }
        }
        matches!(last, Some("2" | "3" | "s" | "z"))
    }

    /// The link argument that makes this wasm32 unit's link
    /// position-independent ([`wasm_pic_link_arg`]). `None` for any other
    /// target.
    fn wasm_pic_link_arg(&self) -> Option<&str> {
        is_wasm32(self.effective_target()).then(|| wasm_pic_link_arg(self.hashed.iter().copied())).flatten()
    }

    fn link_cache_blocker(&self, lib: Option<&OsStr>) -> Option<&'static str> {
        // The linker can use LIB to resolve both explicit inputs and
        // /DEFAULTLIB directives embedded in objects or archives.
        (self.effective_target() == WINDOWS_MSVC && self.is_link() && lib.is_some())
            .then_some("MSVC LIB search paths are not tracked")
    }

    /// Does this invocation pass flags that prevent Forge from remapping
    /// workspace paths across checkouts (so any stored entry is checkout-only)?
    fn blocks_workspace_relocation(&self) -> bool {
        self.hashed.iter().any(|(flag, value)| {
            let key = value.split_once('=').map_or(*value, |(k, _)| k);
            match *flag {
                "--remap-path-prefix" | "--remap-path-scope" => true,
                "-C" | "--codegen" => same_flag_name(key, "instrument-coverage"),
                "-Z" => same_flag_name(key, "remap-cwd-prefix"),
                _ => false,
            }
        })
    }

    /// Should a cold `dev` build strip Cargo's `-C incremental=<dir>` so this
    /// unit can populate and hit the shared store?
    ///
    /// Keep `-C incremental` when the unit cannot produce a cross-checkout
    /// store entry: links blocked from caching (e.g. MSVC with `LIB` set),
    /// units with flags that block workspace relocation, or units that load a
    /// manifest-reading proc-macro (`Unit::put` marks those checkout-only).
    ///
    /// Deliberate trade-off with checkout-scoped store reuse: in `dev` builds,
    /// keeping `-C incremental` for these checkout-only units gives up
    /// same-checkout `rm -rf target` store hits for them so that the cold build
    /// immediately warms `target/debug/incremental/` and eliminates the cold
    /// incremental rebuild spike on the first edit. `--release` builds are
    /// unaffected (Cargo does not pass `-C incremental`), and all shareable
    /// workspace crates still strip cold incremental and hit the store across
    /// both second checkouts and `rm -rf target`.
    fn strip_cold_incremental(&self, lib: Option<&OsStr>) -> bool {
        self.link_cache_blocker(lib).is_none()
            && !self.blocks_workspace_relocation()
            && !self.loads_manifest_reader()
    }

    /// Can a library of this unit's side of the build be without native
    /// code (the plugin's "libraries without native code": its object is a
    /// stub, and the crate that links compiles the module written next to
    /// the rlib)? Only under the automatic whole-program mode
    /// (`FORGE_LTO=auto`, where executables compile their dependencies'
    /// modules anyway) or profile-driven LTO (`FORGE_LTO=1` with
    /// `FORGE_LAZY_LIBS=1`), and `FORGE_LAZY_LIBS=0` turns it off.
    ///
    /// A unit LLVM links cannot make that code: proc-macros and build
    /// scripts are LLVM's, and link the libraries cargo shares between the
    /// host and the target sides. Where cargo gives each unit its own
    /// output directory ([`Invocation::per_unit_dirs`]), what such a unit
    /// links is known when it is compiled
    /// ([`Invocation::links_deferred`]) and the build goes back to whole
    /// libraries then; in the one-directory layout only the units no host
    /// code can link qualify: the ones compiled with `--target` or
    /// `-C panic=abort`.
    pub fn deferred_side(&self) -> bool {
        self.deferred_side_with(std::env::var("FORGE_LTO").ok().as_deref(), std::env::var("FORGE_LAZY_LIBS").ok().as_deref())
    }

    /// [`Invocation::deferred_side`], given `FORGE_LTO` and `FORGE_LAZY_LIBS`.
    fn deferred_side_with(&self, lto: Option<&str>, lazy_libs: Option<&str>) -> bool {
        (self.target.is_some() || self.panic_abort || self.per_unit_dirs()) && defers_native_code(lto, lazy_libs)
    }

    /// Cargo's layout with one output directory per unit
    /// (`<profile>/build/<package>/<hash>/out`): the `-L dependency=`
    /// directories and the `--extern` files of a unit are then exactly the
    /// crates it can link. (The older layout has one `deps` directory for
    /// every unit of a side.)
    pub fn per_unit_dirs(&self) -> bool {
        self.out_dir.file_name().is_some_and(|n| n == "out")
            && self.out_dir.parent().and_then(Path::parent).and_then(Path::parent).and_then(Path::file_name).is_some_and(|n| n == "build")
    }

    /// Does this unit link a library without native code? Check the archive
    /// itself so a missing sidecar also leads to a native rebuild. Used with
    /// [`Invocation::per_unit_dirs`].
    pub fn links_deferred(&self) -> bool {
        let dirs = self.dep_dirs.iter().map(Path::new).chain(self.externs.iter().filter_map(|e| Path::new(e.path?).parent()));
        let mut seen = HashSet::new();
        for dir in dirs.filter(|d| seen.insert(*d)) {
            let Ok(rd) = fs::read_dir(dir) else { continue };
            for e in rd.flatten() {
                if Path::new(&e.file_name()).extension().is_some_and(|x| x == "rlib") && forge::deferred_symbol(&e.path(), None).is_some() {
                    return true;
                }
            }
        }
        false
    }

    /// LLVM links this unit: must the libraries of the build keep their
    /// native code? `marked`: the plugin gave up on this unit (the other
    /// units LLVM links are host code).
    fn llvm_link_needs_whole_libraries(&self, marked: bool) -> bool {
        if !self.is_link() || !self.deferred_side() {
            return false;
        }
        if self.per_unit_dirs() { self.links_deferred() } else { marked }
    }

    /// A library Forge compiles without native code (see
    /// [`Invocation::deferred_side`]): a plain rlib, not a test, and not a
    /// package explicitly pinned eager (e.g. a host-optimized proc-macro dep).
    pub fn deferred_library(&self, uses_forge: bool) -> bool {
        self.plain_library(uses_forge) && self.deferred_side() && !self.is_eager_crate()
    }

    fn is_eager_crate(&self) -> bool {
        let Ok(list) = std::env::var("__FORGE_EAGER_CRATES") else { return false };
        let pkg = std::env::var("CARGO_PKG_NAME").ok();
        list.split(',').filter(|s| !s.is_empty()).any(|entry| {
            entry == self.crate_name
                || pkg.as_deref() == Some(entry)
                || entry.replace('-', "_") == self.crate_name
        })
    }

    fn plain_library(&self, uses_forge: bool) -> bool {
        uses_forge
            && !self.is_test
            && !self.crate_types.is_empty()
            && self.crate_types.iter().all(|t| matches!(*t, "lib" | "rlib"))
    }

    /// Target code goes through Forge ([`Invocation::target_code`]);
    /// proc-macros (dylibs loaded by rustc) stay on LLVM, and so does the
    /// host code of a `panic = "abort"` build (build scripts, proc-macro
    /// dependencies). With `__FORGE_HOST_MACROS`, [`Invocation::host_code`]
    /// goes through Forge.
    pub fn uses_forge(&self, ctx: &Ctx) -> bool {
        ctx.backend.is_some()
            // rustc lets a later `-Zcodegen-backend` replace an earlier one.
            // Respect the unit's existing choice instead of overriding it.
            && !self.has_explicit_codegen_backend()
            && self.panic_allows_forge()
            // WebAssembly 1.0 (MVP) code is LLVM's: Forge would ignore the
            // flags and emit WebAssembly 2.0 instructions.
            && self.wasm1_feature().is_none()
            && (self.target_code(ctx) || (ctx.host_macros && self.host_code(ctx)))
            // With `-Zbuild-std`: its build script enables the `f16` and
            // `f128` routines from the cfgs of rustc's default backend;
            // wasm32 does not have either type yet.
            && !(self.crate_name == "compiler_builtins" && self.target.is_some_and(|t| t.starts_with("wasm32")))
            // A position-independent wasm32 link (`-shared`, `--pie`,
            // `--experimental-pic`) takes position-independent objects,
            // and Forge's are for a static link: such a unit is LLVM's.
            && self.wasm_pic_link_arg().is_none()
            // The target `proc_macro` built by `-Zbuild-std=std` needs
            // scalar f16 for `Literal::f16_suffixed`.
            && !(self.crate_name == "proc_macro" && self.target.is_some_and(|t| {
                !t.starts_with("aarch64") && !t.starts_with("arm64")
                    && !matches!(t, "x86_64-unknown-linux-gnu" | "x86_64-unknown-linux-musl")
            }))
            && self.target.is_none_or(supported_target)
            && self.emit.contains(&"link")
    }

    /// The settings this unit's compilation depends on ([`ConfigScope`]).
    ///
    /// Host scope only in a build with the Forge backend, for a unit the
    /// build's own settings make host code that LLVM compiles: the same
    /// settings are in that scope's id, so a build that would give the unit
    /// to Forge has another id. Without the backend nothing tells host
    /// code from target code (`-C panic=abort` aside), and every unit that
    /// generates code keeps the whole configuration.
    pub(crate) fn config_scope(&self, ctx: &Ctx) -> ConfigScope {
        if self.is_check() {
            ConfigScope::Check
        } else if ctx.backend.is_some() && !self.target_code(ctx) && !(ctx.host_macros && self.host_code(ctx)) {
            ConfigScope::Host
        } else {
            ConfigScope::Target
        }
    }

    /// The host code `FORGE_HOST_MACROS` is about: a proc-macro, or a
    /// library of the host side of the build. Cargo compiles both for the
    /// machine that builds, without `--target`, and never with
    /// `-C panic=abort`; the libraries of an unwinding build for this
    /// machine are shared with the target side, and Forge's already. Not
    /// build scripts (executables: they stay on LLVM, and link the host
    /// libraries whoever compiled them), not the test harness of a
    /// proc-macro crate, not a host `dylib`.
    pub fn host_code(&self, ctx: &Ctx) -> bool {
        let proc_macro = self.crate_types.contains(&"proc-macro");
        let library = !self.crate_types.is_empty() && self.crate_types.iter().all(|t| matches!(*t, "lib" | "rlib"));
        let host_side = ctx.cross || !self.target_panic(ctx);
        self.target.is_none() && !self.is_test && (proc_macro || (library && host_side))
    }

    /// Any unit whose linked artifact a host proc-macro can load or link: a
    /// proc-macro itself, or a native unwinding library (including libraries
    /// shared with the target side of a native unwinding build, where
    /// [`Invocation::host_code`] is false).
    fn host_recordable(&self) -> bool {
        let proc_macro = self.crate_types.contains(&"proc-macro");
        let library = !self.crate_types.is_empty() && self.crate_types.iter().all(|t| matches!(*t, "lib" | "rlib"));
        self.target.is_none()
            && !self.is_test
            && self.emit.contains(&"link")
            && (proc_macro || (library && !self.panic_abort && !self.abort_overridden))
    }

    /// Can this unit load a proc-macro that looks for the package's
    /// directory when it runs (`std::env::var("CARGO_MANIFEST_DIR")`: the
    /// name is in its dylib)? It can then read files rustc knows nothing
    /// about, which may be different in another checkout.
    ///
    /// `-L dependency=` directories only resolve transitive dependencies of
    /// `--extern` crates (`rustc` never loads a direct `extern crate` solely
    /// from `-L dependency=`). To prevent unrelated proc-macros sitting in a
    /// shared `target/<profile>/deps` directory from poisoning every workspace
    /// crate:
    /// - Direct `--extern` libraries (`.rlib`/`.rmeta`) and dylibs
    ///   (`.so`/`.dylib`/`.dll`) are checked via their verified Forge
    ///   `.manifest-reader` sidecar, which combines both direct `CARGO_MANIFEST_`
    ///   references (for dylibs) and transitive dependencies whenever Forge
    ///   compiles or restores an extern-able artifact.
    /// - Only when an `--extern` artifact lacks a valid Forge sidecar (e.g.
    ///   built outside Forge — including a Rust `dylib` that might re-export a
    ///   manifest-reading proc-macro from `-L dependency=`), or a bare
    ///   `--extern` is not matched to a verified-clean dylib, or `-L all=` /
    ///   `-L crate=` search dirs are present, do we conservatively fall back to
    ///   scanning `-L` directories.
    fn loads_manifest_reader(&self) -> bool {
        *self.loads_manifest_reader.get_or_init(|| self.compute_loads_manifest_reader())
    }

    fn compute_loads_manifest_reader(&self) -> bool {
        let mut need_dep_dir_scan = false;
        for e in &self.externs {
            let Some(path) = e.path.map(Path::new) else {
                // Bare `--extern name` (no `=path`): sysroot crates such as
                // `proc_macro`, `std`, `core`, `alloc`, and `test` live in the
                // sysroot and never re-export user proc-macros.
                let crate_name = e.spec.rsplit(':').next().unwrap_or(e.spec).replace('-', "_");
                if matches!(crate_name.as_str(), "proc_macro" | "std" | "core" | "alloc" | "test") {
                    continue;
                }
                // Check matching dylibs in dep_dirs; if none matched or any
                // lacks a verified Forge sidecar, fall back conservatively.
                let mut matched_dylib = false;
                for dir in &self.dep_dirs {
                    if let Ok(rd) = fs::read_dir(dir) {
                        for entry in rd.flatten() {
                            let p = entry.path();
                            if is_dylib_path(&p) && dylib_matches_crate(&p, &crate_name) {
                                matched_dylib = true;
                                match cached_manifest_reader(&p) {
                                    Some(true) => return true,
                                    Some(false) => {}
                                    None => {
                                        if dylib_reads_manifest(&p) {
                                            return true;
                                        }
                                        need_dep_dir_scan = true;
                                    }
                                }
                            }
                        }
                    }
                }
                if !matched_dylib {
                    need_dep_dir_scan = true;
                }
                continue;
            };
            if is_dylib_path(path) {
                match cached_manifest_reader(path) {
                    Some(true) => return true,
                    Some(false) => {}
                    None => {
                        if dylib_reads_manifest(path) {
                            return true;
                        }
                        // Without a verified Forge sidecar, this could be a Rust
                        // `crate-type = ["dylib"]` crate re-exporting a
                        // manifest-reading proc-macro from `-L dependency=`.
                        need_dep_dir_scan = true;
                    }
                }
            } else {
                match cached_manifest_reader(path) {
                    Some(true) => return true,
                    Some(false) => {}
                    None => need_dep_dir_scan = true,
                }
            }
        }
        let mut fallback_dirs: Vec<&str> = self
            .search_dirs
            .iter()
            .filter(|(kind, _)| matches!(*kind, "all" | "crate"))
            .map(|(_, dir)| *dir)
            .collect();
        if need_dep_dir_scan {
            fallback_dirs.extend(self.dep_dirs.iter().copied());
        }
        if fallback_dirs.is_empty() {
            return false;
        }
        let own_stem = self.output_stem();
        let mut files = Vec::new();
        for dir in fallback_dirs {
            if let Ok(rd) = fs::read_dir(dir) {
                files.extend(
                    rd.flatten()
                        .map(|e| e.path())
                        .filter(|p| is_dylib_path(p) && !is_own_output_dylib(p, &own_stem)),
                );
            }
        }
        files.sort_unstable();
        files.dedup();
        files.iter().any(|p| dylib_reads_manifest(p))
    }

    /// Can this unit load an impure proc-macro (one that uses network/sockets
    /// or filesystem mutations), either directly or transitively through a
    /// re-exporting library?
    ///
    /// Uses the same verified sidecar propagation graph as
    /// [`Invocation::loads_manifest_reader`] so unrelated crates sharing a
    /// `deps/` directory keep hitting the shared store normally.
    fn loads_impure_macro(&self) -> ImpureDep {
        *self.loads_impure_macro.get_or_init(|| self.compute_loads_impure_macro())
    }

    fn compute_loads_impure_macro(&self) -> ImpureDep {
        let mut need_dep_dir_scan = false;
        for e in &self.externs {
            let Some(path) = e.path.map(Path::new) else {
                let crate_name = e.spec.rsplit(':').next().unwrap_or(e.spec).replace('-', "_");
                if matches!(crate_name.as_str(), "proc_macro" | "std" | "core" | "alloc" | "test") {
                    continue;
                }
                let mut matched_dylib = false;
                for dir in &self.dep_dirs {
                    if let Ok(rd) = fs::read_dir(dir) {
                        for entry in rd.flatten() {
                            let p = entry.path();
                            if is_dylib_path(&p) && dylib_matches_crate(&p, &crate_name) {
                                matched_dylib = true;
                                match cached_impure_macro(&p) {
                                    Some(true) => return ImpureDep::VerifiedImpure,
                                    Some(false) => {}
                                    None => match scan_dylib_cached(&p) {
                                        DylibScan::Impure => return ImpureDep::VerifiedImpure,
                                        DylibScan::Pure => {}
                                        DylibScan::Other => need_dep_dir_scan = true,
                                    },
                                }
                            }
                        }
                    }
                }
                if !matched_dylib {
                    need_dep_dir_scan = true;
                }
                continue;
            };
            if is_dylib_path(path) {
                match cached_impure_macro(path) {
                    Some(true) => return ImpureDep::VerifiedImpure,
                    Some(false) => {}
                    None => match scan_dylib_cached(path) {
                        DylibScan::Impure => return ImpureDep::VerifiedImpure,
                        // A `proc-macro` crate cannot re-export another proc-macro,
                        // so a verified pure proc-macro dylib needs no dep-dir scan.
                        DylibScan::Pure => {}
                        // Without a verified Forge sidecar, a non-proc-macro Rust
                        // `crate-type = ["dylib"]` crate could re-export an impure
                        // proc-macro from `-L dependency=`.
                        DylibScan::Other => need_dep_dir_scan = true,
                    },
                }
            } else {
                match cached_impure_macro(path) {
                    Some(true) => return ImpureDep::VerifiedImpure,
                    Some(false) => {}
                    None => need_dep_dir_scan = true,
                }
            }
        }
        let mut fallback_dirs: Vec<&str> = self
            .search_dirs
            .iter()
            .filter(|(kind, _)| matches!(*kind, "all" | "crate"))
            .map(|(_, dir)| *dir)
            .collect();
        if need_dep_dir_scan {
            fallback_dirs.extend(self.dep_dirs.iter().copied());
        }
        if fallback_dirs.is_empty() {
            return ImpureDep::Clean;
        }
        let own_stem = self.output_stem();
        let mut files = Vec::new();
        for dir in fallback_dirs {
            if let Ok(rd) = fs::read_dir(dir) {
                files.extend(
                    rd.flatten()
                        .map(|e| e.path())
                        .filter(|p| is_dylib_path(p) && !is_own_output_dylib(p, &own_stem)),
                );
            }
        }
        files.sort_unstable();
        files.dedup();
        if files.iter().any(|p| dylib_is_impure_cached(p)) {
            ImpureDep::FallbackImpure
        } else {
            ImpureDep::Clean
        }
    }

    /// Can a downstream crate pass this unit's outputs via `--extern`?
    /// Binaries, test harnesses, and build scripts cannot be `--extern`ed.
    fn can_be_extern(&self) -> bool {
        !self.is_test && self.crate_types.iter().any(|t| matches!(*t, "lib" | "rlib" | "proc-macro" | "dylib"))
    }

    /// Does this unit link something no crate is built on: a binary, test
    /// harness, example, benchmark, `cdylib` or `staticlib`? It is stored
    /// like any unit, marked so `forge store gc --max-size` evicts it before
    /// the libraries builds reuse ([`Manifest::final_link`]). Build scripts
    /// are not: every target directory compiles them again.
    fn links_final_artifact(&self) -> bool {
        self.is_link() && !self.can_be_extern() && !self.crate_name.starts_with("build_script_")
    }

    fn output_stem(&self) -> String {
        format!("{}{}", self.crate_name, self.extra_filename)
    }

    fn is_build_script(&self, has_cargo_bin_name: bool) -> bool {
        // Cargo always sets `CARGO_BIN_NAME` for user `[[bin]]` / `[[example]]`
        // targets and never for `build.rs` build scripts.
        !self.is_test
            && !has_cargo_bin_name
            && self.crate_types.as_slice() == ["bin"]
            && self.crate_name.starts_with("build_script_")
    }

    fn is_proc_macro(&self) -> bool {
        !self.is_test && self.crate_types.as_slice() == ["proc-macro"]
    }

    fn is_exec_hardlink_eligible_output_with_bin_name(&self, o: &Output, has_cargo_bin_name: bool) -> bool {
        if !o.exec || o.rel.contains('/') || o.rel.contains('\\') {
            return false;
        }
        if self.is_build_script(has_cargo_bin_name) {
            o.rel == self.output_stem() && Path::new(&o.rel).extension().is_none()
        } else if self.is_proc_macro() {
            Path::new(&o.rel)
                .extension()
                .and_then(|e| e.to_str())
                .is_some_and(|ext| ext.eq_ignore_ascii_case("so") || ext.eq_ignore_ascii_case("dylib"))
        } else {
            false
        }
    }

    /// Whether output `o` of this unit is eligible for read-only executable
    /// (`0555`) hardlinking on non-reflink filesystems.
    ///
    /// Only build-script executables (`build_script_*`, with `CARGO_BIN_NAME`
    /// unset) and proc-macro shared libraries (`.so`/`.dylib`) are eligible;
    /// final user binaries (even if named `build_script_*`), test binaries,
    /// examples, benches, and `cdylib`/`dylib` crates stay copied.
    fn is_exec_hardlink_eligible_output(&self, o: &Output) -> bool {
        self.is_exec_hardlink_eligible_output_with_bin_name(o, std::env::var_os("CARGO_BIN_NAME").is_some())
    }

    fn job_profile(&self) -> crate::scheduler::JobProfile {
        let tag = if self.is_check() {
            "check".to_string()
        } else {
            let opt = codegen_options(self.hashed.iter().copied())
                .filter_map(|(k, v)| (k.as_ref() == "opt-level").then_some(v.unwrap_or("0")))
                .last()
                .unwrap_or("0");
            if self.is_link() {
                format!("opt{opt}-link")
            } else {
                format!("opt{opt}")
            }
        };
        crate::scheduler::JobProfile::new(self.crate_name, &tag)
    }
}

/// What the workspace root is called in store keys (and as a fallback remap
/// target when rustc is invoked from a subdirectory below the workspace root).
const WORKSPACE_KEY: &str = "/forge-workspace";

/// What the workspace root is remapped to in rustc outputs when `cwd` is the
/// workspace root, so debuggers (LLDB, GDB, CodeLLDB, `dsymutil`) resolve
/// DWARF source paths directly from the checkout with zero configuration.
const WORKSPACE_REMAP_REL: &str = ".";

/// The root of the workspace a shareable unit belongs to.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Workspace {
    /// Its path without symbolic links, as rustc sees it in the working
    /// directory.
    pub real: String,
    /// As cargo spells it (`/var/...` for `/private/var/...` on macOS).
    pub spelled: String,
    /// `CARGO_MANIFEST_DIR` of the unit.
    pub manifest_dir: String,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum WorkspaceLeak {
    Hard,
    Checkout,
}

/// Strips the Windows extended-length verbatim prefix (`\\?\C:\...`) when the
/// stripped path resolves back to the same canonical target. Keeps `\\?\UNC\`
/// and long paths that require the verbatim prefix untouched.
fn strip_verbatim(path: &Path) -> &Path {
    #[cfg(windows)]
    if let Some(s) = path.to_str()
        && let Some(rest) = s.strip_prefix(r"\\?\")
        && !rest.starts_with(r"UNC\")
    {
        let stripped = Path::new(rest);
        if stripped.canonicalize().is_ok_and(|c| c == path) {
            return stripped;
        }
    }
    path
}

#[cfg(windows)]
fn win_utf16le(s: &str) -> Vec<u8> {
    s.encode_utf16().flat_map(u16::to_le_bytes).collect()
}

/// Every byte encoding of a workspace root that leak scanning checks.
/// Shared by `Workspace::contains_root` and precomputed per-compilation leak
/// scanners so overlap lengths and leak checks cannot diverge.
fn root_leak_needles(root: &str) -> Vec<Vec<u8>> {
    #[cfg(not(windows))]
    {
        vec![root.as_bytes().to_vec()]
    }
    #[cfg(windows)]
    {
        let mut needles = vec![root.as_bytes().to_vec()];
        if root.contains('\\') {
            let slash = root.replace('\\', "/");
            needles.push(root.replace('\\', r"\\").into_bytes());
            needles.push(win_utf16le(root));
            needles.push(win_utf16le(&slash));
            needles.push(slash.into_bytes());
        }
        needles
    }
}

struct WorkspaceLeakScanner {
    hard: Vec<Vec<u8>>,
    checkout: Vec<Vec<u8>>,
}

impl WorkspaceLeakScanner {
    fn classify(&self, data: &[u8]) -> Option<WorkspaceLeak> {
        if self.hard.iter().any(|n| contains(data, n)) {
            Some(WorkspaceLeak::Hard)
        } else if self.checkout.iter().any(|n| contains(data, n)) {
            Some(WorkspaceLeak::Checkout)
        } else {
            None
        }
    }

    fn max_len(&self) -> usize {
        self.hard.iter().chain(self.checkout.iter()).map(Vec::len).max().unwrap_or(0)
    }
}

const WORKSPACE_MARKERS: [&str; 3] = ["$FORGE{WORKSPACE}", "$FORGE{WORKSPACE_JSON}", "$FORGE{WORKSPACE_SLASH}"];
const WORKSPACE_REAL_MARKERS: [&str; 3] =
    ["$FORGE{WORKSPACE_REAL}", "$FORGE{WORKSPACE_REAL_JSON}", "$FORGE{WORKSPACE_REAL_SLASH}"];

impl Workspace {
    /// The workspace of the unit, if it can be shared between checkouts:
    /// the package and the working directory are below the root, and
    /// nobody else decides how paths are written.
    fn of(ctx: &Ctx, inv: &Invocation, cwd: &Path, manifest_dir: Option<&str>) -> Option<Workspace> {
        if inv.uncacheable.is_some() {
            return None;
        }
        Self::of_relocatable(ctx, inv, cwd, manifest_dir)
    }

    /// Like [`Workspace::of`], but also accepts warm incremental edits
    /// (`inv.uncacheable == Some("incremental")`) so `-Zremap-cwd-prefix` stays
    /// identical between cold store builds and subsequent local incremental edits.
    fn of_relocatable(ctx: &Ctx, inv: &Invocation, cwd: &Path, manifest_dir: Option<&str>) -> Option<Workspace> {
        let root = ctx.workspace_root.as_deref()?;
        if !matches!(inv.uncacheable, None | Some("incremental")) || root.parent().is_none() {
            return None;
        }
        // The user's (or cargo's) own mapping decides; a coverage report
        // looks for the sources where the binary says they are.
        if inv.blocks_workspace_relocation() {
            return None;
        }
        let manifest = Path::new(manifest_dir?);
        if !manifest.is_absolute() || !manifest.canonicalize().ok()?.starts_with(root) || !cwd.canonicalize().ok()?.starts_with(root) {
            return None;
        }
        let real_path = strip_verbatim(root);
        let spelled = manifest
            .ancestors()
            .find(|a| *a == real_path || *a == root)
            .or_else(|| manifest.ancestors().find(|a| a.canonicalize().is_ok_and(|c| c == root)))?;
        let workspace = Workspace {
            real: real_path.to_str()?.to_owned(),
            spelled: spelled.to_str()?.to_owned(),
            manifest_dir: manifest_dir?.to_owned(),
        };
        (template_safe_path(&workspace.real) && template_safe_path(&workspace.spelled)).then_some(workspace)
    }

    /// The spellings of the root, the ones that can hold another first.
    fn spellings(&self) -> impl Iterator<Item = (&str, [&'static str; 3])> {
        let spelled = (self.spelled != self.real).then_some((self.spelled.as_str(), WORKSPACE_MARKERS));
        let real = (self.real.as_str(), if spelled.is_some() { WORKSPACE_REAL_MARKERS } else { WORKSPACE_MARKERS });
        let (first, second) = match spelled {
            Some(s) if s.0.len() > real.0.len() => (s, Some(real)),
            _ => (real, spelled),
        };
        std::iter::once(first).chain(second)
    }

    /// `path` below the root, relative to it (empty, or with its leading
    /// separator). Matches only the exact root spellings covered by
    /// [`root_leak_needles`] and [`Paths::template_paths`].
    fn relative<'a>(&self, path: &'a str) -> Option<&'a str> {
        self.spellings().find_map(|(root, _)| {
            #[cfg(not(windows))]
            let rest = path.strip_prefix(root)?;
            #[cfg(windows)]
            let rest = path.strip_prefix(root).or_else(|| {
                if root.contains('\\') && path.len() >= root.len() {
                    let slash = root.replace('\\', "/");
                    return path.strip_prefix(&slash);
                }
                None
            })?;
            (rest.is_empty() || rest.starts_with(std::path::is_separator)).then_some(rest)
        })
    }

    fn contains_root(data: &[u8], root: &str) -> bool {
        root_leak_needles(root).iter().any(|n| contains(data, n))
    }

    /// Does this output or text still hold the path of the checkout?
    fn leaks_into(&self, data: &[u8]) -> bool {
        self.spellings().any(|(root, _)| Self::contains_root(data, root))
    }

    /// Precomputes leak needles once per compilation so streaming leak checks
    /// never reallocate UTF-16LE buffers per chunk.
    fn leak_scanner(&self) -> WorkspaceLeakScanner {
        if self.spelled != self.real {
            WorkspaceLeakScanner { hard: root_leak_needles(&self.real), checkout: root_leak_needles(&self.spelled) }
        } else {
            WorkspaceLeakScanner { hard: Vec::new(), checkout: root_leak_needles(&self.real) }
        }
    }

    /// Classifies a workspace path leak into an output, if any.
    #[cfg(test)]
    fn classify_leak(&self, data: &[u8]) -> Option<WorkspaceLeak> {
        self.leak_scanner().classify(data)
    }

    /// True when `cwd` canonicalizes to the workspace root (all Cargo builds).
    /// When false (a direct `rustc` invocation from a subdirectory), remapping
    /// the root to `.` would resolve relative paths against the wrong `cwd`,
    /// so callers fall back to [`WORKSPACE_KEY`].
    fn cwd_is_root(&self, cwd: &Path) -> bool {
        cwd.canonicalize().ok().is_some_and(|c| strip_verbatim(&c) == Path::new(&self.real))
    }

    fn remap_target(&self, cwd: &Path) -> &'static str {
        if self.cwd_is_root(cwd) {
            WORKSPACE_REMAP_REL
        } else {
            WORKSPACE_KEY
        }
    }

    fn remap_args(&self, cwd: &Path) -> impl Iterator<Item = String> {
        let target = self.remap_target(cwd);
        self.spellings().map(move |(root, _)| format!("--remap-path-prefix={root}={target}"))
    }

    /// `-Zremap-cwd-prefix=<remapped>` for `cwd` below the workspace root.
    /// Keeps `rustc`'s `dep_tracking_hash()` identical across worktrees so
    /// incremental sessions can be reused without embedding checkout paths.
    /// Returns `(flag, uses_rel_remap)` where `uses_rel_remap` is true when
    /// remapped to `.` (so `/forge-workspace` unmapping is not needed).
    fn remap_cwd_arg(&self, cwd: &Path) -> Option<(String, bool)> {
        let cwd_canon = cwd.canonicalize().ok()?;
        let rel = strip_verbatim(&cwd_canon).strip_prefix(&self.real).ok()?;
        if rel.as_os_str().is_empty() {
            Some((format!("-Zremap-cwd-prefix={WORKSPACE_REMAP_REL}"), true))
        } else {
            let rel_str = rel.to_str()?;
            #[cfg(windows)]
            let rel_str = rel_str.replace('\\', "/");
            Some((format!("-Zremap-cwd-prefix={WORKSPACE_KEY}/{rel_str}"), false))
        }
    }
}

/// The paths that differ from one project to the next, and their
/// placeholders.
pub struct Paths {
    pub target_dir: String,
    pub out_dir: String,
    /// The build script's `OUT_DIR`, and what it is remapped to in outputs.
    pub build_out: Option<(String, String)>,
    /// Set for a unit that can be shared between checkouts.
    pub workspace: Option<Workspace>,
    /// Spelled workspace root for unmapping `/forge-workspace` in diagnostics
    /// and dep-info when the `/forge-workspace` subdirectory fallback remap is
    /// active. `None` when workspace paths are remapped relative to `.`.
    pub unmap_workspace: Option<String>,
}

impl Paths {
    /// What rustc writes for a directory that is remapped for a unit of the
    /// workspace, and the directory. (The outputs of other packages are not
    /// in cargo's fingerprints, and their diagnostics are not shown.)
    fn remapped(&self) -> impl Iterator<Item = (&str, &str)> {
        let out = self.build_out.as_ref().map(|(real, remapped)| (remapped.as_str(), real.as_str()));
        let ws = self.unmap_workspace.as_deref().map(|spelled| (WORKSPACE_KEY, spelled));
        out.into_iter().chain(ws)
    }

    /// rustc's text with the real paths again: a message about a file only
    /// helps if the file is there, and cargo looks for the sources that
    /// dep-info lists.
    fn unmap<'a>(&self, text: &'a str) -> Cow<'a, str> {
        let json = text.trim_start().starts_with('{');
        self.remapped().fold(Cow::Borrowed(text), |text, (from, to)| {
            let to = if json && to.contains('\\') { Cow::Owned(to.replace('\\', r"\\")) } else { Cow::Borrowed(to) };
            replace_path_in(text, from, &to, Text::Message)
        })
    }

    fn unmap_depinfo(&self, text: &str) -> String {
        let dirs: Vec<_> = self.remapped().map(|(from, to)| (from, to.replace(' ', r"\ "))).collect();
        text.split_inclusive('\n').map(|line| {
            let dirs = if line.starts_with('#') { &[][..] } else { &dirs };
            dirs.iter().fold(Cow::Borrowed(line), |line, (from, to)| replace_path_in(line, from, to, Text::Inputs))
        }).collect()
    }

    /// A path of the workspace as it goes into the key.
    fn norm_workspace<'a>(&self, path: &'a str) -> Cow<'a, str> {
        match (self.norm(path), &self.workspace) {
            (Cow::Borrowed(path), Some(ws)) => match ws.relative(path) {
                Some(rest) => Cow::Owned(format!("{WORKSPACE_KEY}{rest}")),
                None => Cow::Borrowed(path),
            },
            (other, _) => other,
        }
    }

    fn norm<'a>(&self, s: &'a str) -> Cow<'a, str> {
        replace_if_present(s, &self.target_dir, "$TARGET")
    }

    fn norm_input<'a>(&self, path: &'a str) -> Cow<'a, str> {
        if let Some((real, remapped)) = &self.build_out {
            for prefix in [real, remapped] {
                if let Some(rest) = path.strip_prefix(prefix.as_str()) {
                    return Cow::Owned(format!("$OUT_DIR{rest}"));
                }
            }
        }
        match (self.norm(path), &self.workspace) {
            (Cow::Borrowed(path), Some(ws)) => match ws.relative(path) {
                Some(rest) => Cow::Owned(format!("$WORKSPACE{rest}")),
                None => Cow::Borrowed(path),
            },
            (other, _) => other,
        }
    }

    fn resolve_input<'a>(&self, stored: &'a str) -> Option<Cow<'a, Path>> {
        if let Some(rest) = stored.strip_prefix("$OUT_DIR") {
            return Some(Cow::Owned(PathBuf::from(format!("{}{rest}", self.build_out.as_ref()?.0))));
        }
        if let Some(rest) = stored.strip_prefix("$WORKSPACE") {
            return Some(Cow::Owned(PathBuf::from(format!("{}{rest}", self.workspace.as_ref()?.spelled))));
        }
        Some(match replace_if_present(stored, "$TARGET", &self.target_dir) {
            Cow::Borrowed(path) => Cow::Borrowed(Path::new(path)),
            Cow::Owned(path) => Cow::Owned(PathBuf::from(path)),
        })
    }

    /// Text with this project's paths replaced by placeholders, or `None`
    /// if the text cannot be made relocatable.
    fn to_template<'a>(&self, text: &'a str) -> Option<Cow<'a, str>> {
        if text.contains("$FORGE{") {
            return None;
        }
        Some(self.template_paths(text, false, Text::Message))
    }

    /// `None` if a placeholder has no value here.
    fn expand_template<'a>(&self, text: &'a str) -> Option<Cow<'a, str>> {
        Some(self.template_paths(text, true, Text::Message)).filter(|text| !text.contains("$FORGE{"))
    }

    /// rustc writes raw output paths and space-escaped input paths. Make the
    /// same distinction when restoring old manifests into a path with spaces.
    /// `None` if the text cannot be relocated, or names a place that does
    /// not exist here.
    fn depinfo_paths<'a>(&self, text: &'a str, expand: bool) -> Option<Cow<'a, str>> {
        if !expand && text.contains("$FORGE{") {
            return None;
        }
        let whole = |text: &str| !expand || !text.contains("$FORGE{");
        if !self.out_dir.contains(' ') && !self.build_out.as_ref().is_some_and(|b| b.0.contains(' ')) && self.workspace.is_none() {
            return Some(self.template_paths(text, expand, Text::Message)).filter(|text| whole(text));
        }
        let mut result = String::with_capacity(text.len());
        for line in text.split_inclusive('\n') {
            if line.starts_with('#') {
                result.push_str(&self.template_paths(line, expand, Text::Message));
            } else if let Some((output, inputs)) = line.split_once(": ") {
                // A literal ": " in an output name is ambiguous. Compiling
                // this unit normally is preferable to replaying a wrong rule.
                if inputs.contains(": ") {
                    return None;
                }
                result.push_str(&self.template_paths(output, expand, Text::Output));
                result.push_str(": ");
                result.push_str(&self.template_paths(inputs, expand, Text::Inputs));
            } else if line.trim_end_matches(['\r', '\n']).ends_with(':') {
                result.push_str(&self.template_paths(line, expand, Text::Inputs));
            } else {
                result.push_str(line);
            }
        }
        Some(Cow::Owned(result)).filter(|text| whole(text))
    }

    fn template_paths<'a>(&self, text: &'a str, expand: bool, kind: Text) -> Cow<'a, str> {
        let make_input = kind == Text::Inputs;
        let mut result = Cow::Borrowed(text);
        // Replace narrower directories before the target root. Windows paths
        // appear literally in dep-info and escaped in rustc's JSON messages.
        let mut apply = |real: &str, [raw, json, slash]: [&str; 3], bounded: bool| {
            let mut replace = |spelling: &str, marker: &str| {
                let spelling = if make_input { replace_if_present(spelling, " ", r"\ ") } else { Cow::Borrowed(spelling) };
                let replaced = if bounded && !expand {
                    replace_path(&result, spelling.as_ref(), marker, kind)
                } else if expand {
                    replace_if_present(&result, marker, spelling.as_ref())
                } else {
                    replace_if_present(&result, spelling.as_ref(), marker)
                };
                if let Cow::Owned(replaced) = replaced {
                    result = Cow::Owned(replaced);
                }
            };
            if cfg!(windows) && real.contains('\\') {
                if !bounded || expand || kind == Text::Message {
                    replace(&real.replace('\\', r"\\"), json);
                }
                replace(&real.replace('\\', "/"), slash);
            }
            replace(real, raw);
        };
        apply(&self.out_dir, ["$FORGE{OUT}", "$FORGE{OUT_JSON}", "$FORGE{OUT_SLASH}"], false);
        if let Some((real, _)) = &self.build_out {
            apply(real, ["$FORGE{BUILD_OUT}", "$FORGE{BUILD_OUT_JSON}", "$FORGE{BUILD_OUT_SLASH}"], false);
        }
        apply(&self.target_dir, ["$FORGE{TARGET}", "$FORGE{TARGET_JSON}", "$FORGE{TARGET_SLASH}"], false);
        // Last: the target directory is usually below the workspace.
        if let Some(ws) = &self.workspace {
            if expand {
                // The checkout that stored the text may have had two
                // spellings of the root where this one has one.
                for (root, markers) in [(&ws.spelled, WORKSPACE_MARKERS), (&ws.real, WORKSPACE_REAL_MARKERS)] {
                    apply(root, markers, true);
                }
            } else {
                for (root, markers) in ws.spellings() {
                    apply(root, markers, true);
                }
            }
        }
        result
    }
}

/// Where a path is written: what can be next to it depends on that.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Text {
    /// rustc's messages (JSON), and the comments of dep-info.
    Message,
    /// The output of a dep-info rule, as it is.
    Output,
    /// Dep-info's inputs: separated by spaces, their own spaces escaped.
    Inputs,
}

impl Text {
    /// Can a path start after `before`?
    fn starts_after(self, before: &str) -> bool {
        let Some(last) = before.chars().next_back() else { return true };
        match self {
            Text::Output => false,
            Text::Inputs => last.is_whitespace() && !before.ends_with(r"\ "),
            Text::Message => {
                let backslashes = |s: &str| s.len() - s.trim_end_matches('\\').len();
                // `\n`, and the end of a color (`\u001b[0m`).
                let escape = || {
                    let (line, color) = (before.trim_end_matches(['n', 'r', 't']), before.strip_suffix('m'));
                    (before.len() - line.len() == 1 && backslashes(line) % 2 == 1)
                        || color.is_some_and(|c| c.trim_end_matches(|c: char| c.is_ascii_digit() || c == ';').ends_with(r"\u001b["))
                };
                last.is_whitespace() || "\"'`([{<=:,;|>".contains(last) || escape()
            }
        }
    }

    /// Is a path complete, or at the end of a component, before `after`?
    fn ends_before(self, after: &str) -> bool {
        let Some(first) = after.chars().next() else { return true };
        if std::path::is_separator(first) && !(first == '\\' && self == Text::Inputs && after.starts_with(r"\ ")) {
            return true;
        }
        match self {
            Text::Output => false,
            Text::Inputs => first.is_whitespace() || (first == ':' && after[1..].chars().next().is_none_or(char::is_whitespace)),
            Text::Message => {
                matches!(first, '\n' | '\r' | '"' | '\'' | '`') || ["\\\"", r"\n", r"\r", r"\t", r"\u001b"].iter().any(|e| after.starts_with(e))
            }
        }
    }
}

/// [`replace_if_present`] for whole paths: not `/a/proj` in `/a/proj-2`,
/// `/a/proj~2` or `/b/a/proj`.
fn replace_path<'a>(text: &'a str, from: &str, to: &str, kind: Text) -> Cow<'a, str> {
    let mut out = String::new();
    let mut done = 0;
    for (at, _) in text.match_indices(from) {
        let end = at + from.len();
        if kind.starts_after(&text[..at]) && kind.ends_before(&text[end..]) {
            out.push_str(&text[done..at]);
            out.push_str(to);
            done = end;
        }
    }
    if done == 0 {
        return Cow::Borrowed(text);
    }
    out.push_str(&text[done..]);
    Cow::Owned(out)
}

fn replace_path_in<'a>(text: Cow<'a, str>, from: &str, to: &str, kind: Text) -> Cow<'a, str> {
    match replace_path(&text, from, to, kind) {
        Cow::Owned(replaced) => Cow::Owned(replaced),
        Cow::Borrowed(_) => text,
    }
}

fn replace_if_present<'a>(text: &'a str, from: &str, to: &str) -> Cow<'a, str> {
    if text.contains(from) { Cow::Owned(text.replace(from, to)) } else { Cow::Borrowed(text) }
}

/// Cargo marks the root of a target directory with `CACHEDIR.TAG`.
pub(crate) fn find_target_dir(out_dir: &Path) -> Option<PathBuf> {
    if let Some(tagged) = out_dir.ancestors().skip(1).take(8).find(|d| d.join("CACHEDIR.TAG").is_file()) {
        return Some(tagged.to_owned());
    }
    // Cargo only tags directories it creates. A target selected by an
    // argument or config file need not appear in the wrapper's environment.
    let cwd = std::env::current_dir().ok()?;
    let manifest = PathBuf::from(std::env::var_os("CARGO_MANIFEST_DIR")?);
    untagged_target(out_dir, &cwd, &manifest)
}

fn untagged_target(out: &Path, cwd: &Path, manifest: &Path) -> Option<PathBuf> {
    if !out.is_absolute() {
        return None;
    }
    // Both Cargo layouts put rustc outputs in profile/deps or under
    // profile/build. Identify the profile with Cargo's own bookkeeping:
    // split build-dirs only place `.cargo-build-lock` in the build profile.
    let profile = out.ancestors().take(6).find_map(|dir| {
        let name = dir.file_name()?;
        if name != "build" && name != "deps" {
            return None;
        }
        let profile = dir.parent()?;
        (profile.join(".cargo-build-lock").is_file()
            || (profile.join(".cargo-lock").is_file() && profile.join(".fingerprint").is_dir()))
            .then_some(profile)
    })?;
    let root = profile.parent()?;
    let canonical = root.canonicalize().ok()?;
    if canonical.parent().is_none()
        || cwd.canonicalize().ok()?.starts_with(&canonical)
        || manifest.canonicalize().ok()?.starts_with(&canonical)
    {
        return None;
    }
    // Rustc's arguments and dep-info use Cargo's original path spelling.
    Some(root.to_owned())
}

/// Is `s` safe to substitute textually in dep-info (which escapes spaces)
/// and JSON (which escapes quotes and backslashes)?
fn template_safe_path(s: &str) -> bool {
    !s.is_empty() && !s.contains(": ") && !s.chars().any(|c| (c.is_whitespace() && c != ' ') || c.is_control() || matches!(c, '"' | '$' | '#') || (c == '\\' && !cfg!(windows)))
}

/// Inputs to Apple's object writer and linker. Cargo can set them via [env]
/// after the Forge front-end starts.
pub(super) const APPLE_TOOL_ENV: &[&str] = &[
    "SDKROOT", "DEVELOPER_DIR", "MACOSX_DEPLOYMENT_TARGET", "IPHONEOS_DEPLOYMENT_TARGET",
    "TVOS_DEPLOYMENT_TARGET", "WATCHOS_DEPLOYMENT_TARGET", "XROS_DEPLOYMENT_TARGET",
];

/// Settings the front-end has already acted on before cargo runs the
/// wrapper. The plugin does not know them, and they are not in the key.
/// The rest only configure `forge` subcommands (watch, docker, self-update,
/// deps, audit, install) and never reach a compilation.
const FRONT_END_ONLY_ENV: &[&str] = &[
    "FORGE_RELOCATE_WORKSPACE", "FORGE_HOST_MACROS", "FORGE_NO_LLD", "FORGE_LINKER", "FORGE_NO_LLVM_FALLBACK", "FORGE_EXPLAIN_MISSES", "FORGE_OFFLINE",
    "FORGE_WATCH_POLL", "FORGE_DOCKER", "FORGE_REPO", "FORGE_INDEX_URL", "FORGE_ADVISORY_DB_URL", "FORGE_CARGO_INSTALL",
    "FORGE_STORE_INCR_MAX_SIZE", "__FORGE_FRESH_PROFILE",
];

/// The environment variables that go into the key: what cargo sets for the
/// crate, what the linker reads, and the Forge plugin's knobs.
pub(super) fn tracks_env(name: &str) -> bool {
    const EXACT: &[&str] = &[
        "CARGO_CRATE_NAME", "CARGO_BIN_NAME", "CARGO_MANIFEST_DIR", "CARGO_MANIFEST_PATH", "CARGO_MANIFEST_LINKS",
        "CARGO_PRIMARY_PACKAGE", "OUT_DIR", "RUSTC_BOOTSTRAP", "SOURCE_DATE_EPOCH", "ZERO_AR_DATE",
    ];
    const PREFIX: &[&str] = &["CARGO_PKG_", "CARGO_CFG_", "CARGO_FEATURE_", "CARGO_BIN_EXE_", "FORGE_"];
    // The front-end's own settings (FORGE_THREADS reaches the key as the
    // flag it becomes), and how many threads the plugin uses (what it
    // compiles does not depend on it).
    const NOT: &[&str] =
        &["FORGE_STORE", "FORGE_STORE_NO_CLONE", "FORGE_STORE_LINK_MODE", "FORGE_STORE_INCREMENTAL", "FORGE_STORE_INCR_MAX_SIZE", "FORGE_HOME", "FORGE_BACKEND", "FORGE_CARGO", "FORGE_RUSTC", "FORGE_THREADS", "FORGE_VERBOSE", "FORGE_KEY_TRACE", "FORGE_NO_PROBE_CACHE", "FORGE_NATIVE_CACHE", "FORGE_HOST_MACROS",
          "FORGE_POWER", "FORGE_JOBS", "FORGE_SCHEDULER", "FORGE_SCHEDULER_MEM", "FORGE_MAX_MEMORY", "FORGE_SINGLE_FLIGHT", "FORGE_CODEGEN_THREADS", "FORGE_RELOCATE_WORKSPACE", "FORGE_NO_LLD", "FORGE_LINKER",
          "FORGE_NO_LLVM_FALLBACK", "FORGE_STORE_VERIFY", "FORGE_ALLOW_UNTRUSTED_BACKEND",
          // Where `forge timings` collects events: what is built does not depend on it.
          crate::timings::ENV,
          // The plugin's wall times, and nothing else: no output depends on
          // it, and its lines never reach the unit's stderr (`forge_ir::time`).
          // With it in the key, turning it on to see why a rebuild is slow
          // compiled everything again (#1347).
          forge::ir::time::ENV];
    if crate::s3::is_s3_env(name) {
        return false;
    }
    (EXACT.contains(&name) || APPLE_TOOL_ENV.contains(&name) || PREFIX.iter().any(|p| name.starts_with(p)))
        && !NOT.contains(&name)
        && !FRONT_END_ONLY_ENV.contains(&name)
}

/// The environment variables in a unit's key: the tracked ones
/// ([`tracks_env`]) but `FORGE_LAZY_LIBS`. The plugin reads it only for a
/// library the wrapper defers the native code of (`__FORGE_LAZY_LIB`), and
/// the key says that one is (`forge:deferred-native-code`); every other
/// unit is the same whatever its value. So a build that keeps the
/// libraries' native code (`FORGE_LAZY_LIBS=0`: one that publishes an rlib,
/// such as `forge build -p <library>`) shares the units it changes nothing
/// for, its proc-macros first, with one that does not. The variable stays
/// in the target code's configuration id (`front::compilation_config`):
/// cargo must compile again a library whose native code an earlier build
/// deferred.
pub(super) fn keys_env(name: &str) -> bool {
    tracks_env(name) && name != "FORGE_LAZY_LIBS"
}

/// The part of the environment `vars` a unit's key hashes ([`keys_env`]).
fn key_env(vars: impl Iterator<Item = (OsString, OsString)>) -> BTreeMap<String, String> {
    vars.filter_map(|(k, v)| {
        let k = k.into_string().ok().filter(|k| keys_env(k))?;
        Some((k, v.into_string().ok()?))
    }).collect()
}

fn file_sha(path: &Path) -> Option<String> {
    let mut hasher = blake3::Hasher::new();
    hasher.update_reader(fs::File::open(path).ok()?).ok()?;
    Some(hasher.finalize().to_hex().to_string())
}

/// One entry below a hashed directory: a link's spelling, or a file.
enum TreeEntry {
    File(PathBuf, Option<store::FileIdentity>),
    Link(String),
}

/// Every file and link below `dir`, in the order they are hashed. `None` for
/// a tree that cannot be identified (a cycle, a socket, an unreadable entry).
fn tree_entries(dir: &Path, need_identity: bool) -> Option<Vec<(String, TreeEntry)>> {
    fn walk(
        dir: PathBuf,
        rel: &str,
        need_identity: bool,
        parents: &mut Vec<PathBuf>,
        out: &mut Vec<(String, TreeEntry)>,
    ) -> Option<()> {
        if parents.contains(&dir) {
            return None;
        }
        let entries = fs::read_dir(&dir).ok()?;
        parents.push(dir);
        for entry in entries {
            let e = entry.ok()?;
            let name = format!("{rel}/{}", e.file_name().to_str()?);
            let mut path = e.path();
            let mut md = e.metadata().ok()?;
            if md.is_symlink() {
                let target = fs::read_link(&path).ok()?;
                out.push((name.clone(), TreeEntry::Link(format!("link:{target:?}"))));
                // The linker reads through the link. Its spelling alone
                // cannot identify a generated archive or library directory.
                path = match fs::canonicalize(path) {
                    Ok(p) => p,
                    Err(e) if e.kind() == io::ErrorKind::NotFound => continue,
                    Err(_) => return None,
                };
                md = fs::metadata(&path).ok()?;
            }
            if md.is_dir() {
                walk(path, &name, need_identity, parents, out)?;
            } else if md.is_file() {
                let id = need_identity
                    .then(|| store::FileIdentity::from_path_with_metadata(&path, &md))
                    .flatten();
                out.push((name, TreeEntry::File(path, id)));
            } else {
                return None;
            }
        }
        parents.pop();
        Some(())
    }
    let mut entries = Vec::new();
    walk(dir.to_owned(), "", need_identity, &mut Vec::new(), &mut entries)?;
    // A link and the file behind it share a name.
    entries.sort_by(|a, b| (&a.0, matches!(a.1, TreeEntry::Link(_))).cmp(&(&b.0, matches!(b.1, TreeEntry::Link(_)))));
    Some(entries)
}

/// Hash of the names and contents of every file below `dir`.
#[cfg(all(test, any(unix, windows)))]
fn tree_hash(dir: &Path) -> Option<String> {
    memoized_tree_hash(dir, None)
}

#[cfg(all(test, any(unix, windows)))]
fn memoized_tree_hash(dir: &Path, memo: Option<&Path>) -> Option<String> {
    memoized_tree_state(dir, memo).and_then(|(d, ok)| ok.then_some(d))
}

/// Hash a directory tree, reading its contents once per build: every crate above a
/// `-sys` crate gets its `-L native=` directory. `memo` is the build's
/// directory of answers. An answer is named after the directory and the
/// identity, size and times of everything below it, so a change of any file
/// asks for another one. Only where files have an identity and a change
/// time: a size and a modification time alone do not tell a file from another.
fn memoized_tree_state(dir: &Path, memo: Option<&Path>) -> Option<(String, bool)> {
    tree_state(dir, memo, None)
}

/// [`memoized_tree_state`] of a build script's `OUT_DIR` (`out_dir`, as cargo
/// spells it), the same in every checkout that generated the same files.
/// Two things in it name the checkout without being generated code:
///
/// - what a probe leaves there. `anyhow` 1.0.87 asks rustc (this wrapper)
///   for `--emit=dep-info,metadata --out-dir $OUT_DIR`: the dep-info's rules
///   spell `OUT_DIR` in full, so a file's content is hashed with every
///   occurrence of `out_dir` cut out of it ([`out_dir_relative_digest`]);
/// - the records the wrapper writes next to the probe's artifacts
///   (`.forge-ids`), which hold the times and inode of a file: left out
///   ([`is_artifact_record`]).
///
/// Every file is still hashed whole, under its name. Only for an `OUT_DIR`
/// below the target directory: whatever writes that path into an output is
/// then caught by the check for the target directory's path, and the unit is
/// not stored at all. A generated source that spells the path differs from
/// one checkout to the next by its own bytes, in the second-level key.
fn memoized_out_dir_state(out_dir: &str, memo: Option<&Path>) -> Option<(String, bool)> {
    tree_state(Path::new(out_dir), memo, Some(out_dir))
}

/// `out_dir`: see [`memoized_out_dir_state`]. One pass answers for the plain
/// tree too (the same directory is usually a `-L native=` of the unit), so
/// a build still reads the files once.
fn tree_state(dir: &Path, memo: Option<&Path>, out_dir: Option<&str>) -> Option<(String, bool)> {
    let dir = fs::canonicalize(dir).ok()?;
    let started = SystemTime::now();
    let entries = tree_entries(&dir, memo.is_some())?;
    // The answer for an `OUT_DIR` also depends on how its path is spelled.
    // Fails closed (`None`) whenever any file lacks a stable FileIdentity
    // (such as non-NTFS/ReFS filesystems without FileId128/ChangeTime).
    let names = |entries: &[(String, TreeEntry)]| -> Option<(String, Option<String>)> {
        let stamp = tree_stamp(&dir, entries)?;
        let relative = out_dir.map(|spelled| {
            let mut h = Hasher::derive_key("forge store v2 out-dir stamp");
            h.field(&stamp);
            h.field(spelled);
            format!("out-dir-{}", h.hex())
        });
        Some((format!("tree-{stamp}"), relative))
    };
    let memo_names = memo.and_then(|_| names(&entries));
    if let (Some(memo), Some((plain_name, relative_name))) = (memo, &memo_names)
        && let Ok(text) = fs::read_to_string(memo.join(relative_name.as_ref().unwrap_or(plain_name)))
        && text.len() == 64
    {
        return Some((text, true));
    }
    let mut plain = Hasher::derive_key("forge store v2 tree content");
    // The same key: a directory with no record and no mention of its own
    // path has the digest it always had.
    let mut relative = out_dir.map(|_| Hasher::derive_key("forge store v2 tree content"));
    let mut complete = true;
    for (name, entry) in &entries {
        plain.field(name);
        match entry {
            TreeEntry::File(path, _) => {
                let bytes = fs::read(path).ok()?;
                if is_linker_script_or_thin_archive(path, name, &bytes) {
                    complete = false;
                }
                let digest = hash::hex_of(&bytes);
                if let (Some(h), Some(spelled)) = (&mut relative, out_dir)
                    && !is_artifact_record(name, &bytes)
                {
                    h.field(name);
                    h.field(out_dir_relative_digest(&bytes, spelled).as_ref().unwrap_or(&digest));
                }
                plain.field(digest);
            }
            TreeEntry::Link(target) => {
                plain.field(target);
                if let Some(h) = &mut relative {
                    h.field(name);
                    h.field(target);
                }
            }
        }
    }
    let (plain, relative) = (plain.hex(), relative.map(Hasher::hex));
    // A file written while it was read, or so recently that another write
    // could leave the same times, has no answer to remember yet.
    let settled = entries.iter().all(|(_, e)| match e {
        TreeEntry::File(_, Some(id)) => id.settled(started),
        TreeEntry::File(_, None) => false,
        TreeEntry::Link(_) => true,
    });
    if let (Some(memo), Some((plain_name, relative_name))) = (memo, memo_names)
        && complete
        && settled
        && tree_entries(&dir, true).is_some_and(|now| names(&now).as_ref() == Some(&(plain_name.clone(), relative_name.clone())))
    {
        let _ = write_artifact_record(&memo.join(plain_name), &plain);
        if let (Some(name), Some(digest)) = (relative_name, &relative) {
            let _ = write_artifact_record(&memo.join(name), digest);
        }
    }
    Some((relative.unwrap_or(plain), complete))
}

/// The digest of a file of a build script's `OUT_DIR` that spells the
/// directory's own path (`out_dir`): of what is around each occurrence, so
/// the same file generated in another checkout has the same one. `None` for
/// a file that does not name it (hashed as it is).
///
/// What is between the occurrences is hashed piece by piece, each with its
/// length, and under a key of its own: two files only share a digest if one
/// is the other with the path replaced, and no file hashed as it is shares
/// one with them (not even one that spells a placeholder).
fn out_dir_relative_digest(bytes: &[u8], out_dir: &str) -> Option<String> {
    let finder = memchr::memmem::Finder::new(out_dir.as_bytes());
    let mut at = finder.find(bytes).filter(|_| !out_dir.is_empty())?;
    let mut h = Hasher::derive_key("forge store v2 out-dir relative file");
    let mut rest = bytes;
    loop {
        h.field(&rest[..at]);
        rest = &rest[at + out_dir.len()..];
        match finder.find(rest) {
            Some(next) => at = next,
            None => break,
        }
    }
    h.field(rest);
    Some(h.hex())
}

/// Is the file `name` of a tree (`/dir/.forge-ids/libfoo.rmeta`) a record
/// the wrapper wrote next to an artifact ([`write_id_with_stamp`],
/// [`write_manifest_reader_with_stamp`], [`dylib_reads_manifest`])? Only what
/// reads exactly like one: a version, then up to four fields of digests,
/// flags and stamps, on one line.
fn is_artifact_record(name: &str, bytes: &[u8]) -> bool {
    let in_ids = name.rsplit_once('/').is_some_and(|(dir, _)| dir.rsplit('/').next() == Some(".forge-ids"));
    let Some(line) = std::str::from_utf8(bytes).ok().filter(|_| in_ids && bytes.len() <= 512).and_then(|text| text.strip_suffix('\n')) else {
        return false;
    };
    let mut fields = line.split('\t');
    let version = fields.next();
    let fields: Vec<_> = fields.collect();
    let is_stamp_or_hex = |f: &str| f.bytes().all(|b| b.is_ascii_hexdigit() || b == b':');
    match version {
        Some("1" | "2" | "3") => {
            (2..=4).contains(&fields.len())
                && fields.iter().all(|f| *f == "-" || is_stamp_or_hex(f))
        }
        Some("v4") => match fields.as_slice() {
            ["-", "-", "0"] => true,
            ["-", "-", "0", st] => !st.is_empty() && is_stamp_or_hex(st),
            _ => false,
        },
        _ => false,
    }
}

fn is_linker_script_or_thin_archive(path: &Path, name: &str, bytes: &[u8]) -> bool {
    if bytes.starts_with(b"!<thin>\n") {
        return true;
    }
    let script_name = |p: &Path| {
        p.extension().and_then(|e| e.to_str()).is_some_and(|ext| matches!(ext, "a" | "so" | "ld" | "lds" | "x"))
            || p.file_name().and_then(|n| n.to_str()).is_some_and(|n| n.contains(".so."))
    };
    if !(script_name(path) || script_name(Path::new(name))) {
        return false;
    }
    if bytes.starts_with(b"!<arch>\n") || bytes.starts_with(b"\x7fELF") {
        return false;
    }
    let Ok(text) = std::str::from_utf8(bytes) else {
        return false;
    };
    if text.contains("/* GNU ld script") {
        return true;
    }
    ["GROUP", "INPUT", "INCLUDE"].iter().any(|kw| {
        text.match_indices(kw).any(|(idx, _)| {
            text[..idx].chars().next_back().is_none_or(|c| c.is_whitespace() || c == ';')
                && text[idx + kw.len()..].chars().next().is_some_and(|c| c.is_whitespace() || c == '(')
        })
    })
}

fn hash_file_identity(h: &mut Hasher, id: store::FileIdentity) {
    // On Unix, st_ctime cannot be backdated by user space. On Windows NTFS/ReFS,
    // ChangeTime catches ordinary file rewrites and mtime-preserving copies
    // (without defending against adversarial FILE_WRITE_ATTRIBUTES updates via
    // FILE_BASIC_INFO).
    h.field(id.dev.to_le_bytes());
    h.field(id.ino.to_le_bytes());
    h.field(id.len.to_le_bytes());
    h.field(id.mtime.to_le_bytes());
    h.field(id.mtime_nsec.to_le_bytes());
    h.field(id.ctime.to_le_bytes());
    h.field(id.ctime_nsec.to_le_bytes());
}

fn tree_stamp(dir: &Path, entries: &[(String, TreeEntry)]) -> Option<String> {
    let mut h = Hasher::derive_key("forge store v2 tree stamp");
    h.field(dir.as_os_str().as_encoded_bytes());
    for (name, entry) in entries {
        h.field(name);
        match entry {
            TreeEntry::File(path, id) => {
                let id = (*id)?;
                h.field(path.as_os_str().as_encoded_bytes());
                hash_file_identity(&mut h, id);
            }
            TreeEntry::Link(target) => h.field(target),
        }
    }
    Some(h.hex())
}

/// What the processes of one build remember for each other, next to the
/// session log. The front-end removes it when the build is over.
pub fn memo_dir(session: &Path) -> PathBuf {
    session.with_extension("memo")
}

/// Standard Unix system library search directories that the linker searches by
/// default (commonly emitted by `pkg-config`, e.g. `-L native=/usr/lib/x86_64-linux-gnu`).
#[cfg_attr(not(unix), allow(dead_code))]
fn is_system_lib_path(canon: &Path) -> bool {
    let Some(s) = canon.to_str() else { return false };
    matches!(s, "/usr/lib" | "/usr/lib64" | "/lib" | "/lib64")
        || s.strip_prefix("/usr/lib/").is_some_and(|rest| !rest.contains('/') && rest.contains("-linux-"))
        || s.strip_prefix("/lib/").is_some_and(|rest| !rest.contains('/') && rest.contains("-linux-"))
}

fn is_system_lib_dir(dir: &Path) -> bool {
    #[cfg(unix)]
    {
        if !dir.is_absolute() {
            return false;
        }
        let Ok(canon) = fs::canonicalize(dir) else { return false };
        is_system_lib_path(&canon)
    }
    #[cfg(not(unix))]
    {
        let _ = dir;
        false
    }
}

fn is_valid_dylib_magic_bytes(bytes: &[u8], apple: bool) -> bool {
    let Some(magic) = bytes.get(..4) else { return false };
    let Ok(magic) = <[u8; 4]>::try_from(magic) else { return false };
    if apple {
        matches!(
            magic,
            [0xcf, 0xfa, 0xed, 0xfe]
                | [0xfe, 0xed, 0xfa, 0xcf]
                | [0xce, 0xfa, 0xed, 0xfe]
                | [0xfe, 0xed, 0xfa, 0xce]
                | [0xca, 0xfe, 0xba, 0xbe]
                | [0xbe, 0xba, 0xfe, 0xca]
                | [0xca, 0xfe, 0xba, 0xbf]
                | [0xbf, 0xba, 0xfe, 0xca]
        )
    } else {
        magic == *b"\x7fELF"
    }
}

fn is_valid_dylib_magic(path: &Path, apple: bool) -> bool {
    let Ok(mut file) = fs::File::open(path) else {
        return false;
    };
    let mut magic = [0u8; 4];
    if file.read_exact(&mut magic).is_err() {
        return false;
    }
    is_valid_dylib_magic_bytes(&magic, apple)
}

/// Key a standard Unix system library search path without walking the entire
/// OS library directory. Any explicitly requested `-l` libraries found in `dir`
/// are hashed individually (rejecting `+verbatim`, thin archives, and linker
/// scripts such as GNU `ld` `.so` scripts).
fn system_lib_dir_key(dir: &Path, inv: &Invocation) -> Option<String> {
    if !is_system_lib_dir(dir) {
        return None;
    }
    let canon = fs::canonicalize(dir).ok()?;
    system_lib_dir_key_in(&canon, inv)
}

fn system_lib_dir_key_in(canon: &Path, inv: &Invocation) -> Option<String> {
    let apple = inv.effective_target().contains("-apple-");
    let dylib_ext = if apple { "dylib" } else { "so" };
    let mut h = Hasher::derive_key("forge store v2 system lib dir");
    h.field(canon.as_os_str().as_encoded_bytes());
    let hash_static = |h: &mut Hasher, tag: &str, path: &Path| -> Option<()> {
        let bytes = fs::read(path).ok()?;
        if !bytes.starts_with(b"!<arch>\n") {
            return None;
        }
        h.field(tag);
        h.field(hash::hex_of(&bytes));
        Some(())
    };
    for &(flag, val) in &inv.hashed {
        if flag != "-l" {
            continue;
        }
        let (kind, rest) = match val.split_once('=') {
            Some((k, r)) => (k, r),
            None => ("", val),
        };
        let mut kind_parts = kind.split(':');
        let base_kind = kind_parts.next().unwrap_or("");
        // `+verbatim` passes the filename directly to the linker without
        // adding `lib` prefix or `.a`/`.so` suffix; bail out so we never
        // record a verbatim archive as absent.
        if kind_parts.any(|mods| mods.split(',').any(|m| m == "+verbatim")) {
            return None;
        }
        if base_kind == "framework" {
            continue;
        }
        let (orig, rename) = match rest.split_once(':') {
            Some((o, r)) => (o, Some(r)),
            None => (rest, None),
        };
        let lib_name = rename.unwrap_or(orig);
        if orig.is_empty() || lib_name.is_empty() || lib_name.contains('/') || lib_name.contains('\\') {
            return None;
        }
        h.field(val);
        let archive = canon.join(format!("lib{lib_name}.a"));
        if matches!(base_kind, "static" | "static-nobundle" | "raw-dylib") {
            if archive.symlink_metadata().is_ok() {
                hash_static(&mut h, "static-archive", &archive)?;
            } else {
                h.field("static-absent");
            }
        } else {
            let dylib = canon.join(format!("lib{lib_name}.{dylib_ext}"));
            if dylib.symlink_metadata().is_ok() {
                let resolved = fs::canonicalize(&dylib).ok()?;
                if !is_valid_dylib_magic(&resolved, apple) {
                    return None;
                }
                let md = fs::metadata(&resolved).ok()?;
                h.field("dylib");
                h.field(resolved.as_os_str().as_encoded_bytes());
                h.field(stamp(&md));
            } else if archive.symlink_metadata().is_ok() {
                // GNU `ld` / `lld` / `ld64` fall back to `lib{name}.a` when no
                // shared library exists in the search directory.
                hash_static(&mut h, "dylib-static-fallback", &archive)?;
            } else {
                h.field("dylib-absent");
            }
        }
    }
    Some(h.hex())
}

/// Conservative check for `#[link(..., kind = "static" | "raw-dylib")]` (or
/// `+verbatim`) in Rust source files when a system search directory was keyed
/// lazily.
fn source_links_static_native(data: &[u8]) -> bool {
    let mut i = 0;
    while let Some(rel) = memchr::memmem::find(&data[i..], b"link") {
        let start = i + rel;
        let after_word = start + 4;
        i = after_word;
        // Skip identifier suffixes such as `hard_link(...)` or `symlink(...)`.
        if start > 0 && (data[start - 1].is_ascii_alphanumeric() || data[start - 1] == b'_') {
            continue;
        }
        let mut paren = after_word;
        while paren < data.len() && data[paren].is_ascii_whitespace() {
            paren += 1;
        }
        if paren >= data.len() || data[paren] != b'(' {
            continue;
        }
        let after = &data[paren + 1..];
        let window = &after[..after.len().min(512)];
        let end = memchr::memchr(b')', window).unwrap_or(window.len());
        let args = &window[..end];
        if memchr::memmem::find(args, b"static").is_some()
            || memchr::memmem::find(args, b"raw-dylib").is_some()
            || memchr::memmem::find(args, b"+verbatim").is_some()
        {
            return true;
        }
    }
    false
}

/// Upper bounds on external native library search directories before failing
/// closed to avoid unbounded build-time hashing on giant SDK or toolchain dirs.
const MAX_EXTERNAL_LIB_ENTRIES: usize = 512;
const MAX_EXTERNAL_LIB_BYTES: u64 = 512 * 1024 * 1024;

#[derive(Clone, Copy, PartialEq, Eq)]
enum ExternalLibKind {
    Archive,
    Dylib,
}

enum ExternalDirEntry {
    Dir,
    File { resolved: PathBuf, md: Box<fs::Metadata>, id: Option<store::FileIdentity> },
}

fn classify_library_header(header: &[u8], apple: bool) -> Option<ExternalLibKind> {
    if header.starts_with(b"!<thin>\n") {
        return None;
    }
    if header.starts_with(b"!<arch>\n") {
        Some(ExternalLibKind::Archive)
    } else if is_valid_dylib_magic_bytes(header, apple) {
        Some(ExternalLibKind::Dylib)
    } else {
        None
    }
}

fn open_library_file(path: &Path) -> io::Result<fs::File> {
    let mut opts = fs::OpenOptions::new();
    opts.read(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        // Guard against a regular file being swapped for a FIFO between metadata
        // inspection and open.
        opts.custom_flags(libc::O_NONBLOCK);
    }
    opts.open(path)
}

fn peek_library_kind(path: &Path, apple: bool) -> Option<ExternalLibKind> {
    let mut file = open_library_file(path).ok()?;
    if !file.metadata().ok()?.is_file() {
        return None;
    }
    let mut header = [0u8; 8];
    let mut read = 0;
    while read < header.len() {
        match file.read(&mut header[read..]) {
            Ok(0) => break,
            Ok(n) => read += n,
            Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
            Err(_) => return None,
        }
    }
    classify_library_header(&header[..read], apple)
}

fn hash_library_streaming(
    path: &Path,
    expected_kind: ExternalLibKind,
    apple: bool,
    expected_md: &fs::Metadata,
    expected_id: Option<store::FileIdentity>,
    max_bytes: u64,
) -> Option<String> {
    let mut file = open_library_file(path).ok()?;
    let open_md = file.metadata().ok()?;
    if !open_md.is_file() || open_md.len() != expected_md.len() || open_md.len() > max_bytes {
        return None;
    }
    if let Some(expected_id) = expected_id
        && store::FileIdentity::from_file(&file) != Some(expected_id)
    {
        return None;
    }
    let mut hasher = blake3::Hasher::new();
    let mut buf = [0u8; 64 * 1024];
    let mut header = [0u8; 8];
    let mut header_len = 0usize;
    let mut total = 0u64;
    loop {
        let n = match file.read(&mut buf) {
            Ok(0) => break,
            Ok(n) => n,
            Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
            Err(_) => return None,
        };
        total = total.checked_add(n as u64)?;
        if total > max_bytes {
            return None;
        }
        if header_len < header.len() {
            let take = (header.len() - header_len).min(n);
            header[header_len..header_len + take].copy_from_slice(&buf[..take]);
            header_len += take;
        }
        hasher.update(&buf[..n]);
    }
    if total != expected_md.len() || classify_library_header(&header[..header_len], apple) != Some(expected_kind) {
        return None;
    }
    Some(hasher.finalize().to_hex().to_string())
}

fn scan_external_lib_entries(
    canon_dir: &Path,
    max_entries: usize,
    max_bytes: u64,
    need_identity: bool,
) -> Option<Vec<(OsString, ExternalDirEntry)>> {
    let mut entries = Vec::new();
    let mut total_bytes = 0u64;
    for entry in fs::read_dir(canon_dir).ok()? {
        if entries.len() >= max_entries {
            return None;
        }
        let entry = entry.ok()?;
        let name = entry.file_name();
        let path = entry.path();
        let lmd = fs::symlink_metadata(&path).ok()?;
        let ft = lmd.file_type();
        if ft.is_dir() {
            entries.push((name, ExternalDirEntry::Dir));
        } else if ft.is_file() {
            total_bytes = total_bytes.checked_add(lmd.len())?;
            if total_bytes > max_bytes {
                return None;
            }
            let id = need_identity
                .then(|| store::FileIdentity::from_path_with_metadata(&path, &lmd))
                .flatten();
            entries.push((name, ExternalDirEntry::File { resolved: path, md: Box::new(lmd), id }));
        } else if ft.is_symlink() {
            let target_md = fs::metadata(&path).ok()?;
            if target_md.is_dir() {
                entries.push((name, ExternalDirEntry::Dir));
            } else if target_md.is_file() {
                let resolved = fs::canonicalize(&path).ok()?;
                let resolved_md = fs::metadata(&resolved).ok()?;
                if !resolved_md.is_file() {
                    return None;
                }
                total_bytes = total_bytes.checked_add(resolved_md.len())?;
                if total_bytes > max_bytes {
                    return None;
                }
                let id = need_identity
                    .then(|| store::FileIdentity::from_path_with_metadata(&resolved, &resolved_md))
                    .flatten();
                entries.push((name, ExternalDirEntry::File { resolved, md: Box::new(resolved_md), id }));
            } else {
                // Never open FIFOs, sockets, or devices.
                return None;
            }
        } else {
            // Never open FIFOs, sockets, or devices.
            return None;
        }
    }
    entries.sort_unstable_by(|a, b| a.0.cmp(&b.0));
    Some(entries)
}

fn external_dir_stamp(
    context: &str,
    canon_dir: &Path,
    apple: Option<bool>,
    entries: &[(OsString, ExternalDirEntry)],
) -> Option<String> {
    let mut h = Hasher::derive_key(context);
    h.field(canon_dir.as_os_str().as_encoded_bytes());
    if let Some(apple) = apple {
        h.field([u8::from(apple)]);
    }
    for (name, entry) in entries {
        h.field(name.as_encoded_bytes());
        match entry {
            ExternalDirEntry::File { resolved, md, id } => {
                let id = (*id)?;
                h.field("file");
                h.field(resolved.as_os_str().as_encoded_bytes());
                h.field(stamp(md));
                hash_file_identity(&mut h, id);
            }
            ExternalDirEntry::Dir => {
                h.field("dir");
            }
        }
    }
    Some(h.hex())
}

fn read_memo_digest(memo: Option<&Path>, name: &str) -> Option<String> {
    let text = fs::read_to_string(memo?.join(name)).ok()?;
    (text.len() == 64 && text.bytes().all(|b| b.is_ascii_hexdigit())).then_some(text)
}

/// A flat external archive directory can be keyed exactly, preserving the
/// original `forge store v2 archive dir` digest for directories containing
/// only regular `ar` archives. Native directories that fail this rule are
/// handled by [`external_lib_dir`]; other search paths (framework/crate/all)
/// can contain linker scripts, thin archives with external members, or an
/// entire SDK, and stay unkeyed so rustc resolves them on each build.
fn external_archive_dir(dir: &Path, memo: Option<&Path>) -> Option<String> {
    let canon_dir = fs::canonicalize(dir).ok()?;
    let started = SystemTime::now();
    let entries = scan_external_lib_entries(&canon_dir, MAX_EXTERNAL_LIB_ENTRIES, MAX_EXTERNAL_LIB_BYTES, memo.is_some() || cfg!(unix))?;
    if entries.iter().any(|(_, e)| !matches!(e, ExternalDirEntry::File { .. })) {
        return None;
    }
    let stamp_hex = memo.and_then(|_| external_dir_stamp("forge store v2 external archive dir stamp", &canon_dir, None, &entries));
    let memo_name = stamp_hex.as_ref().map(|s| format!("extarch-{s}"));
    if let Some(name) = &memo_name
        && let Some(digest) = read_memo_digest(memo, name)
    {
        return Some(digest);
    }
    // Pass 1: verify every file has the regular `ar` magic before hashing any bytes.
    for (_, entry) in &entries {
        if let ExternalDirEntry::File { resolved, .. } = entry
            && peek_library_kind(resolved, false) != Some(ExternalLibKind::Archive)
        {
            return None;
        }
    }
    // Pass 2: stream-hash every archive without loading full files into RAM.
    let mut h = Hasher::derive_key("forge store v2 archive dir");
    let mut remaining_bytes = MAX_EXTERNAL_LIB_BYTES;
    for (name, entry) in &entries {
        let ExternalDirEntry::File { resolved, md, id } = entry else {
            return None;
        };
        let digest = hash_library_streaming(resolved, ExternalLibKind::Archive, false, md, *id, remaining_bytes)?;
        remaining_bytes = remaining_bytes.checked_sub(md.len())?;
        h.field(name.as_encoded_bytes());
        h.field(digest);
    }
    let digest = h.hex();
    let settled = entries.iter().all(|(_, e)| match e {
        ExternalDirEntry::File { id: Some(id), .. } => id.settled(started),
        ExternalDirEntry::File { id: None, .. } => false,
        ExternalDirEntry::Dir => true,
    });
    if let (Some(memo), Some(stamp_hex), Some(memo_name)) = (memo, stamp_hex, memo_name)
        && settled
        && scan_external_lib_entries(&canon_dir, MAX_EXTERNAL_LIB_ENTRIES, MAX_EXTERNAL_LIB_BYTES, true).is_some_and(|now| {
            external_dir_stamp("forge store v2 external archive dir stamp", &canon_dir, None, &now).as_deref() == Some(stamp_hex.as_str())
        })
    {
        let _ = write_artifact_record(&memo.join(&memo_name), &digest);
    }
    Some(digest)
}

/// Key a non-system external native library search directory that is not a
/// flat archive directory (for example a Homebrew `lib/` holding `.dylib`,
/// `.a`, `pkgconfig/` and symlinks). Immediate entries are sorted by name:
/// directories, including symlinked directories, contribute only their name
/// and a directory tag because the linker's `-L` lookup does not recurse.
/// Regular files and file symlinks must be a normal `ar` archive
/// (`!<arch>\n`) or have the target's shared-library magic (Mach-O for Apple
/// targets, ELF otherwise), and their full bytes are stream-hashed. Thin
/// archives, linker scripts, unknown regular files, broken links,
/// non-file/non-dir entries, and directories exceeding safe entry-count or
/// byte bounds fail closed in Pass 1 before any full file is read so the unit
/// stays unkeyed. Every library entry is hashed, not only explicit `-l` names,
/// because native dependencies can be linked from metadata.
fn external_lib_dir(dir: &Path, apple: bool, memo: Option<&Path>) -> Option<String> {
    external_lib_dir_with_limits(dir, apple, memo, MAX_EXTERNAL_LIB_ENTRIES, MAX_EXTERNAL_LIB_BYTES)
}

fn external_lib_dir_with_limits(
    dir: &Path,
    apple: bool,
    memo: Option<&Path>,
    max_entries: usize,
    max_bytes: u64,
) -> Option<String> {
    external_lib_dir_with(dir, apple, memo, max_entries, max_bytes, |path, kind, md, id, limit| {
        hash_library_streaming(path, kind, apple, md, id, limit)
    })
}

fn external_lib_dir_with(
    dir: &Path,
    apple: bool,
    memo: Option<&Path>,
    max_entries: usize,
    max_bytes: u64,
    mut hash_file: impl FnMut(&Path, ExternalLibKind, &fs::Metadata, Option<store::FileIdentity>, u64) -> Option<String>,
) -> Option<String> {
    let canon_dir = fs::canonicalize(dir).ok()?;
    let started = SystemTime::now();
    // Pass 1a: enumerate immediate entries, enforce bounds, and reject special
    // files or broken symlinks without opening any file.
    let entries = scan_external_lib_entries(&canon_dir, max_entries, max_bytes, memo.is_some() || cfg!(unix))?;
    let stamp_hex = memo.and_then(|_| external_dir_stamp("forge store v2 external lib dir stamp", &canon_dir, Some(apple), &entries));
    let memo_name = stamp_hex.as_ref().map(|s| format!("extlib-{s}"));
    if let Some(name) = &memo_name
        && let Some(digest) = read_memo_digest(memo, name)
    {
        return Some(digest);
    }
    // Pass 1b: inspect only the 8-byte header of every file so any unsupported
    // entry fails closed before reading or hashing any full library file.
    let mut kinds = Vec::with_capacity(entries.len());
    for (_, entry) in &entries {
        match entry {
            ExternalDirEntry::Dir => kinds.push(None),
            ExternalDirEntry::File { resolved, .. } => {
                kinds.push(Some(peek_library_kind(resolved, apple)?));
            }
        }
    }
    // Pass 2: stream-hash every validated library file.
    let mut h = Hasher::derive_key("forge store v2 external lib dir");
    let mut remaining_bytes = max_bytes;
    for ((name, entry), kind) in entries.iter().zip(kinds) {
        h.field(name.as_encoded_bytes());
        match (entry, kind) {
            (ExternalDirEntry::File { resolved, md, id }, Some(expected_kind)) => {
                let digest = hash_file(resolved, expected_kind, md, *id, remaining_bytes)?;
                remaining_bytes = remaining_bytes.checked_sub(md.len())?;
                h.field("file");
                h.field(digest);
            }
            (ExternalDirEntry::Dir, None) => h.field("dir"),
            _ => return None,
        }
    }
    let digest = h.hex();
    // A file written while it was read, or so recently that another write
    // could leave the same times, has no answer to remember yet.
    let settled = entries.iter().all(|(_, e)| match e {
        ExternalDirEntry::File { id: Some(id), .. } => id.settled(started),
        ExternalDirEntry::File { id: None, .. } => false,
        ExternalDirEntry::Dir => true,
    });
    if let (Some(memo), Some(stamp_hex), Some(memo_name)) = (memo, stamp_hex, memo_name)
        && settled
        && scan_external_lib_entries(&canon_dir, max_entries, max_bytes, true).is_some_and(|now| {
            external_dir_stamp("forge store v2 external lib dir stamp", &canon_dir, Some(apple), &now).as_deref() == Some(stamp_hex.as_str())
        })
    {
        let _ = write_artifact_record(&memo.join(&memo_name), &digest);
    }
    Some(digest)
}

/// Validate one rustc `-l` value for [`external_lib_dir_key`]. The external
/// native path hashes every immediate library entry in `-L native=` dirs, so
/// a `-l` that can read a nested path or a verbatim filename must stay
/// unkeyed. `framework` libraries are resolved via `-F` / `-L framework=`
/// rather than `-L native=` and are allowed here (any external `-L framework=`
/// directory remains conservatively unkeyed). Unknown kinds and modifiers also
/// fail closed.
fn explicit_lib_is_local(val: &str) -> bool {
    let (kind, rest) = val.split_once('=').unwrap_or(("", val));
    let mut kind_parts = kind.split(':');
    let base_kind = kind_parts.next().unwrap_or("");
    if !matches!(base_kind, "" | "dylib" | "static" | "static-nobundle" | "raw-dylib" | "framework") {
        return false;
    }
    for modifiers in kind_parts {
        for modifier in modifiers.split(',') {
            if !matches!(
                modifier,
                "+whole-archive"
                    | "-whole-archive"
                    | "+bundle"
                    | "-bundle"
                    | "+as-needed"
                    | "-as-needed"
                    | "-verbatim"
            ) {
                return false;
            }
        }
    }
    let bad = |name: &str| name.is_empty() || name.contains(['/', '\\', ':']);
    match rest.split_once(':') {
        Some((orig, rename)) => !bad(orig) && !bad(rename),
        None => !bad(rest),
    }
}

/// Reject raw linker library requests that name nested or verbatim paths.
/// `-Wl,` arguments are split into linker tokens and `-Xlinker <arg>` pairs
/// are unwrapped before checking `-l` / `--library` and ld64 library prefixes
/// (`-weak-l`, `-reexport-l`, `-lazy-l`, `-upward-l`, `-needed-l`, `-hidden-l`),
/// so `-Xlinker` is never treated as the library name and a bare prefix
/// consumes the next linker token across separate link-arg flags.
fn raw_link_args_are_local(inv: &Invocation) -> bool {
    const LIB_PREFIXES: &[&str] = &[
        "-l",
        "-weak-l",
        "-reexport-l",
        "-lazy-l",
        "-upward-l",
        "-needed-l",
        "-hidden-l",
    ];
    let pathlike = |s: &str| s.is_empty() || s.contains(['/', '\\', ':']);
    let mut expect_xlinker = false;
    let mut expect_library = false;
    let mut handle_linker_token = |token: &str| -> bool {
        if expect_library {
            expect_library = false;
            return !pathlike(token);
        }
        if token == "--library" || LIB_PREFIXES.contains(&token) {
            expect_library = true;
            true
        } else if let Some(rest) = LIB_PREFIXES.iter().find_map(|prefix| token.strip_prefix(prefix)) {
            !pathlike(rest)
        } else if let Some(rest) = token.strip_prefix("--library=") {
            !pathlike(rest)
        } else {
            true
        }
    };
    let mut handle_raw = |raw: &str| -> bool {
        if expect_xlinker {
            expect_xlinker = false;
            return handle_linker_token(raw);
        }
        if raw == "-Xlinker" {
            expect_xlinker = true;
            true
        } else if let Some(wl) = raw.strip_prefix("-Wl,") {
            wl.split(',').all(&mut handle_linker_token)
        } else {
            handle_linker_token(raw)
        }
    };
    for &(flag, value) in &inv.hashed {
        if !matches!(flag, "-C" | "--codegen" | "-Z") {
            continue;
        }
        let (option, arg) = value.split_once('=').unwrap_or((value, ""));
        let multiple = match (flag, option) {
            ("-C" | "--codegen", "link-arg" | "link_arg") | ("-Z", "pre-link-arg" | "pre_link_arg") => false,
            ("-C" | "--codegen", "link-args" | "link_args") | ("-Z", "pre-link-args" | "pre_link_args") => true,
            _ => continue,
        };
        if multiple {
            if !arg.split_whitespace().all(&mut handle_raw) {
                return false;
            }
        } else if !handle_raw(arg) {
            return false;
        }
    }
    !expect_xlinker && !expect_library
}

/// Apply the external native directory rule only to non-system native
/// search directories whose explicit `-l` and raw linker library requests
/// stay within the search directory.
///
/// Residual note: an upstream `.rlib` or the current crate could in principle
/// embed a path-like or verbatim `#[link(name = "...", modifiers = "+verbatim")]`
/// attribute in crate metadata or source that is absent from command-line `-l`
/// flags; such exotic directives are not seen in standard native dependencies
/// and are not inspected here.
fn external_lib_dir_key(dir: &Path, inv: &Invocation, memo: Option<&Path>, native: bool) -> Option<String> {
    if !native
        || is_system_lib_dir(dir)
        || inv.hashed.iter().any(|&(flag, value)| flag == "-l" && !explicit_lib_is_local(value))
        || !raw_link_args_are_local(inv)
    {
        return None;
    }
    external_lib_dir(dir, inv.effective_target().contains("-apple-"), memo)
}

/// Hash a library search directory into `h`: false when the linker may read
/// something there that the digest does not pin. Directories inside the
/// target tree are content-hashed as trees. System library directories use
/// the lazy explicit-`-l` key ([`system_lib_dir_key`]), and flat external
/// archive directories keep the exact legacy [`external_archive_dir`] key.
/// Native search directories (`-L native=` or a linker `-L`) that match
/// neither use [`external_lib_dir_key`] above; other kinds (framework/crate/all)
/// stay conservative and return false when the old keys do not apply.
fn hash_search_dir(h: &mut Hasher, dir: &Path, paths: &Paths, inv: &Invocation, memo: Option<&Path>, native: bool) -> bool {
    let state = if dir.starts_with(&paths.target_dir) {
        memoized_tree_state(dir, memo)
    } else {
        system_lib_dir_key(dir, inv)
            .or_else(|| external_archive_dir(dir, memo))
            .or_else(|| external_lib_dir_key(dir, inv, memo, native))
            .map(|digest| (digest, true))
    };
    match state {
        Some((digest, complete)) => {
            h.field(digest);
            complete
        }
        None => false,
    }
}

/// Local evidence of edits that left the original names and bytes in place.
/// Never include these paths, file identities or times in the portable key.
struct WatchEvidence {
    stamps: Hasher,
    compile_started: Option<SystemTime>,
}

impl WatchEvidence {
    fn record(&mut self, path: &Path, md: &fs::Metadata) -> Option<()> {
        md.modified().ok()?;
        self.stamps.field(path.as_os_str().as_encoded_bytes());
        self.stamps.field(artifact_stamp(md));
        // A rewrite within one filesystem clock tick might leave the same
        // stamp. Only a compilation needs evidence covering a time interval.
        if self.compile_started.is_some_and(|started| !store::settled(md, started)) {
            return None;
        }
        Some(())
    }
}

/// Check the package-resolved spelling before canonicalizing it. A link
/// can switch from A to B and back without changing either stamp on A.
/// Inspect even components before `..` and links followed by a trailing slash.
fn watched_directory_root(path: &Path) -> Option<PathBuf> {
    let mut prefix = PathBuf::new();
    for component in path.components() {
        prefix.push(component);
        if matches!(component, std::path::Component::Normal(_)) && !fs::symlink_metadata(&prefix).ok()?.is_dir() {
            return None;
        }
    }
    path.canonicalize().ok()
}

/// A proc-macro can enumerate a directory without leaving its membership in
/// dep-info. Unlike a linker search tree, even an empty subdirectory counts.
fn watched_directory_digest(dir: &Path, evidence: &mut WatchEvidence) -> Option<String> {
    let before = fs::symlink_metadata(dir).ok()?;
    if !before.is_dir() {
        return None;
    }
    evidence.record(dir, &before)?;
    let mut entries = fs::read_dir(dir).ok()?.collect::<io::Result<Vec<_>>>().ok()?;
    entries.sort_unstable_by_key(fs::DirEntry::file_name);
    let mut h = Hasher::derive_key("forge store v2 watched directory");
    for entry in entries {
        h.field(entry.file_name().as_encoded_bytes());
        let path = entry.path();
        let md = entry.metadata().ok()?;
        if md.is_dir() {
            h.field("dir");
            h.field(watched_directory_digest(&path, evidence)?);
        } else if md.is_file() {
            evidence.record(&path, &md)?;
            h.field("file");
            h.field(file_sha(&path)?);
            if artifact_stamp(&fs::symlink_metadata(&path).ok()?) != artifact_stamp(&md) {
                return None;
            }
        } else {
            // Neither skip links and special files nor follow cycles.
            return None;
        }
    }
    if artifact_stamp(&fs::symlink_metadata(dir).ok()?) != artifact_stamp(&before) {
        return None;
    }
    Some(h.hex())
}

/// Keep the exact inputs used for lookup, not a second snapshot taken
/// when rustc starts: a single-flight wait can separate those two events.
struct BuildScriptInputs {
    out: PathBuf,
    manifest_dir: Option<String>,
    fields: Vec<String>,
    local_stamp: String,
}

impl BuildScriptInputs {
    fn revalidate(&self, paths: &Paths, compile_started: Option<SystemTime>) -> Result<(), &'static str> {
        let current = build_script_inputs(&self.out, paths, self.manifest_dir.as_deref(), compile_started).ok_or("untracked build input")?;
        if current.fields != self.fields || current.local_stamp != self.local_stamp {
            return Err("build script inputs changed during the build");
        }
        Ok(())
    }
}

/// The fields after the OUT_DIR digest in K1. Check all watches before
/// walking any tree, including OUT_DIR itself.
fn build_script_inputs(out: &Path, paths: &Paths, manifest_dir: Option<&str>, compile_started: Option<SystemTime>) -> Option<BuildScriptInputs> {
    let unit_dir = out.parent()?;
    let mut evidence = WatchEvidence {
        stamps: Hasher::derive_key("forge local build script watches"),
        compile_started,
    };
    let mut fields = Vec::new();
    let mut watches = BTreeSet::new();
    let mut found = false;
    for output in ["run/stdout", "output"] {
        let path = unit_dir.join(output);
        match fs::symlink_metadata(&path) {
            Ok(md) if md.is_file() => found = true,
            Err(e) if e.kind() == io::ErrorKind::NotFound => {
                fields.push(String::new());
                continue;
            }
            _ => return None,
        }
        let mut directives = String::new();
        for line in BufReader::new(fs::File::open(path).ok()?).lines() {
            let line = line.ok()?;
            // Cargo trims Unicode whitespace too (`str::trim`), not just ASCII.
            let Some(directive) = line.trim_start().strip_prefix("cargo:") else { continue };
            let instruction = directive.strip_prefix(':').unwrap_or(directive);
            if let Some(watch) = instruction.strip_prefix("rerun-if-changed=") {
                watches.insert(watch.trim_end().to_owned());
            } else if !instruction.starts_with("rerun-if-env-changed=") {
                // Linker arguments and other directives can depend on their order.
                directives.push_str(&line);
                directives.push('\n');
            }
        }
        fields.push(paths.norm(&directives).into_owned());
    }
    // An empty transcript is valid. Without either layout we cannot know
    // whether the script declared any watches.
    if !found {
        return None;
    }
    // Cargo runs build.rs in the package, not necessarily rustc's cwd.
    let mut directories = Vec::new();
    for watch in watches {
        let path = Path::new(&watch);
        let path = if path.is_absolute() { path.to_owned() } else { Path::new(manifest_dir?).join(path) };
        let md = fs::symlink_metadata(&path).ok()?;
        if md.is_file() {
            evidence.record(&path, &md)?;
            continue;
        }
        if !md.is_dir() {
            return None;
        }
        directories.push((paths.norm_workspace(&watch).into_owned(), watched_directory_root(&path)?));
    }
    if !directories.is_empty() {
        // A watch such as `.` can include the build in progress. Pruning
        // outputs would silently change the membership Cargo asked us to track.
        for output in [Path::new(&paths.target_dir), Path::new(&paths.out_dir), out] {
            let output = output.canonicalize().ok()?;
            if directories.iter().any(|(_, dir)| output.starts_with(dir) || dir.starts_with(&output)) {
                return None;
            }
        }
    }
    // An absolute workspace watch can sort on either side of an external
    // watch in different checkouts. Order the normalized records, not paths.
    let mut records = Vec::with_capacity(directories.len());
    for (name, dir) in directories {
        records.push((name, watched_directory_digest(&dir, &mut evidence)?));
    }
    records.sort_unstable();
    for (name, digest) in records {
        fields.push("rerun-if-changed".into());
        fields.push(name);
        fields.push(digest);
    }
    Some(BuildScriptInputs {
        out: out.to_owned(),
        manifest_dir: manifest_dir.map(str::to_owned),
        fields,
        local_stamp: evidence.stamps.hex(),
    })
}

/// Is `inv` a compiler invocation launched by a running build script into its
/// own `OUT_DIR` (such as a compiler feature probe)?
///
/// While a build script is still running, Cargo has not written its finished
/// transcript (`output` or `run/stdout`) yet, and on a rebuild that file still
/// holds the previous run's transcript. Cargo itself never compiles a package
/// crate with `--out-dir` inside `OUT_DIR`. Requiring no external crates or
/// crate search directories ensures no proc-macro can run and silently depend
/// on `rerun-if-changed` directory watches.
fn is_build_script_probe(inv: &Invocation, cwd: &str, out_dir: &str, paths: &Paths) -> bool {
    if paths.target_dir.is_empty()
        || !inv.externs.is_empty()
        || !inv.dep_dirs.is_empty()
        || !inv.search_dirs.iter().all(|(kind, _)| matches!(*kind, "native" | "framework"))
    {
        return false;
    }
    let cwd = Path::new(cwd);
    let (Ok(target), Ok(build_out), Ok(rustc_out)) = (
        fs::canonicalize(cwd.join(&paths.target_dir)),
        fs::canonicalize(cwd.join(out_dir)),
        fs::canonicalize(cwd.join(inv.out_dir)),
    ) else {
        return false;
    };
    build_out != target
        && build_out.starts_with(&target)
        && build_out.file_name() == Some(OsStr::new("out"))
        && rustc_out.starts_with(&build_out)
}

/// Existing files named in a flag's value (`link-arg=-Wl,-T,script.ld`,
/// `profile-use=/x/merged.profdata`, ...).
fn mentioned_files<'a>(value: &'a str, cwd: &'a Path) -> impl Iterator<Item = PathBuf> + 'a {
    value
        .split([',', '='])
        .flat_map(|piece| piece.split_whitespace().chain(piece.contains(char::is_whitespace).then_some(piece)))
        .flat_map(|piece| [Some(piece), piece.strip_prefix("-T")])
        .flatten()
        .filter(|piece| piece.contains(['/', '\\', '.']) && !piece.starts_with('-'))
        .map(move |p| cwd.join(p))
        .filter(|p| p.is_file())
}

fn unquote(arg: &str) -> &str {
    arg.strip_prefix('"').and_then(|s| s.strip_suffix('"')).unwrap_or(arg)
}

fn msvc_definition_file(arg: &str) -> Option<&str> {
    let arg = unquote(arg);
    let prefix = arg.get(..5)?;
    (prefix.eq_ignore_ascii_case("/def:") || prefix.eq_ignore_ascii_case("-def:"))
        .then(|| unquote(&arg[5..]))
}

fn id_file(artifact: &Path) -> PathBuf {
    let name = artifact.file_name().unwrap_or_default();
    artifact.parent().unwrap_or(Path::new(".")).join(".forge-ids").join(name)
}

fn manifest_reader_file(artifact: &Path) -> PathBuf {
    let mut name = artifact.file_name().unwrap_or_default().to_os_string();
    name.push(".manifest-reader");
    artifact.parent().unwrap_or(Path::new(".")).join(".forge-ids").join(name)
}

fn impure_macro_file(artifact: &Path) -> PathBuf {
    let mut name = artifact.file_name().unwrap_or_default().to_os_string();
    name.push(".impure-macro");
    artifact.parent().unwrap_or(Path::new(".")).join(".forge-ids").join(name)
}

fn proc_macro_marker_file(artifact: &Path) -> PathBuf {
    let mut name = artifact.file_name().unwrap_or_default().to_os_string();
    name.push(".proc-macro");
    artifact.parent().unwrap_or(Path::new(".")).join(".forge-ids").join(name)
}

fn retire_artifact_records(artifact: &Path) {
    let _ = fs::remove_file(id_file(artifact));
    let _ = fs::remove_file(manifest_reader_file(artifact));
    let _ = fs::remove_file(impure_macro_file(artifact));
    let _ = fs::remove_file(proc_macro_marker_file(artifact));
}

fn retire_warm_incr_records(inv: &Invocation) {
    let stem = inv.output_stem();
    retire_artifact_records(&inv.out_dir.join(format!("lib{stem}.rmeta")));
    retire_artifact_records(&inv.out_dir.join(format!("lib{stem}.rlib")));
    if inv.crate_types.iter().any(|t| matches!(*t, "proc-macro" | "dylib")) {
        for name in [
            format!("lib{stem}.dylib"),
            format!("lib{stem}.so"),
            format!("{stem}.dll"),
            format!("lib{stem}.dll"),
        ] {
            retire_artifact_records(&inv.out_dir.join(name));
        }
    }
}

fn write_warm_incr_records(inv: &Invocation, path: &Path, stamp: Option<&str>) {
    write_warm_incr_id_with_stamp(path, stamp);
    write_manifest_reader_stamp_only(path, inv.loads_manifest_reader(), stamp);
    write_impure_macro_stamp_only(path, inv.loads_impure_macro(), stamp);
}

fn is_rlib_or_rmeta(path: &Path) -> bool {
    path.extension()
        .and_then(|x| x.to_str())
        .is_some_and(|x| x == "rlib" || x == "rmeta")
}

fn is_dylib_path(path: &Path) -> bool {
    path.extension()
        .and_then(|x| x.to_str())
        .is_some_and(|x| x == "dylib" || x == "so" || x == "dll")
}

fn file_reads_manifest(path: &Path) -> bool {
    let Ok(data) = fs::read(path) else {
        return true;
    };
    contains(&data, b"CARGO_MANIFEST_")
}

fn dylib_matches_crate(path: &Path, crate_name: &str) -> bool {
    let Some(stem) = path.file_stem().and_then(|s| s.to_str()) else {
        return false;
    };
    let rest = stem.strip_prefix("lib").unwrap_or(stem);
    rest == crate_name || rest.strip_prefix(crate_name).is_some_and(|tail| tail.starts_with('-'))
}

fn is_own_output_dylib(path: &Path, own_stem: &str) -> bool {
    let Some(stem) = path.file_stem().and_then(|s| s.to_str()) else {
        return false;
    };
    let rest = stem.strip_prefix("lib").unwrap_or(stem);
    rest == own_stem
}

/// Records whether a compiled or restored extern-able artifact (`.rlib`,
/// `.rmeta`, or `.so`/`.dylib`/`.dll`) reads `CARGO_MANIFEST_*` directly or
/// transitively depends on a manifest-reading proc-macro.
fn write_manifest_reader_with_stamp(
    artifact: &Path,
    reads: bool,
    sha: &str,
    stamp: Option<&str>,
    data: Option<&[u8]>,
) {
    let dylib = is_dylib_path(artifact);
    if !is_rlib_or_rmeta(artifact) && !dylib {
        return;
    }
    let combined = reads
        || (dylib
            && match data {
                Some(bytes) => contains(bytes, b"CARGO_MANIFEST_"),
                None => file_reads_manifest(artifact),
            });
    let record = match stamp {
        Some(st) => format!("2\t{}\t{sha}\t{st}\n", combined as u8),
        None => format!("2\t{}\t{sha}\n", combined as u8),
    };
    let _ = write_artifact_record(&manifest_reader_file(artifact), &record);
}

/// Records a stamp-keyed manifest-reader marker without hashing artifact bytes
/// (used by warm-incremental libraries).
fn write_manifest_reader_stamp_only(artifact: &Path, reads: bool, stamp: Option<&str>) {
    let dylib = is_dylib_path(artifact);
    if !is_rlib_or_rmeta(artifact) && !dylib {
        return;
    }
    let Some(st) = stamp else {
        let _ = fs::remove_file(manifest_reader_file(artifact));
        return;
    };
    let combined = reads || (dylib && file_reads_manifest(artifact));
    let _ = write_artifact_record(&manifest_reader_file(artifact), &format!("2\t{}\t-\t{st}\n", combined as u8));
}

/// Reads the verified manifest-reader bit recorded by Forge for an extern-able
/// artifact (`.rlib`, `.rmeta`, or `.so`/`.dylib`/`.dll`). Returns `None` when
/// absent or stale so callers fall back conservatively.
fn cached_manifest_reader(artifact: &Path) -> Option<bool> {
    let started = SystemTime::now();
    let text = fs::read_to_string(manifest_reader_file(artifact)).ok()?;
    let rest = text.trim_end().strip_prefix("2\t")?;
    let mut parts = rest.split('\t');
    let flag = match parts.next()? {
        "0" => false,
        "1" => true,
        _ => return None,
    };
    let recorded_sha = parts.next()?;
    let recorded_stamp = parts.next();
    if parts.next().is_some() {
        return None;
    }
    if let Some(recorded_stamp) = recorded_stamp
        && settled_extern_stamp(artifact, started).as_deref() == Some(recorded_stamp)
    {
        return Some(flag);
    }
    if recorded_sha != "-" && file_sha(artifact).as_deref() == Some(recorded_sha) {
        return Some(flag);
    }
    None
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum DylibScan {
    Other,
    Pure,
    Impure,
}

fn write_proc_macro_marker(artifact: &Path, is_pm: bool, stamp: Option<&str>) {
    if let Some(st) = stamp {
        let _ = write_artifact_record(&proc_macro_marker_file(artifact), &format!("1\t{}\t{st}\n", is_pm as u8));
    }
}

/// Reads an existing `2\t<flag>\t<sha>` sidecar flag when its recorded SHA
/// already matches `sha`, avoiding a redundant full-file dylib read when
/// refreshing stamps after hardlinking.
fn existing_impure_flag_for_sha(artifact: &Path, sha: &str) -> Option<bool> {
    let text = fs::read_to_string(impure_macro_file(artifact)).ok()?;
    let rest = text.trim_end().strip_prefix("2\t")?;
    let mut parts = rest.split('\t');
    let flag = match parts.next()? {
        "0" => false,
        "1" => true,
        _ => return None,
    };
    let recorded_sha = parts.next()?;
    (recorded_sha == sha).then_some(flag)
}

/// Records whether a compiled or restored extern-able artifact (`.rlib`,
/// `.rmeta`, or `.so`/`.dylib`/`.dll`) is an impure proc-macro dylib or
/// transitively depends on one.
fn write_impure_macro_with_stamp(
    artifact: &Path,
    dep: ImpureDep,
    sha: &str,
    stamp: Option<&str>,
    data: Option<&[u8]>,
) {
    let dylib = is_dylib_path(artifact);
    if !is_rlib_or_rmeta(artifact) && !dylib {
        return;
    }
    if dep == ImpureDep::FallbackImpure && !dylib {
        return;
    }
    let own_impure = if !dylib {
        false
    } else if let Some(bytes) = data {
        let is_pm = crate::macro_scan::is_proc_macro_dylib_bytes(bytes);
        write_proc_macro_marker(artifact, is_pm, stamp);
        is_pm && crate::macro_scan::dylib_is_impure(bytes)
    } else if let Some(prev) = existing_impure_flag_for_sha(artifact, sha) {
        prev
    } else {
        fs::read(artifact).ok().is_some_and(|bytes| {
            let is_pm = crate::macro_scan::is_proc_macro_dylib_bytes(&bytes);
            write_proc_macro_marker(artifact, is_pm, stamp);
            is_pm && crate::macro_scan::dylib_is_impure(&bytes)
        })
    };
    if dep == ImpureDep::FallbackImpure && !own_impure {
        return;
    }
    let combined = dep.is_verified_impure() || own_impure;
    let record = match stamp {
        Some(st) => format!("2\t{}\t{sha}\t{st}\n", combined as u8),
        None => format!("2\t{}\t{sha}\n", combined as u8),
    };
    let _ = write_artifact_record(&impure_macro_file(artifact), &record);
}

/// Records a stamp-keyed impure-macro marker without hashing artifact bytes
/// (used by warm-incremental libraries).
fn write_impure_macro_stamp_only(artifact: &Path, dep: ImpureDep, stamp: Option<&str>) {
    let dylib = is_dylib_path(artifact);
    if !is_rlib_or_rmeta(artifact) && !dylib {
        return;
    }
    if dep == ImpureDep::FallbackImpure && !dylib {
        let _ = fs::remove_file(impure_macro_file(artifact));
        return;
    }
    let Some(st) = stamp else {
        let _ = fs::remove_file(impure_macro_file(artifact));
        return;
    };
    let own_impure = if !dylib {
        false
    } else {
        fs::read(artifact).ok().is_some_and(|bytes| {
            let is_pm = crate::macro_scan::is_proc_macro_dylib_bytes(&bytes);
            write_proc_macro_marker(artifact, is_pm, Some(st));
            is_pm && crate::macro_scan::dylib_is_impure(&bytes)
        })
    };
    if dep == ImpureDep::FallbackImpure && !own_impure {
        let _ = fs::remove_file(impure_macro_file(artifact));
        return;
    }
    let combined = dep.is_verified_impure() || own_impure;
    let _ = write_artifact_record(&impure_macro_file(artifact), &format!("2\t{}\t-\t{st}\n", combined as u8));
}

/// Reads the verified impure-macro bit recorded by Forge for an extern-able
/// artifact. Returns `None` when absent or stale so callers fall back
/// conservatively.
fn cached_impure_macro(artifact: &Path) -> Option<bool> {
    let started = SystemTime::now();
    let text = fs::read_to_string(impure_macro_file(artifact)).ok()?;
    let rest = text.trim_end().strip_prefix("2\t")?;
    let mut parts = rest.split('\t');
    let flag = match parts.next()? {
        "0" => false,
        "1" => true,
        _ => return None,
    };
    let recorded_sha = parts.next()?;
    let recorded_stamp = parts.next();
    if parts.next().is_some() {
        return None;
    }
    let verified = if let Some(recorded_stamp) = recorded_stamp
        && settled_extern_stamp(artifact, started).as_deref() == Some(recorded_stamp)
    {
        true
    } else {
        recorded_sha != "-" && file_sha(artifact).as_deref() == Some(recorded_sha)
    };
    if !verified {
        return None;
    }
    Some(flag)
}

/// Classifies a dylib via static binary inspection, caching the result
/// alongside `.forge-ids`. Returns `DylibScan::Other` (uncached) on transient
/// read errors such as `ENOENT` so missing files never falsely flag a unit as
/// impure.
fn scan_dylib_cached(path: &Path) -> DylibScan {
    let started = SystemTime::now();
    let cache = impure_macro_file(path);
    if let Ok(text) = fs::read_to_string(&cache) {
        let trimmed = text.trim_end();
        if let Some(rest) = trimmed.strip_prefix("1\t")
            && let Some(cur_stamp) = settled_extern_stamp(path, started)
        {
            let mut parts = rest.split('\t');
            if let (Some(code), Some(_recorded_sha), Some(recorded_stamp), None) =
                (parts.next(), parts.next(), parts.next(), parts.next())
                && recorded_stamp == cur_stamp
            {
                match code {
                    "0" => return DylibScan::Other,
                    "1" => return DylibScan::Impure,
                    "2" => return DylibScan::Pure,
                    _ => {}
                }
            }
        } else if trimmed.starts_with("2\t")
            && let Some(flag) = cached_impure_macro(path)
        {
            if flag {
                return DylibScan::Impure;
            }
            return if is_proc_macro_dylib_fast(path) {
                DylibScan::Pure
            } else {
                DylibScan::Other
            };
        }
    }
    let Ok((data, stamp)) = read_with_stamp(path) else {
        return DylibScan::Other;
    };
    let sha = hash::hex_of(&data);
    let is_pm = crate::macro_scan::is_proc_macro_dylib_bytes(&data);
    let (scan, code) = if !is_pm {
        (DylibScan::Other, "0")
    } else if crate::macro_scan::dylib_is_impure(&data) {
        (DylibScan::Impure, "1")
    } else {
        (DylibScan::Pure, "2")
    };
    if let Some(st) = stamp {
        let _ = write_artifact_record(&cache, &format!("1\t{code}\t{sha}\t{st}\n"));
    }
    scan
}

/// Checks whether a proc-macro dylib has impure capabilities via static binary
/// inspection.
fn dylib_is_impure_cached(path: &Path) -> bool {
    scan_dylib_cached(path) == DylibScan::Impure
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct SideEffectStamp {
    len: u64,
    mtime_nanos: u128,
    #[cfg(unix)]
    ctime_nanos: i128,
    #[cfg(unix)]
    ino: u64,
}

impl SideEffectStamp {
    fn from_metadata(md: &fs::Metadata) -> Self {
        let mtime_nanos = md
            .modified()
            .ok()
            .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
            .map_or(0, |d| d.as_nanos());
        #[cfg(unix)]
        {
            use std::os::unix::fs::MetadataExt;
            let ctime_nanos = (md.ctime() as i128) * 1_000_000_000 + (md.ctime_nsec() as i128);
            Self { len: md.len(), mtime_nanos, ctime_nanos, ino: md.ino() }
        }
        #[cfg(not(unix))]
        {
            Self { len: md.len(), mtime_nanos }
        }
    }
}

const MAX_TARGET_SIDE_EFFECT_ENTRIES: usize = 4096;
const MAX_TARGET_SIDE_EFFECT_DEPTH: usize = 6;

struct TargetFileScan {
    files: HashMap<PathBuf, SideEffectStamp>,
    truncated: bool,
}

/// Lightweight before/after snapshot used on compilation misses for crates
/// whose direct `--extern` list includes a proc-macro dylib, detecting
/// untracked side-effect writes into non-Cargo subdirectories of `target/`
/// (for example, stripped or Windows MSVC proc-macros that only call
/// `std::fs::write` without distinct OS imports).
///
/// Only skips storing the current unit when mutations are observed, without
/// persisting blame onto any proc-macro dylib, so parallel builds or sibling
/// tools writing into `target/` can never poison pure proc-macros. Never walks
/// `CARGO_MANIFEST_DIR` so background editors, IDE indices, or WAL files in
/// the checkout can never cause false positives.
struct SideEffectSnapshot {
    target_dir: PathBuf,
    out_dir: PathBuf,
    target_files: HashMap<PathBuf, SideEffectStamp>,
}

fn is_standard_cargo_target_entry(name: &OsStr, path: &Path, out_dir: &Path) -> bool {
    if out_dir.starts_with(path) {
        return true;
    }
    if let Some(s) = name.to_str()
        && (matches!(
            s,
            "debug"
                | "release"
                | "doc"
                | "package"
                | "tmp"
                | "CACHEDIR.TAG"
                | ".rustc_info.json"
                | ".cargo-lock"
                | ".cargo-build-lock"
                | "cargo-timings"
                | "rls"
                | ".forge-ids"
        ) || s.starts_with("flycheck")
            || s.starts_with(".forge-")
            || s.starts_with(".rustc"))
    {
        return true;
    }
    if path.is_dir() {
        if path.join(".fingerprint").is_dir()
            || path.join("deps").is_dir()
            || path.join(".cargo-lock").is_file()
            || path.join(".cargo-build-lock").is_file()
        {
            return true;
        }
        // Cross-target directories (e.g. `target/wasm32-unknown-unknown/debug/.fingerprint`).
        if let Ok(rd) = fs::read_dir(path) {
            for entry in rd.flatten().take(16) {
                let child = entry.path();
                if child.is_dir()
                    && (child.join(".fingerprint").is_dir()
                        || child.join("deps").is_dir()
                        || child.join(".cargo-lock").is_file()
                        || child.join(".cargo-build-lock").is_file())
                {
                    return true;
                }
            }
        }
    }
    false
}

fn walk_target_side_effect_dir(
    root: &Path,
    max_depth: usize,
    max_entries: usize,
    out: &mut HashMap<PathBuf, SideEffectStamp>,
    truncated: &mut bool,
) {
    let mut stack: Vec<(PathBuf, usize)> = vec![(root.to_path_buf(), 0)];
    while let Some((dir, depth)) = stack.pop() {
        if *truncated || depth > max_depth {
            continue;
        }
        let Ok(rd) = fs::read_dir(&dir) else { continue };
        for entry in rd.flatten() {
            let name = entry.file_name();
            if let Some(s) = name.to_str()
                && matches!(s, ".git" | ".forge-ids")
            {
                continue;
            }
            let path = entry.path();
            let Ok(md) = fs::symlink_metadata(&path) else { continue };
            if md.is_dir() {
                if depth < max_depth {
                    stack.push((path, depth + 1));
                }
            } else if md.is_file() {
                if out.len() >= max_entries {
                    *truncated = true;
                    return;
                }
                out.insert(path, SideEffectStamp::from_metadata(&md));
            }
        }
    }
}

fn scan_non_cargo_target_files(target_dir: &Path, out_dir: &Path, max_entries: usize) -> TargetFileScan {
    let mut files = HashMap::new();
    let mut truncated = false;
    let Ok(rd) = fs::read_dir(target_dir) else {
        return TargetFileScan { files, truncated };
    };
    for entry in rd.flatten() {
        if truncated {
            break;
        }
        let path = entry.path();
        if is_standard_cargo_target_entry(&entry.file_name(), &path, out_dir) {
            continue;
        }
        let Ok(md) = fs::symlink_metadata(&path) else { continue };
        if md.is_dir() {
            walk_target_side_effect_dir(&path, MAX_TARGET_SIDE_EFFECT_DEPTH, max_entries, &mut files, &mut truncated);
        } else if md.is_file() {
            if files.len() >= max_entries {
                truncated = true;
                break;
            }
            files.insert(path, SideEffectStamp::from_metadata(&md));
        }
    }
    TargetFileScan { files, truncated }
}

fn is_proc_macro_dylib_fast(path: &Path) -> bool {
    let started = SystemTime::now();
    if let Some(cur_stamp) = settled_extern_stamp(path, started) {
        if let Ok(text) = fs::read_to_string(proc_macro_marker_file(path))
            && let Some(rest) = text.trim_end().strip_prefix("1\t")
            && let Some((flag, recorded_stamp)) = rest.split_once('\t')
            && recorded_stamp == cur_stamp
        {
            match flag {
                "0" => return false,
                "1" => return true,
                _ => {}
            }
        }
        if let Ok(text) = fs::read_to_string(impure_macro_file(path))
            && let Some(rest) = text.trim_end().strip_prefix("1\t")
        {
            let mut parts = rest.split('\t');
            if let (Some(code), Some(_sha), Some(recorded_stamp), None) =
                (parts.next(), parts.next(), parts.next(), parts.next())
                && recorded_stamp == cur_stamp
            {
                match code {
                    "0" => return false,
                    "1" | "2" => return true,
                    _ => {}
                }
            }
        }
    }
    let Ok((data, stamp)) = read_with_stamp(path) else { return false };
    let is_pm = crate::macro_scan::is_proc_macro_dylib_bytes(&data);
    write_proc_macro_marker(path, is_pm, stamp.as_deref());
    is_pm
}

impl SideEffectSnapshot {
    fn capture(inv: &Invocation, target_dir: &Path) -> Option<Self> {
        let has_direct_pm = inv.externs.iter().any(|e| {
            e.path
                .map(Path::new)
                .is_some_and(|p| is_dylib_path(p) && is_proc_macro_dylib_fast(p))
        });
        if !has_direct_pm {
            return None;
        }
        let before = scan_non_cargo_target_files(target_dir, inv.out_dir, MAX_TARGET_SIDE_EFFECT_ENTRIES);
        if before.truncated {
            // Avoid cap-shift false positives if non-Cargo target/ subdirs
            // already hold more than MAX_TARGET_SIDE_EFFECT_ENTRIES files.
            return None;
        }
        Some(Self {
            target_dir: target_dir.to_path_buf(),
            out_dir: inv.out_dir.to_path_buf(),
            target_files: before.files,
        })
    }

    fn detect_mutations(&self) -> bool {
        let after = scan_non_cargo_target_files(&self.target_dir, &self.out_dir, MAX_TARGET_SIDE_EFFECT_ENTRIES);
        if after.truncated {
            // `before` was complete (<= MAX_TARGET_SIDE_EFFECT_ENTRIES), so
            // overflow on `after` proves new files were created.
            return true;
        }
        after
            .files
            .into_iter()
            .any(|(path, stamp)| self.target_files.get(&path) != Some(&stamp))
    }
}

/// Proactively unlinks any existing output file in `out_dir` matching `stem`
/// that is read-only (`mode & 0o222 == 0`) or shared via hardlink (`nlink > 1`)
/// before invoking `rustc`, preventing `EACCES` or in-place truncation.
fn unlink_readonly_or_shared_outputs(out_dir: &Path, stem: &str) {
    #[cfg(unix)]
    {
        use std::os::unix::fs::{MetadataExt, PermissionsExt};
        let Ok(rd) = fs::read_dir(out_dir) else { return };
        for entry in rd.flatten() {
            let name = entry.file_name();
            let name = name.to_string_lossy();
            let rest = name
                .strip_prefix("lib")
                .and_then(|n| n.strip_prefix(stem))
                .or_else(|| name.strip_prefix(stem));
            let ours = rest.is_some_and(|r| r.is_empty() || r.starts_with('.'))
                && !name.contains(".forge-tmp-");
            if !ours {
                continue;
            }
            let path = entry.path();
            if let Ok(md) = fs::symlink_metadata(&path)
                && md.is_file()
                && (md.nlink() > 1 || (md.permissions().mode() & 0o222) == 0)
            {
                let _ = fs::remove_file(&path);
            }
        }
    }
    #[cfg(not(unix))]
    {
        let _ = (out_dir, stem);
    }
}

/// Computes the newest `mtime` across all `--extern` dependency files and any
/// sibling `.rmeta` files (Cargo tracks a library dependency's unit `mtime` as
/// `max(rlib, rmeta)`).
#[cfg(unix)]
fn max_extern_mtime(externs: &[Extern<'_>]) -> Option<SystemTime> {
    let mut max_ts: Option<SystemTime> = None;
    let mut observe = |path: &Path| {
        if let Ok(ts) = fs::metadata(path).and_then(|md| md.modified()) {
            max_ts = Some(match max_ts {
                Some(prev) => prev.max(ts),
                None => ts,
            });
        }
    };
    for e in externs {
        let Some(raw) = e.path else { continue };
        let p = Path::new(raw);
        observe(p);
        if p.extension().and_then(|x| x.to_str()).is_some_and(|x| x.eq_ignore_ascii_case("rlib")) {
            let rmeta = p.with_extension("rmeta");
            observe(&rmeta);
        }
    }
    max_ts
}

/// Checks whether a proc-macro or Rust dylib mentions `CARGO_MANIFEST_`,
/// caching the boolean result alongside `.forge-ids` keyed on the dylib's Unix
/// identity stamp so workspace crate edits do not re-read tens of megabytes of
/// proc-macro dylibs. Respects valid Forge `2\t` combined sidecars without
/// overwriting them.
fn dylib_reads_manifest(path: &Path) -> bool {
    let started = SystemTime::now();
    let cache = manifest_reader_file(path);
    if let Ok(text) = fs::read_to_string(&cache) {
        let trimmed = text.trim_end();
        if let Some(rest) = trimmed.strip_prefix("1\t")
            && let Some(cur_stamp) = settled_extern_stamp(path, started)
            && let Some((flag, recorded_stamp)) = rest.split_once('\t')
            && recorded_stamp == cur_stamp
        {
            match flag {
                "0" => return false,
                "1" => return true,
                _ => {}
            }
        } else if trimmed.starts_with("2\t")
            && let Some(flag) = cached_manifest_reader(path)
        {
            return flag;
        }
    }
    let Ok((data, stamp)) = read_with_stamp(path) else {
        return true;
    };
    let reads = contains(&data, b"CARGO_MANIFEST_");
    if let Some(st) = stamp {
        let _ = write_artifact_record(&cache, &format!("1\t{}\t{st}\n", reads as u8));
    }
    reads
}

fn stamp(md: &fs::Metadata) -> String {
    let mtime = md.modified().ok().and_then(|t| t.duration_since(UNIX_EPOCH).ok()).map(|d| d.as_nanos()).unwrap_or(0);
    format!("{}\t{mtime}", md.len())
}

/// Publish a small per-artifact record. Its final name can occupy the
/// entire filesystem component, so stage it under an independent name.
pub(crate) fn write_artifact_record(path: &Path, text: &str) -> io::Result<()> {
    let (tmp, mut file) = loop {
        let tmp = store::temp_sibling(path);
        if tmp == path { continue; }
        match store::with_parent(&tmp, || fs::File::create_new(&tmp)) {
            Ok(file) => break (tmp, file),
            Err(e) if e.kind() == io::ErrorKind::AlreadyExists => continue,
            Err(e) => return Err(e),
        }
    };
    let result = file.write_all(text.as_bytes());
    drop(file);
    let result = result.and_then(|_| fs::rename(&tmp, path));
    if result.is_err() {
        let _ = fs::remove_file(tmp);
    }
    result
}

/// Stable per-file identity stamp from `fs::Metadata` (Unix only; use
/// [`extern_stamp_path`] / [`settled_extern_stamp`] for cross-platform Unix +
/// Windows `FileIdentity` stamps).
pub(crate) fn extern_stamp(md: &fs::Metadata) -> Option<String> {
    #[cfg(unix)]
    {
        store::FileIdentity::from_metadata(md).map(|id| id.stamp_string())
    }
    #[cfg(not(unix))]
    {
        let _ = md;
        None
    }
}

/// Stable per-file identity stamp on Unix (`dev:ino:len:mtime:ctime`) and
/// Windows (`vol:fileid128:len:lastwrite:changetime`). Unix `st_ctime` cannot
/// be backdated by user space; Windows NTFS/ReFS `ChangeTime` catches ordinary
/// file rewrites and mtime-preserving copies (without defending against
/// adversarial `FILE_WRITE_ATTRIBUTES` updates via `FILE_BASIC_INFO`).
#[cfg(test)]
fn extern_stamp_path(path: &Path) -> Option<String> {
    store::FileIdentity::from_path(path).map(|id| id.stamp_string())
}

fn extern_stamp_path_with_metadata(path: &Path, md: &fs::Metadata) -> Option<String> {
    store::FileIdentity::from_path_with_metadata(path, md).map(|id| id.stamp_string())
}

fn settled_extern_stamp(path: &Path, at: SystemTime) -> Option<String> {
    let id = store::FileIdentity::from_path(path)?;
    id.settled(at).then(|| id.stamp_string())
}

fn settled_extern_stamp_with_metadata(path: &Path, md: &fs::Metadata, at: SystemTime) -> Option<String> {
    let id = store::FileIdentity::from_path_with_metadata(path, md)?;
    id.settled(at).then(|| id.stamp_string())
}

/// Reads `path` and returns its bytes together with a verified stamp taken
/// from the same open file descriptor when the path still points to it.
pub(crate) fn read_with_stamp(path: &Path) -> io::Result<(Vec<u8>, Option<String>)> {
    let (data, stamp, _) = read_with_stamp_and_metadata(path)?;
    Ok((data, stamp))
}

/// Like [`read_with_stamp`], also returning the verified regular-file metadata
/// (checked against `symlink_metadata`) for race-safe hard-link-back on ingest.
fn read_with_stamp_and_metadata(path: &Path) -> io::Result<(Vec<u8>, Option<String>, Option<fs::Metadata>)> {
    let mut file = fs::File::open(path)?;
    let md = file.metadata()?;
    #[cfg(unix)]
    let id_before = store::FileIdentity::from_metadata(&md);
    #[cfg(not(unix))]
    let id_before = store::FileIdentity::from_file(&file);
    let mut data = Vec::with_capacity(md.len() as usize);
    file.read_to_end(&mut data)?;
    let stamp = id_before
        .filter(|id| data.len() as u64 == id.len && store::FileIdentity::from_path(path) == Some(*id))
        .map(|id| id.stamp_string());
    #[cfg(unix)]
    let expected_md = (stamp.is_some()
        && md.is_file()
        && fs::symlink_metadata(path).is_ok_and(|now| now.is_file() && extern_stamp(&now) == stamp))
        .then_some(md);
    #[cfg(not(unix))]
    let expected_md = None;
    Ok((data, stamp, expected_md))
}

/// Records the identity of a test output file next to it.
#[cfg(test)]
fn write_id(artifact: &Path, k1: &str, sha: &str, complete: bool) {
    let stamp = extern_stamp_path(artifact);
    write_id_with_stamp(artifact, k1, sha, complete, stamp.as_deref());
}

fn write_id_with_stamp(artifact: &Path, k1: &str, sha: &str, complete: bool, stamp: Option<&str>) {
    // The plugin reads the Forge IR directly. Cargo never passes it as
    // --extern, so no downstream wrapper will consult an id for it.
    if artifact.extension().is_some_and(|ext| ext == "forge-lto") {
        return;
    }
    let record = match stamp {
        Some(st) => format!("3\t{sha}\t{k1}\t{}\t{st}\n", complete as u8),
        None => format!("2\t{sha}\t{k1}\t{}\n", complete as u8),
    };
    let _ = write_artifact_record(&id_file(artifact), &record);
}

/// Writes a lightweight `v4` no-content-id record for a warm-incremental
/// output whose K1 and output BLAKE3 hash were intentionally skipped.
fn write_warm_incr_id_with_stamp(artifact: &Path, stamp: Option<&str>) {
    if artifact.extension().is_some_and(|ext| ext == "forge-lto") {
        return;
    }
    let record = match stamp {
        Some(st) => format!("v4\t-\t-\t0\t{st}\n"),
        None => "v4\t-\t-\t0\n".to_string(),
    };
    let _ = write_artifact_record(&id_file(artifact), &record);
}

thread_local! {
    static EXTERN_HASH_COUNT: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    static LAST_OUTPUT_HASH_COUNT: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

fn reset_hash_counts() {
    EXTERN_HASH_COUNT.with(|c| c.set(0));
    LAST_OUTPUT_HASH_COUNT.with(|c| c.set(0));
}

fn take_extern_hash_count() -> usize {
    EXTERN_HASH_COUNT.with(|c| c.replace(0))
}

fn set_last_output_hash_count(n: usize) {
    LAST_OUTPUT_HASH_COUNT.with(|c| c.set(n));
}

fn last_output_hash_count() -> usize {
    LAST_OUTPUT_HASH_COUNT.with(|c| c.get())
}

fn log_hash_stats(ctx: &Ctx, inv: &Invocation, output_hashes: usize, extern_hashes: usize) {
    if std::env::var_os("FORGE_VERBOSE").is_some() {
        session_log(ctx, "hash", inv, 0, 0, &format!("outputs={output_hashes} externs={extern_hashes}"));
    }
}

/// The identity of a file passed as `--extern`, and whether it covers the
/// object code of everything below it.
fn extern_id(artifact: &Path) -> (String, bool) {
    let started = SystemTime::now();
    let id_text = fs::read_to_string(id_file(artifact)).ok();
    if let Some(text) = id_text.as_deref() {
        let trimmed = text.trim_end();
        if let Some(rest) = trimmed.strip_prefix("3\t") {
            let mut parts = rest.split('\t');
            if let (Some(recorded), Some(k1), Some(complete), Some(recorded_stamp), None) =
                (parts.next(), parts.next(), parts.next(), parts.next(), parts.next())
                && settled_extern_stamp(artifact, started).as_deref() == Some(recorded_stamp)
            {
                return (unit_id(k1, recorded), complete == "1");
            }
        } else if trimmed.starts_with("v4\t") {
            // Producer took the warm-incremental fast lane and skipped K1 + output
            // BLAKE3 hashing; hash on demand for this cacheable consumer.
            EXTERN_HASH_COUNT.with(|c| c.set(c.get() + 1));
            let Some(sha) = file_sha(artifact) else { return ("missing".into(), false) };
            return (format!("raw:{sha}"), false);
        }
    }
    EXTERN_HASH_COUNT.with(|c| c.set(c.get() + 1));
    let Some(sha) = file_sha(artifact) else { return ("missing".into(), false) };
    if let Some(text) = id_text.as_deref()
        && let Some(rest) = text.trim_end().strip_prefix("3\t").or_else(|| text.trim_end().strip_prefix("2\t"))
    {
        let mut parts = rest.split('\t');
        if let (Some(recorded), Some(k1), Some(complete)) = (parts.next(), parts.next(), parts.next())
            && recorded == sha
        {
            return (unit_id(k1, &sha), complete == "1");
        }
    }
    (format!("raw:{sha}"), false)
}

fn unit_id(k1: &str, content_sha: &str) -> String {
    let mut h = Hasher::derive_key("forge store v2 unit id");
    h.field(k1);
    h.field(content_sha);
    h.hex()
}

/// K1, dependency completeness, a reason to skip reuse, and the inputs
/// that must still match before publishing under K1.
type Level1Key = (String, bool, Option<&'static str>, Option<BuildScriptInputs>);

fn level1_key(
    ctx: &Ctx,
    inv: &Invocation,
    cwd: &str,
    paths: &Paths,
    env: &BTreeMap<String, String>,
    extra: &[String],
    uses_forge: bool,
) -> Level1Key {
    key_with_items(ctx, inv, cwd, paths, env, extra, uses_forge, None)
}

/// [`level1_key`], and what went into it, input by input, in `items`.
#[allow(clippy::too_many_arguments)]
fn key_with_items(
    ctx: &Ctx,
    inv: &Invocation,
    cwd: &str,
    paths: &Paths,
    env: &BTreeMap<String, String>,
    extra: &[String],
    uses_forge: bool,
    items: Option<&mut Vec<explain::Item>>,
) -> Level1Key {
    let mut h = Hasher::derive_key("forge store v2 unit");
    let mut complete = true;
    let mut uncacheable = None;
    let mut hash_inputs = |h: &mut Hasher, digest: Option<String>| {
        match digest {
            Some(digest) => h.field(digest),
            None => uncacheable = Some("untracked build input"),
        }
    };
    // FORGE_KEY_TRACE=<dir> writes what went into each key, to find out why
    // two builds did not share a unit. `items` gets the same trace, cut at
    // each input.
    let trace_dir = std::env::var_os("FORGE_KEY_TRACE");
    let explain = items.is_some();
    h.trace = (trace_dir.is_some() || explain).then(String::new);
    // Each input, and where its fields start in the trace. A section's
    // name (no dimension) belongs to no input: whatever precedes it is the
    // same whether or not the section has inputs.
    let mut starts: Vec<((&'static str, String, String), usize)> = Vec::new();
    let mut input = |h: &Hasher, what: &dyn Fn() -> (&'static str, String, String)| {
        if explain {
            starts.push((what(), h.trace.as_ref().map_or(0, String::len)));
        }
    };
    let named = |dim, key: &str| (dim, key.to_owned(), String::new());
    let section = || ("", String::new(), String::new());
    input(&h, &|| named("toolchain", "rustc"));
    h.field(&ctx.rustc_id);
    // The plugin only matters to the units it compiles; the others (host
    // code, checks, tests) are shared with LLVM-only builds.
    input(&h, &|| ("backend", "backend".into(), if uses_forge { "forge" } else { "llvm" }.into()));
    h.field(if uses_forge { ctx.backend_id.as_str() } else { "llvm" });
    if inv.is_link() && inv.has_explicit_linker() {
        // Older wrappers could inject a linker over an explicit choice.
        input(&h, &|| named("linker and files", "explicit linker"));
        h.field("explicit-linker");
    }
    input(&h, &|| named("package directory", "rustc's directory"));
    h.field(paths.norm_workspace(cwd).as_bytes());
    let memo = ctx.session.as_deref().map(memo_dir);
    #[derive(Clone, Copy)]
    enum LinkerNext {
        SearchDir,
        SkipDyld,
    }
    let is_dyld_token = |s: &str| {
        ["@rpath", "@loader_path", "@executable_path"]
            .iter()
            .any(|p| s.strip_prefix(p).is_some_and(|rest| rest.is_empty() || rest.starts_with('/')))
    };
    let mut linker_next = None;
    input(&h, &section);
    h.field("args");
    for (flag, value) in &inv.hashed {
        input(&h, &|| explain_flag(flag, value));
        h.field(flag);
        // Only the source: a path in any other flag may reach the output.
        h.field(if *flag == "input" { paths.norm_workspace(value) } else { paths.norm(value) }.as_bytes());
        // A linker script, an object file, a PGO profile or a target
        // specification named by a flag is an input that no dep-info lists.
        if matches!(*flag, "-C" | "--codegen" | "-Z" | "--target") {
            let mut hash_argument = |arg: &str, linker: bool| {
                if linker && let Some(def) = msvc_definition_file(arg) {
                    linker_next = None;
                    hash_inputs(&mut h, file_sha(&Path::new(cwd).join(def)));
                    return;
                }
                for file in mentioned_files(arg, Path::new(cwd)) {
                    hash_inputs(&mut h, file_sha(&file));
                }
                // Search directories and response files only reach the linker.
                if !linker || !inv.is_link() {
                    return;
                }
                let mut handle_token = |piece: &str| {
                    let search_dir = match linker_next.take() {
                        Some(LinkerNext::SearchDir) => Some(piece),
                        Some(LinkerNext::SkipDyld) => return,
                        None if piece == "-L" => {
                            linker_next = Some(LinkerNext::SearchDir);
                            return;
                        }
                        None => piece.strip_prefix("-L"),
                    };
                    if let Some(dir) = search_dir {
                        let dir = unquote(dir);
                        if !dir.is_empty() && !hash_search_dir(&mut h, &Path::new(cwd).join(dir), paths, inv, memo.as_deref(), true) {
                            hash_inputs(&mut h, None);
                        }
                    } else if matches!(piece, "-rpath" | "-install_name" | "-id") {
                        linker_next = Some(LinkerNext::SkipDyld);
                    } else if let Some(rsp) = piece.strip_prefix('@')
                        && !is_dyld_token(piece)
                    {
                        let rsp = unquote(rsp);
                        if !rsp.is_empty() {
                            // Not `@/dev/stdin` or a FIFO, whose reader could wait forever.
                            let rsp = Path::new(cwd).join(rsp);
                            if rsp.is_file()
                                && let Some(sha) = file_sha(&rsp)
                            {
                                h.field(sha);
                            }
                            hash_inputs(&mut h, None);
                        }
                    }
                };
                if let Some(wl) = arg.strip_prefix("-Wl,") {
                    for piece in wl.split(',') {
                        handle_token(piece);
                    }
                } else {
                    handle_token(arg);
                }
            };
            let (option, arg) = value.split_once('=').unwrap_or((value, ""));
            match (*flag, option) {
                ("-C" | "--codegen", "link-arg" | "link_arg") | ("-Z", "pre-link-arg" | "pre_link_arg") => hash_argument(arg, true),
                ("-C" | "--codegen", "link-args" | "link_args") | ("-Z", "pre-link-args" | "pre_link_args") => {
                    for arg in arg.split_whitespace() {
                        hash_argument(arg, true);
                    }
                }
                _ => hash_argument(value, false),
            }
        }
    }
    input(&h, &section);
    h.field("extra");
    for e in extra {
        input(&h, &|| explain_extra(e));
        h.field(paths.norm(e).as_bytes());
    }
    input(&h, &section);
    h.field("externs");
    for e in &inv.externs {
        input(&h, &|| named("dependencies", e.spec));
        h.field(e.spec);
        match &e.path {
            Some(p) => {
                let p = Path::new(p);
                let (id, ok) = extern_id(p);
                complete &= ok;
                h.field(p.file_name().unwrap_or_default().as_encoded_bytes());
                h.field(id);
            }
            None => h.field("-"),
        }
    }
    // Before the search directories: its one pass over the files answers
    // for a `-L native=` of the same directory too.
    let build_out = if let Some(out) = env.get("OUT_DIR") {
        let script = if is_build_script_probe(inv, cwd, out, paths) {
            None
        } else {
            let manifest_dir = env.get("CARGO_MANIFEST_DIR").map(String::as_str);
            let Some(script) = build_script_inputs(Path::new(out), paths, manifest_dir, None) else {
                return (h.hex(), false, Some("untracked build input"), None);
            };
            Some(script)
        };
        // Below the target directory, as the unit spells it: an output that
        // holds the path is then never stored (`compile_with_outcome`).
        let below_target = !paths.target_dir.is_empty()
            && out.strip_prefix(paths.target_dir.as_str()).is_some_and(|rest| rest.starts_with(std::path::is_separator));
        let state = if below_target { memoized_out_dir_state(out, memo.as_deref()) } else { memoized_tree_state(Path::new(out), memo.as_deref()) };
        Some((state, script))
    } else {
        None
    };
    input(&h, &section);
    h.field("search");
    for (kind, path) in &inv.search_dirs {
        input(&h, &|| named("native library dirs", &format!("-L {kind}")));
        h.field(kind);
        h.field(paths.norm(path).as_bytes());
        let dir = Path::new(cwd).join(path);
        if !hash_search_dir(&mut h, &dir, paths, inv, memo.as_deref(), matches!(*kind, "native")) {
            hash_inputs(&mut h, None);
        }
    }
    input(&h, &section);
    h.field("env");
    for (k, v) in env {
        input(&h, &|| explain_env(k, v));
        h.field(k);
        if k == "OUT_DIR" && let Some((state, script)) = &build_out {
            // What the build script generated, and what it told cargo
            // (`cargo:rustc-env=...` reaches rustc as an environment
            // variable that only this output identifies). If rustc consumes
            // a transcript as a source file, dep-info tracks its raw bytes.
            // By content, not by path: see `memoized_out_dir_state`.
            match state.clone() {
                Some((digest, ok)) => {
                    hash_inputs(&mut h, Some(digest));
                    if !ok {
                        hash_inputs(&mut h, None);
                    }
                }
                None => hash_inputs(&mut h, None),
            }
            if let Some(script) = script {
                for field in &script.fields {
                    h.field(field);
                }
            } else {
                h.field("forge:build-script-probe");
            }
        } else if matches!(k.as_str(), "CARGO_MANIFEST_DIR" | "CARGO_MANIFEST_PATH") {
            h.field(paths.norm_workspace(v).as_bytes());
        } else {
            h.field(paths.norm(v).as_bytes());
        }
    }
    let trace = h.trace.take();
    let key = h.hex();
    if let (Some(items), Some(trace)) = (items, &trace) {
        let ends = starts.iter().skip(1).map(|(_, start)| *start).chain([trace.len()]).collect::<Vec<_>>();
        for (((dim, key, shown), start), end) in starts.into_iter().zip(ends).filter(|(((dim, ..), _), _)| !dim.is_empty()) {
            let digest = hash::hex_of(&trace.as_bytes()[start..end])[..16].to_owned();
            items.push(explain::Item { dim, key, digest, shown });
        }
    }
    if let (Some(dir), Some(trace)) = (trace_dir, trace) {
        let _ = fs::write(Path::new(&dir).join(format!("{}{}-{}", inv.crate_name, inv.extra_filename, &key[..12])), trace);
    }
    (key, complete && uncacheable.is_none(), uncacheable, build_out.and_then(|(_, script)| script))
}

/// The dimension, name and shown value (settings only) of an argument of
/// rustc's in the key (see `explain.rs`).
fn explain_flag(flag: &str, value: &str) -> (&'static str, String, String) {
    let named = |dim, key: &str| (dim, key.to_owned(), String::new());
    // A value that may be a path (a target's JSON file, `-C ar=`,
    // `-C llvm-args=`) is a digest only.
    let shown = |dim, key: &str, value: &str| (dim, key.to_owned(), if value.contains(['/', '\\']) { String::new() } else { value.to_owned() });
    // A cfg's value may be a path too: then only its name names it.
    let cfg = |dim, value: &str| named(dim, if value.contains(['/', '\\']) { value.split('=').next().unwrap_or("") } else { value });
    match flag {
        "input" => named("source path", "root source file"),
        "--target" => shown("target", flag, value),
        "--edition" => shown("edition", flag, value),
        "--crate-type" => shown("crate type", flag, value),
        "--test" => named("crate type", flag),
        "--emit" => shown("emit", flag, value),
        "--crate-name" => shown("crate name", flag, value),
        // A feature or cfg is its own input: added or removed, never changed.
        "--cfg" if value.starts_with("feature=") => cfg("features", value),
        "--cfg" => cfg("cfg", value),
        "--check-cfg" => named("check-cfg", flag),
        "-C" | "--codegen" => {
            let (name, setting) = value.split_once('=').unwrap_or((value, ""));
            let key = format!("-C {}", name.replace('_', "-"));
            match key.as_str() {
                "-C metadata" | "-C extra-filename" => named("metadata", &key),
                "-C opt-level" | "-C debuginfo" | "-C debug-assertions" | "-C overflow-checks" | "-C lto" | "-C codegen-units"
                | "-C panic" | "-C strip" | "-C embed-bitcode" | "-C split-debuginfo" | "-C force-frame-pointers" | "-C rpath" => {
                    shown("profile", &key, setting)
                }
                // Paths and arguments: their own business.
                "-C link-arg" | "-C link-args" | "-C linker" | "-C profile-use" | "-C profile-generate" | "-C remark" => named("linker and files", &key),
                _ if key.starts_with("-C link") => shown("linker and files", &key, setting),
                _ => shown("codegen flags", &key, setting),
            }
        }
        "-Z" => {
            let (name, setting) = value.split_once('=').unwrap_or((value, ""));
            let key = format!("-Z {}", name.replace('_', "-"));
            shown("unstable flags", &key, setting)
        }
        "-l" => shown("native libraries", flag, value),
        "-A" | "-W" | "-D" | "-F" | "--allow" | "--warn" | "--deny" | "--forbid" | "--force-warn" | "--cap-lints" => {
            named("lints", &format!("{flag} {value}"))
        }
        "--error-format" | "--json" => shown("message format", flag, value),
        "--remap-path-prefix" => named("path remapping", flag),
        "--sysroot" => named("sysroot", flag),
        "--env-set" => named("env", &format!("--env-set {}", value.split('=').next().unwrap_or(""))),
        _ => named("other flags", flag),
    }
}

/// The root source file of a unit as its key record names it: relative to
/// its package, or as the key spells it (`$TARGET`, the workspace); any
/// other absolute path is a digest.
fn explain_source(path: &str, manifest_dir: &str, paths: &Paths) -> String {
    let in_package = Path::new(path).strip_prefix(manifest_dir).ok().filter(|_| !manifest_dir.is_empty() && Path::new(path).is_absolute());
    if let Some(rest) = in_package.and_then(Path::to_str) {
        return rest.replace('\\', "/");
    }
    let spelled = paths.norm_workspace(path);
    if !Path::new(spelled.as_ref()).is_absolute() || spelled.starts_with(WORKSPACE_KEY) {
        return spelled.into_owned();
    }
    format!("external:{}", &hash::hex_of(path.as_bytes())[..16])
}

/// [`explain_flag`] for what Forge adds to rustc's arguments.
fn explain_extra(arg: &str) -> (&'static str, String, String) {
    if let Some(mapping) = arg.strip_prefix("--remap-path-prefix=") {
        // `OUT_DIR`'s path holds cargo's hash of the unit: it follows from
        // the other inputs.
        if mapping.contains("=/forge-out-dir/") {
            return ("metadata", "OUT_DIR's path".into(), String::new());
        }
        return ("path remapping", "--remap-path-prefix (Forge)".into(), String::new());
    }
    if arg.starts_with("forge:") {
        return ("Forge settings", arg.to_owned(), String::new());
    }
    if arg.starts_with("clippy:") {
        return ("clippy", "clippy-driver and its configuration".into(), String::new());
    }
    let (key, setting) = arg.split_once('=').unwrap_or((arg, ""));
    if setting.contains(['/', '\\']) || key.contains("link-arg") {
        ("Forge settings", key.to_owned(), String::new())
    } else {
        ("Forge settings", key.to_owned(), setting.to_owned())
    }
}

/// [`explain_flag`] for an environment variable: its value is never shown,
/// but for Cargo's and Forge's settings.
fn explain_env(name: &str, value: &str) -> (&'static str, String, String) {
    let (dim, shown) = match name {
        "OUT_DIR" => ("build script output", false),
        "CARGO_MANIFEST_DIR" | "CARGO_MANIFEST_PATH" => ("package directory", false),
        "CARGO_PKG_VERSION" | "CARGO_PKG_NAME" | "CARGO_PRIMARY_PACKAGE" | "RUSTC_BOOTSTRAP" => ("env", true),
        _ if name.starts_with("CARGO_PKG_") => ("package metadata", false),
        _ if name.starts_with("CARGO_FEATURE_") => ("features", false),
        _ if name.starts_with("CARGO_CFG_") => ("target cfg", false),
        _ if name.starts_with("FORGE_") => ("Forge settings", !value.contains(['/', '\\'])),
        _ => ("env", false),
    };
    (dim, name.to_owned(), if shown { value.to_owned() } else { String::new() })
}

/// `f` applied to each of `items` on up to `workers` threads (none of its
/// own for one), the results in the order of the items. Once `stop` holds
/// for a result, the items not started yet are left out (None).
fn parallel_map<T: Send, R: Send>(
    items: Vec<T>,
    workers: usize,
    f: impl Fn(T) -> R + Sync,
    stop: impl Fn(&R) -> bool + Sync,
) -> Vec<Option<R>> {
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
    use std::sync::Mutex;
    if workers <= 1 || items.len() <= 1 {
        let mut out = Vec::with_capacity(items.len());
        let mut stopped = false;
        for item in items {
            out.push((!stopped).then(|| f(item)));
            stopped = stopped || out.last().and_then(Option::as_ref).is_some_and(&stop);
        }
        return out;
    }
    let n = items.len();
    let items: Vec<Mutex<Option<T>>> = items.into_iter().map(|x| Mutex::new(Some(x))).collect();
    let (next, stopped) = (AtomicUsize::new(0), AtomicBool::new(false));
    let mut out: Vec<Option<R>> = (0..n).map(|_| None).collect();
    std::thread::scope(|s| {
        let threads: Vec<_> = (0..workers.min(n))
            .map(|_| {
                s.spawn(|| {
                    let mut done = Vec::new();
                    while !stopped.load(Ordering::Relaxed) {
                        let k = next.fetch_add(1, Ordering::Relaxed);
                        let Some(item) = items.get(k).and_then(|m| m.lock().unwrap().take()) else { break };
                        let r = f(item);
                        if stop(&r) {
                            stopped.store(true, Ordering::Relaxed);
                        }
                        done.push((k, r));
                    }
                    done
                })
            })
            .collect();
        for t in threads {
            for (k, r) in t.join().unwrap() {
                out[k] = Some(r);
            }
        }
    });
    out
}

/// A tracked environment variable and its value (None: unset).
type EnvDep = (String, Option<String>);

/// Source files and tracked environment variables from a rustc dep-info
/// file.
fn parse_depinfo(text: &str) -> (Vec<Cow<'_, str>>, Vec<EnvDep>) {
    let (mut files, mut env) = (Vec::new(), Vec::new());
    for line in text.lines() {
        if let Some(dep) = line.strip_prefix("# env-dep:") {
            match dep.split_once('=') {
                Some((k, v)) => env.push((k.to_string(), Some(store::unesc(v)))),
                None => env.push((dep.to_string(), None)),
            }
        } else if let Some(file) = line.strip_suffix(':') {
            // rustc adds an empty rule for every source file.
            if !line.starts_with('#') && !file.is_empty() {
                files.push(replace_if_present(file, "\\ ", " "));
            }
        }
    }
    (files, env)
}

fn level2_key(k1: &str, inputs: &[(String, String)], env: &[(String, Option<String>)]) -> String {
    let mut h = Hasher::derive_key("forge store v2 level2");
    h.field(k1);
    for (path, sha) in inputs {
        h.field(path);
        h.field(sha);
    }
    h.field("env");
    for (k, v) in env {
        h.field(k);
        h.field(v.as_deref().unwrap_or("\0unset"));
    }
    h.hex()
}

struct HashedInput {
    sha: String,
    stamp: Option<String>,
    read_started: SystemTime,
    cargo_lint: Option<bool>,
    static_native_link: Option<bool>,
}

fn needs_static_native_link_check(inv: &Invocation<'_>, paths: &Paths) -> bool {
    let cwd = std::env::current_dir().unwrap_or_default();
    inv.search_dirs.iter().any(|(_, path)| {
        let p = cwd.join(path);
        !p.starts_with(&paths.target_dir) && is_system_lib_dir(&p)
    })
}

/// Did rustc, for the unit recorded in `m`, read exactly what is on disk
/// and in the environment now? `hashes` remembers the files already hashed:
/// a crate edited many times has many manifests under one `K1`, and a miss
/// reuses those digests when storing the new build.
fn inputs_match(
    m: &Manifest,
    paths: &Paths,
    clippy: bool,
    check_static_link: bool,
    var: impl Fn(&str) -> Option<String>,
    hashes: &mut HashMap<String, Option<HashedInput>>,
) -> bool {
    if !m.env.iter().all(|(k, v)| {
        let now = var(k);
        now.as_deref().map(|x| paths.norm(x)).as_deref() == v.as_deref()
    }) {
        return false;
    }
    // Check already-hashed files first so a mismatch bails without extra I/O.
    let mut missing: Vec<usize> = Vec::new();
    for (idx, (stored, sha)) in m.inputs.iter().enumerate() {
        if let Some(now) = hashes.get(stored) {
            if now.as_ref().map(|h| h.sha.as_str()) != Some(sha.as_str()) {
                return false;
            }
        } else {
            missing.push(idx);
        }
    }
    // Hashing pays for its threads from 16 files on; the first mismatch
    // stops the rest. Every file hashed is remembered for the next manifest.
    let workers = if missing.len() >= 16 { missing.len().div_ceil(8).min(4) } else { 1 };
    let hash = |idx: usize| {
        let (stored, expected) = &m.inputs[idx];
        let now = paths.resolve_input(stored).and_then(|p| {
            let read_started = SystemTime::now();
            let (data, stamp) = read_with_stamp(&p).ok()?;
            let sha = hash::hex_of(&data);
            let cargo_lint = clippy.then(|| names_cargo_lint(&data));
            let static_native_link = check_static_link.then(|| source_links_static_native(&data));
            Some(HashedInput { sha, stamp, read_started, cargo_lint, static_native_link })
        });
        let ok = now.as_ref().map(|h| h.sha.as_str()) == Some(expected.as_str());
        (stored, now, ok)
    };
    let mut all_ok = true;
    for (stored, now, ok) in parallel_map(missing, workers, hash, |&(_, _, ok)| !ok).into_iter().flatten() {
        all_ok &= ok;
        hashes.insert(stored.clone(), now);
    }
    all_ok
}

/// Where a unit whose stderr holds diagnostics is stored: `K1` and the
/// flags they were rendered with.
fn rendered_key(k1: &str, inv: &Invocation) -> String {
    let mut h = Hasher::derive_key("forge store v2 rendered");
    h.field(k1);
    for (flag, value) in &inv.rendering {
        h.field(flag);
        h.field(value);
    }
    h.hex()
}

/// Does stderr hold nothing but artifact notifications?
fn is_quiet(stderr: &str) -> bool {
    stderr.lines().all(|line| line.starts_with("{\"$message_type\":\"artifact\""))
}

/// The path in one of rustc's JSON artifact notifications.
fn reported_artifact(line: &str) -> Option<PathBuf> {
    if !line.contains("\"$message_type\":\"artifact\"") {
        return None;
    }
    json_string_field(line, "artifact").map(PathBuf::from)
}

/// The files, relative to `--out-dir`, rustc says it wrote (except the
/// dep-info). `None` if one is somewhere else. Without JSON messages there
/// are no notifications: the metadata is known by its name.
fn reported_outputs(inv: &Invocation, stderr: &str) -> Option<HashSet<String>> {
    let depinfo = format!("{}.d", inv.output_stem());
    let mut reported = HashSet::new();
    for path in stderr.lines().filter_map(reported_artifact) {
        let rel = path.strip_prefix(inv.out_dir).ok()?.to_str()?.replace(std::path::MAIN_SEPARATOR, "/");
        if rel != depinfo {
            reported.insert(rel);
        }
    }
    if inv.is_check() {
        reported.insert(format!("lib{}.rmeta", inv.output_stem()));
    }
    Some(reported)
}

fn json_string_field(line: &str, key: &str) -> Option<String> {
    let prefix = format!("\"{key}\":");
    let (_, value) = line.split_once(&prefix)?;
    let (crate::install::Json::Str(text), _) = crate::install::Json::parse_prefix(value)? else { return None };
    Some(text)
}

pub(crate) fn contains(hay: &[u8], needle: &[u8]) -> bool {
    !needle.is_empty() && memchr::memmem::find(hay, needle).is_some()
}

struct OutputFile {
    rel: String,
    path: PathBuf,
    exec: bool,
    #[cfg(any(windows, target_os = "linux"))]
    modified: SystemTime,
}

/// The files rustc wrote for this unit. Other units may share the directory,
/// so files are matched by name and timestamp. A file rustc reported is an
/// output whatever its timestamp: one that incremental compilation reuses
/// is a hard link to the file an earlier session wrote.
fn collect_outputs(inv: &Invocation<'_>, since: SystemTime, reported: &HashSet<String>, before: Option<&HashMap<PathBuf, SystemTime>>) -> io::Result<Vec<OutputFile>> {
    fn add(path: PathBuf, rel: String, since: SystemTime, reported: &HashSet<String>, before: Option<&HashMap<PathBuf, SystemTime>>, out: &mut Vec<OutputFile>) -> io::Result<()> {
        let md = fs::symlink_metadata(&path)?;
        if md.is_dir() {
            for e in fs::read_dir(&path)? {
                let e = e?;
                add(e.path(), format!("{rel}/{}", e.file_name().to_string_lossy()), since, reported, before, out)?;
            }
        } else if md.is_file() {
            let modified = md.modified()?;
            if modified >= since || reported.contains(&rel) || before.is_some_and(|files| files.get(&path) != Some(&modified)) {
                #[cfg(unix)]
                let exec = std::os::unix::fs::PermissionsExt::mode(&md.permissions()) & 0o111 != 0;
                #[cfg(windows)]
                let exec = false;
                out.push(OutputFile { rel, path, exec, #[cfg(any(windows, target_os = "linux"))] modified });
            }
        } else {
            return Err(io::Error::other("unsupported file type in rustc output"));
        }
        Ok(())
    }
    let stem = inv.output_stem();
    let depinfo = format!("{stem}.d");
    let mut out = Vec::new();
    for e in fs::read_dir(inv.out_dir)? {
        let e = e?;
        let name = e.file_name();
        let name = name.to_string_lossy();
        let rest = name.strip_prefix("lib").and_then(|n| n.strip_prefix(&stem)).or_else(|| name.strip_prefix(&stem));
        let ours = rest.is_some_and(|r| r.is_empty() || r.starts_with('.')) && !name.contains(".forge-tmp-");
        if ours && name != depinfo {
            add(e.path(), name.into_owned(), since, reported, before, &mut out)?;
        }
    }
    out.sort_unstable_by(|a, b| (&a.rel, &a.path).cmp(&(&b.rel, &b.path)));
    Ok(out)
}

fn session_log(ctx: &Ctx, kind: &str, inv: &Invocation, bytes: u64, ms: u64, detail: &str) {
    session_line(ctx, kind, inv.crate_name, bytes, ms, detail);
}

fn session_line(ctx: &Ctx, kind: &str, crate_name: &str, bytes: u64, ms: u64, detail: &str) {
    crate::timings::note(kind, detail);
    let Some(path) = &ctx.session else { return };
    if let Ok(mut f) = fs::File::options().create(!cfg!(windows)).append(true).open(path) {
        let _ = f.write_all(format!("{kind}\t{crate_name}\t{bytes}\t{ms}\t{detail}\n").as_bytes());
    }
}

/// Splits the wrapper's arguments into the compiler and the compiler's
/// arguments. The compiler is `rustc`, or the two programs of a
/// `RUSTC_WORKSPACE_WRAPPER` chain: `clippy-driver path/to/rustc` or
/// `<wrapper> path/to/rustc`.
fn split_compiler(args: &[String]) -> Option<(&[String], &[String])> {
    // The test clippy-driver itself makes to skip its first argument, also
    // kept for a bare `[clippy-driver, rustc]`.
    let clippy = args.len() > 1 && is_clippy_driver(&args[0]) && is_rustc_program(&args[1]);
    let wrapped = clippy || is_wrapper_invocation(args);
    (!args.is_empty()).then(|| args.split_at(1 + wrapped as usize))
}

/// Whether Cargo gives us a `RUSTC_WORKSPACE_WRAPPER` chain other than the
/// lone compiler: `<wrapper> <rustc> <args...>`. Any wrapper name qualifies
/// (even `rustc` at another path) as long as it differs from the compiler.
pub(crate) fn is_wrapper_invocation(args: &[String]) -> bool {
    args.len() >= 3
        && args[0] != args[1]
        && is_rustc_program(&args[1])
        && (args[2].starts_with('-') || args[2].starts_with('@'))
}

fn is_rustc_program(program: &str) -> bool {
    let name = Path::new(program).file_name().and_then(|n| n.to_str()).unwrap_or("");
    if cfg!(windows) { name.eq_ignore_ascii_case("rustc.exe") } else { name == "rustc" }
}

fn is_clippy_driver(program: &str) -> bool {
    let name = Path::new(program).file_name().and_then(|n| n.to_str()).unwrap_or("");
    if cfg!(windows) { name.eq_ignore_ascii_case("clippy-driver.exe") } else { name == "clippy-driver" }
}

/// A workspace wrapper other than clippy-driver is opaque: it can read any
/// file or environment variable and rewrite the compiler's arguments, so its
/// outputs must not enter the store.
fn opaque_wrapper(compiler: &[String]) -> bool {
    compiler.len() == 2 && !is_clippy_driver(&compiler[0])
}

/// Whether `rustc -vV` / `--print` answers may be cached. A wrapper can alter
/// them, so only a lone compiler is probed through the cache.
fn probe_cacheable(compiler: &[String]) -> bool {
    compiler.len() == 1 && !is_clippy_driver(&compiler[0])
}

/// Whether a lint flag or a source file can enable one of the lints that
/// read what no key covers: the `clippy::cargo` group runs `cargo metadata`
/// and looks at every manifest of the workspace and at the lockfile.
fn names_cargo_lint(text: &[u8]) -> bool {
    const LINTS: &[&str] = &["cargo", "multiple_crate_versions", "wildcard_dependencies", "negative_feature_names", "redundant_feature_names"];
    // Not a lexer: looking for a path at every `clippy` finds the ones in
    // strings and comments too, but a string that holds `/*` hides nothing.
    let text = String::from_utf8_lossy(text);
    text.match_indices("clippy").any(|(at, tool)| {
        let path = skip_trivia(&text[at + tool.len()..]).strip_prefix("::");
        path.map(skip_trivia).is_some_and(|name| {
            let name = name.strip_prefix("r#").unwrap_or(name);
            // `clippy::$lint` in a macro can be any lint. Lints have dashes
            // for underscores on a command line.
            name.starts_with('$') || LINTS.iter().any(|lint| {
                name.get(..lint.len()).is_some_and(|n| n.replace('-', "_") == *lint)
            })
        })
    })
}

/// `text` without the whitespace and Rust comments at its start.
fn skip_trivia(mut text: &str) -> &str {
    loop {
        text = text.trim_start_matches(|c: char| c.is_whitespace() || matches!(c, '\u{200e}' | '\u{200f}'));
        if text.starts_with("//") {
            text = text.find('\n').map_or("", |end| &text[end..]);
        } else if text.starts_with("/*") {
            text = skip_block_comment(text);
        } else {
            return text;
        }
    }
}

/// What follows the (nested) block comment at the start of `text`.
fn skip_block_comment(text: &str) -> &str {
    let bytes = text.as_bytes();
    let (mut at, mut depth) = (0, 0);
    while at < bytes.len() {
        at += match &bytes[at..] {
            [b'/', b'*', ..] => { depth += 1; 2 }
            [b'*', b'/', ..] => { depth -= 1; 2 }
            _ => 1,
        };
        if depth == 0 {
            return &text[at..];
        }
    }
    ""
}

/// The file that runs as `program`: its name in the first directory of
/// `PATH` that has it, unless it is a path already. (How Windows looks for
/// a bare name also depends on the parent process: `None`.)
fn resolve_program(program: &str, cwd: &Path, path: Option<OsString>) -> Option<PathBuf> {
    if Path::new(program).components().count() > 1 || program.contains(std::path::MAIN_SEPARATOR) {
        return Some(cwd.join(program));
    }
    #[cfg(unix)]
    return std::env::split_paths(&path?).map(|dir| cwd.join(dir).join(program)).find(|file| {
        fs::metadata(file).is_ok_and(|md| md.is_file() && std::os::unix::fs::PermissionsExt::mode(&md.permissions()) & 0o111 != 0)
    });
    #[cfg(not(unix))]
    {
        let _ = path;
        None
    }
}

/// The canonical path and the hash of the driver at `path`. `None` for
/// rustup's proxy, which runs the driver of a toolchain it chooses.
fn driver_id(path: &Path) -> Option<(PathBuf, String)> {
    let real = path.canonicalize().ok()?;
    let data = fs::read(&real).ok()?;
    let sha = hash::hex_of(&data);
    // The proxy is a symbolic link, a hard link or a copy.
    let rustup = real.with_file_name(format!("rustup{}", std::env::consts::EXE_SUFFIX));
    let copy = || fs::metadata(&rustup).is_ok_and(|md| md.len() == data.len() as u64) && file_sha(&rustup).as_ref() == Some(&sha);
    (real != rustup && !copy()).then_some((real, sha))
}

/// What determines the output of a clippy-driver unit besides what the key
/// of a rustc unit holds: the driver, what it reads from the environment,
/// its configuration file and the package's manifest. An error names what
/// cannot be keyed.
fn clippy_key(driver: Option<&Path>, inv: &Invocation, cwd: &Path, env: impl Fn(&str) -> Option<OsString>) -> Result<String, &'static str> {
    const UNTRACKED: &str = "untracked clippy input";
    let mut h = Hasher::derive_key("forge store v2 clippy");
    // `rustc -vV` says nothing of a driver that was rebuilt or replaced.
    let (driver, sha) = driver.and_then(driver_id).ok_or("unknown clippy-driver")?;
    h.field(driver.as_os_str().as_encoded_bytes());
    h.field(sha);
    for name in ["CLIPPY_ARGS", "CLIPPY_CONF_DIR", "CLIPPY_DISABLE_DOCS_LINKS", "SYSROOT"] {
        h.field(name);
        match env(name) {
            Some(value) => {
                h.field("set");
                h.field(value.as_encoded_bytes());
            }
            None => h.field("unset"),
        }
    }
    let args = env("CLIPPY_ARGS").unwrap_or_default();
    // rustc reads more arguments from the file.
    if args.to_string_lossy().split("__CLIPPY_HACKERY__").any(|arg| arg.starts_with('@')) {
        return Err("response file in CLIPPY_ARGS");
    }
    if names_cargo_lint(args.as_encoded_bytes()) || inv.hashed.iter().any(|(_, value)| names_cargo_lint(value.as_bytes())) {
        return Err(CARGO_LINTS);
    }
    // Clippy names the file by its canonical path in what it prints.
    // Returns whether the file was read.
    let mut file = |path: PathBuf| {
        let Ok(path) = path.canonicalize() else { return Ok(false) };
        h.field(path.as_os_str().as_encoded_bytes());
        match fs::read(&path) {
            Ok(data) => {
                h.field(hash::hex_of(&data));
                Ok(true)
            }
            Err(e)
                if matches!(e.kind(), io::ErrorKind::NotFound | io::ErrorKind::IsADirectory | io::ErrorKind::NotADirectory)
                    // Windows reports access denied when reading a directory.
                    || (e.kind() == io::ErrorKind::PermissionDenied && path.is_dir()) =>
            {
                h.field("not a file");
                Ok(false)
            }
            Err(_) => Err(UNTRACKED),
        }
    };
    // Clippy (`conf.rs`) takes the file of the nearest directory that has
    // one, from CLIPPY_CONF_DIR, or else the manifest's directory, up to
    // the root. It warns about a directory that has both.
    let manifest_dir = env("CARGO_MANIFEST_DIR").map(|dir| cwd.join(dir));
    let start = env("CLIPPY_CONF_DIR").map(|dir| cwd.join(dir)).or_else(|| manifest_dir.clone()).unwrap_or_else(|| cwd.to_owned());
    for dir in start.canonicalize().map_err(|_| UNTRACKED)?.ancestors() {
        let (dotted, plain) = (file(dir.join(".clippy.toml"))?, file(dir.join("clippy.toml"))?);
        if dotted || plain {
            break;
        }
    }
    // `lint_groups_priority` reads it. Cargo may keep the unit's flags.
    if let Some(dir) = manifest_dir {
        file(dir.join("Cargo.toml"))?;
    }
    Ok(h.hex())
}

/// Why a unit that can run the `clippy::cargo` lints is not stored.
const CARGO_LINTS: &str = "clippy::cargo lints read the whole workspace";

/// The longest command line Windows starts a process with is 32 767 UTF-16
/// units; this leaves room for any wrapper overhead.
const WINDOWS_COMMAND_LINE: usize = 30_000;

/// UTF-16 units `arg` takes on a Windows command line after Rust std's
/// `CommandLineToArgvW` quoting.
fn windows_quoted_utf16_len(arg: &str, force_quote: bool) -> usize {
    let quote = force_quote || arg.is_empty() || arg.bytes().any(|b| matches!(b, b' ' | b'\t' | b'"'));
    let base = arg.encode_utf16().count();
    if !quote {
        return base;
    }
    let mut extra = 2;
    let mut backslashes = 0usize;
    for b in arg.bytes() {
        match b {
            b'\\' => backslashes += 1,
            b'"' => {
                extra += backslashes + 1;
                backslashes = 0;
            }
            _ => backslashes = 0,
        }
    }
    base + extra + backslashes
}

/// UTF-16 length of the Windows command line for `compiler` followed by `args`.
fn windows_command_line_utf16_len(compiler: &[&str], args: &[&str]) -> usize {
    let mut total = 0usize;
    for (idx, &part) in compiler.iter().chain(args.iter()).enumerate() {
        if idx > 0 {
            total += 1;
        }
        total += windows_quoted_utf16_len(part, idx == 0);
    }
    total
}

/// An argfile holding `args`, one a line as rustc reads `@file`, and the
/// `@path` argument that names it, when `compiler` plus `args` take more than
/// `limit` UTF-16 units on a Windows command line. None when they fit, when an
/// argument is not a single line, or when an argument starts with `@` (rustc
/// does not expand nested `@file` references inside an argfile). The file goes
/// with the directory.
fn long_args_file(compiler: &[&str], args: &[&str], limit: usize) -> Option<(crate::private_tmp::PrivateDir, String)> {
    if args.is_empty()
        || windows_command_line_utf16_len(compiler, args) <= limit
        || args.iter().any(|a| a.contains('\n') || a.ends_with('\r') || a.starts_with('@'))
    {
        return None;
    }
    let dir = crate::private_tmp::PrivateDir::new("rustc-args").ok()?;
    let mut text = String::new();
    for arg in args {
        text.push_str(arg);
        text.push('\n');
    }
    dir.create_file("args").ok()?.write_all(text.as_bytes()).ok()?;
    let at = format!("@{}", dir.path().join("args").to_str()?);
    Some((dir, at))
}

/// The compiler's command, and the argfile it reads its arguments from
/// when they are too long for a Windows command line: Cargo starts the
/// wrapper with a command line that fits, and what Forge adds can push it
/// over (`os error 206`). The file must outlive the compiler.
fn command(compiler: &[String], args: &[String], extra: &[String], sdkroot: Option<&str>, bootstrap: bool) -> (Command, Option<crate::private_tmp::PrivateDir>) {
    let mut cmd = Command::new(&compiler[0]);
    cmd.args(&compiler[1..]);
    // After `--` rustc reads only file names: what we add goes before it.
    let end = args.iter().position(|arg| arg == "--").unwrap_or(args.len());
    let all: Vec<&str> = args[..end].iter().chain(extra).chain(&args[end..]).map(String::as_str).collect();
    let compiler_parts: Vec<&str> = compiler.iter().map(String::as_str).collect();
    let file = if cfg!(windows) { long_args_file(&compiler_parts, &all, WINDOWS_COMMAND_LINE) } else { None };
    let file = match file {
        Some((dir, at)) => {
            cmd.arg(at);
            Some(dir)
        }
        None => {
            cmd.args(&all);
            None
        }
    };
    if bootstrap {
        debug_assert!(extra.iter().any(|a| a.starts_with("-Zcodegen-backend=")));
        cmd.env("RUSTC_BOOTSTRAP", "1");
    }
    if let Some(sdk) = sdkroot {
        cmd.env("SDKROOT", sdk);
    }
    // The plugin's LLVM switch is for a retry only (`run_rustc` sets it):
    // with it, LLVM's code would be stored under the keys of Forge's.
    cmd.env_remove(LLVM_CODEGEN_ENV);
    // `forge timings`: the plugin tags its lines with this wrapper's id.
    if crate::timings::enabled() {
        cmd.env(crate::timings::ID_ENV, crate::timings::invocation_id());
    }
    // Never leak FORGE_STORE_S3_* settings or credentials to rustc, proc-macros,
    // or the codegen plugin; the wrapper keeps them in its own process env.
    // AWS_* variables are preserved so option_env!("AWS_*") matches cargo.
    crate::s3::strip_child_env(&mut cmd);
    (if std::env::var_os("__FORGE_CLAMP").is_some() { crate::power::clamped(&cmd) } else { cmd }, file)
}

/// `--remap-path-prefix=<output directory>=/forge-objects` for a unit that
/// targets MSVC and whose paths are remapped at all (`remap`).
fn msvc_object_dir_remap(inv: &Invocation, remap: bool) -> Option<String> {
    let out_dir = inv.out_dir.to_str()?;
    (remap && inv.effective_target().ends_with("-windows-msvc") && template_safe_path(out_dir))
        .then(|| format!("--remap-path-prefix={out_dir}=/forge-objects"))
}

/// Use identical checkout-specific mappings for cold and warm sessions.
/// These mappings participate in rustc's dep-tracking hash, so sessions
/// using either one must stay local.
fn checkout_remaps(
    inv: &Invocation,
    build_out: Option<&(String, String)>,
    workspace: bool,
    primary: bool,
) -> [Option<String>; 2] {
    let remap = workspace || !primary;
    let generated = build_out.filter(|(real, _)| remap && template_safe_path(real));
    [
        msvc_object_dir_remap(inv, remap),
        generated.map(|(real, mapped)| format!("--remap-path-prefix={real}={mapped}")),
    ]
}

/// Codegen options accept both hyphens and underscores in their names.
fn codegen_options<'a>(args: impl Iterator<Item = (&'a str, &'a str)>) -> impl Iterator<Item = (Cow<'a, str>, Option<&'a str>)> {
    args.filter(|(flag, _)| matches!(*flag, "-C" | "--codegen")).map(|(_, option)| {
        let (key, value) = option.split_once('=').map_or((option, None), |(key, value)| (key, Some(value)));
        let key = if key.contains('_') { Cow::Owned(key.replace('_', "-")) } else { Cow::Borrowed(key) };
        (key, value)
    })
}

fn has_linker_or_flavor<'a>(args: impl Iterator<Item = (&'a str, &'a str)>) -> bool {
    codegen_options(args).any(|(key, _)| matches!(key.as_ref(), "linker" | "linker-flavor"))
}

/// Is the linker `link.exe` or `lld-link` (the default, or named so), which
/// take `/DEBUG:NONE` and `/Brepro`?
fn msvc_linker<'a>(args: impl Iterator<Item = (&'a str, &'a str)>) -> bool {
    codegen_options(args).all(|(key, value)| match key.as_ref() {
        "linker-flavor" => matches!(value, Some("msvc" | "msvc-lld" | "lld-link")),
        "linker" => value.is_some_and(|v| {
            let name = Path::new(v).file_stem().and_then(OsStr::to_str).unwrap_or_default().to_ascii_lowercase();
            matches!(name.as_str(), "link" | "lld-link" | "rust-lld")
        }),
        _ => true,
    })
}

/// Cargo forwards a configured target linker as a codegen option.
fn has_explicit_linker<'a>(args: impl Iterator<Item = (&'a str, &'a str)>) -> bool {
    codegen_options(args).any(|(key, value)| match key.as_ref() {
        "linker" | "linker-flavor" => true,
        "linker-features" => value.is_some_and(|v| v.split(',').any(|feature| feature == "-lld")),
        _ => false,
    })
}

fn disables_self_contained_musl<'a>(args: impl Iterator<Item = (&'a str, &'a str)>) -> bool {
    let mut enable_static = false;
    let mut disable_static = false;
    let mut bulk_off = false;
    let mut crto_off = false;
    let mut linker_off = false;
    let mut libc_off = false;
    let mut unwind_off = false;
    for (key, value) in codegen_options(args) {
        match key.as_ref() {
            "target-feature" => {
                for feature in value.unwrap_or_default().split(',') {
                    enable_static |= feature == "+crt-static";
                    disable_static |= feature == "-crt-static";
                }
            }
            "link-self-contained" => {
                for part in value.unwrap_or("yes").split(',') {
                    match part {
                        "no" | "n" | "off" => {
                            bulk_off = true;
                            crto_off = false;
                            linker_off = false;
                            libc_off = false;
                            unwind_off = false;
                        }
                        "yes" | "y" | "on" => {
                            bulk_off = false;
                            crto_off = false;
                            linker_off = false;
                            libc_off = false;
                            unwind_off = false;
                        }
                        "-crto" | "-crt-objects" => crto_off = true,
                        "+crto" | "+crt-objects" => crto_off = false,
                        "-linker" => linker_off = true,
                        "+linker" => linker_off = false,
                        "-libc" => libc_off = true,
                        "+libc" => libc_off = false,
                        "-unwind" => unwind_off = true,
                        "+unwind" => unwind_off = false,
                        _ => {}
                    }
                }
            }
            _ => {}
        }
    }
    (disable_static && !enable_static) || bulk_off || crto_off || linker_off || libc_off || unwind_off
}

const MUSL_LINKER_FLAGS: [&str; 2] = ["-Clinker=rust-lld", "-Clinker-flavor=ld.lld"];

fn cross_musl_linker(host: &str, target: &str, args: &[(&str, &str)]) -> bool {
    target.ends_with("-linux-musl")
        && target != host
        && !has_explicit_linker(args.iter().copied())
        && !disables_self_contained_musl(args.iter().copied())
}

/// Use the bundled rust-lld with the target's self-contained CRT and libraries.
fn default_cross_linker(ctx: &Ctx, inv: &Invocation, extra: &mut Vec<String>) -> bool {
    if !inv.is_link()
        || !inv.target.is_some_and(|target| LINUX_MUSL_TARGETS.contains(&target) && cross_musl_linker(&ctx.host, target, &inv.hashed))
    {
        return false;
    }
    extra.extend(MUSL_LINKER_FLAGS.map(str::to_owned));
    true
}

/// Individual arguments forwarded to the linker via `-C link-arg(s)` or
/// `-Z pre-link-arg(s)`.
fn linker_args<'a>(args: impl Iterator<Item = (&'a str, &'a str)> + 'a) -> impl Iterator<Item = &'a str> + 'a {
    args.flat_map(|(flag, value)| {
        let (key, val) = value.split_once('=').map_or((value, ""), |(k, v)| (k, v));
        let single = match flag {
            "-C" | "--codegen" => same_flag_name(key, "link-arg"),
            "-Z" => same_flag_name(key, "pre-link-arg"),
            _ => false,
        };
        let multi = match flag {
            "-C" | "--codegen" => same_flag_name(key, "link-args"),
            "-Z" => same_flag_name(key, "pre-link-args"),
            _ => false,
        };
        let one = (single && !val.is_empty()).then_some(val);
        let many = multi.then(|| val.split_whitespace()).into_iter().flatten();
        one.into_iter().chain(many)
    })
}

/// The link argument (`-C link-arg(s)`, `-Z pre-link-arg(s)`) that asks
/// `wasm-ld` for a position-independent output, if any: `-shared`, `-pie`
/// or `--experimental-pic`, with one dash or two, alone or in a `-Wl,` list
/// for a compiler driver. Every object of such a link must be
/// position-independent (`GOT.mem` / `GOT.func` imports,
/// `R_WASM_MEMORY_ADDR_REL_SLEB`), and Forge's wasm32 objects use the static
/// relocation model.
///
/// The relocation model alone does not ask for one: `wasm32-wasip2` is
/// `relocation-model=pic` by default and its link is static, so its
/// position-independent standard library links with Forge's objects. Only
/// arguments on the unit's own command line are seen: the ones of
/// `RUSTFLAGS` or a cargo config reach every crate, a build script's
/// `cargo::rustc-link-arg` only the unit that links.
fn wasm_pic_link_arg<'a>(args: impl Iterator<Item = (&'a str, &'a str)> + 'a) -> Option<&'a str> {
    let pic = |arg: &str| matches!(arg.strip_prefix("--").or_else(|| arg.strip_prefix('-')), Some("shared" | "pie" | "experimental-pic"));
    linker_args(args).find(|arg| match arg.strip_prefix("-Wl,") {
        Some(list) => list.split(',').any(pic),
        None => pic(arg),
    })
}

/// Did the user explicitly select or disable the linker on a Linux GNU link?
fn has_explicit_linux_gnu_linker(args: &[(&str, &str)]) -> bool {
    if has_explicit_linker(args.iter().copied()) {
        return true;
    }
    let mut self_contained_linker_off = false;
    for (flag, value) in args {
        let (key, val) = value.split_once('=').map_or((*value, None), |(k, v)| (k, Some(v)));
        if *flag == "-Z" && same_flag_name(key, "gcc-ld") {
            return true;
        }
        if matches!(*flag, "-C" | "--codegen") && same_flag_name(key, "link-self-contained") {
            for part in val.unwrap_or("yes").split(',') {
                match part {
                    "no" | "n" | "off" | "-linker" => self_contained_linker_off = true,
                    "yes" | "y" | "on" | "+linker" => self_contained_linker_off = false,
                    _ => {}
                }
            }
        }
    }
    if self_contained_linker_off {
        return true;
    }
    args.iter().any(|(flag, _)| *flag == "-fuse-ld" || flag.starts_with("-fuse-ld="))
        || linker_args(args.iter().copied()).any(|arg| {
            arg == "-fuse-ld"
                || arg.starts_with("-fuse-ld=")
                || arg == "--ld-path"
                || arg.starts_with("--ld-path=")
                || arg.starts_with("-B")
        })
}

fn has_explicit_linker_features(args: &[(&str, &str)]) -> bool {
    codegen_options(args.iter().copied()).any(|(key, _)| key == "linker-features")
}

fn rustc_sysroot<'a>(ctx: &'a Ctx, inv: &'a Invocation, rustc: Option<&'a str>) -> Option<&'a Path> {
    if let Some((_, dir)) = inv.hashed.iter().rev().find(|(flag, _)| *flag == "--sysroot") {
        return Some(Path::new(dir));
    }
    if let Some(dir) = ctx.sysroot.as_deref() {
        return Some(dir);
    }
    rustc.and_then(|r| Path::new(r).parent().and_then(Path::parent))
}

/// Bundled `gcc-ld/ld.lld` path inside a toolchain sysroot for a Linux GNU target.
pub(crate) fn bundled_linux_lld_path(sysroot: &Path, target: &str) -> Option<PathBuf> {
    let ld_lld = sysroot.join("lib").join("rustlib").join(target).join("bin").join("gcc-ld").join("ld.lld");
    ld_lld.is_file().then_some(ld_lld)
}

/// Bundled `rust-lld` path inside a toolchain sysroot for a Windows MSVC target.
pub(crate) fn bundled_windows_rust_lld_path(sysroot: &Path, target: &str) -> Option<PathBuf> {
    let bin = sysroot.join("lib").join("rustlib").join(target).join("bin");
    for name in ["rust-lld.exe", "rust-lld"] {
        let candidate = bin.join(name);
        if candidate.is_file() {
            return Some(candidate);
        }
    }
    None
}

/// Spec for retrying a link unit with a fallback linker when an injected
/// primary linker (`wild`/`mold` on Linux GNU, or `lld-link` on Windows MSVC)
/// fails at link time.
#[derive(Clone, Debug, PartialEq, Eq)]
struct LinkerFallbackSpec {
    /// Human-readable primary linker name (`"wild"`, `"mold"`, or `"lld-link"`).
    primary_name: &'static str,
    /// Human-readable fallback linker name (`"rust-lld"`, `"system linker"`, or `"link.exe"`).
    fallback_name: &'static str,
    /// Flags injected for the primary linker (replaced on retry).
    primary_flags: Vec<String>,
    /// Flags injected for the fallback linker (bundled `rust-lld` on Linux GNU, empty on Windows MSVC).
    fallback_flags: Vec<String>,
    /// Store-key tag for the primary linker.
    primary_tag: String,
    /// Store-key tag for the fallback linker, if any.
    fallback_tag: Option<&'static str>,
}

/// Concrete fallback plan with its negative cache marker path attached.
#[derive(Clone, Debug, PartialEq, Eq)]
struct LinkerFallback {
    spec: LinkerFallbackSpec,
    marker_path: PathBuf,
}

impl LinkerFallbackSpec {
    fn with_marker(self, marker_path: PathBuf) -> LinkerFallback {
        LinkerFallback { spec: self, marker_path }
    }
}

/// Result of host linker selection for a single rustc invocation.
#[derive(Clone, Debug, PartialEq, Eq)]
struct LinkerSelection {
    flags: Vec<String>,
    tag: String,
    fallback: Option<LinkerFallbackSpec>,
}

const LINKER_FALLBACK_PREFIX: &str = "linker-fallback-";
const LINKER_FALLBACK_TTL: std::time::Duration = std::time::Duration::from_secs(7 * 24 * 3600);
const MAX_LINKER_FALLBACK_ENTRIES: usize = 256;

fn linker_fallback_marker_path(cache_dir: &Path, k1: &str, ctx: &Ctx, inv: &Invocation, primary_tag: &str) -> PathBuf {
    let prefix = if !k1.is_empty() {
        k1[..k1.len().min(24)].to_string()
    } else {
        let mut h = Hasher::derive_key("forge linker fallback unit v1");
        h.field(&ctx.rustc_id);
        h.field(&ctx.host);
        h.field(inv.effective_target());
        h.field(inv.crate_name);
        for ty in &inv.crate_types {
            h.field(ty);
        }
        h.field(primary_tag);
        h.hex()[..24].to_string()
    };
    cache_dir.join(format!("{LINKER_FALLBACK_PREFIX}{prefix}"))
}

fn has_fresh_linker_fallback_marker(path: &Path) -> bool {
    let Ok(md) = fs::metadata(path) else {
        return false;
    };
    if !md.is_file() {
        return false;
    }
    if let Ok(mtime) = md.modified()
        && let Ok(age) = SystemTime::now().duration_since(mtime)
        && age > LINKER_FALLBACK_TTL
    {
        let _ = fs::remove_file(path);
        return false;
    }
    true
}

fn write_linker_fallback_marker(path: &Path, note: &str) {
    let Some(dir) = path.parent() else { return };
    if store::create_private_dir_all(dir).is_err() {
        return;
    }
    let Some(name) = path.file_name().and_then(OsStr::to_str) else { return };
    let tmp = dir.join(format!("{name}.tmp-{}", std::process::id()));
    if fs::write(&tmp, note.as_bytes()).is_ok() {
        if fs::rename(&tmp, path).is_err() {
            let _ = fs::remove_file(&tmp);
        }
        prune_linker_fallback_cache(dir);
    }
}

fn prune_linker_fallback_cache(cache_dir: &Path) {
    let Ok(entries) = fs::read_dir(cache_dir) else { return };
    let now = SystemTime::now();
    let mut kept: Vec<(PathBuf, SystemTime)> = Vec::new();
    for entry in entries.flatten() {
        let file_name = entry.file_name();
        let Some(name) = file_name.to_str() else { continue };
        if !name.starts_with(LINKER_FALLBACK_PREFIX) || name.contains(".tmp-") {
            continue;
        }
        let path = entry.path();
        let Ok(md) = entry.metadata() else { continue };
        if !md.is_file() {
            continue;
        }
        let mtime = md.modified().unwrap_or(UNIX_EPOCH);
        if now.duration_since(mtime).is_ok_and(|age| age > LINKER_FALLBACK_TTL) {
            let _ = fs::remove_file(&path);
        } else {
            kept.push((path, mtime));
        }
    }
    if kept.len() > MAX_LINKER_FALLBACK_ENTRIES {
        kept.sort_by_key(|(_, mtime)| *mtime);
        let drop_count = kept.len() - MAX_LINKER_FALLBACK_ENTRIES;
        for (path, _) in kept.into_iter().take(drop_count) {
            let _ = fs::remove_file(path);
        }
    }
}

fn bundled_linux_gnu_lld_flags(ctx: &Ctx, inv: &Invocation, rustc: Option<&str>, target: &str) -> Option<Vec<String>> {
    let sysroot = rustc_sysroot(ctx, inv, rustc)?;
    let ld_lld = bundled_linux_lld_path(sysroot, target)?;
    let gcc_ld_dir = ld_lld.parent()?;
    let dir = gcc_ld_dir.to_str()?;
    Some(vec![format!("-Clink-arg=-B{dir}"), "-Clink-arg=-fuse-ld=lld".to_string()])
}

/// Select the linker flags, store-key tag, and optional fallback plan on
/// native Linux GNU hosts (`target == host`, `*-unknown-linux-gnu`).
fn select_linux_gnu_linker(ctx: &Ctx, inv: &Invocation, rustc: Option<&str>) -> Option<LinkerSelection> {
    if !inv.is_link() {
        return None;
    }
    let target = inv.target.unwrap_or(ctx.host.as_str());
    if target != ctx.host || !target.ends_with("-unknown-linux-gnu") {
        return None;
    }
    if has_explicit_linux_gnu_linker(&inv.hashed) {
        return None;
    }
    match &ctx.linker {
        ForgeLinker::External { kind, shim_dir, version, disable_rustc_lld } => {
            if shim_dir.join("ld").exists()
                && let Some(dir) = shim_dir.to_str()
            {
                let mut flags = Vec::with_capacity(2);
                if *disable_rustc_lld
                    && target == "x86_64-unknown-linux-gnu"
                    && !has_explicit_linker_features(&inv.hashed)
                {
                    flags.push("-Clinker-features=-lld".to_string());
                }
                flags.push(format!("-Clink-arg=-B{dir}"));
                let tag = format!("forge:linux-linker={}:{version}", kind.as_str());
                let (fallback_name, fallback_flags, fallback_tag) = match bundled_linux_gnu_lld_flags(ctx, inv, rustc, target) {
                    Some(lld_flags) => ("rust-lld", lld_flags, Some("forge:linux-rust-lld")),
                    None => ("system linker", Vec::new(), None),
                };
                let fallback = Some(LinkerFallbackSpec {
                    primary_name: kind.as_str(),
                    fallback_name,
                    primary_flags: flags.clone(),
                    fallback_flags,
                    primary_tag: tag.clone(),
                    fallback_tag,
                });
                return Some(LinkerSelection { flags, tag, fallback });
            }
            // Shim disappeared on disk: degrade cleanly to bundled `rust-lld`.
        }
        ForgeLinker::System { disable_rustc_lld } => {
            if *disable_rustc_lld
                && target == "x86_64-unknown-linux-gnu"
                && !has_explicit_linker_features(&inv.hashed)
            {
                return Some(LinkerSelection {
                    flags: vec!["-Clinker-features=-lld".to_string()],
                    tag: "forge:linux-no-lld".to_string(),
                    fallback: None,
                });
            }
            return None;
        }
        ForgeLinker::Default | ForgeLinker::Lld => {}
    }
    match ctx.no_lld {
        NoLld::SkipForge => return None,
        NoLld::DisableRustc => {
            if target == "x86_64-unknown-linux-gnu" && !has_explicit_linker_features(&inv.hashed) {
                return Some(LinkerSelection {
                    flags: vec!["-Clinker-features=-lld".to_string()],
                    tag: "forge:linux-no-lld".to_string(),
                    fallback: None,
                });
            }
            return None;
        }
        NoLld::Off => {}
    }
    let flags = bundled_linux_gnu_lld_flags(ctx, inv, rustc, target)?;
    Some(LinkerSelection {
        flags,
        tag: "forge:linux-rust-lld".to_string(),
        fallback: None,
    })
}

/// On native Linux GNU hosts (`target == host`, `*-unknown-linux-gnu`),
/// configure the active Forge linker (`wild`, `mold`, bundled `rust-lld`, or
/// `system` / `FORGE_NO_LLD=1`) unless an explicit user linker was configured.
/// Returns a store-key tag whenever flags were injected.
#[cfg_attr(not(test), allow(dead_code))]
fn default_linux_gnu_linker(ctx: &Ctx, inv: &Invocation, rustc: Option<&str>, extra: &mut Vec<String>) -> Option<String> {
    let sel = select_linux_gnu_linker(ctx, inv, rustc)?;
    extra.extend(sel.flags);
    Some(sel.tag)
}

/// On native Windows MSVC hosts (`target == host`, `*-pc-windows-msvc`),
/// inject bundled `rust-lld` (`lld-link` flavor) when explicitly opted in via
/// `FORGE_LINKER=lld`, preserving `/DEBUG:NONE` and `/Brepro` for host tools
/// and providing an automatic fallback to `link.exe` on link failure.
fn select_windows_msvc_linker(ctx: &Ctx, inv: &Invocation, rustc: Option<&str>) -> Option<LinkerSelection> {
    if ctx.linker != ForgeLinker::Lld || !inv.is_link() {
        return None;
    }
    let target = inv.target.unwrap_or(ctx.host.as_str());
    if target != ctx.host || !target.ends_with("-pc-windows-msvc") {
        return None;
    }
    if has_explicit_linker(inv.hashed.iter().copied()) {
        return None;
    }
    let sysroot = rustc_sysroot(ctx, inv, rustc)?;
    bundled_windows_rust_lld_path(sysroot, target)?;
    let flags = vec!["-Clinker=rust-lld".to_string()];
    let tag = "forge:windows-lld-link".to_string();
    let fallback = Some(LinkerFallbackSpec {
        primary_name: "lld-link",
        fallback_name: "link.exe",
        primary_flags: flags.clone(),
        fallback_flags: Vec::new(),
        primary_tag: tag.clone(),
        fallback_tag: None,
    });
    Some(LinkerSelection { flags, tag, fallback })
}

#[cfg(test)]
fn default_windows_msvc_linker(ctx: &Ctx, inv: &Invocation, rustc: Option<&str>, extra: &mut Vec<String>) -> Option<&'static str> {
    let sel = select_windows_msvc_linker(ctx, inv, rustc)?;
    extra.extend(sel.flags);
    Some("forge:windows-lld-link")
}

/// Select host linker flags (native Linux GNU or opt-in Windows MSVC `lld`).
fn select_host_linker(ctx: &Ctx, inv: &Invocation, rustc: Option<&str>) -> Option<LinkerSelection> {
    select_linux_gnu_linker(ctx, inv, rustc).or_else(|| select_windows_msvc_linker(ctx, inv, rustc))
}

/// Rustdoc compiles doctests itself and Cargo forwards its resolved linker and
/// rustdocflags on this command line.
fn rustdoc_linker_flags<'a>(host: &str, args: impl Iterator<Item = &'a str>) -> &'static [&'static str] {
    let mut args = args;
    let mut target = None;
    let mut test = false;
    let mut codegen = Vec::new();
    while let Some(arg) = args.next() {
        match arg {
            "--" => break,
            "--test" => test = true,
            "--target" => target = args.next(),
            "--test-args" => {
                args.next();
            }
            "-C" | "--codegen" => codegen.extend(args.next().map(|value| (arg, value))),
            _ => {
                if let Some(value) = arg.strip_prefix("--target=") {
                    target = Some(value);
                } else if let Some(value) = arg.strip_prefix("-C").or_else(|| arg.strip_prefix("--codegen=")) {
                    codegen.push(("-C", value));
                }
            }
        }
    }
    match target.filter(|_| test) {
        Some(WINDOWS_MSVC) if !host.split('-').any(|part| part == "windows")
            && !has_linker_or_flavor(codegen.iter().copied()) => &["-Clinker=rust-lld"],
        Some(target) if cross_musl_linker(host, target, &codegen) => &MUSL_LINKER_FLAGS,
        _ => &[],
    }
}

/// Rustdoc's arguments as it reads them: each `@path` is replaced by the
/// lines of that file, which are not expanded again. Cargo passes a doc
/// test's arguments that way when they would make the command line too long
/// (32 KiB on Windows). None without an argfile, or with one Forge cannot
/// read: rustdoc then says why.
fn expand_rustdoc_argfiles(args: &[OsString]) -> Option<Vec<OsString>> {
    if !args.iter().any(|arg| arg.as_encoded_bytes().starts_with(b"@")) {
        return None;
    }
    let mut expanded = Vec::with_capacity(args.len());
    for arg in args {
        match arg.to_str().and_then(|arg| arg.strip_prefix('@')) {
            Some(path) => expanded.extend(fs::read_to_string(path).ok()?.lines().map(OsString::from)),
            None => expanded.push(arg.clone()),
        }
    }
    Some(expanded)
}

/// Writes rustdoc's arguments to a new argfile, one a line, and returns the
/// `@path` argument that names it. The file goes with the directory.
fn write_rustdoc_argfile(args: &[OsString]) -> io::Result<(crate::private_tmp::PrivateDir, OsString)> {
    let mut text = String::new();
    for arg in args {
        // Rustdoc reads lines, without their final `\r`.
        let Some(line) = arg.to_str().filter(|line| !line.contains('\n') && !line.ends_with('\r')) else {
            return Err(io::Error::new(io::ErrorKind::InvalidInput, format!("argument `{}` is not one line", arg.to_string_lossy())));
        };
        text.push_str(line);
        text.push('\n');
    }
    let dir = crate::private_tmp::PrivateDir::new("rustdoc-args")?;
    dir.create_file("args")?.write_all(text.as_bytes())?;
    let mut arg = OsString::from("@");
    arg.push(dir.path().join("args"));
    Ok((dir, arg))
}

pub fn run_rustdoc(rustdoc: &OsStr, mut args: Vec<OsString>) -> i32 {
    let host = std::env::var("__FORGE_HOST").unwrap_or_else(|_| HOST_TARGET.to_owned());
    let bootstrap_disabled = rustc_bootstrap_disabled();
    // With an argfile, the options Forge reads and the backend flag it may
    // drop are in it.
    let mut expanded = expand_rustdoc_argfiles(&args);
    let read = expanded.as_mut().unwrap_or(&mut args);
    let count = read.len();
    if let Some(flag) = std::env::var_os("__FORGE_RUSTDOC_BACKEND_FLAG") {
        if bootstrap_disabled {
            read.retain(|arg| arg != &flag);
        } else {
            crate::front::gate_doctest_backend(read, &flag, &host);
        }
    }
    // Forge only drops arguments.
    let edited = read.len() != count;
    let extra = rustdoc_linker_flags(&host, read.iter().map(|arg| arg.to_str().unwrap_or_default()));
    let needs_bootstrap = !bootstrap_disabled
        && std::env::var_os("__FORGE_RUSTC_BOOTSTRAP").is_some()
        && read.iter().any(|a| a.to_str().is_some_and(|s| s.starts_with("-Zcodegen-backend=")));
    // The command line stays short: Cargo's argfile goes on as it is, after
    // the flags Forge adds, and edited arguments go in a file of their own.
    let argfile = match expanded {
        Some(expanded) if edited => match write_rustdoc_argfile(&expanded) {
            Ok(argfile) => Some(argfile),
            Err(e) => {
                eprintln!("forge: cannot write rustdoc's arguments to a file: {e}");
                return 1;
            }
        },
        _ => None,
    };
    let mut cmd = Command::new(rustdoc);
    cmd.args(extra);
    match &argfile {
        Some((_, arg)) => cmd.arg(arg),
        None => cmd.args(args),
    };
    cmd.env_remove("__FORGE_RUSTDOC")
        .env_remove("__FORGE_RUSTDOC_BACKEND_FLAG")
        .env_remove("__FORGE_RUSTC_BOOTSTRAP");
    if needs_bootstrap {
        cmd.env("RUSTC_BOOTSTRAP", "1");
    }
    crate::s3::strip_child_env(&mut cmd);
    match crate::child::status(&mut cmd) {
        Ok(status) => status.code().unwrap_or(1),
        Err(e) => {
            eprintln!("forge: cannot run {}: {e}", Path::new(rustdoc).display());
            1
        }
    }
}

/// A link step on macOS starts three more processes than the linker:
/// rustc asks `xcrun` where the SDK is, `/usr/bin/cc` is a shim that asks
/// the same machinery where the compiler driver is, and a release build
/// (`-C strip=debuginfo`) runs `rust-objcopy` on the result: 5 to 20 ms each,
/// one after the other, in every build script, proc-macro and executable
/// (three of them on the critical path of a cold build). The front-end
/// asks `xcrun` both questions once, for the whole build, while cargo
/// starts ([`link_tools_file`]); here the answers go to rustc:
/// `-C linker`, the driver itself, and `SDKROOT`, which rustc takes as
/// the answer to its own question. Same linker, same arguments: the same
/// output. Returns the value for `SDKROOT`.
///
/// The executable's `strip` stays: it also drops from the string table
/// the names the linker removed from the symbol table. A build script or
/// a proc-macro is not shipped: its linker is told not to write the debug
/// notes (`-S`), which is the part of stripping that matters there (they
/// name object files by their path, and would keep the output out of the
/// store).
///
/// On MSVC the linker always writes a PDB, which names every object and
/// archive it read by its path in the target directory, and the PDB's
/// signature and the link's timestamp go into the DLL or executable: a
/// build script or a proc-macro was never stored, and every link of one
/// gave a new file, so each crate built against a proc-macro got a new key.
/// When cargo asked for no debug info there (`-C strip=debuginfo`, as for
/// build scripts and proc-macros by default), the linker writes no PDB
/// (`/DEBUG:NONE`) and derives the timestamp from the content (`/Brepro`):
/// the same unit links to the same bytes in any target directory.
///
/// None of this is in the key: it is how the same link is run.
fn link_step(ctx: &Ctx, inv: &Invocation, args: &[String], extra: &mut Vec<String>) -> Option<String> {
    if !inv.is_link() {
        return None;
    }
    // Cross-linking x86_64-pc-windows-msvc from a non-Windows host uses rustc's
    // bundled `rust-lld` (`lld-link` flavor) when no linker was specified.
    if !cfg!(windows) && inv.target == Some(WINDOWS_MSVC) {
        if !inv.has_explicit_linker() {
            extra.push("-Clinker=rust-lld".to_string());
        }
        return None;
    }
    let host_only = inv.crate_name.starts_with("build_script_") || inv.crate_types.contains(&"proc-macro");
    let strips = args.windows(2).any(|w| w[0] == "-C" && w[1] == "strip=debuginfo") || args.iter().any(|a| a == "-Cstrip=debuginfo");
    if host_only && strips && inv.effective_target().ends_with("-windows-msvc") && msvc_linker(inv.hashed.iter().copied()) {
        extra.push("-Clink-arg=/DEBUG:NONE".to_string());
        extra.push("-Clink-arg=/Brepro".to_string());
        return None;
    }
    let mac = cfg!(target_os = "macos") && inv.target.is_none_or(|t| t.ends_with("-apple-darwin"));
    if !mac {
        return None;
    }
    if host_only && strips {
        extra.push("-Cstrip=none".to_string());
        extra.push("-Clink-arg=-Wl,-S".to_string());
    }
    let answers = fs::read_to_string(link_tools_file(ctx.session.as_deref()?)).ok()?;
    let mut answers = answers.lines().map(|l| Some(l.to_string()).filter(|l| l.starts_with('/')));
    let (cc, sdk) = (answers.next().flatten(), answers.next().flatten());
    if let (Some(cc), false) = (cc, has_explicit_linker(inv.hashed.iter().copied())) {
        extra.push(format!("-Clinker={cc}"));
    }
    sdk.filter(|_| std::env::var_os("SDKROOT").is_none())
}

/// Choose the macOS linker `-Wl,-oso_prefix` flag and optional K1 cache-key
/// tag for a cacheable link.
///
/// Apple's linker embeds the path of every input object as an `N_OSO` stab,
/// and `lldb` / `dsymutil` resolve relative `N_OSO` paths against CWD (the
/// workspace root):
/// - Uncacheable and warm-incremental links omit `-oso_prefix` so they keep
///   valid absolute `N_OSO` paths debuggable from any CWD.
/// - Cacheable links whose `target_dir` lies strictly inside the workspace
///   root (or `cwd` when workspace relocation is off) strip that root (`.`
///   when at the root, else `{root}/`), preserving `target/debug/deps/...` so
///   `lldb` and `dsymutil` work zero-config from the workspace root. Keying
///   `forge:oso-rel=<rel>` on unstripped links prevents `target/` vs
///   `target-alt/` or external `CARGO_TARGET_DIR` collisions while sharing
///   standard `target/` worktrees and stripped `--release` builds.
/// - External `CARGO_TARGET_DIR` links strip `target_dir/` so cross-target-dir
///   caching stays intact.
fn macos_oso_prefix(
    inv: &Invocation,
    no_store: bool,
    target_dir: Option<&str>,
    workspace: Option<&Workspace>,
    cwd: &Path,
    rel_out_str: Option<&str>,
) -> Option<(String, Option<String>)> {
    if !cfg!(target_os = "macos")
        || no_store
        || inv.uncacheable.is_some()
        || !inv.is_link()
        || inv.crate_types.contains(&"proc-macro")
        || !inv.target.is_none_or(|t| t.contains("-apple-"))
    {
        return None;
    }
    let t = target_dir?;
    let t_canon = fs::canonicalize(t).ok();
    let in_root = if let Some(ws) = workspace {
        t_canon
            .as_deref()
            .and_then(|tc| tc.strip_prefix(&ws.real).ok())
            .filter(|rel| !rel.as_os_str().is_empty())
            .and_then(|rel| rel.to_str())
            .map(|rel| (ws.cwd_is_root(cwd), ws.real.as_str(), rel))
    } else {
        let cwd_canon = cwd.canonicalize().ok();
        cwd_canon.as_deref().and_then(|cc| {
            let rel = t_canon.as_deref()?.strip_prefix(cc).ok()?;
            (!rel.as_os_str().is_empty()).then_some(rel)?.to_str().map(|rel| (true, "", rel))
        })
    };
    if let Some((at_root, root_real, rel_target)) = in_root {
        let flag = if at_root {
            "-Clink-arg=-Wl,-oso_prefix,.".to_string()
        } else {
            format!("-Clink-arg=-Wl,-oso_prefix,{root_real}/")
        };
        let key_tag = (!inv.strips_debuginfo()).then(|| {
            let rel = rel_target.replace('\\', "/");
            format!("forge:oso-rel={rel}")
        });
        return Some((flag, key_tag));
    }
    let oso_dir = if rel_out_str.is_some() {
        t_canon.and_then(|p| p.into_os_string().into_string().ok())
    } else {
        None
    };
    let prefix = oso_dir.as_deref().unwrap_or(t);
    Some((format!("-Clink-arg=-Wl,-oso_prefix,{prefix}/"), None))
}

/// Where the front-end leaves what `xcrun` answered: the path of the
/// compiler driver, then the path of the macOS SDK, one per line (empty:
/// leave the question to rustc).
pub fn link_tools_file(session: &Path) -> PathBuf {
    session.with_extension("link")
}

fn exec_plain(compiler: &[String], args: &[String], extra: &[String], sdkroot: Option<&str>, bootstrap: bool) -> i32 {
    exec_plain_with_job(compiler, args, extra, sdkroot, bootstrap, None)
}

fn exec_plain_with_job(
    compiler: &[String],
    args: &[String],
    extra: &[String],
    sdkroot: Option<&str>,
    bootstrap: bool,
    job: Option<crate::scheduler::JobProfile>,
) -> i32 {
    let mut lease = crate::scheduler::Lease::acquire_for(job);
    let (mut cmd, _args_file) = command(compiler, args, extra, sdkroot, bootstrap);
    let spawned = lease.spawn(&mut cmd);
    match spawned.and_then(|child| lease.wait_and_record(child)) {
        Ok(s) => s.code().unwrap_or(1),
        Err(e) => {
            eprintln!("forge: cannot run {}: {e}", compiler[0]);
            1
        }
    }
}

/// How rustc ended: its exit code, or the signal that killed it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Exit {
    code: Option<i32>,
    signal: Option<i32>,
}

/// What [`run_rustc`] does with rustc's stderr besides passing it to cargo
/// as it comes.
#[derive(Default)]
struct Forward<'a> {
    /// The unit is compiled again with LLVM if the backend fails on it
    /// ([`retry_with_llvm`]): from the first line that says rustc failed
    /// ([`starts_failure`]) on, nothing goes to cargo until the wrapper
    /// knows whether it retries. A unit that compiles holds nothing back.
    hold_failure: bool,
    /// A retry's: the lines of the first attempt cargo already has (the
    /// metadata's notification, which cargo must not get twice, and the
    /// warnings), counted, and not passed on again.
    seen: HashMap<&'a [u8], usize>,
    /// A retry's: the directory it writes the metadata and the dep-info to
    /// ([`retry_with_llvm`]). Their notifications are not passed on.
    hidden: Option<&'a Path>,
    /// Set by `run_rustc`: what it held back.
    held: Option<Held>,
    /// A retry's: LLVM generates the code ([`LLVM_CODEGEN_ENV`]).
    llvm_codegen: bool,
}

/// What [`run_rustc`] held back of the stderr it returns: from `from` on,
/// but the metadata's notifications (`passed`), which went to cargo as
/// they came, for it to start the crates that depend on this one.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
struct Held {
    from: usize,
    passed: Vec<std::ops::Range<usize>>,
}

impl Held {
    /// The lines of `stderr` cargo got.
    fn told<'s>(&self, stderr: &'s [u8]) -> impl Iterator<Item = &'s [u8]> {
        let before = stderr.get(..self.from).unwrap_or(stderr);
        before.split_inclusive(|&b| b == b'\n').chain(self.passed.iter().filter_map(|r| stderr.get(r.clone())))
    }

    /// What cargo did not get of `stderr`, in order.
    fn kept(&self, stderr: &[u8]) -> Vec<u8> {
        let mut kept = Vec::new();
        let mut at = self.from.min(stderr.len());
        for r in &self.passed {
            kept.extend_from_slice(stderr.get(at..r.start).unwrap_or_default());
            at = r.end.max(at);
        }
        kept.extend_from_slice(stderr.get(at..).unwrap_or_default());
        kept
    }
}

/// Is this line of rustc's stderr the notification of the crate's metadata?
fn announces_metadata(line: &[u8]) -> bool {
    line.starts_with(b"{\"$message_type\":\"artifact\"") && contains(line, b"\"emit\":\"metadata\"")
}

/// Does this line of rustc's stderr start its failure: a JSON error (the
/// first `"level"` of a diagnostic is its own, its children's come after
/// it), an error in rustc's human-readable format, or a panic?
fn starts_failure(line: &[u8]) -> bool {
    if line.starts_with(b"{") {
        if !line.starts_with(b"{\"$message_type\":\"diagnostic\"") {
            return false;
        }
        const LEVEL: &[u8] = b"\"level\":\"";
        return memchr::memmem::find(line, LEVEL).is_some_and(|at| line[at + LEVEL.len()..].starts_with(b"error"));
    }
    // `thread 'rustc' panicked at`, or with the thread's id after its name.
    line.starts_with(b"error") || (line.starts_with(b"thread '") && contains(line, b" panicked at "))
}

/// Writes the lines [`run_rustc`] held back of `stderr` to cargo, after all.
fn release_held(stderr: &[u8], held: Option<&Held>) {
    if let Some(kept) = held.map(|held| held.kept(stderr)).filter(|kept| !kept.is_empty()) {
        let mut err = io::stderr();
        let _ = err.write_all(&kept);
        let _ = err.flush();
    }
}

/// Runs `compiler`, forwarding its stdout and stderr and calling `before_line`
/// before forwarding a stderr line to cargo and `after_line` after forwarding
/// it (so non-blocking post-processing like leak scanning does not stall
/// cargo's pipelined compilation of dependent crates). The directories of
/// `paths` that are remapped in the outputs are real in the messages.
/// `forward` says which lines wait or are not passed on at all.
#[allow(clippy::too_many_arguments)]
fn run_rustc<T>(
    compiler: &[String],
    args: &[String],
    extra: &[String],
    sdkroot: Option<&str>,
    bootstrap: bool,
    paths: Option<&Paths>,
    job: Option<crate::scheduler::JobProfile>,
    rel_out_dir: Option<(&str, &str)>,
    forward: &mut Forward<'_>,
    mut before_line: impl FnMut(&[u8]) -> T,
    mut after_line: impl FnMut(T),
) -> io::Result<(Exit, Vec<u8>, Vec<u8>)> {
    let mut lease = crate::scheduler::Lease::acquire_for(job);
    let (mut cmd, _args_file) = command(compiler, args, extra, sdkroot, bootstrap);
    if forward.llvm_codegen {
        cmd.env(LLVM_CODEGEN_ENV, "1");
    }
    let mut child = lease.spawn(cmd.stdout(Stdio::piped()).stderr(Stdio::piped()))?;
    let mut child_out = child.stdout.take().unwrap();
    let out_thread = std::thread::spawn(move || {
        let mut all = Vec::new();
        let mut buf = [0u8; 8192];
        while let Ok(n) = child_out.read(&mut buf) {
            if n == 0 {
                break;
            }
            let _ = io::stdout().write_all(&buf[..n]);
            all.extend_from_slice(&buf[..n]);
        }
        all
    });
    let mut stderr_all = Vec::new();
    let mut reader = BufReader::new(child.stderr.take().unwrap());
    let mut line = Vec::new();
    // Where the empty lines that wait for the next one start.
    let mut blank_from: Option<usize> = None;
    forward.held = None;
    loop {
        line.clear();
        match reader.read_until(b'\n', &mut line) {
            Ok(0) | Err(_) => break,
            Ok(_) => {}
        }
        if let Some((rel, abs)) = rel_out_dir
            && let Some(expanded) = expand_rel_out_dir_in_artifact(&line, rel, abs)
        {
            line = expanded;
        }
        if let Some(paths) = paths
            && paths.remapped().any(|(dir, _)| contains(&line, dir.as_bytes()))
            && let Ok(text) = std::str::from_utf8(&line)
            && let Cow::Owned(text) = paths.unmap(text)
        {
            line = text.into_bytes();
        }
        if forward.hold_failure && forward.held.is_none() {
            if starts_failure(&line) {
                forward.held = Some(Held { from: blank_from.take().unwrap_or(stderr_all.len()), passed: Vec::new() });
            } else if line.iter().all(u8::is_ascii_whitespace) {
                // rustc writes an empty line before a panic: it waits for
                // the next one.
                blank_from.get_or_insert(stderr_all.len());
                stderr_all.extend_from_slice(&line);
                continue;
            } else if let Some(at) = blank_from.take() {
                let _ = io::stderr().write_all(&stderr_all[at..]);
            }
        }
        // (Empty but in a retry.)
        let mut seen = false;
        if !forward.seen.is_empty()
            && let Some(n) = forward.seen.get_mut(line.as_slice())
        {
            seen = true;
            *n -= 1;
            if *n == 0 {
                forward.seen.remove(line.as_slice());
            }
        }
        // A retry's metadata and dep-info, which cargo does not use.
        if let Some(dir) = forward.hidden
            && line.starts_with(b"{\"$message_type\":\"artifact\"")
            && std::str::from_utf8(&line).ok().and_then(reported_artifact).is_some_and(|path| path.starts_with(dir))
        {
            seen = true;
        }
        let pass = !seen
            && match forward.held.as_mut() {
                None => true,
                // Held back or not, the metadata goes on right away: cargo
                // starts the dependents with it (a proc-macro may print
                // `error` and compile all the same).
                Some(held) if announces_metadata(&line) => {
                    held.passed.push(stderr_all.len()..stderr_all.len() + line.len());
                    true
                }
                Some(_) => false,
            };
        if pass {
            let deferred = before_line(&line);
            let mut err = io::stderr();
            let _ = err.write_all(&line);
            let _ = err.flush();
            after_line(deferred);
        }
        stderr_all.extend_from_slice(&line);
    }
    if let Some(at) = blank_from {
        let _ = io::stderr().write_all(&stderr_all[at..]);
    }
    let status = lease.wait_and_record(child)?;
    #[cfg(unix)]
    let signal = std::os::unix::process::ExitStatusExt::signal(&status);
    #[cfg(windows)]
    let signal = None;
    let exit = Exit { code: status.code(), signal };
    Ok((exit, stderr_all, out_thread.join().unwrap_or_default()))
}

/// Where it is recorded that the Forge backend cannot compile this unit.
/// The key holds the plugin's hash: a newer plugin gets another try.
fn llvm_only_marker(ctx: &Ctx, inv: &Invocation) -> PathBuf {
    let mut h = Hasher::derive_key("forge store v2 llvm only");
    h.field(&ctx.rustc_id);
    h.field(&ctx.backend_id);
    for (flag, value) in &inv.hashed {
        h.field(flag);
        h.field(value);
    }
    ctx.store_root.join(store::STORE_VERSION).join("llvm-only").join(h.hex())
}

/// How the recorded reason of a fallback starts when the plugin panicked.
pub const PANIC_REASON: &str = "the backend panicked at ";

/// The first panic in rustc's stderr, on one line: `<file>:<line>:<col>:
/// <first line of the message>` (later panics are the threads that waited
/// for the first one).
fn panic_message(stderr: &str) -> Option<String> {
    let mut lines = stderr.lines();
    let at = lines.by_ref().find_map(|l| l.strip_prefix("thread '")?.split_once(" panicked at ").map(|(_, at)| at))?;
    let msg = lines.next().unwrap_or("").trim();
    let msg: String = if msg.chars().count() > 300 { msg.chars().take(300).chain("...".chars()).collect() } else { msg.into() };
    Some(format!("{} {msg}", at.trim()).trim_end().to_string())
}

/// The store of `ctx`'s LLVM-only markers, and of the notes kept next to
/// them. They are written as the store writes its own files: private, in
/// private directories, and never through a symbolic link.
fn marker_store(ctx: &Ctx) -> store::Store {
    store::Store::new(&ctx.store_root)
}

/// The reason recorded in an LLVM-only marker (`<crate>: <reason>`).
fn marker_reason(marker: &Path) -> String {
    let text = fs::read_to_string(marker).unwrap_or_default();
    let line = text.lines().next().unwrap_or("");
    line.split_once(": ").map_or(line, |(_, r)| r).to_string()
}

/// A unit compiled with Forge failed. If the backend is to blame (an
/// unsupported construct, a crash), remember to use LLVM for this unit and
/// tell the front-end, which runs cargo again. The metadata rustc already
/// handed to dependent crates depends on the backend, so the retry cannot
/// happen here, behind cargo's back.
fn note_backend_failure(ctx: &Ctx, inv: &Invocation, marker: &Path, code: Option<i32>, stderr: &[u8]) {
    let Some(reason) = backend_failure_reason(code, stderr) else { return };
    if marker_store(ctx).write_file(marker, format!("{}: {reason}\n", inv.crate_name).as_bytes()).is_ok() {
        session_log(ctx, "fallback", inv, 0, 0, &reason);
        // LLVM will link this unit: the build the front-end runs next
        // compiles the libraries whole (see `run_invocation`).
        if inv.llvm_link_needs_whole_libraries(true) {
            session_log(ctx, "eager", inv, 0, 0, "");
        }
    }
}

/// Why a unit compiled with Forge failed, on one line, if the backend is to
/// blame (an unsupported construct, a crash) rather than the crate.
fn backend_failure_reason(code: Option<i32>, stderr: &[u8]) -> Option<String> {
    let text = String::from_utf8_lossy(stderr);
    // The plugin names itself in what it does not support; a failure of
    // Forge's own code generation (register allocation, encoding...) says
    // `forge failed to compile <module>`.
    let blamed = text.lines().find(|l| l.contains("rustc_codegen_forge") || l.contains("forge failed to compile "));
    let crashed = code.is_none() || text.contains("internal compiler error") || text.contains("the compiler unexpectedly panicked");
    if blamed.is_none() && !crashed {
        return None;
    }
    // A panic of the plugin is a bug of the backend, not a construct it
    // does not know yet: say what it said.
    let reason = match panic_message(&text) {
        Some(p) => format!("{PANIC_REASON}{p}"),
        None => blamed.and_then(|l| json_string_field(l, "message")).unwrap_or_else(|| "the backend crashed".into()),
    };
    Some(reason.replace(['\t', '\n', '\\'], " "))
}

/// How the recorded reason of a fallback starts when a proc-macro compiled
/// by Forge is to blame (`FORGE_HOST_MACROS`) ...
pub const HOST_REASON: &str = "as a proc-macro compiled by Forge, it ";

/// ... and for a host library that goes back to LLVM with it.
pub const HOST_LIB_REASON: &str = "a host library of the proc-macro ";

/// What the wrapper notes next to the artifacts of a host-recordable unit
/// (`<out-dir>/.forge-host/lib<name><extra-filename>`): enough to give the
/// unit, and the host libraries below it, back to LLVM from the rustc
/// invocation of another crate. Forge-compiled units store their LLVM-only
/// marker name (`Some`); LLVM-compiled units store `None` so dependency walks
/// still pass through them to reach Forge-compiled libraries underneath. Only
/// written and read with the option on; a record whose artifact was written
/// again since (by a build without the option) is no record.
#[derive(Debug, Clone, PartialEq, Eq)]
struct HostRecord {
    dir: PathBuf,
    /// The artifact's file name without its extension.
    lib: String,
    proc_macro: bool,
    crate_name: String,
    /// The name of the unit's LLVM-only marker (see [`llvm_only_marker`]) when
    /// Forge produced the artifact, or `None` for an LLVM-compiled
    /// pass-through dependency node.
    marker: Option<String>,
    /// The name of the unit's LLVM-only marker when LLVM produced this
    /// artifact because of a persisted or inline `llvm-only` fallback.
    llvm_marker: Option<String>,
    externs: Vec<PathBuf>,
}

fn artifact_stamp(md: &fs::Metadata) -> String {
    extern_stamp(md).unwrap_or_else(|| portable_artifact_stamp(md))
}

/// The identity a [`HostRecord`] keeps of its artifact: on Unix and Windows the
/// [`extern_stamp_path`] identity (device/volume, inode/file-id, length, mtime,
/// and Unix `st_ctime` / Windows `ChangeTime`), elsewhere [`portable_artifact_stamp`].
/// One field of the record's tab-separated head: no tab or newline in it.
fn artifact_stamp_path(path: &Path) -> Option<String> {
    let md = fs::metadata(path).ok()?;
    Some(extern_stamp_path_with_metadata(path, &md).unwrap_or_else(|| portable_artifact_stamp(&md)))
}

/// [`artifact_stamp_path`] fallback where there is no [`extern_stamp_path`]:
/// the length and modification time of [`stamp`], joined by `:` instead of its
/// tab.
fn portable_artifact_stamp(md: &fs::Metadata) -> String {
    stamp(md).replace('\t', ":")
}

impl HostRecord {
    fn of(inv: &Invocation, marker: Option<&Path>) -> HostRecord {
        HostRecord {
            dir: inv.out_dir.to_owned(),
            lib: format!("lib{}", inv.output_stem()),
            proc_macro: inv.crate_types.contains(&"proc-macro"),
            crate_name: inv.crate_name.to_owned(),
            marker: marker.map(|m| m.file_name().unwrap_or_default().to_string_lossy().into_owned()),
            llvm_marker: None,
            externs: inv.externs.iter().filter_map(|e| e.path.map(PathBuf::from)).collect(),
        }
    }

    fn with_llvm_marker(mut self, marker: Option<&Path>) -> HostRecord {
        if self.marker.is_none() {
            self.llvm_marker = marker.map(|m| m.file_name().unwrap_or_default().to_string_lossy().into_owned());
        }
        self
    }

    fn file(dir: &Path, lib: &str) -> PathBuf {
        dir.join(".forge-host").join(lib)
    }

    /// What the unit wrote: the shared library rustc loads (`.dylib` on
    /// macOS, `.so` on Linux), or the library the proc-macro links. Host
    /// code is compiled for this machine.
    fn artifact(&self) -> PathBuf {
        self.dir.join(format!("{}.{}", self.lib, if self.proc_macro { std::env::consts::DLL_EXTENSION } else { "rlib" }))
    }

    /// The record's text: a head of tab-separated fields (the format's
    /// version, the kind of unit, the crate's name, the marker or `-` for an
    /// LLVM-compiled pass-through node, and `stamp`, the artifact's
    /// [`artifact_stamp`]), then the externs, one a line.
    fn text(&self, stamp: &str) -> String {
        debug_assert!(!stamp.contains(['\t', '\n']), "{stamp:?} would split the record's head");
        let kind = if self.proc_macro { "proc-macro" } else { "lib" };
        let marker_field: std::borrow::Cow<'_, str> = match (self.marker.as_deref(), self.llvm_marker.as_deref()) {
            (Some(m), _) => std::borrow::Cow::Borrowed(m),
            (None, Some(m)) => std::borrow::Cow::Owned(format!("llvm:{m}")),
            (None, None) => std::borrow::Cow::Borrowed("-"),
        };
        let mut text = format!("2\t{kind}\t{}\t{marker_field}\t{stamp}\n", self.crate_name);
        for e in &self.externs {
            text += &format!("{}\n", e.display());
        }
        text
    }

    /// The record of `lib` in `dir` that `text` holds, and the stamp of the
    /// artifact it was written for. `None` for a record of another format:
    /// version 1 kept only the length and modification time, which a build
    /// that replaces the artifact can put back.
    fn parse<'t>(dir: &Path, lib: &str, text: &'t str) -> Option<(HostRecord, &'t str)> {
        let mut lines = text.lines();
        let head: Vec<&str> = lines.next()?.split('\t').collect();
        let [version, kind, crate_name, marker, stamp] = head[..] else { return None };
        if version != "2" {
            return None;
        }
        // The marker is a file of this store, whatever the record says; `-`
        // denotes an LLVM-compiled pass-through dependency node, and
        // `llvm:<hex>` denotes a unit compiled with LLVM due to a persisted
        // `llvm-only` marker.
        let is_hex64 = |s: &str| s.len() == 64 && s.bytes().all(|b| b.is_ascii_hexdigit());
        let (marker, llvm_marker) = if marker == "-" {
            (None, None)
        } else if let Some(m) = marker.strip_prefix("llvm:")
            && is_hex64(m)
        {
            (None, Some(m.to_string()))
        } else if is_hex64(marker) {
            (Some(marker.to_string()), None)
        } else {
            return None;
        };
        let record = HostRecord {
            dir: dir.to_path_buf(),
            lib: lib.to_string(),
            proc_macro: kind == "proc-macro",
            crate_name: crate_name.to_string(),
            marker,
            llvm_marker,
            externs: lines.map(PathBuf::from).collect(),
        };
        Some((record, stamp))
    }

    fn read(dir: &Path, lib: &str) -> Option<HostRecord> {
        let text = fs::read_to_string(Self::file(dir, lib)).ok()?;
        let (record, stamp) = Self::parse(dir, lib, &text)?;
        (artifact_stamp_path(&record.artifact()).as_deref() == Some(stamp)).then_some(record)
    }

    /// The record of the unit that made `artifact` (an `.rlib`, an
    /// `.rmeta`, a proc-macro's `.dylib`), if it was recorded as a host
    /// artifact or pass-through dependency node.
    fn of_artifact(artifact: &Path) -> Option<HostRecord> {
        Self::read(artifact.parent()?, artifact.file_stem()?.to_str()?)
    }

    /// Whether Forge produced this unit or any host-recordable library it
    /// transitively links.
    fn has_forge_code(&self) -> bool {
        if self.marker.is_some() {
            return true;
        }
        let mut seen = HashSet::new();
        let mut queue = self.externs.clone();
        while let Some(artifact) = queue.pop() {
            if !seen.insert(artifact.clone()) {
                continue;
            }
            let Some(lib) = Self::of_artifact(&artifact) else { continue };
            if lib.marker.is_some() {
                return true;
            }
            queue.extend(lib.externs);
        }
        false
    }

    fn write(&self) {
        let Some(stamp) = artifact_stamp_path(&self.artifact()) else { return };
        let _ = write_artifact_record(&Self::file(&self.dir, &self.lib), &self.text(&stamp));
    }
}

/// With the option on, after a unit was compiled or restored. Host-recordable
/// units always write a record: `Some(marker)` when Forge produced the
/// artifact, or `None` for an LLVM-compiled pass-through dependency node. Any
/// unit: it compiled, so what its last failure left to decide is decided (see
/// [`note_host_failure`]).
#[cfg(test)]
fn host_unit_done(ctx: &Ctx, inv: &Invocation, forge_marker: Option<&Path>) {
    host_unit_done_with_llvm(ctx, inv, forge_marker, None);
}

fn host_unit_done_with_llvm(ctx: &Ctx, inv: &Invocation, forge_marker: Option<&Path>, llvm_marker: Option<&Path>) {
    if !ctx.host_macros {
        return;
    }
    if inv.host_recordable() {
        HostRecord::of(inv, forge_marker).with_llvm_marker(llvm_marker).write();
    }
    let _ = fs::remove_file(host_state(ctx, inv, "pending"));
    let _ = fs::remove_file(host_state(ctx, inv, "cleared"));
}

fn scan_host_llvm_fallbacks_in(out_dir: &Path, llvm_only: &Path, out: &mut Vec<(String, String)>) {
    let Ok(rd) = fs::read_dir(out_dir.join(".forge-host")) else {
        return;
    };
    let mut names: Vec<String> = rd.flatten().filter_map(|e| e.file_name().into_string().ok()).collect();
    names.sort();
    for lib in names {
        let Some(rec) = HostRecord::read(out_dir, &lib) else {
            continue;
        };
        let Some(hex) = rec.llvm_marker.as_deref() else {
            continue;
        };
        let marker = llvm_only.join(hex);
        if fs::symlink_metadata(&marker).is_ok_and(|md| md.is_file()) {
            out.push((rec.crate_name, marker_reason(&marker)));
        }
    }
}

/// Host proc-macros and libraries in `profile_dir` (supporting both classic
/// `<profile>/deps/` and Cargo fine-grained `<profile>/build/<pkg>/<hash>/out/`
/// layouts) whose current artifact was compiled with LLVM due to a persisted
/// `llvm-only` marker that still exists in `store_root`. Returned as
/// `(crate_name, reason)` pairs in deterministic order so the front-end
/// reports persisted host fallbacks on every build, including when Cargo
/// considers the macro up to date.
pub fn persisted_host_llvm_fallbacks(profile_dir: &Path, store_root: &Path) -> Vec<(String, String)> {
    let llvm_only = store_root.join(store::STORE_VERSION).join("llvm-only");
    let mut out = Vec::new();
    // Classic Cargo layout: `<profile>/deps/.forge-host/`.
    scan_host_llvm_fallbacks_in(&profile_dir.join("deps"), &llvm_only, &mut out);
    // Fine-grained Cargo build-dir layout: `<profile>/build/<pkg>/<hash>/out/.forge-host/`.
    if let Ok(pkgs) = fs::read_dir(profile_dir.join("build")) {
        let mut pkg_dirs: Vec<PathBuf> = pkgs.flatten().map(|e| e.path()).collect();
        pkg_dirs.sort();
        for pkg_dir in pkg_dirs {
            scan_host_llvm_fallbacks_in(&pkg_dir.join("out"), &llvm_only, &mut out);
            let Ok(hashes) = fs::read_dir(pkg_dir) else { continue };
            let mut hash_dirs: Vec<PathBuf> = hashes.flatten().map(|e| e.path()).collect();
            hash_dirs.sort();
            for hash_dir in hash_dirs {
                scan_host_llvm_fallbacks_in(&hash_dir.join("out"), &llvm_only, &mut out);
            }
        }
    }
    out
}

/// The proc-macros with Forge-compiled code (either the proc-macro itself or a
/// library it transitively links) that the rustc of `inv` can load: the ones
/// `--extern` names, and the ones in the `-L dependency=` directories (a crate
/// can use a proc-macro that one of its dependencies re-exports: `serde`'s
/// derives are `serde_derive`'s).
fn host_macros_in_reach(inv: &Invocation) -> Vec<HostRecord> {
    let mut dirs: Vec<PathBuf> = Vec::new();
    let externs = inv.externs.iter().filter_map(|e| Path::new(e.path?).parent());
    for dir in inv.dep_dirs.iter().map(Path::new).chain(externs) {
        if !dirs.iter().any(|d| d == dir) {
            dirs.push(dir.to_path_buf());
        }
    }
    let mut found = Vec::new();
    for dir in dirs {
        let Ok(rd) = fs::read_dir(dir.join(".forge-host")) else { continue };
        let mut names: Vec<String> = rd.flatten().filter_map(|e| e.file_name().into_string().ok()).collect();
        names.sort();
        found.extend(names.iter().filter_map(|lib| HostRecord::read(&dir, lib)).filter(|r| r.proc_macro && r.has_forge_code()));
    }
    found
}

/// The file whose content tells the front-end that host code went back to
/// LLVM, or came back from it: one line per unit, for this compiler and
/// this plugin.
fn host_log(store_root: &Path, rustc_id: &str, backend_id: &str) -> PathBuf {
    let mut h = Hasher::derive_key("forge store v2 host log");
    h.field(rustc_id);
    h.field(backend_id);
    store_root.join(store::STORE_VERSION).join("llvm-only").join(format!("host-log-{}", &h.hex()[..32]))
}

fn host_log_append(ctx: &Ctx, lines: &str) {
    let _ = marker_store(ctx).append_private(&host_log(&ctx.store_root, &ctx.rustc_id, &ctx.backend_id), lines.as_bytes());
}

/// The value of `__FORGE_HOST_MACROS` for a build: it changes when host
/// code goes back to LLVM, and the front-end's configuration id with it
/// (see `front::compilation_config`), so that cargo compiles again the
/// units it holds for up to date.
pub fn host_generation(store_root: &Path, rustc_id: &str, backend_id: &str) -> String {
    match fs::read(host_log(store_root, rustc_id, backend_id)) {
        Ok(log) if !log.is_empty() => format!("1-{}", &hash::hex_of(&log)[..16]),
        _ => "1".to_string(),
    }
}

/// What the wrapper keeps about the unit `inv` between two attempts, next
/// to the markers: `pending`, the markers written because rustc failed on
/// it, until it says whether LLVM's proc-macros do better; `cleared`, that
/// they did not.
fn host_state(ctx: &Ctx, inv: &Invocation, what: &str) -> PathBuf {
    let marker = llvm_only_marker(ctx, inv);
    marker.with_file_name(format!("host-{what}-{}", marker.file_name().unwrap_or_default().to_string_lossy()))
}

/// What giving proc-macros back to LLVM did.
#[derive(Default)]
struct Demotion {
    /// The crate names of the proc-macros that went back now.
    macros: Vec<String>,
    /// The names of the markers written now: theirs and their libraries'.
    markers: Vec<String>,
    /// One of them had gone back already, and is not compiled again yet:
    /// another failure of this build said so first.
    already: bool,
}

/// Gives the proc-macros `macros`, and every host library Forge compiled
/// for them, back to LLVM.
fn demote_host_macros(ctx: &Ctx, macros: &[HostRecord], reason: &str) -> Demotion {
    let markers = marker_store(ctx);
    let dir = ctx.store_root.join(store::STORE_VERSION).join("llvm-only");
    let mut done = Demotion::default();
    let mut mark = |r: &HostRecord, reason: &str| -> (bool, bool) {
        let Some(name) = r.marker.as_deref() else {
            return (false, false);
        };
        let marker = dir.join(name);
        // A marker is a regular file: whatever else is there is replaced.
        if fs::symlink_metadata(&marker).is_ok_and(|md| md.is_file()) {
            return (false, true);
        }
        let new = markers.write_file(&marker, format!("{}: {reason}\n", r.crate_name).as_bytes()).is_ok();
        if new {
            done.markers.push(name.to_string());
        }
        (new, false)
    };
    let mut log = String::new();
    let mut names = Vec::new();
    let mut already = false;
    let mut seen = HashSet::new();
    for m in macros {
        let (marked_macro, macro_already) = mark(m, reason);
        already |= macro_already;
        if marked_macro {
            log += &format!("{}\t{reason}\n", m.crate_name);
        }
        // The libraries it links, and theirs: a record names the direct
        // ones. Walk through LLVM-compiled pass-through records (`marker: None`)
        // too so Forge-compiled transitive libraries underneath them are still
        // discovered and demoted.
        let mut marked_any_lib = false;
        let mut queue = m.externs.clone();
        while let Some(artifact) = queue.pop() {
            if !seen.insert(artifact.clone()) {
                continue;
            }
            let Some(lib) = HostRecord::of_artifact(&artifact) else { continue };
            let why = format!("{HOST_LIB_REASON}`{}`", m.crate_name);
            let (marked_lib, lib_already) = mark(&lib, &why);
            already |= lib_already;
            if marked_lib {
                log += &format!("{}\t{why}\n", lib.crate_name);
                marked_any_lib = true;
            }
            queue.extend(lib.externs);
        }
        if marked_macro || marked_any_lib {
            names.push(m.crate_name.clone());
        }
    }
    if !log.is_empty() {
        host_log_append(ctx, &log);
    }
    done.macros = names;
    done.already = already;
    done
}

/// The crates rustc says it cannot load, each with what it says.
fn unloadable_crates(stderr: &str) -> Vec<(String, String)> {
    let mut found = Vec::new();
    for what in ["can't find crate for `", "found invalid metadata files for crate `"] {
        for (at, _) in stderr.match_indices(what) {
            let name = &stderr[at + what.len()..];
            if let Some(end) = name.find('`')
                && !found.iter().any(|(n, _)| n == &name[..end])
            {
                found.push((name[..end].to_string(), format!("{what}{}`", &name[..end])));
            }
        }
    }
    found
}

/// The signals of a process that crashed, with this host's numbers (SIGBUS
/// and SIGSYS are 10 and 12 on macOS, 7 and 31 on Linux): SIGILL, SIGTRAP,
/// SIGABRT, SIGFPE, SIGKILL (what the macOS kernel does to a process that
/// runs code its signature does not cover), SIGBUS, SIGSEGV, SIGSYS. Not
/// the signals somebody sends to stop a build.
#[cfg(unix)]
const CRASH_SIGNALS: [i32; 8] = [libc::SIGILL, libc::SIGTRAP, libc::SIGABRT, libc::SIGFPE, libc::SIGKILL, libc::SIGBUS, libc::SIGSEGV, libc::SIGSYS];
#[cfg(not(unix))]
const CRASH_SIGNALS: [i32; 8] = [4, 5, 6, 8, 9, 10, 11, 12];

/// Did rustc die, or lose its mind, while it could still be running a
/// proc-macro? Macro expansion is over before the dep-info is written.
fn crashed_expanding(inv: &Invocation, exit: Exit, stderr: &str, started: SystemTime) -> bool {
    let crashed = exit.signal.is_some_and(|s| CRASH_SIGNALS.contains(&s))
        || stderr.contains("internal compiler error")
        || stderr.contains("the compiler unexpectedly panicked");
    let dep_info = inv.out_dir.join(format!("{}.d", inv.output_stem()));
    let expanded = stderr.contains("\"emit\":\"dep-info\"") || fs::metadata(dep_info).and_then(|md| md.modified()).is_ok_and(|t| t >= started);
    crashed && !expanded
}

/// rustc crashed on this unit while expanding macros, with proc-macros of
/// Forge's to load: is it worth running it again before anything is
/// blamed? Once is not evidence: something else can kill a process (the
/// system short of memory, somebody's `kill`), and such a death leaves
/// nothing that says which proc-macro was running, if any.
fn crash_to_confirm(ctx: &Ctx, inv: &Invocation, exit: Exit, stderr: &[u8], started: SystemTime) -> bool {
    ctx.host_macros
        && ctx.backend.is_some()
        && crashed_expanding(inv, exit, &String::from_utf8_lossy(stderr), started)
        && !host_state(ctx, inv, "pending").exists()
        && !host_state(ctx, inv, "cleared").exists()
        && !host_macros_in_reach(inv).is_empty()
}

fn how_it_died(exit: Exit) -> String {
    match exit.signal {
        Some(n) => format!("was killed by signal {n}"),
        None => "crashed".to_string(),
    }
}

/// rustc failed on a unit, in a build whose proc-macros Forge compiles
/// (`FORGE_HOST_MACROS`). If one of them may be to blame (see the module
/// doc), it goes back to LLVM with its host libraries, and the front-end,
/// told by the session log, runs cargo again. `own_marker` is this unit's
/// marker when Forge compiled it. Returns whether a proc-macro was blamed.
///
/// That much is a suspicion: the failure is one a broken proc-macro
/// causes, and rustc does not say more. What decides is the next attempt
/// on the same unit, with LLVM's proc-macros. It gets further (the unit
/// compiles, or fails on something else): the fallback is remembered, as
/// for a crate the backend cannot compile. It fails the same way: Forge
/// was not to blame, the markers are removed, and the unit is known to
/// fail by itself, until it compiles.
///
/// A proc-macro that panics, or whose output does not compile, is not
/// blamed at all: an LLVM-compiled one does the same for the same input,
/// and what rustc said is for the user. Only a note names the option then.
fn note_host_failure(ctx: &Ctx, inv: &Invocation, own_marker: Option<&Path>, exit: Exit, stderr: &[u8], started: SystemTime) -> bool {
    if !ctx.host_macros || ctx.backend.is_none() {
        return false;
    }
    let text = String::from_utf8_lossy(stderr);
    let one_line = |s: String| -> String {
        let s = s.replace(['\t', '\n', '\\'], " ");
        if s.chars().count() > 300 { s.chars().take(300).chain("...".chars()).collect() } else { s }
    };
    let reach = host_macros_in_reach(inv);
    // The failures a broken proc-macro causes, with the proc-macros that
    // may be the one. First: this unit is a proc-macro of Forge's, and the
    // linker refuses its objects, or the ones of its libraries.
    let proc_macro = inv.crate_types.contains(&"proc-macro");
    let link_error = text.lines().find(|l| l.contains("linking with `") && l.contains("` failed"));
    let unloadable = unloadable_crates(&text);
    // `kind`: what a second failure must be to be the same one (for a
    // crate rustc cannot load, of one of the same crates).
    let (kind, suspects, why): (String, Vec<HostRecord>, String) = if let Some(line) = link_error.filter(|_| proc_macro && inv.host_code(ctx)) {
        let said = json_string_field(line, "message").unwrap_or_else(|| line.trim().to_string());
        let record = HostRecord::of(inv, own_marker);
        ("link".into(), record.has_forge_code().then_some(record).into_iter().collect(), format!("did not link ({said})"))
    } else if !unloadable.is_empty() {
        // rustc names the crate it cannot load: by the name this crate
        // gives it (`--extern`), or by its own (a re-exported proc-macro).
        // (The text also holds the example of the error's explanation.)
        let names = |r: &HostRecord, name: &str| {
            let direct = |e: &Extern<'_>| e.spec.rsplit(':').next() == Some(name) && e.path.map(Path::new) == Some(r.artifact().as_path());
            r.crate_name == name || inv.externs.iter().any(direct)
        };
        let named: Vec<HostRecord> = reach.iter().filter(|r| unloadable.iter().any(|(name, _)| names(r, name))).cloned().collect();
        let said: Vec<&str> = unloadable.iter().filter(|(name, _)| reach.iter().any(|r| names(r, name))).map(|(_, said)| said.as_str()).collect();
        let crates: Vec<&str> = unloadable.iter().map(|(name, _)| name.as_str()).collect();
        (format!("load {}", crates.join(" ")), named, format!("could not be loaded by rustc ({}, compiling `{}`)", said.join(", "), inv.crate_name))
    } else if crashed_expanding(inv, exit, &text, started) {
        // rustc's own crash handler prints the stack, with the name of
        // each image cut at 35 characters: the proc-macros on it, or, when
        // nothing says which was running, all it could load.
        let image = |r: &HostRecord| format!("{}.{}", r.lib, std::env::consts::DLL_EXTENSION).chars().take(35).collect::<String>();
        let on_stack: Vec<HostRecord> = reach.iter().filter(|r| text.contains(&image(r))).cloned().collect();
        let why = format!("was loaded by a rustc that {}, twice, before macro expansion was over (compiling `{}`)", how_it_died(exit), inv.crate_name);
        ("crash".into(), if on_stack.is_empty() { reach.clone() } else { on_stack }, why)
    } else {
        // Not such a failure: with LLVM's proc-macros, if the last one
        // was, the unit got further.
        let _ = fs::remove_file(host_state(ctx, inv, "pending"));
        if ["proc macro panicked", "proc-macro derive panicked", "custom attribute panicked"].iter().any(|p| text.contains(p)) && !reach.is_empty() {
            let mut names: Vec<&str> = reach.iter().map(|r| r.crate_name.as_str()).collect();
            names.dedup();
            let more = names.len().saturating_sub(5);
            let list = names.iter().take(5).map(|n| format!("`{n}`")).collect::<Vec<_>>().join(", ");
            session_log(ctx, "hostnote", inv, 0, 0, &if more > 0 { format!("{list} and {more} more") } else { list });
        }
        return false;
    };
    let pending = host_state(ctx, inv, "pending");
    let cleared = host_state(ctx, inv, "cleared");
    if suspects.is_empty() {
        // Nothing of Forge's left to load. If this is the attempt with
        // LLVM's proc-macros, and the same failure, Forge's were not to
        // blame.
        if let Ok(text) = fs::read_to_string(&pending)
            && let Some((before, markers)) = text.split_once('\n')
            && same_failure(before, &kind)
        {
            let mut log = String::new();
            for marker in markers.lines().filter(|m| m.len() == 64 && m.bytes().all(|b| b.is_ascii_hexdigit())) {
                let _ = fs::remove_file(pending.with_file_name(marker));
                log += &format!("{marker}\tnot to blame for `{}`\n", inv.crate_name);
            }
            host_log_append(ctx, &log);
            let _ = fs::remove_file(&pending);
            let _ = marker_store(ctx).write_file(&cleared, b"");
            session_log(ctx, "hostclear", inv, 0, 0, "");
        }
        return false;
    }
    if cleared.exists() {
        return false;
    }
    let reason = one_line(format!("{HOST_REASON}{why}"));
    if ctx.no_llvm_fallback {
        // Under `--no-llvm-fallback`, never demote proc-macros or host
        // libraries to LLVM (and write no marker or pending state). Log each
        // suspect macro as refused so the front-end reports why fallback was
        // refused and fails the build without blaming the crate that loaded it.
        let mut seen = HashSet::new();
        for m in &suspects {
            if seen.insert(m.crate_name.as_str()) {
                session_line(ctx, "refused", &m.crate_name, 0, 0, &reason);
            }
        }
        return true;
    }
    let done = demote_host_macros(ctx, &suspects, &reason);
    if !done.markers.is_empty() {
        // The failure, then the markers it wrote; a later one adds its own.
        let mut text = fs::read_to_string(&pending).ok().filter(|t| t.contains('\n')).unwrap_or_else(|| format!("{kind}\n"));
        text += &(done.markers.join("\n") + "\n");
        let _ = marker_store(ctx).write_file(&pending, text.as_bytes());
    }
    for name in &done.macros {
        session_line(ctx, "fallback", name, 0, 0, &reason);
    }
    !done.macros.is_empty() || done.already
}

/// Is a failure of kind `now` the one that was `before` (see
/// [`note_host_failure`])? The same kind, and, for crates rustc cannot
/// load, one of the same crates.
fn same_failure(before: &str, now: &str) -> bool {
    match (before.strip_prefix("load "), now.strip_prefix("load ")) {
        (Some(before), Some(now)) => before.split(' ').any(|b| now.split(' ').any(|n| n == b)),
        _ => before == now,
    }
}

/// rustc failed on a unit: is code that Forge compiled to blame? First the
/// proc-macros the unit loads, then the unit itself.
fn note_failure(ctx: &Ctx, inv: &Invocation, marker: Option<&Path>, exit: Exit, stderr: &[u8], started: SystemTime) {
    if note_host_failure(ctx, inv, marker, exit, stderr, started) {
        return;
    }
    let Some(marker) = marker else { return };
    if refuses_llvm(ctx, inv) {
        // Nothing goes back to LLVM, and nothing is remembered: the
        // front-end says why the build failed.
        if let Some(reason) = backend_failure_reason(exit.code, stderr) {
            session_log(ctx, "refused", inv, 0, 0, &reason);
        }
    } else {
        note_backend_failure(ctx, inv, marker, exit.code, stderr);
    }
}

/// The plugin's switch: with it, LLVM generates the code of the crate the
/// plugin was loaded for (see `rustc_codegen_forge`'s `ForgeCodegenBackend`).
pub(crate) const LLVM_CODEGEN_ENV: &str = "__FORGE_LLVM_CODEGEN";

/// The session log's kind for a unit the backend failed on and LLVM then
/// compiled within the same call of the wrapper ([`retry_with_llvm`]): the
/// front-end says so, and does not run cargo again for it.
pub(crate) const LLVM_RETRY: &str = "llvm-retry";

/// If the backend fails on a unit it compiles, LLVM compiles it within
/// the same call ([`retry_with_llvm`]) rather than the front-end running
/// cargo again. Not with `--no-llvm-fallback`, nor for the host code that
/// Forge compiles with the option on (its record must say who compiled
/// it, and its failures the front-end sorts out over two builds); target
/// code that may have failed because of a proc-macro of Forge's is left to
/// those two builds too ([`host_may_be_to_blame`]).
fn retries_inline(ctx: &Ctx, inv: &Invocation, uses_forge: bool) -> bool {
    uses_forge && !refuses_llvm(ctx, inv) && !(ctx.host_macros && inv.host_code(ctx))
}

/// rustc failed on a unit in a way a proc-macro of Forge's may have caused
/// ([`note_host_failure`]): it could not load one, or crashed before macro
/// expansion was over with one to load. LLVM generating the unit's code
/// would load the same proc-macros, so no inline retry for that: the
/// proc-macros go back to LLVM first.
fn host_may_be_to_blame(ctx: &Ctx, inv: &Invocation, exit: Exit, stderr: &[u8], started: SystemTime) -> bool {
    if !ctx.host_macros {
        return false;
    }
    let text = String::from_utf8_lossy(stderr);
    (crashed_expanding(inv, exit, &text, started) || !unloadable_crates(&text).is_empty()) && !host_macros_in_reach(inv).is_empty()
}

/// A rustc command, as [`run_rustc`] ran it, to run again.
struct Rerun<'a> {
    compiler: &'a [String],
    args: &'a [String],
    extra: &'a [String],
    sdkroot: Option<&'a str>,
    bootstrap: bool,
    paths: Option<&'a Paths>,
    job: Option<crate::scheduler::JobProfile>,
    rel_out_dir: Option<(&'a str, &'a str)>,
}

/// rustc failed on a unit (`stderr`; [`run_rustc`] held back what `held`
/// says). With `retry`, a unit the backend is to blame for is
/// recorded as LLVM's, as before, and compiled again with LLVM right away
/// ([`retry_with_llvm`]). Otherwise, or when that does not work either,
/// the failure is noted as before ([`note_failure`]: the front-end runs
/// cargo again for a backend failure) and cargo gets what was held back.
/// Returns whether the retry compiled the unit. Nothing here runs for a
/// unit that compiles.
#[allow(clippy::too_many_arguments)]
fn after_failure(
    ctx: &Ctx,
    inv: &Invocation,
    marker: Option<&Path>,
    exit: Exit,
    stderr: &[u8],
    held: Option<&Held>,
    started: SystemTime,
    retry: Option<&Rerun<'_>>,
) -> bool {
    let mut shown = false;
    if let (Some(rerun), Some(marker)) = (retry, marker)
        // LLVM cannot link a unit whose libraries left their native code
        // to the link: the front-end runs cargo again with whole libraries.
        && !inv.llvm_link_needs_whole_libraries(true)
        && !host_may_be_to_blame(ctx, inv, exit, stderr, started)
        && let Some(reason) = backend_failure_reason(exit.code, stderr)
    {
        // Before the retry, as without it: the next builds, and the other
        // units of this one, give the unit to LLVM without trying Forge.
        let _ = marker_store(ctx).write_file(marker, format!("{}: {reason}\n", inv.crate_name).as_bytes());
        let all_told = Held { from: stderr.len(), passed: Vec::new() };
        let held_back = held.unwrap_or(&all_told);
        match retry_with_llvm(inv, rerun, stderr, held_back) {
            Retry::Compiled => {
                // The panic's report is moot, and was not shown: the
                // warning has its message.
                if let Some(report) = ice_report(&held_back.kept(stderr)) {
                    let _ = fs::remove_file(report);
                }
                session_log(ctx, LLVM_RETRY, inv, 0, 0, &reason);
                return true;
            }
            Retry::Failed => shown = true,
            Retry::NotRun => {}
        }
    }
    if !shown {
        release_held(stderr, held);
    }
    note_failure(ctx, inv, marker, exit, stderr, started);
    false
}

/// How [`retry_with_llvm`] went.
#[derive(Debug, PartialEq, Eq)]
enum Retry {
    Compiled,
    /// rustc failed again, and said why.
    Failed,
    /// Not run, or not to be used: the first attempt's failure stands.
    NotRun,
}

/// The backend failed on a unit; `first` is what rustc printed, and cargo
/// got what `held` does not keep of it. Runs the same rustc command again,
/// with LLVM generating the code ([`LLVM_CODEGEN_ENV`]), so that cargo
/// sees one slower unit instead of a failed build the front-end runs it
/// again for.
///
/// The command is the same, `-Zcodegen-backend` included: the option is
/// part of the crate's hash (its SVH), and cargo may have started the
/// crates that depend on this one when the first attempt announced its
/// metadata (pipelining); they are compiled against that hash. The plugin
/// still answers what decides the crate rustc compiles, so the retry
/// writes the same metadata. That is checked: a retry that writes other
/// metadata is not used (the front-end then runs cargo again, as without
/// the retry). What cargo already has of the first attempt (that
/// notification, the warnings) is not passed on again, and what the
/// failed attempt left is removed first.
///
/// The metadata cargo was told about stays as it is: those dependents may
/// be reading it (on Windows, a file another process has mapped cannot be
/// replaced), and one newer than they are would have cargo compile them
/// again in the next build. The retry writes its metadata, and its
/// dep-info, to a directory of its own (a second `--emit` gives the paths;
/// they are not part of the crate's hash), which is removed once the
/// metadata is compared.
fn retry_with_llvm(inv: &Invocation, rerun: &Rerun<'_>, first: &[u8], held: &Held) -> Retry {
    let told: Vec<&[u8]> = held.told(first).collect();
    let announced = told.iter().rev().find(|line| announces_metadata(line)).and_then(|line| std::str::from_utf8(line).ok().and_then(reported_artifact));
    let mut extra = rerun.extra.to_vec();
    let own = match &announced {
        Some(metadata) => {
            let Ok(dir) = crate::private_tmp::PrivateDir::new("llvm-retry") else { return Retry::NotRun };
            let path = dir.path().join(metadata.file_name().unwrap_or(OsStr::new("lib.rmeta")));
            let mut emit = format!("--emit=metadata={}", path.display());
            if inv.emit.contains(&"dep-info") {
                emit.push_str(&format!(",dep-info={}", dir.path().join(format!("{}.d", inv.output_stem())).display()));
            }
            // rustc splits `--emit` at commas, and needs the path as it is.
            if dir.path().to_str().is_none_or(|d| d.contains(',')) {
                return Retry::NotRun;
            }
            extra.push(emit);
            Some((dir, path, metadata))
        }
        None => None,
    };
    let mut forward = Forward { llvm_codegen: true, hidden: own.as_ref().map(|(dir, ..)| dir.path()), ..Forward::default() };
    for line in told {
        *forward.seen.entry(line).or_default() += 1;
    }
    remove_partial_outputs(inv);
    // The unit's incremental directory holds what Forge compiled in earlier
    // builds, which the same options would have rustc reuse: a new one, in
    // cargo's incremental directory (the same file system), as Forge's own
    // fresh ones are. (Its path is not part of the crate's hash.)
    let incremental = match incremental_dir(rerun.extra).or_else(|| incremental_dir(rerun.args)) {
        Some(dir) => {
            let forge_s = dir.file_name().is_some_and(|name| name.to_string_lossy().starts_with(FRESH_INCREMENTAL_PREFIX));
            let cargo_s = if forge_s { dir.parent().map_or(dir.clone(), Path::to_path_buf) } else { dir };
            match FreshIncrementalDir::create(&cargo_s) {
                Ok(fresh) => Some(fresh),
                Err(_) => return Retry::NotRun,
            }
        }
        None => None,
    };
    if let Some(fresh) = &incremental {
        extra.push(format!("-Cincremental={}", fresh.tmp.display()));
    }
    let run = run_rustc(
        rerun.compiler,
        rerun.args,
        &extra,
        rerun.sdkroot,
        rerun.bootstrap,
        rerun.paths,
        rerun.job.clone(),
        rerun.rel_out_dir,
        &mut forward,
        |_| {},
        |_| {},
    );
    drop(incremental);
    match run {
        Ok((Exit { code: Some(0), .. }, ..)) => {}
        Ok(_) => return Retry::Failed,
        Err(_) => return Retry::NotRun,
    }
    if let Some((_dir, ours, metadata)) = &own {
        let same = matches!((fs::read(metadata), fs::read(ours)), (Ok(a), Ok(b)) if a == b);
        if !same {
            eprintln!("forge: `{}` compiled with LLVM, but its metadata is not the one cargo already used: compiling it again in a new cargo run", inv.crate_name);
            return Retry::NotRun;
        }
        // Its id says Forge compiled the crate: the keys of the crates
        // compiled against it from now on take its bytes instead.
        let _ = fs::remove_file(id_file(metadata));
    }
    Retry::Compiled
}

/// Does `stderr` contain a rustc linker failure diagnostic (human-readable or JSON)?
fn is_linker_failure(stderr: &[u8]) -> bool {
    let text = String::from_utf8_lossy(stderr);
    text.lines().any(|line| {
        (line.contains("linking with `") && line.contains("` failed"))
            || (line.contains("linker `") && line.contains("` not found"))
    })
}

/// Replace the contiguous slice `from` inside `extra` with `to`.
fn replace_linker_flags(extra: &[String], from: &[String], to: &[String]) -> Option<Vec<String>> {
    if from.is_empty() || from.len() > extra.len() {
        return None;
    }
    let pos = extra.windows(from.len()).position(|w| w == from)?;
    let mut out = Vec::with_capacity(extra.len() - from.len() + to.len());
    out.extend_from_slice(&extra[..pos]);
    out.extend_from_slice(to);
    out.extend_from_slice(&extra[pos + from.len()..]);
    Some(out)
}

fn linker_fallback_note(spec: &LinkerFallbackSpec) -> String {
    if spec.primary_name == "lld-link" {
        format!("forge: lld-link failed, retried with {}", spec.fallback_name)
    } else {
        format!("forge: {} link failed, retried with {}", spec.primary_name, spec.fallback_name)
    }
}

/// If a fresh negative fallback marker exists for this unit, switch `extra`
/// (and optional `hashed_extra`) directly to the fallback linker and return
/// `None` (no retry needed). Otherwise return `Some(LinkerFallback)` so a
/// link failure triggers one automatic retry.
fn apply_linker_fallback_if_cached(
    spec: LinkerFallbackSpec,
    marker_path: PathBuf,
    extra: &mut Vec<String>,
    hashed_extra: Option<&mut Vec<String>>,
) -> Option<LinkerFallback> {
    if has_fresh_linker_fallback_marker(&marker_path) {
        if let Some(updated) = replace_linker_flags(extra, &spec.primary_flags, &spec.fallback_flags) {
            *extra = updated;
        }
        if let Some(hashed) = hashed_extra
            && let Some(pos) = hashed.iter().rposition(|t| t == &spec.primary_tag)
        {
            match spec.fallback_tag {
                Some(tag) => hashed[pos] = tag.to_string(),
                None => {
                    hashed.remove(pos);
                }
            }
        }
        None
    } else {
        Some(spec.with_marker(marker_path))
    }
}

/// An injected linker (`wild`/`mold` on Linux GNU, or `lld-link` on Windows
/// MSVC) failed at link time. Retry the link unit ONCE with the fallback
/// linker (`rust-lld` or `link.exe`), reusing the held-stderr deduplication
/// and metadata-hiding plumbing of [`retry_with_llvm`].
///
/// On success, records a negative cache marker so subsequent builds skip the
/// failing primary linker directly, and prints one concise stderr note.
fn retry_with_linker_fallback(
    ctx: &Ctx,
    inv: &Invocation,
    rerun: &Rerun<'_>,
    fb: &LinkerFallback,
    first: &[u8],
    held: &Held,
) -> Retry {
    let Some(mut extra) = replace_linker_flags(rerun.extra, &fb.spec.primary_flags, &fb.spec.fallback_flags) else {
        return Retry::NotRun;
    };
    let told: Vec<&[u8]> = held.told(first).collect();
    let announced = told
        .iter()
        .rev()
        .find(|line| announces_metadata(line))
        .and_then(|line| std::str::from_utf8(line).ok().and_then(reported_artifact));
    let own = match &announced {
        Some(metadata) => {
            let Ok(dir) = crate::private_tmp::PrivateDir::new("linker-retry") else { return Retry::NotRun };
            let path = dir.path().join(metadata.file_name().unwrap_or(OsStr::new("lib.rmeta")));
            let mut emit = format!("--emit=metadata={}", path.display());
            if inv.emit.contains(&"dep-info") {
                emit.push_str(&format!(",dep-info={}", dir.path().join(format!("{}.d", inv.output_stem())).display()));
            }
            if dir.path().to_str().is_none_or(|d| d.contains(',')) {
                return Retry::NotRun;
            }
            extra.push(emit);
            Some(dir)
        }
        None => None,
    };
    let mut forward = Forward { hidden: own.as_ref().map(crate::private_tmp::PrivateDir::path), ..Forward::default() };
    for line in told {
        *forward.seen.entry(line).or_default() += 1;
    }
    remove_partial_outputs(inv);
    let run = run_rustc(
        rerun.compiler,
        rerun.args,
        &extra,
        rerun.sdkroot,
        rerun.bootstrap,
        rerun.paths,
        rerun.job.clone(),
        rerun.rel_out_dir,
        &mut forward,
        |_| {},
        |_| {},
    );
    drop(own);
    match run {
        Ok((Exit { code: Some(0), .. }, ..)) => {
            let note = linker_fallback_note(&fb.spec);
            write_linker_fallback_marker(&fb.marker_path, &format!("{note}\n"));
            eprintln!("{note}");
            session_log(ctx, "linker-fallback", inv, 0, 0, &note);
            Retry::Compiled
        }
        Ok(_) => Retry::Failed,
        Err(_) => Retry::NotRun,
    }
}

/// Removes what a failed attempt on a unit may have left in its output
/// directory: the Forge IR the backend writes next to a library, and
/// rustc's temporary objects (`<stem>.<codegen unit>.rcgu.o`).
fn remove_partial_outputs(inv: &Invocation) {
    let stem = inv.output_stem();
    let _ = fs::remove_file(inv.out_dir.join(format!("lib{stem}.forge-lto")));
    let Ok(dir) = fs::read_dir(inv.out_dir) else { return };
    let prefix = format!("{stem}.");
    for entry in dir.flatten() {
        if entry.file_name().to_str().is_some_and(|name| name.starts_with(&prefix) && name.contains(".rcgu.")) {
            let _ = fs::remove_file(entry.path());
        }
    }
}

/// The report rustc writes when it panics (`rustc-ice-<time>-<pid>.txt`),
/// as what it printed names it.
fn ice_report(stderr: &[u8]) -> Option<PathBuf> {
    let text = String::from_utf8_lossy(stderr);
    let at = text.find("rustc-ice-")?;
    let start = text[..at].rfind('`')? + 1;
    let end = at + text[at..].find('`')?;
    let path = PathBuf::from(&text[start..end]);
    let name = path.file_name()?.to_str()?;
    (name.starts_with("rustc-ice-") && name.ends_with(".txt")).then_some(path)
}

/// The directory of the last `-C incremental` of these rustc arguments (or
/// of cargo's response file, when they are one `@path`): rustc's.
fn incremental_dir(args: &[String]) -> Option<PathBuf> {
    if let [arg] = args
        && let Some(path) = arg.strip_prefix('@')
    {
        return incremental_dir(&fs::read_to_string(path).ok()?.lines().map(str::to_owned).collect::<Vec<_>>());
    }
    let mut after_flag = false;
    let mut dir = None;
    for arg in args {
        let option = if after_flag { Some(arg.as_str()) } else { arg.strip_prefix("-C").or_else(|| arg.strip_prefix("--codegen=")) };
        after_flag = arg == "-C" || arg == "--codegen";
        if let Some(path) = option.and_then(|o| o.strip_prefix("incremental=")) {
            dir = Some(PathBuf::from(path));
        }
    }
    dir
}

/// `--no-llvm-fallback` keeps every unit Forge compiles on Forge, including
/// proc-macros and host libraries when `--host-macros` is active.
fn refuses_llvm(ctx: &Ctx, _inv: &Invocation) -> bool {
    ctx.no_llvm_fallback
}

/// The session log's kind for a unit `--no-llvm-fallback` stops before
/// rustc runs ([`Invocation::refused`]).
pub(crate) const REFUSED_UNIT: &str = "refused-unit";

/// Directory inside `<cargo_incr_dir>` holding tiny lazy-restore pointer files
/// written on store hits (`wt2-checkout`) and consumed right before the first
/// warm edit invokes `rustc`.
const PENDING_INCR_DIR: &str = ".forge-pending";
const PENDING_INCR_HEADER: &str = "forge-pending-incr\t1";

/// Per-unit configuration for portable incremental session caching and relative
/// `--out-dir` expansion.
#[derive(Clone, Copy, Default)]
struct IncrementalPlan<'a> {
    /// Cargo's real incremental directory (`target/<profile>/incremental`),
    /// used to stage `.forge-pending/` pointers on cold hits, install fresh
    /// sessions on cold misses, or materialize pending pointers on warm edits.
    cargo_dir: Option<&'a Path>,
    /// On a cold store hit, stage a tiny `.forge-pending/<stem>.ptr` pointer
    /// instead of synchronously copying/verifying incremental blobs.
    stage_pending: bool,
    /// Run `rustc` with a fresh, isolated temporary `-C incremental=<tmp>` on
    /// cold store miss and move its finalized session into `cargo_dir`.
    /// Also when `--out-dir` is not workspace-relative (`CARGO_TARGET_DIR`
    /// outside the workspace): the session then names this checkout, so it
    /// only warms this checkout's first edit and never enters the store.
    fresh_on_miss: bool,
    /// Also capture and store the finalized session in `v2/incr/<ab>/<k1>/<k2>`
    /// and `v2/incr-packs/<ab>/<sha>.zst` (false when checkout-specific
    /// `--remap-path-prefix` flags prevent cross-worktree reuse or `--out-dir`
    /// is not workspace-relative).
    store_session: bool,
    /// On a warm incremental edit, consume `.forge-pending/<stem>.ptr` and
    /// materialize the cached session right before invoking `rustc`.
    materialize_pending: bool,
    /// Configured incremental pack LRU budget (`store.incr_max_size` /
    /// `FORGE_STORE_INCR_MAX_SIZE`, default 384 MiB).
    max_bytes: u64,
    /// `(relative, absolute)` `--out-dir` pair when `--out-dir` was rewritten
    /// relative to `cwd` so `rustc`'s `output_filenames` query matches across worktrees.
    rel_out_dir: Option<(&'a str, &'a str)>,
}

impl<'a> IncrementalPlan<'a> {
    /// The plan of a unit. `cold_session` and `warm_session`: the unit takes
    /// part in incremental compilation on a cold
    /// build or on a warm edit. `use_cwd_remap`: `rustc` gets
    /// `-Zremap-cwd-prefix` and the relative `--out-dir` (`rel_out_dir`), so
    /// its session names no checkout and other checkouts can reuse it.
    fn new(
        cargo_dir: Option<&'a Path>,
        cold_session: bool,
        warm_session: bool,
        use_cwd_remap: bool,
        max_bytes: u64,
        rel_out_dir: Option<(&'a str, &'a str)>,
    ) -> Self {
        IncrementalPlan {
            cargo_dir,
            stage_pending: cold_session && use_cwd_remap && max_bytes > 0,
            fresh_on_miss: cold_session,
            store_session: cold_session && use_cwd_remap && max_bytes > 0,
            materialize_pending: warm_session && use_cwd_remap && max_bytes > 0,
            max_bytes,
            rel_out_dir,
        }
    }
}

struct PendingIncrementalPtr {
    k1: String,
    k2: String,
    crate_dir: String,
}

fn pending_ptr_path(incr_dir: &Path, stem: &str) -> Option<PathBuf> {
    let name = format!("{stem}.ptr");
    store::valid_single_component(&name).then(|| incr_dir.join(PENDING_INCR_DIR).join(name))
}

fn parse_pending_incremental_ptr(text: &str) -> Option<PendingIncrementalPtr> {
    let mut lines = text.lines();
    if lines.next()? != PENDING_INCR_HEADER {
        return None;
    }
    let mut k1 = None;
    let mut k2 = None;
    let mut crate_dir = None;
    for line in lines {
        let (key, val) = line.split_once('\t')?;
        match key {
            "k1" if k1.is_none() && val.len() == 64 && val.bytes().all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b)) => {
                k1 = Some(val.to_string());
            }
            "k2" if k2.is_none() && val.len() == 64 && val.bytes().all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b)) => {
                k2 = Some(val.to_string());
            }
            "crate-dir" if crate_dir.is_none() && store::valid_single_component(val) => {
                crate_dir = Some(val.to_string());
            }
            _ => return None,
        }
    }
    Some(PendingIncrementalPtr {
        k1: k1?,
        k2: k2?,
        crate_dir: crate_dir?,
    })
}

fn write_pending_incremental_ptr(incr_dir: &Path, stem: &str, k1: &str, k2: &str, crate_dir: &str) -> io::Result<()> {
    static PTR_TMP: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let Some(dest) = pending_ptr_path(incr_dir, stem) else {
        return Err(io::Error::new(io::ErrorKind::InvalidInput, "invalid pending pointer name"));
    };
    let pending_dir = dest.parent().unwrap();
    fs::create_dir_all(pending_dir)?;
    let content = format!("{PENDING_INCR_HEADER}\nk1\t{k1}\nk2\t{k2}\ncrate-dir\t{crate_dir}\n");
    let n = PTR_TMP.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let tmp = pending_dir.join(format!(".tmp-{}-{n}", std::process::id()));
    let write_res = fs::write(&tmp, content.as_bytes()).and_then(|()| fs::rename(&tmp, &dest));
    if write_res.is_err() {
        let _ = fs::remove_file(&tmp);
    }
    write_res
}

/// On a cold store hit, write only a tiny pointer file under
/// `<cargo_incr_dir>/.forge-pending/<stem>.ptr` when a `v2/incr/` record exists
/// and no finalized local session exists yet, refreshing the `v2/incr/` LRU
/// mtime with zero pack decompression.
fn stage_pending_incremental(store: &Store, incr_dir: &Path, stem: &str, k1: &str, k2: &str) {
    let Some(crate_dir) = store.peek_incremental_crate_dir(k1, k2) else {
        return;
    };
    store.touch(&store.incr_path(k1, k2));
    if store::has_finalized_incremental_session(&incr_dir.join(&crate_dir)) {
        return;
    }
    let _ = write_pending_incremental_ptr(incr_dir, stem, k1, k2, &crate_dir);
}

/// On a warm incremental edit, consume `.forge-pending/<stem>.ptr` right before
/// invoking `rustc` and materialize the cached session from `v2/incr/`.
/// Never clobbers an existing local finalized session and degrades gracefully
/// if any optional incremental pack or blob is missing or damaged.
fn materialize_pending_incremental(store: &Store, incr_dir: &Path, stem: &str) -> bool {
    let Some(ptr_path) = pending_ptr_path(incr_dir, stem) else {
        return false;
    };
    let mut text = String::new();
    let read_ok = store::open_regular(&ptr_path)
        .and_then(|f| f.take(4096).read_to_string(&mut text))
        .is_ok();
    if !read_ok {
        return false;
    }
    let _ = fs::remove_file(&ptr_path);
    let _ = fs::remove_dir(incr_dir.join(PENDING_INCR_DIR));
    let Some(ptr) = parse_pending_incremental_ptr(&text) else {
        return false;
    };
    if store::has_finalized_incremental_session(&incr_dir.join(&ptr.crate_dir)) {
        return false;
    }
    let Some(session) = store.read_incremental(&ptr.k1, &ptr.k2) else {
        return false;
    };
    if session.crate_dir != ptr.crate_dir {
        return false;
    }
    let restored = store.restore_incremental_session(&session, incr_dir).unwrap_or(false);
    if restored {
        store.touch(&store.incr_path(&ptr.k1, &ptr.k2));
    }
    restored
}

/// The name of the incremental directories Forge gives rustc in cargo's
/// ([`FreshIncrementalDir`]) starts with this.
const FRESH_INCREMENTAL_PREFIX: &str = ".forge-fresh-";

struct FreshIncrementalDir {
    tmp: PathBuf,
    real_incr_dir: PathBuf,
}

impl FreshIncrementalDir {
    fn create(real_incr_dir: &Path) -> io::Result<Self> {
        static COUNTER: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        fs::create_dir_all(real_incr_dir)?;
        store::cleanup_stale_temp_dirs(real_incr_dir, FRESH_INCREMENTAL_PREFIX, std::time::Duration::from_secs(3600));
        let tmp = loop {
            let n = COUNTER.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            let candidate = real_incr_dir.join(format!("{FRESH_INCREMENTAL_PREFIX}{}-{n}", std::process::id()));
            match fs::create_dir(&candidate) {
                Ok(()) => break candidate,
                Err(e) if e.kind() == io::ErrorKind::AlreadyExists => continue,
                Err(e) => return Err(e),
            }
        };
        Ok(Self { tmp, real_incr_dir: real_incr_dir.to_path_buf() })
    }

    fn reset(&self) -> io::Result<()> {
        let _ = fs::remove_dir_all(&self.tmp);
        fs::create_dir_all(&self.tmp)
    }
}

impl Drop for FreshIncrementalDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.tmp);
    }
}

fn locate_finalized_session(fresh_tmp: &Path) -> Option<(String, String, PathBuf)> {
    let mut crate_dirs = Vec::new();
    for entry in fs::read_dir(fresh_tmp).ok()? {
        let entry = entry.ok()?;
        if entry.file_type().ok()?.is_dir() {
            crate_dirs.push(entry);
        }
    }
    if crate_dirs.len() != 1 {
        return None;
    }
    let crate_entry = crate_dirs.pop()?;
    let crate_dir = crate_entry.file_name().into_string().ok()?;
    let mut sessions = Vec::new();
    for entry in fs::read_dir(crate_entry.path()).ok()? {
        let entry = entry.ok()?;
        let name = entry.file_name().into_string().ok()?;
        if entry.file_type().ok()?.is_dir() && store::is_finalized_session_name(&name) {
            sessions.push((name, entry.path()));
        }
    }
    if sessions.len() != 1 {
        return None;
    }
    let (session_dir, session_path) = sessions.pop()?;
    Some((crate_dir, session_dir, session_path))
}

/// Compresses and BLAKE3-hashes a finalized workspace incremental session into
/// `<store>/v2/tmp/` completely OUTSIDE all locks.
#[allow(clippy::too_many_arguments)]
fn collect_incremental_session_for_store(
    store: &Store,
    crate_dir: &str,
    session_dir: &str,
    session_path: &Path,
    fresh_tmp: &Path,
    incr_max_bytes: u64,
    max_leak_needle_len: usize,
    has_leak: impl Fn(&[u8]) -> bool,
) -> Option<store::StagedIncrementalPack> {
    fn walk(dir: &Path, prefix: &str, out: &mut Vec<(String, PathBuf, u64)>, total: &mut u64) -> Option<()> {
        for entry in fs::read_dir(dir).ok()? {
            let entry = entry.ok()?;
            let name = entry.file_name().into_string().ok()?;
            if name.ends_with(".lock") || name.ends_with("-working") {
                continue;
            }
            let path = entry.path();
            let md = fs::symlink_metadata(&path).ok()?;
            let rel = if prefix.is_empty() { name } else { format!("{prefix}/{name}") };
            if md.is_dir() {
                walk(&path, &rel, out, total)?;
            } else if md.is_file() {
                if out.len() >= store::MAX_INCR_FILES as usize {
                    return None;
                }
                let size = md.len();
                *total = total.checked_add(size)?;
                if *total > store::MAX_INCREMENTAL_SESSION_BYTES {
                    return None;
                }
                out.push((rel, path, size));
            } else {
                // Symlinks, sockets, FIFOs, etc. are never stored.
                return None;
            }
        }
        Some(())
    }

    let max_pack_bytes = store::max_incremental_pack_bytes(incr_max_bytes);
    if max_pack_bytes == 0 {
        return None;
    }

    let mut raw_files = Vec::new();
    let mut total_bytes = 0u64;
    walk(session_path, "", &mut raw_files, &mut total_bytes)?;
    if raw_files.is_empty() {
        return None;
    }
    raw_files.sort_unstable_by(|a, b| a.0.cmp(&b.0));

    let fresh_needle = fresh_tmp.as_os_str().as_encoded_bytes();
    let fresh_canon = fs::canonicalize(fresh_tmp).ok();
    let fresh_canon_needle = fresh_canon.as_deref().map(|p| p.as_os_str().as_encoded_bytes());
    let max_needle_len = max_leak_needle_len
        .max(fresh_needle.len())
        .max(fresh_canon_needle.map_or(0, <[u8]>::len));

    store
        .stage_incremental_pack(crate_dir, session_dir, &raw_files, max_pack_bytes, max_needle_len, |data| {
            contains(data, fresh_needle)
                || fresh_canon_needle.is_some_and(|n| contains(data, n))
                || has_leak(data)
        })
        .ok()
        .flatten()
}

fn install_fresh_session(real_incr_dir: &Path, crate_dir: &str, session_dir: &str, session_path: &Path) {
    let dest_crate = real_incr_dir.join(crate_dir);
    if store::has_finalized_incremental_session(&dest_crate) {
        return;
    }
    if fs::create_dir_all(&dest_crate).is_err() {
        return;
    }
    if store::has_finalized_incremental_session(&dest_crate) {
        return;
    }
    if let Some(lock_name) = store::incremental_session_lock_name(session_dir) {
        let lock_path = dest_crate.join(lock_name);
        let mut opts = fs::File::options();
        opts.write(true).create_new(true);
        #[cfg(unix)]
        std::os::unix::fs::OpenOptionsExt::mode(&mut opts, 0o644);
        let _ = opts.open(&lock_path);
    }
    let _ = fs::rename(session_path, dest_crate.join(session_dir));
}

fn expand_rel_out_dir_in_artifact(line: &[u8], rel: &str, abs: &str) -> Option<Vec<u8>> {
    if !contains(line, b"\"$message_type\":\"artifact\"") || !contains(line, rel.as_bytes()) {
        return None;
    }
    let text = std::str::from_utf8(line).ok()?;
    let abs_json = if cfg!(windows) && abs.contains('\\') {
        Cow::Owned(abs.replace('\\', r"\\"))
    } else {
        Cow::Borrowed(abs)
    };
    let from_slash = format!("\"artifact\":\"{rel}/");
    let to_slash = format!("\"artifact\":\"{abs_json}/");
    if text.contains(&from_slash) {
        return Some(text.replace(&from_slash, &to_slash).into_bytes());
    }
    let from_exact = format!("\"artifact\":\"{rel}\"");
    let to_exact = format!("\"artifact\":\"{abs_json}\"");
    if text.contains(&from_exact) {
        return Some(text.replace(&from_exact, &to_exact).into_bytes());
    }
    None
}

fn expand_rel_out_dir_in_depinfo<'a>(text: &'a str, rel: &str, abs: &str) -> Cow<'a, str> {
    let prefix = format!("{rel}/");
    if !text.contains(&prefix) {
        return Cow::Borrowed(text);
    }
    let mut out = String::with_capacity(text.len() + 128);
    let mut changed = false;
    for line in text.split_inclusive('\n') {
        if !line.starts_with('#')
            && let Some((lhs, rhs)) = line.split_once(": ")
            && let Some(rest) = lhs.strip_prefix(&prefix)
        {
            out.push_str(abs);
            out.push('/');
            out.push_str(rest);
            out.push_str(": ");
            out.push_str(rhs);
            changed = true;
        } else {
            out.push_str(line);
        }
    }
    if changed { Cow::Owned(out) } else { Cow::Borrowed(text) }
}

struct Unit<'a> {
    /// Set when this unit is being compiled by Forge.
    llvm_only_marker: Option<&'a Path>,
    uses_forge: bool,
    /// A failure of the backend is retried with LLVM within this call
    /// ([`retry_with_llvm`]).
    inline_retry: bool,
    ctx: &'a Ctx,
    inv: &'a Invocation<'a>,
    paths: &'a Paths,
    store: &'a Store,
    k1: String,
    complete: bool,
    build_script: Option<BuildScriptInputs>,
    /// `SDKROOT` for rustc (see [`link_step`]).
    sdkroot: Option<&'a str>,
    /// clippy-driver compiles this unit.
    clippy: bool,
    /// Portable incremental session and relative `--out-dir` configuration.
    incr: IncrementalPlan<'a>,
    /// What went into `k1`, with `--explain-misses` only: the unit then
    /// stores its key record (see `explain.rs`). `None` costs nothing.
    key_parts: Option<KeyParts<'a>>,
}

/// The arguments of [`level1_key`] a [`Unit`] does not have.
struct KeyParts<'a> {
    cwd: &'a str,
    env: &'a BTreeMap<String, String>,
    extra: &'a [String],
    /// Set by each store lookup of the unit (before and after a
    /// single-flight wait) that finds manifests under its key: a miss is
    /// then about the sources.
    key_known: AtomicBool,
}

/// Which backend produced a unit's artifacts when compilation or restore
/// succeeded.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum UnitBackend {
    Forge,
    Llvm,
}

/// The exit code of [`run_unit`] and which backend produced the outputs on
/// success.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct UnitResult {
    code: i32,
    backend: UnitBackend,
}

impl Unit<'_> {
    /// The package of this unit, as its key records are filed.
    fn package<'s>(&'s self, parts: &'s KeyParts<'_>) -> &'s str {
        parts.env.get("CARGO_PKG_NAME").map(String::as_str).filter(|p| !p.is_empty()).unwrap_or(self.inv.crate_name)
    }

    /// The package of this unit, and what went into its key, input by input.
    fn key_record<'s>(&'s self, parts: &'s KeyParts<'_>) -> (&'s str, explain::KeyRecord) {
        let mut items = Vec::new();
        key_with_items(self.ctx, self.inv, parts.cwd, self.paths, parts.env, parts.extra, self.uses_forge, Some(&mut items));
        let var = |name| parts.env.get(name).map_or("", String::as_str);
        let package = self.package(parts);
        let kind = [self.inv.crate_types.join(",").as_str(), if self.inv.is_test { "test" } else { "" }].join(" ");
        let source = self.inv.hashed.iter().find(|(flag, _)| *flag == "input").map_or(String::new(), |(_, path)| explain_source(path, var("CARGO_MANIFEST_DIR"), self.paths));
        (package, explain::KeyRecord::new(package, var("CARGO_PKG_VERSION"), self.inv.crate_name, kind.trim(), &source, items))
    }

    /// With `--explain-misses`: stores what went into the key of this unit,
    /// just stored under `key` as `k2` with the manifest `m`, and says why
    /// it was compiled: how it differs from the closest stored unit of its
    /// package version and target.
    fn record_key(&self, key: &str, k2: &str, m: &Manifest) {
        let Some(parts) = &self.key_parts else { return };
        let (package, record) = self.key_record(parts);
        let changed = if parts.key_known.load(Ordering::Relaxed) { self.changed_source(k2, m) } else { None };
        let why = match changed {
            Some(changed) => explain::sources(&changed),
            None => {
                let rkey = rendered_key(&self.k1, self.inv);
                let stored: Vec<explain::KeyRecord> = self.store.key_records(package, explain::MAX_RECORDS).into_iter()
                    .filter(|(k, _, _)| *k != key && *k != self.k1 && *k != rkey)
                    .filter_map(|(_, _, text)| explain::KeyRecord::parse(&text))
                    .collect();
                match explain::closest(&record, &stored) {
                    None => explain::new_unit(package, &record.version),
                    Some(changes) if changes.is_empty() => explain::sources("same key inputs as a stored unit"),
                    Some(changes) => explain::encode(&changes),
                }
            }
        };
        session_log(self.ctx, "explain", self.inv, 0, 0, &why);
        let _ = self.store.write_key_record(package, key, &record.to_text());
    }

    /// With `--explain-misses`: records what went into the key of this unit,
    /// just taken from the store under `key` (its `manifest`), unless it
    /// already is (a unit stored by a build without the option). Later
    /// misses of the package then have it to compare with.
    fn record_hit(&self, key: &str, manifest: &Path) {
        let Some(parts) = &self.key_parts else { return };
        if self.store.has_key_record(self.package(parts), key) {
            return;
        }
        let (package, record) = self.key_record(parts);
        // As for a unit being stored: `gc` must not take the unit between
        // the check and the write, or the record would outlive it. During a
        // `gc` the unit is not recorded (a later build with the option will).
        let Ok(Some(_lock)) = self.store.write_lock() else { return };
        if fs::symlink_metadata(manifest).is_ok_and(|md| md.is_file()) {
            let _ = self.store.write_key_record(package, key, &record.to_text());
        }
    }

    /// How the sources and `env!` values of this unit (stored as `k2`, with
    /// the manifest `now`) differ from the closest other unit stored under
    /// its key: the first difference, and how many more there are. `None`
    /// when no other unit is stored under its key.
    fn changed_source(&self, k2: &str, now: &Manifest) -> Option<String> {
        let short = |path: &str| path.rsplit(['/', '\\']).take(2).collect::<Vec<_>>().into_iter().rev().collect::<Vec<_>>().join("/");
        let differences = |old: &Manifest| {
            let mut out = Vec::new();
            let before: HashMap<&str, &str> = old.inputs.iter().map(|(p, sha)| (p.as_str(), sha.as_str())).collect();
            for (path, sha) in &now.inputs {
                match before.get(path.as_str()) {
                    Some(old) if old == sha => {}
                    Some(_) => out.push(format!("{} changed", short(path))),
                    None => out.push(format!("{} added", short(path))),
                }
            }
            let removed = old.inputs.iter().filter(|(p, _)| !now.inputs.iter().any(|(q, _)| q == p));
            out.extend(removed.map(|(p, _)| format!("{} removed", short(p))));
            let env_before: HashMap<&str, &Option<String>> = old.env.iter().map(|(k, v)| (k.as_str(), v)).collect();
            for (name, value) in &now.env {
                if env_before.get(name.as_str()) != Some(&value) {
                    out.push(format!("env!({name}) changed"));
                }
            }
            let unread = old.env.iter().filter(|(k, _)| !now.env.iter().any(|(n, _)| n == k));
            out.extend(unread.map(|(name, _)| format!("env!({name}) changed")));
            out
        };
        let keys = [self.k1.clone(), rendered_key(&self.k1, self.inv)];
        let closest = keys
            .iter()
            .flat_map(|k| self.store.manifests(k))
            // Not the unit just stored.
            .filter(|(path, _)| path.file_name().is_none_or(|name| name != k2))
            .map(|(_, old)| (differences(&old), std::cmp::Reverse(old.created)))
            .min_by_key(|(differences, newest)| (differences.len(), *newest));
        match closest {
            Some((differences, _)) if differences.len() > 1 => Some(format!("{} (+{} other)", differences[0], differences.len() - 1)),
            Some((differences, _)) => Some(differences.into_iter().next().unwrap_or_else(|| "same sources and env!() values as a stored unit".to_owned())),
            None => None,
        }
    }

    /// Where a unit that printed `stderr` is stored.
    fn stored_under(&self, stderr: &str) -> Cow<'_, str> {
        if is_quiet(stderr) { Cow::Borrowed(&self.k1) } else { Cow::Owned(rendered_key(&self.k1, self.inv)) }
    }

    fn revalidate_watches(&self, compile_started: Option<SystemTime>) -> Result<(), &'static str> {
        if let Some(script) = &self.build_script {
            script.revalidate(self.paths, compile_started)?;
        }
        Ok(())
    }

    /// `Ok(false)` means local inputs changed, not that the shared manifest
    /// is bad. Nothing has been published or printed in that case.
    fn restore(&self, key: &str, manifest: &Path, m: &Manifest) -> io::Result<bool> {
        let stderr = String::from_utf8(self.store.read_replay(&m.stderr)?).map_err(io::Error::other)?;
        let stdout = if m.stdout.is_empty() { Vec::new() } else { self.store.read_replay(&m.stdout)? };
        let stderr = self.paths.expand_template(&stderr).ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "unresolved path in diagnostics"))?;
        let template = m.depinfo.as_ref().map(|(_, sha)| {
            String::from_utf8(self.store.read_replay(sha)?).map_err(io::Error::other)
        }).transpose()?;
        let dep = template.as_deref().map(|text| {
            self.paths.depinfo_paths(text, true).ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "ambiguous or unresolved dep-info path"))
        }).transpose()?;
        let bad = |rel: &str| rel.is_empty() || Path::new(rel).components().any(|c| !matches!(c, std::path::Component::Normal(_)));
        if m.outputs.iter().any(|o| bad(&o.rel)) || m.depinfo.as_ref().is_some_and(|(name, _)| bad(name)) {
            return Err(io::Error::other("bad path in manifest"));
        }
        if self.stored_under(&stderr) != key {
            return Err(io::Error::other("diagnostics rendered with unknown flags"));
        }
        let reported = reported_outputs(self.inv, &stderr).ok_or_else(|| io::Error::other("bad artifact path in manifest"))?;
        if reported.iter().any(|rel| m.outputs.iter().all(|o| o.rel != *rel)) {
            return Err(io::Error::other("a reported artifact is missing from the manifest"));
        }
        let writes_fresh_rmeta = m.outputs.iter().any(|o| {
            Path::new(&o.rel)
                .extension()
                .and_then(|e| e.to_str())
                .is_some_and(|e| e.eq_ignore_ascii_case("rmeta"))
        });
        let has_exec_hardlink_output = m.outputs.iter().any(|o| self.inv.is_exec_hardlink_eligible_output(o));
        // Allow older-than-now mtimes (`.rmeta` clamping and shared `0555`
        // executable hardlinks) ONLY when BOTH:
        // - the front-end verified that every targeted profile directory was
        //   genuinely fresh before Cargo started (`ctx.fresh_profile`), AND
        // - this unit has no prior dep-info or outputs in `out_dir`.
        // On any incremental build, `cargo clean -p X`, revert, or raw wrapper
        // call, keep copied `.rmeta` and executable outputs stamped to `now`
        // so downstream fingerprints never see a stale mtime.
        let cold_restore = fs::symlink_metadata(self.inv.out_dir.join(format!("{}.d", self.inv.output_stem()))).is_err()
            && m.outputs.iter().all(|o| fs::symlink_metadata(self.inv.out_dir.join(&o.rel)).is_err());
        let allow_cold_mtime = self.ctx.fresh_profile && cold_restore;
        // `0555` hardlinking of build-script executables and proc-macro shared
        // libraries (and the companion `.rmeta` mtime clamping that keeps
        // downstream exec units fresh against hardlinked `.rlib`s) is strictly
        // opt-in via `FORGE_STORE_LINK_MODE=hardlink`. In `auto` mode, only
        // `.rlib` and `.forge-lto` use `0444` hardlinks so plain `cargo` and
        // `rust-analyzer` can overwrite build scripts and proc-macros in place.
        let allow_exec_hardlink = store::link_mode() == store::LinkMode::Hardlink;
        let output_policy = |o: &Output| -> store::RestorePolicy {
            if o.exec {
                if allow_exec_hardlink && allow_cold_mtime && self.inv.is_exec_hardlink_eligible_output(o) {
                    store::RestorePolicy::AllowSharedExecHardlink
                } else {
                    store::RestorePolicy::NoHardlink
                }
            } else if writes_fresh_rmeta {
                store::RestorePolicy::AllowSharedHardlink
            } else {
                store::RestorePolicy::ExclusiveHardlinkOnly
            }
        };
        // Compute the newest input dependency mtime that Cargo compares against
        // this unit's output mtime:
        // - Every `--extern` dependency (including sibling `.rmeta`, since
        //   Cargo computes a library dependency's mtime as `max(rlib, rmeta)`).
        // - If `OUT_DIR` is set, Cargo just executed this unit's build script
        //   (`run-build-script` has `mtime == now`), so this unit's output
        //   mtime must stay `>= now`.
        // Needed only on Unix fresh-profile cold restores under explicit
        // `FORGE_STORE_LINK_MODE=hardlink`:
        // - For build scripts and proc-macros (no `.rmeta`), guards shared
        //   `0555` hardlinks against `dep_mtime > blob_mtime` Cargo dirtying.
        // - For cold library restores whose `.rlib` was hardlinked, clamps the
        //   copied `.rmeta` mtime to `max(rlib_mtime, dep_max_mtime)` so
        //   downstream proc-macros and build scripts can hardlink cleanly too.
        #[cfg(unix)]
        let dep_max_mtime = if allow_exec_hardlink
            && allow_cold_mtime
            && (writes_fresh_rmeta || has_exec_hardlink_output)
        {
            if std::env::var_os("OUT_DIR").is_some() {
                Some(SystemTime::now())
            } else {
                max_extern_mtime(&self.inv.externs)
            }
        } else {
            None
        };
        #[cfg(not(unix))]
        let dep_max_mtime: Option<SystemTime> = {
            let _ = has_exec_hardlink_output;
            None
        };
        // Verify the exact clones or copies before publishing any output.
        let total_size = m.outputs.iter().fold(0u64, |total, o| total.saturating_add(o.size));
        #[cfg_attr(not(unix), allow(unused_mut))]
        let mut staged = if m.outputs.len() >= 2 && total_size >= 256 * 1024 {
            let n = m.outputs.len();
            let slots: Vec<std::sync::Mutex<Option<io::Result<store::StagedOutput>>>> =
                (0..n).map(|_| std::sync::Mutex::new(None)).collect();
            let next = std::sync::atomic::AtomicUsize::new(0);
            let workers = n.min(4);
            std::thread::scope(|s| {
                for _ in 0..workers {
                    s.spawn(|| {
                        let mut scratch = Vec::new();
                        loop {
                            let k = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                            if k >= n {
                                break;
                            }
                            let o = &m.outputs[k];
                            let policy = output_policy(o);
                            let res = self.store.stage_output_with_policy(o, self.inv.out_dir.join(&o.rel), &mut scratch, policy, dep_max_mtime);
                            *slots[k].lock().unwrap() = Some(res);
                        }
                    });
                }
            });
            slots.into_iter().map(|slot| slot.into_inner().unwrap().unwrap()).collect::<io::Result<Vec<_>>>()?
        } else {
            let mut scratch = Vec::new();
            let mut staged = Vec::with_capacity(m.outputs.len());
            for o in &m.outputs {
                let policy = output_policy(o);
                staged.push(self.store.stage_output_with_policy(o, self.inv.out_dir.join(&o.rel), &mut scratch, policy, dep_max_mtime)?);
            }
            staged
        };
        #[cfg(unix)]
        if allow_exec_hardlink && allow_cold_mtime && writes_fresh_rmeta {
            let hardlinked_rlib_mtime = m
                .outputs
                .iter()
                .zip(&staged)
                .filter(|(o, s)| {
                    s.method() == Method::Hardlink
                        && Path::new(&o.rel)
                            .extension()
                            .and_then(|e| e.to_str())
                            .is_some_and(|e| e.eq_ignore_ascii_case("rlib"))
                })
                .filter_map(|(_, s)| s.verified_mtime())
                .max();
            if let Some(rlib_mtime) = hardlinked_rlib_mtime {
                let target_mtime = dep_max_mtime.map_or(rlib_mtime, |d| d.max(rlib_mtime));
                for (o, s) in m.outputs.iter().zip(&mut staged) {
                    if s.method() == Method::Copy
                        && Path::new(&o.rel)
                            .extension()
                            .and_then(|e| e.to_str())
                            .is_some_and(|e| e.eq_ignore_ascii_case("rmeta"))
                        && s.verified_mtime().is_none_or(|cur| target_mtime < cur)
                    {
                        let _ = s.set_copied_mtime(target_mtime);
                    }
                }
            }
        }
        let loads_mr = self.inv.loads_manifest_reader();
        let loads_impure = self.inv.loads_impure_macro();
        // All hit paths converge here, including single-flight retries and
        // remote hits. Drop the entire staged set before the first rename.
        if self.revalidate_watches(None).is_err() {
            return Ok(false);
        }
        let (mut cloned_bytes, mut hardlinked_bytes, mut copied_bytes) = (0u64, 0u64, 0u64);
        for (o, staged) in m.outputs.iter().zip(staged) {
            let (dest, restored, identity) = staged.publish_with_identity()?;
            match restored {
                Method::Clone => cloned_bytes = cloned_bytes.saturating_add(o.size),
                Method::Hardlink => hardlinked_bytes = hardlinked_bytes.saturating_add(o.size),
                Method::Copy => copied_bytes = copied_bytes.saturating_add(o.size),
            }
            // The stamp describes the verified staging file before rename (or on
            // Windows, the verified post-rename FileIdentity of the same file).
            // If publication changes its ctime on Unix, extern_id hashes the file.
            let stamp = identity.as_ref().map(store::FileIdentity::stamp_string);
            write_id_with_stamp(&dest, &self.k1, &o.sha, self.complete, stamp.as_deref());
            write_manifest_reader_with_stamp(&dest, loads_mr, &o.sha, stamp.as_deref(), None);
            write_impure_macro_with_stamp(&dest, loads_impure, &o.sha, stamp.as_deref(), None);
        }
        let method = if hardlinked_bytes > 0 && hardlinked_bytes >= cloned_bytes && hardlinked_bytes >= copied_bytes {
            Method::Hardlink
        } else if copied_bytes > 0 && copied_bytes > cloned_bytes && copied_bytes > hardlinked_bytes {
            Method::Copy
        } else {
            Method::Clone
        };
        if let (Some((name, _)), Some(text)) = (&m.depinfo, dep) {
            fs::write(self.inv.out_dir.join(name), text.as_bytes())?;
        }
        // Lazy incremental restore: on a store hit when `FORGE_STORE_INCREMENTAL=1`,
        // write only a tiny pointer file under `<cargo_incr_dir>/.forge-pending/`
        // rather than copying/verifying blobs synchronously. The session is
        // materialized only if this crate is later edited.
        if self.incr.stage_pending
            && let Some(incr_dir) = self.incr.cargo_dir
            && let Some(k2) = manifest.file_name().and_then(|s| s.to_str())
        {
            stage_pending_incremental(self.store, incr_dir, &self.inv.output_stem(), key, k2);
        }
        self.store.touch(manifest);
        self.store.log_stat("hit", total_size, m.compile_ms, method);
        session_log(self.ctx, "hit", self.inv, total_size, m.compile_ms, method.name());
        let _ = io::stdout().write_all(&stdout);
        let _ = io::stderr().write_all(stderr.as_bytes());
        Ok(true)
    }

    /// Runs rustc, then records ids for the outputs and, unless `why_not`,
    /// stores them.
    #[cfg_attr(not(test), allow(dead_code))]
    fn compile(
        &self,
        compiler: &[String],
        args: &[String],
        extra: &[String],
        why_not: Option<&'static str>,
        prev_hashes: &HashMap<String, Option<HashedInput>>,
    ) -> i32 {
        self.compile_with_outcome(compiler, args, extra, why_not, prev_hashes, None).0.code
    }

    /// Runs rustc, stores outputs when shareable, and reports exit status,
    /// producing backend, and single-flight outcome (`Shared`, `Unshareable`,
    /// or `Failed`).
    fn compile_with_outcome(
        &self,
        compiler: &[String],
        args: &[String],
        extra: &[String],
        mut why_not: Option<&'static str>,
        prev_hashes: &HashMap<String, Option<HashedInput>>,
        linker_fallback: Option<&LinkerFallback>,
    ) -> (UnitResult, store::InflightOutcome) {
        set_last_output_hash_count(0);
        let initial_backend = if self.uses_forge { UnitBackend::Forge } else { UnitBackend::Llvm };
        let warm_incr_fast = why_not == Some("incremental") && !self.ctx.cold;
        let skip_outputs = why_not.is_some() && !self.inv.can_be_extern();
        let target_dir = Path::new(&self.paths.target_dir);
        let loads_mr = if skip_outputs || warm_incr_fast { false } else { self.inv.loads_manifest_reader() };
        let loads_impure = if skip_outputs || warm_incr_fast { ImpureDep::Clean } else { self.inv.loads_impure_macro() };
        let side_effect_snapshot = if why_not.is_none() {
            SideEffectSnapshot::capture(self.inv, target_dir)
        } else {
            None
        };
        unlink_readonly_or_shared_outputs(self.inv.out_dir, &self.inv.output_stem());
        if warm_incr_fast && !skip_outputs {
            // Retire stale id and sidecar files for `.rmeta`, `.rlib`, and any
            // dylib output before rustc starts so neither pipelined consumers
            // nor later builds can observe stale records on in-place overwrites
            // or mid-compile failures.
            retire_warm_incr_records(self.inv);
        }
        let started = SystemTime::now();
        // NTFS and Linux coarse-clock filesystems (CLOCK_REALTIME_COARSE) can
        // timestamp a new output just before SystemTime::now(). Snapshot this
        // unit's names so such outputs still reach the manifest.
        #[cfg(any(windows, target_os = "linux"))]
        let before = (!skip_outputs && !warm_incr_fast).then(|| {
            collect_outputs(self.inv, UNIX_EPOCH, &HashSet::new(), None).ok().map(|files| {
                files.into_iter().map(|file| (file.path, file.modified)).collect::<HashMap<_, _>>()
            })
        }).flatten();
        #[cfg(not(any(windows, target_os = "linux")))]
        let before = None;
        let clock = Instant::now();
        let needle = memchr::memmem::Finder::new(self.paths.target_dir.as_bytes());
        #[cfg(windows)]
        let other_spellings = {
            let slash = self.paths.target_dir.replace('\\', "/");
            [win_utf16le(&self.paths.target_dir), win_utf16le(&slash), slash.into_bytes()]
        };
        let ws_scanner = self.paths.workspace.as_ref().map(Workspace::leak_scanner);
        #[derive(Clone, Copy)]
        enum Leak {
            Target,
            WorkspaceHard,
            WorkspaceCheckout,
        }
        let mut max_leak_needle_len = self.paths.target_dir.len();
        #[cfg(windows)]
        {
            for n in &other_spellings {
                max_leak_needle_len = max_leak_needle_len.max(n.len());
            }
        }
        if let Some(scanner) = &ws_scanner {
            max_leak_needle_len = max_leak_needle_len.max(scanner.max_len());
        }
        let check_leaks = |data: &[u8]| -> Option<Leak> {
            let embeds_target = !self.paths.target_dir.is_empty() && needle.find(data).is_some();
            #[cfg(windows)]
            let embeds_target = embeds_target || other_spellings.iter().any(|n| contains(data, n));
            if embeds_target {
                Some(Leak::Target)
            } else if let Some(leak) = ws_scanner.as_ref().and_then(|s| s.classify(data)) {
                match leak {
                    WorkspaceLeak::Hard => Some(Leak::WorkspaceHard),
                    WorkspaceLeak::Checkout => Some(Leak::WorkspaceCheckout),
                }
            } else {
                None
            }
        };
        struct PipelinedMeta {
            sha: String,
            size: u64,
            stamp: String,
            read_started: SystemTime,
            leak: Option<Leak>,
            data: Option<store::HashedBytes>,
        }
        let pipelined: std::cell::RefCell<HashMap<PathBuf, PipelinedMeta>> = Default::default();
        let pipelined_fast: std::cell::RefCell<HashMap<PathBuf, store::FileIdentity>> = Default::default();
        let output_hashes = std::sync::atomic::AtomicUsize::new(0);
        // With pipelining, cargo starts the dependents as soon as it sees
        // the metadata: write its id BEFORE forwarding the line, then run
        // leak scanning AFTER forwarding so dependents start immediately.
        // Warm-incremental units skip content hashing and instead write a
        // lightweight `v4` record and stamp-only sidecars (1 stat + cached
        // `loads_manifest_reader`/`loads_impure_macro` evaluation on the first
        // metadata line, zero output hashing) before forwarding so pipelined
        // consumers stay off the dylib scan fallback.
        let before_line = |line: &[u8]| -> Option<(PathBuf, store::HashedBytes, String, SystemTime)> {
            if skip_outputs {
                return None;
            }
            if contains(line, b"\"emit\":\"metadata\"")
                && let Some(path) = std::str::from_utf8(line).ok().and_then(reported_artifact)
            {
                if warm_incr_fast {
                    let id = store::FileIdentity::from_path(&path);
                    let stamp = id.as_ref().map(store::FileIdentity::stamp_string);
                    write_warm_incr_records(self.inv, &path, stamp.as_deref());
                    if let Some(id) = id {
                        pipelined_fast.borrow_mut().insert(path, id);
                    }
                    return None;
                }
                let read_started = SystemTime::now();
                let Ok((data, stamp)) = read_with_stamp(&path) else { return None };
                output_hashes.fetch_add(1, Ordering::Relaxed);
                let hashed = store::HashedBytes::new(data);
                write_id_with_stamp(&path, &self.k1, hashed.sha(), self.complete, stamp.as_deref());
                write_manifest_reader_with_stamp(&path, loads_mr, hashed.sha(), stamp.as_deref(), Some(hashed.bytes()));
                write_impure_macro_with_stamp(&path, loads_impure, hashed.sha(), stamp.as_deref(), Some(hashed.bytes()));
                return stamp.map(|stamp| (path, hashed, stamp, read_started));
            }
            None
        };
        // Only keep already-hashed output buffers for single-pass copy ingest
        // when the store is likely to copy (not clone) and the artifact fits
        // within a bounded memory budget.
        const MAX_BUFFERED_INGEST_BYTES: usize = 64 << 20;
        let buffer_outputs = self.store.prefers_buffered_ingest(self.inv.out_dir);
        let after_line = |pending: Option<(PathBuf, store::HashedBytes, String, SystemTime)>| {
            if let Some((path, hashed, stamp, read_started)) = pending {
                let leak = if why_not.is_none() { check_leaks(hashed.bytes()) } else { None };
                let sha = hashed.sha().to_owned();
                let size = hashed.len() as u64;
                let data = (buffer_outputs
                    && hashed.len() <= MAX_BUFFERED_INGEST_BYTES
                    && why_not.is_none()
                    && !matches!(leak, Some(Leak::Target | Leak::WorkspaceHard)))
                    .then_some(hashed);
                pipelined.borrow_mut().insert(path, PipelinedMeta { sha, size, stamp, read_started, leak, data });
            }
        };
        if self.incr.materialize_pending
            && let Some(real_dir) = self.incr.cargo_dir
        {
            materialize_pending_incremental(self.store, real_dir, &self.inv.output_stem());
        }
        // Even a unit rejected by the store can warm Cargo's local session.
        let fresh_incr = if self.incr.fresh_on_miss
            && let Some(real_dir) = self.incr.cargo_dir
        {
            FreshIncrementalDir::create(real_dir).ok()
        } else {
            None
        };
        let mut compile_extra_buf;
        let compile_extra: &[String] = if let Some(fresh) = &fresh_incr {
            compile_extra_buf = Vec::with_capacity(extra.len() + 2);
            compile_extra_buf.extend_from_slice(extra);
            compile_extra_buf.push("-C".to_string());
            compile_extra_buf.push(format!("incremental={}", fresh.tmp.display()));
            &compile_extra_buf
        } else {
            extra
        };
        let bootstrap = self.uses_forge && self.ctx.rustc_bootstrap;
        let job = self.inv.job_profile();
        let mut forward = Forward { hold_failure: self.inline_retry || linker_fallback.is_some(), ..Forward::default() };
        let mut run = run_rustc(
            compiler,
            args,
            compile_extra,
            self.sdkroot,
            bootstrap,
            Some(self.paths),
            Some(job.clone()),
            self.incr.rel_out_dir,
            &mut forward,
            &before_line,
            &after_line,
        );
        if let Ok((exit, stderr, _)) = &run
            && crash_to_confirm(self.ctx, self.inv, *exit, stderr, started)
        {
            let first = *exit;
            pipelined.borrow_mut().clear();
            pipelined_fast.borrow_mut().clear();
            if warm_incr_fast && !skip_outputs {
                retire_warm_incr_records(self.inv);
            }
            if let Some(fresh) = &fresh_incr {
                let _ = fresh.reset();
            }
            run = run_rustc(
                compiler,
                args,
                compile_extra,
                self.sdkroot,
                bootstrap,
                Some(self.paths),
                Some(job),
                self.incr.rel_out_dir,
                &mut forward,
                &before_line,
                &after_line,
            );
            if run.as_ref().is_ok_and(|r| r.0.code == Some(0)) {
                session_log(self.ctx, "hostretry", self.inv, 0, 0, &how_it_died(first));
            }
        }
        let (exit, stderr_all, stdout_all) = match run {
            Ok(r) => r,
            Err(e) => {
                eprintln!("forge: cannot run {}: {e}", compiler[0]);
                return (UnitResult { code: 1, backend: initial_backend }, store::InflightOutcome::Failed);
            }
        };
        // The backend failed on the unit, and LLVM compiled it: nothing of
        // it is stored (see `retry_with_llvm`). Likewise when a fallible
        // primary linker failed and the fallback linker succeeded (see
        // `retry_with_linker_fallback`).
        let mut retried = false;
        let mut linker_retried = false;
        if exit.code != Some(0) {
            let rerun = Rerun {
                compiler,
                args,
                extra: compile_extra,
                sdkroot: self.sdkroot,
                bootstrap,
                paths: Some(self.paths),
                job: Some(self.inv.job_profile()),
                rel_out_dir: self.incr.rel_out_dir,
            };
            let mut linker_handled = false;
            if let Some(fb) = linker_fallback
                && is_linker_failure(&stderr_all)
                && backend_failure_reason(exit.code, &stderr_all).is_none()
                && !host_may_be_to_blame(self.ctx, self.inv, exit, &stderr_all, started)
            {
                let all_told = Held { from: stderr_all.len(), passed: Vec::new() };
                let held_back = forward.held.as_ref().unwrap_or(&all_told);
                match retry_with_linker_fallback(self.ctx, self.inv, &rerun, fb, &stderr_all, held_back) {
                    Retry::Compiled => {
                        linker_retried = true;
                        linker_handled = true;
                    }
                    Retry::Failed => {
                        return (UnitResult { code: exit.code.unwrap_or(1), backend: initial_backend }, store::InflightOutcome::Failed);
                    }
                    Retry::NotRun => {}
                }
            }
            if !linker_handled {
                let retry = self.inline_retry.then_some(&rerun);
                if !after_failure(self.ctx, self.inv, self.llvm_only_marker, exit, &stderr_all, forward.held.as_ref(), started, retry) {
                    return (UnitResult { code: exit.code.unwrap_or(1), backend: initial_backend }, store::InflightOutcome::Failed);
                }
                retried = true;
            }
        } else {
            release_held(&stderr_all, forward.held.as_ref());
        }
        let backend = if retried { UnitBackend::Llvm } else { initial_backend };
        let ms = clock.elapsed().as_millis() as u64;
        if self.paths.remapped().next().is_some() || self.incr.rel_out_dir.is_some() {
            let path = self.inv.out_dir.join(format!("{}.d", self.inv.output_stem()));
            if let Ok(text) = fs::read_to_string(&path) {
                let mut updated = Cow::Borrowed(text.as_str());
                if let Some((rel, abs)) = self.incr.rel_out_dir
                    && let Cow::Owned(expanded) = expand_rel_out_dir_in_depinfo(&updated, rel, abs)
                {
                    updated = Cow::Owned(expanded);
                }
                if self.paths.remapped().any(|(dir, _)| updated.contains(dir)) {
                    updated = Cow::Owned(self.paths.unmap_depinfo(&updated));
                }
                if matches!(updated, Cow::Owned(_))
                    && let Err(e) = fs::write(&path, updated.as_bytes())
                {
                    eprintln!("forge: cannot write {}: {e}", path.display());
                    return (UnitResult { code: 1, backend }, store::InflightOutcome::Failed);
                }
            }
        }
        if retried {
            session_log(self.ctx, "miss", self.inv, 0, ms, "compiled with LLVM: the Forge backend failed");
            return (UnitResult { code: 0, backend: UnitBackend::Llvm }, store::InflightOutcome::Unshareable);
        }
        if linker_retried {
            return (UnitResult { code: 0, backend: initial_backend }, store::InflightOutcome::Unshareable);
        }
        if why_not.is_none()
            && let Some(snap) = &side_effect_snapshot
            && snap.detect_mutations()
        {
            why_not = Some("proc-macro wrote untracked side-effect files");
        }
        let located_session = fresh_incr.as_ref().and_then(|fresh| locate_finalized_session(&fresh.tmp));
        if let Some(reason) = why_not && skip_outputs {
            if let (Some(fresh), Some((crate_dir, session_dir, session_path))) = (&fresh_incr, &located_session) {
                install_fresh_session(&fresh.real_incr_dir, crate_dir, session_dir, session_path);
            }
            set_last_output_hash_count(output_hashes.load(Ordering::Relaxed));
            session_log(self.ctx, "miss", self.inv, 0, ms, reason);
            return (UnitResult { code: 0, backend }, store::InflightOutcome::Unshareable);
        }
        if let Some(reason) = why_not && warm_incr_fast {
            let mut fast_outputs = Vec::new();
            if let Some(reported) = reported_outputs(self.inv, &String::from_utf8_lossy(&stderr_all)) {
                for rel in reported {
                    let path = self.inv.out_dir.join(&rel);
                    if (is_rlib_or_rmeta(&path) || is_dylib_path(&path)) && !fast_outputs.contains(&path) {
                        fast_outputs.push(path);
                    }
                }
            }
            if fast_outputs.is_empty()
                && let Ok(outputs) = collect_outputs(self.inv, started, &HashSet::new(), None)
            {
                for o in outputs {
                    if (is_rlib_or_rmeta(&o.path) || is_dylib_path(&o.path)) && !fast_outputs.contains(&o.path) {
                        fast_outputs.push(o.path);
                    }
                }
            }
            if fast_outputs.is_empty() {
                let stem = self.inv.output_stem();
                for name in [
                    format!("lib{stem}.rmeta"),
                    format!("lib{stem}.rlib"),
                    format!("lib{stem}.dylib"),
                    format!("lib{stem}.so"),
                    format!("{stem}.dll"),
                    format!("lib{stem}.dll"),
                ] {
                    let path = self.inv.out_dir.join(name);
                    if path.is_file() && !fast_outputs.contains(&path) {
                        fast_outputs.push(path);
                    }
                }
            }
            let mut bytes = 0u64;
            if !fast_outputs.is_empty() {
                let pipelined_fast = pipelined_fast.into_inner();
                for path in &fast_outputs {
                    let id = store::FileIdentity::from_path(path);
                    bytes += id.map_or_else(|| fs::metadata(path).map_or(0, |md| md.len()), |id| id.len);
                    if id.is_some() && pipelined_fast.get(path) == id.as_ref() {
                        continue;
                    }
                    let stamp = id.as_ref().map(store::FileIdentity::stamp_string);
                    write_warm_incr_records(self.inv, path, stamp.as_deref());
                }
            }
            if let (Some(fresh), Some((crate_dir, session_dir, session_path))) = (&fresh_incr, &located_session) {
                install_fresh_session(&fresh.real_incr_dir, crate_dir, session_dir, session_path);
            }
            set_last_output_hash_count(output_hashes.load(Ordering::Relaxed));
            session_log(self.ctx, "miss", self.inv, bytes, ms, reason);
            return (UnitResult { code: 0, backend }, store::InflightOutcome::Unshareable);
        }
        let reported = reported_outputs(self.inv, &String::from_utf8_lossy(&stderr_all));
        if reported.is_none() {
            why_not = why_not.or(Some("output outside the output directory"));
        }
        let reported = reported.unwrap_or_default();
        let outputs = match collect_outputs(self.inv, started, &reported, before.as_ref()) {
            Ok(o) => o,
            Err(_) => {
                session_log(self.ctx, "miss", self.inv, 0, ms, "unreadable outputs");
                return (UnitResult { code: 0, backend }, store::InflightOutcome::Unshareable);
            }
        };
        // Hash the outputs: for their ids, and for the store.
        let output_count = outputs.len();
        if reported.iter().any(|rel| outputs.iter().all(|o| o.rel != *rel)) {
            why_not = why_not.or(Some("a reported artifact is missing"));
        }
        struct RecordedOutput {
            path: PathBuf,
            output: Output,
            data: Option<store::HashedBytes>,
            expected_md: Option<fs::Metadata>,
        }
        let mut recorded: Vec<RecordedOutput> = Vec::with_capacity(output_count);
        let mut bytes = 0;
        let mut pipelined = pipelined.into_inner();
        let need_leak_check = why_not.is_none();
        let mut workspace_leaked = false;
        let mut record_leak = |leak: Option<Leak>, why_not: &mut Option<&'static str>| match leak {
            Some(Leak::Target) => *why_not = why_not.or(Some("output embeds the target directory")),
            Some(Leak::WorkspaceHard) => *why_not = why_not.or(Some("output embeds the workspace path")),
            Some(Leak::WorkspaceCheckout) => workspace_leaked = true,
            None => {}
        };
        let mut pending_outputs = Vec::new();
        for OutputFile { rel, path, exec, .. } in outputs {
            if let Some(meta) = pipelined.remove(&path)
                && settled_extern_stamp(&path, meta.read_started).as_deref() == Some(meta.stamp.as_str())
            {
                record_leak(meta.leak, &mut why_not);
                bytes += meta.size;
                recorded.push(RecordedOutput {
                    path,
                    output: Output { rel, sha: meta.sha, size: meta.size, exec },
                    data: meta.data,
                    expected_md: None,
                });
                continue;
            }
            pending_outputs.push((rel, path, exec));
        }
        let process_output = |(rel, path, exec): (String, PathBuf, bool)| -> Option<(RecordedOutput, Option<Leak>)> {
            let (data, stamp, expected_md) = read_with_stamp_and_metadata(&path).ok()?;
            output_hashes.fetch_add(1, Ordering::Relaxed);
            let hashed = store::HashedBytes::new(data);
            write_id_with_stamp(&path, &self.k1, hashed.sha(), self.complete, stamp.as_deref());
            write_manifest_reader_with_stamp(&path, loads_mr, hashed.sha(), stamp.as_deref(), Some(hashed.bytes()));
            write_impure_macro_with_stamp(&path, loads_impure, hashed.sha(), stamp.as_deref(), Some(hashed.bytes()));
            let size = hashed.len() as u64;
            let sha = hashed.sha().to_owned();
            let (leak, kept) = if need_leak_check {
                // A compressed IR body can still name the old target directory.
                // Its content address covers the exact on-disk bytes.
                if path.extension().is_some_and(|ext| ext == "forge-lto") {
                    let decoded = forge::ir::sidecar::decode(hashed.into_bytes()).ok()?;
                    (check_leaks(&decoded), None)
                } else {
                    let leak = check_leaks(hashed.bytes());
                    let kept = (buffer_outputs
                        && hashed.len() <= MAX_BUFFERED_INGEST_BYTES
                        && !matches!(leak, Some(Leak::Target | Leak::WorkspaceHard)))
                        .then_some(hashed);
                    (leak, kept)
                }
            } else {
                (None, None)
            };
            Some((
                RecordedOutput {
                    path,
                    output: Output { rel, sha, size, exec },
                    data: kept,
                    expected_md,
                },
                leak,
            ))
        };
        let workers = pending_outputs.len().min(4);
        for (rec, leak) in parallel_map(pending_outputs, workers, process_output, |_| false).into_iter().flatten().flatten() {
            record_leak(leak, &mut why_not);
            bytes += rec.output.size;
            recorded.push(rec);
        }
        if recorded.len() != output_count {
            why_not = why_not.or(Some("unreadable outputs"));
        }
        let pending_incremental = if why_not.is_none()
            && self.incr.store_session
            && let (Some(fresh), Some((crate_dir, session_dir, session_path))) = (&fresh_incr, &located_session)
        {
            collect_incremental_session_for_store(
                self.store,
                crate_dir,
                session_dir,
                session_path,
                &fresh.tmp,
                self.incr.max_bytes,
                max_leak_needle_len,
                |data| check_leaks(data).is_some(),
            )
        } else {
            None
        };
        let stored = match why_not {
            Some(reason) => Err(reason),
            None => self.put(
                started,
                ms,
                recorded.into_iter().map(|r| (r.path, r.output, r.data, r.expected_md)).collect(),
                &stderr_all,
                &stdout_all,
                prev_hashes,
                workspace_leaked,
                pending_incremental,
            ),
        };
        if let (Some(fresh), Some((crate_dir, session_dir, session_path))) = (&fresh_incr, &located_session) {
            install_fresh_session(&fresh.real_incr_dir, crate_dir, session_dir, session_path);
        }
        let outcome = match stored {
            Ok((method, shared)) => {
                self.store.log_stat("put", bytes, ms, method);
                session_log(self.ctx, "miss", self.inv, bytes, ms, if shared { "stored" } else { "stored for this checkout only" });
                if shared { store::InflightOutcome::Shared } else { store::InflightOutcome::Unshareable }
            }
            Err(why) => {
                session_log(self.ctx, "miss", self.inv, bytes, ms, why);
                store::InflightOutcome::Unshareable
            }
        };
        set_last_output_hash_count(output_hashes.load(Ordering::Relaxed));
        (UnitResult { code: 0, backend }, outcome)
    }

    /// How the unit was stored, and whether other checkouts of the workspace
    /// can use it.
    #[allow(clippy::too_many_arguments)]
    fn put(
        &self,
        started: SystemTime,
        ms: u64,
        mut outputs: Vec<(PathBuf, Output, Option<store::HashedBytes>, Option<fs::Metadata>)>,
        stderr: &[u8],
        stdout: &[u8],
        prev_hashes: &HashMap<String, Option<HashedInput>>,
        workspace_leaked: bool,
        mut pending_incremental: Option<store::StagedIncrementalPack>,
    ) -> Result<(Method, bool), &'static str> {
        // Without `forge`'s file to take them (`forge_ir::time`), the
        // plugin's timings are in `stderr`, and the key does not hold
        // `FORGE_TIME`: stored, they would come back in builds without it.
        if forge::ir::time::on_stderr() {
            return Err("FORGE_TIME prints timings to rustc's stderr");
        }
        let dep_name = format!("{}.d", self.inv.output_stem());
        let dep_text = fs::read_to_string(self.inv.out_dir.join(&dep_name)).map_err(|_| "no dep-info")?;
        let (files, env_deps) = parse_depinfo(&dep_text);
        let check_static_link = needs_static_native_link_check(self.inv, self.paths);
        let hash_one_source = |file: &Cow<'_, str>| -> Result<(String, String), &'static str> {
            let stored = self.paths.norm_input(file);
            let real = self.paths.resolve_input(&stored).ok_or("unresolvable source path")?;
            let md = fs::metadata(&real).map_err(|_| "missing source file")?;
            // A file written while rustc ran may not be what rustc read.
            if md.modified().map_or(true, |t| t >= started) {
                return Err("source changed during the build");
            }
            if let Some(Some(cached)) = prev_hashes.get(stored.as_ref())
                && let Some(cached_stamp) = cached.stamp.as_deref()
                && settled_extern_stamp_with_metadata(&real, &md, cached.read_started).as_deref() == Some(cached_stamp)
                && (!self.clippy || cached.cargo_lint.is_some())
                && (!check_static_link || cached.static_native_link.is_some())
            {
                if self.clippy && cached.cargo_lint == Some(true) {
                    return Err(CARGO_LINTS);
                }
                if check_static_link && cached.static_native_link == Some(true) {
                    return Err("untracked build input");
                }
                let stored = match stored {
                    Cow::Borrowed(_) => file.as_ref().to_owned(),
                    Cow::Owned(s) => s,
                };
                return Ok((stored, cached.sha.clone()));
            }
            let data = fs::read(&real).map_err(|_| "unreadable source file")?;
            if self.clippy && names_cargo_lint(&data) {
                return Err(CARGO_LINTS);
            }
            if check_static_link && source_links_static_native(&data) {
                return Err("untracked build input");
            }
            let sha = hash::hex_of(&data);
            let stored = match stored {
                Cow::Borrowed(_) => file.as_ref().to_owned(),
                Cow::Owned(s) => s,
            };
            Ok((stored, sha))
        };
        // Hashing pays for its threads from 16 files on; the first failure
        // stops the rest.
        let workers = if files.len() >= 16 { files.len().div_ceil(8).min(4) } else { 1 };
        let inputs = parallel_map(files.iter().collect(), workers, hash_one_source, Result::is_err)
            .into_iter()
            .flatten()
            .collect::<Result<Vec<_>, _>>()?;
        // OUT_DIR is in the key by content, not by path.
        let mut env: Vec<_> = env_deps.into_iter().filter(|(k, _)| k != "OUT_DIR").map(|(k, v)| {
            (k, v.map(|v| match self.paths.norm(&v) { Cow::Borrowed(_) => v, Cow::Owned(s) => s }))
        }).collect();
        let mut shared = true;
        if let Some(ws) = &self.paths.workspace {
            // A variable's value is never normalized here: a unit that read
            // one of these only matches where the value is the same.
            const CHECKOUT: [&str; 2] = ["CARGO_MANIFEST_DIR", "CARGO_MANIFEST_PATH"];
            let read = env.iter().any(|(k, v)| CHECKOUT.contains(&k.as_str()) && v.is_some());
            let expected_leak = read || self.inv.loads_manifest_reader() || self.inv.is_link();
            if workspace_leaked && !expected_leak {
                return Err("output embeds the workspace path");
            }
            shared = !read && !self.inv.loads_manifest_reader() && !workspace_leaked;
            if !shared && !env.iter().any(|(k, _)| k == CHECKOUT[0]) {
                env.push((CHECKOUT[0].to_owned(), Some(ws.manifest_dir.clone())));
            }
        } else if workspace_leaked {
            return Err("output embeds the workspace path");
        }
        let k2 = level2_key(&self.k1, &inputs, &env);
        let key = self.stored_under(std::str::from_utf8(stderr).map_err(|_| "non-UTF-8 diagnostics")?);
        let io = |_| "store write failed";
        let stderr = self.paths.to_template(std::str::from_utf8(stderr).map_err(|_| "non-UTF-8 diagnostics")?).ok_or("unrelocatable diagnostics")?;
        let dep = self.paths.depinfo_paths(&dep_text, false).ok_or("unrelocatable dep-info")?;
        if let Some(ws) = &self.paths.workspace
            && [stderr.as_bytes(), dep.as_bytes(), stdout].iter().any(|text| ws.leaks_into(text))
        {
            return Err("messages or dep-info embed the workspace path");
        }
        // A macro can have seen a different directory listing than K1 did,
        // without any change to the files rustc named in dep-info.
        self.revalidate_watches(Some(started))?;
        // Until the manifest names them, `gc` must not take the files. A
        // build never waits for a `gc`: while one runs, the unit is not stored.
        let Some(_lock) = self.store.write_lock().map_err(io)? else { return Err("the store is being collected") };
        let writes_fresh_rmeta = outputs.iter().any(|(_, o, _, _)| {
            Path::new(&o.rel)
                .extension()
                .and_then(|e| e.to_str())
                .is_some_and(|e| e.eq_ignore_ascii_case("rmeta"))
        });
        let allow_exec_hardlink = store::link_mode() == store::LinkMode::Hardlink;
        // On ingest under explicit `FORGE_STORE_LINK_MODE=hardlink`, Case A
        // creates a new `0555` blob directly from this just-compiled output
        // (keeping its fresh mtime), while Case B (replacing a freshly compiled
        // output with an existing store blob) must NEVER swap in an inode older
        // than `started` (or older than any `--extern` dep), preventing stale
        // downstream fingerprints after `cargo clean -p X`.
        #[cfg(unix)]
        let exec_min_mtime = if allow_exec_hardlink
            && outputs.iter().any(|(_, o, _, _)| self.inv.is_exec_hardlink_eligible_output(o))
        {
            max_extern_mtime(&self.inv.externs).map_or(started, |dep| dep.max(started))
        } else {
            started
        };
        #[cfg(not(unix))]
        let exec_min_mtime = started;
        let loads_mr = self.inv.loads_manifest_reader();
        let loads_impure = self.inv.loads_impure_macro();
        let (mut cloned_bytes, mut hardlinked_bytes, mut copied_bytes) = (0u64, 0u64, 0u64);
        for (path, o, data, expected_md) in &mut outputs {
            let ingest_policy = if o.exec {
                if allow_exec_hardlink && self.inv.is_exec_hardlink_eligible_output(o) {
                    store::IngestPolicy::AllowSharedExecHardlink(exec_min_mtime)
                } else {
                    store::IngestPolicy::NoHardlink
                }
            } else if !store::hardlink_eligible_path(path) {
                store::IngestPolicy::NoHardlink
            } else if writes_fresh_rmeta {
                store::IngestPolicy::AllowSharedHardlink
            } else {
                store::IngestPolicy::ExclusiveHardlinkOnly
            };
            let ingested = match data.take() {
                Some(hashed) => self.store.ingest_hashed_file_with_policy(
                    path,
                    &hashed,
                    ingest_policy,
                    expected_md.as_ref(),
                ),
                None => self.store.ingest_file_with_policy(
                    path,
                    &o.sha,
                    ingest_policy,
                    expected_md.as_ref(),
                ),
            }
            .map_err(io)?;
            match ingested {
                Method::Clone => cloned_bytes = cloned_bytes.saturating_add(o.size),
                Method::Hardlink => {
                    hardlinked_bytes = hardlinked_bytes.saturating_add(o.size);
                    // Refresh `.forge-ids` and `.manifest-reader` stamps after
                    // hard-link-back (which updates `st_ctime` via chmod/link or
                    // swaps to an existing shared inode) so downstream crates
                    // avoid re-hashing the `.rlib`.
                    if let Ok(md) = fs::symlink_metadata(path.as_path())
                        && md.is_file()
                        && md.len() == o.size
                        && let Some(stamp) = extern_stamp_path_with_metadata(path, &md)
                    {
                        write_id_with_stamp(path, &self.k1, &o.sha, self.complete, Some(&stamp));
                        write_manifest_reader_with_stamp(path, loads_mr, &o.sha, Some(&stamp), None);
                        write_impure_macro_with_stamp(path, loads_impure, &o.sha, Some(&stamp), None);
                    }
                }
                Method::Copy => copied_bytes = copied_bytes.saturating_add(o.size),
            }
        }
        let method = if hardlinked_bytes > 0 && hardlinked_bytes >= cloned_bytes && hardlinked_bytes >= copied_bytes {
            Method::Hardlink
        } else if copied_bytes > 0 && copied_bytes > cloned_bytes && copied_bytes > hardlinked_bytes {
            Method::Copy
        } else {
            Method::Clone
        };
        // Optional solid-zstd portable incremental pack staged outside all
        // locks and published under non-blocking shared `v2/incr.lock` (fixed
        // lock order: `v2/gc.lock` -> `v2/incr.lock`) BEFORE publishing
        // `v2/units/<ab>/<key>/<k2>`. If incremental GC holds exclusive
        // `v2/incr.lock`, silently skip without stalling the build.
        let mut wrote_incr_pack = false;
        if let Some(staged) = pending_incremental.take() {
            wrote_incr_pack = self.store.write_incremental_pack(&key, &k2, staged).unwrap_or(false);
        }
        let m = Manifest {
            crate_name: self.inv.crate_name.to_owned(),
            created: store::now_secs(),
            compile_ms: ms,
            final_link: self.inv.links_final_artifact(),
            inputs,
            env,
            outputs: outputs.into_iter().map(|(_, o, _, _)| o).collect(),
            depinfo: Some((dep_name, self.store.ingest_replay(dep.as_bytes()).map_err(io)?)),
            stderr: self.store.ingest_replay(stderr.as_bytes()).map_err(io)?,
            stdout: if stdout.is_empty() { String::new() } else { self.store.ingest_replay(stdout).map_err(io)? },
        };
        self.store.write_manifest(&key, &k2, &m).map_err(io)?;
        self.record_key(&key, &k2, &m);
        drop(_lock);
        if wrote_incr_pack {
            self.store.maybe_gc_incremental(self.incr.max_bytes);
        }
        self.upload_s3(&key, &k2, &m);
        Ok((method, shared))
    }

    fn resolve_s3_client(&self) -> Option<crate::s3::S3Client> {
        if self.ctx.no_store
            || self.inv.is_link()
            || self.inv.is_target_cpu_native()
            || crate::s3::is_offline()
            || crate::s3::is_breaker_tripped(self.ctx.session.as_deref())
        {
            return None;
        }
        match crate::s3::resolve_active_config(&store::forge_home()) {
            Ok(Some(cfg)) => Some(crate::s3::S3Client::new(cfg)),
            Ok(None) => None,
            Err(why) => {
                self.note_s3_error(&crate::s3::S3Error::TransportOrRemote(why));
                None
            }
        }
    }

    fn note_s3_error(&self, err: &crate::s3::S3Error) {
        self.store.log_stat("s3-err", 0, 0, Method::Copy);
        let detail = err.message().replace(['\t', '\r', '\n'], " ");
        if err.should_trip_breaker() {
            if crate::s3::trip_breaker(self.ctx.session.as_deref(), &detail) {
                session_log(self.ctx, "s3-err", self.inv, 0, 0, &detail);
            }
        } else {
            session_log(self.ctx, "s3-err", self.inv, 0, 0, &detail);
        }
    }

    /// Queries the S3 remote cache (L2) on a local L1 miss. Downloads only
    /// missing blobs, verifies every blob's BLAKE3 digest before writing it to
    /// local L1, installs the unit manifest atomically into L1, and restores
    /// outputs via the normal L1 path. Always fails open on any error.
    fn try_fetch_s3(
        &self,
        hashes: &mut HashMap<String, Option<HashedInput>>,
        check_static_link: bool,
    ) -> bool {
        let Some(client) = self.resolve_s3_client() else {
            return false;
        };
        let rkey = rendered_key(&self.k1, self.inv);
        let candidates = [self.k1.as_str(), rkey.as_str()];
        let mut tripped = false;

        for key in candidates {
            let (remote_k2, manifest, manifest_wire_bytes) = match client.get_unit_manifest(key) {
                Ok(Some(found)) => found,
                Ok(None) => continue,
                Err(e) => {
                    self.note_s3_error(&e);
                    if e.should_trip_breaker() {
                        tripped = true;
                        break;
                    }
                    continue;
                }
            };

            if !inputs_match(
                &manifest,
                self.paths,
                self.clippy,
                check_static_link,
                |k| (!crate::s3::is_s3_env(k)).then(|| std::env::var(k).ok()).flatten(),
                hashes,
            ) {
                continue;
            }

            let expected_k2 = level2_key(&self.k1, &manifest.inputs, &manifest.env);
            if expected_k2 != remote_k2 {
                self.note_s3_error(&crate::s3::S3Error::Integrity(
                    "remote unit manifest k2 digest does not match inputs".into(),
                ));
                continue;
            }

            // Hold local shared write_lock while staging and publishing L1 blobs
            // + manifest so GC cannot sweep staged files in `tmp/` or newly
            // published blobs before the manifest references them.
            let Ok(Some(_lock)) = self.store.write_lock() else {
                return false;
            };

            struct StagedBlobs(Vec<(String, PathBuf)>);
            impl Drop for StagedBlobs {
                fn drop(&mut self) {
                    for (_, path) in self.0.drain(..) {
                        let _ = fs::remove_file(path);
                    }
                }
            }

            let referenced = crate::s3::manifest_referenced_blobs(&manifest);
            let mut total_wire_bytes = manifest_wire_bytes;
            let mut staged = StagedBlobs(Vec::new());
            let mut fetch_ok = true;

            for (sha, expected_size) in &referenced {
                if self.store.has_blob(sha, *expected_size) {
                    continue;
                }
                let Ok((tmp_path, file)) = self.store.create_staged_blob() else {
                    return false;
                };
                staged.0.push((sha.clone(), tmp_path));
                match client.get_blob_to_writer(sha, *expected_size, io::BufWriter::new(file)) {
                    Ok(Some(wire_bytes)) => {
                        total_wire_bytes = total_wire_bytes.saturating_add(wire_bytes);
                    }
                    Ok(None) => {
                        fetch_ok = false;
                        break;
                    }
                    Err(crate::s3::BlobWriteError::S3(e)) => {
                        self.note_s3_error(&e);
                        if e.should_trip_breaker() {
                            tripped = true;
                        }
                        fetch_ok = false;
                        break;
                    }
                    Err(crate::s3::BlobWriteError::LocalIo) => {
                        return false;
                    }
                }
            }

            if !fetch_ok {
                drop(staged);
                drop(_lock);
                if tripped {
                    break;
                }
                continue;
            }

            // The manifest is valid under K1 even if local watches changed
            // during the download: restore checks them before publishing outputs.
            while let Some((sha, tmp_path)) = staged.0.pop() {
                if self.store.publish_staged_blob(&sha, &tmp_path).is_err() {
                    return false;
                }
            }
            if self.store.write_manifest(key, &remote_k2, &manifest).is_err() {
                return false;
            }
            drop(_lock);

            let manifest_path = self.store.unit_manifest_path(key, &remote_k2);
            match self.restore(key, &manifest_path, &manifest) {
                Ok(false) => return false,
                Ok(true) => {
                    // Now in the local store like any unit taken from it.
                    self.record_hit(key, &manifest_path);
                    self.store.log_stat("s3-hit", total_wire_bytes, manifest.compile_ms, Method::Copy);
                    session_log(self.ctx, "s3-hit", self.inv, total_wire_bytes, manifest.compile_ms, "s3");
                    return true;
                }
                Err(_) => {
                    let _ = fs::remove_file(&manifest_path);
                }
            }
        }

        if !tripped {
            self.store.log_stat("s3-miss", 0, 0, Method::Copy);
        }
        false
    }

    /// Uploads a newly cached local L1 unit to S3 (blobs FIRST, unit manifest
    /// LAST). Always probes S3 with `HEAD` before `PUT` (never relying on stale
    /// local upload markers that break under bucket lifecycle expiration).
    /// Strictly fail-open: never fails a build.
    fn upload_s3(&self, key: &str, k2: &str, m: &Manifest) {
        let Some(client) = self.resolve_s3_client() else {
            return;
        };
        if client.is_read_only() || !client.has_credentials() {
            return;
        }
        let referenced = crate::s3::manifest_referenced_blobs(m);
        // Skip the entire unit cleanly if any referenced blob exceeds the remote
        // download cap so unreadable blobs or dangling manifests are never uploaded.
        for (sha, expected_size) in &referenced {
            let size = expected_size.or_else(|| self.store.blob_size(sha));
            if size.is_some_and(|sz| sz > crate::s3::MAX_BLOB_DECOMPRESSED as u64) {
                return;
            }
        }
        let mut total_wire_bytes = 0u64;

        // Upload every missing blob BEFORE uploading the unit manifest so no
        // concurrent reader can observe a manifest referencing missing blobs.
        for (sha, _) in &referenced {
            match client.head_blob(sha) {
                Ok(true) => continue,
                Ok(false) => {}
                Err(e) => {
                    self.note_s3_error(&e);
                    return;
                }
            }
            // If the blob is stored locally only as a cold `.zst` frame,
            // verify its decompressed BLAKE3 and upload the compressed frame
            // directly without re-compressing.
            match self.store.read_verified_compressed_blob(
                sha,
                crate::s3::MAX_BLOB_DECOMPRESSED,
                crate::s3::MAX_BLOB_COMPRESSED,
            ) {
                Ok(Some(zst_bytes)) => {
                    match client.put_compressed_blob(sha, zst_bytes) {
                        Ok(wire_bytes) => {
                            total_wire_bytes = total_wire_bytes.saturating_add(wire_bytes);
                        }
                        Err(crate::s3::S3Error::Integrity(_)) => {
                            return;
                        }
                        Err(e) => {
                            self.note_s3_error(&e);
                            return;
                        }
                    }
                    continue;
                }
                Ok(None) => {}
                Err(_) => return,
            }
            let Ok(raw) = self.store.read_blob(sha) else {
                return;
            };
            if raw.len() > crate::s3::MAX_BLOB_DECOMPRESSED {
                return;
            }
            match client.put_blob(sha, &raw) {
                Ok(wire_bytes) => {
                    total_wire_bytes = total_wire_bytes.saturating_add(wire_bytes);
                }
                Err(crate::s3::S3Error::Integrity(_)) => {
                    return;
                }
                Err(e) => {
                    self.note_s3_error(&e);
                    return;
                }
            }
        }

        match client.put_unit_manifest(key, k2, m) {
            Ok(wire_bytes) => {
                total_wire_bytes = total_wire_bytes.saturating_add(wire_bytes);
                self.store.log_stat("s3-put", total_wire_bytes, 0, Method::Copy);
                session_log(self.ctx, "s3-put", self.inv, total_wire_bytes, 0, "s3");
            }
            Err(crate::s3::S3Error::Integrity(_)) => {}
            Err(e) => {
                self.note_s3_error(&e);
            }
        }
    }
}

/// A crate of the standard library's build (`cargo -Zbuild-std` passes
/// `-Z force-unstable-if-unmarked` to those, and to nothing else).
fn is_sysroot_crate(args: &[String]) -> bool {
    args.windows(2).any(|w| w[0] == "-Z" && same_flag_name(&w[1], "force-unstable-if-unmarked"))
        || args.iter().any(|a| a.strip_prefix("-Z").is_some_and(|v| same_flag_name(v, "force-unstable-if-unmarked")))
}

/// `<sysroot>/lib/rustlib/src/rust` when the crate's root source is in it
/// (the `rust-src` component, which `-Zbuild-std` builds from).
fn rust_src_root(args: &[String]) -> Option<&str> {
    args.iter().filter(|a| a.ends_with(".rs")).find_map(|a| {
        ["/lib/rustlib/src/rust/library/", "\\lib\\rustlib\\src\\rust\\library\\"]
            .iter()
            .find_map(|marker| a.find(marker).map(|at| &a[..at + "/lib/rustlib/src/rust".len()]))
    })
}

/// Is standard input the null device (nothing to read)?
#[cfg(windows)]
fn stdin_is_null() -> bool {
    use std::os::windows::io::AsRawHandle;
    windows_null_handle(io::stdin().as_raw_handle())
}

#[cfg(windows)]
fn windows_null_handle(handle: std::os::windows::io::RawHandle) -> bool {
    use std::ffi::c_void;
    // GetFileType also identifies consoles and serial ports as character
    // devices. Query the existing handle's object name without reading it.
    #[link(name = "kernel32")]
    unsafe extern "system" { fn GetFileType(handle: *mut c_void) -> u32; }
    #[link(name = "ntdll")]
    unsafe extern "system" {
        fn NtQueryObject(handle: *mut c_void, class: i32, info: *mut c_void, len: u32, returned: *mut u32) -> i32;
    }
    const FILE_TYPE_CHAR: u32 = 2;
    const OBJECT_NAME_INFORMATION: i32 = 1;
    // OBJECT_NAME_INFORMATION starts with a UNICODE_STRING, followed by
    // the UTF-16 name. A longer name cannot match and the query may fail.
    #[repr(C)]
    struct Name {
        len: u16,
        capacity: u16,
        buffer: *const u16,
        text: [u16; 13],
    }
    let mut name = Name { len: 0, capacity: 0, buffer: std::ptr::null(), text: [0; 13] };
    // The synchronous call writes into this aligned buffer. Compare only
    // when the returned string designates the inline storage we provided.
    unsafe {
        GetFileType(handle) == FILE_TYPE_CHAR
            && NtQueryObject(handle, OBJECT_NAME_INFORMATION, (&raw mut name).cast(), size_of::<Name>() as u32, std::ptr::null_mut()) == 0
            && name.buffer == name.text.as_ptr()
            && name.len == 24
            && name.text[..12].iter().copied().eq(r"\Device\Null".encode_utf16())
    }
}

#[cfg(unix)]
fn stdin_is_null() -> bool {
    use std::os::unix::fs::{FileTypeExt, MetadataExt};
    match (fs::metadata("/dev/fd/0"), fs::metadata("/dev/null")) {
        (Ok(a), Ok(b)) => a.file_type().is_char_device() && a.rdev() == b.rdev(),
        _ => false,
    }
}

/// The key of a question to rustc ([`probe`]), or `None` if `args` is not
/// one whose answer only depends on what the key holds.
fn probe_key(ctx: &Ctx, rustc: &str, args: &[String], env: impl Iterator<Item = (String, String)>) -> Option<String> {
    let version = matches!(args, [a] if a == "-vV");
    // `rustc - --crate-name ___ --print=file-names --print=cfg ...
    // [--target T] [RUSTFLAGS]`: the crate is the (empty) standard input.
    let mut target_info = args.first().is_some_and(|a| a == "-");
    let mut prints = false;
    let mut i = 1;
    while target_info && i < args.len() {
        let a = args[i].as_str();
        i += 1;
        // A print request may write to a named output file. Cargo only asks
        // for these stdout answers on an empty input.
        if a == "--print" || a.starts_with("--print=") {
            let value = a.strip_prefix("--print=").or_else(|| {
                let value = args.get(i)?;
                i += 1;
                Some(value.as_str())
            });
            target_info = matches!(value, Some("file-names" | "sysroot" | "split-debuginfo" | "crate-name" | "cfg"));
            prints = true;
            continue;
        }
        // Profiling and other unstable options can produce files or
        // per-invocation diagnostics even for a --print-only command.
        if let Some(option) = a.strip_prefix("-Z") {
            let option = if option.is_empty() {
                let value = args.get(i)?;
                i += 1;
                value.as_str()
            } else {
                option
            };
            target_info = matches!(option.split('=').next(), Some("threads" | "unstable-options"));
            continue;
        }
        let two = matches!(a, "--crate-name" | "--crate-type" | "--target" | "--cfg" | "--check-cfg" | "-C");
        let one = ["--crate-type=", "--target=", "--cfg=", "--check-cfg=", "-C", "-W", "-A"].iter().any(|p| a.starts_with(p));
        if two && i < args.len() {
            i += 1;
        } else if !one {
            target_info = false;
        }
    }
    // `-C target-cpu=native` asks about this machine, and the answers may
    // be on a disk that several machines share.
    if !(version || (target_info && prints)) || args.iter().any(|a| a.contains("native")) {
        return None;
    }
    let mut h = Hasher::derive_key("forge store v3 probe");
    h.field(&ctx.rustc_id);
    h.field(rustc);
    // The answers are kept in this machine's Forge home, not shared like a
    // store unit: another compiler at the same path is told apart by its
    // full identity (on Unix, the change time a rewrite cannot restore),
    // not by its size and modification time.
    let identity = fs::metadata(rustc)
        .map(|md| extern_stamp_path_with_metadata(Path::new(rustc), &md).unwrap_or_else(|| stamp(&md)))
        .unwrap_or_default();
    h.field(identity);
    for a in args {
        h.field(a);
        // A target specification, a codegen backend: files named by an
        // argument are part of the question.
        for file in mentioned_files(a, Path::new(".")) {
            h.field(file_sha(&file)?);
        }
    }
    // What rustc itself reads from the environment (`RUSTC_BOOTSTRAP`,
    // ...). Target specifications found through `RUST_TARGET_PATH` are
    // files no argument names.
    #[cfg(windows)]
    let env = env.map(|(mut name, value)| {
        name.make_ascii_uppercase();
        (name, value)
    });
    let env: BTreeMap<String, String> = env.filter(|(k, _)| k.starts_with("RUST") || k.ends_with("_DEPLOYMENT_TARGET")).collect();
    if env.contains_key("RUST_TARGET_PATH") {
        return None;
    }
    for (k, v) in &env {
        h.field(k);
        h.field(v);
    }
    Some(h.hex())
}

/// The cache record is a decimal stdout length, newline, stdout, stderr.
fn probe_streams(record: &[u8]) -> Option<(&[u8], &[u8])> {
    let newline = record.iter().position(|&b| b == b'\n')?;
    let length = std::str::from_utf8(&record[..newline]).ok()?.parse().ok()?;
    record[newline + 1..].split_at_checked(length)
}

/// In a new target directory, before it compiles anything, cargo asks
/// rustc four questions, one after the other: its version (`-vV`, twice)
/// and what the host and the target are like (`--print=cfg` and others):
/// 80 ms of rustc start-ups at the head of every cold build. The answers
/// only depend on the compiler, the arguments and a few environment
/// variables: they are kept next to the front-end's own copy of
/// `rustc -vV` (`$FORGE_HOME/cache`, not the store: they are facts about
/// the toolchain, not build products), and given from there.
/// `FORGE_NO_PROBE_CACHE=1` asks rustc every time.
/// Returns the exit code if this was such a question.
fn probe(ctx: &Ctx, rustc: &str, args: &[String]) -> Option<i32> {
    if !matches!(args.first().map(String::as_str), Some("-vV" | "-")) {
        return None;
    }
    if std::env::var_os("FORGE_NO_PROBE_CACHE").is_some_and(|v| !v.is_empty() && v != "0") {
        return None;
    }
    let key = probe_key(ctx, rustc, args, std::env::vars_os().filter_map(|(k, v)| Some((k.into_string().ok()?, v.into_string().ok()?))))?;
    // The crate of a `--print` question is standard input: only the empty
    // one is known.
    if args[0] == "-" && !stdin_is_null() {
        return None;
    }
    let dir = store::forge_home().join("cache");
    let file = dir.join(format!("probe-{}", &key[..32]));
    if let Ok(data) = fs::read(&file)
        && let Some((stdout, stderr)) = probe_streams(&data)
    {
        let _ = io::stdout().write_all(stdout);
        let _ = io::stderr().write_all(stderr);
        return Some(0);
    }
    let mut probe_cmd = Command::new(rustc);
    probe_cmd.args(args).stdin(Stdio::null());
    crate::s3::strip_child_env(&mut probe_cmd);
    let out = crate::child::output(&mut probe_cmd).ok()?;
    if out.status.success() {
        let mut data = format!("{}\n", out.stdout.len()).into_bytes();
        data.extend_from_slice(&out.stdout);
        data.extend_from_slice(&out.stderr);
        let tmp = dir.join(format!("probe-{}.tmp{}", &key[..32], std::process::id()));
        if store::create_private_dir_all(&dir).is_ok() && fs::write(&tmp, data).is_ok() {
            let _ = fs::rename(&tmp, &file);
        }
    }
    let _ = io::stdout().write_all(&out.stdout);
    let _ = io::stderr().write_all(&out.stderr);
    Some(out.status.code().unwrap_or(1))
}

/// When `front.rs` could not unwrap a non-direct `rustc` (such as a custom
/// wrapper script), check whether executing `rustc` from a different `cwd`
/// (e.g. an external path dependency or registry crate) resolves a different
/// `rustc -vV` than the build's invocation directory. If so, bypass the store
/// and probe cache so a mismatched compiler can never poison `FORGE_STORE`.
fn undirect_rustc_mismatched(rustc: &str) -> bool {
    let Some(expected_hash) = std::env::var("__FORGE_RUSTC_VERSION_HASH").ok().filter(|v| !v.is_empty()) else {
        return false;
    };
    let Some(verified_dir) = std::env::var_os("__FORGE_RUSTC_UNDIRECT_DIR").filter(|v| !v.is_empty()) else {
        return false;
    };
    if let Ok(cwd) = std::env::current_dir() {
        let verified = PathBuf::from(verified_dir);
        if cwd == verified || matches!((cwd.canonicalize(), verified.canonicalize()), (Ok(a), Ok(b)) if a == b) {
            return false;
        }
    }
    let mut cmd = Command::new(rustc);
    cmd.arg("-vV").stdin(Stdio::null());
    crate::s3::strip_child_env(&mut cmd);
    let Ok(out) = crate::child::output(&mut cmd) else {
        return true;
    };
    if !out.status.success() {
        return true;
    }
    let Ok(version) = String::from_utf8(out.stdout) else {
        return true;
    };
    let mut vh = Hasher::derive_key("forge store v3 rustc version");
    vh.field(&version);
    vh.hex() != expected_hash
}

/// Entry point: `args` is `<rustc> <rustc args...>`, or a
/// `RUSTC_WORKSPACE_WRAPPER` chain `<wrapper> <rustc> <rustc args...>`, as
/// cargo runs a `RUSTC_WRAPPER`. Returns the exit code.
pub fn run(args: &[String]) -> i32 {
    let Some((compiler, rargs)) = split_compiler(args) else { return 2 };
    let Some(mut ctx) = Ctx::from_env() else { return exec_plain(compiler, rargs, &[], None, false) };
    let undirect_mismatch = compiler.last().is_some_and(|rustc| undirect_rustc_mismatched(rustc));
    if undirect_mismatch || opaque_wrapper(compiler) {
        ctx.no_store = true;
    }
    // What a wrapper answers also depends on the wrapper.
    if !undirect_mismatch
        && probe_cacheable(compiler)
        && let Some(code) = probe(&ctx, &compiler[0], rargs)
    {
        return code;
    }
    // Cargo retries long rustc commands as a single @file (one UTF-8
    // argument per line). Inspect the same arguments for routing and
    // store keys, but keep the short command line when launching rustc.
    // In particular, bypassing the wrapper here leaves LLVM linking stubs.
    let file_args;
    let expanded = if let [arg] = rargs && let Some(path) = arg.strip_prefix('@') {
        let Ok(text) = fs::read_to_string(path) else { return exec_plain(compiler, rargs, &[], None, false) };
        file_args = text.lines().map(str::to_owned).collect::<Vec<_>>();
        &file_args
    } else {
        rargs
    };
    // A terminator inside a response file: what we add would land after it,
    // where rustc reads only file names. Run rustc as it is.
    if !std::ptr::eq(expanded, rargs) && expanded.iter().any(|a| a == "--") {
        return exec_plain(compiler, rargs, &[], None, false);
    }
    let Some(mut inv) = Invocation::parse(expanded.iter().map(String::as_str)) else {
        return exec_plain(compiler, rargs, &[], None, false);
    };
    // The flag goes, not cargo's setting (`CARGO_INCREMENTAL=0`): that one is
    // in cargo's fingerprints, and the next build would compile every
    // workspace crate again. (Arguments in a file stay as they are.)
    // Keep `-C incremental` when the unit cannot produce a cross-checkout
    // store entry so `target/debug/incremental/` is populated on cold builds,
    // while shareable crates still populate and hit the store across checkouts.
    let is_response_file = !std::ptr::eq(expanded, rargs);
    let user_asks_incremental = std::env::vars_os().any(|(k, v)| asks_for_incremental(&k.to_string_lossy(), &v.to_string_lossy()));
    let lib_env = std::env::var_os("LIB");
    let whole_args;
    let mut cargo_incr_dir = None;
    let mut warm_cargo_incr = false;
    let rargs = if ctx.cold && !ctx.no_store && inv.uncacheable == Some("incremental") && !is_response_file
        && !user_asks_incremental
        && inv.strip_cold_incremental(lib_env.as_deref())
        && !inv.loads_impure_macro().is_impure()
        && let Some((args, incr_dir)) = take_cargo_incremental(rargs, inv.out_dir)
    {
        inv.uncacheable = None;
        cargo_incr_dir = Some(incr_dir);
        whole_args = args;
        &whole_args[..]
    } else {
        if !ctx.cold && !ctx.no_store && inv.uncacheable == Some("incremental") && !is_response_file
            && !user_asks_incremental
            && inv.strip_cold_incremental(lib_env.as_deref())
            && !inv.loads_impure_macro().is_impure()
            && let Some(incr_dir) = cargo_incremental_dir(rargs, inv.out_dir)
        {
            cargo_incr_dir = Some(incr_dir);
            warm_cargo_incr = true;
        }
        rargs
    };

    let depinfo = inv.emit.contains(&"dep-info").then(|| inv.out_dir.join(format!("{}.d", inv.output_stem())));
    let apple = inv.target.map_or(cfg!(target_vendor = "apple"), |t| t.contains("-apple-"));
    // `forge timings`: one line per unit, written when it is done.
    let timed = crate::timings::enabled().then(|| {
        let target = inv.target.map_or_else(|| ctx.host.clone(), str::to_string);
        (crate::timings::now_us(), inv.crate_name.to_string(), target, inv.crate_types.join(","))
    });
    let scope = inv.config_scope(&ctx);
    let code = run_invocation(ctx, inv, compiler, rargs, expanded, is_response_file, cargo_incr_dir.as_deref(), warm_cargo_incr);
    if let Some((start, name, target, types)) = timed {
        crate::timings::record_unit(&name, &target, &types, start);
    }
    if code == 0 && let Some(path) = depinfo {
        // The configuration id of the unit's own scope: cargo compiles the
        // unit again when that one changes, and only then.
        let mut deps = vec![(scope.env(), std::env::var(scope.env()).ok())];
        if apple {
            deps.extend(APPLE_TOOL_ENV.iter().map(|&k| (k, std::env::var(k).ok())));
        }
        // Clippy reads it, and does not say so as it does for its other
        // variables.
        if is_clippy_driver(&compiler[0]) {
            const NAME: &str = "CLIPPY_DISABLE_DOCS_LINKS";
            deps.push((NAME, std::env::var(NAME).ok()));
        }
        if let Err(e) = record_config_dependencies(&path, &deps) {
            eprintln!("forge: cannot record compiler configuration in {}: {e}", path.display());
            return 1;
        }
    }
    code
}

/// Does this environment variable hold flags of the user's with an
/// incremental directory?
fn asks_for_incremental(name: &str, value: &str) -> bool {
    name.ends_with("RUSTFLAGS") && value.contains("incremental=")
}

/// Extracts cargo's `-C incremental=<dir>`, which names `incremental` in the
/// profile's directory, returning both the arguments without it and `<dir>`.
/// `None` if that is not the one directory they name: the user chose another.
fn take_cargo_incremental(args: &[String], out_dir: &Path) -> Option<(Vec<String>, PathBuf)> {
    let mut out = Vec::with_capacity(args.len());
    let mut found: Option<PathBuf> = None;
    let mut args = args.iter().peekable();
    while let Some(arg) = args.next() {
        let inline = arg.strip_prefix("-Cincremental=").or_else(|| arg.strip_prefix("--codegen=incremental="));
        let separate = (arg == "-C" || arg == "--codegen").then(|| args.peek()?.strip_prefix("incremental=")).flatten();
        let Some(dir) = inline.or(separate).map(Path::new) else {
            out.push(arg.clone());
            continue;
        };
        if inline.is_some() || dir.file_name()? != "incremental" || !out_dir.starts_with(dir.parent()?) {
            return None;
        }
        if found.replace(dir.to_path_buf()).is_some() {
            return None;
        }
        args.next();
    }
    found.map(|dir| (out, dir))
}

/// Returns cargo's `-C incremental=<dir>` if it is the sole incremental flag
/// and points to `<profile>/incremental` above `out_dir`.
fn cargo_incremental_dir(args: &[String], out_dir: &Path) -> Option<PathBuf> {
    let mut found: Option<PathBuf> = None;
    let mut args = args.iter().peekable();
    while let Some(arg) = args.next() {
        let inline = arg.strip_prefix("-Cincremental=").or_else(|| arg.strip_prefix("--codegen=incremental="));
        let separate = (arg == "-C" || arg == "--codegen").then(|| args.peek()?.strip_prefix("incremental=")).flatten();
        let Some(dir) = inline.or(separate).map(Path::new) else {
            continue;
        };
        if inline.is_some() || dir.file_name()? != "incremental" || !out_dir.starts_with(dir.parent()?) {
            return None;
        }
        if found.replace(dir.to_path_buf()).is_some() {
            return None;
        }
        args.next();
    }
    found
}

#[cfg(test)]
fn without_cargo_incremental(args: &[String], out_dir: &Path) -> Option<Vec<String>> {
    take_cargo_incremental(args, out_dir).map(|(args, _)| args)
}

/// Returns `out_dir` relative to `cwd` when `out_dir` lies strictly inside
/// `cwd` and resolves to the same directory.
fn relative_out_dir(cwd: &Path, out_dir: &Path) -> Option<String> {
    let rel = if let Ok(rel) = out_dir.strip_prefix(cwd) {
        rel.to_path_buf()
    } else {
        let cwd_canon = cwd.canonicalize().ok()?;
        let out_canon = out_dir.canonicalize().ok()?;
        out_canon.strip_prefix(&cwd_canon).ok()?.to_path_buf()
    };
    if rel.as_os_str().is_empty()
        || !rel.components().all(|c| matches!(c, std::path::Component::Normal(_)))
    {
        return None;
    }
    if cwd.join(&rel).canonicalize().ok() != out_dir.canonicalize().ok() {
        return None;
    }
    rel.to_str().map(str::to_owned)
}

/// Rewrites the single `--out-dir` argument in `args` to `rel_out_dir`.
fn rewrite_out_dir_arg(args: &[String], rel_out_dir: &str) -> Option<Vec<String>> {
    let mut out = Vec::with_capacity(args.len());
    let mut found = 0usize;
    let mut iter = args.iter();
    while let Some(arg) = iter.next() {
        if arg == "--out-dir" {
            let _old = iter.next()?;
            out.push("--out-dir".to_string());
            out.push(rel_out_dir.to_string());
            found += 1;
        } else if arg.starts_with("--out-dir=") {
            out.push(format!("--out-dir={rel_out_dir}"));
            found += 1;
        } else {
            out.push(arg.clone());
        }
    }
    (found == 1).then_some(out)
}

/// Cargo reads these comments after the wrapper returns. Add them after
/// either compilation or restore, and also when the store is disabled.
/// The store's key already contains these settings; its cached dep-info
/// need not retain the digest of the invocation that populated it, nor
/// the id of another scope: a unit depends on one.
fn record_config_dependencies(path: &Path, deps: &[(&str, Option<String>)]) -> io::Result<()> {
    let text = match fs::read_to_string(path) {
        Ok(text) => text,
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(()),
        Err(e) => return Err(e),
    };
    let mut out = String::with_capacity(text.len() + 256);
    for line in text.lines() {
        if let Some(dep) = line.strip_prefix("# env-dep:") {
            let name = dep.split('=').next().unwrap_or(dep);
            if deps.iter().any(|(k, _)| *k == name) || ConfigScope::ALL.iter().any(|scope| scope.env() == name) {
                continue;
            }
        }
        out.push_str(line);
        out.push('\n');
    }
    for (name, value) in deps {
        out.push_str("# env-dep:");
        out.push_str(name);
        if let Some(value) = value {
            out.push('=');
            out.push_str(&value.replace('\\', "\\\\").replace('\n', "\\n").replace('\r', "\\r"));
        }
        out.push('\n');
    }
    fs::write(path, out)
}

#[allow(clippy::too_many_arguments)]
fn run_invocation(
    ctx: Ctx,
    inv: Invocation,
    compiler: &[String],
    rargs: &[String],
    expanded: &[String],
    is_response_file: bool,
    cargo_incr_dir: Option<&Path>,
    warm_cargo_incr: bool,
) -> i32 {
    if let Some(why) = inv.refused(&ctx) {
        // Before anything is written: the front-end says why the build failed.
        session_log(&ctx, REFUSED_UNIT, &inv, 0, 0, &why);
        return 101;
    }
    let explicit_backend = inv.has_explicit_codegen_backend();
    let all_marker = inv.uses_forge(&ctx).then(|| llvm_only_marker(&ctx, &inv));
    let uses_forge = all_marker.as_ref().is_some_and(|m| refuses_llvm(&ctx, &inv) || !m.exists());
    crate::timings::note_backend(uses_forge);
    if let Some(m) = all_marker.as_ref().filter(|_| !uses_forge) {
        // An earlier build gave up on this unit: the front-end says so in
        // every build that has it, a program is not all Forge's code.
        session_log(&ctx, "llvm", &inv, 0, 0, &marker_reason(m));
    }
    // Another backend links this unit, and cannot make the native code its
    // dependencies left to the link (see `Invocation::deferred_side`):
    // the front-end runs cargo again, the libraries compiled whole.
    if !uses_forge && ctx.backend.is_some() && inv.llvm_link_needs_whole_libraries(all_marker.is_some() || explicit_backend) {
        session_log(&ctx, "eager", &inv, 0, 0, "");
        let backend = if explicit_backend { "the selected backend" } else { "LLVM" };
        eprintln!("forge: `{}` is linked by {backend}: compiling its dependencies' native code first", inv.crate_name);
        return 101;
    }
    let marker = all_marker.as_deref().filter(|_| uses_forge);
    // Rustc does not manage Forge sidecars. In particular an LLVM compile
    // or a store hit with no sidecar must retire the previous producer's IR.
    if inv.crate_types.iter().any(|t| matches!(*t, "lib" | "rlib")) && inv.emit.contains(&"link") {
        let path = inv.out_dir.join(format!("lib{}.forge-lto", inv.output_stem()));
        if let Err(e) = fs::remove_file(&path) && e.kind() != io::ErrorKind::NotFound {
            eprintln!("forge: cannot remove {}: {e}", path.display());
            return 1;
        }
    }
    let res = run_unit(&ctx, &inv, compiler, rargs, expanded, marker, is_response_file, cargo_incr_dir, warm_cargo_incr);
    if res.code == 0 {
        let (forge_marker, llvm_marker) = match res.backend {
            UnitBackend::Forge => (marker, None),
            UnitBackend::Llvm => (None, all_marker.as_deref().filter(|m| m.exists())),
        };
        host_unit_done_with_llvm(&ctx, &inv, forge_marker, llvm_marker);
    }
    res.code
}

/// Does one of the unit's arguments name rustc's `-Zthreads`, as
/// `-Zthreads=...` or as `-Z threads=...`?
fn names_threads(args: &[String]) -> bool {
    let threads = |flag: &str| flag == "threads" || flag.starts_with("threads=");
    let mut iter = args.iter();
    while let Some(arg) = iter.next() {
        match arg.as_str() {
            "-Z" => {
                if iter.next().is_some_and(|next| threads(next)) {
                    return true;
                }
            }
            a => {
                if a.strip_prefix("-Z").is_some_and(threads) {
                    return true;
                }
            }
        }
    }
    false
}

/// Source, in bytes of `.rs` files next to and under a crate's root file,
/// below which a crate gets one front-end thread ([`one_frontend_thread`]) on
/// hosts with more than [`crate::power::LOW_CORE_LIMIT`] effective cores.
/// Measured on cold and incremental dev, O1 and release builds of six
/// projects (Ryzen 7 PRO 8700GE, 4 threads): 150 kB saves up to 9% of the
/// CPU with no build slower; 300 kB also takes `proc-macro2` (183 kB),
/// which `syn` waits for, and builds of `syn` get 3-6% slower.
const SMALL_CRATE_SOURCE: u64 = crate::power::SMALL_CRATE_SOURCE;

/// Adaptive policy for dropping units to one front-end thread.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AdaptiveThreads {
    /// Crates with fewer than `limit` bytes of `.rs` source get one thread
    /// (except optimized non-test, non-standalone final artifacts).
    MinBytes(u64),
    /// As MinBytes, with one thread for non-primary libraries and macros
    /// that have no externs or build without release optimization.
    EarlyDeps(u64),
    /// On 1-4 core hosts building a large workspace (`Cargo.lock` >= 40
    /// packages), Cargo already saturates all cores across concurrent
    /// transitive dependencies: give one thread to non-primary dependencies,
    /// proc-macros, tests, and standalone targets, keeping parallel threads
    /// for non-test, non-standalone primary packages and final artifacts that
    /// are optimized or have at least `limit` bytes.
    FinalOnly(u64),
}

fn parse_adaptive_threads(val: Option<&str>) -> Option<AdaptiveThreads> {
    let val = val?.trim();
    if val.is_empty() || val == "0" {
        return None;
    }
    let (policy, bytes): (fn(u64) -> AdaptiveThreads, _) = if let Some(rest) = val.strip_prefix("final:") {
        (AdaptiveThreads::FinalOnly, rest.trim())
    } else if let Some(rest) = val.strip_prefix("early:") {
        (AdaptiveThreads::EarlyDeps, rest.trim())
    } else {
        (AdaptiveThreads::MinBytes, val)
    };
    match bytes.parse::<u64>() {
        Ok(0) => None,
        Ok(1) | Err(_) => Some(policy(SMALL_CRATE_SOURCE)),
        Ok(n) => Some(policy(n)),
    }
}

/// True when `root` is a single-file target inside a multi-target Cargo
/// directory (`examples/<name>.rs`, `tests/<name>.rs`, `benches/<name>.rs`,
/// or `src/bin/<name>.rs`) where sibling `.rs` files belong to unrelated
/// targets rather than this crate.
fn is_standalone_sibling_target(root: &Path) -> bool {
    if !root.extension().is_some_and(|e| e == "rs") {
        return false;
    }
    let Some(stem) = root.file_stem().and_then(|s| s.to_str()) else {
        return false;
    };
    if matches!(stem, "lib" | "main" | "mod") {
        return false;
    }
    let Some(parent) = root.parent() else {
        return false;
    };
    match parent.file_name().and_then(|n| n.to_str()) {
        Some("examples" | "tests" | "benches") => true,
        Some("bin") => parent.parent().and_then(Path::file_name).and_then(|n| n.to_str()) == Some("src"),
        _ => false,
    }
}

/// Does the unit get one front-end thread whatever the build's number?
///
/// rustc's parallel frontend costs CPU on every unit it is on (about 10%
/// more with no second thread to run, half as much again with them), and
/// only pays on a crate large enough to keep the threads busy. These units
/// get one thread:
///
/// * build scripts, a few hundred lines that are mostly linked;
/// * crates with less than `small_crate_limit` of source (150 kB; for
///   non-test, non-standalone, non-proc-macro primary packages, each
///   `#[derive(...)]` attribute adds [`DERIVE_ATTR_EXPANSION_BYTES`] to account
///   for macro expansion), unless the unit is an optimized non-test,
///   non-standalone final artifact (such as a `--release` `src/main.rs` binary
///   or `cdylib`, which runs alone at the end of a build or during an
///   incremental rebuild and may expand proc-macros like `serde_derive` into
///   thousands of lines of code);
/// * under [`AdaptiveThreads::EarlyDeps`], dependency leaves and libraries
///   built without release optimization, including the usual proc-macros;
/// * under [`AdaptiveThreads::FinalOnly`] (1-4 core hosts with 40+ packages in
///   `Cargo.lock`), transitive dependencies, proc-macros, tests, and
///   standalone targets also get one thread, while non-test, non-standalone
///   primary packages (`CARGO_PRIMARY_PACKAGE`) and final artifacts keep
///   parallel threads when they meet the size or optimization criteria.
///
/// Standalone files in `examples/`, `tests/`, `benches/`, and `src/bin/` only
/// count their own file, matching `<stem>/` module directory, and `common`
/// helper instead of summing every unrelated sibling target in that directory.
///
/// Every other unit keeps the build's threads. The answer depends on the
/// unit's flags and sources, the rustc host, build profile, effective core
/// budget, and lockfile package count. Transient load must never affect it
/// because the thread count is part of the unit's store key and affects output.
fn one_frontend_thread(
    inv: &Invocation,
    has_cargo_bin_name: bool,
    is_primary_package: bool,
    policy: AdaptiveThreads,
) -> bool {
    if inv.is_build_script(has_cargo_bin_name) {
        return true;
    }
    let Some(root) = inv.hashed.iter().find_map(|&(flag, value)| (flag == "input").then_some(value)) else {
        return false;
    };
    let root_path = Path::new(root);
    let standalone = is_standalone_sibling_target(root_path);
    let single_final = !inv.is_test && !standalone && inv.links_final_artifact();
    if single_final && inv.is_optimized() {
        return false;
    }
    match policy {
        AdaptiveThreads::FinalOnly(limit) => {
            let primary_or_final =
                !inv.is_test && !standalone && !inv.is_proc_macro() && (single_final || is_primary_package);
            if !primary_or_final {
                return true;
            }
            root_path
                .parent()
                .is_some_and(|dir| !dir.as_os_str().is_empty() && small_source_inner(dir, limit, is_primary_package))
        }
        AdaptiveThreads::EarlyDeps(_) if !is_primary_package && inv.can_be_extern()
            && inv.emit.contains(&"link") && (inv.externs.is_empty() || !inv.is_optimized()) => true,
        AdaptiveThreads::MinBytes(limit) | AdaptiveThreads::EarlyDeps(limit) => {
            if standalone {
                return small_standalone_target(root_path, limit);
            }
            let count_derives = is_primary_package && !inv.is_test && !inv.is_proc_macro();
            // `lib.rs` at the top of a package would count the whole package.
            root_path
                .parent()
                .is_some_and(|dir| !dir.as_os_str().is_empty() && small_source_inner(dir, limit, count_derives))
        }
    }
}

/// Estimated expanded-source bytes per `#[derive(...)]` attribute in a primary
/// package whose raw `.rs` source is below `limit`. Proc-macro derives such as
/// `Serialize`/`Deserialize` expand into hundreds of lines of generated Rust
/// per item, so a 40-50 kB workspace crate with dozens of derives produces
/// megabytes of compiled IR and benefits from parallel frontend threads.
const DERIVE_ATTR_EXPANSION_BYTES: u64 = 4_096;

/// Counts `#[derive(...)]` and `#[cfg_attr(..., derive(...))]` attributes in
/// a Rust source file.
fn count_derive_attrs(bytes: &[u8]) -> u64 {
    let mut count = 0u64;
    for pos in memchr::memchr_iter(b'#', bytes) {
        let rest = &bytes[pos + 1..];
        let rest = rest.strip_prefix(b"!").unwrap_or(rest);
        if let Some(after_bracket) = rest.strip_prefix(b"[") {
            let trimmed = after_bracket
                .iter()
                .position(|&b| !b.is_ascii_whitespace())
                .map_or(&[][..], |i| &after_bracket[i..]);
            if trimmed.starts_with(b"derive(")
                || trimmed.starts_with(b"derive ")
                || (trimmed.starts_with(b"cfg_attr(") && trimmed.windows(7).take(64).any(|w| w == b"derive("))
            {
                count += 1;
            }
        }
    }
    count
}

/// Recursive `.rs` byte counter shared by [`small_source_inner`] and
/// [`small_standalone_target`]. When `files` is `Some`, records each `.rs`
/// file path so the caller can estimate macro expansion weight if raw bytes
/// stay below `limit`.
fn walk_small_source(dir: &Path, left: &mut u64, entries: &mut u32, mut files: Option<&mut Vec<PathBuf>>) -> Option<()> {
    for entry in fs::read_dir(dir).ok()? {
        let entry = entry.ok()?;
        *entries = entries.checked_sub(1)?;
        let kind = entry.file_type().ok()?;
        let path = entry.path();
        if kind.is_dir() {
            walk_small_source(&path, left, entries, files.as_deref_mut())?;
        } else if kind.is_file() && path.extension().is_some_and(|e| e == "rs") {
            *left = left.checked_sub(entry.metadata().ok()?.len()).filter(|&left| left > 0)?;
            if let Some(list) = files.as_deref_mut() {
                list.push(path);
            }
        }
    }
    Some(())
}

/// Do the `.rs` files belonging to standalone target `root` (`<root>`,
/// `<parent>/<stem>/`, and optional `<parent>/common[.rs]`) hold fewer than
/// `limit` bytes?
fn small_standalone_target(root: &Path, limit: u64) -> bool {
    let Ok(md) = fs::metadata(root) else {
        return false;
    };
    let Some(mut left) = limit.checked_sub(md.len()).filter(|&left| left > 0) else {
        return false;
    };
    let Some(parent) = root.parent() else {
        return false;
    };
    let mut entries = 2_000u32;
    if let Some(stem) = root.file_stem() {
        let subdir = parent.join(stem);
        if subdir.is_dir() && walk_small_source(&subdir, &mut left, &mut entries, None).is_none() {
            return false;
        }
    }
    let is_common_stem = root.file_stem().and_then(|s| s.to_str()) == Some("common");
    if !is_common_stem {
        let common_dir = parent.join("common");
        if common_dir.is_dir() && walk_small_source(&common_dir, &mut left, &mut entries, None).is_none() {
            return false;
        }
        let common_file = parent.join("common.rs");
        if let Ok(cmd) = fs::metadata(&common_file)
            && cmd.is_file()
            && left.checked_sub(cmd.len()).filter(|&l| l > 0).is_none()
        {
            return false;
        }
    }
    true
}

/// Do the `.rs` files in `dir` and under it hold fewer than `limit` bytes (plus
/// estimated derive expansion weight when `count_derives` is true)?
/// No if it cannot tell: a directory it cannot read, or more entries than a
/// crate's sources have (a target directory, say), so that a large crate is
/// never taken for a small one.
fn small_source_inner(dir: &Path, limit: u64, count_derives: bool) -> bool {
    let (mut left, mut entries) = (limit, 2_000);
    if !count_derives {
        return walk_small_source(dir, &mut left, &mut entries, None).is_some();
    }
    let mut files = Vec::new();
    if walk_small_source(dir, &mut left, &mut entries, Some(&mut files)).is_none() {
        return false;
    }
    for path in files {
        let Ok(bytes) = fs::read(&path) else {
            return false;
        };
        let extra = count_derive_attrs(&bytes).saturating_mul(DERIVE_ATTR_EXPANSION_BYTES);
        match left.checked_sub(extra).filter(|&rem| rem > 0) {
            Some(rem) => left = rem,
            None => return false,
        }
    }
    true
}

/// The `-Zthreads` to add for the front-end's `threads`, given the unit's own
/// arguments. rustc refuses `-Zthreads` next to `--jobs-frontend` (the user's
/// choice then stands) and above `--jobs` / `-j` (it is lowered to that).
/// The user's own `-Zthreads` stands too: rustc takes the last one.
fn frontend_threads_arg(threads: &str, args: &[String]) -> Option<String> {
    if names_threads(args) {
        return None;
    }
    let mut limit = None;
    let mut iter = args.iter();
    while let Some(arg) = iter.next() {
        let jobs = match arg.as_str() {
            "--jobs-frontend" => return None,
            a if a.starts_with("--jobs-frontend=") => return None,
            "--jobs" | "-j" => iter.next().map(String::as_str),
            a => a.strip_prefix("--jobs=").or_else(|| a.strip_prefix("-j")),
        };
        if let Some(jobs) = jobs {
            // A value rustc reads otherwise (not a number of threads) is left to it.
            limit = Some(jobs.parse::<usize>().ok()?);
        }
    }
    let threads = match (threads.parse::<usize>(), limit) {
        (Ok(n), Some(limit)) => n.min(limit),
        _ if limit.is_some() => return None,
        _ => return Some(format!("-Zthreads={threads}")),
    };
    (threads > 1).then(|| format!("-Zthreads={threads}"))
}

fn single_flight_enabled() -> bool {
    std::env::var("FORGE_SINGLE_FLIGHT").ok().as_deref() != Some("0")
}

/// Computes the cross-worktree single-flight lock key for a compilation unit.
///
/// For workspace crates, hashes the root source file's bytes (if readable and
/// `<= 4 MiB`) together with `k1` (`blake3("sf-v1\0" || k1 || root_src_bytes)`):
/// identical cold worktrees share one key, while worktrees with divergent edits
/// to `src/lib.rs` / `src/main.rs` get distinct keys and compile concurrently.
fn single_flight_key(k1: &str, inv: &Invocation, paths: &Paths) -> String {
    const MAX_ROOT_SRC_BYTES: u64 = 4 << 20;
    if paths.workspace.is_some()
        && let Some(input) = inv.hashed.iter().find_map(|&(flag, value)| (flag == "input").then_some(value))
        && let Some(bytes) = read_small_source(Path::new(input), MAX_ROOT_SRC_BYTES)
    {
        let mut hasher = blake3::Hasher::new();
        hasher.update(b"sf-v1\0");
        hasher.update(k1.as_bytes());
        hasher.update(&bytes);
        return hasher.finalize().to_hex().to_string();
    }
    k1.to_owned()
}

fn read_small_source(path: &Path, max_bytes: u64) -> Option<Vec<u8>> {
    let file = fs::File::open(path).ok()?;
    let md = file.metadata().ok()?;
    if !md.is_file() || md.len() > max_bytes {
        return None;
    }
    let mut buf = Vec::with_capacity(md.len() as usize);
    file.take(max_bytes + 1).read_to_end(&mut buf).ok()?;
    (buf.len() as u64 <= max_bytes).then_some(buf)
}

/// Tracked-but-not-in-crate-hash lint flag carrying the first 16 ASCII
/// alphanumeric chars of the unit's Forge config id. Drops stale rustc
/// incremental sessions when `FORGE_*` knobs or an in-place rebuilt plugin
/// change without altering SVH, compiled outputs, or K1 store keys.
fn forge_config_lint_flag(
    ctx: &Ctx,
    inv: &Invocation,
    uses_forge: bool,
    clippy: bool,
    env_var: impl FnOnce(&str) -> Option<String>,
) -> Option<String> {
    if !uses_forge || clippy {
        return None;
    }
    let id = env_var(inv.config_scope(ctx).env())?;
    let id = id.get(..16).filter(|id| id.bytes().all(|b| b.is_ascii_alphanumeric()))?;
    Some(format!("-Aclippy::forge_config_{id}"))
}

/// Compiles the unit, or takes it from the store. `marker`: Forge compiles
/// it, and this is where to note that it cannot.
#[allow(clippy::too_many_arguments)]
fn run_unit(
    ctx: &Ctx,
    inv: &Invocation,
    compiler: &[String],
    rargs: &[String],
    expanded: &[String],
    marker: Option<&Path>,
    is_response_file: bool,
    cargo_incr_dir: Option<&Path>,
    warm_cargo_incr: bool,
) -> UnitResult {
    let uses_forge = marker.is_some();
    let initial_backend = if uses_forge { UnitBackend::Forge } else { UnitBackend::Llvm };
    let inline_retry = retries_inline(ctx, inv, uses_forge);
    let env = if ctx.no_store { BTreeMap::new() } else { key_env(std::env::vars_os()) };
    let mut extra = Vec::new();
    // This stays in K1. rustc calls the option UNTRACKED (its own
    // incremental state survives a change), but the outputs are equivalent,
    // not identical: of the 83 artifacts of a release build of forge-tool,
    // 64 differ between one thread and four, with Forge and with LLVM (two
    // builds with the same number are identical). An id of the store stands
    // for bytes, so a stored unit is only given to builds that asked for
    // the same front-end. Cargo's fingerprint does not have the option
    // (`front::compilation_config`): what a target directory holds stays
    // valid when the mode changes. Which units get one thread
    // ([`one_frontend_thread`]) depends only on the unit, never on the
    // machine's load, so that a unit keeps its key from build to build.
    let codegen = inv.emit.iter().any(|e| !matches!(*e, "dep-info" | "metadata"));
    let clippy = is_clippy_driver(&compiler[0]);
    let base_threads = if uses_forge || !codegen { &ctx.threads } else { &ctx.llvm_threads };
    let threads = if !ctx.can_use_frontend_threads(uses_forge)
        || (!clippy
            && base_threads.is_some()
            && ctx.adaptive_threads.is_some_and(|policy| {
                one_frontend_thread(
                    inv,
                    std::env::var_os("CARGO_BIN_NAME").is_some(),
                    std::env::var_os("CARGO_PRIMARY_PACKAGE").is_some(),
                    policy,
                )
            }))
    {
        &None
    } else {
        base_threads
    };
    // Clippy is not tested with the parallel frontend.
    if let Some(n) = threads.as_deref().filter(|_| !clippy).and_then(|n| frontend_threads_arg(n, expanded)) {
        extra.push(n);
    }
    let cwd_path = std::env::current_dir().unwrap_or_default();
    let target_dir = find_target_dir(inv.out_dir).map(|p| p.to_string_lossy().into_owned());
    let manifest_dir = env.get("CARGO_MANIFEST_DIR").map(String::as_str);
    let filter_ws = |ws: Workspace| {
        target_dir.as_ref().is_some_and(|t| !ws.spellings().any(|(root, _)| Path::new(root).starts_with(t)))
    };
    // Clippy's keys name the checkout, and its lints look at the real paths.
    let workspace = if ctx.no_store || clippy {
        None
    } else {
        Workspace::of(ctx, inv, &cwd_path, manifest_dir).filter(|ws| filter_ws(ws.clone()))
    };
    let incr_max_size = store::resolve_incr_max_size(&store::forge_home());
    let (incr_enabled, portable) =
        resolve_incremental_warming(uses_forge, incr_max_size, |name| std::env::var_os(name));
    let warm_workspace = if warm_cargo_incr && incr_enabled && !ctx.no_store && !clippy && workspace.is_none() {
        Workspace::of_relocatable(ctx, inv, &cwd_path, manifest_dir).filter(|ws| filter_ws(ws.clone()))
    } else {
        None
    };
    let cwd = cwd_path.to_string_lossy().into_owned();
    // Generated sources are included by absolute path. Remapping the build
    // script's OUT_DIR keeps that path out of the outputs of dependencies,
    // so they can be shared. The same for a member of a workspace that is
    // shared between checkouts, wherever its target directory is (the key
    // does not say); any other member keeps real paths, and is simply not
    // shared if the path leaks.
    let build_out = env.get("OUT_DIR").map(|real| (real.clone(), format!("/forge-out-dir/{}", inv.crate_name)));
    let can_warm = incr_enabled
        && !clippy
        && !inv.is_check()
        && inv.input_is_relative()
        && !inv.deferred_library(uses_forge)
        && !inv.has_explicit_lto()
        && ctx.can_use_remap_cwd_prefix(uses_forge);
    let cold_session = can_warm && !warm_cargo_incr && cargo_incr_dir.is_some() && workspace.is_some();
    let warm_session = can_warm && warm_workspace.is_some();
    // CodeView names each object file by its full path (`S_OBJNAME`), and
    // rustc writes it to the unit's output directory, in the target
    // directory: on MSVC that alone kept the units of a build with debug
    // info out of the store. Name the objects as if from a fixed directory.
    // (rustc applies the last mapping that matches: an `OUT_DIR` below
    // the output directory keeps its own, given after this one.)
    let before_remaps = extra.len();
    if !ctx.no_store {
        let mappings = checkout_remaps(inv, build_out.as_ref(), workspace.is_some() || warm_session, env.contains_key("CARGO_PRIMARY_PACKAGE"));
        extra.extend(mappings.into_iter().flatten());
    }
    // Portable `v2/incr-packs/` stay Unix-only until Windows GNU is covered by CI.
    let candidate_cwd_remap = if !cfg!(unix) || !portable || extra.len() != before_remaps {
        None
    } else if cold_session {
        workspace.as_ref().and_then(|ws| ws.remap_cwd_arg(&cwd_path))
    } else if warm_session {
        warm_workspace.as_ref().and_then(|ws| ws.remap_cwd_arg(&cwd_path))
    } else {
        None
    };
    let out_dir = inv.out_dir.to_string_lossy().into_owned();
    let rewritten_args;
    let mut rel_out_str: Option<String> = None;
    let mut cwd_remap_arg: Option<(String, bool)> = None;
    // Only enable portable incremental (and `-Zremap-cwd-prefix`) when `--out-dir`
    // is workspace-relative (`rel_out_str.is_some()`); skip when `CARGO_TARGET_DIR`
    // lies outside the workspace. A cold miss there still warms this
    // checkout's own session (`IncrementalPlan::fresh_on_miss`), which is
    // never stored.
    let rargs = if let Some(cwd_flag) = candidate_cwd_remap
        && !is_response_file
        && let Some(rel) = relative_out_dir(&cwd_path, inv.out_dir)
        && let Some(new_args) = rewrite_out_dir_arg(rargs, &rel)
    {
        rel_out_str = Some(rel);
        cwd_remap_arg = Some(cwd_flag);
        rewritten_args = new_args;
        &rewritten_args[..]
    } else {
        rargs
    };
    let use_cwd_remap = cwd_remap_arg.is_some() && rel_out_str.is_some();
    // The standard library of `-Zbuild-std` names its sources where the
    // toolchain is installed (in panic locations, `file!()`): the prebuilt
    // one says `/rustc/<commit>/library`. Say the same, so that no home
    // directory is written into the program and the store shares the
    // crates between users.
    if is_sysroot_crate(expanded)
        && let Some(src) = rust_src_root(expanded)
        && let Some(commit) = std::env::var("__FORGE_RUSTC_COMMIT").ok().filter(|c| !c.is_empty())
    {
        extra.push(format!("--remap-path-prefix={src}=/rustc/{commit}"));
    }
    // A dylib records its own path as its install name. rustc loads a
    // proc-macro by path and nothing links against it, so give it a fixed
    // name: the same proc-macro is then byte-identical in every project.
    if inv.crate_types.contains(&"proc-macro") && cfg!(target_os = "macos") && !ctx.no_store {
        extra.push(format!("-Clink-arg=-Wl,-install_name,@rpath/lib{}.dylib", inv.output_stem()));
    }
    // The standard library (`-Zbuild-std`; cargo marks its crates) at -O2
    // when Forge compiles it: what stays in its objects is mostly cold
    // (the backtrace symbolizer), and Forge's -O3 inlining makes that 7%
    // more text for the whole binary and 1.5% more cycles than its -O2
    // (synbench and realworld). Generic code is compiled by its users.
    let sysroot = uses_forge && is_sysroot_crate(expanded);
    if sysroot
        && inv.hashed.iter().any(|(flag, val)| {
            matches!(*flag, "-C" | "--codegen")
                && val.split_once('=').is_some_and(|(k, v)| same_flag_name(k, "opt-level") && v == "3")
        })
    {
        extra.push("-Copt-level=2".to_string());
    }
    default_cross_linker(ctx, inv, &mut extra);
    let mut hashed_extra = extra.clone();
    // rustc reuses a CGU's object while its queries stay green. The `FORGE_*`
    // settings the plugin reads (FORGE_OPT, FORGE_NO_UNWIND, ...) and a plugin
    // rebuilt in place are not among them: cargo reruns the unit when the
    // config id changes, and rustc would still link objects compiled under the
    // old one. `-A` for a lint of a tool that is not running is never checked,
    // and lint options are tracked for incremental reuse but left out of the
    // crate hash: a new id drops the session, the same id keeps it, and no
    // output or SVH changes. Every Forge unit gets it, incremental or not, so a
    // session made by a cold build (or taken from `incr-packs`) matches the warm
    // builds that reuse it.
    if let Some(flag) = forge_config_lint_flag(ctx, inv, uses_forge, clippy, |k| std::env::var(k).ok()) {
        extra.push(flag);
    }
    let mut linker_fallback_spec: Option<LinkerFallbackSpec> = None;
    if let Some(sel) = select_host_linker(ctx, inv, compiler.last().map(String::as_str)) {
        // Key the linker choice so `wild`, `mold`, `rust-lld`, `system`, and
        // Windows `lld-link` link units never collide in the store.
        extra.extend(sel.flags);
        hashed_extra.push(sel.tag);
        linker_fallback_spec = sel.fallback;
    }
    // Apple's linker embeds the path of every input object in the final binary
    // as an N_OSO stab (the Mach-O debug map `lldb` and `dsymutil` read).
    // Relative N_OSO paths resolve against CWD (the workspace root), so
    // cacheable in-workspace links strip the workspace root (leaving
    // `target/debug/deps/...`), external `CARGO_TARGET_DIR` links strip
    // `target_dir/`, and uncacheable/warm-incremental links omit `-oso_prefix`
    // so they keep valid absolute paths debuggable from any CWD.
    if let Some((oso_flag, oso_key_tag)) = macos_oso_prefix(
        inv,
        ctx.no_store,
        target_dir.as_deref(),
        workspace.as_ref(),
        &cwd_path,
        rel_out_str.as_deref(),
    ) {
        extra.push(oso_flag);
        if let Some(tag) = oso_key_tag {
            hashed_extra.push(tag);
        }
    }
    let mut unmap_workspace = None;
    if let Some((cwd_flag, uses_rel)) = cwd_remap_arg {
        if let Some(ws) = &workspace {
            hashed_extra.push(if uses_rel { "forge:relocated-workspace=." } else { "forge:relocated-workspace" }.to_string());
            if !uses_rel {
                unmap_workspace = Some(ws.spelled.clone());
            }
        } else if let Some(ws) = &warm_workspace
            && !uses_rel
        {
            unmap_workspace = Some(ws.spelled.clone());
        }
        extra.push(cwd_flag);
    } else if let Some(ws) = &workspace {
        // How the root is spelled is not part of the key. Before the other
        // mapping: rustc uses the last one that fits, and OUT_DIR's is
        // narrower.
        let uses_rel = ws.cwd_is_root(&cwd_path);
        hashed_extra.push(if uses_rel { "forge:relocated-workspace=." } else { "forge:relocated-workspace" }.to_string());
        if !uses_rel {
            unmap_workspace = Some(ws.spelled.clone());
        }
        extra.splice(0..0, ws.remap_args(&cwd_path));
    } else if warm_session && let Some(ws) = &warm_workspace {
        // A warm edit using a checkout-local session. Its
        // session comes from a cold miss (`IncrementalPlan::fresh_on_miss`)
        // that had the mapping above, and rustc throws a session away when
        // the mapping differs (it is in `dep_tracking_hash()`). Not in the
        // key: like any warm edit, the unit is not stored.
        if !ws.cwd_is_root(&cwd_path) {
            unmap_workspace = Some(ws.spelled.clone());
        }
        extra.splice(0..0, ws.remap_args(&cwd_path));
    }
    if uses_forge {
        extra.push(format!("-Zcodegen-backend={}", ctx.backend.as_deref().unwrap()));
    }
    // What the plugin is told is part of the unit's key.
    // SAFETY: the wrapper has one thread.
    // (Not the standard library of `-Zbuild-std`: not tested.)
    if inv.deferred_library(uses_forge) && !sysroot {
        hashed_extra.push("forge:deferred-native-code".to_string());
        unsafe { std::env::set_var("__FORGE_LAZY_LIB", "1") };
    } else {
        unsafe { std::env::remove_var("__FORGE_LAZY_LIB") };
    }
    let sdkroot = link_step(ctx, inv, expanded, &mut extra);
    let sdkroot = sdkroot.as_deref();
    let bootstrap = uses_forge && ctx.rustc_bootstrap;
    let cache_dir = store::forge_home().join("cache");
    if ctx.no_store {
        unlink_readonly_or_shared_outputs(inv.out_dir, &inv.output_stem());
        let linker_fallback = linker_fallback_spec.and_then(|spec| {
            let marker_path = linker_fallback_marker_path(&cache_dir, "", ctx, inv, &spec.primary_tag);
            apply_linker_fallback_if_cached(spec, marker_path, &mut extra, None)
        });
        let job = inv.job_profile();
        // Nothing of Forge's is in this rustc: its failures are its own.
        if marker.is_none() && !ctx.host_macros && linker_fallback.is_none() {
            return UnitResult { code: exec_plain_with_job(compiler, rargs, &extra, sdkroot, bootstrap, Some(job)), backend: initial_backend };
        }
        let started = SystemTime::now();
        let mut forward = Forward { hold_failure: inline_retry || linker_fallback.is_some(), ..Forward::default() };
        let mut run = run_rustc(compiler, rargs, &extra, sdkroot, bootstrap, None, Some(job.clone()), None, &mut forward, |_| {}, |_| {});
        if let Ok((exit, stderr, _)) = &run
            && crash_to_confirm(ctx, inv, *exit, stderr, started)
        {
            let first = *exit;
            run = run_rustc(compiler, rargs, &extra, sdkroot, bootstrap, None, Some(job.clone()), None, &mut forward, |_| {}, |_| {});
            if run.as_ref().is_ok_and(|r| r.0.code == Some(0)) {
                session_log(ctx, "hostretry", inv, 0, 0, &how_it_died(first));
            }
        }
        return match run {
            Ok((Exit { code: Some(0), .. }, stderr, _)) => {
                release_held(&stderr, forward.held.as_ref());
                UnitResult { code: 0, backend: initial_backend }
            }
            Ok((exit, stderr, _)) => {
                let rerun = Rerun { compiler, args: rargs, extra: &extra, sdkroot, bootstrap, paths: None, job: Some(job), rel_out_dir: None };
                if let Some(fb) = &linker_fallback
                    && is_linker_failure(&stderr)
                    && backend_failure_reason(exit.code, &stderr).is_none()
                    && !host_may_be_to_blame(ctx, inv, exit, &stderr, started)
                {
                    let all_told = Held { from: stderr.len(), passed: Vec::new() };
                    let held_back = forward.held.as_ref().unwrap_or(&all_told);
                    match retry_with_linker_fallback(ctx, inv, &rerun, fb, &stderr, held_back) {
                        Retry::Compiled => return UnitResult { code: 0, backend: initial_backend },
                        Retry::Failed => return UnitResult { code: exit.code.unwrap_or(1), backend: initial_backend },
                        Retry::NotRun => {}
                    }
                }
                let retry = inline_retry.then_some(&rerun);
                if after_failure(ctx, inv, marker, exit, &stderr, forward.held.as_ref(), started, retry) {
                    UnitResult { code: 0, backend: UnitBackend::Llvm }
                } else {
                    UnitResult { code: exit.code.unwrap_or(1), backend: initial_backend }
                }
            }
            Err(_) => UnitResult { code: exec_plain_with_job(compiler, rargs, &extra, sdkroot, bootstrap, Some(job)), backend: initial_backend },
        };
    }

    reset_hash_counts();
    let mut why_not = inv.uncacheable.or_else(|| inv.link_cache_blocker(std::env::var_os("LIB").as_deref()));
    let warm_incr_fast = why_not == Some("incremental") && !ctx.cold;
    if !warm_incr_fast && inv.loads_impure_macro().is_impure() {
        why_not = why_not.or(Some("loads impure proc-macro"));
    }
    if target_dir.is_none() {
        why_not = why_not.or(Some("no target directory"));
    }
    let paths = Paths {
        target_dir: target_dir.unwrap_or_else(|| out_dir.clone()),
        out_dir: out_dir.clone(),
        build_out,
        workspace,
        unmap_workspace,
    };
    if !template_safe_path(&paths.target_dir) || !template_safe_path(&paths.out_dir) || paths.build_out.as_ref().is_some_and(|b| !template_safe_path(&b.0)) {
        why_not = why_not.or(Some("special characters in the target path"));
    }
    let skip_store_work = (why_not.is_some() && !inv.can_be_extern()) || warm_incr_fast;
    let mut resolved = None;
    let (mut k1, mut complete, mut build_script) = if skip_store_work {
        (String::new(), false, None)
    } else {
        if clippy {
            // Run the file the key describes.
            let driver = resolve_program(&compiler[0], Path::new(&cwd), std::env::var_os("PATH"));
            if let Some(path) = driver.as_ref().and_then(|path| path.to_str()) {
                resolved = Some([&[path.to_owned()], &compiler[1..]].concat());
            }
            match clippy_key(driver.as_deref().filter(|_| resolved.is_some()), inv, Path::new(&cwd), |name| std::env::var_os(name)) {
                Ok(digest) => hashed_extra.push(format!("clippy:{digest}")),
                Err(reason) => why_not = why_not.or(Some(reason)),
            }
        }
        let (k1, complete, missing_inputs, build_script) = level1_key(ctx, inv, &cwd, &paths, &env, &hashed_extra, uses_forge);
        why_not = why_not.or(missing_inputs);
        if inv.is_link() && !complete {
            why_not = why_not.or(Some("a dependency was not built by forge"));
        }
        (k1, complete, build_script)
    };
    let linker_fallback = linker_fallback_spec.and_then(|spec| {
        let marker_path = linker_fallback_marker_path(&cache_dir, &k1, ctx, inv, &spec.primary_tag);
        let kept = apply_linker_fallback_if_cached(spec, marker_path, &mut extra, Some(&mut hashed_extra));
        if kept.is_none() && !skip_store_work {
            let (new_k1, new_complete, _, new_bs) = level1_key(ctx, inv, &cwd, &paths, &env, &hashed_extra, uses_forge);
            k1 = new_k1;
            complete = new_complete;
            build_script = new_bs;
        }
        kept
    });
    let extern_hashes = take_extern_hash_count();
    let store = Store::new(&ctx.store_root);
    // The backend keys whole-program objects and local library outputs on
    // their IR. Rustc still generates metadata specific to each checkout.
    let local_library = inv.crate_types.iter().any(|ty| matches!(*ty, "lib" | "rlib"))
        && inv.hashed.iter().any(|&(flag, value)| flag == "input" && Path::new(value).is_relative());
    if uses_forge && (inv.is_link() || local_library) {
        let mut h = Hasher::derive_key("forge store v2 lto cache");
        h.field(&ctx.rustc_id);
        h.field(&ctx.backend_id);
        // SAFETY: the wrapper has one thread.
        unsafe {
            std::env::set_var("__FORGE_LTO_CACHE", store.lto_dir());
            std::env::set_var("__FORGE_LTO_CACHE_ID", h.hex());
            // The plugin turns its cache off when it sees a `FORGE_*`
            // variable it does not know. The front-end's own settings are
            // not in the key (`tracks_env`), so rustc need not see them.
            for name in FRONT_END_ONLY_ENV {
                std::env::remove_var(name);
            }
        }
    }
    let incr = IncrementalPlan::new(
        cargo_incr_dir,
        cold_session,
        warm_session,
        use_cwd_remap,
        incr_max_size,
        rel_out_str.as_deref().map(|rel| (rel, out_dir.as_str())),
    );
    // Only with `--explain-misses`: without it, no unit hashes its key again
    // or writes a key record.
    let key_parts = ctx.explain.then(|| KeyParts { cwd: &cwd, env: &env, extra: &hashed_extra, key_known: AtomicBool::new(false) });
    let unit = Unit { llvm_only_marker: marker, uses_forge, inline_retry, ctx, inv, paths: &paths, store: &store, k1, complete, build_script, sdkroot, clippy, incr, key_parts };
    let check_static_link = needs_static_native_link_check(inv, &paths);
    let mut hashes = HashMap::new();
    let compiler_cmd = resolved.as_deref().unwrap_or(compiler);
    if why_not.is_none() {
        let try_restore = |hashes: &mut HashMap<String, Option<HashedInput>>| -> bool {
            let mut try_key = |key: &str| -> bool {
                for (path, m) in store.manifests(key) {
                    if let Some(parts) = &unit.key_parts {
                        parts.key_known.store(true, Ordering::Relaxed);
                    }
                    if inputs_match(
                        &m,
                        &paths,
                        clippy,
                        check_static_link,
                        |k| (!crate::s3::is_s3_env(k)).then(|| std::env::var(k).ok()).flatten(),
                        hashes,
                    ) {
                        match unit.restore(key, &path, &m) {
                            Ok(false) => return false,
                            Ok(true) => {
                                unit.record_hit(key, &path);
                                return true;
                            }
                            // An unsupported destination path or a file locked by
                            // another process does not invalidate a shared entry.
                            Err(e) if e.kind() == io::ErrorKind::NotFound => drop(fs::remove_file(&path)),
                            Err(_) => {}
                        }
                    }
                }
                false
            };
            if try_key(&unit.k1) {
                return true;
            }
            let rkey = rendered_key(&unit.k1, inv);
            try_key(&rkey)
        };
        // Fast path: check local L1 store first with zero lock or network overhead.
        if try_restore(&mut hashes) {
            log_hash_stats(ctx, inv, 0, extern_hashes);
            return UnitResult { code: 0, backend: initial_backend };
        }
        // Cross-worktree single-flight deduplication: acquired BEFORE any
        // scheduler slot so waiting worktrees never hold CPU or memory slots.
        if single_flight_enabled() {
            let sf_key = single_flight_key(&unit.k1, inv, &paths);
            for attempt in 0..2 {
                match store.try_inflight_lock(&sf_key) {
                    Ok(store::InflightLock::Leader(guard)) => {
                        // Re-check local L1 once after acquiring exclusive lock in
                        // case a previous leader finished right before us.
                        if try_restore(&mut hashes) {
                            guard.finish(store::InflightOutcome::Shared);
                            log_hash_stats(ctx, inv, 0, extern_hashes);
                            return UnitResult { code: 0, backend: initial_backend };
                        }
                        // Query L2 S3 remote cache (populates L1 atomically on hit).
                        if unit.try_fetch_s3(&mut hashes, check_static_link) {
                            guard.finish(store::InflightOutcome::Shared);
                            log_hash_stats(ctx, inv, 0, extern_hashes);
                            return UnitResult { code: 0, backend: initial_backend };
                        }
                        let (res, outcome) = unit.compile_with_outcome(compiler_cmd, rargs, &extra, why_not, &hashes, linker_fallback.as_ref());
                        guard.finish(outcome);
                        if res.code == 0 {
                            log_hash_stats(ctx, inv, last_output_hash_count(), extern_hashes);
                        }
                        return res;
                    }
                    Ok(store::InflightLock::Waiter(waiter)) => {
                        let wait_res = match waiter.wait() {
                            Ok(res) => res,
                            Err(_) => break,
                        };
                        match wait_res {
                            store::WaitResult::Finished(outcome) => {
                                if outcome != store::InflightOutcome::Failed {
                                    hashes.clear();
                                    if try_restore(&mut hashes) {
                                        log_hash_stats(ctx, inv, 0, extern_hashes);
                                        return UnitResult { code: 0, backend: initial_backend };
                                    }
                                }
                                // Leader finished normally (`shared`, `unshareable`,
                                // or `failed`), so a miss means divergent submodule
                                // sources, unshareable output, or a compile error:
                                // compile immediately without re-electing a leader.
                                break;
                            }
                            store::WaitResult::TimedOutOrStopped => {
                                // Leader is stopped (`^Z`) or timed out: compile
                                // locally immediately without blocking again.
                                break;
                            }
                            store::WaitResult::LeaderCrashed => {
                                hashes.clear();
                                if try_restore(&mut hashes) {
                                    log_hash_stats(ctx, inv, 0, extern_hashes);
                                    return UnitResult { code: 0, backend: initial_backend };
                                }
                                // Leader exited without recording a terminal outcome
                                // (crashed/SIGKILLed). Re-elect a leader at most once.
                                if attempt == 1 {
                                    break;
                                }
                            }
                        }
                    }
                    // Unsupported filesystem (ENOLCK / EOPNOTSUPP) or lock error:
                    // degrade gracefully without single-flight.
                    Err(_) => {
                        if unit.try_fetch_s3(&mut hashes, check_static_link) {
                            log_hash_stats(ctx, inv, 0, extern_hashes);
                            return UnitResult { code: 0, backend: initial_backend };
                        }
                        break;
                    }
                }
            }
        } else if unit.try_fetch_s3(&mut hashes, check_static_link) {
            log_hash_stats(ctx, inv, 0, extern_hashes);
            return UnitResult { code: 0, backend: initial_backend };
        }
    }
    let res = unit.compile_with_outcome(compiler_cmd, rargs, &extra, why_not, &hashes, linker_fallback.as_ref()).0;
    if res.code == 0 {
        log_hash_stats(ctx, inv, last_output_hash_count(), extern_hashes);
    }
    res
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn build_scripts_and_small_crates_get_one_frontend_thread() {
        struct Guard(PathBuf);
        impl Drop for Guard {
            fn drop(&mut self) {
                let _ = fs::remove_dir_all(&self.0);
            }
        }
        let guard = Guard(std::env::temp_dir().join(format!("forge-wrapper-small-crate-test-{}", std::process::id())));
        let dir = &guard.0;
        let out_deps = dir.join("t").join("deps").to_string_lossy().into_owned();
        let out_build = dir.join("t").join("build").to_string_lossy().into_owned();
        let src = |name: &str, files: &[(&str, usize)]| {
            for (file, bytes) in files {
                let path = dir.join(name).join(file);
                fs::create_dir_all(path.parent().unwrap()).unwrap();
                fs::write(path, vec![b' '; *bytes]).unwrap();
            }
            dir.join(name).join("src").join("lib.rs").to_string_lossy().into_owned()
        };
        let unit = |root: &str, bin_name: bool| {
            let args = ["--crate-name", "c", root, "--crate-type", "lib", "--emit=dep-info,metadata,link", "--out-dir", &out_deps];
            one_frontend_thread(&Invocation::parse(args).expect("a compilation"), bin_name, false, AdaptiveThreads::MinBytes(SMALL_CRATE_SOURCE))
        };
        let small = src("small", &[("src/lib.rs", 40_000), ("src/a/b.rs", 60_000), ("README.md", 400_000), ("src/data.bin", 400_000)]);
        assert!(unit(&small, false));
        // Every `.rs` file under the root's directory counts, at any depth.
        let large = src("large", &[("src/lib.rs", 40_000), ("src/a/b/c/d.rs", 110_000)]);
        assert!(!unit(&large, false));
        let exact = src("exact", &[("src/lib.rs", SMALL_CRATE_SOURCE as usize)]);
        assert!(!unit(&exact, false));
        // FinalOnly (large workspace on 1-4 core host): transitive library
        // dependencies, proc-macros, and test harnesses drop to one thread;
        // primary non-test library packages (>= 150 kB) and large or optimized
        // non-test, non-standalone final binaries keep parallel threads.
        let med_inv = Invocation::parse([
            "--crate-name", "large", &large, "--crate-type", "lib", "--emit=dep-info,metadata,link", "--out-dir", &out_deps,
        ]).expect("a compilation");
        let final_only = AdaptiveThreads::FinalOnly(SMALL_CRATE_SOURCE);
        assert!(one_frontend_thread(&med_inv, false, false, final_only));
        assert!(!one_frontend_thread(&med_inv, false, true, final_only));
        let pm_inv = Invocation::parse([
            "--crate-name", "large", &large, "--crate-type", "proc-macro", "--emit=dep-info,link", "--out-dir", &out_deps,
        ]).expect("a compilation");
        assert!(one_frontend_thread(&pm_inv, false, true, final_only));
        let early = parse_adaptive_threads(Some("early:150000")).unwrap();
        assert_eq!(early, AdaptiveThreads::EarlyDeps(SMALL_CRATE_SOURCE));
        let dep = |extra: &[&str], primary| {
            let args = ["--crate-name", "large", &large, "--crate-type", "lib", "--emit=dep-info,metadata,link", "--out-dir", &out_deps];
            let unit = Invocation::parse(args.into_iter().chain(extra.iter().copied())).unwrap();
            one_frontend_thread(&unit, false, primary, early)
        };
        assert!(dep(&["-Copt-level=3"], false));
        assert!(dep(&["--extern", "dep=libdep.rlib"], false));
        assert!(!dep(&["-Copt-level=3", "--extern", "dep=libdep.rlib"], false));
        assert!(!dep(&["-Copt-level=3"], true));
        assert!(one_frontend_thread(&pm_inv, false, false, early));
        let large_bin = src("large_bin", &[("src/main.rs", SMALL_CRATE_SOURCE as usize)]);
        let large_bin_inv = Invocation::parse([
            "--crate-name", "large_bin", &large_bin, "--crate-type", "bin", "--emit=dep-info,link", "--out-dir", &out_deps,
        ]).expect("a compilation");
        assert!(!one_frontend_thread(&large_bin_inv, true, false, final_only));
        let large_bin_test = Invocation::parse([
            "--crate-name", "large_bin", &large_bin, "--crate-type", "bin", "--emit=dep-info,link", "--test", "--out-dir", &out_deps,
        ]).expect("a compilation");
        assert!(one_frontend_thread(&large_bin_test, true, true, final_only));
        // More entries than a crate has: it cannot tell, so no.
        let files: Vec<(String, usize)> = (0..2_001).map(|i| (format!("src/m{i}.txt"), 1)).collect();
        let many = src("many", &files.iter().map(|(f, b)| (f.as_str(), *b)).collect::<Vec<_>>());
        assert!(!unit(&many, false));
        // A root at the top of a package, or one that is not there.
        assert!(!unit("lib.rs", false));
        assert!(!unit(&dir.join("missing").join("src").join("lib.rs").to_string_lossy(), false));
        // Build scripts, whatever their size; a binary is not one.
        let build_rs = dir.join("large").join("build.rs").to_string_lossy().into_owned();
        let script = |bin_name: bool| {
            let args = ["--crate-name", "build_script_build", &build_rs, "--crate-type", "bin", "--emit=dep-info,link", "--out-dir", &out_build];
            one_frontend_thread(&Invocation::parse(args).expect("a compilation"), bin_name, false, AdaptiveThreads::MinBytes(SMALL_CRATE_SOURCE))
        };
        assert!(script(false));
        assert!(!script(true));
        // Standalone targets in `examples/`, `tests/`, `benches/`, `src/bin/`
        // ignore unrelated sibling `.rs` files in the same directory, and
        // `tests/common.rs` does not double-count `tests/common/`.
        let _ = src("multi", &[
            ("src/lib.rs", 1_000),
            ("examples/btn.rs", 2_000),
            ("examples/other1.rs", 120_000),
            ("examples/other2.rs", 120_000),
            ("examples/big_ex.rs", 10_000),
            ("examples/big_ex/sub.rs", 150_000),
            ("tests/t1.rs", 2_000),
            ("tests/common.rs", 2_000),
            ("tests/common/mod.rs", 80_000),
            ("tests/t_big1.rs", 120_000),
            ("tests/t_big2.rs", 120_000),
            ("benches/b1.rs", 2_000),
            ("benches/b_big.rs", 200_000),
            ("src/bin/tool.rs", 2_000),
            ("src/bin/other_tool.rs", 200_000),
        ]);
        let ex_btn = dir.join("multi/examples/btn.rs").to_string_lossy().into_owned();
        let ex_big = dir.join("multi/examples/big_ex.rs").to_string_lossy().into_owned();
        let test_t1 = dir.join("multi/tests/t1.rs").to_string_lossy().into_owned();
        let test_common = dir.join("multi/tests/common.rs").to_string_lossy().into_owned();
        let bench_b1 = dir.join("multi/benches/b1.rs").to_string_lossy().into_owned();
        let bin_tool = dir.join("multi/src/bin/tool.rs").to_string_lossy().into_owned();
        let bin_unit = |root: &str, extra: &[&str]| {
            let mut a = vec!["--crate-name", "u", root, "--crate-type", "bin", "--emit=dep-info,link", "--out-dir", &out_deps];
            a.extend_from_slice(extra);
            one_frontend_thread(&Invocation::parse(a).expect("a compilation"), true, false, AdaptiveThreads::MinBytes(SMALL_CRATE_SOURCE))
        };
        assert!(bin_unit(&ex_btn, &["-C", "opt-level=3"]));
        assert!(!bin_unit(&ex_big, &[]));
        assert!(bin_unit(&test_t1, &["--test"]));
        assert!(bin_unit(&test_common, &["--test"]));
        assert!(bin_unit(&bench_b1, &["-C", "opt-level=3"]));
        assert!(bin_unit(&bin_tool, &["-C", "opt-level=3"]));
        // Optimized final binaries (`src/main.rs` at `-C opt-level=2/3/s/z`)
        // keep parallel frontend threads even when small on disk (e.g.
        // proc-macro heavy release binaries like `shopify-function`).
        let _ = src("app", &[("src/main.rs", 4_000)]);
        let app_main = dir.join("app/src/main.rs").to_string_lossy().into_owned();
        assert!(bin_unit(&app_main, &[]));
        assert!(bin_unit(&app_main, &["-C", "opt-level=0"]));
        assert!(bin_unit(&app_main, &["-C", "opt-level=1"]));
        assert!(bin_unit(&app_main, &["-C", "opt-level=3", "--test"]));
        for level in ["2", "3", "s", "z"] {
            assert!(!bin_unit(&app_main, &["-C", &format!("opt-level={level}")]), "opt-level={level}");
        }
        // A derive-heavy primary package whose raw `.rs` bytes are under 150 kB
        // (e.g. ~45 kB with 32 `#[derive(Serialize, Deserialize)]` items) keeps
        // parallel frontend threads under both MinBytes and FinalOnly, while a
        // non-primary dependency or test with the same source still gets one thread.
        let derive_dir = dir.join("derive_heavy").join("src");
        fs::create_dir_all(&derive_dir).unwrap();
        let mut derive_src = String::new();
        for i in 0..32 {
            derive_src.push_str(&format!("#[derive(Serialize, Deserialize, Debug, Clone)]\npub struct S{i} {{ pub x: u64, pub y: String }}\n"));
        }
        while derive_src.len() < 40_000 {
            derive_src.push_str("// padding line to match a medium workspace crate\n");
        }
        let derive_root = derive_dir.join("lib.rs");
        fs::write(&derive_root, &derive_src).unwrap();
        let derive_root_s = derive_root.to_string_lossy().into_owned();
        let derive_inv = Invocation::parse([
            "--crate-name", "derive_heavy", &derive_root_s, "--crate-type", "lib", "--emit=dep-info,metadata,link", "--out-dir", &out_deps,
        ]).expect("a compilation");
        assert!(!one_frontend_thread(&derive_inv, false, true, AdaptiveThreads::MinBytes(SMALL_CRATE_SOURCE)));
        assert!(!one_frontend_thread(&derive_inv, false, true, AdaptiveThreads::FinalOnly(SMALL_CRATE_SOURCE)));
        assert!(one_frontend_thread(&derive_inv, false, false, AdaptiveThreads::MinBytes(SMALL_CRATE_SOURCE)));
        assert!(one_frontend_thread(&derive_inv, false, false, AdaptiveThreads::FinalOnly(SMALL_CRATE_SOURCE)));
        let derive_test_inv = Invocation::parse([
            "--crate-name", "derive_heavy", &derive_root_s, "--crate-type", "lib", "--emit=dep-info,metadata,link", "--test", "--out-dir", &out_deps,
        ]).expect("a compilation");
        assert!(one_frontend_thread(&derive_test_inv, false, true, AdaptiveThreads::MinBytes(SMALL_CRATE_SOURCE)));
        assert!(one_frontend_thread(&derive_test_inv, false, true, AdaptiveThreads::FinalOnly(SMALL_CRATE_SOURCE)));
        assert_eq!(parse_adaptive_threads(None), None);
        assert_eq!(parse_adaptive_threads(Some("0")), None);
        assert_eq!(parse_adaptive_threads(Some("1")), Some(AdaptiveThreads::MinBytes(SMALL_CRATE_SOURCE)));
        assert_eq!(parse_adaptive_threads(Some("1000000")), Some(AdaptiveThreads::MinBytes(1_000_000)));
        assert_eq!(parse_adaptive_threads(Some("final:1000000")), Some(AdaptiveThreads::FinalOnly(1_000_000)));
        assert_eq!(parse_adaptive_threads(Some("final:0")), None);
    }

    #[test]
    fn frontend_threads_respect_the_units_jobs_flags() {
        let threads = |args: &str| frontend_threads_arg("4", &args.split_whitespace().map(String::from).collect::<Vec<_>>());
        assert_eq!(threads("--crate-name a src/lib.rs"), Some("-Zthreads=4".into()));
        // rustc: "cannot use both `--jobs-frontend` and `-Zthreads`".
        assert_eq!(threads("-Zunstable-options --jobs-frontend=6 src/lib.rs"), None);
        assert_eq!(threads("-Zunstable-options --jobs-frontend 2 src/lib.rs"), None);
        // The user's own -Zthreads stands, in either spelling.
        assert_eq!(threads("-Zunstable-options -Zthreads=2 src/lib.rs"), None);
        assert_eq!(threads("-Zunstable-options -Z threads=2 src/lib.rs"), None);
        // rustc: "`-Zthreads` cannot be larger than `--jobs`".
        assert_eq!(threads("-Zunstable-options --jobs=2 src/lib.rs"), Some("-Zthreads=2".into()));
        assert_eq!(threads("-Zunstable-options --jobs 8 src/lib.rs"), Some("-Zthreads=4".into()));
        assert_eq!(threads("-Zunstable-options -j 3"), Some("-Zthreads=3".into()));
        assert_eq!(threads("-Zunstable-options -j3"), Some("-Zthreads=3".into()));
        assert_eq!(threads("-Zunstable-options -j1"), None);
        assert_eq!(threads("-Zunstable-options --jobs=auto"), None);
        // Other options that only start alike.
        assert_eq!(threads("-C link-arg=-j2 --jobs-backend=1"), Some("-Zthreads=4".into()));
    }

    #[test]
    fn precreated_target_requires_a_cargo_profile_outside_source_dirs() {
        let dir = store::test_dir("untagged-target");
        let root = dir.join("target");
        let out = root.join("release/build/dep/hash/out");
        fs::create_dir_all(&out).unwrap();
        let source = root.join("workspace");
        fs::create_dir(&source).unwrap();
        assert!(untagged_target(&out, &dir, &dir).is_none());
        fs::write(root.join("release/.cargo-lock"), []).unwrap();
        assert!(untagged_target(&out, &dir, &dir).is_none());
        fs::write(root.join("release/.cargo-build-lock"), []).unwrap();
        assert_eq!(untagged_target(&out, &dir, &dir), Some(root.clone()));
        assert!(untagged_target(&out, &dir, &source).is_none());
        assert!(untagged_target(&out, &source, &dir).is_none());
        assert!(untagged_target(&root.join("release/src"), &dir, &dir).is_none());
        fs::remove_file(root.join("release/.cargo-lock")).unwrap();
        assert_eq!(untagged_target(&out, &dir, &dir), Some(root.clone()));
        assert_eq!(untagged_target(&root.join("release/deps"), &dir, &dir), Some(root.clone()));
        fs::remove_file(root.join("release/.cargo-build-lock")).unwrap();
        fs::create_dir(root.join("release/.fingerprint")).unwrap();
        assert!(untagged_target(&root.join("release/deps"), &dir, &dir).is_none());
        fs::write(root.join("release/.cargo-lock"), []).unwrap();
        assert_eq!(untagged_target(&root.join("release/deps"), &dir, &dir), Some(root));
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn config_dependency_preserves_sources_and_replaces_an_old_digest() {
        let dir = store::test_dir("config-dependency");
        fs::create_dir_all(&dir).unwrap();
        let path = dir.join("unit.d");
        let original = "unit.o: src/main.rs\nsrc/main.rs:\n# env-dep:USER_SETTING=value\n";
        fs::write(&path, original).unwrap();
        for id in [Some("first"), Some("second"), None, Some("third")] {
            record_config_dependencies(&path, &[("__FORGE_CONFIG_ID", id.map(str::to_owned))]).unwrap();
            let text = fs::read_to_string(&path).unwrap();
            assert!(text.starts_with(original));
            assert_eq!(text.matches("# env-dep:__FORGE_CONFIG_ID").count(), 1);
            let (files, env) = parse_depinfo(&text);
            assert_eq!(files, ["src/main.rs"]);
            assert_eq!(env, [("USER_SETTING".into(), Some("value".into())), ("__FORGE_CONFIG_ID".into(), id.map(str::to_owned))]);
        }
        // A unit depends on one scope: the id another compilation of the
        // same file recorded for another one goes.
        for scope in [ConfigScope::Host, ConfigScope::Check, ConfigScope::Target, ConfigScope::Check] {
            record_config_dependencies(&path, &[(scope.env(), Some("id".into()))]).unwrap();
            let text = fs::read_to_string(&path).unwrap();
            assert!(text.starts_with(original));
            let (_, env) = parse_depinfo(&text);
            assert_eq!(env, [("USER_SETTING".into(), Some("value".into())), (scope.env().into(), Some("id".into()))]);
        }
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn a_unit_depends_on_the_settings_of_its_own_scope() {
        let f = Fixture::new("config-scope");
        let mut ctx = f.ctx.clone();
        let unit = |args: &str| args.split_whitespace().map(str::to_string).collect::<Vec<_>>();
        // An absolute `--out-dir` on every host: `/t/debug/deps` has no
        // drive on Windows, and is not a compilation there.
        let t = &f.paths.target_dir;
        let scope = |ctx: &Ctx, args: &str| {
            let args = unit(&format!("--crate-name x src/lib.rs --out-dir {t}/debug/deps {args}"));
            Invocation::parse(args.iter().map(String::as_str)).unwrap().config_scope(ctx)
        };
        let lib = "--crate-type lib --emit=dep-info,metadata,link";
        let script = "--crate-type bin --emit=dep-info,link";
        let proc_macro = "--crate-type proc-macro --emit=dep-info,link";
        let check = "--crate-type lib --emit=dep-info,metadata";

        // An unwinding build for this machine: Forge compiles everything
        // but proc-macros, and nothing tells a host library from a target
        // one.
        ctx.backend = Some("/plugin".into());
        ctx.unwind = true;
        assert_eq!(scope(&ctx, lib), ConfigScope::Target);
        assert_eq!(scope(&ctx, script), ConfigScope::Target);
        assert_eq!(scope(&ctx, &format!("{lib} --test")), ConfigScope::Target);
        assert_eq!(scope(&ctx, proc_macro), ConfigScope::Host);
        assert_eq!(scope(&ctx, &format!("{proc_macro} --test")), ConfigScope::Host);
        // Metadata only: no backend, whatever the build is.
        assert_eq!(scope(&ctx, check), ConfigScope::Check);
        assert_eq!(scope(&ctx, "--crate-type proc-macro --emit=dep-info,metadata"), ConfigScope::Check);
        // `--host-macros`: Forge compiles the proc-macro.
        ctx.host_macros = true;
        assert_eq!(scope(&ctx, proc_macro), ConfigScope::Target);
        assert_eq!(scope(&ctx, &format!("{proc_macro} --test")), ConfigScope::Host);
        ctx.host_macros = false;

        // A `panic = "abort"` build: the units that unwind are host code.
        ctx.unwind = false;
        assert_eq!(scope(&ctx, lib), ConfigScope::Host);
        assert_eq!(scope(&ctx, script), ConfigScope::Host);
        assert_eq!(scope(&ctx, proc_macro), ConfigScope::Host);
        assert_eq!(scope(&ctx, &format!("{lib} -C panic=abort")), ConfigScope::Target);
        assert_eq!(scope(&ctx, check), ConfigScope::Check);
        ctx.host_macros = true;
        assert_eq!(scope(&ctx, lib), ConfigScope::Target);
        assert_eq!(scope(&ctx, script), ConfigScope::Host);
        ctx.host_macros = false;

        // A cross build: the units without `--target` are host code.
        ctx.unwind = true;
        ctx.cross = true;
        assert_eq!(scope(&ctx, lib), ConfigScope::Host);
        assert_eq!(scope(&ctx, script), ConfigScope::Host);
        assert_eq!(scope(&ctx, &format!("{lib} --target aarch64-unknown-linux-gnu")), ConfigScope::Target);
        assert_eq!(scope(&ctx, &format!("{check} --target aarch64-unknown-linux-gnu")), ConfigScope::Check);

        // No Forge backend (`--llvm`, a broken installation): host code
        // looks like target code, and all of it keeps every setting.
        ctx.backend = None;
        ctx.cross = false;
        ctx.unwind = false;
        for args in [lib, script, proc_macro] {
            assert_eq!(scope(&ctx, args), ConfigScope::Target, "{args}");
        }
        assert_eq!(scope(&ctx, check), ConfigScope::Check);
    }

    #[test]
    fn every_scope_marks_a_fingerprint_as_forge_s() {
        for scope in ConfigScope::ALL {
            let dep_info = format!("\u{1}main.rs\0{}\0deadbeef", scope.env());
            assert!(ConfigScope::recorded_in(dep_info.as_bytes()), "{scope:?}");
        }
        assert!(!ConfigScope::recorded_in(b"\x01main.rs\0USER_SETTING\0value"));
        let names: HashSet<&str> = ConfigScope::ALL.iter().map(|s| s.env()).collect();
        assert_eq!(names.len(), ConfigScope::ALL.len());
    }

    fn args(s: &str) -> Vec<String> {
        s.split_whitespace().map(str::to_string).collect()
    }

    fn parse_invocation(cmdline: &str) -> Option<Invocation<'_>> {
        Invocation::parse(cmdline.split_whitespace())
    }

    struct Fixture {
        dir: PathBuf,
        ctx: Ctx,
        paths: Paths,
        env: BTreeMap<String, String>,
    }

    impl Drop for Fixture {
        fn drop(&mut self) {
            // Preserve the original assertion when unwinding a failing test.
            let result = fs::remove_dir_all(&self.dir);
            if !std::thread::panicking() {
                result.unwrap();
            }
        }
    }

    #[test]
    fn fixture_removes_its_outputs_on_drop() {
        let dir = Fixture::new("cleanup").dir.clone();
        assert!(!dir.exists());
    }

    impl Fixture {
        fn new(name: &str) -> Fixture {
            let dir = store::test_dir(name);
            let target = dir.join("proj/target");
            fs::create_dir_all(target.join("release/deps")).unwrap();
            fs::write(target.join("CACHEDIR.TAG"), "").unwrap();
            fs::write(target.join("release/deps/libdep-1.rmeta"), b"dep metadata").unwrap();
            let t = target.to_string_lossy().into_owned();
            Fixture {
                ctx: Ctx {
                    store_root: dir.join("store"),
                    no_store: false,
                    rustc_id: "rustc 1.0".into(),
                    backend: Some("/plugin.dylib".into()),
                    backend_id: "plugin-hash-1".into(),
                    threads: None,
                    llvm_threads: None,
                    adaptive_threads: None,
                    session: None,
                    unwind: false,
                    cross: false,
                    host: HOST_TARGET.into(),
                    host_macros: false,
                    workspace_root: None,
                    cold: false,
                    fresh_profile: false,
                    rustc_bootstrap: false,
                    rustc_nightly: false,
                    allow_unstable_remap: false,
                    sysroot: None,
                    no_lld: NoLld::Off,
                    linker: ForgeLinker::Default,
                    no_llvm_fallback: false,
                    explain: false,
                },
                paths: Paths { out_dir: format!("{t}/release/deps"), target_dir: t, build_out: None, workspace: None, unmap_workspace: None },
                env: BTreeMap::from([("CARGO_PKG_VERSION".to_string(), "1.2.3".to_string())]),
                dir,
            }
        }

        fn cmdline(&self) -> String {
            let t = &self.paths.target_dir;
            format!(
                "--crate-name foo --edition=2021 /reg/foo-1.2.3/src/lib.rs --crate-type lib --emit=dep-info,metadata,link \
                 -C opt-level=3 -C panic=abort --cfg feature=\"std\" -C metadata=abc -C extra-filename=-abc \
                 --out-dir {t}/release/deps -L dependency={t}/release/deps --extern dep={t}/release/deps/libdep-1.rmeta"
            )
        }

        fn set_build_output(&mut self, out: &Path) {
            fs::create_dir_all(out).unwrap();
            fs::write(out.parent().unwrap().join("output"), "").unwrap();
            self.env.insert("OUT_DIR".into(), out.to_str().unwrap().into());
        }

        fn key_of(&self, cmdline: &str) -> String {
            let inv = parse_invocation(cmdline).expect("a compilation");
            let forge = inv.uses_forge(&self.ctx);
            level1_key(&self.ctx, &inv, "/reg/foo-1.2.3", &self.paths, &self.env, &[], forge).0
        }
    }

    #[test]
    fn build_script_key_tracks_compiler_inputs_across_different_cargo_watches() {
        let mut f = Fixture::new("build-script-directives");
        let unit = f.dir.join("proj/target/release/build/foo");
        let output = unit.join("out");
        let run = unit.join("run");
        fs::create_dir_all(&output).unwrap();
        fs::create_dir_all(&run).unwrap();
        f.env.insert("OUT_DIR".into(), output.to_str().unwrap().into());
        let package = f.dir.join("proj");
        fs::create_dir(package.join("src")).unwrap();
        fs::write(package.join("src/a.c"), "a").unwrap();
        fs::write(package.join("src/b.c"), "b").unwrap();
        f.env.insert("CARGO_MANIFEST_DIR".into(), package.to_str().unwrap().into());
        let stdout = run.join("stdout");
        let script = "first diagnostic\ncargo:rerun-if-env-changed=CC\ncargo::rustc-link-lib=alpha\ncargo:rerun-if-changed=src/a.c\ncargo:rustc-link-lib=beta\n";
        fs::write(&stdout, script).unwrap();
        let key = f.key_of(&f.cmdline());
        let reordered = "cargo:rerun-if-changed=src/a.c\nsecond diagnostic\ncargo::rustc-link-lib=alpha\ncargo:rerun-if-env-changed=CC\ncargo:rerun-if-env-changed=CC\ncargo:rustc-link-lib=beta\n";
        fs::write(&stdout, reordered).unwrap();
        assert_eq!(key, f.key_of(&f.cmdline()));
        let different_watches = script.replace("=CC", "=CC_KNOWN_WRAPPER_CUSTOM")
            .replace("cargo:rerun-if-changed=src/a.c", "cargo::rerun-if-changed=src/b.c");
        fs::write(&stdout, different_watches).unwrap();
        assert_eq!(key, f.key_of(&f.cmdline()));
        fs::write(&stdout, script.replace("=alpha", "=beta").replace("cargo:rustc-link-lib=beta", "cargo:rustc-link-lib=alpha")).unwrap();
        assert_ne!(key, f.key_of(&f.cmdline()));
        fs::write(&stdout, script).unwrap();
        fs::write(output.join("generated.rs"), "const ANSWER: u32 = 42;").unwrap();
        assert_ne!(key, f.key_of(&f.cmdline()));
    }

    #[test]
    fn build_script_directory_watches_are_package_relative_and_order_independent() {
        let mut f = Fixture::new("directory-watches");
        let root = f.dir.join("proj").canonicalize().unwrap();
        let package = root.join("crates/example-core");
        let schema = package.join("schema");
        let migrations = root.join("migrations");
        let unit = root.join("target/release/build/example-core");
        for dir in [&schema, &migrations, &unit.join("out"), &unit.join("run")] {
            fs::create_dir_all(dir).unwrap();
        }
        f.env.insert("CARGO_MANIFEST_DIR".into(), package.to_str().unwrap().into());
        f.env.insert("OUT_DIR".into(), unit.join("out").to_str().unwrap().into());
        let cmd = f.cmdline();
        let inv = parse_invocation(&cmd).unwrap();
        let key = || {
            let (key, _, reason, _) = level1_key(&f.ctx, &inv, root.to_str().unwrap(), &f.paths, &f.env, &[], false);
            assert_eq!(reason, None);
            key
        };
        let stdout = unit.join("run/stdout");
        fs::write(&stdout, "cargo:rerun-if-changed=schema\ncargo::rerun-if-changed=../../migrations\n").unwrap();
        let empty = key();
        fs::write(&stdout, "cargo:rerun-if-changed=../../migrations\ncargo::rerun-if-changed=schema\ncargo:rerun-if-changed=schema\n").unwrap();
        fs::write(root.join("unwatched.sql"), "select 1").unwrap();
        assert_eq!(key(), empty);
        fs::create_dir(schema.join("nested")).unwrap();
        let nested = key();
        assert_ne!(nested, empty);
        let file = schema.join("nested/table.sql");
        fs::write(&file, "select 1").unwrap();
        let first = key();
        assert_ne!(first, nested);
        fs::write(&file, "select 2").unwrap();
        let second = key();
        assert_ne!(second, first);
        fs::write(migrations.join("0043_events.sql"), "select 2").unwrap();
        assert_ne!(key(), second);
    }

    /// Cargo trims each transcript line with `str::trim`, so a watch after
    /// Unicode whitespace (a no-break space, say) still reruns the script.
    #[test]
    fn unicode_whitespace_before_a_watch_still_tracks_the_directory() {
        let mut f = Fixture::new("unicode-watch");
        let root = f.dir.join("proj").canonicalize().unwrap();
        let package = root.join("crates/example-core");
        let migrations = root.join("migrations");
        let unit = root.join("target/release/build/example-core");
        for dir in [&package, &migrations, &unit.join("out")] {
            fs::create_dir_all(dir).unwrap();
        }
        f.env.insert("CARGO_MANIFEST_DIR".into(), package.to_str().unwrap().into());
        f.env.insert("OUT_DIR".into(), unit.join("out").to_str().unwrap().into());
        let cmd = f.cmdline();
        let inv = parse_invocation(&cmd).unwrap();
        let key = || {
            let (key, _, reason, _) = level1_key(&f.ctx, &inv, root.to_str().unwrap(), &f.paths, &f.env, &[], false);
            assert_eq!(reason, None);
            key
        };
        let transcript = unit.join("output");
        for (i, prefix) in ["\u{a0}cargo:", "\u{a0}cargo::", "\t\u{3000} cargo:"].into_iter().enumerate() {
            fs::write(&transcript, "cargo:rerun-if-changed=../../migrations\n").unwrap();
            let plain = key();
            fs::write(&transcript, format!("{prefix}rerun-if-changed=../../migrations\n")).unwrap();
            assert_eq!(key(), plain, "{prefix:?}");
            fs::write(migrations.join(format!("{i}.sql")), "select 1;").unwrap();
            assert_ne!(key(), plain, "{prefix:?}");
        }
    }

    #[test]
    fn out_dir_requires_at_least_one_build_script_transcript() {
        let mut f = Fixture::new("transcript-layouts");
        let unit = f.dir.join("proj/target/release/build/foo");
        fs::create_dir_all(unit.join("out")).unwrap();
        f.env.insert("OUT_DIR".into(), unit.join("out").to_str().unwrap().into());
        let cmd = f.cmdline();
        let inv = parse_invocation(cmd.split_once(" --extern").unwrap().0).unwrap();
        let status = || {
            let (_, complete, reason, _) = level1_key(&f.ctx, &inv, f.dir.to_str().unwrap(), &f.paths, &f.env, &[], false);
            (complete, reason)
        };
        assert_eq!(status(), (false, Some("untracked build input")));
        fs::write(unit.join("output"), "").unwrap();
        assert_eq!(status(), (true, None));
        fs::create_dir(unit.join("run")).unwrap();
        fs::rename(unit.join("output"), unit.join("run/stdout")).unwrap();
        assert_eq!(status(), (true, None));
    }

    #[test]
    fn build_script_probes_in_out_dir_are_cacheable_and_ignore_stale_transcripts() {
        let mut f = Fixture::new("build-script-probe");
        let unit = f.dir.join("proj/target/release/build/foo-123");
        let out = unit.join("out");
        let probe_sub = out.join("probe");
        let native_dir = f.dir.join("native-libs");
        fs::create_dir_all(&probe_sub).unwrap();
        fs::create_dir_all(&native_dir).unwrap();
        f.env.insert("OUT_DIR".into(), out.to_str().unwrap().into());

        let probe_cmd = |out_dir: &Path, extra_flags: &str| {
            format!(
                "--crate-name foo --edition=2021 src/probe.rs --crate-type lib --emit=dep-info,metadata --out-dir {} {extra_flags}",
                out_dir.display()
            )
        };
        let key_for = |f: &Fixture, out_dir: &Path, extra_flags: &str| {
            let cmd = probe_cmd(out_dir, extra_flags);
            let inv = parse_invocation(&cmd).unwrap();
            level1_key(&f.ctx, &inv, f.dir.to_str().unwrap(), &f.paths, &f.env, &[], false)
        };

        // No transcript yet (build.rs is still running): probes into OUT_DIR/probe
        // and directly into OUT_DIR are both cacheable, even with -L native=.
        let (k_sub, complete_sub, reason_sub, script_sub) = key_for(&f, &probe_sub, "");
        assert!(complete_sub && reason_sub.is_none() && script_sub.is_none());
        let (k_root, complete_root, reason_root, script_root) = key_for(&f, &out, "");
        assert!(complete_root && reason_root.is_none() && script_root.is_none());
        let (_, complete_native, reason_native, _) = key_for(&f, &probe_sub, &format!("-L native={}", native_dir.display()));
        assert!(complete_native && reason_native.is_none());

        // A stale transcript left over from a previous run of build.rs (even one
        // naming a missing rerun-if-changed path) must not affect or block probes.
        fs::write(unit.join("output"), "cargo:rerun-if-changed=deleted-watch\ncargo:rustc-cfg=stale\n").unwrap();
        let (k_sub_stale, complete_stale, reason_stale, script_stale) = key_for(&f, &probe_sub, "");
        assert!(complete_stale && reason_stale.is_none() && script_stale.is_none());
        assert_eq!(k_sub_stale, k_sub);
        assert_eq!(key_for(&f, &out, "").0, k_root);

        // Changes to OUT_DIR contents still change the probe's key.
        fs::write(out.join("generated.rs"), "pub const X: u32 = 1;").unwrap();
        assert_ne!(key_for(&f, &probe_sub, "").0, k_sub);
    }

    #[test]
    fn build_script_probe_exemption_rejects_external_crates_and_escaped_paths() {
        let mut f = Fixture::new("build-script-probe-closed");
        let target = PathBuf::from(&f.paths.target_dir);
        let unit = target.join("release/build/foo-123");
        let out = unit.join("out");
        let probe_sub = out.join("probe");
        let sibling_out = target.join("release/build/foo-456/out");
        let extra_dir = f.dir.join("extra-crates");
        for dir in [&probe_sub, &sibling_out, &extra_dir] {
            fs::create_dir_all(dir).unwrap();
        }
        f.env.insert("OUT_DIR".into(), out.to_str().unwrap().into());

        let status = |f: &Fixture, out_dir: &Path, extra_flags: &str| {
            let cmd = format!(
                "--crate-name foo --edition=2021 src/probe.rs --crate-type lib --emit=dep-info,metadata --out-dir {} {extra_flags}",
                out_dir.display()
            );
            let inv = parse_invocation(&cmd).unwrap();
            let (_, complete, reason, _) = level1_key(&f.ctx, &inv, f.dir.to_str().unwrap(), &f.paths, &f.env, &[], false);
            (complete, reason)
        };
        let blocked = (false, Some("untracked build input"));
        let dep_rlib = target.join("release/deps/libdep-1.rmeta");

        // Normal crate outputs outside OUT_DIR still require a transcript.
        assert_eq!(status(&f, &target.join("release/deps"), ""), blocked);
        assert_eq!(status(&f, &sibling_out, ""), blocked);
        // Lexical `..` escaping OUT_DIR must not bypass canonical containment.
        assert_eq!(status(&f, &out.join("../../../../release/deps"), ""), blocked);
        // Any flag that can load an external crate or proc-macro stays blocked.
        assert_eq!(status(&f, &probe_sub, &format!("--extern dep={}", dep_rlib.display())), blocked);
        assert_eq!(status(&f, &probe_sub, &format!("-L dependency={}", extra_dir.display())), blocked);
        assert_eq!(status(&f, &probe_sub, &format!("-L {}", extra_dir.display())), blocked);
        assert_eq!(status(&f, &probe_sub, &format!("-L crate={}", extra_dir.display())), blocked);

        // Ambient OUT_DIR equal to target_dir, outside target_dir, or not named `out` stays blocked.
        for bad_out in [target.clone(), f.dir.join("external/out"), target.join("release/build/foo-123/not_out")] {
            fs::create_dir_all(&bad_out).unwrap();
            let probe = bad_out.join("probe");
            fs::create_dir_all(&probe).unwrap();
            let mut other = Fixture::new("build-script-probe-bad-out");
            other.paths.target_dir = f.paths.target_dir.clone();
            other.env.insert("OUT_DIR".into(), bad_out.to_str().unwrap().into());
            assert_eq!(status(&other, &probe, ""), blocked, "{}", bad_out.display());
        }

        #[cfg(unix)]
        {
            let link = out.join("escaped");
            std::os::unix::fs::symlink(target.join("release/deps"), &link).unwrap();
            assert_eq!(status(&f, &link, ""), blocked);
        }
    }

    #[test]
    fn watches_overlapping_build_outputs_prevent_reuse() {
        let mut f = Fixture::new("output-watches");
        let root = f.dir.join("proj").canonicalize().unwrap();
        let package = root.join("crates/member");
        fs::create_dir_all(package.join("schema")).unwrap();
        let out = package.join("build/foo/out");
        f.set_build_output(&out);
        let transcript = out.parent().unwrap().join("output");
        let cmd = f.cmdline();
        let inv = parse_invocation(&cmd).unwrap();
        let reason = |manifest: &Path, watch: &str| {
            let mut env = f.env.clone();
            env.insert("CARGO_MANIFEST_DIR".into(), manifest.to_str().unwrap().into());
            fs::write(&transcript, format!("cargo:rerun-if-changed={watch}\n")).unwrap();
            level1_key(&f.ctx, &inv, root.to_str().unwrap(), &f.paths, &env, &[], false).2
        };
        let blocked = Some("untracked build input");
        // OUT_DIR is outside the target tree here.
        assert_eq!(reason(&package, "."), blocked);
        assert_eq!(reason(&package, "schema/.."), blocked);
        assert_eq!(reason(&package, "build/foo/out"), blocked);
        assert_eq!(reason(&package, "../../target"), blocked);
        assert_eq!(reason(&package, "../../target/release"), blocked);
        fs::create_dir(root.join("target-sources")).unwrap();
        assert_eq!(reason(&root, "."), blocked);
        assert_eq!(reason(&root, "target-sources/.."), blocked);
        assert_eq!(reason(&package, "../../target-sources"), None);
        assert_eq!(reason(&package, "schema"), None);
        #[cfg(unix)]
        {
            std::os::unix::fs::symlink(root.join("target"), package.join("alias")).unwrap();
            assert_eq!(reason(&package, "alias"), blocked);
        }
    }

    #[cfg(unix)]
    #[test]
    fn symlinked_watch_roots_cannot_hide_a_transient_retarget() {
        use std::os::unix::fs::symlink;

        let mut c = Checkout::new("watch-retarget");
        let a = c.root.join("a");
        let b = c.root.join("b");
        for dir in [&a, &b] {
            fs::create_dir_all(dir.join("nested")).unwrap();
        }
        fs::write(b.join("nested/0043.sql"), "select 43;").unwrap();
        let link = c.root.join("migrations");
        symlink(&a, &link).unwrap();
        let reason = |c: &Checkout| {
            let inv = parse_invocation(&c.cmd).unwrap();
            level1_key(&c.f.ctx, &inv, c.root.to_str().unwrap(), &c.f.paths, &c.f.env, &[], false).2
        };
        c.watch(&["../../a"]);
        assert_eq!(reason(&c), None);
        for watch in ["../../migrations", "../../migrations/", "../../migrations/nested", "../../migrations/../a", link.to_str().unwrap()] {
            c.watch(&[watch]);
            assert_eq!(reason(&c), Some("untracked build input"), "{watch}");
        }
        // The same link and target can be present at both snapshots, even
        // though expansion saw a migration from a different directory.
        c.watch(&["../../migrations"]);
        let saved = c.root.join("saved-link");
        fs::rename(&link, &saved).unwrap();
        symlink(&b, &link).unwrap();
        assert!(link.join("nested/0043.sql").is_file());
        fs::rename(saved, &link).unwrap();
        assert_eq!(fs::read_link(&link).unwrap(), a);
        assert_eq!(reason(&c), Some("untracked build input"));
    }

    #[test]
    fn unreadable_build_script_inputs_prevent_reuse() {
        let mut f = Fixture::new("unreadable-watch");
        let unit = f.dir.join("proj/target/release/build/foo");
        fs::create_dir_all(unit.join("out")).unwrap();
        f.env.insert("OUT_DIR".into(), unit.join("out").to_str().unwrap().into());
        let cmd = f.cmdline();
        let inv = parse_invocation(&cmd).unwrap();
        let reason = || level1_key(&f.ctx, &inv, f.dir.to_str().unwrap(), &f.paths, &f.env, &[], false).2;
        let output = unit.join("output");
        fs::write(&output, [0xff]).unwrap();
        assert_eq!(reason(), Some("untracked build input"));
        // A readable directory under rustc's cwd is not a substitute for
        // a missing package root.
        fs::create_dir(f.dir.join("schema")).unwrap();
        fs::write(&output, "cargo:rerun-if-changed=schema\n").unwrap();
        assert_eq!(reason(), Some("untracked build input"));
        let dir = f.dir.canonicalize().unwrap().join("migrations");
        fs::write(&output, format!("cargo::rerun-if-changed={}\n", dir.display())).unwrap();
        assert_eq!(reason(), Some("untracked build input"));
        fs::create_dir(&dir).unwrap();
        assert_eq!(reason(), None);
        #[cfg(unix)]
        {
            std::os::unix::fs::symlink("missing", dir.join("broken.sql")).unwrap();
            assert_eq!(reason(), Some("untracked build input"));
        }
    }

    /// The dep-info rustc writes for a probe compiled into `out`.
    fn probe_depinfo(out: &Path, source: &str) -> String {
        let out = out.display();
        format!("{out}/probe.d: {source}\n\n{out}/libprobe.rmeta: {source}\n\n{source}:\n\n# env-dep:RUSTC_BOOTSTRAP\n")
    }

    /// The `OUT_DIR` of `f`'s unit as the build script of `anyhow` 1.0.87
    /// leaves it, in `f`'s target directory: the dep-info and metadata of
    /// its probe (compiled by this wrapper into `OUT_DIR`), the wrapper's
    /// records of that metadata (for the file numbered `inode`), and
    /// `generated` code.
    fn probed_out_dir(f: &mut Fixture, inode: u32, generated: &str) -> PathBuf {
        let out = Path::new(&f.paths.target_dir).join("release/build/foo/caa5da4c52bfe0f3/out");
        f.set_build_output(&out);
        fs::write(out.join("probe.d"), probe_depinfo(&out, "build/probe.rs")).unwrap();
        let rmeta = out.join("libprobe.rmeta");
        fs::write(&rmeta, b"probe metadata").unwrap();
        let (sha, stamp) = (hash::hex_of(b"probe metadata"), format!("16777234:{inode}:14:1796887409:520383954:1796887409:520451913"));
        write_id_with_stamp(&rmeta, &"9".repeat(64), &sha, true, Some(&stamp));
        write_manifest_reader_with_stamp(&rmeta, false, &sha, Some(&stamp), None);
        fs::write(out.join("generated.rs"), generated).unwrap();
        out
    }

    /// What every new worktree compiled again (`anyhow`, then `rg` above
    /// it, in ripgrep 14.1.1): `OUT_DIR` held the same files, but two of
    /// them spelled the checkout.
    #[test]
    fn out_dir_key_is_shared_by_checkouts_that_generated_the_same_files() {
        let (mut a, mut b) = (Fixture::new("out-dir-same-a"), Fixture::new("out-dir-same-b"));
        let out_a = probed_out_dir(&mut a, 410697468, "pub fn generated() {}");
        let out_b = probed_out_dir(&mut b, 410699818, "pub fn generated() {}");
        assert_ne!(out_a, out_b);
        // Their bytes differ: the dep-info names its directory, a record
        // the file it is about.
        let record = |out: &Path| fs::read(id_file(&out.join("libprobe.rmeta"))).unwrap();
        assert_ne!(fs::read(out_a.join("probe.d")).unwrap(), fs::read(out_b.join("probe.d")).unwrap());
        assert_ne!(record(&out_a), record(&out_b));
        assert!(is_artifact_record("/.forge-ids/libprobe.rmeta", &record(&out_a)));
        assert!(is_artifact_record("/.forge-ids/libprobe.rmeta.manifest-reader", &fs::read(manifest_reader_file(&out_a.join("libprobe.rmeta"))).unwrap()));
        assert_ne!(memoized_tree_state(&out_a, None), memoized_tree_state(&out_b, None));
        // The key is the same.
        let (spelled_a, spelled_b) = (out_a.to_str().unwrap(), out_b.to_str().unwrap());
        assert_eq!(memoized_out_dir_state(spelled_a, None), memoized_out_dir_state(spelled_b, None));
        assert!(memoized_out_dir_state(spelled_a, None).unwrap().1);
        assert_eq!(a.key_of(&a.cmdline()), b.key_of(&b.cmdline()));
        // Whatever the script's directory is called: cargo's hash of the
        // unit is in the key by its `-C metadata`, not by this path.
        let moved = out_b.parent().unwrap().with_file_name("0123456789abcdef");
        fs::rename(out_b.parent().unwrap(), &moved).unwrap();
        fs::write(moved.join("out/probe.d"), probe_depinfo(&moved.join("out"), "build/probe.rs")).unwrap();
        b.env.insert("OUT_DIR".into(), moved.join("out").to_str().unwrap().into());
        assert_eq!(a.key_of(&a.cmdline()), b.key_of(&b.cmdline()));
    }

    /// A directory with no record and no mention of its own path keeps the
    /// digest it had: what is stored for it is still found.
    #[test]
    fn out_dir_without_its_own_path_is_hashed_as_any_tree() {
        let mut f = Fixture::new("out-dir-plain");
        let out = probed_out_dir(&mut f, 1, "pub fn generated() {}");
        fs::remove_dir_all(out.join(".forge-ids")).unwrap();
        fs::remove_file(out.join("probe.d")).unwrap();
        fs::create_dir(out.join("sub")).unwrap();
        fs::write(out.join("sub/bindings.rs"), "pub const N: usize = 4;").unwrap();
        let plain = memoized_tree_state(&out, None);
        assert!(plain.is_some());
        assert_eq!(memoized_out_dir_state(out.to_str().unwrap(), None), plain);
    }

    #[test]
    fn out_dir_key_follows_every_file_of_the_directory() {
        let (mut a, mut b) = (Fixture::new("out-dir-files-a"), Fixture::new("out-dir-files-b"));
        let out_a = probed_out_dir(&mut a, 1, "pub fn generated() {}");
        let out = probed_out_dir(&mut b, 2, "pub fn generated() {}");
        let shared = a.key_of(&a.cmdline());
        assert_eq!(shared, b.key_of(&b.cmdline()));
        let mut seen = vec![shared.clone()];
        let mut differs = |what: &str, b: &Fixture| {
            let key = b.key_of(&b.cmdline());
            assert!(!seen.contains(&key), "{what} is not in the key");
            seen.push(key);
        };
        // Generated code, by content.
        fs::write(out.join("generated.rs"), "pub fn generated() -> u8 { 1 }").unwrap();
        differs("generated code", &b);
        fs::write(out.join("generated.rs"), "pub fn generated() {}").unwrap();
        assert_eq!(shared, b.key_of(&b.cmdline()));
        // What surrounds the path, in a file that names it.
        fs::write(out.join("probe.d"), probe_depinfo(&out, "build/other.rs")).unwrap();
        differs("the rest of a file that names OUT_DIR", &b);
        // Another directory's path is not this one's: the file of the other
        // checkout, byte for byte.
        fs::copy(out_a.join("probe.d"), out.join("probe.d")).unwrap();
        differs("the path of another OUT_DIR", &b);
        fs::write(out.join("probe.d"), probe_depinfo(&out, "build/probe.rs")).unwrap();
        assert_eq!(shared, b.key_of(&b.cmdline()));
        // A file's name, a new file, a file further down.
        fs::rename(out.join("generated.rs"), out.join("renamed.rs")).unwrap();
        differs("a file's name", &b);
        fs::write(out.join("generated.rs"), "pub fn generated() {}").unwrap();
        differs("a new file", &b);
        fs::create_dir_all(out.join("sub/dir")).unwrap();
        fs::write(out.join("sub/dir/table.bin"), [0u8, 159, 146, 150]).unwrap();
        differs("a file in a subdirectory", &b);
        fs::write(out.join("sub/dir/table.bin"), [0u8, 159, 146, 151]).unwrap();
        differs("a binary file's content", &b);
        // The artifact a record is about.
        fs::write(out.join("libprobe.rmeta"), b"other metadata").unwrap();
        differs("the probe's metadata", &b);
        // Only the wrapper's records are left out: not a record anywhere
        // else, nor anything else where the records are.
        fs::copy(id_file(&out.join("libprobe.rmeta")), out.join("libprobe.rmeta.id")).unwrap();
        differs("a record outside .forge-ids", &b);
        fs::write(out.join(".forge-ids/generated.rs"), "pub fn generated() {}").unwrap();
        differs("generated code in .forge-ids", &b);
        fs::write(id_file(&out.join("libprobe.rmeta")), "3\tnot a record\n").unwrap();
        differs("what is not a record", &b);
    }

    #[test]
    fn out_dir_relative_digest_only_matches_the_same_file_elsewhere() {
        let (a, b) = ("/work/a/target/release/build/foo/1/out", "/work/b/target/release/build/foo/1/out");
        let digest = |text: &str, out: &str| out_dir_relative_digest(text.as_bytes(), out);
        // A file that does not name the directory is hashed as it is.
        assert_eq!(digest("pub fn generated() {}", a), None);
        assert_eq!(digest("", a), None);
        assert_eq!(digest("/work/a/target/release/build/foo/1", a), None);
        assert_eq!(digest("anything", ""), None);
        let file = |out: &str| format!("{out}/probe.d: build/probe.rs\n\n{out}/libprobe.rmeta: build/probe.rs\n");
        assert!(digest(&file(a), a).is_some());
        assert_eq!(digest(&file(a), a), digest(&file(b), b));
        // The file of another checkout is not this one's.
        assert_eq!(digest(&file(a), b), None);
        assert_ne!(digest(&format!("{}{b}", file(a)), a), digest(&format!("{}{a}", file(b)), b));
        // Only the same text around the same occurrences: a placeholder
        // written out, a path more or less, or text moved across a path
        // is another file.
        for (in_a, in_b) in [
            (format!("{a} $OUT_DIR"), format!("$OUT_DIR {b}")),
            (format!("{a}{a}"), b.to_owned()),
            (format!("{a}{a}"), format!("{b} {b}")),
            (format!("x{a}"), format!("{b}x")),
            (format!("ab{a}c"), format!("a{b}bc")),
            (format!("{a}/x"), format!("{b}/y")),
            (a.to_owned(), format!("{b}\n")),
        ] {
            assert!(digest(&in_a, a).is_some() && digest(&in_b, b).is_some());
            assert_ne!(digest(&in_a, a), digest(&in_b, b), "{in_a:?} and {in_b:?}");
        }
        // And never the digest of a file hashed as it is.
        assert_ne!(digest(a, a), Some(hash::hex_of(b"")));
        assert_ne!(digest(a, a), Some(hash::hex_of(a.as_bytes())));
    }

    #[test]
    fn only_the_wrappers_own_records_are_left_out_of_an_out_dir() {
        let sha = "a".repeat(64);
        let stamp = "16777234:410697468:6551:1796887409:520383954:1796887409:520451913";
        let id = format!("3\t{sha}\t{sha}\t1\t{stamp}\n");
        for record in [
            id.clone(),
            format!("2\t{sha}\t{sha}\t0\n"),
            format!("3\t{sha}\t\t0\t{stamp}\n"),
            format!("2\t0\t{sha}\t{stamp}\n"),
            format!("2\t1\t{sha}\n"),
            format!("2\t0\t-\t{stamp}\n"),
            format!("2\t1\t-\t{stamp}\n"),
            format!("1\t0\t{stamp}\n"),
            format!("v4\t-\t-\t0\t{stamp}\n"),
            "v4\t-\t-\t0\n".to_string(),
        ] {
            assert!(is_artifact_record("/.forge-ids/libprobe.rmeta", record.as_bytes()), "{record:?}");
            assert!(is_artifact_record("/probe/.forge-ids/libprobe.rmeta.manifest-reader", record.as_bytes()), "{record:?}");
        }
        // Not anywhere else.
        for name in ["/libprobe.rmeta", "/.forge-ids", "/.forge-ids/sub/libprobe.rmeta", "/.forge-ids-2/libprobe.rmeta", "/x.forge-ids/libprobe.rmeta"] {
            assert!(!is_artifact_record(name, id.as_bytes()), "{name}");
        }
        // And nothing else.
        let long = format!("3\t{}\t{sha}\n", "a".repeat(600));
        for text in [
            "", "\n", "3\n", "3\t1\n", "pub fn generated() {}\n", "3\tpub fn generated() {}\t1\n", "4\t0\t1:2:3\n", "0\t0\t1:2:3\n",
            "v4\t-\t-\t1\t1:2:3\n", "v4\t-\t-\t0\t\n", "v4\t-\t-\t0\t/work/target\n",
            "3\t0\t1:2:3", "3\t0\t1:2:3\n3\t0\t1:2:3\n", "3\t0\t1:2:3\r\n", "3\t0\t1\t2\t3\t4\n", "3\t0\t/work/target\n", long.as_str(),
        ] {
            assert!(!is_artifact_record("/.forge-ids/libprobe.rmeta", text.as_bytes()), "{text:?}");
        }
        assert!(!is_artifact_record("/.forge-ids/libprobe.rmeta", b"3\t0\t\xff\n"));
    }

    /// One pass over the files of an `OUT_DIR` answers for the plain tree
    /// too, and the answers are found again.
    #[test]
    #[cfg(unix)]
    fn out_dir_state_is_remembered_with_the_plain_tree() {
        let mut f = Fixture::new("out-dir-memo");
        let out = probed_out_dir(&mut f, 1, "pub fn generated() {}");
        let spelled = out.to_str().unwrap();
        let memo = f.dir.join("memo");
        let answers = || fs::read_dir(&memo).map_or(0, |rd| rd.count());
        std::thread::sleep(std::time::Duration::from_millis(50));
        let (plain, relative) = (memoized_tree_state(&out, None).unwrap(), memoized_out_dir_state(spelled, None).unwrap());
        assert_ne!(plain, relative);
        assert_eq!(memoized_out_dir_state(spelled, Some(&memo)).unwrap(), relative);
        assert_eq!(answers(), 2);
        // Neither lookup reads a file again, and each takes its own answer.
        for e in fs::read_dir(&memo).unwrap() {
            let path = e.unwrap().path();
            let planted = if path.file_name().unwrap().to_str().unwrap().starts_with("out-dir-") { "1" } else { "0" };
            fs::write(path, planted.repeat(64)).unwrap();
        }
        assert_eq!(memoized_out_dir_state(spelled, Some(&memo)).unwrap().0, "1".repeat(64));
        assert_eq!(memoized_tree_state(&out, Some(&memo)).unwrap().0, "0".repeat(64));
        // The answer is for one spelling of the path.
        let other = f.dir.join("elsewhere");
        std::os::unix::fs::symlink(&out, &other).unwrap();
        let respelled = memoized_out_dir_state(other.to_str().unwrap(), Some(&memo)).unwrap();
        assert_ne!(respelled.0, "1".repeat(64));
        assert_eq!(respelled, memoized_out_dir_state(other.to_str().unwrap(), None).unwrap());
        assert_eq!(memoized_tree_state(&out, Some(&memo)).unwrap(), plain);
        // A change asks for another one.
        fs::write(out.join("generated.rs"), "pub fn generated() -> u8 { 1 }").unwrap();
        let changed = memoized_out_dir_state(spelled, Some(&memo)).unwrap();
        assert_ne!(changed.0, "1".repeat(64));
        assert_ne!(changed, relative);
        assert_eq!(changed, memoized_out_dir_state(spelled, None).unwrap());
        // The whole key, with the build's memo.
        f.ctx.session = Some(f.dir.join("session"));
        let with_memo = f.key_of(&f.cmdline());
        f.ctx.session = None;
        assert_eq!(with_memo, f.key_of(&f.cmdline()));
    }

    /// An `OUT_DIR` outside the target directory is hashed as it is: no
    /// check would catch its path in an output.
    #[test]
    fn out_dir_outside_the_target_directory_is_keyed_by_its_raw_bytes() {
        let (mut a, mut b) = (Fixture::new("out-dir-outside-a"), Fixture::new("out-dir-outside-b"));
        for f in [&mut a, &mut b] {
            let out = f.dir.join("elsewhere/out");
            f.set_build_output(&out);
            fs::write(out.join("probe.d"), probe_depinfo(&out, "build/probe.rs")).unwrap();
        }
        assert_ne!(a.key_of(&a.cmdline()), b.key_of(&b.cmdline()));
        // Nor one whose name merely starts like the target directory's.
        for f in [&mut a, &mut b] {
            let out = PathBuf::from(format!("{}-2/out", f.paths.target_dir));
            f.set_build_output(&out);
            fs::write(out.join("probe.d"), probe_depinfo(&out, "build/probe.rs")).unwrap();
        }
        assert_ne!(a.key_of(&a.cmdline()), b.key_of(&b.cmdline()));
    }

    /// A unit that holds the path of its `OUT_DIR` is not given to another
    /// checkout, by its first-level key or not: generated code that spells
    /// the path is in the second-level key by its bytes.
    #[test]
    fn generated_code_that_spells_out_dir_stays_in_the_second_level_key() {
        let (mut a, mut b) = (Fixture::new("out-dir-literal-a"), Fixture::new("out-dir-literal-b"));
        let second_level = |f: &mut Fixture, inode| {
            let out = probed_out_dir(f, inode, "");
            fs::write(out.join("generated.rs"), format!("pub const DIR: &str = \"{}\";\n", out.display())).unwrap();
            let k1 = f.key_of(&f.cmdline());
            // As `Unit::put` hashes what dep-info lists.
            let paths = Paths {
                target_dir: f.paths.target_dir.clone(),
                out_dir: f.paths.out_dir.clone(),
                build_out: Some((out.to_str().unwrap().to_owned(), "/forge-out-dir/foo".into())),
                workspace: None,
                unmap_workspace: None,
            };
            let listed = out.join("generated.rs");
            let stored = paths.norm_input(listed.to_str().unwrap()).into_owned();
            let sha = file_sha(&paths.resolve_input(&stored).unwrap()).unwrap();
            let k2 = level2_key(&k1, &[(stored.clone(), sha.clone())], &[]);
            (k1, stored, sha, k2)
        };
        let (k1_a, stored_a, sha_a, k2_a) = second_level(&mut a, 1);
        let (k1_b, stored_b, sha_b, k2_b) = second_level(&mut b, 2);
        // The same file but for the path: one first-level key, one name.
        assert_eq!(k1_a, k1_b);
        assert_eq!(stored_a, stored_b);
        assert!(stored_a.starts_with("$OUT_DIR") && stored_a.ends_with("generated.rs"), "{stored_a}");
        // But not the same bytes: no unit of the one is found from the other.
        assert_ne!(sha_a, sha_b);
        assert_ne!(k2_a, k2_b);
    }

    /// And an output that holds the path (`env!("OUT_DIR")` in a string, a
    /// generated constant) is not stored at all.
    #[test]
    #[cfg(unix)]
    fn output_that_holds_the_path_of_out_dir_is_not_stored() {
        let mut c = Checkout::new("out-dir-baked");
        let out = probed_out_dir(&mut c.f, 1, "pub fn generated() {}");
        assert!(out.starts_with(&c.f.paths.target_dir));
        assert_eq!(c.compile(&format!("const DIR: &str = \"{}\";", out.display()), ""), "output embeds the target directory");
        let store = Store::new(&c.f.ctx.store_root);
        assert_eq!(store.manifests(&c.key_in(&c.cmd, &c.root)).count(), 0);
        assert_eq!(c.compile("no path", ""), "stored");
        assert_eq!(store.manifests(&c.key_in(&c.cmd, &c.root)).count(), 1);
    }

    #[cfg(windows)]
    #[test]
    fn late_wrapper_does_not_recreate_finished_session() {
        let mut f = Fixture::new("finished-session");
        let session = f.dir.join("session");
        f.ctx.session = Some(session.clone());
        session_line(&f.ctx, "hit", "foo", 1, 0, "");
        assert!(!session.exists());
    }

    #[test]
    fn a_failure_of_forge_code_generation_falls_back_to_llvm() {
        let stderr = "{\"$message_type\":\"diagnostic\",\"message\":\"forge failed to compile foo.abc-cgu.0: register allocation failed: f: vreg %55 is live into the entry block\"}\n\
            error: could not compile `foo` (lib) due to 1 previous error\n";
        let f = Fixture::new("codegen-failure");
        let cmd = f.cmdline();
        let inv = parse_invocation(&cmd).unwrap();
        let marker = llvm_only_marker(&f.ctx, &inv);
        note_backend_failure(&f.ctx, &inv, &marker, Some(101), stderr.as_bytes());
        assert_eq!(marker_reason(&marker), "forge failed to compile foo.abc-cgu.0: register allocation failed: f: vreg %55 is live into the entry block");
        // An error of the crate itself is not the backend's.
        let other = Fixture::new("crate-error");
        let marker = llvm_only_marker(&other.ctx, &inv);
        note_backend_failure(&other.ctx, &inv, &marker, Some(1), b"{\"message\":\"mismatched types\"}\n");
        assert!(!marker.exists());
    }

    #[cfg(unix)]
    #[test]
    fn llvm_only_markers_are_private_and_never_written_through_a_link() {
        use std::os::unix::fs::{PermissionsExt, symlink};
        let stderr = b"{\"message\":\"forge failed to compile foo.abc-cgu.0: unsupported\"}\n";
        let reason = "forge failed to compile foo.abc-cgu.0: unsupported";
        let mode = |p: &Path| fs::symlink_metadata(p).unwrap().permissions().mode() & 0o777;
        let f = Fixture::new("private-markers");
        let cmd = f.cmdline();
        let inv = parse_invocation(&cmd).unwrap();
        let marker = llvm_only_marker(&f.ctx, &inv);
        let llvm_only = marker.parent().unwrap();

        // A fresh store's: in a private directory, private itself.
        note_backend_failure(&f.ctx, &inv, &marker, Some(101), stderr);
        assert_eq!(marker_reason(&marker), reason);
        assert_eq!(mode(llvm_only), 0o700);
        assert_eq!(mode(&marker), 0o600);

        // A link planted where the marker goes is replaced: neither the file
        // it names nor a missing one is written.
        let victim = f.dir.join("victim");
        fs::write(&victim, "kept").unwrap();
        let missing = f.dir.join("missing");
        for target in [&victim, &missing] {
            fs::remove_file(&marker).unwrap();
            symlink(target, &marker).unwrap();
            note_backend_failure(&f.ctx, &inv, &marker, Some(101), stderr);
            assert!(fs::symlink_metadata(&marker).unwrap().is_file(), "{}", target.display());
            assert_eq!(mode(&marker), 0o600);
            assert_eq!(marker_reason(&marker), reason);
        }

        // The same for the markers of proc-macros given back to LLVM...
        fs::remove_file(&marker).unwrap();
        symlink(&missing, &marker).unwrap();
        let done = demote_host_macros(&f.ctx, &[HostRecord::of(&inv, Some(&marker))], "why");
        assert_eq!(done.markers, [marker.file_name().unwrap().to_string_lossy()]);
        assert!(fs::symlink_metadata(&marker).unwrap().is_file());
        assert_eq!(mode(&marker), 0o600);
        assert_eq!(marker_reason(&marker), "why");

        // ... and their log, which is appended to, never through a link.
        let log = host_log(&f.ctx.store_root, &f.ctx.rustc_id, &f.ctx.backend_id);
        assert_eq!(fs::read_to_string(&log).unwrap(), "foo\twhy\n");
        assert_eq!(mode(&log), 0o600);
        fs::remove_file(&log).unwrap();
        symlink(&victim, &log).unwrap();
        host_log_append(&f.ctx, "foo\twhy\n");
        assert_eq!(fs::read_to_string(&victim).unwrap(), "kept");
        assert!(!missing.exists());

        // Nor through a link to a directory in place of the markers'.
        let elsewhere = f.dir.join("elsewhere");
        fs::create_dir(&elsewhere).unwrap();
        fs::remove_dir_all(llvm_only).unwrap();
        symlink(&elsewhere, llvm_only).unwrap();
        note_backend_failure(&f.ctx, &inv, &marker, Some(101), stderr);
        host_log_append(&f.ctx, "foo\twhy\n");
        assert_eq!(fs::read_dir(&elsewhere).unwrap().count(), 0);
    }

    #[test]
    fn assembly_the_system_assembler_rejects_falls_back_to_llvm() {
        let stderr = "{\"$message_type\":\"diagnostic\",\"message\":\"forge failed to compile foo.abc-cgu.0: the system assembler failed on its assembly (foo.abc-cgu.0.rcgu.asm.s):\\nfoo.s:3:5: error: unknown token in expression\\n\"}\n\
            error: could not compile `foo` (lib) due to 1 previous error\n";
        let f = Fixture::new("assembler-failure");
        let cmd = f.cmdline();
        let inv = parse_invocation(&cmd).unwrap();
        let marker = llvm_only_marker(&f.ctx, &inv);
        note_backend_failure(&f.ctx, &inv, &marker, Some(101), stderr.as_bytes());
        assert!(marker_reason(&marker).starts_with("forge failed to compile foo.abc-cgu.0: the system assembler failed"));
    }

    #[test]
    fn an_assembler_that_cannot_start_falls_back_to_llvm() {
        let stderr = "{\"$message_type\":\"diagnostic\",\"message\":\"forge failed to compile foo.abc-cgu.0: cannot run the system assembler: No such file or directory (os error 2)\"}\n\
            error: could not compile `foo` (lib) due to 1 previous error\n";
        let f = Fixture::new("assembler-launch-failure");
        let cmd = f.cmdline();
        let inv = parse_invocation(&cmd).unwrap();
        let marker = llvm_only_marker(&f.ctx, &inv);
        note_backend_failure(&f.ctx, &inv, &marker, Some(101), stderr.as_bytes());
        assert_eq!(marker_reason(&marker), "forge failed to compile foo.abc-cgu.0: cannot run the system assembler: No such file or directory (os error 2)");
    }

    #[test]
    fn the_first_panic_of_the_plugin_is_the_reason_of_a_fallback() {
        let stderr = "{\"$message_type\":\"diagnostic\",\"message\":\"unused\"}\n\
            \nthread '<unnamed>' (139184714) panicked at crates/forge-opt/src/lib.rs:390:13:\n\
            forge-opt: pass `jump_thread` produced invalid IR: verifier error in f: i1 in block2 uses v8\n\
            func @f(i64) local {\nstack backtrace:\n\
            thread 'lto cgu.00' (139184709) panicked at crates/forge-opt/src/inline.rs:748:9:\n\
            a scoped thread panicked\n\
            error: the compiler unexpectedly panicked. This is a bug\n";
        assert_eq!(
            panic_message(stderr).as_deref(),
            Some("crates/forge-opt/src/lib.rs:390:13: forge-opt: pass `jump_thread` produced invalid IR: verifier error in f: i1 in block2 uses v8")
        );
        assert_eq!(panic_message("error: linking with `cc` failed\n"), None);
        // A long message is cut, and the reason stays on one line.
        let long = format!("thread 'rustc' panicked at a.rs:1:2:\n{}\nmore\n", "x".repeat(1000));
        let p = panic_message(&long).unwrap();
        assert!(p.starts_with("a.rs:1:2: xxx") && p.ends_with("...") && p.len() < 330 && !p.contains('\n'), "{p}");

        // The marker keeps it, and the session log of a later build has it.
        let mut f = Fixture::new("panic-reason");
        let session = f.dir.join("session");
        fs::File::create_new(&session).unwrap();
        f.ctx.session = Some(session.clone());
        let cmd = f.cmdline();
        let inv = parse_invocation(&cmd).unwrap();
        let marker = llvm_only_marker(&f.ctx, &inv);
        note_backend_failure(&f.ctx, &inv, &marker, Some(101), stderr.as_bytes());
        let reason = marker_reason(&marker);
        assert!(reason.starts_with("the backend panicked at crates/forge-opt/src/lib.rs:390:13: forge-opt: pass `jump_thread`"), "{reason}");
        let log = fs::read_to_string(&session).unwrap();
        assert_eq!(log, format!("fallback\tfoo\t0\t0\t{reason}\n"));
    }

    #[test]
    fn failures_are_told_from_what_rustc_prints() {
        let failing: [&[u8]; 6] = [
            br#"{"$message_type":"diagnostic","message":"mismatched types","code":{"code":"E0308","explanation":null},"level":"error","spans":[]}"#,
            br#"{"$message_type":"diagnostic","message":"forge failed to compile foo.abc-cgu.0: unsupported","code":null,"level":"error","spans":[]}"#,
            br#"{"$message_type":"diagnostic","message":"the compiler unexpectedly panicked","code":null,"level":"error: internal compiler error","spans":[]}"#,
            b"error[E0308]: mismatched types\n",
            b"thread 'rustc' (256330168) panicked at crates/rustc_codegen_forge/src/lib.rs:366:13:\n",
            b"thread '<unnamed>' panicked at src/lib.rs:1:1:\n",
        ];
        for line in failing {
            assert!(starts_failure(line), "{}", String::from_utf8_lossy(line));
        }
        let passing: [&[u8]; 7] = [
            br#"{"$message_type":"artifact","artifact":"/t/libfoo-abc.rmeta","emit":"metadata"}"#,
            // A warning: its children's levels come after its own.
            br#"{"$message_type":"diagnostic","message":"unused variable","code":null,"level":"warning","spans":[],"children":[{"message":"x","code":null,"level":"error","spans":[]}]}"#,
            // What a message says is escaped.
            br#"{"$message_type":"diagnostic","message":"say \"level\":\"error\"","code":null,"level":"warning","spans":[]}"#,
            br#"{"$message_type":"future_incompat","future_incompat_report":[]}"#,
            b"warning: unused variable: `x`\n",
            b"  thread 'rustc' panicked at a.rs:1:1:\n",
            b"\n",
        ];
        for line in passing {
            assert!(!starts_failure(line), "{}", String::from_utf8_lossy(line));
        }
    }

    /// The fake rustc of the tests below: `/bin/sh -c <script>`.
    #[cfg(unix)]
    fn sh(script: &str) -> (Vec<String>, Vec<String>) {
        (vec!["/bin/sh".into()], vec!["-c".into(), script.into()])
    }

    #[cfg(unix)]
    #[test]
    fn what_follows_a_failure_waits_and_what_cargo_has_is_not_passed_on_again() {
        let artifact = r#"{"$message_type":"artifact","artifact":"x.rmeta","emit":"metadata"}"#;
        let warning = r#"{"$message_type":"diagnostic","message":"w","code":null,"level":"warning"}"#;
        let script = format!("printf '%s\\n' '{artifact}' '{warning}' '' \"thread 'rustc' (7) panicked at a.rs:1:2:\" boom >&2; exit 101");
        let (compiler, args) = sh(&script);
        let run = |forward: &mut Forward| run_rustc(&compiler, &args, &[], None, false, None, None, None, forward, |_| {}, |_| {}).unwrap();
        // From the empty line before the panic on.
        let mut forward = Forward { hold_failure: true, ..Forward::default() };
        let (exit, stderr, _) = run(&mut forward);
        assert_eq!(exit.code, Some(101));
        let held = forward.held.clone().unwrap();
        assert_eq!(held, Held { from: artifact.len() + warning.len() + 2, passed: vec![] });
        assert_eq!(held.told(&stderr).collect::<Vec<_>>(), [format!("{artifact}\n").as_bytes(), format!("{warning}\n").as_bytes()]);
        assert_eq!(held.kept(&stderr), b"\nthread 'rustc' (7) panicked at a.rs:1:2:\nboom\n");
        // A unit that is not retried holds nothing back.
        let mut forward = Forward::default();
        assert_eq!(run(&mut forward).1, stderr);
        assert_eq!(forward.held, None);
        // An empty line not followed by a failure goes on.
        let (compiler, args) = sh("printf '%s\\n' a '' b >&2");
        let mut forward = Forward { hold_failure: true, ..Forward::default() };
        let (exit, stderr, _) = run_rustc(&compiler, &args, &[], None, false, None, None, None, &mut forward, |_| {}, |_| {}).unwrap();
        assert_eq!((exit.code, forward.held.clone(), stderr.as_slice()), (Some(0), None, b"a\n\nb\n".as_slice()));
        // Held back or not, the metadata goes on as it comes: a proc-macro
        // that prints `error` does not keep cargo from starting the
        // dependents. What follows it waits, as the line before it does.
        let noisy = "error: printed by a proc-macro";
        let (compiler, args) = sh(&format!("printf '%s\\n' '{noisy}' '{artifact}' '{warning}' >&2"));
        let mut forward = Forward { hold_failure: true, ..Forward::default() };
        let mut passed = Vec::new();
        let (exit, stderr, _) = run_rustc(&compiler, &args, &[], None, false, None, None, None, &mut forward, |line| passed.push(line.to_vec()), |_| {}).unwrap();
        assert_eq!(exit.code, Some(0));
        assert_eq!(passed, [format!("{artifact}\n").into_bytes()]);
        let held = forward.held.clone().unwrap();
        let at = noisy.len() + 1;
        assert_eq!((held.from, held.passed.len()), (0, 1));
        assert_eq!(held.passed[0], at..at + artifact.len() + 1);
        assert_eq!(held.told(&stderr).collect::<Vec<_>>(), [format!("{artifact}\n").as_bytes()]);
        assert_eq!(held.kept(&stderr), format!("{noisy}\n{warning}\n").into_bytes());
        // A retry's metadata and dep-info, in a directory of its own, do not
        // go on: cargo has the metadata it started the dependents with.
        let own = r#"{"$message_type":"artifact","artifact":"/own/x.rmeta","emit":"metadata"}"#;
        let own_d = r#"{"$message_type":"artifact","artifact":"/own/x.d","emit":"dep-info"}"#;
        let rlib = r#"{"$message_type":"artifact","artifact":"/out/x.rlib","emit":"link"}"#;
        let (compiler, args) = sh(&format!("printf '%s\\n' '{own_d}' '{own}' '{rlib}' >&2"));
        let mut forward = Forward { hidden: Some(Path::new("/own")), ..Forward::default() };
        let mut passed = Vec::new();
        let (_, stderr, _) = run_rustc(&compiler, &args, &[], None, false, None, None, None, &mut forward, |line| passed.push(line.to_vec()), |_| {}).unwrap();
        assert_eq!(passed, [format!("{rlib}\n").into_bytes()]);
        assert_eq!(stderr, format!("{own_d}\n{own}\n{rlib}\n").into_bytes());
        // A retry's: the lines cargo has are counted off, once each.
        let first = format!("{artifact}\n{warning}\n{warning}\n");
        let mut forward = Forward::default();
        for line in first.as_bytes().split_inclusive(|&b| b == b'\n') {
            *forward.seen.entry(line).or_default() += 1;
        }
        let (compiler, args) = sh(&format!("printf '%s\\n' '{artifact}' '{warning}' new >&2"));
        run_rustc(&compiler, &args, &[], None, false, None, None, None, &mut forward, |_| {}, |_| {}).unwrap();
        let left = format!("{warning}\n");
        assert_eq!(forward.seen, HashMap::from([(left.as_bytes(), 1)]));
    }

    /// A unit Forge compiles, with a fake rustc whose script `script` is
    /// run; what it did is in `calls` (`__FORGE_LLVM_CODEGEN` on each run).
    #[cfg(unix)]
    struct RetryCase {
        f: Fixture,
        calls: PathBuf,
        session: PathBuf,
        out: String,
    }

    #[cfg(unix)]
    impl RetryCase {
        fn new(name: &str) -> RetryCase {
            let mut f = Fixture::new(name);
            let session = f.dir.join("session");
            fs::File::create_new(&session).unwrap();
            f.ctx.session = Some(session.clone());
            let calls = f.dir.join("calls");
            let out = f.paths.out_dir.clone();
            RetryCase { f, calls, session, out }
        }

        /// The script: writes the metadata (`meta`, `retry_meta` when LLVM
        /// compiles) where `--emit` says, then fails as `failure` says unless
        /// LLVM compiles. A retry leaves a hard link to the metadata of the
        /// first attempt (`before`), and its arguments (`retry-args`).
        fn script(&self, failure: &str, retry_meta: &str) -> String {
            let (out, calls, dir) = (&self.out, self.calls.display(), self.f.dir.display());
            format!(
                r#"echo "${{__FORGE_LLVM_CODEGEN:-0}}" >> {calls}
                if [ "${{__FORGE_LLVM_CODEGEN:-0}}" = 1 ]; then meta='{retry_meta}'; else meta=meta; fi
                rmeta={out}/libfoo-abc.rmeta
                for arg in "$0" "$@"; do case $arg in --emit=metadata=*) rmeta=${{arg#--emit=metadata=}}; rmeta=${{rmeta%%,*}} ;; esac; done
                if [ "${{__FORGE_LLVM_CODEGEN:-0}}" = 1 ]; then ln -f {out}/libfoo-abc.rmeta {dir}/before; printf '%s\n' "$0" "$@" > {dir}/retry-args; fi
                printf '%s' "$meta" > "$rmeta"
                printf '{{"$message_type":"artifact","artifact":"%s","emit":"metadata"}}\n' "$rmeta" >&2
                printf '%s\n' '{{"$message_type":"diagnostic","message":"unused variable","code":null,"level":"warning"}}' >&2
                if [ "${{__FORGE_LLVM_CODEGEN:-0}}" != 1 ] && [ -n '{failure}' ]; then printf '%s\n' '{failure}' >&2; exit 101; fi
                printf rlib > {out}/libfoo-abc.rlib
                printf '%s\n' '{{"$message_type":"artifact","artifact":"{out}/libfoo-abc.rlib","emit":"link"}}' >&2"#
            )
        }

        /// Compiles the unit with `ctx`'s settings: its exit code, and the
        /// value of `__FORGE_LLVM_CODEGEN` in each rustc it ran.
        fn compile(&self, ctx: &Ctx, script: &str) -> (i32, String) {
            self.compile_with(ctx, script, &[])
        }

        /// [`RetryCase::compile`], with these arguments after the script's.
        fn compile_with(&self, ctx: &Ctx, script: &str, extra: &[String]) -> (i32, String) {
            let _ = fs::remove_file(&self.calls);
            let cmd = self.f.cmdline();
            let inv = parse_invocation(&cmd).unwrap();
            let marker = llvm_only_marker(ctx, &inv);
            let store = Store::new(&ctx.store_root);
            let unit = Unit {
                llvm_only_marker: Some(&marker),
                uses_forge: true,
                inline_retry: retries_inline(ctx, &inv, true),
                build_script: None,
                ctx,
                inv: &inv,
                paths: &self.f.paths,
                store: &store,
                k1: "k1-of-foo".into(),
                complete: true,
                sdkroot: None,
                clippy: false,
                incr: IncrementalPlan::default(),
                key_parts: None,
            };
            let (compiler, args) = sh(script);
            let code = unit.compile(&compiler, &args, extra, None, &HashMap::new());
            (code, fs::read_to_string(&self.calls).unwrap_or_default())
        }

        /// The arguments the retry was given after the script's.
        fn retry_args(&self) -> Vec<String> {
            fs::read_to_string(self.f.dir.join("retry-args")).unwrap().lines().map(str::to_owned).collect()
        }

        fn rmeta(&self) -> PathBuf {
            Path::new(&self.out).join("libfoo-abc.rmeta")
        }

        fn marker(&self, ctx: &Ctx) -> PathBuf {
            llvm_only_marker(ctx, &parse_invocation(&self.f.cmdline()).unwrap())
        }

        fn log(&self) -> String {
            fs::read_to_string(&self.session).unwrap()
        }
    }

    #[cfg(unix)]
    const UNSUPPORTED: &str = r#"{"$message_type":"diagnostic","message":"forge failed to compile foo.abc-cgu.0: unsupported","code":null,"level":"error"}"#;

    #[cfg(unix)]
    #[test]
    fn a_unit_the_backend_fails_on_is_compiled_with_llvm_in_the_same_call() {
        use std::os::unix::fs::MetadataExt;
        let c = RetryCase::new("llvm-retry");
        let (code, calls) = c.compile(&c.f.ctx, &c.script(UNSUPPORTED, "meta"));
        assert_eq!((code, calls.as_str()), (0, "0\n1\n"), "{}", c.log());
        // Recorded as before: the next builds give the unit to LLVM.
        let reason = "forge failed to compile foo.abc-cgu.0: unsupported";
        assert_eq!(marker_reason(&c.marker(&c.f.ctx)), reason);
        // The front-end says so, and runs cargo once: no `fallback` line.
        let log = c.log();
        assert!(log.starts_with(&format!("{LLVM_RETRY}\tfoo\t0\t0\t{reason}\nmiss\tfoo\t0\t")), "{log}");
        assert!(!log.contains("fallback"), "{log}");
        assert_eq!(fs::read(format!("{}/libfoo-abc.rlib", c.out)).unwrap(), b"rlib");
        // LLVM's outputs are not stored under the key of Forge's.
        assert!(Store::new(&c.f.ctx.store_root).manifests("k1-of-foo").next().is_none());
        // The metadata cargo was told about is the first attempt's file, as
        // it was: the retry wrote its own somewhere else, now removed.
        let (rmeta, before) = (fs::metadata(c.rmeta()).unwrap(), fs::metadata(c.f.dir.join("before")).unwrap());
        assert_eq!((rmeta.ino(), rmeta.mtime(), rmeta.mtime_nsec(), rmeta.nlink()), (before.ino(), before.mtime(), before.mtime_nsec(), 2));
        assert_eq!(fs::read(c.rmeta()).unwrap(), b"meta");
        let args = c.retry_args();
        let emit = args.iter().find_map(|a| a.strip_prefix("--emit=metadata=")).expect("the retry's metadata goes elsewhere");
        let (own, depinfo) = emit.split_once(",dep-info=").unwrap();
        assert_eq!(Path::new(own).file_name().unwrap(), "libfoo-abc.rmeta");
        assert_eq!(Path::new(depinfo).file_name().unwrap(), "foo-abc.d");
        assert_eq!(Path::new(own).parent(), Path::new(depinfo).parent());
        assert!(!Path::new(own).parent().unwrap().exists(), "{own}");
        // Nor does its id say that Forge compiled it: the crates compiled
        // against it from now on take its bytes.
        assert!(!id_file(&c.rmeta()).exists());
    }

    #[cfg(unix)]
    #[test]
    fn a_retry_s_incremental_directory_is_a_new_one_in_cargo_s() {
        let c = RetryCase::new("llvm-retry-incremental");
        let cargo_s = c.f.dir.join("proj/target/release/incremental");
        let (code, _) = c.compile_with(&c.f.ctx, &c.script(UNSUPPORTED, "meta"), &[format!("-Cincremental={}", cargo_s.display())]);
        assert_eq!(code, 0, "{}", c.log());
        let args = c.retry_args();
        let ours = args.iter().filter_map(|a| a.strip_prefix("-Cincremental=")).next_back().unwrap();
        let ours = Path::new(ours);
        assert_eq!(ours.parent(), Some(cargo_s.as_path()));
        assert!(ours.file_name().unwrap().to_str().unwrap().starts_with(FRESH_INCREMENTAL_PREFIX), "{}", ours.display());
        assert!(!ours.exists() && cargo_s.is_dir());
        // Forge's own fresh directory in it: the new one is next to it.
        let fresh = cargo_s.join(format!("{FRESH_INCREMENTAL_PREFIX}1-0"));
        let (code, _) = c.compile_with(&c.f.ctx, &c.script(UNSUPPORTED, "meta"), &["-C".into(), format!("incremental={}", fresh.display())]);
        assert_eq!(code, 0, "{}", c.log());
        let args = c.retry_args();
        let ours = args.iter().filter_map(|a| a.strip_prefix("-Cincremental=")).next_back().unwrap();
        assert_eq!(Path::new(ours).parent(), Some(cargo_s.as_path()));
        assert_ne!(Path::new(ours), fresh);
    }

    #[cfg(unix)]
    #[test]
    fn a_retry_that_writes_other_metadata_is_not_used() {
        let c = RetryCase::new("llvm-retry-other-meta");
        let (code, calls) = c.compile(&c.f.ctx, &c.script(UNSUPPORTED, "other"));
        assert_eq!((code, calls.as_str()), (101, "0\n1\n"));
        assert_eq!(fs::read(c.rmeta()).unwrap(), b"meta");
        // As without the retry: the front-end runs cargo again.
        let log = c.log();
        assert!(log.starts_with("fallback\tfoo\t0\t0\tforge failed to compile foo.abc-cgu.0: unsupported\n"), "{log}");
        assert!(!log.contains(LLVM_RETRY), "{log}");
        assert!(c.marker(&c.f.ctx).exists());
    }

    #[cfg(unix)]
    #[test]
    fn the_crate_s_own_errors_are_not_retried() {
        let c = RetryCase::new("llvm-retry-user-error");
        let error = r#"{"$message_type":"diagnostic","message":"mismatched types","code":{"code":"E0308","explanation":null},"level":"error"}"#;
        let (code, calls) = c.compile(&c.f.ctx, &c.script(error, "meta"));
        assert_eq!((code, calls.as_str()), (101, "0\n"));
        assert!(!c.marker(&c.f.ctx).exists());
        assert_eq!(c.log(), "");
    }

    #[cfg(unix)]
    #[test]
    fn no_llvm_fallback_fails_without_a_retry() {
        let c = RetryCase::new("llvm-retry-refused");
        let strict = Ctx { no_llvm_fallback: true, ..c.f.ctx.clone() };
        let (code, calls) = c.compile(&strict, &c.script(UNSUPPORTED, "meta"));
        assert_eq!((code, calls.as_str()), (101, "0\n"));
        assert!(!c.marker(&strict).exists());
        assert_eq!(c.log(), "refused\tfoo\t0\t0\tforge failed to compile foo.abc-cgu.0: unsupported\n");
    }

    #[cfg(unix)]
    #[test]
    fn host_macros_keep_the_inline_retry_for_target_code() {
        let c = RetryCase::new("llvm-retry-host");
        let host = Ctx { host_macros: true, ..c.f.ctx.clone() };
        // Target code the backend fails on: LLVM compiles it within the
        // same call, as without the option.
        let (code, calls) = c.compile(&host, &c.script(UNSUPPORTED, "meta"));
        assert_eq!((code, calls.as_str()), (0, "0\n1\n"), "{}", c.log());
        assert!(c.log().starts_with(&format!("{LLVM_RETRY}\tfoo\t")), "{}", c.log());
        // Not host code: its record must say who compiled it, and its
        // failures take two builds to sort out.
        let mac = c.f.cmdline().replace("-C panic=abort ", "").replace("--crate-type lib", "--crate-type proc-macro");
        let mac = parse_invocation(&mac).unwrap();
        assert!(mac.host_code(&host) && retries_inline(&c.f.ctx, &mac, true) && !retries_inline(&host, &mac, true));
    }

    #[cfg(unix)]
    #[test]
    fn a_unit_forge_compiles_runs_rustc_once() {
        let c = RetryCase::new("llvm-retry-happy");
        let (code, calls) = c.compile(&c.f.ctx, &c.script("", "meta"));
        assert_eq!((code, calls.as_str()), (0, "0\n"));
        assert!(!c.marker(&c.f.ctx).exists());
        let log = c.log();
        assert!(log.starts_with("miss\tfoo\t") && !log.contains(LLVM_RETRY), "{log}");
        assert!(id_file(&c.rmeta()).exists());
    }

    #[test]
    fn only_a_retry_gives_the_plugin_its_llvm_switch() {
        // Not passed on from the environment: LLVM's code would be stored
        // under the keys of Forge's.
        let (cmd, _) = command(&["rustc".into()], &[], &[], None, false);
        assert!(cmd.get_envs().any(|(name, value)| name == LLVM_CODEGEN_ENV && value.is_none()));
    }

    #[test]
    fn a_retry_starts_from_clean_outputs_and_a_new_incremental_directory() {
        let f = Fixture::new("llvm-retry-cleanup");
        let cmd = f.cmdline();
        let inv = parse_invocation(&cmd).unwrap();
        let out = Path::new(&f.paths.out_dir);
        let left = ["libfoo-abc.forge-lto", "foo-abc.foo.1a2b3c-cgu.0.rcgu.o", "foo-abc.foo.1a2b3c-cgu.1.rcgu.bc"];
        let kept = ["foo-abc.d", "libfoo-abc.rlib", "libfoo-abc.rmeta", "foo-abcd.x.rcgu.o", "libdep-1.rmeta"];
        for name in left.iter().chain(&kept) {
            fs::write(out.join(name), b"x").unwrap();
        }
        remove_partial_outputs(&inv);
        for name in left {
            assert!(!out.join(name).exists(), "{name}");
        }
        for name in kept {
            assert!(out.join(name).exists(), "{name}");
        }
        let args = |a: &[&str]| a.iter().map(|s| s.to_string()).collect::<Vec<_>>();
        let i = Some(PathBuf::from("/i"));
        for set in [&["-C", "incremental=/i"][..], &["-Cincremental=/i"], &["--codegen", "incremental=/i"], &["--codegen=incremental=/i"]] {
            assert_eq!(incremental_dir(&args(set)), i, "{set:?}");
        }
        for unset in [&["-C", "opt-level=3"][..], &["-Copt-level=3", "incremental=/i"], &[]] {
            assert_eq!(incremental_dir(&args(unset)), None, "{unset:?}");
        }
        // The last one is rustc's.
        assert_eq!(incremental_dir(&args(&["-Cincremental=/x", "-C", "incremental=/i"])), i);
        // Cargo's response file.
        let file = f.dir.join("args");
        fs::write(&file, "--crate-name\nfoo\n-C\nincremental=/i\n").unwrap();
        assert_eq!(incremental_dir(&[format!("@{}", file.display())]), i);
        fs::write(&file, "--crate-name\nfoo\n").unwrap();
        assert_eq!(incremental_dir(&[format!("@{}", file.display())]), None);
        // The report of a panic, as rustc names it.
        let said = b"error: the compiler unexpectedly panicked. This is a bug\n\n\
            note: please attach the file at `/w/dep/rustc-ice-2026-12-11T17_55_01-34159.txt` to your bug report\n";
        assert_eq!(ice_report(said), Some(PathBuf::from("/w/dep/rustc-ice-2026-12-11T17_55_01-34159.txt")));
        assert_eq!(ice_report(b"note: see `/w/notes.txt` and rustc-ice-x\n"), None);
        assert_eq!(ice_report(b"warning: unused\n"), None);
    }

    #[test]
    fn only_libraries_no_host_code_links_go_without_native_code() {
        let out = if cfg!(windows) { "C:/t/deps" } else { "/t/deps" };
        let base = format!("--crate-name foo --edition=2021 src/lib.rs --emit=dep-info,metadata,link -C opt-level=3 -C metadata=abc -C extra-filename=-abc --out-dir {out}");
        let lib = format!("{base} --crate-type lib --target aarch64-apple-darwin");
        let lib = parse_invocation(&lib).unwrap();
        // Under the automatic whole-program mode, or profile-driven LTO with
        // explicit `FORGE_LAZY_LIBS=1`, and not when turned off.
        assert!(lib.deferred_side_with(Some("auto"), None) && lib.plain_library(true));
        assert!(lib.deferred_side_with(Some("1"), Some("1")));
        assert!(!lib.deferred_side_with(Some("1"), None));
        assert!(!lib.deferred_side_with(Some("1"), Some("0")));
        assert!(!lib.deferred_side_with(Some("0"), Some("1")));
        assert!(!lib.deferred_side_with(None, Some("1")));
        assert!(!lib.deferred_side_with(None, None));
        assert!(!lib.deferred_side_with(Some("auto"), Some("0")));
        assert!(!lib.plain_library(false), "a unit LLVM compiles");
        // Without `--target` the library may be shared with proc-macros
        // and build scripts, unless it aborts on panics (they never do).
        let shared = format!("{base} --crate-type lib");
        let shared = parse_invocation(&shared).unwrap();
        assert!(!shared.deferred_side_with(Some("auto"), None));
        assert!(!shared.deferred_side_with(Some("1"), Some("1")));
        let aborts = format!("{base} --crate-type lib -C panic=abort");
        let aborts = parse_invocation(&aborts).unwrap();
        assert!(aborts.deferred_side_with(Some("auto"), None) && aborts.plain_library(true));
        assert!(aborts.deferred_side_with(Some("1"), Some("1")));
        // Every other form of a library keeps its code, and so do tests.
        for types in ["cdylib", "staticlib", "dylib", "proc-macro", "bin", "cdylib --crate-type rlib", "lib,staticlib"] {
            let cmd = format!("{base} --crate-type {types} --target aarch64-apple-darwin");
            assert!(!parse_invocation(&cmd).unwrap().plain_library(true), "{types}");
        }
        assert!(!parse_invocation(&format!("{base} --crate-type lib --test --target aarch64-apple-darwin")).unwrap().plain_library(true));
        assert!(!parse_invocation(&format!("{base} --target aarch64-apple-darwin")).unwrap().plain_library(true), "an executable");

        // With one output directory per unit, the shared libraries too:
        // what a unit LLVM links can reach is read from its command line.
        let dir = std::env::temp_dir().join(format!("forge-wrapper-deferred-test-{}", std::process::id()));
        let unit = |name: &str| dir.join(format!("release/build/{name}/0123/out"));
        for name in ["a", "b", "c", "mac"] {
            fs::create_dir_all(unit(name)).unwrap();
        }
        let per_unit = |name: &str, rest: &str| {
            format!("--crate-name {name} --edition=2021 src/lib.rs --emit=dep-info,metadata,link -C opt-level=3 -C metadata=abc -C extra-filename=-abc --out-dir {} {rest}", unit(name).display())
        };
        let lib = per_unit("a", "--crate-type lib");
        let lib = parse_invocation(&lib).unwrap();
        assert!(lib.per_unit_dirs() && !shared.per_unit_dirs());
        assert!(lib.deferred_side_with(Some("auto"), None) && !lib.deferred_side_with(Some("auto"), Some("0")));
        assert!(lib.deferred_side_with(Some("1"), Some("1")) && !lib.deferred_side_with(Some("1"), None));
        // An actual stub with a missing sidecar must still cause a retry.
        // One symbol in an ar (GNU) symbol index.
        let mut table = vec![0, 0, 0, 1, 0, 0, 0, 0];
        table.extend_from_slice(b"___forge_deferred_native_code_b_1f\0");
        let mut archive = format!("!<arch>\n{:<16}{:<12}{:<6}{:<6}{:<8}{:<10}`\n", "/", 0, 0, 0, 644, table.len()).into_bytes();
        archive.extend_from_slice(&table);
        archive.push(b'\n');
        fs::write(unit("b").join("libb-abc.rlib"), archive).unwrap();
        fs::write(unit("c").join("libc-abc.rlib"), "!<arch>\n").unwrap();
        let ext = |name: &str| format!("--extern {name}={}/lib{name}-abc.rlib", unit(name).display());
        let dep = |name: &str| format!("-L dependency={}", unit(name).display());
        let mac_links_deferred = |rest: &str| {
            let cmd = per_unit("mac", &format!("--crate-type proc-macro {rest}"));
            parse_invocation(&cmd).unwrap().links_deferred()
        };
        assert!(!mac_links_deferred(&format!("{} {}", ext("a"), dep("c"))));
        assert!(mac_links_deferred(&ext("b")), "a direct dependency");
        assert!(mac_links_deferred(&format!("{} {}", ext("a"), dep("b"))), "a dependency of a dependency");
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn parses_a_cargo_invocation() {
        let f = Fixture::new("parse");
        let cmd = f.cmdline();
        let inv = parse_invocation(&cmd).unwrap();
        assert_eq!(inv.crate_name, "foo");
        assert_eq!(inv.crate_types, ["lib"]);
        assert_eq!(inv.emit, ["dep-info", "metadata", "link"]);
        assert_eq!(inv.extra_filename, "-abc");
        assert_eq!(inv.externs.len(), 1);
        assert!(inv.panic_abort && !inv.is_link() && inv.uncacheable.is_none());
        assert!(inv.uses_forge(&f.ctx));
        // Probes and version queries are not compilations.
        assert!(parse_invocation("-vV").is_none());
        assert!(parse_invocation("- --crate-name ___ --print=file-names --crate-type bin").is_none());
        // Incremental units are compiled but never stored.
        let inc = format!("{} -C incremental=/x/incremental", f.cmdline());
        let inc = parse_invocation(&inc).unwrap();
        assert_eq!(inc.uncacheable, Some("incremental"));
        // Metadata alone has nothing that depends on the previous builds.
        let check = inc_check(&f);
        let inv = parse_invocation(&check).unwrap();
        assert!(inv.is_check() && inv.uncacheable.is_none());
        assert_eq!(f.key_of(&check), f.key_of(&check.replace("/x/incremental", "/y/incremental")));
    }

    #[test]
    fn a_target_specification_file_is_in_the_key() {
        let f = Fixture::new("target-spec");
        let spec = f.dir.join("specs/my-target.json");
        fs::create_dir_all(spec.parent().unwrap()).unwrap();
        fs::write(&spec, "{\"arch\":\"x86_64\",\"data-layout\":\"e-m:e-p270:32:32\"}").unwrap();
        let line = format!("{} --target {}", f.cmdline(), spec.display());
        let key = f.key_of(&line);
        // The same path with another specification is another target: its
        // contents are an input no dep-info lists.
        fs::write(&spec, "{\"arch\":\"aarch64\",\"data-layout\":\"e-m:e-p270:32:32\"}").unwrap();
        assert_ne!(key, f.key_of(&line));
    }

    fn inc_check(f: &Fixture) -> String {
        format!("-C incremental=/x/incremental {}", f.cmdline().replace("dep-info,metadata,link", "dep-info,metadata"))
    }

    #[test]
    fn splits_clippy_driver_from_rustc() {
        let exe = std::env::consts::EXE_SUFFIX;
        let (driver, rustc) = (format!("/tc/bin/clippy-driver{exe}"), format!("/tc/bin/rustc{exe}"));
        let f = Fixture::new("clippy-split");
        let line = args(&f.cmdline());
        let with = |programs: &[&String]| programs.iter().copied().chain(&line).cloned().collect::<Vec<_>>();

        let argv = with(&[&driver, &rustc]);
        let (compiler, rest) = split_compiler(&argv).unwrap();
        assert_eq!(compiler, [driver.clone(), rustc.clone()]);
        assert_eq!(rest, line);
        let inv = Invocation::parse(rest.iter().map(String::as_str)).unwrap();
        assert_eq!(inv.crate_name, "foo");
        // Both programs run on a miss, in cargo's order.
        let (cmd, _) = command(compiler, rest, &["--extra".into()], None, false);
        assert_eq!(cmd.get_program(), driver.as_str());
        let ran: Vec<_> = cmd.get_args().map(|a| a.to_str().unwrap()).collect();
        assert_eq!(ran[0], rustc);
        assert_eq!(ran[1], "--crate-name");
        assert_eq!(*ran.last().unwrap(), "--extra");

        // A plain rustc, a driver without rustc, and cargo's argument file.
        let argv = with(&[&rustc]);
        assert_eq!(split_compiler(&argv).unwrap(), (&argv[..1], &argv[1..]));
        let argv = with(&[&driver]);
        assert_eq!(split_compiler(&argv).unwrap(), (&argv[..1], &argv[1..]));
        let argv = [driver.clone(), rustc.clone(), "@args".to_string()];
        assert_eq!(split_compiler(&argv).unwrap(), (&argv[..2], &argv[2..]));
        assert!(split_compiler(&[]).is_none());
        // Only clippy-driver takes a compiler as its first argument.
        let argv = with(&[&rustc, &rustc]);
        assert_eq!(split_compiler(&argv).unwrap().0.len(), 1);
        assert!(is_clippy_driver(&driver) && !is_clippy_driver(&rustc));
        assert!(!is_clippy_driver("/tc/bin/clippy-driver-old"));
        assert_eq!(is_clippy_driver("Clippy-Driver.EXE"), cfg!(windows));

        // Any other RUSTC_WORKSPACE_WRAPPER is the same chain, even named rustc,
        // and is opaque: not stored and not probe-cached.
        for wrapper in [format!("/tc/bin/my-wrapper{exe}"), format!("/tc/.cargo/rustc{exe}")] {
            let argv = with(&[&wrapper, &rustc]);
            let (compiler, rest) = split_compiler(&argv).unwrap();
            assert_eq!(compiler, [wrapper.clone(), rustc.clone()]);
            assert_eq!(rest, line);
            assert!(is_wrapper_invocation(&argv));
            assert!(opaque_wrapper(compiler) && !probe_cacheable(compiler));
            let (cmd, _argfile) = command(compiler, rest, &["--extra".into()], None, false);
            assert_eq!(cmd.get_program(), wrapper.as_str());
            let ran: Vec<_> = cmd.get_args().map(|a| a.to_string_lossy().into_owned()).collect();
            assert_eq!(ran[0], rustc);
            assert_eq!(*ran.last().unwrap(), "--extra");
            let argv = [wrapper.clone(), rustc.clone(), "@args".to_string()];
            assert_eq!(split_compiler(&argv).unwrap().0.len(), 2);
        }
        // Not a wrapper without compiler flags, or with the same program twice.
        let wrapper = format!("/tc/bin/my-wrapper{exe}");
        let argv = [wrapper.clone(), rustc.clone()];
        assert_eq!(split_compiler(&argv).unwrap().0.len(), 1);
        let argv = [wrapper.clone(), rustc.clone(), "src/lib.rs".to_string()];
        assert_eq!(split_compiler(&argv).unwrap().0.len(), 1);
        // The plain compiler is probe-cached; clippy is not.
        let argv = with(&[&rustc]);
        let (compiler, _) = split_compiler(&argv).unwrap();
        assert!(!opaque_wrapper(compiler) && probe_cacheable(compiler));
        let argv = with(&[&driver, &rustc]);
        let (compiler, _) = split_compiler(&argv).unwrap();
        assert!(!opaque_wrapper(compiler) && !probe_cacheable(compiler));
        assert!(is_rustc_program(&rustc) && !is_rustc_program(&driver));
        assert!(!is_rustc_program("/tc/bin/rustc.exe.bak"));
        assert_eq!(is_rustc_program("Rustc.EXE"), cfg!(windows));
    }

    #[test]
    fn clippy_key_changes_with_everything_clippy_reads() {
        let f = Fixture::new("clippy-key");
        let proj = f.dir.join("proj");
        let member = proj.join("member");
        let conf = f.dir.join("conf");
        fs::create_dir_all(&member).unwrap();
        fs::create_dir_all(&conf).unwrap();
        fs::write(member.join("Cargo.toml"), "[package]").unwrap();
        let driver = f.dir.join("clippy-driver");
        fs::write(&driver, "driver").unwrap();
        let line = inc_check(&f);
        let key = |line: &str, vars: &[(&str, &str)]| {
            let inv = parse_invocation(line).unwrap();
            clippy_key(Some(&driver), &inv, &proj, |name| match name {
                "CARGO_MANIFEST_DIR" => Some(member.clone().into_os_string()),
                _ => vars.iter().find(|(k, _)| *k == name).map(|(_, v)| OsString::from(v)),
            })
        };
        let base = key(&line, &[]).unwrap();
        assert_eq!(key(&line, &[]).unwrap(), base);
        let mut seen = HashSet::from([base.clone()]);
        let mut new = |k: Result<String, &'static str>| assert!(seen.insert(k.unwrap()));

        // The environment.
        new(key(&line, &[("CLIPPY_ARGS", "")]));
        new(key(&line, &[("CLIPPY_ARGS", "-Dwarnings__CLIPPY_HACKERY__")]));
        new(key(&line, &[("CLIPPY_ARGS", "-Wwarnings__CLIPPY_HACKERY__")]));
        let conf_dir = [("CLIPPY_CONF_DIR", conf.to_str().unwrap())];
        new(key(&line, &conf_dir));
        new(key(&line, &[("CLIPPY_DISABLE_DOCS_LINKS", "1")]));
        new(key(&line, &[("SYSROOT", "/other")]));

        // The configuration file: the nearest one, under either name.
        let root_file = proj.join("clippy.toml");
        fs::write(&root_file, "msrv = \"1.80\"").unwrap();
        new(key(&line, &[]));
        fs::write(&root_file, "msrv = \"1.81\"").unwrap();
        new(key(&line, &[]));
        let near = member.join(".clippy.toml");
        fs::write(&near, "msrv = \"1.80\"").unwrap();
        let shadowing = key(&line, &[]);
        new(shadowing.clone());
        fs::write(&root_file, "msrv = \"1.82\"").unwrap();
        assert_eq!(key(&line, &[]), shadowing);
        fs::write(member.join("clippy.toml"), "").unwrap();
        new(key(&line, &[]));
        for file in [&root_file, &near, &member.join("clippy.toml")] {
            fs::remove_file(file).unwrap();
        }
        assert_eq!(key(&line, &[]).unwrap(), base);
        fs::write(conf.join("clippy.toml"), "").unwrap();
        assert_eq!(key(&line, &[]).unwrap(), base);
        let from_conf = key(&line, &conf_dir);
        new(from_conf.clone());
        // CLIPPY_CONF_DIR replaces the package's directory.
        fs::write(&near, "msrv = \"1.80\"").unwrap();
        assert_eq!(key(&line, &conf_dir), from_conf);
        fs::remove_file(&near).unwrap();
        // Clippy prints where a link leads, and warns of a directory next
        // to the file it reads.
        #[cfg(unix)]
        for target in ["one.toml", "two.toml"] {
            fs::write(conf.join(target), "").unwrap();
            std::os::unix::fs::symlink(conf.join(target), &near).unwrap();
            new(key(&line, &[]));
            fs::remove_file(&near).unwrap();
        }
        fs::create_dir(conf.join(".clippy.toml")).unwrap();
        new(key(&line, &conf_dir));
        fs::remove_dir(conf.join(".clippy.toml")).unwrap();
        assert!(key(&line, &[("CLIPPY_CONF_DIR", "missing")]).is_err());

        // The manifest and the driver.
        fs::write(member.join("Cargo.toml"), "[package]\n[lints]").unwrap();
        new(key(&line, &[]));
        fs::write(&driver, "another driver").unwrap();
        new(key(&line, &[]));
        // Same size, same modification time, other contents.
        let modified = fs::metadata(&driver).unwrap().modified().unwrap();
        fs::write(&driver, "another drivel").unwrap();
        fs::File::options().write(true).open(&driver).unwrap().set_modified(modified).unwrap();
        new(key(&line, &[]));
        // rustup's proxy is not the driver.
        fs::write(f.dir.join(format!("rustup{}", std::env::consts::EXE_SUFFIX)), "another drivel").unwrap();
        assert!(key(&line, &[]).is_err());
        fs::remove_file(&driver).unwrap();
        assert!(key(&line, &[]).is_err());
    }

    #[test]
    fn lint_flags_are_in_the_key() {
        let f = Fixture::new("lint-flags");
        let line = inc_check(&f);
        let flags = [
            "", "-Wunused", "-W unused_variables", "-D unused", "-A unused", "-F unused", "--warn=unused_mut", "--deny=unused",
            "--allow=unused", "--forbid=unused", "--force-warn=unused", "--cap-lints=allow", "--cap-lints warn", "-Dwarnings",
        ];
        let keys: HashSet<_> = flags.iter().map(|flag| f.key_of(&format!("{line} {flag}"))).collect();
        assert_eq!(keys.len(), flags.len());
        assert_eq!(f.key_of(&format!("{line} -D unused")), f.key_of(&format!("{line} -Dunused")));
    }

    #[test]
    fn units_that_run_cargo_lints_are_not_stored() {
        for text in [
            "-Wclippy::cargo", "#![warn(clippy :: cargo)]", "clippy::wildcard-dependencies", "clippy::cargo_common_metadata",
            "#![warn(clippy /* comment */ :: cargo)]", "#![warn(clippy::/* a /* nested */ b */cargo)]",
            "#![warn(clippy // line\n :: // another */\n cargo)]", "#![warn(clippy::r#cargo)]", "#![warn(clippy::$lint)]",
            "const A: &str = \"/*\";\n#[warn(clippy/**/::cargo)]", "const A: &str = \"//\"; #[warn(clippy::cargo)]",
        ] {
            assert!(names_cargo_lint(text.as_bytes()), "{text}");
        }
        for text in ["", "-Wclippy::pedantic", "use cargo::core;", "clippy::all // cargo", "clippy /* ::cargo", "clippy::/* cargo */all", "clippy"] {
            assert!(!names_cargo_lint(text.as_bytes()), "{text}");
        }
        let f = Fixture::new("cargo-lints");
        let driver = f.dir.join("clippy-driver");
        fs::write(&driver, "").unwrap();
        let key = |line: &str, clippy_args: &str| {
            let inv = parse_invocation(line).unwrap();
            clippy_key(Some(&driver), &inv, &f.dir, |name| (name == "CLIPPY_ARGS").then(|| clippy_args.into()))
        };
        let line = inc_check(&f);
        assert!(key(&line, "-Wclippy::nursery").is_ok());
        assert_eq!(key(&line, "-Wclippy::cargo__CLIPPY_HACKERY__"), Err(CARGO_LINTS));
        assert_eq!(key(&format!("{line} --warn=clippy::multiple_crate_versions"), ""), Err(CARGO_LINTS));
    }

    #[test]
    fn a_response_file_in_clippy_args_is_not_cached() {
        let f = Fixture::new("clippy-response-file");
        let driver = f.dir.join("clippy-driver");
        fs::write(&driver, "").unwrap();
        let line = inc_check(&f);
        let key = |clippy_args: &str| {
            clippy_key(Some(&driver), &parse_invocation(&line).unwrap(), &f.dir, |name| (name == "CLIPPY_ARGS").then(|| clippy_args.into()))
        };
        for args in ["@flags", "@flags__CLIPPY_HACKERY__", "-Wunused__CLIPPY_HACKERY__@shell:flags__CLIPPY_HACKERY__"] {
            assert!(key(args).is_err(), "{args}");
        }
        assert!(key("--cfg=a@b__CLIPPY_HACKERY__").is_ok());
        assert!(clippy_key(None, &parse_invocation(&line).unwrap(), &f.dir, |_| None).is_err());
    }

    #[test]
    #[cfg(unix)]
    fn programs_are_found_as_the_system_finds_them() {
        use std::os::unix::fs::PermissionsExt;
        let f = Fixture::new("resolve-program");
        let write = |dir: &str, mode: u32| {
            let file = f.dir.join(dir).join("clippy-driver");
            fs::create_dir_all(file.parent().unwrap()).unwrap();
            fs::write(&file, "#!/bin/sh\n").unwrap();
            fs::set_permissions(&file, fs::Permissions::from_mode(mode)).unwrap();
            file
        };
        write("data", 0o644);
        let (one, two) = (write("one", 0o755), write("two", 0o755));
        let find = |dirs: &[&str]| resolve_program("clippy-driver", &f.dir, Some(std::env::join_paths(dirs).unwrap()));
        assert_eq!(find(&["missing", "data", "one", "two"]), Some(one.clone()));
        assert_eq!(find(&["two", "one"]), Some(two.clone()));
        assert_eq!(find(&["missing", "data"]), None);
        assert_eq!(resolve_program("clippy-driver", &f.dir, None), None);
        assert_eq!(resolve_program(two.to_str().unwrap(), &f.dir, None), Some(two));
        assert_eq!(resolve_program("./one/clippy-driver", &f.dir, None).unwrap().canonicalize().unwrap(), one.canonicalize().unwrap());
    }

    /// A rustc that reuses metadata of an earlier session, and reports it.
    #[test]
    #[cfg(unix)]
    fn reported_artifacts_are_stored_whatever_their_time() {
        use std::os::unix::fs::PermissionsExt;
        let f = Fixture::new("reported-artifacts");
        let source = f.dir.join("lib.rs");
        fs::write(&source, "").unwrap();
        let old = UNIX_EPOCH + std::time::Duration::from_secs(1_000_000_000);
        fs::File::options().write(true).open(&source).unwrap().set_modified(old).unwrap();
        let rustc = f.dir.join("rustc");
        let out = &f.paths.out_dir;
        let script = |reported: &str| {
            let text = format!(
                "#!/bin/sh\n[ \"$1\" = --ready ] && exit 0\necho 'foo: {source}\n\n{source}:' > '{out}/foo-abc.d'\n\
                 echo metadata > '{out}/libfoo-abc.rmeta'\ntouch -t 200109090146 '{out}/libfoo-abc.rmeta'\n\
                 echo '{{\"$message_type\":\"artifact\",\"artifact\":\"{out}/{reported}\",\"emit\":\"metadata\"}}' >&2\n",
                source = source.display(),
            );
            fs::write(&rustc, text).unwrap();
            fs::set_permissions(&rustc, fs::Permissions::from_mode(0o755)).unwrap();
            // A test thread that forks while the script is open for writing
            // keeps it busy (ETXTBSY) until that child execs.
            while let Err(e) = std::process::Command::new(&rustc).arg("--ready").status() {
                assert_eq!(e.raw_os_error(), Some(libc::ETXTBSY), "{e}");
                std::thread::sleep(std::time::Duration::from_millis(10));
            }
        };
        let line = inc_check(&f);
        let inv = parse_invocation(&line).unwrap();
        let store = Store::new(&f.ctx.store_root);
        let k1 = "a".repeat(64);
        let unit = Unit { llvm_only_marker: None, uses_forge: false, inline_retry: false, ctx: &f.ctx, inv: &inv, paths: &f.paths, store: &store, k1: k1.clone(), complete: true, build_script: None, sdkroot: None, clippy: false, incr: IncrementalPlan::default(), key_parts: None };
        let compiler = [rustc.to_str().unwrap().to_string()];

        // One that is not there makes the unit incomplete.
        script("libfoo-abc.other");
        assert_eq!(unit.compile(&compiler, &[], &[], None, &HashMap::new()), 0);
        assert_eq!(store.manifests(&k1).count(), 0);

        script("libfoo-abc.rmeta");
        assert_eq!(unit.compile(&compiler, &[], &[], None, &HashMap::new()), 0);
        let (path, mut m) = store.manifests(&k1).next().unwrap();
        assert_eq!(m.outputs.iter().map(|o| o.rel.as_str()).collect::<Vec<_>>(), ["libfoo-abc.rmeta"]);
        let rmeta = inv.out_dir.join("libfoo-abc.rmeta");
        assert!(fs::metadata(&rmeta).unwrap().modified().unwrap() < old + std::time::Duration::from_secs(2 * 86_400));
        fs::remove_file(&rmeta).unwrap();
        assert!(unit.restore(&k1, &path, &m).unwrap());
        assert_eq!(fs::read(&rmeta).unwrap(), b"metadata\n");

        // Nor is a manifest without it restored, with or without messages.
        m.outputs.clear();
        assert!(unit.restore(&k1, &path, &m).is_err());
        m.stderr = store.ingest_replay(b"").unwrap();
        assert!(unit.restore(&k1, &path, &m).is_err());
    }

    #[test]
    fn only_diagnostics_are_stored_with_their_rendering() {
        let f = Fixture::new("rendering");
        let line = f.cmdline();
        let key = |flags: &str| {
            let line = format!("{line} {flags}");
            rendered_key("k1", &parse_invocation(&line).unwrap())
        };
        let keys = ["", "--color=always", "--color=never", "--diagnostic-width=80", "--diagnostic-width 40"].map(key);
        assert_eq!(keys.iter().collect::<HashSet<_>>().len(), keys.len());
        assert_eq!(key("--color=always"), key("--color always"));
        assert!(is_quiet("") && is_quiet("{\"$message_type\":\"artifact\",\"artifact\":\"/a\"}\n"));
        assert!(!is_quiet("warning: unused\n") && !is_quiet("{\"$message_type\":\"diagnostic\"}\n"));
    }

    #[test]
    fn borrowed_arguments_keep_the_key_format_and_order() {
        let f = Fixture::new("borrowed-arguments");
        let dep = format!("priv:dep={}/libdep-1.rmeta", f.paths.out_dir);
        let mut argv = [
            "--crate-name", "widget", "--crate-type=lib,rlib", "src/a b.rs",
            "--emit=dep-info,metadata,link", "-C", "panic=abort", "-Cextra-filename=-abc",
            "--cfg=feature=\"δ\"", "--target", "aarch64-apple-darwin", "--out-dir", &f.paths.out_dir,
            "--extern", &dep, "--extern=nop", "-L", "dependency=/deps", "--color=always",
        ];
        let key = |inv: &Invocation<'_>| {
            level1_key(&f.ctx, inv, "/forge-fixture", &f.paths, &f.env, &["-Zthreads=4".into()], true)
        };
        let inv = Invocation::parse(argv).unwrap();
        assert_eq!(inv.crate_types, ["lib", "rlib"]);
        assert_eq!(inv.externs[0].spec, "priv:dep");
        assert_eq!(inv.dep_dirs, ["/deps"]);
        let (digest, complete, uncacheable, _) = key(&inv);
        assert_eq!(digest, "45f43425d6eb22aaea5ddb6d5dd682ab4ca8db93e7e6f448d1f1965aa2a6e7b8");
        assert!(!complete && uncacheable.is_none());
        argv[2] = "--crate-type=rlib,lib";
        assert_ne!(key(&Invocation::parse(argv).unwrap()).0, digest);
        assert!(Invocation::parse(["-δ"]).is_none());
        assert!(Invocation::parse(["@args"]).is_none());
        assert!(Invocation::parse(["--crate-name"]).is_none());
    }

    #[test]
    fn explicit_codegen_backend_is_not_replaced() {
        let f = Fixture::new("explicit-codegen-backend");
        let base = f.cmdline();
        for flag in [
            "-Zcodegen-backend=cranelift",
            "-Z codegen-backend=cranelift",
            "-Zcodegen_backend=cranelift",
            "-Z codegen_backend=cranelift",
        ] {
            let cmd = format!("{base} {flag}");
            let inv = parse_invocation(&cmd).unwrap();
            assert!(!inv.uses_forge(&f.ctx), "{flag}");
        }
        let cranelift = format!("{base} -Zcodegen-backend=cranelift");
        let llvm = format!("{base} -Zcodegen-backend=llvm");
        assert_ne!(f.key_of(&cranelift), f.key_of(&llvm));
    }

    #[test]
    fn backend_choice_keeps_host_code_on_llvm() {
        let f = Fixture::new("backend");
        let base = f.cmdline();
        let forge = |cmd: &str| parse_invocation(cmd).unwrap().uses_forge(&f.ctx);
        assert!(forge(&base));
        assert!(!forge(&base.replace("-C panic=abort", "")), "host code of a panic=abort build stays on LLVM");
        let unwinding = Ctx { unwind: true, ..f.ctx.clone() };
        let uw = |cmd: &str| parse_invocation(cmd).unwrap().uses_forge(&unwinding);
        assert!(uw(&base.replace("-C panic=abort", "")));
        assert!(!uw(&base.replace("--crate-type lib", "--crate-type proc-macro")));
        assert!(!forge(&base.replace("--crate-type lib", "--crate-type proc-macro")));
        assert!(forge(&format!("{base} --target x86_64-unknown-linux-gnu")));
        assert!(forge(&format!("{base} --target aarch64-unknown-linux-gnu")));
        let cross = Ctx { cross: true, ..unwinding };
        let android = format!("{base} --target aarch64-linux-android");
        assert!(parse_invocation(&android).unwrap().uses_forge(&cross));
        assert!(!parse_invocation(&base).unwrap().uses_forge(&cross));
        assert!(forge(&format!("{base} --target wasm32-wasip1")));
        assert!(forge(&format!("{base} --target wasm32-wasip1-threads")));
        assert!(forge(&format!("{base} --target wasm32-unknown-unknown")));
        assert!(forge(&format!("{base} --target wasm32-wasip2")));
        assert!(!forge(&format!("{base} --target wasm32-wasip3")));
        assert!(!forge(&format!("{base} --target riscv64gc-unknown-linux-gnu")));
        assert!(forge(&format!("{base} --target aarch64-apple-darwin")));
        let cb = base.replace("--crate-name foo", "--crate-name compiler_builtins");
        assert!(forge(&format!("{cb} --target aarch64-apple-darwin")));
        assert!(forge(&format!("{cb} --target x86_64-unknown-linux-gnu")));
        assert!(!forge(&format!("{cb} --target wasm32-unknown-unknown")));
        assert!(!forge(&format!("{cb} --target wasm32-wasip2")));
        assert!(!forge(&format!("{cb} --target wasm32-wasip1-threads")));
        assert!(is_experimental_windows("x86_64-pc-windows-gnu"));
        assert!(is_experimental_windows("x86_64-pc-windows-msvc"));
        assert!(!is_experimental_windows("aarch64-apple-darwin"));
        assert!(!forge(&base.replace("dep-info,metadata,link", "dep-info,metadata")), "check builds generate no code");
    }

    #[test]
    fn wasm_default_panic_abort_uses_forge_and_explicit_unwind_gates() {
        let f = Fixture::new("wasm-unwind");
        let ctx = Ctx { cross: true, unwind: true, ..f.ctx.clone() };
        let strict = Ctx { no_llvm_fallback: true, ..ctx.clone() };
        for target in ["wasm32-wasip1", "wasm32-wasip1-threads", "wasm32-wasip2", "wasm32-unknown-unknown"] {
            let abort = format!("{} --target {target}", f.cmdline());
            let default = abort.replace("-C panic=abort", "");
            // All four wasm32 targets default to panic = "abort" in rustc.
            let default_inv = parse_invocation(&default).unwrap();
            assert_eq!(default_inv.explicit_panic, None);
            assert!(default_inv.uses_forge(&ctx), "{default}");
            assert_eq!(default_inv.refused(&strict), None, "{default}");
            // Explicit abort / immediate-abort stays on Forge.
            assert!(parse_invocation(&abort).unwrap().uses_forge(&ctx));
            assert!(parse_invocation(&format!("{abort} -Cpanic=immediate-abort")).unwrap().uses_forge(&ctx));
            assert!(parse_invocation(&format!("{default} -Cpanic=immediate-abort")).unwrap().uses_forge(&ctx));
            // Explicit -C panic=unwind overridden back to abort stays on Forge.
            for back in ["-Cpanic=abort", "-Cpanic=immediate-abort"] {
                let cmd = format!("{default} -Cpanic=unwind {back}");
                let inv = parse_invocation(&cmd).unwrap();
                assert!(inv.uses_forge(&ctx), "{cmd}");
                assert_eq!(inv.refused(&strict), None, "{cmd}");
            }
            // Explicit -C panic=unwind without exception handling falls back to LLVM.
            for unwind_cmd in [format!("{default} -Cpanic=unwind"), format!("{abort} -Cpanic=unwind")] {
                let inv = parse_invocation(&unwind_cmd).unwrap();
                assert_eq!(inv.explicit_panic, Some("unwind"));
                assert!(!inv.uses_forge(&ctx), "{unwind_cmd}");
                assert!(inv.refused(&strict).is_some_and(|why| why.starts_with("would be compiled with LLVM, as it unwinds")), "{unwind_cmd}");
            }
        }
    }

    /// wasm32 code that unwinds is Forge's with WebAssembly exception
    /// handling (`try_table`), and LLVM's without: the feature as the
    /// unit's flags leave it, the last mention winning.
    #[test]
    fn wasm_unwind_uses_forge_with_exception_handling() {
        let f = Fixture::new("wasm-unwind-eh");
        let ctx = Ctx { cross: true, unwind: true, ..f.ctx.clone() };
        let strict = Ctx { no_llvm_fallback: true, ..ctx.clone() };
        let eh = |flags: &str| wasm_exception_handling(flags.split_whitespace().map(|option| ("-C", option)));
        assert!(!eh(""));
        assert!(eh("target-feature=+exception-handling"));
        assert!(eh("target_feature=+simd128,+exception-handling"));
        assert!(eh("target-cpu=bleeding-edge"));
        assert!(eh("target-cpu=bleeding-edge target-cpu=generic target-feature=+exception-handling"));
        assert!(!eh("target-cpu=bleeding-edge target-cpu=generic"));
        assert!(!eh("target-cpu=bleeding-edge target-feature=-exception-handling"));
        assert!(!eh("target-feature=+exception-handling target-feature=+simd128,-exception-handling"));
        assert!(eh("target-feature=-exception-handling,+exception-handling"));
        assert!(!eh("target-feature=+exception-handling-x,+tail-call"));
        for target in ["wasm32-wasip1", "wasm32-wasip1-threads", "wasm32-wasip2", "wasm32-unknown-unknown"] {
            let abort = format!("{} --target {target}", f.cmdline());
            let default = abort.replace("-C panic=abort", "");
            let unwind = format!("{default} -Cpanic=unwind");
            for on in ["-Ctarget-feature=+exception-handling", "-C target-cpu=bleeding-edge", "-Ctarget-feature=-exception-handling,+exception-handling"] {
                for cmd in [format!("{default} {on}"), format!("{unwind} {on}"), format!("{abort} -Cpanic=unwind {on}"), format!("{abort} {on}")] {
                    let inv = parse_invocation(&cmd).unwrap();
                    assert!(inv.uses_forge(&ctx), "{cmd}");
                    assert_eq!(inv.refused(&strict), None, "{cmd}");
                }
            }
            for off in ["", "-Ctarget-feature=+exception-handling,-exception-handling", "-Ctarget-cpu=bleeding-edge -Ctarget-feature=-exception-handling"] {
                // Default wasm32 (no -C panic=unwind) aborts, so it stays on Forge even with -exception-handling.
                let default_cmd = format!("{default} {off}");
                let default_inv = parse_invocation(&default_cmd).unwrap();
                assert!(default_inv.uses_forge(&ctx), "{default_cmd}");
                assert_eq!(default_inv.refused(&strict), None, "{default_cmd}");
                for cmd in [format!("{unwind} {off}"), format!("{abort} -Cpanic=unwind {off}")] {
                    let inv = parse_invocation(&cmd).unwrap();
                    assert!(!inv.uses_forge(&ctx), "{cmd}");
                    let why = inv.refused(&strict).unwrap();
                    assert!(why.ends_with("only with -Ctarget-feature=+exception-handling"), "{why}");
                }
            }
        }
        // A native target unwinds whatever the feature flags say.
        let native = format!("{} -Ctarget-feature=-exception-handling", f.cmdline().replace("-C panic=abort", ""));
        assert!(parse_invocation(&native).unwrap().panic_allows_forge());
    }

    /// Forge compiles wasm32 code for WebAssembly 2.0 only. A unit whose
    /// flags ask for WebAssembly 1.0 (MVP) code goes to LLVM, which honors
    /// them; `--no-llvm-fallback` refuses it.
    #[test]
    fn wasm1_flags_fall_back_to_llvm() {
        let f = Fixture::new("wasm1-flags");
        let ctx = Ctx { cross: true, ..f.ctx.clone() };
        let strict = Ctx { no_llvm_fallback: true, ..ctx.clone() };
        let all_back = "+bulk-memory,+multivalue,+mutable-globals,+nontrapping-fptoint,+reference-types,+sign-ext";
        for target in ["wasm32-wasip1", "wasm32-unknown-unknown"] {
            let base = format!("{} --target {target}", f.cmdline());
            let check = |flags: &str, forge: bool| {
                let cmd = format!("{base} {flags}");
                let inv = parse_invocation(&cmd).unwrap();
                assert_eq!(inv.uses_forge(&ctx), forge, "{cmd}");
                assert_eq!(inv.uses_forge(&strict), forge, "{cmd}");
                assert_eq!(inv.refused(&ctx), None, "{cmd}");
                let refused = inv.refused(&strict);
                assert_eq!(refused.is_none(), forge, "{cmd}");
                if let Some(why) = refused {
                    assert!(why.starts_with("would be compiled with LLVM, as its flags turn `"), "{why}");
                    assert!(why.ends_with("Forge compiles wasm32 code only for WebAssembly 2.0"), "{why}");
                }
            };
            // WebAssembly 2.0: the default, and what does not touch it.
            for flags in [
                "",
                "-Ctarget-cpu=generic",
                "-C target-cpu=generic",
                "-Ctarget-cpu=bleeding-edge",
                "-Ctarget-feature=+simd128",
                "-C target-feature=+simd128",
                "-Ctarget-feature=-simd128",
                "-C target-feature=-simd128",
                "-Ctarget-feature=+simd128 -C target-feature=-simd128,+tail-call",
                "-Ctarget-feature=+bulk-memory,+sign-ext",
            ] {
                check(flags, true);
            }
            // `-C target-cpu=mvp`, in every spelling.
            for flags in [
                "-Ctarget-cpu=mvp",
                "-C target-cpu=mvp",
                "-Ctarget_cpu=mvp",
                "-C target_cpu=mvp",
                "--codegen=target-cpu=mvp",
                "--codegen target-cpu=mvp",
                "-Ctarget-cpu=mvp -Ctarget-feature=+simd128",
                "-Ctarget-cpu=mvp -Ctarget-feature=+bulk-memory,+sign-ext",
            ] {
                check(flags, false);
            }
            // rustc takes the last `-C target-cpu`.
            check("-Ctarget-cpu=generic -C target-cpu=mvp", false);
            check("-Ctarget-cpu=mvp -C target-cpu=generic", true);
            // `mvp` with every feature back on is WebAssembly 2.0 again.
            check(&format!("-Ctarget-cpu=mvp -Ctarget-feature={all_back}"), true);
            check(&format!("-C target-feature={all_back} -C target-cpu=mvp"), true);
            check(&format!("-Ctarget-cpu=mvp -Ctarget-feature={}", all_back.replace(",+multivalue", "")), false);
            // `lime1` has `bulk-memory-opt` and `call-indirect-overlong`,
            // not `bulk-memory` and `reference-types`.
            check("-Ctarget-cpu=lime1", false);
            check("-C target-cpu=lime1 -Ctarget-feature=+simd128", false);
            check("-Ctarget-cpu=lime1 -Ctarget-feature=+bulk-memory", false);
            check("-Ctarget-cpu=lime1 -Ctarget-feature=+reference-types", false);
            check("-Ctarget-cpu=lime1 -Ctarget-feature=+bulk-memory,+reference-types", true);
            check("-Ctarget-feature=+bulk-memory -C target-feature=+reference-types -Ctarget-cpu=lime1", true);
            check("-Ctarget-cpu=lime1 -C target-cpu=generic", true);
            // LLVM enables no feature for a CPU name it does not know.
            for cpu in ["native", "genric"] {
                check(&format!("-Ctarget-cpu={cpu}"), false);
                check(&format!("-C target-cpu={cpu} -Ctarget-feature=+simd128"), false);
                check(&format!("-Ctarget-cpu={cpu} -Ctarget-feature={all_back}"), true);
                check(&format!("-Ctarget-cpu={cpu} -C target-cpu=generic"), true);
            }
            for cpu in ["mvp", "lime1", "native"] {
                let why = parse_invocation(&format!("{base} -Ctarget-cpu={cpu}")).unwrap().refused(&strict).unwrap();
                assert!(why.contains("turn `bulk-memory` off (-C target-cpu or -C target-feature)"), "{why}");
            }
            // Each feature Forge's code always uses, turned off.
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
                for flags in [
                    format!("-Ctarget-feature=-{feature}"),
                    format!("-C target-feature=-{feature}"),
                    format!("-Ctarget_feature=-{feature}"),
                    format!("-C target_feature=-{feature}"),
                    format!("--codegen=target-feature=-{feature}"),
                    format!("--codegen target-feature=-{feature}"),
                    format!("-Ctarget-feature=+simd128,-{feature}"),
                    format!("-Ctarget-cpu=bleeding-edge -Ctarget-feature=-{feature}"),
                    format!("-Ctarget-cpu=lime1 -Ctarget-feature=+bulk-memory,+reference-types,-{feature}"),
                ] {
                    check(&flags, false);
                }
                let why = parse_invocation(&format!("{base} -Ctarget-feature=-{feature}")).unwrap().refused(&strict).unwrap();
                assert!(why.contains(&format!("turn `{feature}` off")), "{why}");
            }
            check("-Ctarget-feature=-bulk-memory,-bulk-memory-opt", false);
            // The last mention of a feature wins, within a list and across
            // options, in either spelling.
            check("-Ctarget-feature=-bulk-memory,+bulk-memory", true);
            check("-C target-feature=-bulk-memory,+bulk-memory", true);
            check("-Ctarget-feature=+bulk-memory,-bulk-memory", false);
            check("-C target-feature=+bulk-memory,-bulk-memory", false);
            check("-Ctarget-feature=-sign-ext -C target-feature=+sign-ext", true);
            check("-C target-feature=-sign-ext -Ctarget_feature=+simd128 --codegen=target-feature=+sign-ext", true);
            check("-Ctarget-feature=+sign-ext -C target-feature=-sign-ext", false);
            check("-C target_feature=+multivalue --codegen target-feature=-multivalue", false);
        }
        // Another target's flags are not read as WebAssembly's.
        for flags in ["-Ctarget-cpu=mvp", "-C target-feature=-bulk-memory", "-Ctarget-feature=-sign-ext,-multivalue"] {
            let host = format!("{} {flags}", f.cmdline());
            let host = parse_invocation(&host).unwrap();
            assert!(host.uses_forge(&f.ctx) && host.wasm1_feature().is_none(), "{flags}");
            let cross = format!("{} --target aarch64-unknown-linux-gnu {flags}", f.cmdline());
            let cross = parse_invocation(&cross).unwrap();
            assert!(cross.uses_forge(&ctx) && cross.refused(&strict).is_none(), "{flags}");
        }
    }

    #[test]
    fn msvc_unwind_uses_forge_like_other_targets() {
        let f = Fixture::new("msvc-unwind");
        let abort = f.cmdline();
        let unwind = abort.replace("-C panic=abort", "");
        let allowed = |cmd: &str, target: &str| {
            parse_invocation(&format!("{cmd} --target={target}")).unwrap().panic_allows_forge()
        };
        assert!(allowed(&unwind, WINDOWS_GNU));
        assert!(allowed(&unwind, WINDOWS_MSVC));
        assert!(allowed(&abort, WINDOWS_MSVC));
        // wasm32 defaults to panic = "abort" in rustc; only an explicit
        // `-C panic=unwind` without exception handling leaves Forge.
        assert!(allowed(&unwind, "wasm32-wasip1"));
        assert!(allowed(&abort, "wasm32-wasip1"));
        assert!(!allowed(&format!("{unwind} -Cpanic=unwind"), "wasm32-wasip1"));
        assert!(parse_invocation(&unwind).unwrap().panic_allows_forge());
    }

    #[test]
    fn msvc_link_cache_bypasses_untracked_lib_search_paths() {
        let f = Fixture::new("msvc-lib");
        let base = f.cmdline().replace("--crate-type lib", "--crate-type bin");
        let msvc = format!("{base} --target={WINDOWS_MSVC}");
        let gnu = format!("{base} --target={WINDOWS_GNU}");
        let rlib = msvc.replace("--crate-type bin", "--crate-type rlib");
        let blocked = |cmd: &str, lib| parse_invocation(cmd).unwrap().link_cache_blocker(lib).is_some();
        assert!(blocked(&msvc, Some(OsStr::new("sdk;vendor"))));
        assert!(!blocked(&msvc, None));
        assert!(!blocked(&gnu, Some(OsStr::new("sdk;vendor"))));
        assert!(!blocked(&rlib, Some(OsStr::new("sdk;vendor"))));
        assert_eq!(blocked(&base, Some(OsStr::new("sdk"))), HOST_TARGET == WINDOWS_MSVC);
    }

    #[test]
    fn msvc_definition_file_contents_key_the_whole_path() {
        let f = Fixture::new("msvc-def");
        let base = f.cmdline().replace("--crate-type lib", "--crate-type bin");
        for (arg, filename) in [
            ("/DEF:exports,release.def", "exports,release.def"),
            (r#"/DEF:"foo.def""#, "foo.def"),
            (r#"-dEf:"exports = release,64.def""#, "exports = release,64.def"),
        ] {
            let option = format!("link-arg={arg}");
            let inv = Invocation::parse(base.split_whitespace().chain(["-C", &option])).unwrap();
            let key = || level1_key(&f.ctx, &inv, f.dir.to_str().unwrap(), &f.paths, &f.env, &[], false);
            assert_eq!(key().2, Some("untracked build input"));
            let file = f.dir.join(filename);
            fs::write(&file, "EXPORTS\n  foo\n").unwrap();
            let (before, _, blocker, _) = key();
            assert_eq!(blocker, None);
            fs::write(&file, "EXPORTS\n  bar\n").unwrap();
            assert_ne!(before, key().0, "{arg}");
        }
        assert_eq!(msvc_definition_file(r#"/DEF:"a"b.def""#), Some(r#"a"b.def"#));
    }

    /// A unit of host code as cargo asks for it, in a directory of its own.
    fn host_cmdline(f: &Fixture, name: &str, kind: &str, externs: &[&str]) -> String {
        let t = &f.paths.target_dir;
        let emit = if kind == "proc-macro" { "dep-info,link -C prefer-dynamic" } else { "dep-info,metadata,link" };
        let externs: String = externs.iter().map(|e| format!(" --extern {e}={t}/release/build/{e}/out/lib{e}-1.rlib")).collect();
        format!(
            "--crate-name {name} --edition=2021 /src/{name}/lib.rs --crate-type {kind} --emit={emit} -C metadata={name} \
             -C extra-filename=-1 --out-dir {t}/release/build/{name}/out{externs}"
        )
    }

    /// Compiles such a unit, as far as the wrapper can tell: its artifact
    /// is there, and the unit is done.
    fn host_unit(f: &Fixture, inv: &Invocation<'_>) {
        fs::create_dir_all(inv.out_dir).unwrap();
        let ext = if inv.crate_types.contains(&"proc-macro") { std::env::consts::DLL_EXTENSION } else { "rlib" };
        fs::write(inv.out_dir.join(format!("lib{}.{ext}", inv.output_stem())), inv.crate_name).unwrap();
        let marker = inv.uses_forge(&f.ctx).then(|| llvm_only_marker(&f.ctx, inv)).filter(|m| refuses_llvm(&f.ctx, inv) || !m.exists());
        host_unit_done(&f.ctx, inv, marker.as_deref());
    }

    const KILLED: Exit = Exit { code: None, signal: Some(9) };
    const FAILED: Exit = Exit { code: Some(1), signal: None };

    #[test]
    fn host_code_is_forge_s_only_with_the_option() {
        let f = Fixture::new("host-routing");
        let lib = f.cmdline().replace("-C panic=abort ", "");
        let mac = lib.replace("--crate-type lib", "--crate-type proc-macro");
        let script = lib.replace("--crate-type lib", "--crate-type bin").replace("--crate-name foo", "--crate-name build_script_build");
        let on = |ctx: &Ctx| Ctx { host_macros: true, ..ctx.clone() };
        let forge = |ctx: &Ctx, cmd: &str| parse_invocation(cmd).unwrap().uses_forge(ctx);
        let host = |ctx: &Ctx, cmd: &str| parse_invocation(cmd).unwrap().host_code(ctx);
        // A `panic = "abort"` build for this machine: the units without
        // `-C panic=abort` are the host's.
        let abort = f.ctx.clone();
        assert!(!forge(&abort, &mac) && !forge(&abort, &lib) && !forge(&abort, &script));
        assert!(forge(&on(&abort), &mac) && forge(&on(&abort), &lib));
        assert!(!forge(&on(&abort), &script), "build scripts stay on LLVM");
        assert!(host(&abort, &mac) && host(&abort, &lib) && !host(&abort, &script) && !host(&abort, &f.cmdline()));
        // An unwinding build: the libraries are both sides', and Forge's
        // already; the option adds the proc-macros.
        let unwind = Ctx { unwind: true, ..f.ctx.clone() };
        assert!(!forge(&unwind, &mac) && forge(&unwind, &lib) && forge(&unwind, &script));
        assert!(forge(&on(&unwind), &mac) && host(&unwind, &mac) && !host(&unwind, &lib));
        // Another target: what has no `--target` is code for this machine.
        let cross = Ctx { cross: true, ..unwind.clone() };
        let target = format!("{} --target x86_64-unknown-linux-gnu", f.cmdline());
        assert!(!forge(&cross, &mac) && !forge(&cross, &lib) && forge(&cross, &target));
        assert!(forge(&on(&cross), &mac) && forge(&on(&cross), &lib) && forge(&on(&cross), &target));
        assert!(!forge(&on(&cross), &script) && !host(&cross, &target));
        // Never: a proc-macro's test harness, a host `dylib`, a check
        // build, a build without the plugin.
        assert!(!forge(&on(&abort), &format!("{mac} --test")));
        assert!(!forge(&on(&abort), &lib.replace("--crate-type lib", "--crate-type dylib")));
        assert!(!forge(&on(&abort), &mac.replace("dep-info,metadata,link", "dep-info,metadata")));
        assert!(!forge(&Ctx { backend: None, ..on(&abort) }, &mac));
        // The key of a unit says who compiles it, and nothing else of the
        // option: target code and LLVM's host code are the units of a
        // build without it.
        let key = |ctx: &Ctx, cmd: &str| {
            let inv = parse_invocation(cmd).unwrap();
            level1_key(ctx, &inv, "/reg/foo-1.2.3", &f.paths, &f.env, &[], inv.uses_forge(ctx)).0
        };
        assert_ne!(key(&abort, &mac), key(&on(&abort), &mac));
        assert_ne!(key(&abort, &lib), key(&on(&abort), &lib));
        assert_eq!(key(&abort, &script), key(&on(&abort), &script));
        assert_eq!(key(&abort, &f.cmdline()), key(&on(&abort), &f.cmdline()));
        assert_eq!(key(&on(&abort), &mac), key(&on(&cross), &mac), "a proc-macro is the same unit whatever the target");
    }

    #[test]
    fn a_suspect_proc_macro_goes_back_to_llvm_with_its_libraries() {
        let mut f = Fixture::new("host-fallback");
        f.ctx.host_macros = true;
        let session = f.dir.join("session");
        fs::File::create_new(&session).unwrap();
        f.ctx.session = Some(session.clone());
        let t = f.paths.target_dir.clone();
        let generation = |f: &Fixture| host_generation(&f.ctx.store_root, &f.ctx.rustc_id, &f.ctx.backend_id);
        let first = generation(&f);
        // Two proc-macros that share a library, and a library below it.
        let commands = [
            host_cmdline(&f, "base", "lib", &[]),
            host_cmdline(&f, "shared", "lib", &["base"]),
            host_cmdline(&f, "one", "proc-macro", &["shared"]),
            host_cmdline(&f, "two", "proc-macro", &["shared"]),
        ];
        let [base, shared, one, two] = commands.each_ref().map(|cmd| parse_invocation(cmd).unwrap());
        for inv in [&base, &shared, &one, &two] {
            host_unit(&f, inv);
        }
        let marked = |f: &Fixture, inv: &Invocation| llvm_only_marker(&f.ctx, inv).exists();
        // A crate that names one, and can find the other through a
        // dependency (`-L dependency=`).
        let user = format!(
            "{} --extern uno={t}/release/build/one/out/libone-1.{} -L dependency={t}/release/build/two/out",
            f.cmdline().replace("--crate-name foo", "--crate-name user"),
            std::env::consts::DLL_EXTENSION
        );
        let user = parse_invocation(&user).unwrap();
        fs::create_dir_all(user.out_dir).unwrap();
        let reach = |inv: &Invocation| host_macros_in_reach(inv).iter().map(|r| r.crate_name.clone()).collect::<Vec<_>>();
        assert_eq!(reach(&user), ["two", "one"]);
        assert!(reach(&one).is_empty(), "a library is not a proc-macro");
        let before = SystemTime::now();
        let note = |f: &Fixture, exit: Exit, stderr: &str| note_host_failure(&f.ctx, &user, None, exit, stderr.as_bytes(), before);
        let none = |f: &Fixture| ![&base, &shared, &one, &two].iter().any(|u| marked(f, u));

        // Not reasons to go back: an error, a panic of the macro, a signal
        // that stops a build, a crash after macro expansion.
        assert!(!note(&f, FAILED, "{\"$message_type\":\"diagnostic\",\"message\":\"mismatched types\"}\n"));
        assert!(!note(&f, FAILED, "{\"$message_type\":\"diagnostic\",\"message\":\"proc macro panicked\"}\n"));
        assert!(!note(&f, Exit { code: None, signal: Some(2) }, ""));
        assert!(!note(&f, KILLED, "{\"$message_type\":\"artifact\",\"artifact\":\"user.d\",\"emit\":\"dep-info\"}\n"));
        assert!(!note(&f, FAILED, "error[E0463]: can't find crate for `elsewhere`\n"));
        assert!(none(&f) && generation(&f) == first);
        assert_eq!(fs::read_to_string(&session).unwrap(), "hostnote\tuser\t0\t0\t`two`, `one`\n");
        // A crash while macros expand is worth a second run, with such
        // proc-macros to load; not for a crate that loads none.
        assert!(crash_to_confirm(&f.ctx, &user, KILLED, b"", before));
        assert!(!crash_to_confirm(&f.ctx, &user, FAILED, b"", before));
        assert!(!crash_to_confirm(&f.ctx, &shared, KILLED, b"", before));
        assert!(!crash_to_confirm(&Ctx { host_macros: false, ..f.ctx.clone() }, &user, KILLED, b"", before));
        // Such failures are not the backend's to retry inline with LLVM:
        // the same proc-macros would be loaded again.
        let off = Ctx { host_macros: false, ..f.ctx.clone() };
        let unloadable = b"error[E0463]: can't find crate for `uno`\n";
        assert!(host_may_be_to_blame(&f.ctx, &user, KILLED, b"", before) && host_may_be_to_blame(&f.ctx, &user, FAILED, unloadable, before));
        assert!(!host_may_be_to_blame(&off, &user, KILLED, b"", before) && !host_may_be_to_blame(&f.ctx, &shared, KILLED, b"", before));
        let expanded = b"{\"$message_type\":\"artifact\",\"artifact\":\"user.d\",\"emit\":\"dep-info\"}\n";
        assert!(!host_may_be_to_blame(&f.ctx, &user, KILLED, expanded, before), "a crash after macro expansion is the backend's");
        assert!(!host_may_be_to_blame(&f.ctx, &user, FAILED, b"forge failed to compile user.cgu.0: unsupported\n", before));

        // rustc names the proc-macro it cannot load, by the name the crate
        // gives it: that one goes back, with the libraries it links.
        assert!(note(&f, FAILED, "{\"$message_type\":\"diagnostic\",\"message\":\"can't find crate for `uno`\",\"code\":{\"code\":\"E0463\"}}\n"));
        assert!(marked(&f, &one) && marked(&f, &shared) && marked(&f, &base) && !marked(&f, &two));
        let reason = marker_reason(&llvm_only_marker(&f.ctx, &one));
        assert_eq!(reason, format!("{HOST_REASON}could not be loaded by rustc (can't find crate for `uno`, compiling `user`)"));
        assert_eq!(marker_reason(&llvm_only_marker(&f.ctx, &shared)), format!("{HOST_LIB_REASON}`one`"));
        assert!(fs::read_to_string(&session).unwrap().ends_with(&format!("fallback\tone\t0\t0\t{reason}\n")));
        let second = generation(&f);
        assert_ne!(second, first, "cargo must compile them again");
        // Until the proc-macro is compiled again, another crate that fails
        // on it is explained, and nothing more is written.
        assert!(note(&f, FAILED, "error[E0463]: can't find crate for `one`\n"));
        assert_eq!(generation(&f), second);
        // Cargo compiles them again, with LLVM (the markers are there):
        // the records go.
        for inv in [&base, &shared, &one] {
            host_unit(&f, inv);
        }
        assert_eq!(reach(&user), ["two"]);
        // Another failure is not the attempt's verdict; the crate
        // compiles: the fallback is remembered.
        assert!(!note(&f, FAILED, "error[E0463]: can't find crate for `elsewhere`\n"));
        assert!(marked(&f, &one) && host_state(&f.ctx, &user, "pending").exists());
        host_unit_done(&f.ctx, &user, None);
        assert!(marked(&f, &one) && !host_state(&f.ctx, &user, "pending").exists());
        assert!(same_failure("crash", "crash") && same_failure("load a uno", "load uno b") && !same_failure("load uno", "load b") && !same_failure("crash", "link"));

        // A crash while macros expand, and nothing says which was running:
        // every proc-macro the crate can still load. `shared` went back
        // already.
        assert!(note(&f, KILLED, ""));
        assert!(marked(&f, &two));
        assert!(marker_reason(&llvm_only_marker(&f.ctx, &two)).contains("was killed by signal 9, twice, before macro expansion was over (compiling `user`)"));
        let third = generation(&f);
        assert_ne!(third, second);
        host_unit(&f, &two);
        assert!(reach(&user).is_empty());
        // The same crash with LLVM's: no second run, Forge's proc-macro was
        // not to blame, and it is Forge's again; the other fallback stays.
        assert!(!crash_to_confirm(&f.ctx, &user, KILLED, b"", before));
        assert!(!note(&f, KILLED, ""));
        assert!(!marked(&f, &two) && marked(&f, &one) && marked(&f, &shared));
        assert_ne!(generation(&f), third);
        assert!(fs::read_to_string(&session).unwrap().ends_with("hostclear\tuser\t0\t0\t\n"));
        host_unit(&f, &two);
        assert_eq!(reach(&user), ["two"]);
        // The crate is known to crash by itself: nothing is blamed, until
        // it compiles.
        assert!(!crash_to_confirm(&f.ctx, &user, KILLED, b"", before));
        assert!(!note(&f, KILLED, "") && !marked(&f, &two));
        host_unit_done(&f.ctx, &user, None);
        assert!(crash_to_confirm(&f.ctx, &user, KILLED, b"", before));

        // rustc's crash handler names the images on the stack: only those.
        let three = host_cmdline(&f, "three", "proc-macro", &[]);
        let three = parse_invocation(&three).unwrap();
        host_unit(&f, &three);
        let both = format!(
            "{} -L dependency={t}/release/build/two/out -L dependency={t}/release/build/three/out",
            f.cmdline().replace("--crate-name foo", "--crate-name both")
        );
        let both = parse_invocation(&both).unwrap();
        let trace = format!(
            "error: rustc interrupted by SIGSEGV, printing backtrace\n2   libthree-1.{}   0x00000001111f283c _RNvCs_5three4segv + 76\n",
            std::env::consts::DLL_EXTENSION
        );
        assert!(note_host_failure(&f.ctx, &both, None, Exit { code: None, signal: Some(11) }, trace.as_bytes(), before));
        assert!(marked(&f, &three) && !marked(&f, &two));

        // A proc-macro of Forge's that does not link goes back itself.
        let own = llvm_only_marker(&f.ctx, &two);
        let link = "{\"$message_type\":\"diagnostic\",\"message\":\"linking with `cc` failed: exit status: 1\"}\n";
        assert!(note_host_failure(&f.ctx, &two, Some(&own), FAILED, link.as_bytes(), before));
        assert_eq!(marker_reason(&own), format!("{HOST_REASON}did not link (linking with `cc` failed: exit status: 1)"));

        // An artifact written again since its record (a build without the
        // option) has no record; nor has anything with the option off.
        let four = host_cmdline(&f, "four", "proc-macro", &[]);
        let four = parse_invocation(&four).unwrap();
        host_unit(&f, &four);
        let dylib = four.out_dir.join(format!("libfour-1.{}", std::env::consts::DLL_EXTENSION));
        assert!(HostRecord::of_artifact(&dylib).is_some());
        fs::write(&dylib, "compiled by LLVM since").unwrap();
        assert!(HostRecord::of_artifact(&dylib).is_none());
        let off = Ctx { host_macros: false, ..f.ctx.clone() };
        assert!(!note_host_failure(&off, &both, None, KILLED, b"", before));
    }

    #[test]
    fn unwinding_native_build_records_and_demotes_shared_host_libraries() {
        let mut f = Fixture::new("host-fallback-unwind");
        f.ctx.host_macros = true;
        f.ctx.unwind = true;
        let session = f.dir.join("session");
        fs::File::create_new(&session).unwrap();
        f.ctx.session = Some(session.clone());
        let t = f.paths.target_dir.clone();

        // Native unwinding build (`dev` profile): libraries are shared with
        // the target side (`host_code` is false, `target_code` is true), and
        // Cargo pipelining passes `.rmeta` externs between library crates.
        let base_cmd = host_cmdline(&f, "base", "lib", &[]);
        let shared_cmd = host_cmdline(&f, "shared", "lib", &["base"]).replace("libbase-1.rlib", "libbase-1.rmeta");
        let mac_cmd = host_cmdline(&f, "mac", "proc-macro", &["shared"]);
        let [base, shared, mac] = [&base_cmd, &shared_cmd, &mac_cmd].map(|cmd| parse_invocation(cmd).unwrap());
        assert!(!base.host_code(&f.ctx) && base.target_code(&f.ctx) && base.host_recordable());
        assert!(!shared.host_code(&f.ctx) && shared.target_code(&f.ctx) && shared.host_recordable());
        assert!(mac.host_code(&f.ctx) && mac.host_recordable());

        // Check-only (metadata without link) and panic=abort target libraries
        // are not recorded as host-linkable artifacts.
        let check_cmd = base_cmd.replace("--emit=dep-info,metadata,link", "--emit=dep-info,metadata");
        assert!(!parse_invocation(&check_cmd).unwrap().host_recordable());
        let abort_cmd = format!("{base_cmd} -C panic=abort");
        assert!(!parse_invocation(&abort_cmd).unwrap().host_recordable());

        for inv in [&base, &shared, &mac] {
            host_unit(&f, inv);
        }
        assert!(HostRecord::of_artifact(&base.out_dir.join("libbase-1.rlib")).and_then(|r| r.marker).is_some());
        assert!(HostRecord::of_artifact(&shared.out_dir.join("libshared-1.rlib")).and_then(|r| r.marker).is_some());
        assert!(HostRecord::of_artifact(&mac.out_dir.join(format!("libmac-1.{}", std::env::consts::DLL_EXTENSION))).and_then(|r| r.marker).is_some());

        // Metadata-only check must not erase or downgrade an existing library host record.
        host_unit_done(&f.ctx, &parse_invocation(&check_cmd).unwrap(), None);
        assert!(HostRecord::of_artifact(&base.out_dir.join("libbase-1.rlib")).and_then(|r| r.marker).is_some());

        // A crash during macro expansion must demote the proc-macro AND all
        // transitive shared native libraries (including across `.rmeta` edges).
        let user_cmd = format!(
            "{} --extern mac={t}/release/build/mac/out/libmac-1.{}",
            f.cmdline().replace("-C panic=abort ", "").replace("--crate-name foo", "--crate-name user"),
            std::env::consts::DLL_EXTENSION
        );
        let user = parse_invocation(&user_cmd).unwrap();
        fs::create_dir_all(user.out_dir).unwrap();
        let before = SystemTime::now();
        let marked = |inv: &Invocation| llvm_only_marker(&f.ctx, inv).exists();

        assert!(note_host_failure(&f.ctx, &user, None, Exit { code: None, signal: Some(11) }, b"", before));
        assert!(marked(&mac) && marked(&shared) && marked(&base), "proc-macro and transitive shared libs must all be demoted");
        assert_eq!(marker_reason(&llvm_only_marker(&f.ctx, &shared)), format!("{HOST_LIB_REASON}`mac`"));
        assert_eq!(marker_reason(&llvm_only_marker(&f.ctx, &base)), format!("{HOST_LIB_REASON}`mac`"));

        // Recompiling all three with LLVM keeps pass-through dependency records
        // (`marker: None`) while removing Forge-compiled reachability.
        for inv in [&base, &shared, &mac] {
            host_unit(&f, inv);
        }
        assert_eq!(HostRecord::of_artifact(&base.out_dir.join("libbase-1.rlib")).unwrap().marker, None);
        assert_eq!(HostRecord::of_artifact(&shared.out_dir.join("libshared-1.rlib")).unwrap().marker, None);
        assert_eq!(HostRecord::of_artifact(&mac.out_dir.join(format!("libmac-1.{}", std::env::consts::DLL_EXTENSION))).unwrap().marker, None);
        assert!(host_macros_in_reach(&user).is_empty());

        // If the crate still crashes identically with all host libraries on
        // LLVM, every pending marker (proc-macro and shared libs) is cleared.
        assert!(!note_host_failure(&f.ctx, &user, None, Exit { code: None, signal: Some(11) }, b"", before));
        assert!(!marked(&mac) && !marked(&shared) && !marked(&base));
        assert!(fs::read_to_string(&session).unwrap().ends_with("hostclear\tuser\t0\t0\t\n"));
    }

    #[test]
    fn host_fallback_traverses_llvm_middle_library() {
        let mut f = Fixture::new("host-fallback-llvm-mid");
        f.ctx.host_macros = true;
        f.ctx.unwind = true;
        let session = f.dir.join("session");
        fs::File::create_new(&session).unwrap();
        f.ctx.session = Some(session.clone());
        let t = f.paths.target_dir.clone();

        // mac (Forge) -> shared (LLVM via pre-existing marker) -> base (Forge),
        // with pipelined `.rmeta` edge from `shared` to `base`.
        let base_cmd = host_cmdline(&f, "base", "lib", &[]);
        let shared_cmd = host_cmdline(&f, "shared", "lib", &["base"]).replace("libbase-1.rlib", "libbase-1.rmeta");
        let mac_cmd = host_cmdline(&f, "mac", "proc-macro", &["shared"]);
        let [base, shared, mac] = [&base_cmd, &shared_cmd, &mac_cmd].map(|cmd| parse_invocation(cmd).unwrap());

        let shared_marker = llvm_only_marker(&f.ctx, &shared);
        marker_store(&f.ctx).write_file(&shared_marker, b"shared: pre-existing llvm reason\n").unwrap();

        for inv in [&base, &shared, &mac] {
            host_unit(&f, inv);
        }
        let shared_rec = HostRecord::of_artifact(&shared.out_dir.join("libshared-1.rlib")).expect("LLVM middle library keeps pass-through record");
        assert_eq!(shared_rec.marker, None);
        assert_eq!(shared_rec.externs, [base.out_dir.join("libbase-1.rmeta")]);
        assert!(HostRecord::of_artifact(&base.out_dir.join("libbase-1.rlib")).unwrap().marker.is_some());
        assert!(HostRecord::of_artifact(&mac.out_dir.join(format!("libmac-1.{}", std::env::consts::DLL_EXTENSION))).unwrap().marker.is_some());

        let user_cmd = format!(
            "{} --extern mac={t}/release/build/mac/out/libmac-1.{}",
            f.cmdline().replace("-C panic=abort ", "").replace("--crate-name foo", "--crate-name user"),
            std::env::consts::DLL_EXTENSION
        );
        let user = parse_invocation(&user_cmd).unwrap();
        fs::create_dir_all(user.out_dir).unwrap();
        let before = SystemTime::now();
        let marked = |inv: &Invocation| llvm_only_marker(&f.ctx, inv).exists();

        assert!(note_host_failure(&f.ctx, &user, None, Exit { code: None, signal: Some(11) }, b"", before));
        assert!(marked(&mac), "proc-macro must be demoted");
        assert!(marked(&base), "Forge base library underneath LLVM middle library must be demoted");
        assert_eq!(marker_reason(&llvm_only_marker(&f.ctx, &base)), format!("{HOST_LIB_REASON}`mac`"));
        assert_eq!(marker_reason(&shared_marker), "pre-existing llvm reason", "already-LLVM middle library must not be rewritten");
        let pending = fs::read_to_string(host_state(&f.ctx, &user, "pending")).unwrap();
        let shared_name = shared_marker.file_name().unwrap().to_string_lossy();
        let base_name = llvm_only_marker(&f.ctx, &base).file_name().unwrap().to_string_lossy().into_owned();
        let mac_name = llvm_only_marker(&f.ctx, &mac).file_name().unwrap().to_string_lossy().into_owned();
        assert!(pending.contains(&mac_name) && pending.contains(&base_name), "pending={pending}");
        assert!(!pending.contains(shared_name.as_ref()), "already-LLVM shared lib must not enter pending: {pending}");

        // Recompile base and mac with LLVM; an identical crash clears only mac
        // and base while preserving shared's pre-existing marker.
        for inv in [&base, &mac] {
            host_unit(&f, inv);
        }
        assert!(host_macros_in_reach(&user).is_empty());
        assert!(!note_host_failure(&f.ctx, &user, None, Exit { code: None, signal: Some(11) }, b"", before));
        assert!(!marked(&mac) && !marked(&base));
        assert!(shared_marker.exists() && marker_reason(&shared_marker) == "pre-existing llvm reason");

        // Even when the proc-macro itself is already LLVM (`mac (LLVM) -> shared (LLVM) -> base (Forge)`),
        // reachability and demotion still find and demote `base` without touching `mac`'s marker.
        host_unit_done(&f.ctx, &user, None);
        let mac_marker = llvm_only_marker(&f.ctx, &mac);
        marker_store(&f.ctx).write_file(&mac_marker, b"mac: pre-existing macro llvm reason\n").unwrap();
        for inv in [&base, &shared, &mac] {
            host_unit(&f, inv);
        }
        assert_eq!(host_macros_in_reach(&user).iter().map(|r| r.crate_name.as_str()).collect::<Vec<_>>(), ["mac"]);
        assert!(note_host_failure(&f.ctx, &user, None, Exit { code: None, signal: Some(11) }, b"", before));
        assert!(marked(&base), "Forge base library underneath LLVM proc-macro must be demoted");
        assert_eq!(marker_reason(&mac_marker), "pre-existing macro llvm reason");
        assert_eq!(marker_reason(&shared_marker), "pre-existing llvm reason");
    }

    #[cfg(unix)]
    #[test]
    fn run_invocation_records_explicit_backend_for_inline_retry_and_no_llvm_fallback() {
        let mut f = Fixture::new("host-explicit-backend");
        f.ctx.host_macros = true;
        f.ctx.unwind = true;
        f.ctx.no_store = true;
        let t = f.paths.target_dir.clone();

        let base_cmd = host_cmdline(&f, "base", "lib", &[]);
        let shared_cmd = host_cmdline(&f, "shared", "lib", &["base"]);
        let mac_cmd = host_cmdline(&f, "mac", "proc-macro", &["shared"]);
        let [base, shared, mac] = [&base_cmd, &shared_cmd, &mac_cmd].map(|cmd| parse_invocation(cmd).unwrap());
        for inv in [&base, &shared, &mac] {
            fs::create_dir_all(inv.out_dir).unwrap();
        }

        // Fake rustc: fails `shared` on Forge so `run_unit` triggers an inline
        // LLVM retry (`__FORGE_LLVM_CODEGEN=1`), writes the expected artifact
        // on success, and records which backend ran when `--no-llvm-fallback`
        // is verified below.
        let compiler = vec!["/bin/sh".to_string()];
        let backend_log = f.dir.join("backend.log");
        let script = format!(
            "crate=''; out=''; stem=''; ext='rlib'; has_backend=0; prev=''; \
             for a in \"$@\"; do \
                 case \"$prev\" in \
                     --crate-name) crate=\"$a\" ;; \
                     --out-dir) out=\"$a\" ;; \
                     --crate-type) [ \"$a\" = proc-macro ] && ext='{dll}' ;; \
                     -C) case \"$a\" in extra-filename=*) stem=\"$a\" ;; esac ;; \
                 esac; \
                 case \"$a\" in \
                     -Zcodegen-backend=*) has_backend=1 ;; \
                 esac; \
                 prev=\"$a\"; \
             done; \
             if [ \"$crate\" = shared ] && [ \"$has_backend\" = 1 ] && [ \"${{__FORGE_LLVM_CODEGEN:-0}}\" != 1 ] && [ \"${{TEST_FORCE_FORGE_OK:-0}}\" != 1 ]; then \
                 echo '{{\"$message_type\":\"diagnostic\",\"message\":\"forge failed to compile shared.cgu.0: unsupported\"}}' >&2; \
                 exit 101; \
             fi; \
             printf '%s %s %s\\n' \"$crate\" \"$has_backend\" \"${{__FORGE_LLVM_CODEGEN:-0}}\" >> '{}'; \
             printf '%s' \"$crate\" > \"$out/lib${{crate}}-1.$ext\"",
            backend_log.display(),
            dll = std::env::consts::DLL_EXTENSION,
        );
        let run = |ctx: &Ctx, cmd: &str| {
            let expanded = args(cmd);
            let rargs: Vec<String> = ["-c".into(), script.clone(), "sh".into()].into_iter().chain(expanded.iter().cloned()).collect();
            let inv = Invocation::parse(expanded.iter().map(String::as_str)).unwrap();
            run_invocation(ctx.clone(), inv, &compiler, &rargs, &expanded, false, None, false)
        };

        assert_eq!(run(&f.ctx, &base_cmd), 0);
        assert_eq!(run(&f.ctx, &shared_cmd), 0);
        assert_eq!(run(&f.ctx, &mac_cmd), 0);

        let shared_marker = llvm_only_marker(&f.ctx, &shared);
        assert!(shared_marker.exists(), "inline LLVM retry must write shared's marker");
        let shared_rec = HostRecord::of_artifact(&shared.out_dir.join("libshared-1.rlib")).expect("inline-retried library keeps pass-through record");
        assert_eq!(shared_rec.marker, None, "inline LLVM retry must record shared as LLVM, not Forge");
        assert_eq!(shared_rec.externs, [base.out_dir.join("libbase-1.rlib")]);
        assert!(HostRecord::of_artifact(&base.out_dir.join("libbase-1.rlib")).unwrap().marker.is_some());
        assert!(HostRecord::of_artifact(&mac.out_dir.join(format!("libmac-1.{}", std::env::consts::DLL_EXTENSION))).unwrap().marker.is_some());

        let user_cmd = format!(
            "{} --extern mac={t}/release/build/mac/out/libmac-1.{}",
            f.cmdline().replace("-C panic=abort ", "").replace("--crate-name foo", "--crate-name user"),
            std::env::consts::DLL_EXTENSION
        );
        let user = parse_invocation(&user_cmd).unwrap();
        fs::create_dir_all(user.out_dir).unwrap();
        assert!(note_host_failure(&f.ctx, &user, None, Exit { code: None, signal: Some(11) }, b"", SystemTime::now()));
        assert!(llvm_only_marker(&f.ctx, &mac).exists());
        assert!(llvm_only_marker(&f.ctx, &base).exists(), "base underneath inline-retried shared library must be demoted");
        assert_eq!(
            marker_reason(&shared_marker),
            "forge failed to compile shared.cgu.0: unsupported",
            "inline-retried shared marker must stay intact"
        );

        // Under `--no-llvm-fallback`, a stale marker on disk does NOT stop
        // Forge from compiling a shared unwinding library (`refuses_llvm` is
        // true). The explicit backend result from `run_unit` must still record
        // Forge as the producer rather than misclassifying it via `marker.exists()`.
        let strict_ctx = Ctx { no_llvm_fallback: true, ..f.ctx.clone() };
        assert!(refuses_llvm(&strict_ctx, &shared));
        assert!(shared_marker.exists(), "stale marker is present on disk");
        let _ = fs::remove_file(&backend_log);
        let strict_script = format!("TEST_FORCE_FORGE_OK=1; {script}");
        let expanded = args(&shared_cmd);
        let rargs: Vec<String> = ["-c".into(), strict_script, "sh".into()].into_iter().chain(expanded.iter().cloned()).collect();
        let inv = Invocation::parse(expanded.iter().map(String::as_str)).unwrap();
        assert_eq!(run_invocation(strict_ctx.clone(), inv, &compiler, &rargs, &expanded, false, None, false), 0);
        let logged = fs::read_to_string(&backend_log).unwrap();
        assert_eq!(logged.trim(), "shared 1 0", "Forge must have compiled shared under --no-llvm-fallback");
        let expected_name = shared_marker.file_name().unwrap().to_string_lossy().into_owned();
        let strict_rec = HostRecord::of_artifact(&shared.out_dir.join("libshared-1.rlib")).expect("strict Forge build writes host record");
        assert_eq!(strict_rec.marker, Some(expected_name), "stale marker must not hide that Forge compiled shared");
    }

    /// The crash signals are this host's: SIGBUS and SIGSYS are not the
    /// same numbers on macOS and Linux, and SIGUSR1 / SIGUSR2 are no crash.
    #[cfg(unix)]
    #[test]
    fn crash_signals_are_the_host_s() {
        let crashed = |signal| crashed_expanding(&parse_invocation(&Fixture::new("crash-signals").cmdline()).unwrap(), Exit { code: None, signal: Some(signal) }, "", SystemTime::now());
        for signal in [libc::SIGILL, libc::SIGTRAP, libc::SIGABRT, libc::SIGFPE, libc::SIGKILL, libc::SIGBUS, libc::SIGSEGV, libc::SIGSYS] {
            assert!(crashed(signal), "{signal}");
        }
        for signal in [libc::SIGINT, libc::SIGTERM, libc::SIGHUP, libc::SIGUSR1, libc::SIGUSR2, libc::SIGPIPE] {
            assert!(!crashed(signal), "{signal}");
        }
    }

    /// A host record reads back with the stamp of every platform: Unix's
    /// [`extern_stamp`] and the [`portable_artifact_stamp`] of the others,
    /// tested here on every host. The stamp is one field of the head: a tab
    /// in it (as [`stamp`] has) splits it, and no record would read back.
    #[test]
    fn host_records_read_back_with_every_platform_s_stamp() {
        let f = Fixture::new("host-record-format");
        let cmdline = host_cmdline(&f, "six", "proc-macro", &["seven"]);
        let inv = parse_invocation(&cmdline).unwrap();
        let marker = "0123456789abcdef".repeat(4);
        let record = HostRecord::of(&inv, Some(Path::new(&marker)));
        let llvm_record = HostRecord::of(&inv, None);
        let llvm_fallback_record = HostRecord::of(&inv, None).with_llvm_marker(Some(Path::new(&marker)));
        fs::create_dir_all(&record.dir).unwrap();
        fs::write(record.artifact(), "six").unwrap();
        let md = fs::metadata(record.artifact()).unwrap();
        let stamps: Vec<String> = extern_stamp_path(&record.artifact())
            .into_iter()
            .chain([portable_artifact_stamp(&md)])
            .collect();
        assert_eq!(stamps.len(), if cfg!(any(unix, windows)) { 2 } else { 1 });
        for stamp in &stamps {
            assert!(!stamp.contains(['\t', '\n']), "{stamp:?}");
            let text = record.text(stamp);
            assert_eq!(HostRecord::parse(&record.dir, &record.lib, &text), Some((record.clone(), stamp.as_str())), "{text:?}");
            let llvm_text = llvm_record.text(stamp);
            assert_eq!(HostRecord::parse(&llvm_record.dir, &llvm_record.lib, &llvm_text), Some((llvm_record.clone(), stamp.as_str())), "{llvm_text:?}");
            let fallback_text = llvm_fallback_record.text(stamp);
            assert_eq!(
                HostRecord::parse(&llvm_fallback_record.dir, &llvm_fallback_record.lib, &fallback_text),
                Some((llvm_fallback_record.clone(), stamp.as_str())),
                "{fallback_text:?}"
            );
        }
        // Written and read back by this platform.
        record.write();
        assert_eq!(HostRecord::of_artifact(&record.artifact()), Some(record.clone()));
        llvm_fallback_record.write();
        assert_eq!(HostRecord::of_artifact(&llvm_fallback_record.artifact()), Some(llvm_fallback_record.clone()));
        assert!(!llvm_fallback_record.has_forge_code());
        llvm_record.write();
        assert_eq!(HostRecord::of_artifact(&llvm_record.artifact()), Some(llvm_record.clone()));
        // The stamp with a tab, records version 1 wrote, and malformed markers are none.
        let head = |version: &str, m: &str, identity: &str| format!("{version}\tproc-macro\tsix\t{m}\t{identity}\n");
        for text in [
            head("2", &marker, &stamp(&md)),
            head("1", &marker, &stamp(&md)),
            head("1", &marker, &stamps[0]),
            head("2", "", &stamps[0]),
            head("2", "not-a-marker", &stamps[0]),
            head("2", "llvm:not-a-marker", &stamps[0]),
        ] {
            assert_eq!(HostRecord::parse(&record.dir, &record.lib, &text), None, "{text:?}");
        }
    }

    /// A host record says Forge made the artifact that is there. Another
    /// build can put different bytes of the same length there and set the
    /// modification time back (`tar x`, a copy staged next to it and
    /// renamed over it): the record must tell that file from the one it was
    /// written for. The new file is another inode, which the stamp sees on
    /// every kernel at once; a rewrite in place changes the ctime, which a
    /// kernel with a coarse clock (Linux before 6.13) may leave as it was
    /// within one tick, so no test rests on that.
    #[cfg(unix)]
    #[test]
    fn a_replaced_host_artifact_has_no_record() {
        use std::os::unix::fs::MetadataExt;
        let mut f = Fixture::new("host-record-replaced");
        f.ctx.host_macros = true;
        let cmdline = host_cmdline(&f, "five", "proc-macro", &[]);
        let inv = parse_invocation(&cmdline).unwrap();
        host_unit(&f, &inv);
        let artifact = inv.out_dir.join(format!("lib{}.{}", inv.output_stem(), std::env::consts::DLL_EXTENSION));
        assert!(HostRecord::of_artifact(&artifact).is_some());
        let before = fs::metadata(&artifact).unwrap();
        let mut bytes = fs::read(&artifact).unwrap();
        bytes[0] ^= 0xff;
        let staged = artifact.with_extension("staged");
        fs::write(&staged, &bytes).unwrap();
        fs::File::options().write(true).open(&staged).unwrap().set_modified(before.modified().unwrap()).unwrap();
        fs::rename(&staged, &artifact).unwrap();
        let after = fs::metadata(&artifact).unwrap();
        // What version 1 compared (length and modification time) is the
        // same; the inode is not.
        assert_eq!(stamp(&after), stamp(&before));
        assert_ne!(after.ino(), before.ino());
        assert!(HostRecord::of_artifact(&artifact).is_none(), "a record outlived its artifact");
    }

    #[test]
    fn no_llvm_fallback_refuses_target_and_host_code() {
        let mut f = Fixture::new("strict-host");
        f.ctx.host_macros = true;
        f.ctx.no_llvm_fallback = true;
        let session = f.dir.join("session");
        fs::File::create_new(&session).unwrap();
        f.ctx.session = Some(session.clone());
        let t = f.paths.target_dir.clone();
        let dep_cmd = host_cmdline(&f, "dep", "lib", &[]);
        let dep = parse_invocation(&dep_cmd).unwrap();
        host_unit(&f, &dep);
        let mac_cmd = host_cmdline(&f, "mac", "proc-macro", &["dep"]);
        let mac = parse_invocation(&mac_cmd).unwrap();
        host_unit(&f, &mac);
        let user = format!(
            "{} --extern mac={t}/release/build/mac/out/libmac-1.{}",
            f.cmdline().replace("--crate-name foo", "--crate-name user"),
            std::env::consts::DLL_EXTENSION
        );
        let user = parse_invocation(&user).unwrap();
        fs::create_dir_all(user.out_dir).unwrap();
        let target = f.cmdline();
        let target = parse_invocation(&target).unwrap();
        assert!(refuses_llvm(&f.ctx, &user) && refuses_llvm(&f.ctx, &target) && refuses_llvm(&f.ctx, &mac) && refuses_llvm(&f.ctx, &dep));
        assert!(!retries_inline(&f.ctx, &mac, true) && !retries_inline(&f.ctx, &dep, true));
        let before = SystemTime::now();
        let log = || fs::read_to_string(&session).unwrap();
        let unsupported = b"{\"$message_type\":\"diagnostic\",\"message\":\"forge failed to compile x.cgu.0: unsupported\"}\n";

        // A proc-macro of Forge's that rustc cannot load is refused under
        // `--no-llvm-fallback`: no marker is written, no fallback is logged,
        // and the crate that loaded it is not blamed.
        let user_marker = llvm_only_marker(&f.ctx, &user);
        let unloadable = b"{\"$message_type\":\"diagnostic\",\"message\":\"can't find crate for `mac`\"}\n";
        note_failure(&f.ctx, &user, Some(&user_marker), FAILED, unloadable, before);
        assert!(!llvm_only_marker(&f.ctx, &mac).exists());
        assert!(!llvm_only_marker(&f.ctx, &dep).exists());
        assert!(!user_marker.exists());
        assert!(
            log().starts_with(&format!("refused\tmac\t0\t0\t{HOST_REASON}could not be loaded by rustc"))
                && !log().contains("fallback\t")
                && !log().contains("refused\tuser\t"),
            "{}",
            log()
        );

        // A proc-macro crash during macro expansion is also refused without writing markers.
        fs::write(&session, b"").unwrap();
        note_failure(&f.ctx, &user, Some(&user_marker), KILLED, b"", before);
        assert!(!llvm_only_marker(&f.ctx, &mac).exists());
        assert!(!llvm_only_marker(&f.ctx, &dep).exists());
        assert!(
            log().starts_with(&format!("refused\tmac\t0\t0\t{HOST_REASON}was loaded by a rustc that")),
            "{}",
            log()
        );

        // Target code the backend fails on: refused, and not remembered.
        fs::write(&session, b"").unwrap();
        let target_marker = llvm_only_marker(&f.ctx, &target);
        note_failure(&f.ctx, &target, Some(&target_marker), FAILED, unsupported, before);
        assert!(!target_marker.exists());
        assert_eq!(log(), "refused\tfoo\t0\t0\tforge failed to compile x.cgu.0: unsupported\n");

        // Host code (proc-macro and cross host library) the backend fails on
        // is also refused without writing a marker.
        fs::write(&session, b"").unwrap();
        let mac_marker = llvm_only_marker(&f.ctx, &mac);
        note_failure(&f.ctx, &mac, Some(&mac_marker), FAILED, unsupported, before);
        assert!(!mac_marker.exists());
        assert_eq!(log(), "refused\tmac\t0\t0\tforge failed to compile x.cgu.0: unsupported\n");

        fs::write(&session, b"").unwrap();
        let cross_ctx = Ctx { cross: true, ..f.ctx.clone() };
        let dep_marker = llvm_only_marker(&cross_ctx, &dep);
        assert!(dep.host_code(&cross_ctx) && refuses_llvm(&cross_ctx, &dep));
        note_failure(&cross_ctx, &dep, Some(&dep_marker), FAILED, unsupported, before);
        assert!(!dep_marker.exists());
        assert_eq!(log(), "refused\tdep\t0\t0\tforge failed to compile x.cgu.0: unsupported\n");
    }

    #[cfg(unix)]
    #[test]
    fn persisted_llvm_only_marker_is_ignored_under_no_llvm_fallback_and_reported_without_it() {
        let mut f = Fixture::new("strict-persisted-host");
        f.ctx.host_macros = true;
        f.ctx.cross = true;
        f.ctx.no_store = true;
        let session = f.dir.join("session");
        fs::File::create_new(&session).unwrap();
        f.ctx.session = Some(session.clone());

        let mac_cmd = host_cmdline(&f, "mac", "proc-macro", &[]);
        let mac = parse_invocation(&mac_cmd).unwrap();
        fs::create_dir_all(mac.out_dir).unwrap();
        let mac_marker = llvm_only_marker(&f.ctx, &mac);
        let reason = format!("{HOST_REASON}was loaded by a rustc that crashed, twice, before macro expansion was over (compiling `app`)");
        marker_store(&f.ctx).write_file(&mac_marker, format!("mac: {reason}\n").as_bytes()).unwrap();

        let compiler = vec!["/bin/sh".to_string()];
        let backend_log = f.dir.join("backend.log");
        let script = format!(
            "out=''; has_backend=0; prev=''; \
             for a in \"$@\"; do \
                 case \"$prev\" in --out-dir) out=\"$a\" ;; esac; \
                 case \"$a\" in -Zcodegen-backend=*) has_backend=1 ;; esac; \
                 prev=\"$a\"; \
             done; \
             printf '%s\\n' \"$has_backend\" >> '{}'; \
             if [ \"$has_backend\" = 1 ] && [ \"${{TEST_FAIL_FORGE:-0}}\" = 1 ]; then \
                 echo '{{\"$message_type\":\"diagnostic\",\"message\":\"forge failed to compile mac.cgu.0: unsupported\"}}' >&2; \
                 exit 101; \
             fi; \
             printf 'mac' > \"$out/libmac-1.{dll}\"",
            backend_log.display(),
            dll = std::env::consts::DLL_EXTENSION,
        );
        let run = |ctx: &Ctx, extra_env: &str| {
            let expanded = args(&mac_cmd);
            let rargs: Vec<String> = ["-c".into(), format!("{extra_env}{script}"), "sh".into()]
                .into_iter()
                .chain(expanded.iter().cloned())
                .collect();
            let inv = Invocation::parse(expanded.iter().map(String::as_str)).unwrap();
            run_invocation(ctx.clone(), inv, &compiler, &rargs, &expanded, false, None, false)
        };

        // Without `--no-llvm-fallback`, the persisted marker puts `mac` on LLVM
        // and records `llvm:<marker>` in `.forge-host/` so subsequent up-to-date
        // builds report it too (for both fine-grained and classic layouts).
        assert_eq!(run(&f.ctx, ""), 0);
        assert_eq!(fs::read_to_string(&backend_log).unwrap().trim(), "0");
        let profile_dir = Path::new(&f.paths.target_dir).join("release");
        assert_eq!(
            persisted_host_llvm_fallbacks(&profile_dir, &f.ctx.store_root),
            vec![("mac".to_string(), reason.clone())]
        );

        // With `--no-llvm-fallback`, Forge ignores the persisted `llvm-only`
        // marker and compiles with Forge; if Forge fails, the build fails hard
        // with `refused` and never falls back to LLVM.
        let _ = fs::remove_file(&backend_log);
        fs::write(&session, b"").unwrap();
        let strict_ctx = Ctx { no_llvm_fallback: true, ..f.ctx.clone() };
        assert_eq!(run(&strict_ctx, "TEST_FAIL_FORGE=1; "), 101);
        assert_eq!(fs::read_to_string(&backend_log).unwrap().trim(), "1");
        assert_eq!(
            fs::read_to_string(&session).unwrap(),
            "refused\tmac\t0\t0\tforge failed to compile mac.cgu.0: unsupported\n"
        );
    }

    /// RUSTFLAGS can take target code Forge would compile to another
    /// backend: a `-C panic=unwind` after the profile's `-C panic=abort`
    /// (on wasm32), or a `-Zcodegen-backend`.
    /// `--no-llvm-fallback` fails such a unit before rustc runs.
    #[test]
    fn no_llvm_fallback_refuses_target_code_rustflags_take_from_forge() {
        let f = Fixture::new("strict-rustflags");
        let strict = Ctx { cross: true, no_llvm_fallback: true, ..f.ctx.clone() };
        let abort = f.cmdline();
        let refused = |ctx: &Ctx, cmd: &str| parse_invocation(cmd).unwrap().refused(ctx);
        // MSVC only with FORGE_EXPERIMENTAL_WINDOWS=1.
        assert!(supported_target("wasm32-wasip1") && supported_target("wasm32-wasip2") && supported_target("wasm32-unknown-unknown"));
        // The threaded WASI target: shared memory, `+atomics`.
        assert!(supported_target("wasm32-wasip1-threads") && is_wasm32("wasm32-wasip1-threads"));
        for target in ["wasm32-wasip1", "wasm32-wasip1-threads", "wasm32-wasip2", "wasm32-unknown-unknown"] {
            let overridden = format!("{abort} --target={target} -Cpanic=unwind");
            assert!(parse_invocation(&overridden).unwrap().abort_overridden);
            assert!(refused(&strict, &overridden).is_some_and(|why| why.starts_with("would be compiled with LLVM, as it unwinds")), "{target}");
            // Abort: Forge's; without the option: LLVM's, as before.
            assert_eq!(refused(&strict, &format!("{abort} --target={target}")), None);
            assert_eq!(refused(&f.ctx, &overridden), None);
            // Host code in a cross build, and code that generates none.
            assert_eq!(refused(&strict, &format!("{abort} -Cpanic=unwind")), None);
            assert_eq!(refused(&strict, &overridden.replace("dep-info,metadata,link", "dep-info,metadata")), None);
        }
        // Forge compiles MSVC code that unwinds, as any other but wasm32's
        // without exception handling.
        let msvc = format!("{abort} --target={WINDOWS_MSVC} -Cpanic=unwind");
        let msvc = parse_invocation(&msvc).unwrap();
        assert_eq!(msvc.refused(&strict), None);
        assert_eq!(msvc.uses_forge(&strict), supported_target(WINDOWS_MSVC));
        // In a build for this machine with `panic = "abort"`, a unit that
        // only unwinds is host code; one whose abort was overridden is not.
        let unwinding = abort.replace("-C panic=abort", "-C panic=unwind");
        assert!(!parse_invocation(&unwinding).unwrap().abort_overridden);
        assert!(!parse_invocation(&format!("{abort} -Cpanic=unwind -Cpanic=abort")).unwrap().abort_overridden);

        // Another backend, in a cross build and in a build for this machine;
        // rustc takes the last `-Zcodegen-backend`.
        let native = Ctx { no_llvm_fallback: true, ..f.ctx.clone() };
        for (ctx, unit) in [(&strict, format!("{abort} --target=wasm32-wasip1")), (&native, abort.clone())] {
            for (flags, backend) in [
                ("-Zcodegen-backend=cranelift", "cranelift"),
                ("-Z codegen_backend=llvm", "llvm"),
                ("-Zcodegen-backend=/plugin.dylib -Zcodegen-backend=llvm", "llvm"),
            ] {
                let cmd = format!("{unit} {flags}");
                let why = format!("would be compiled with the codegen backend its flags select (-Zcodegen-backend={backend})");
                assert_eq!(refused(ctx, &cmd), Some(why), "{cmd}");
                assert_eq!(refused(&f.ctx, &cmd), None, "{cmd}");
            }
            // Forge's own plugin, named by the user.
            assert_eq!(refused(ctx, &format!("{unit} -Zcodegen-backend=llvm -Zcodegen-backend=/plugin.dylib")), None);
        }
        // Host code and proc-macros may use any backend.
        assert_eq!(refused(&native, &abort.replace("-C panic=abort", "-Zcodegen-backend=llvm")), None);
        assert_eq!(refused(&native, &format!("{} -Zcodegen-backend=llvm", abort.replace("--crate-type lib", "--crate-type proc-macro"))), None);
        // The standard library under `-Zbuild-std` is not checked:
        // `compiler_builtins` for wasm32 stays LLVM's, as the prebuilt one is.
        let builtins = format!("{abort} --target=wasm32-wasip1").replace("--crate-name foo", "--crate-name compiler_builtins");
        assert!(!parse_invocation(&builtins).unwrap().uses_forge(&strict));
        assert_eq!(refused(&strict, &builtins), None);
        let proc_macro = abort.replace("--crate-name foo", "--crate-name proc_macro");
        for target in ["x86_64-unknown-linux-gnu", "x86_64-unknown-linux-musl", "aarch64-unknown-linux-gnu"] {
            let cmd = format!("{proc_macro} --target={target}");
            assert!(parse_invocation(&cmd).unwrap().uses_forge(&strict), "{target}");
        }
        for target in ["wasm32-wasip1", "x86_64-apple-darwin"] {
            let cmd = format!("{proc_macro} --target={target}");
            assert!(!parse_invocation(&cmd).unwrap().uses_forge(&strict), "{target}");
        }
    }

    /// `wasm32-wasip2` is position-independent by default (its target's
    /// relocation model) and links statically: Forge's. A link the unit's
    /// own arguments make position-independent is LLVM's, on every wasm32
    /// target and on no other.
    #[test]
    fn wasm_position_independent_links_use_llvm() {
        let f = Fixture::new("wasm-pic-link");
        let ctx = Ctx { cross: true, ..f.ctx.clone() };
        let strict = Ctx { no_llvm_fallback: true, ..ctx.clone() };
        let forge = |cmd: &str| parse_invocation(cmd).unwrap().uses_forge(&ctx);
        let refused = |cmd: &str| parse_invocation(cmd).unwrap().refused(&strict);
        // The arguments rustc gets (one option may be two of them, and one
        // value may hold spaces), and the link argument that is reported.
        let pic_args: [(&[&str], &str); 9] = [
            (&["-Clink-arg=-shared"], "-shared"),
            (&["-C", "link-arg=--shared"], "--shared"),
            (&["-Clink-arg=--pie"], "--pie"),
            (&["--codegen", "link-arg=-pie"], "-pie"),
            (&["-Clink_arg=--experimental-pic"], "--experimental-pic"),
            (&["-Clink-args=--export=f --experimental-pic"], "--experimental-pic"),
            (&["-Zpre-link-arg=-shared"], "-shared"),
            (&["-Zpre-link-args=--no-entry --pie"], "--pie"),
            (&["-Clink-arg=-Wl,--no-entry,-shared"], "-Wl,--no-entry,-shared"),
        ];
        for target in ["wasm32-wasip2", "wasm32-wasip1", "wasm32-unknown-unknown"] {
            let lib = format!("{} --target {target}", f.cmdline());
            let bin = lib.replace("--crate-type lib", "--crate-type bin");
            let cdylib = lib.replace("--crate-type lib", "--crate-type cdylib");
            for unit in [&lib, &bin, &cdylib] {
                assert!(forge(unit), "{unit}");
                assert_eq!(refused(unit), None, "{unit}");
                // The relocation model is not a link argument.
                for model in ["-Crelocation-model=pic", "-C relocation-model=static", "-Crelocation-model=pie"] {
                    assert!(forge(&format!("{unit} {model}")), "{target} {model}");
                    assert_eq!(refused(&format!("{unit} {model}")), None, "{target} {model}");
                }
                for (flags, arg) in pic_args {
                    let mut a = args(unit);
                    a.extend(flags.iter().map(|flag| flag.to_string()));
                    let inv = Invocation::parse(a.iter().map(String::as_str)).unwrap();
                    assert_eq!(inv.wasm_pic_link_arg(), Some(arg), "{target} {flags:?}");
                    assert!(!inv.uses_forge(&ctx), "{target} {flags:?}");
                    let why = format!(
                        "would be compiled with LLVM, as its link arguments ask for a position-independent link (`{arg}`) and Forge compiles wasm32 code only for a static link"
                    );
                    assert_eq!(inv.refused(&strict), Some(why), "{target} {flags:?}");
                    assert_eq!(inv.refused(&ctx), None, "{target} {flags:?}");
                }
                // Other link arguments, and names that only contain one.
                for other in [
                    "-Clink-arg=--export=shared",
                    "-Clink-arg=--no-entry",
                    "-Clink-arg=--import-memory",
                    "-Clink-arg=-sharedx",
                    "-Clink-arg=--pie-off",
                    "-Clink-arg=-Wl,--export=pie",
                    "-L native=--pie",
                    "--cfg shared",
                ] {
                    assert!(forge(&format!("{unit} {other}")), "{target} {other}");
                }
            }
            // Another backend the flags select comes first.
            let named = format!("{bin} -Clink-arg=--pie -Zcodegen-backend=cranelift");
            assert!(refused(&named).is_some_and(|why| why.contains("-Zcodegen-backend=cranelift")), "{target}");
        }
        // No other target: `-shared` and `-pie` are ordinary links there.
        for target in ["aarch64-apple-darwin", "x86_64-unknown-linux-gnu", "aarch64-unknown-linux-musl"] {
            let unit = format!("{} --target {target} -Clink-arg=-shared -Clink-arg=-pie", f.cmdline());
            let inv = parse_invocation(&unit).unwrap();
            assert_eq!(inv.wasm_pic_link_arg(), None, "{target}");
            assert!(inv.uses_forge(&ctx), "{target}");
            assert_eq!(inv.refused(&strict), None, "{target}");
        }
    }

    /// `wasm32-wasip2` links with the target's own linker,
    /// `wasm-component-ld`, which wraps the module `wasm-ld` writes into a
    /// component: no default of Forge's names another linker for it.
    #[test]
    fn wasip2_links_with_the_target_s_component_linker() {
        let f = Fixture::new("wasip2-linker");
        let sysroot = f.dir.join("sysroot");
        for target in ["wasm32-wasip2", "wasm32-wasip1", "wasm32-unknown-unknown"] {
            let lib = format!("{} --target {target}", f.cmdline());
            let bin = lib.replace("--crate-type lib", "--crate-type bin");
            let cdylib = lib.replace("--crate-type lib", "--crate-type cdylib");
            let test = format!("{lib} --test");
            for host in ["aarch64-apple-darwin", "x86_64-apple-darwin", "aarch64-unknown-linux-gnu", "x86_64-unknown-linux-gnu", WINDOWS_MSVC] {
                let gcc_ld = sysroot.join("lib").join("rustlib").join(host).join("bin").join("gcc-ld");
                fs::create_dir_all(&gcc_ld).unwrap();
                fs::write(gcc_ld.join("ld.lld"), b"fake ld.lld").unwrap();
                let ctx = Ctx { cross: true, host: host.into(), sysroot: Some(sysroot.clone()), no_lld: NoLld::Off, ..f.ctx.clone() };
                for unit in [&lib, &bin, &cdylib, &test] {
                    let a = args(unit);
                    let inv = Invocation::parse(a.iter().map(String::as_str)).unwrap();
                    let mut extra = Vec::new();
                    assert_eq!(link_step(&ctx, &inv, &a, &mut extra), None, "{host} -> {unit}");
                    assert!(!default_cross_linker(&ctx, &inv, &mut extra), "{host} -> {unit}");
                    assert_eq!(default_linux_gnu_linker(&ctx, &inv, None, &mut extra), None, "{host} -> {unit}");
                    assert_eq!(extra, Vec::<String>::new(), "{host} -> {unit}");
                }
                let doctest = ["--test", "--target", target, "-Cpanic=abort"];
                assert!(rustdoc_linker_flags(host, doctest.into_iter()).is_empty(), "{host} -> {target}");
            }
        }
    }

    /// A unit `--no-llvm-fallback` refuses stops before the wrapper touches
    /// the target directory: rustc does not run (`false` would exit 1), and
    /// the library's Forge IR sidecar, retired before any compile, stays.
    /// (The `.forge-pending` incremental pointers, which depend on the
    /// process's environment and directory, are checked end to end in
    /// `tests/relocatable_workspace.rs`.)
    #[test]
    fn a_refused_unit_leaves_the_target_directory_alone() {
        let mut f = Fixture::new("strict-side-effects");
        let session = f.dir.join("session");
        fs::File::create_new(&session).unwrap();
        f.ctx.session = Some(session.clone());
        let strict = Ctx { cross: true, no_llvm_fallback: true, ..f.ctx.clone() };
        let cmd = format!("{} --target=wasm32-wasip1 -Cpanic=unwind", f.cmdline());
        let args: Vec<String> = cmd.split_whitespace().map(str::to_owned).collect();
        let inv = parse_invocation(&cmd).unwrap();
        let sidecar = inv.out_dir.join(format!("lib{}.forge-lto", inv.output_stem()));
        fs::write(&sidecar, b"ir").unwrap();

        let code = run_invocation(strict, parse_invocation(&cmd).unwrap(), &["false".into()], &args, &args, false, None, false);
        assert_eq!(code, 101);
        let log = fs::read_to_string(&session).unwrap();
        assert!(log.starts_with(&format!("{REFUSED_UNIT}\tfoo\t0\t0\twould be compiled with LLVM, as it unwinds")), "{log}");
        assert_eq!(fs::read(&sidecar).unwrap(), b"ir");

        // Without the option the unit goes to LLVM, and its sidecar goes.
        let code = run_invocation(f.ctx.clone(), parse_invocation(&cmd).unwrap(), &["false".into()], &args, &args, false, None, false);
        assert_eq!(code, 1);
        assert!(!sidecar.exists());
    }

    /// A `panic = "abort"` profile that `-C panic=unwind` in RUSTFLAGS
    /// overrides, in a build for this machine (Forge compiles code that
    /// unwinds on every host): the unit is still target code, and Forge's
    /// (not host code, and not LLVM's).
    #[test]
    fn target_code_whose_abort_rustflags_override_stays_forge_s() {
        let f = Fixture::new("abort-overridden");
        let inv = format!("{} -Cpanic=unwind", f.cmdline());
        let inv = parse_invocation(&inv).unwrap();
        assert!(inv.abort_overridden && !inv.panic_abort);
        for (host_macros, no_llvm_fallback) in [(false, false), (true, false), (false, true), (true, true)] {
            let ctx = Ctx { host_macros, no_llvm_fallback, ..f.ctx.clone() };
            assert!(inv.target_code(&ctx) && !inv.host_code(&ctx));
            assert!(inv.uses_forge(&ctx) && inv.refused(&ctx).is_none());
        }
        // The same library on the host side: no `-C panic=abort` to override.
        let host = f.cmdline().replace("-C panic=abort", "-Cpanic=unwind");
        let host = parse_invocation(&host).unwrap();
        assert!(host.host_code(&f.ctx) && !host.target_code(&f.ctx) && !host.uses_forge(&f.ctx));
    }

    /// With `--no-llvm-fallback`, a unit of target code is Forge's or
    /// refused, whatever the build, its target, panic flags and backend.
    #[test]
    fn no_llvm_fallback_leaves_no_target_code_to_another_backend() {
        let f = Fixture::new("strict-matrix");
        let base = f.cmdline().replace(" -C panic=abort", "");
        let targets = [String::new(), format!(" --target={HOST_TARGET}"), " --target=wasm32-wasip1".into(), format!(" --target={WINDOWS_MSVC}")];
        let mut target_units = 0;
        for (cross, unwind) in [(false, false), (false, true), (true, false), (true, true)] {
            let ctx = Ctx { cross, unwind, no_llvm_fallback: true, ..f.ctx.clone() };
            for target in targets.iter().filter(|t| t.strip_prefix(" --target=").is_none_or(supported_target)) {
                for panic in ["", " -C panic=abort", " -C panic=abort -Cpanic=unwind", " -Cpanic=unwind"] {
                    for backend in ["", " -Zcodegen-backend=llvm", " -Zcodegen_backend=cranelift"] {
                        let cmd = format!("{base}{target}{panic}{backend}");
                        let inv = parse_invocation(&cmd).unwrap();
                        if inv.target_code(&ctx) {
                            target_units += 1;
                            assert_ne!(inv.uses_forge(&ctx), inv.refused(&ctx).is_some(), "cross={cross} unwind={unwind}: {cmd}");
                        }
                    }
                }
            }
        }
        assert!(target_units > 0);
    }

    #[test]
    fn full_length_library_names_keep_their_transitive_identity() {
        let f = Fixture::new("long-extern");
        let dep = Path::new(&f.paths.out_dir).join(format!("{}.rlib", "x".repeat(250)));
        fs::write(&dep, b"metadata").unwrap();
        let sha = file_sha(&dep).unwrap();
        write_id(&dep, "producer", &sha, true);
        assert_eq!(extern_id(&dep), (unit_id("producer", &sha), true));
    }

    #[test]
    fn rewritten_externs_cannot_reuse_a_transitive_id_by_preserving_mtime() {
        let f = Fixture::new("extern-bytes");
        let dep = Path::new(&f.paths.out_dir).join("libdep-1.rmeta");
        fs::write(&dep, b"old").unwrap();
        let sha = file_sha(&dep).unwrap();
        write_id(&dep, "producer", &sha, true);
        assert_eq!(extern_id(&dep), (unit_id("producer", &sha), true));
        let metadata = dep.metadata().unwrap();
        fs::write(&dep, b"new").unwrap();
        fs::OpenOptions::new().write(true).open(&dep).unwrap().set_modified(metadata.modified().unwrap()).unwrap();
        let raw = (format!("raw:{}", file_sha(&dep).unwrap()), false);
        assert_eq!(extern_id(&dep), raw);
        fs::write(id_file(&dep), format!("1\t{}\tlegacy\t1\n", stamp(&metadata))).unwrap();
        assert_eq!(extern_id(&dep), raw);
    }

    #[test]
    fn large_explicit_link_inputs_are_keyed_by_bytes() {
        let f = Fixture::new("link-input");
        let cmd = format!("{} -C link-arg=objects/large.o", f.cmdline());
        let inv = parse_invocation(&cmd).unwrap();
        let key = || level1_key(&f.ctx, &inv, f.dir.to_str().unwrap(), &f.paths, &f.env, &[], true).0;
        let dir = f.dir.join("objects");
        fs::create_dir(&dir).unwrap();
        let mut file = fs::File::create(dir.join("large.o")).unwrap();
        file.set_len((16 << 20) + 1).unwrap();
        let mtime = file.metadata().unwrap().modified().unwrap();
        let original = key();
        file.write_all(b"x").unwrap();
        file.set_modified(mtime).unwrap();
        assert_ne!(key(), original);
        drop(file);
        #[cfg(windows)]
        {
            let noext = dir.join("noext");
            fs::write(&noext, b"first").unwrap();
            let cmd = format!("{} -C link-arg=objects\\noext", f.cmdline());
            let inv = parse_invocation(&cmd).unwrap();
            let key = || level1_key(&f.ctx, &inv, f.dir.to_str().unwrap(), &f.paths, &f.env, &[], true).0;
            let before = key();
            fs::write(&noext, b"second").unwrap();
            assert_ne!(key(), before);
        }
    }

    /// The inputs `--explain-misses` records come from the hashing of the
    /// key itself: one setting changed is that input changed, and nothing
    /// else.
    #[test]
    fn key_records_name_the_one_input_that_changed() {
        let mut f = Fixture::new("key-items");
        let items_of = |f: &Fixture, cmdline: &str| {
            let inv = parse_invocation(cmdline).unwrap();
            let mut items = Vec::new();
            let key = key_with_items(&f.ctx, &inv, "/reg/foo-1.2.3", &f.paths, &f.env, &[], inv.uses_forge(&f.ctx), Some(&mut items)).0;
            assert_eq!(key, f.key_of(cmdline));
            explain::KeyRecord::new("foo", "1.2.3", "foo", "lib", "src/lib.rs", items)
        };
        let base = f.cmdline();
        let before = items_of(&f, &base);
        let changed = |now: &explain::KeyRecord| explain::diff(now, &before).into_iter().map(|c| (c.dim, c.what)).collect::<Vec<_>>();
        let one = |dim: &str, what: &str| vec![(dim.to_owned(), vec![what.to_owned()])];
        assert_eq!(changed(&items_of(&f, &base)), vec![]);
        assert_eq!(changed(&items_of(&f, &base.replace("opt-level=3", "opt-level=2"))), one("profile", "-C opt-level: 3 → 2"));
        assert_eq!(changed(&items_of(&f, &format!("{base} -C target-cpu=native"))), one("codegen flags", "added -C target-cpu=native"));
        assert_eq!(changed(&items_of(&f, &format!("{base} --cfg feature=\"alloc\""))), one("features", "added feature=\"alloc\""));
        // At the end of the arguments: what follows is the same either way.
        assert_eq!(changed(&items_of(&f, &format!("{base} --target x86_64-unknown-linux-gnu"))), one("target", "added --target=x86_64-unknown-linux-gnu"));
        assert_eq!(changed(&items_of(&f, &base.replace("metadata=abc", "metadata=abd"))), one("metadata", "-C metadata changed"));
        assert_eq!(changed(&items_of(&f, &format!("{base} -C link-arg=/home/me/secret.ld"))), one("linker and files", "added -C link-arg"));
        f.env.insert("SOURCE_DATE_EPOCH".into(), "1".into());
        assert_eq!(changed(&items_of(&f, &base)), one("env", "added SOURCE_DATE_EPOCH"));
        f.env.insert("CARGO_PKG_VERSION".into(), "1.2.4".into());
        f.env.remove("SOURCE_DATE_EPOCH");
        assert_eq!(changed(&items_of(&f, &base)), one("env", "CARGO_PKG_VERSION: 1.2.3 → 1.2.4"));
        f.env.insert("CARGO_PKG_VERSION".into(), "1.2.3".into());
        f.ctx.rustc_id = "rustc 1.1".into();
        assert_eq!(changed(&items_of(&f, &base)), one("toolchain", "rustc changed"));
        // Values are shown for settings, never for what may be a path or a secret.
        let leaky = [
            "-C link-arg=/home/me/secret.ld",
            "-C ar=/home/me/secret/ar",
            "-C llvm-args=-load=/home/me/secret.so",
            "-C linker-plugin-lto=/home/me/secret.so",
            "-Z dump-mir-dir=/home/me/secret",
            "--cfg data_dir=\"/home/me/secret\"",
            "--target /home/me/secret.json",
        ];
        let shown = items_of(&f, &format!("{base} {}", leaky.join(" "))).to_text();
        assert!(!shown.contains("secret") && !shown.contains(&f.paths.target_dir), "{shown}");
        // The root source file: in its package, as the key spells it, or a digest.
        let paths = &f.paths;
        let target_dir = &paths.target_dir;
        // Absolute on this platform: Windows wants a drive.
        let root = if cfg!(windows) { "C:/home/me" } else { "/home/me" };
        assert_eq!(explain_source(&format!("{root}/.cargo/registry/src/x/serde-1.0.0/src/lib.rs"), &format!("{root}/.cargo/registry/src/x/serde-1.0.0"), paths), "src/lib.rs");
        assert_eq!(explain_source("base/src/lib.rs", &format!("{root}/work/base"), paths), "base/src/lib.rs");
        assert_eq!(explain_source(&format!("{target_dir}/release/build/x-1/out/probe.rs"), &format!("{root}/work/x"), paths), "$TARGET/release/build/x-1/out/probe.rs");
        let elsewhere = explain_source(&format!("{root}/secret/lib.rs"), &format!("{root}/work/x"), paths);
        assert!(elsewhere.starts_with("external:") && !elsewhere.contains("secret"), "{elsewhere}");
    }

    #[test]
    fn key_changes_with_everything_that_changes_the_output() {
        let mut f = Fixture::new("key");
        let base = f.cmdline();
        let k = f.key_of(&base);
        assert_eq!(k, f.key_of(&base), "the key is deterministic");
        let mut seen = std::collections::HashSet::from([k.clone()]);
        let mut differs = |what: &str, key: String| assert!(seen.insert(key), "{what} must change the key");

        differs("an opt flag", f.key_of(&base.replace("opt-level=3", "opt-level=2")));
        differs("a feature", f.key_of(&format!("{base} --cfg feature=\"alloc\"")));
        differs("a removed feature", f.key_of(&base.replace("--cfg feature=\"std\"", "")));
        differs("a cfg", f.key_of(&format!("{base} --cfg tokio_unstable")));
        differs("a RUSTFLAGS flag", f.key_of(&format!("{base} -C target-cpu=native")));
        differs("the crate version (source path)", f.key_of(&base.replace("foo-1.2.3", "foo-1.2.4")));
        differs("cargo's metadata hash", f.key_of(&base.replace("metadata=abc", "metadata=abd")));
        differs("the target triple", f.key_of(&format!("{base} --target aarch64-apple-darwin")));
        differs("the crate type", f.key_of(&base.replace("--crate-type lib", "--crate-type dylib")));
        differs("the panic strategy (and so the backend)", f.key_of(&base.replace("-C panic=abort", "")));
        differs("debug info", f.key_of(&format!("{base} -C debuginfo=2")));

        f.ctx.rustc_id = "rustc 1.1".into();
        differs("the rustc version", f.key_of(&base));
        f.ctx.backend_id = "plugin-hash-2".into();
        differs("the plugin", f.key_of(&base));
        f.ctx.backend = None;
        f.ctx.backend_id = "llvm".into();
        differs("the backend", f.key_of(&base));

        f.env.insert("CARGO_PKG_VERSION".into(), "1.2.4".into());
        differs("a cargo env var", f.key_of(&base));
        f.env.insert("FORGE_OPT".into(), "0".into());
        differs("a plugin knob", f.key_of(&base));

        // A dependency whose bytes change changes the key ...
        fs::write(Path::new(&f.paths.out_dir).join("libdep-1.rmeta"), b"other metadata").unwrap();
        differs("a dependency's content", f.key_of(&base));
        // ... and so does one whose recorded identity changes.
        let dep = Path::new(&f.paths.out_dir).join("libdep-1.rmeta");
        let sha = file_sha(&dep).unwrap();
        write_id(&dep, "id-a", &sha, true);
        differs("a dependency's id", f.key_of(&base));
        write_id(&dep, "id-b", &sha, true);
        differs("a dependency's id (2)", f.key_of(&base));
        // An id that no longer describes the file on disk is ignored.
        let with_id = f.key_of(&base);
        fs::write(&dep, b"rebuilt behind forge's back!").unwrap();
        assert_ne!(with_id, f.key_of(&base));
        assert!(!extern_id(&dep).1);

        // A file named by a codegen flag is keyed by content.
        let script = f.dir.join("link.ld");
        fs::write(&script, "SECTIONS {}").unwrap();
        let linked = format!("{base} -C link-arg=-Wl,-T,{}", script.display());
        differs("a linker script", f.key_of(&linked));
        fs::write(&script, "SECTIONS { . = 0x1000; }").unwrap();
        differs("the linker script's content", f.key_of(&linked));
        let def = f.dir.join("exports.def");
        fs::write(&def, "EXPORTS\n  foo\n").unwrap();
        let msvc_def = format!("{base} -C link-arg=/DEF:{}", def.display());
        differs("an MSVC module-definition file", f.key_of(&msvc_def));
        fs::write(&def, "EXPORTS\n  foo\n  bar\n").unwrap();
        differs("the module-definition file's content", f.key_of(&msvc_def));

        // Build-script output is keyed by content.
        let out = f.dir.join("proj/target/release/build/foo-1/out");
        f.set_build_output(&out);
        fs::write(out.join("gen.rs"), "pub fn a() {}").unwrap();
        differs("OUT_DIR", f.key_of(&base));
        fs::write(out.join("gen.rs"), "pub fn b() {}").unwrap();
        differs("generated code", f.key_of(&base));
        fs::write(out.parent().unwrap().join("output"), "cargo:rustc-env=SECRET=1\n").unwrap();
        differs("what the build script told cargo", f.key_of(&base));
    }

    #[test]
    fn external_native_archives_invalidate_replays() {
        let f = Fixture::new("external-native");
        let dir = f.dir.join("native");
        fs::create_dir(&dir).unwrap();
        let archive = dir.join("libchoice.a");
        let cmd = format!("{} -L native={}", f.cmdline(), dir.display());
        let inv = parse_invocation(&cmd).unwrap();
        let key = || level1_key(&f.ctx, &inv, "/project", &f.paths, &f.env, &[], true);
        fs::write(&archive, b"!<arch>\nfirst").unwrap();
        let (first, _, reason, _) = key();
        assert!(reason.is_none());
        fs::write(&archive, b"!<arch>\nother").unwrap();
        assert_ne!(key().0, first);
        fs::write(&archive, b"!<thin>\n").unwrap();
        assert!(key().2.is_some());
    }

    #[test]
    fn linker_search_dirs_track_external_archives_and_reject_thin_or_plain_files() {
        let f = Fixture::new("linker-search-dirs");
        let dir = f.dir.join("ext-libs");
        fs::create_dir(&dir).unwrap();
        let archive = dir.join("libext.a");
        let base: Vec<String> = args(&f.cmdline().replace("--crate-type lib", "--crate-type bin"));
        let d = dir.display().to_string();
        let forms: Vec<Vec<String>> = vec![
            vec!["-C".into(), format!("link-arg=-L{d}")],
            vec!["-C".into(), format!("link-arg=-Wl,-L,{d}")],
            vec!["-C".into(), format!("link-arg=-Wl,-L{d}")],
            vec!["-C".into(), format!("link-args=-L {d}")],
            vec!["-C".into(), "link-arg=-L".into(), "-C".into(), format!("link-arg={d}")],
            vec!["-Z".into(), format!("pre-link-arg=-L{d}")],
        ];
        for extra in forms {
            let argv: Vec<String> = base.iter().cloned().chain(extra.clone()).collect();
            let inv = Invocation::parse(argv.iter().map(String::as_str)).unwrap();
            let key = || level1_key(&f.ctx, &inv, f.dir.to_str().unwrap(), &f.paths, &f.env, &[], true);
            fs::write(&archive, b"!<arch>\nfirst").unwrap();
            let (first, _, reason, _) = key();
            assert_eq!(reason, None, "{extra:?}");
            fs::write(&archive, b"!<arch>\nsecond").unwrap();
            assert_ne!(key().0, first, "{extra:?}");
            fs::write(&archive, b"!<thin>\n").unwrap();
            assert_eq!(key().2, Some("untracked build input"), "{extra:?}");
            fs::write(&archive, b"plain").unwrap();
            assert_eq!(key().2, Some("untracked build input"), "{extra:?}");
        }
        // A library does not link: the directory cannot make it uncacheable.
        let argv: Vec<String> = args(&f.cmdline()).into_iter().chain(["-C".into(), format!("link-arg=-L{d}")]).collect();
        let inv = Invocation::parse(argv.iter().map(String::as_str)).unwrap();
        assert_eq!(level1_key(&f.ctx, &inv, f.dir.to_str().unwrap(), &f.paths, &f.env, &[], true).2, None);
    }

    #[test]
    fn external_native_dir_keys_validated_mixed_libraries() {
        let f = Fixture::new("external-native-mixed");
        let dir = f.dir.join("ext-libs");
        fs::create_dir(&dir).unwrap();
        let archive = dir.join("libext.a");
        let dylib = dir.join("libext.dylib");
        let subdir = dir.join("pkgconfig");
        fs::create_dir(&subdir).unwrap();
        let nested = subdir.join("libext.pc");
        for (target, magic, changed_magic) in [
            (
                "aarch64-apple-darwin",
                b"\xcf\xfa\xed\xfe\x00\x00\x00\x00".as_slice(),
                b"\xcf\xfa\xed\xfe\x00\x00\x00\x01".as_slice(),
            ),
            (
                "x86_64-unknown-linux-gnu",
                b"\x7fELF\x02\x01\x01\x00".as_slice(),
                b"\x7fELF\x02\x01\x01\x01".as_slice(),
            ),
        ] {
            let cmd = format!("{} -L native={} --target={target}", f.cmdline(), dir.display());
            let inv = parse_invocation(&cmd).unwrap();
            let key = || level1_key(&f.ctx, &inv, "/project", &f.paths, &f.env, &[], true);
            fs::write(&archive, b"!<arch>\nv1").unwrap();
            fs::write(&dylib, magic).unwrap();
            fs::write(&nested, "pc-v1").unwrap();
            let (first, _, reason, _) = key();
            assert_eq!(reason, None, "{target}");

            // Contents of subdirectories are not part of the key (-L does not recurse).
            fs::write(&nested, "pc-v2").unwrap();
            assert_eq!(key().0, first, "{target}: pkgconfig contents are ignored");

            // Same-size/same-mtime rewrites of archives and dylibs change the key.
            let archive_mtime = fs::metadata(&archive).unwrap().modified().unwrap();
            fs::write(&archive, b"!<arch>\nv2").unwrap();
            fs::File::options().write(true).open(&archive).unwrap().set_modified(archive_mtime).unwrap();
            let (archive_key, _, reason, _) = key();
            assert_eq!(reason, None, "{target}");
            assert_ne!(archive_key, first, "{target}: archive content");
            let dylib_mtime = fs::metadata(&dylib).unwrap().modified().unwrap();
            fs::write(&dylib, changed_magic).unwrap();
            fs::File::options().write(true).open(&dylib).unwrap().set_modified(dylib_mtime).unwrap();
            let (dylib_key, _, reason, _) = key();
            assert_eq!(reason, None, "{target}");
            assert_ne!(dylib_key, archive_key, "{target}: dylib content");

            // Adding and removing a library entry changes the key.
            let extra = dir.join("libextra.dylib");
            fs::write(&extra, magic).unwrap();
            let (with_extra, _, reason, _) = key();
            assert_eq!(reason, None, "{target}");
            assert_ne!(with_extra, dylib_key, "{target}: added library");
            fs::remove_file(&extra).unwrap();
            assert_eq!(key().0, dylib_key, "{target}: removed library");

            // Removing a directory changes the key; turning it into a file
            // changes the entry kind while staying cacheable; recreating it
            // returns to the same directory-only digest.
            fs::remove_file(&nested).unwrap();
            fs::remove_dir(&subdir).unwrap();
            let (without_subdir, _, reason, _) = key();
            assert_eq!(reason, None, "{target}");
            assert_ne!(without_subdir, dylib_key, "{target}: removed directory");
            fs::write(&subdir, b"!<arch>\nfile-not-dir").unwrap();
            let (file_instead, _, reason, _) = key();
            assert_eq!(reason, None, "{target}");
            assert_ne!(file_instead, without_subdir, "{target}: dir became file");
            fs::remove_file(&subdir).unwrap();
            fs::create_dir(&subdir).unwrap();
            assert_eq!(key().0, dylib_key, "{target}: recreated directory ignores contents");
            fs::write(&nested, "pc-v1").unwrap();
        }
    }

    #[test]
    fn external_native_dir_rejects_unvalidated_entries_and_non_native_kinds() {
        let f = Fixture::new("external-native-reject");
        let dir = f.dir.join("ext-libs");
        fs::create_dir(&dir).unwrap();
        fs::create_dir(dir.join("pkgconfig")).unwrap();
        fs::write(dir.join("libext.a"), b"!<arch>\nvalid").unwrap();
        fs::write(dir.join("libext.so"), b"\x7fELF\x02\x01\x01\x00").unwrap();
        let cmd = format!("{} -L native={} --target=x86_64-unknown-linux-gnu", f.cmdline(), dir.display());
        let inv = parse_invocation(&cmd).unwrap();
        let key = || level1_key(&f.ctx, &inv, "/project", &f.paths, &f.env, &[], true);
        let (_, _, reason, _) = key();
        assert_eq!(reason, None);

        for (name, bytes) in [
            ("libthin.a", b"!<thin>\n/ext/a.o/\n".as_slice()),
            ("libscript.so", b"/* GNU ld script */\nGROUP ( /ext/libfoo.so.1 )\n".as_slice()),
            ("libmac.dylib", b"\xcf\xfa\xed\xfe\x00\x00\x00\x00".as_slice()),
            ("notes.txt", b"plain unknown file".as_slice()),
        ] {
            let bad = dir.join(name);
            fs::write(&bad, bytes).unwrap();
            let (_, complete, reason, _) = key();
            assert!(!complete, "{name}");
            assert_eq!(reason, Some("untracked build input"), "{name}");
            fs::remove_file(&bad).unwrap();
        }
        // Apple targets require Mach-O; this directory holds an ELF library.
        let apple_cmd = format!("{} -L native={} --target=aarch64-apple-darwin", f.cmdline(), dir.display());
        let apple_inv = parse_invocation(&apple_cmd).unwrap();
        let (_, complete, reason, _) = level1_key(&f.ctx, &apple_inv, "/project", &f.paths, &f.env, &[], true);
        assert!(!complete);
        assert_eq!(reason, Some("untracked build input"));

        // Other search kinds never adopt the mixed-directory rule.
        for kind in ["framework", "crate", "all"] {
            let cmd = format!("{} -L {kind}={} --target=x86_64-unknown-linux-gnu", f.cmdline(), dir.display());
            let inv = parse_invocation(&cmd).unwrap();
            let (_, complete, reason, _) = level1_key(&f.ctx, &inv, "/project", &f.paths, &f.env, &[], true);
            assert!(!complete, "{kind}");
            assert_eq!(reason, Some("untracked build input"), "{kind}");
        }
    }

    #[test]
    fn external_native_dir_validates_explicit_and_raw_library_requests() {
        let f = Fixture::new("external-native-requests");
        let dir = f.dir.join("ext-libs");
        fs::create_dir(&dir).unwrap();
        fs::create_dir(dir.join("pkgconfig")).unwrap();
        let archive = dir.join("libfoo.a");
        fs::write(&archive, b"!<arch>\nv1").unwrap();
        let base = f.cmdline().replace("--crate-type lib", "--crate-type bin");
        let run = |extra: &str| {
            let cmd = format!("{base} -L native={} --target=x86_64-unknown-linux-gnu {extra}", dir.display());
            let inv = parse_invocation(&cmd).unwrap();
            level1_key(&f.ctx, &inv, "/project", &f.paths, &f.env, &[], true)
        };
        let (first, _, reason, _) = run("-l static=foo");
        assert_eq!(reason, None);
        fs::write(&archive, b"!<arch>\nv2").unwrap();
        let (second, _, reason, _) = run("-l static=foo");
        assert_eq!(reason, None);
        assert_ne!(second, first, "local explicit library stays content-sensitive");
        let (raw_first, _, reason, _) = run("-C link-arg=-Wl,-l,foo");
        assert_eq!(reason, None);
        fs::write(&archive, b"!<arch>\nv3").unwrap();
        let (raw_second, _, reason, _) = run("-C link-arg=-Wl,-l,foo");
        assert_eq!(reason, None);
        assert_ne!(raw_second, raw_first, "local raw library stays content-sensitive");

        for extra in [
            "-l dylib:+as-needed=foo",
            "-l dylib:-as-needed=foo",
            "-l framework=CoreFoundation",
            "-l framework:+as-needed=CoreFoundation",
            "-C link-arg=-Xlinker -C link-arg=-l -C link-arg=-Xlinker -C link-arg=foo",
            "-C link-arg=-Wl,-weak-lfoo",
        ] {
            let (_, _, reason, _) = run(extra);
            assert_eq!(reason, None, "{extra}");
        }

        for extra in [
            "-l static:+verbatim=/abs/libfoo.a",
            "-l static:+whole-archive,+verbatim=libfoo.a",
            "-l static=../libfoo",
            "-l static=foo/bar",
            "-l static=foo\\bar",
            "-l static=:foo",
            "-l static=foo:",
            "-l framework=../CoreFoundation",
            "-l framework:+verbatim=CoreFoundation",
            "-l unknown=foo",
            "-C link-arg=-Wl,-l,../libfoo.a",
            "-C link-arg=-Wl,-l:../libfoo.a",
            "-C link-arg=-l:../libfoo.a",
            "-C link-arg=-l../libfoo.a",
            "-C link-arg=-l -C link-arg=../libfoo.a",
            "-C link-arg=-Xlinker -C link-arg=-l -C link-arg=-Xlinker -C link-arg=:../x.a",
            "-C link-arg=-Xlinker -C link-arg=-l:../x.a",
            "-C link-arg=-Xlinker",
            "-C link-arg=-Wl,-weak-lsub/foo",
            "-C link-arg=-reexport-l../x",
            "-C link-arg=-lazy-l -C link-arg=../x",
            "-C link-arg=-upward-l:../x.dylib",
            "-C link-arg=-needed-l../x",
            "-C link-arg=-hidden-lsub/foo",
            "-C link-arg=-weak-l",
        ] {
            let (_, _, reason, _) = run(extra);
            assert_eq!(reason, Some("untracked build input"), "{extra}");
        }

        // Also verify `-Xlinker -l -Xlinker :../x.a` passed via a single `-C link-args=...`.
        let mut argv: Vec<String> = args(&base);
        argv.push("-L".into());
        argv.push(format!("native={}", dir.display()));
        argv.push("--target=x86_64-unknown-linux-gnu".into());
        argv.push("-C".into());
        argv.push("link-args=-Xlinker -l -Xlinker :../x.a".into());
        let inv = Invocation::parse(argv.iter().map(String::as_str)).unwrap();
        let (_, _, reason, _) = level1_key(&f.ctx, &inv, "/project", &f.paths, &f.env, &[], true);
        assert_eq!(reason, Some("untracked build input"));
    }

    #[test]
    #[cfg(unix)]
    fn external_lib_dir_key_skips_system_directories_when_system_key_bails() {
        let f = Fixture::new("external-native-system-gate");
        let cmd = format!("{} -l static:+verbatim=/abs/libfoo.a --target=x86_64-unknown-linux-gnu", f.cmdline());
        let inv = parse_invocation(&cmd).unwrap();
        let system = Path::new("/usr/lib");
        assert!(is_system_lib_dir(system));
        assert!(system_lib_dir_key(system, &inv).is_none(), "system keying must bail on +verbatim");
        assert!(external_lib_dir_key(system, &inv, None, true).is_none(), "new external path must never digest a system dir");

        let dir = f.dir.join("ext-libs");
        fs::create_dir(&dir).unwrap();
        fs::create_dir(dir.join("pkgconfig")).unwrap();
        fs::write(dir.join("libfoo.a"), b"!<arch>\n").unwrap();
        assert!(external_lib_dir_key(&dir, &inv, None, true).is_none());
        let ok = format!("{} --target=x86_64-unknown-linux-gnu", f.cmdline());
        let ok_inv = parse_invocation(&ok).unwrap();
        assert!(external_lib_dir_key(&dir, &ok_inv, None, false).is_none());
        assert!(external_lib_dir_key(&dir, &ok_inv, None, true).is_some());
    }

    #[test]
    fn linker_search_args_use_validated_external_native_dirs() {
        let f = Fixture::new("linker-search-mixed");
        let dir = f.dir.join("ext-libs");
        fs::create_dir(&dir).unwrap();
        let archive = dir.join("libext.a");
        let dylib = dir.join("libext.so");
        let subdir = dir.join("pkgconfig");
        fs::create_dir(&subdir).unwrap();
        let nested = subdir.join("libext.pc");
        let base: Vec<String> = args(&f.cmdline().replace("--crate-type lib", "--crate-type bin"));
        let forms: Vec<Vec<String>> = vec![
            vec!["-C".into(), format!("link-arg=-L{}", dir.display())],
            vec!["-C".into(), format!("link-arg=-Wl,-L,{}", dir.display())],
            vec!["-C".into(), "link-arg=-L".into(), "-C".into(), format!("link-arg={}", dir.display())],
            vec!["-Z".into(), format!("pre-link-arg=-L{}", dir.display())],
        ];
        for extra in forms {
            let argv: Vec<String> = base
                .iter()
                .cloned()
                .chain(["--target=x86_64-unknown-linux-gnu".to_string()])
                .chain(extra.clone())
                .collect();
            let inv = Invocation::parse(argv.iter().map(String::as_str)).unwrap();
            let key = || level1_key(&f.ctx, &inv, "/project", &f.paths, &f.env, &[], true);
            fs::write(&archive, b"!<arch>\nv1").unwrap();
            fs::write(&dylib, b"\x7fELF\x02\x01\x01\x00").unwrap();
            fs::write(&nested, "pc-v1").unwrap();
            let (first, _, reason, _) = key();
            assert_eq!(reason, None, "{extra:?}");
            fs::write(&nested, "pc-v2").unwrap();
            assert_eq!(key().0, first, "{extra:?}: subdir contents ignored");
            fs::write(&archive, b"!<arch>\nv2").unwrap();
            let (changed, _, reason, _) = key();
            assert_eq!(reason, None, "{extra:?}");
            assert_ne!(changed, first, "{extra:?}: archive content");
            fs::write(&dylib, b"GROUP ( /ext/libfoo.so.1 )\n").unwrap();
            let (_, complete, reason, _) = key();
            assert!(!complete, "{extra:?}");
            assert_eq!(reason, Some("untracked build input"), "{extra:?}");
        }
    }

    #[test]
    #[cfg(unix)]
    fn external_native_dir_handles_file_and_directory_symlinks() {
        use std::os::unix::fs::symlink;

        let f = Fixture::new("external-native-symlinks");
        let dir = f.dir.join("ext-libs");
        fs::create_dir(&dir).unwrap();
        fs::write(dir.join("libext.a"), b"!<arch>\nv1").unwrap();
        let real_dylib = f.dir.join("real-libext.so");
        fs::write(&real_dylib, b"\x7fELF\x02\x01\x01\x00").unwrap();
        symlink(&real_dylib, dir.join("libext.so")).unwrap();
        let pkgconfig = dir.join("pkgconfig");
        fs::create_dir(&pkgconfig).unwrap();
        fs::write(pkgconfig.join("libext.pc"), "pc-v1").unwrap();
        let real_sub = f.dir.join("real-sub");
        fs::create_dir(&real_sub).unwrap();
        fs::write(real_sub.join("nested"), "nested-v1").unwrap();
        symlink(&real_sub, dir.join("linked-dir")).unwrap();
        let cmd = format!("{} -L native={} --target=x86_64-unknown-linux-gnu", f.cmdline(), dir.display());
        let inv = parse_invocation(&cmd).unwrap();
        let key = || level1_key(&f.ctx, &inv, "/project", &f.paths, &f.env, &[], true);
        let (first, _, reason, _) = key();
        assert_eq!(reason, None);

        // Changing bytes behind a file symlink changes the key.
        fs::write(&real_dylib, b"\x7fELF\x02\x01\x01\x01").unwrap();
        let (dylib_changed, _, reason, _) = key();
        assert_eq!(reason, None);
        assert_ne!(dylib_changed, first);

        // A symlinked directory is only a name+dir entry; its contents are ignored.
        fs::write(real_sub.join("nested"), "nested-v2").unwrap();
        assert_eq!(key().0, dylib_changed);
        // Switching a symlink from a directory to a file changes its kind/key.
        fs::remove_file(dir.join("linked-dir")).unwrap();
        symlink(&real_dylib, dir.join("linked-dir")).unwrap();
        let (kinds_changed, _, reason, _) = key();
        assert_eq!(reason, None);
        assert_ne!(kinds_changed, dylib_changed);
        fs::remove_file(dir.join("linked-dir")).unwrap();
        symlink(&real_sub, dir.join("linked-dir")).unwrap();

        // Broken symlinks and symlinks to unknown files fail closed.
        symlink(f.dir.join("missing-target"), dir.join("libbroken.so")).unwrap();
        let (_, complete, reason, _) = key();
        assert!(!complete);
        assert_eq!(reason, Some("untracked build input"));
        fs::remove_file(dir.join("libbroken.so")).unwrap();
        let script = f.dir.join("real-script.so");
        fs::write(&script, b"GROUP ( /ext/libfoo.so.1 )\n").unwrap();
        symlink(&script, dir.join("libscript.so")).unwrap();
        let (_, complete, reason, _) = key();
        assert!(!complete);
        assert_eq!(reason, Some("untracked build input"));
        fs::remove_file(dir.join("libscript.so")).unwrap();
        assert_eq!(key().0, dylib_changed);
    }

    #[test]
    #[cfg(any(unix, windows))]
    fn external_native_dir_memoizes_until_library_changes() {
        let mut f = Fixture::new("external-native-memo");
        f.ctx.session = Some(f.dir.join("forge-session"));
        let memo = memo_dir(f.ctx.session.as_ref().unwrap());
        let dir = f.dir.join("ext-libs");
        fs::create_dir(&dir).unwrap();
        let pkgconfig = dir.join("pkgconfig");
        fs::create_dir(&pkgconfig).unwrap();
        fs::write(pkgconfig.join("libext.pc"), "pc-v1").unwrap();
        let archive = dir.join("libext.a");
        let dylib = dir.join("libext.so");
        fs::write(&archive, b"!<arch>\nv1").unwrap();
        fs::write(&dylib, b"\x7fELF\x02\x01\x01\x00").unwrap();

        // Files this young are hashed without being remembered on coarse-clock filesystems.
        std::thread::sleep(std::time::Duration::from_millis(50));

        let mut hashed_files = 0usize;
        let first = external_lib_dir_with(
            &dir,
            false,
            Some(&memo),
            MAX_EXTERNAL_LIB_ENTRIES,
            MAX_EXTERNAL_LIB_BYTES,
            |path, kind, md, id, limit| {
                hashed_files += 1;
                hash_library_streaming(path, kind, false, md, id, limit)
            },
        )
        .unwrap();
        assert_eq!(hashed_files, 2);
        assert_eq!(first, external_lib_dir(&dir, false, None).unwrap());
        let memo_entries: Vec<_> = fs::read_dir(&memo).unwrap().map(|e| e.unwrap().path()).collect();
        assert_eq!(memo_entries.len(), 1);
        assert!(memo_entries[0].file_name().unwrap().to_str().unwrap().starts_with("extlib-"));

        // Second lookup hits the memo without hashing any library files.
        hashed_files = 0;
        let second = external_lib_dir_with(
            &dir,
            false,
            Some(&memo),
            MAX_EXTERNAL_LIB_ENTRIES,
            MAX_EXTERNAL_LIB_BYTES,
            |path, kind, md, id, limit| {
                hashed_files += 1;
                hash_library_streaming(path, kind, false, md, id, limit)
            },
        )
        .unwrap();
        assert_eq!(second, first);
        assert_eq!(hashed_files, 0);

        // Plant a sentinel digest to prove the memo value is returned directly
        // even after editing files inside an ignored subdirectory.
        let planted = "0".repeat(64);
        fs::write(&memo_entries[0], &planted).unwrap();
        fs::write(pkgconfig.join("libext.pc"), "pc-v2").unwrap();
        assert_eq!(external_lib_dir(&dir, false, Some(&memo)).unwrap(), planted);

        // A same-size, same-mtime rewrite of a library invalidates the memo via ctime.
        let archive_mtime = fs::metadata(&archive).unwrap().modified().unwrap();
        fs::write(&archive, b"!<arch>\nv2").unwrap();
        fs::File::options().write(true).open(&archive).unwrap().set_modified(archive_mtime).unwrap();
        let updated = external_lib_dir(&dir, false, Some(&memo)).unwrap();
        assert_ne!(updated, planted);
        assert_ne!(updated, first);
        assert_eq!(updated, external_lib_dir(&dir, false, None).unwrap());

        // A torn/empty memo file is ignored and recomputed cleanly.
        std::thread::sleep(std::time::Duration::from_millis(50));
        let settled_digest = external_lib_dir(&dir, false, Some(&memo)).unwrap();
        for entry in fs::read_dir(&memo).unwrap() {
            fs::write(entry.unwrap().path(), "").unwrap();
        }
        assert_eq!(external_lib_dir(&dir, false, Some(&memo)).unwrap(), settled_digest);

        // End-to-end `level1_key` populates the session memo directory.
        let _ = fs::remove_dir_all(&memo);
        let cmd = format!("{} -L native={} --target=x86_64-unknown-linux-gnu", f.cmdline(), dir.display());
        let inv = parse_invocation(&cmd).unwrap();
        let (_, _, reason, _) = level1_key(&f.ctx, &inv, "/project", &f.paths, &f.env, &[], true);
        assert_eq!(reason, None);
        assert_eq!(fs::read_dir(&memo).map_or(0, |rd| rd.count()), 1);
    }

    #[test]
    fn external_native_dir_fast_fails_before_hashing_any_file() {
        let mut f = Fixture::new("external-native-fast-fail");
        f.ctx.session = Some(f.dir.join("forge-session"));
        let memo = memo_dir(f.ctx.session.as_ref().unwrap());
        let dir = f.dir.join("ext-libs");
        fs::create_dir(&dir).unwrap();
        fs::create_dir(dir.join("pkgconfig")).unwrap();

        // Sorted ahead of the unsupported file; Pass 1 must reject before Pass 2 hashes it.
        let mut big_archive = b"!<arch>\n".to_vec();
        big_archive.resize(256 * 1024, b'A');
        fs::write(dir.join("libaaa.a"), &big_archive).unwrap();
        fs::write(dir.join("libbbb.so"), b"\x7fELF\x02\x01\x01\x00").unwrap();
        let unsupported = dir.join("zzz_libc++.modules.json");
        fs::write(&unsupported, br#"{"version": 1}"#).unwrap();

        let mut hashed_files = 0usize;
        let result = external_lib_dir_with(
            &dir,
            false,
            Some(&memo),
            MAX_EXTERNAL_LIB_ENTRIES,
            MAX_EXTERNAL_LIB_BYTES,
            |path, kind, md, id, limit| {
                hashed_files += 1;
                hash_library_streaming(path, kind, false, md, id, limit)
            },
        );
        assert!(result.is_none());
        assert_eq!(hashed_files, 0, "Pass 1 must reject before hashing any valid library");

        let cmd = format!("{} -L native={} --target=x86_64-unknown-linux-gnu", f.cmdline(), dir.display());
        let inv = parse_invocation(&cmd).unwrap();
        let (_, complete, reason, _) = level1_key(&f.ctx, &inv, "/project", &f.paths, &f.env, &[], true);
        assert!(!complete);
        assert_eq!(reason, Some("untracked build input"));
        assert_eq!(fs::read_dir(&memo).map_or(0, |rd| rd.count()), 0);

        fs::remove_file(&unsupported).unwrap();
        let result = external_lib_dir_with(
            &dir,
            false,
            None,
            MAX_EXTERNAL_LIB_ENTRIES,
            MAX_EXTERNAL_LIB_BYTES,
            |path, kind, md, id, limit| {
                hashed_files += 1;
                hash_library_streaming(path, kind, false, md, id, limit)
            },
        );
        assert!(result.is_some());
        assert_eq!(hashed_files, 2);
    }

    #[test]
    fn external_native_dir_enforces_entry_count_and_byte_bounds() {
        let f = Fixture::new("external-native-bounds");
        let byte_dir = f.dir.join("byte-bound");
        fs::create_dir(&byte_dir).unwrap();
        fs::create_dir(byte_dir.join("pkgconfig")).unwrap();
        let mut archive = b"!<arch>\n".to_vec();
        archive.resize(1024, b'x');
        let mut dylib = b"\x7fELF\x02\x01\x01\x00".to_vec();
        dylib.resize(1024, b'y');
        fs::write(byte_dir.join("liba.a"), &archive).unwrap();
        fs::write(byte_dir.join("libb.so"), &dylib).unwrap();

        let mut hashed_files = 0usize;
        let over_bytes = external_lib_dir_with(
            &byte_dir,
            false,
            None,
            MAX_EXTERNAL_LIB_ENTRIES,
            1500,
            |path, kind, md, id, limit| {
                hashed_files += 1;
                hash_library_streaming(path, kind, false, md, id, limit)
            },
        );
        assert!(over_bytes.is_none());
        assert_eq!(hashed_files, 0, "byte bound must fail closed in Pass 1 before hashing");

        let within_bytes = external_lib_dir_with(
            &byte_dir,
            false,
            None,
            MAX_EXTERNAL_LIB_ENTRIES,
            4096,
            |path, kind, md, id, limit| {
                hashed_files += 1;
                hash_library_streaming(path, kind, false, md, id, limit)
            },
        );
        assert!(within_bytes.is_some());
        assert_eq!(hashed_files, 2);

        // Entry-count bound enforced end-to-end through `level1_key`.
        let count_dir = f.dir.join("count-bound");
        fs::create_dir(&count_dir).unwrap();
        fs::write(count_dir.join("liba.a"), b"!<arch>\nv1").unwrap();
        for i in 0..MAX_EXTERNAL_LIB_ENTRIES {
            fs::create_dir(count_dir.join(format!("sub-{i:04}"))).unwrap();
        }
        let cmd = format!("{} -L native={} --target=x86_64-unknown-linux-gnu", f.cmdline(), count_dir.display());
        let inv = parse_invocation(&cmd).unwrap();
        let (_, complete, reason, _) = level1_key(&f.ctx, &inv, "/project", &f.paths, &f.env, &[], true);
        assert!(!complete);
        assert_eq!(reason, Some("untracked build input"));

        // Dropping back to exactly `MAX_EXTERNAL_LIB_ENTRIES` becomes cacheable.
        fs::remove_dir(count_dir.join(format!("sub-{:04}", MAX_EXTERNAL_LIB_ENTRIES - 1))).unwrap();
        let (_, _, reason, _) = level1_key(&f.ctx, &inv, "/project", &f.paths, &f.env, &[], true);
        assert_eq!(reason, None);
    }

    #[test]
    fn linker_response_files_invalidate_keys_while_dyld_tokens_stay_cacheable() {
        let f = Fixture::new("linker-rsp");
        let base = args(&f.cmdline().replace("--crate-type lib", "--crate-type bin"));
        let rsp = f.dir.join("link.rsp");
        for extra in [
            vec!["-C", "link-arg=@link.rsp"],
            vec!["-C", "link-arg=-Wl,@link.rsp"],
            vec!["-Z", "pre-link-arg=@link.rsp"],
        ] {
            let argv: Vec<&str> = base.iter().map(String::as_str).chain(extra.iter().copied()).collect();
            let inv = Invocation::parse(argv).unwrap();
            let key = || level1_key(&f.ctx, &inv, f.dir.to_str().unwrap(), &f.paths, &f.env, &[], true);
            fs::write(&rsp, b"a.o\n").unwrap();
            let (first, _, reason, _) = key();
            assert_eq!(reason, Some("untracked build input"), "{extra:?}");
            fs::write(&rsp, b"b.o\n").unwrap();
            let (second, _, reason2, _) = key();
            assert_eq!(reason2, Some("untracked build input"), "{extra:?}");
            assert_ne!(second, first, "{extra:?}");
        }
        for dyld in [
            vec!["-C", "link-arg=-Wl,-rpath,@loader_path/../lib"],
            vec!["-C", "link-arg=-Wl,-install_name,@rpath/libfoo.dylib"],
            vec!["-C", "link-arg=-Wl,-id,@rpath/libfoo.dylib"],
            vec!["-C", "link-arg=@executable_path/helper"],
            vec!["-C", "link-arg=-rpath", "-C", "link-arg=@custom_token"],
        ] {
            let argv: Vec<&str> = base.iter().map(String::as_str).chain(dyld.iter().copied()).collect();
            let inv = Invocation::parse(argv).unwrap();
            let (_, _, reason, _) = level1_key(&f.ctx, &inv, f.dir.to_str().unwrap(), &f.paths, &f.env, &[], true);
            assert!(reason.is_none(), "{dyld:?}");
        }
    }

    #[test]
    fn link_args_keeps_literal_single_quotes_around_multiple_inputs() {
        let f = Fixture::new("link-args-quotes");
        let base = args(&f.cmdline());
        let one = f.dir.join("'one.o'");
        let two = f.dir.join("'two.o'");
        fs::write(&one, b"one-a").unwrap();
        fs::write(&two, b"two-a").unwrap();
        let argv: Vec<&str> = base.iter().map(String::as_str).chain(["-C", "link-args='one.o' 'two.o'"]).collect();
        let inv = Invocation::parse(argv).unwrap();
        let key = || level1_key(&f.ctx, &inv, f.dir.to_str().unwrap(), &f.paths, &f.env, &[], true).0;
        let first = key();
        fs::write(&one, b"one-b").unwrap();
        let second = key();
        assert_ne!(second, first);
        fs::write(&two, b"two-b").unwrap();
        assert_ne!(key(), second);
    }

    #[test]
    #[cfg(unix)]
    fn build_output_links_track_native_contents() {
        use std::os::unix::fs::symlink;

        let mut f = Fixture::new("native-link");
        let out = f.dir.join("out");
        let native = f.dir.join("native");
        f.set_build_output(&out);
        fs::create_dir(&native).unwrap();
        let archive = native.join("libx.a");
        fs::write(&archive, "first").unwrap();
        symlink(&archive, out.join("libx.a")).unwrap();
        let cmd = f.cmdline();
        let first = f.key_of(&cmd);
        fs::write(&archive, "other").unwrap();
        assert_ne!(first, f.key_of(&cmd));
        fs::remove_file(out.join("libx.a")).unwrap();
        symlink(&native, out.join("libs")).unwrap();
        let second = f.key_of(&cmd);
        fs::write(&archive, "third").unwrap();
        assert_ne!(second, f.key_of(&cmd));
        symlink(&out, native.join("parent")).unwrap();
        assert_eq!(tree_hash(&out), None);
    }

    #[cfg(any(unix, windows))]
    #[test]
    fn tree_hash_is_remembered_until_a_file_changes() {
        let dir = store::test_dir("tree-memo");
        let (native, memo) = (dir.join("native"), dir.join("memo"));
        fs::create_dir_all(native.join("sub")).unwrap();
        fs::write(native.join("liba.a"), "first").unwrap();
        fs::write(native.join("sub/libb.a"), "b").unwrap();
        let answers = || fs::read_dir(&memo).map_or(0, |rd| rd.count());
        // Files this young are hashed without being remembered on
        // filesystems with coarse times.
        std::thread::sleep(std::time::Duration::from_millis(50));
        let first = memoized_tree_hash(&native, Some(&memo)).unwrap();
        assert_eq!(first, tree_hash(&native).unwrap());
        assert_eq!(answers(), 1);
        // The second lookup takes the answer and reads no file.
        let answer = fs::read_dir(&memo).unwrap().next().unwrap().unwrap().path();
        let planted = "0".repeat(64);
        fs::write(&answer, &planted).unwrap();
        assert_eq!(memoized_tree_hash(&native, Some(&memo)).unwrap(), planted);
        // Neither the same size nor the same modification time hides a change.
        let file = native.join("sub/libb.a");
        let modified = fs::metadata(&file).unwrap().modified().unwrap();
        fs::write(&file, "c").unwrap();
        fs::File::options().write(true).open(&file).unwrap().set_modified(modified).unwrap();
        let second = memoized_tree_hash(&native, Some(&memo)).unwrap();
        assert_ne!(second, planted);
        assert_ne!(second, first);
        assert_eq!(second, tree_hash(&native).unwrap());
        fs::write(native.join("libc.a"), "").unwrap();
        assert_eq!(memoized_tree_hash(&native, Some(&memo)), tree_hash(&native));
        // A torn answer is not one.
        std::thread::sleep(std::time::Duration::from_millis(50));
        let third = memoized_tree_hash(&native, Some(&memo)).unwrap();
        for e in fs::read_dir(&memo).unwrap() {
            fs::write(e.unwrap().path(), "").unwrap();
        }
        assert_eq!(memoized_tree_hash(&native, Some(&memo)).unwrap(), third);
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn thin_archives_in_tree_hashed_dirs_mark_unit_uncacheable() {
        let mut f = Fixture::new("thin-archive-tree");
        let dep = Path::new(&f.paths.out_dir).join("libdep-1.rmeta");
        let sha = file_sha(&dep).unwrap();
        write_id(&dep, "id", &sha, true);
        f.ctx.session = Some(f.dir.join("forge-session"));
        let memo = memo_dir(f.ctx.session.as_ref().unwrap());
        let native = Path::new(&f.paths.target_dir).join("native");
        fs::create_dir_all(&native).unwrap();
        let archive = native.join("libfoo.a");
        let cmd = format!("{} -L native={}", f.cmdline(), native.display());
        let inv = parse_invocation(&cmd).unwrap();
        let key = |f: &Fixture, inv: &Invocation<'_>| level1_key(&f.ctx, inv, "/project", &f.paths, &f.env, &[], true);

        fs::write(&archive, b"!<arch>\nfirst").unwrap();
        std::thread::sleep(std::time::Duration::from_millis(50));
        let (_, complete, reason, _) = key(&f, &inv);
        assert!(complete && reason.is_none());

        let _ = fs::remove_dir_all(&memo);
        fs::write(&archive, b"!<thin>\n/ext/a.o/\n").unwrap();
        let native_so = native.join("libnative.so");
        fs::write(&native_so, b"\x7fELF-v1").unwrap();
        std::thread::sleep(std::time::Duration::from_millis(50));
        let (k1_v1, complete, reason, _) = key(&f, &inv);
        assert!(!complete);
        assert_eq!(reason, Some("untracked build input"));
        assert_eq!(fs::read_dir(&memo).map_or(0, |rd| rd.count()), 0);
        fs::write(&native_so, b"\x7fELF-v2").unwrap();
        let (k1_v2, complete, reason, _) = key(&f, &inv);
        assert!(!complete);
        assert_eq!(reason, Some("untracked build input"));
        assert_ne!(k1_v1, k1_v2, "sibling .so change must change k1 even with thin archive present");

        fs::write(&archive, b"!<arch>\nfirst").unwrap();
        let out = Path::new(&f.paths.target_dir).join("release/build/foo-1/out");
        f.set_build_output(&out);
        let _ = fs::remove_dir_all(&memo);
        fs::write(out.join("libout.a"), b"!<thin>\n/ext/b.o/\n").unwrap();
        let out_so = out.join("libnative.so");
        fs::write(&out_so, b"\x7fELF-v1").unwrap();
        std::thread::sleep(std::time::Duration::from_millis(50));
        let base_cmd = f.cmdline();
        let base_inv = parse_invocation(&base_cmd).unwrap();
        let (out_k1_v1, complete, reason, _) = key(&f, &base_inv);
        assert!(!complete);
        assert_eq!(reason, Some("untracked build input"));
        assert_eq!(fs::read_dir(&memo).map_or(0, |rd| rd.count()), 0);
        fs::write(&out_so, b"\x7fELF-v2").unwrap();
        let (out_k1_v2, complete, reason, _) = key(&f, &base_inv);
        assert!(!complete);
        assert_eq!(reason, Some("untracked build input"));
        assert_ne!(out_k1_v1, out_k1_v2, "sibling .so change in OUT_DIR must change k1 even with thin archive present");
    }

    #[test]
    fn linker_scripts_with_external_refs_in_tree_hashed_dirs_mark_unit_uncacheable() {
        let mut f = Fixture::new("linker-script-tree");
        let dep = Path::new(&f.paths.out_dir).join("libdep-1.rmeta");
        let sha = file_sha(&dep).unwrap();
        write_id(&dep, "id", &sha, true);
        let native = Path::new(&f.paths.target_dir).join("native");
        fs::create_dir_all(&native).unwrap();
        let out = Path::new(&f.paths.target_dir).join("release/build/foo-1/out");
        f.set_build_output(&out);
        let cmd = format!("{} -L native={}", f.cmdline(), native.display());
        let inv = parse_invocation(&cmd).unwrap();
        let key = |f: &Fixture| level1_key(&f.ctx, &inv, "/project", &f.paths, &f.env, &[], true);

        // Benign files remain cacheable.
        fs::write(native.join("libdummy.a"), "first").unwrap();
        fs::write(native.join("libreal.a"), b"!<arch>\nINPUT(/ext/a.o)").unwrap();
        fs::write(native.join("libreal.so"), b"\x7fELF\0GROUP ( /ext/libfoo.so.1 )").unwrap();
        fs::write(native.join("link.ld"), "SECTIONS { . = 0x1000; .text : { *(.text) } }\n").unwrap();
        fs::write(native.join("id.lds"), "MY_GROUP (x)\nGROUPS (x)\nINPUT").unwrap();
        fs::write(out.join("gen.rs"), "const S: &str = \"GROUP ( /ext/libfoo.so.1 ) INPUT(/ext/a.o)\";\n").unwrap();
        let (_, complete, reason, _) = key(&f);
        assert!(complete && reason.is_none());

        for (in_out_dir, name, content) in [
            (false, "libfoo.so", "/* GNU ld script */\nGROUP ( /ext/libfoo.so.1 )\n"),
            (false, "libbar.a", "INPUT(/ext/a.o)\n"),
            (false, "link.x", "INCLUDE memory.x\n"),
            (false, "libbaz.so.1", ";INPUT (/ext/b.o)\n"),
            (false, "script.lds", "/* GNU ld script\n"),
            (true, "libout.so", "GROUP ( /ext/libout.so.1 )\n"),
        ] {
            let dir = if in_out_dir { &out } else { &native };
            let path = dir.join(name);
            let sibling = dir.join("libnative.so");
            fs::write(&sibling, b"\x7fELF-v1").unwrap();
            fs::write(&path, content).unwrap();
            let (k1_v1, complete, reason, _) = key(&f);
            assert!(!complete, "{name} should make key incomplete");
            assert_eq!(reason, Some("untracked build input"), "{name}");
            fs::write(&sibling, b"\x7fELF-v2").unwrap();
            let (k1_v2, complete, reason, _) = key(&f);
            assert!(!complete, "{name} should keep key incomplete");
            assert_eq!(reason, Some("untracked build input"), "{name}");
            assert_ne!(k1_v1, k1_v2, "sibling .so change must change k1 alongside {name}");
            fs::remove_file(&sibling).unwrap();
            fs::remove_file(&path).unwrap();
        }
        let (_, complete, reason, _) = key(&f);
        assert!(complete && reason.is_none());
    }

    #[cfg(unix)]
    #[test]
    fn unit_keys_share_one_hash_of_a_native_directory() {
        let mut f = Fixture::new("tree-memo-key");
        f.ctx.session = Some(f.dir.join("forge-session"));
        let native = Path::new(&f.paths.target_dir).join("native");
        fs::create_dir_all(&native).unwrap();
        fs::write(native.join("libx.a"), "first").unwrap();
        std::thread::sleep(std::time::Duration::from_millis(50));
        let cmd = format!("{} -L native={}", f.cmdline(), native.display());
        let first = f.key_of(&cmd);
        let memo = memo_dir(f.ctx.session.as_ref().unwrap());
        let answer = fs::read_dir(&memo).unwrap().next().unwrap().unwrap().path();
        fs::write(&answer, "0".repeat(64)).unwrap();
        assert_ne!(f.key_of(&cmd), first, "the second unit takes the remembered hash");
        fs::write(native.join("libx.a"), "other").unwrap();
        let changed = f.key_of(&cmd);
        f.ctx.session = None;
        assert_eq!(f.key_of(&cmd), changed);
    }

    #[cfg(windows)]
    #[test]
    fn only_the_null_device_can_replay_a_stdin_probe() {
        use std::os::windows::io::AsRawHandle;
        let null = fs::File::open("NUL").unwrap();
        assert!(windows_null_handle(null.as_raw_handle()));
        let file = fs::File::open(std::env::current_exe().unwrap()).unwrap();
        assert!(!windows_null_handle(file.as_raw_handle()));
        let (pipe, _writer) = io::pipe().unwrap();
        assert!(!windows_null_handle(pipe.as_raw_handle()));
    }

    #[test]
    fn probe_record_length_must_fit_the_payload() {
        assert_eq!(probe_streams(b"2\nokwarning"), Some((&b"ok"[..], &b"warning"[..])));
        assert_eq!(probe_streams(b"0\n"), Some((&b""[..], &b""[..])));
        assert!(probe_streams(b"4\nabc").is_none());
        assert!(probe_streams(format!("{}\n", usize::MAX).as_bytes()).is_none());
    }

    #[test]
    fn probes_are_cargos_questions_and_nothing_else() {
        let f = Fixture::new("probe");
        let key = |cmdline: &str, env: &[(&str, &str)]| {
            probe_key(&f.ctx, "/toolchain/bin/rustc", &args(cmdline), env.iter().map(|(k, v)| (k.to_string(), v.to_string())))
        };
        let info = "- --crate-name ___ --print=file-names --target aarch64-apple-darwin --crate-type bin --crate-type rlib \
                    --print=sysroot --print=split-debuginfo --print=crate-name --print=cfg -Wwarnings";
        let version = key("-vV", &[]).expect("the version is a probe");
        let host = key(&info.replace(" --target aarch64-apple-darwin", ""), &[]).expect("the host's cfg is a probe");
        let target = key(info, &[]).expect("the target's cfg is a probe");
        assert!(version != host && host != target);
        // Flags from RUSTFLAGS are part of the question; so is what rustc
        // reads from the environment, and nothing else of it.
        assert_ne!(key(&format!("{info} -C target-feature=+neon"), &[]).unwrap(), target);
        assert_ne!(key(info, &[("RUSTC_BOOTSTRAP", "1")]).unwrap(), target);
        assert_eq!(key(info, &[("HOME", "/somewhere"), ("CARGO_PKG_NAME", "x")]).unwrap(), target);
        // Another compiler has other answers.
        let mut other = f.ctx.clone();
        other.rustc_id = "rustc 2.0".into();
        assert_ne!(probe_key(&other, "/toolchain/bin/rustc", &args(info), std::iter::empty()).unwrap(), target);
        assert_ne!(probe_key(&f.ctx, "/other/bin/rustc", &args(info), std::iter::empty()).unwrap(), target);
        // Not probes: a compilation, a question about a source file, an
        // option this does not know, this machine's CPU.
        assert!(key(&f.cmdline(), &[]).is_none());
        assert!(key("src/lib.rs --crate-name foo --print=file-names", &[]).is_none());
        assert!(key("- --print cfg", &[]).is_some());
        assert!(key("- --print cfg -Zthreads=4 -Z unstable-options", &[]).is_some());
        assert!(key("- --print cfg -Z self-profile", &[]).is_none());
        assert!(key("- --print cfg -Zself-profile=profiles", &[]).is_none());
        assert!(key("- --print=cfg=result.txt", &[]).is_none());
        assert!(key("- --print cfg=result.txt", &[]).is_none());
        assert!(key("- --crate-type=bin", &[]).is_none());
        assert!(key("--version", &[]).is_none());
        assert!(key("-vV --sysroot /x", &[]).is_none());
        assert!(key(&format!("{info} --sysroot /x"), &[]).is_none());
        assert!(key(&format!("{info} -C target-cpu=native"), &[]).is_none());
        assert!(key(info, &[("RUST_TARGET_PATH", "/specs")]).is_none());
        #[cfg(windows)]
        assert!(key(info, &[("Rust_Target_Path", "/specs")]).is_none());
    }

    /// A probe answer describes the rustc that gave it. Another compiler can
    /// take its place and put its modification time back, so the cache must
    /// tell them apart by what a rewrite cannot restore (on Unix, the change
    /// time).
    #[cfg(unix)]
    #[test]
    fn a_replaced_rustc_asks_its_questions_again() {
        let f = Fixture::new("probe-rustc-identity");
        let rustc = f.dir.join("rustc");
        fs::write(&rustc, b"the first compiler").unwrap();
        let key = || probe_key(&f.ctx, rustc.to_str().unwrap(), &args("-vV"), std::iter::empty());
        let first = key().unwrap();
        assert_eq!(key().unwrap(), first, "the same compiler asks the same question");
        let modified = fs::metadata(&rustc).unwrap().modified().unwrap();
        std::thread::sleep(std::time::Duration::from_millis(30));
        fs::write(&rustc, b"another compiler!!").unwrap();
        fs::File::options().write(true).open(&rustc).unwrap().set_modified(modified).unwrap();
        assert_ne!(key().unwrap(), first, "a compiler replaced behind its path is another one");
    }

    #[cfg(unix)]
    #[test]
    fn manifest_reader_cache_hits_and_invalidates_on_change() {
        let dir = store::test_dir("manifest-reader-cache");
        let deps = dir.join("deps");
        fs::create_dir_all(&deps).unwrap();
        let dylib = deps.join("libpm-0123456789abcdef.dylib");
        fs::write(&dylib, b"plain proc-macro binary").unwrap();
        // Ensure settled timestamp on coarse filesystems.
        std::thread::sleep(std::time::Duration::from_millis(30));
        assert!(!dylib_reads_manifest(&dylib));
        let cache = manifest_reader_file(&dylib);
        let recorded = fs::read_to_string(&cache).unwrap();
        assert!(recorded.starts_with("1\t0\t"), "{recorded}");

        // Tamper the cached bool while preserving the stamp to prove the cache is consulted.
        let tampered = recorded.replacen("1\t0\t", "1\t1\t", 1);
        fs::write(&cache, tampered).unwrap();
        assert!(dylib_reads_manifest(&dylib));

        // Overwrite the dylib while preserving mtime: ctime/size change must invalidate cache.
        let orig_mtime = fs::metadata(&dylib).unwrap().modified().unwrap();
        fs::write(&dylib, b"plain proc-macro binary without manifest ref!").unwrap();
        fs::File::options().write(true).open(&dylib).unwrap().set_modified(orig_mtime).unwrap();
        std::thread::sleep(std::time::Duration::from_millis(30));
        assert!(!dylib_reads_manifest(&dylib));

        // Now include CARGO_MANIFEST_DIR and verify cache updates to true.
        fs::write(&dylib, b"reads CARGO_MANIFEST_DIR at runtime").unwrap();
        std::thread::sleep(std::time::Duration::from_millis(30));
        assert!(dylib_reads_manifest(&dylib));
        assert!(fs::read_to_string(&cache).unwrap().starts_with("1\t1\t"));
        fs::remove_dir_all(dir).unwrap();
    }

    #[cfg(unix)]
    #[test]
    fn uncacheable_non_extern_unit_skips_forge_ids() {
        let mut f = Fixture::new("skip-non-extern");
        let session = f.dir.join("session");
        fs::File::create_new(&session).unwrap();
        f.ctx.session = Some(session.clone());
        let t = &f.paths.target_dir;
        let cmd = format!(
            "--crate-name app --edition=2021 src/main.rs --crate-type bin --emit=dep-info,link \
             -C incremental={t}/debug/incremental -C metadata=abc -C extra-filename=-abc \
             --out-dir {t}/release/deps"
        );
        let inv = parse_invocation(&cmd).unwrap();
        assert!(!inv.can_be_extern());
        assert_eq!(inv.uncacheable, Some("incremental"));
        let lib_test = format!("{} --test", f.cmdline());
        assert!(!parse_invocation(&lib_test).unwrap().can_be_extern());
        assert!(parse_invocation(&f.cmdline()).unwrap().can_be_extern());

        let out = &f.paths.out_dir;
        let script = format!("printf 'elf-binary' > {out}/app-abc; printf '{out}/app-abc: src/main.rs\\n' > {out}/app-abc.d");
        let store = Store::new(&f.ctx.store_root);
        let unit = Unit {
            llvm_only_marker: None,
            uses_forge: false,
            inline_retry: false,
            ctx: &f.ctx,
            inv: &inv,
            paths: &f.paths,
            store: &store,
            k1: String::new(),
            complete: false,
            sdkroot: None,
            clippy: false,
            incr: IncrementalPlan::default(),
            build_script: None,
            key_parts: None,
        };
        assert_eq!(unit.compile(&["/bin/sh".into()], &["-c".into(), script], &[], inv.uncacheable, &HashMap::new()), 0);
        assert!(!id_file(Path::new(&format!("{out}/app-abc"))).exists());
        let log = fs::read_to_string(&session).unwrap();
        assert!(log.contains("miss\tapp\t0\t") && log.trim_end().ends_with("\tincremental"), "{log}");
    }

    #[cfg(unix)]
    #[test]
    fn put_rechecks_watched_directories_against_the_lookup_key() {
        let mut c = Checkout::new("watch-during-compile");
        let migrations = c.root.join("migrations");
        let nested = migrations.join("nested");
        fs::create_dir_all(&nested).unwrap();
        let sql = nested.join("0042_base.sql");
        fs::write(&sql, "select 42;").unwrap();
        // Different initial mtimes even if all edits share a filesystem tick.
        let past = SystemTime::now() - std::time::Duration::from_secs(60);
        for path in [&nested, &sql] {
            fs::File::open(path).unwrap().set_modified(past).unwrap();
        }
        c.watch(&["../../migrations"]);
        let inv = parse_invocation(&c.cmd).unwrap();
        let store = Store::new(&c.f.ctx.store_root);
        let unit = c.watched_unit(&inv, &store);
        // Only the Rust source appears in dep-info. Use a synthetic start
        // past the clock margin so the stamp comparison itself has to work.
        let src = c.root.join("crates/foo/src/lib.rs");
        let lib = inv.out_dir.join("libfoo-abc.rlib");
        fs::write(inv.out_dir.join("foo-abc.d"), format!("{}: {}\n\n{}:\n", lib.display(), src.display(), src.display())).unwrap();
        let put = |unit: &Unit<'_>, bytes: &[u8]| {
            let started = SystemTime::now() + std::time::Duration::from_secs(5);
            fs::write(&lib, bytes).unwrap();
            let output = Output { rel: "libfoo-abc.rlib".into(), sha: hash::hex_of(bytes), size: bytes.len() as u64, exec: false };
            unit.put(started, 1, vec![(lib.clone(), output, None, None)], b"", b"", &HashMap::new(), false, None)
        };
        let changed = "build script inputs changed during the build";
        let added = nested.join("0043_events.sql");
        fs::write(&added, "select 43;").unwrap();
        assert_eq!(put(&unit, b"with 0043").unwrap_err(), changed);
        // The macro saw 0043, but it was removed before publication.
        let expanded = fs::read(&added).unwrap();
        fs::remove_file(&added).unwrap();
        assert_eq!(unit.k1, c.key_in(&c.cmd, &c.root));
        assert_eq!(put(&unit, &expanded).unwrap_err(), changed);

        // In-place edits need file evidence: the parent directory is untouched.
        let after_removal = c.watched_unit(&inv, &store);
        fs::write(&sql, "select 99;").unwrap();
        let expanded = fs::read(&sql).unwrap();
        fs::write(&sql, "select 42;").unwrap();
        assert_eq!(unit.k1, c.key_in(&c.cmd, &c.root));
        assert_eq!(put(&after_removal, &expanded).unwrap_err(), changed);
        fs::rename(&migrations, c.root.join("unavailable")).unwrap();
        assert_eq!(put(&unit, b"unavailable").unwrap_err(), "untracked build input");
        assert_eq!(store.manifests(&unit.k1).count(), 0);
        fs::rename(c.root.join("unavailable"), &migrations).unwrap();
        let fresh = c.watched_unit(&inv, &store);
        assert_eq!(fresh.k1, unit.k1);
        assert!(fresh.revalidate_watches(Some(UNIX_EPOCH)).is_err());
        put(&fresh, b"original listing").unwrap();
        assert_eq!(store.manifests(&unit.k1).count(), 1);
    }

    #[cfg(unix)]
    #[test]
    fn restore_declines_a_stale_or_unreadable_watch_before_publishing_any_output() {
        let mut c = Checkout::new("watch-during-restore");
        let migrations = c.root.join("migrations");
        fs::create_dir(&migrations).unwrap();
        c.watch(&["../../migrations"]);
        let inv = parse_invocation(&c.cmd).unwrap();
        let store = Store::new(&c.f.ctx.store_root);
        let unit = c.watched_unit(&inv, &store);
        let manifest = c.f.dir.join("manifest");
        let mut m = Manifest {
            stderr: store.ingest_replay(b"").unwrap(),
            depinfo: Some(("foo-abc.d".into(), store.ingest_replay(b"libfoo-abc.rlib: src/lib.rs\n").unwrap())),
            ..Manifest::default()
        };
        for name in ["libfoo-abc.rlib", "libfoo-abc.rmeta"] {
            m.outputs.push(Output { rel: name.into(), sha: store.ingest_bytes(name.as_bytes()).unwrap(), size: name.len() as u64, exec: false });
        }
        let lib = inv.out_dir.join("libfoo-abc.rlib");
        let meta = inv.out_dir.join("libfoo-abc.rmeta");
        let dep = inv.out_dir.join("foo-abc.d");
        fs::write(&lib, b"previous").unwrap();
        fs::write(&dep, b"previous dep-info").unwrap();
        // A queued or downloaded hit still uses the original lookup snapshot.
        let declined = || {
            assert!(!unit.restore(&unit.k1, &manifest, &m).unwrap());
            assert_eq!(fs::read(&lib).unwrap(), b"previous");
            assert_eq!(fs::read(&dep).unwrap(), b"previous dep-info");
            assert!(!meta.exists() && !id_file(&lib).exists());
        };
        fs::write(migrations.join("0043.sql"), "select 43;").unwrap();
        declined();
        fs::rename(&migrations, c.root.join("unavailable")).unwrap();
        declined();
        fs::create_dir(&migrations).unwrap();
        let fresh = c.watched_unit(&inv, &store);
        assert_eq!(fresh.k1, unit.k1);
        assert!(fresh.restore(&fresh.k1, &manifest, &m).unwrap());
        assert_eq!(fs::read(&lib).unwrap(), b"libfoo-abc.rlib");
        assert!(meta.exists());
    }

    #[cfg(unix)]
    #[test]
    fn put_reuses_inputs_match_hashes() {
        let c = Checkout::new("reuse-hashes");
        let inv = parse_invocation(&c.cmd).unwrap();
        let src = c.root.join("crates/foo/src/lib.rs");
        std::thread::sleep(std::time::Duration::from_millis(30));
        let read_started = SystemTime::now();
        let (data, stamp) = read_with_stamp(&src).unwrap();
        assert!(stamp.is_some());
        let real_sha = hash::hex_of(&data);
        let stored_key = c.f.paths.norm_input(src.to_str().unwrap()).into_owned();
        // Put a sentinel digest with the matching settled stamp into prev_hashes
        // to prove Unit::put reuses it without re-reading the file.
        let sentinel = "f".repeat(64);
        assert_ne!(sentinel, real_sha);
        let mut prev_hashes = HashMap::new();
        prev_hashes.insert(stored_key.clone(), Some(HashedInput { sha: sentinel.clone(), stamp: stamp.clone(), read_started, cargo_lint: Some(false), static_native_link: Some(false) }));

        let out = &c.f.paths.out_dir;
        let script = format!(
            "printf 'rlib' > {out}/libfoo-abc.rlib; printf '%s\\n' '{out}/libfoo-abc.rlib: {src}' '' '{src}:' '' > {out}/foo-abc.d",
            src = src.display()
        );
        let store = Store::new(&c.f.ctx.store_root);
        let k1 = c.key_in(&c.cmd, &c.root);
        let unit = Unit {
            llvm_only_marker: None,
            uses_forge: false,
            inline_retry: false,
            ctx: &c.f.ctx,
            inv: &inv,
            paths: &c.f.paths,
            store: &store,
            k1: k1.clone(),
            complete: true,
            sdkroot: None,
            clippy: false,
            incr: IncrementalPlan::default(),
            build_script: None,
            key_parts: None,
        };
        assert_eq!(unit.compile(&["/bin/sh".into()], &["-c".into(), script.clone()], &[], None, &prev_hashes), 0);
        let (_, m) = store.manifests(&k1).next().unwrap();
        assert_eq!(m.inputs, vec![(stored_key.clone(), sentinel)]);

        // If `read_started` predates the file's ctime (not settled when read),
        // Unit::put must re-hash from disk instead of reusing the sentinel.
        let unsettled = Checkout::new("reuse-hashes-unsettled");
        let unsettled_src = unsettled.root.join("crates/foo/src/lib.rs");
        std::thread::sleep(std::time::Duration::from_millis(30));
        let (u_data, u_stamp) = read_with_stamp(&unsettled_src).unwrap();
        let u_real_sha = hash::hex_of(&u_data);
        let u_stored_key = unsettled.f.paths.norm_input(unsettled_src.to_str().unwrap()).into_owned();
        let mut unsettled_hashes = HashMap::new();
        unsettled_hashes.insert(
            u_stored_key.clone(),
            Some(HashedInput {
                sha: "e".repeat(64),
                stamp: u_stamp,
                read_started: UNIX_EPOCH,
                cargo_lint: Some(false),
                static_native_link: Some(false),
            }),
        );
        let u_out = &unsettled.f.paths.out_dir;
        let u_script = format!(
            "printf 'rlib' > {u_out}/libfoo-abc.rlib; printf '%s\\n' '{u_out}/libfoo-abc.rlib: {src}' '' '{src}:' '' > {u_out}/foo-abc.d",
            src = unsettled_src.display()
        );
        let u_store = Store::new(&unsettled.f.ctx.store_root);
        let u_k1 = unsettled.key_in(&unsettled.cmd, &unsettled.root);
        let u_inv = parse_invocation(&unsettled.cmd).unwrap();
        let u_unit = Unit {
            llvm_only_marker: None,
            uses_forge: false,
            inline_retry: false,
            ctx: &unsettled.f.ctx,
            inv: &u_inv,
            paths: &unsettled.f.paths,
            store: &u_store,
            k1: u_k1.clone(),
            complete: true,
            sdkroot: None,
            clippy: false,
            incr: IncrementalPlan::default(),
            build_script: None,
            key_parts: None,
        };
        assert_eq!(u_unit.compile(&["/bin/sh".into()], &["-c".into(), u_script], &[], None, &unsettled_hashes), 0);
        let (_, um) = u_store.manifests(&u_k1).next().unwrap();
        assert_eq!(um.inputs, vec![(u_stored_key, u_real_sha)]);
    }

    #[cfg(unix)]
    #[test]
    fn put_reuses_inputs_match_hashes_with_system_lib_dir() {
        let c = Checkout::new("reuse-hashes-syslib");
        let cmd = format!("{} -L native=/usr/lib", c.cmd);
        let inv = parse_invocation(&cmd).unwrap();
        assert!(needs_static_native_link_check(&inv, &c.f.paths));

        let src = c.root.join("crates/foo/src/lib.rs");
        std::thread::sleep(std::time::Duration::from_millis(30));
        let read_started = SystemTime::now();
        let (data, stamp) = read_with_stamp(&src).unwrap();
        assert!(stamp.is_some());
        let real_sha = hash::hex_of(&data);
        let stored_key = c.f.paths.norm_input(src.to_str().unwrap()).into_owned();
        let sentinel = "d".repeat(64);
        assert_ne!(sentinel, real_sha);

        let out = &c.f.paths.out_dir;
        let script = format!(
            "printf 'rlib' > {out}/libfoo-abc.rlib; printf '%s\\n' '{out}/libfoo-abc.rlib: {src}' '' '{src}:' '' > {out}/foo-abc.d",
            src = src.display()
        );
        let store = Store::new(&c.f.ctx.store_root);
        let k1 = c.key_in(&cmd, &c.root);
        let make_unit = |s| Unit {
            llvm_only_marker: None,
            uses_forge: false,
            inline_retry: false,
            ctx: &c.f.ctx,
            inv: &inv,
            paths: &c.f.paths,
            store: s,
            k1: k1.clone(),
            complete: true,
            sdkroot: None,
            clippy: false,
            incr: IncrementalPlan::default(),
            build_script: None,
            key_parts: None,
        };
        let unit = make_unit(&store);

        // Cached static_native_link = Some(false): Unit::put reuses the sentinel hash without re-reading.
        let mut prev_hashes = HashMap::new();
        prev_hashes.insert(
            stored_key.clone(),
            Some(HashedInput {
                sha: sentinel.clone(),
                stamp: stamp.clone(),
                read_started,
                cargo_lint: None,
                static_native_link: Some(false),
            }),
        );
        assert_eq!(unit.compile(&["/bin/sh".into()], &["-c".into(), script.clone()], &[], None, &prev_hashes), 0);
        let (_, m) = store.manifests(&k1).next().unwrap();
        assert_eq!(m.inputs, vec![(stored_key.clone(), sentinel)]);

        // Cached static_native_link = Some(true): Unit::put rejects without storing.
        let store_reject = Store::new(&c.root.join("store-reject"));
        let unit_reject = make_unit(&store_reject);
        let mut reject_hashes = HashMap::new();
        reject_hashes.insert(
            stored_key.clone(),
            Some(HashedInput {
                sha: "c".repeat(64),
                stamp: stamp.clone(),
                read_started,
                cargo_lint: None,
                static_native_link: Some(true),
            }),
        );
        assert_eq!(unit_reject.compile(&["/bin/sh".into()], &["-c".into(), script.clone()], &[], None, &reject_hashes), 0);
        assert!(store_reject.manifests(&k1).next().is_none());

        // Cached static_native_link = None: Unit::put falls back to reading from disk.
        let store_fallback = Store::new(&c.root.join("store-fallback"));
        let unit_fallback = make_unit(&store_fallback);
        let mut fallback_hashes = HashMap::new();
        fallback_hashes.insert(
            stored_key.clone(),
            Some(HashedInput {
                sha: "b".repeat(64),
                stamp,
                read_started,
                cargo_lint: None,
                static_native_link: None,
            }),
        );
        assert_eq!(unit_fallback.compile(&["/bin/sh".into()], &["-c".into(), script], &[], None, &fallback_hashes), 0);
        let (_, mf) = store_fallback.manifests(&k1).next().unwrap();
        assert_eq!(mf.inputs, vec![(stored_key, real_sha)]);
    }

    #[test]
    fn key_ignores_where_the_project_lives() {
        let a = Fixture::new("reloc-a");
        let b = Fixture::new("reloc-b");
        assert_ne!(a.paths.target_dir, b.paths.target_dir);
        assert_eq!(a.key_of(&a.cmdline()), b.key_of(&b.cmdline()));
        // Rendering-only flags do not matter either.
        assert_eq!(a.key_of(&a.cmdline()), a.key_of(&format!("{} --diagnostic-width=80", a.cmdline())));
        // But a path crate is tied to its directory: never shared by name.
        let cmd = a.cmdline();
        let inv = parse_invocation(&cmd).unwrap();
        let k = |cwd: &str| level1_key(&a.ctx, &inv, cwd, &a.paths, &a.env, &[], true).0;
        assert_ne!(k("/home/me/project-one"), k("/home/me/project-two"));
    }

    /// A checkout of a workspace with one crate, and the unit of that crate.
    #[cfg(unix)]
    struct Checkout {
        f: Fixture,
        root: PathBuf,
        cmd: String,
    }

    #[cfg(unix)]
    impl Checkout {
        fn new(name: &str) -> Checkout {
            let mut f = Fixture::new(name);
            let root = f.dir.canonicalize().unwrap().join("proj");
            let member = root.join("crates/foo");
            fs::create_dir_all(member.join("src")).unwrap();
            fs::write(member.join("src/lib.rs"), "pub fn foo() {}\n").unwrap();
            let target = root.join("target").to_str().unwrap().to_owned();
            f.paths = Paths { out_dir: format!("{target}/release/deps"), target_dir: target, build_out: None, workspace: None, unmap_workspace: None };
            fs::remove_file(Path::new(&f.paths.out_dir).join("libdep-1.rmeta")).unwrap();
            f.ctx.workspace_root = Some(root.clone());
            f.env.insert("CARGO_MANIFEST_DIR".into(), member.to_str().unwrap().into());
            f.env.insert("CARGO_MANIFEST_PATH".into(), member.join("Cargo.toml").to_str().unwrap().into());
            let cmd = format!("--crate-name foo crates/foo/src/lib.rs --crate-type lib --emit=dep-info,metadata,link -C metadata=abc -C extra-filename=-abc --out-dir {}", f.paths.out_dir);
            let mut c = Checkout { f, root, cmd };
            c.f.paths.workspace = c.workspace(&c.cmd);
            c
        }

        fn workspace(&self, cmd: &str) -> Option<Workspace> {
            Workspace::of(&self.f.ctx, &parse_invocation(cmd).unwrap(), &self.root, self.f.env.get("CARGO_MANIFEST_DIR").map(String::as_str))
        }

        fn key_in(&self, cmd: &str, cwd: &Path) -> String {
            level1_key(&self.f.ctx, &parse_invocation(cmd).unwrap(), cwd.to_str().unwrap(), &self.f.paths, &self.f.env, &[], false).0
        }

        fn watch(&mut self, paths: &[&str]) {
            let build = self.root.join("target/release/build/foo");
            self.f.set_build_output(&build.join("out"));
            let transcript: String = paths.iter().map(|path| format!("cargo:rerun-if-changed={path}\n")).collect();
            fs::write(build.join("output"), transcript).unwrap();
        }

        fn watched_unit<'a>(&'a self, inv: &'a Invocation<'a>, store: &'a Store) -> Unit<'a> {
            let (k1, complete, reason, build_script) = level1_key(&self.f.ctx, inv, self.root.to_str().unwrap(), &self.f.paths, &self.f.env, &[], false);
            assert!(complete && reason.is_none() && build_script.is_some());
            Unit {
                llvm_only_marker: None, uses_forge: false, inline_retry: false, ctx: &self.f.ctx, inv, paths: &self.f.paths, store,
                k1, complete, build_script, sdkroot: None, clippy: false, incr: IncrementalPlan::default(), key_parts: None,
            }
        }

        /// "Compiles" the unit: the fake rustc writes `rlib` and the dep-info
        /// `rule` and `env`. Returns what became of it.
        fn compile(&self, rlib: &str, env: &str) -> String {
            let inv = parse_invocation(&self.cmd).unwrap();
            let out = &self.f.paths.out_dir;
            let source = self.root.join("crates/foo/src/lib.rs");
            let script = format!(
                "printf '%s' '{rlib}' > {out}/libfoo-abc.rlib; printf '%s\\n' '{out}/libfoo-abc.rlib: {src}' '' '{src}:' '' {env} > {out}/foo-abc.d",
                src = source.display()
            );
            // A fresh build each time: a coarse clock (tmpfs on Linux) can
            // give the rewritten rlib the mtime of the last one, which then
            // looks like a leftover and is not checked at all.
            let _ = fs::remove_file(Path::new(out).join("libfoo-abc.rlib"));
            let session = self.f.dir.join("session");
            let _ = fs::remove_file(&session);
            fs::File::create_new(&session).unwrap();
            let ctx = Ctx { session: Some(session.clone()), ..self.f.ctx.clone() };
            let store = Store::new(&ctx.store_root);
            let (k1, complete, reason, build_script) = level1_key(&ctx, &inv, self.root.to_str().unwrap(), &self.f.paths, &self.f.env, &[], false);
            let unit = Unit { llvm_only_marker: None, uses_forge: false, inline_retry: false, ctx: &ctx, inv: &inv, paths: &self.f.paths, store: &store, k1, complete, build_script, sdkroot: None, clippy: false, incr: IncrementalPlan::default(), key_parts: None };
            assert_eq!(unit.compile(&["/bin/sh".into()], &["-c".into(), script], &[], reason, &HashMap::new()), 0);
            fs::read_to_string(session).unwrap().trim().rsplit('\t').next().unwrap().to_owned()
        }

        /// [`Checkout::compile`] of the source `text`, with `--explain-misses`
        /// when `key_known` is set (whether a store lookup found the key):
        /// the explanation in the session log, if any.
        fn compile_explained(&self, text: &str, key_known: Option<bool>) -> Option<String> {
            let source = self.root.join("crates/foo/src/lib.rs");
            fs::write(&source, text).unwrap();
            let past = SystemTime::now() - std::time::Duration::from_secs(5);
            fs::File::options().write(true).open(&source).unwrap().set_modified(past).unwrap();
            let inv = parse_invocation(&self.cmd).unwrap();
            let out = &self.f.paths.out_dir;
            let script = format!("printf 'rlib' > {out}/libfoo-abc.rlib; printf '%s\\n' '{out}/libfoo-abc.rlib: {src}' '' '{src}:' > {out}/foo-abc.d", src = source.display());
            let session = self.f.dir.join("session");
            let _ = fs::remove_file(&session);
            fs::File::create_new(&session).unwrap();
            let ctx = Ctx { session: Some(session.clone()), explain: key_known.is_some(), ..self.f.ctx.clone() };
            let store = Store::new(&ctx.store_root);
            let cwd = self.root.to_str().unwrap();
            let key_parts = key_known.map(|known| KeyParts { cwd, env: &self.f.env, extra: &[], key_known: AtomicBool::new(known) });
            let k1 = self.key_in(&self.cmd, &self.root);
            let unit = Unit { llvm_only_marker: None, uses_forge: false, inline_retry: false, ctx: &ctx, inv: &inv, paths: &self.f.paths, store: &store, k1, complete: true, sdkroot: None, clippy: false, incr: IncrementalPlan::default(), build_script: None, key_parts };
            assert_eq!(unit.compile(&["/bin/sh".into()], &["-c".into(), script], &[], None, &HashMap::new()), 0);
            let log = fs::read_to_string(session).unwrap();
            assert!(log.lines().any(|l| l.starts_with("miss\t") && l.ends_with("\tstored")), "{log}");
            log.lines().find_map(|l| l.strip_prefix("explain\t")).map(|l| explain::readable(l.rsplit('\t').next().unwrap()))
        }
    }

    /// A unit records its key only with `--explain-misses`; it explains a
    /// miss by its sources when the store lookup found its key
    /// (`key_known`), and by its key records otherwise.
    #[test]
    #[cfg(unix)]
    fn stored_units_record_their_keys_only_when_asked() {
        let c = Checkout::new("explain-unit");
        let store_dir = c.f.ctx.store_root.join(store::STORE_VERSION);
        assert_eq!(c.compile_explained("pub fn one() {}\n", None), None);
        assert!(store_dir.join("units").is_dir() && !store_dir.join("keys").exists(), "a build without --explain-misses wrote key records");

        // The key is stored, without a record: by the sources.
        assert_eq!(c.compile_explained("pub fn two() {}\n", Some(true)).as_deref(), Some("sources: src/lib.rs changed"));
        let store = Store::new(&c.f.ctx.store_root);
        assert_eq!(store.key_records("foo", 10).len(), 1);
        // Had the lookup not found it, only records could say, and the unit's
        // own key is not a unit to compare with.
        assert_eq!(c.compile_explained("pub fn three() {}\n", Some(false)).as_deref(), Some("new: foo 1.2.3"));
        // Without the option again: nothing is explained or recorded.
        let before = store.key_records("foo", 10);
        assert_eq!(c.compile_explained("pub fn four() {}\n", None), None);
        assert_eq!(store.key_records("foo", 10), before);
    }

    /// A unit taken from the store records its key under the store's lock,
    /// as a unit being stored, and only while the unit is still stored:
    /// nothing is recorded while a `gc` runs, or once it took the unit.
    #[test]
    #[cfg(unix)]
    fn a_reused_unit_records_its_key_only_while_it_is_stored() {
        let c = Checkout::new("explain-hit");
        assert_eq!(c.compile_explained("pub fn one() {}\n", None), None);
        let store = Store::new(&c.f.ctx.store_root);
        let k1 = c.key_in(&c.cmd, &c.root);
        let (manifest, _) = store.manifests(&k1).next().unwrap();
        let inv = parse_invocation(&c.cmd).unwrap();
        let ctx = Ctx { explain: true, ..c.f.ctx.clone() };
        let key_parts = Some(KeyParts { cwd: c.root.to_str().unwrap(), env: &c.f.env, extra: &[], key_known: AtomicBool::new(true) });
        let unit = Unit { llvm_only_marker: None, uses_forge: false, inline_retry: false, ctx: &ctx, inv: &inv, paths: &c.f.paths, store: &store, k1: k1.clone(), complete: true, sdkroot: None, clippy: false, incr: IncrementalPlan::default(), build_script: None, key_parts };

        // What `forge store gc` holds while it collects: the unit does not
        // wait for it, and records nothing.
        let gc = fs::File::options().read(true).write(true).create(true).truncate(false).open(c.f.ctx.store_root.join(store::STORE_VERSION).join("gc.lock")).unwrap();
        gc.lock().unwrap();
        unit.record_hit(&k1, &manifest);
        assert!(store.key_records("foo", 10).is_empty(), "recorded a key while a gc ran");
        gc.unlock().unwrap();
        // The gc took the unit.
        fs::remove_file(&manifest).unwrap();
        unit.record_hit(&k1, &manifest);
        assert!(store.key_records("foo", 10).is_empty(), "recorded the key of a unit no longer stored");

        // Stored again: the unit is recorded.
        assert_eq!(c.compile_explained("pub fn one() {}\n", None), None);
        assert!(manifest.is_file());
        unit.record_hit(&k1, &manifest);
        assert_eq!(store.key_records("foo", 10).into_iter().map(|(k, _, _)| k).collect::<Vec<_>>(), [k1]);
    }

    #[test]
    #[cfg(unix)]
    fn mixed_absolute_watches_sort_by_their_portable_names() {
        let mut a = Checkout::new("watch-order-a");
        let shared = Fixture::new("watch-order-m");
        let mut z = Checkout::new("watch-order-z");
        let external = shared.dir.canonicalize().unwrap().join("external");
        fs::create_dir(&external).unwrap();
        assert!(a.root < external && external < z.root);
        for c in [&mut a, &mut z] {
            let local = c.root.join("schema");
            fs::create_dir(&local).unwrap();
            fs::write(local.join("table.sql"), "select 1;").unwrap();
            c.watch(&[local.to_str().unwrap(), external.to_str().unwrap()]);
        }
        let key = |c: &Checkout| {
            let inv = parse_invocation(&c.cmd).unwrap();
            let store = Store::new(&c.f.ctx.store_root);
            c.watched_unit(&inv, &store).k1
        };
        let original = key(&a);
        assert_eq!(original, key(&z));
        fs::write(external.join("other.sql"), "select 2;").unwrap();
        assert_ne!(original, key(&z));
    }

    #[test]
    #[cfg(unix)]
    fn a_workspace_crate_has_one_key_in_every_checkout() {
        let (a, b) = (Checkout::new("checkout-a"), Checkout::new("checkout-b-longer"));
        assert!(a.f.paths.workspace.is_some());
        let key = a.key_in(&a.cmd, &a.root);
        assert_eq!(key, b.key_in(&b.cmd, &b.root));
        // A source named by its whole path is the same source; the place in
        // the workspace matters.
        let whole = |c: &Checkout| c.cmd.replace("crates/foo", c.root.join("crates/foo").to_str().unwrap());
        assert_eq!(a.key_in(&whole(&a), &a.root), b.key_in(&whole(&b), &b.root));
        assert_ne!(key, a.key_in(&a.cmd, &a.root.join("crates")));
        // Any other flag may put the path in the output.
        let flag = |c: &Checkout| c.key_in(&format!("{} --cfg here=\"{}\"", c.cmd, c.root.display()), &c.root);
        assert_ne!(flag(&a), flag(&b));
        // Without the workspace (FORGE_RELOCATE_WORKSPACE=0) the checkout is
        // in the key.
        let (mut a, mut b) = (a, b);
        a.f.paths.workspace = None;
        b.f.paths.workspace = None;
        assert_ne!(a.key_in(&a.cmd, &a.root), b.key_in(&b.cmd, &b.root));
        assert!(!tracks_env("FORGE_RELOCATE_WORKSPACE") && !tracks_env("__FORGE_WORKSPACE_ROOT"));
        assert!(!tracks_env("FORGE_OFFLINE"));
        assert!(!tracks_env("FORGE_SINGLE_FLIGHT"));
        assert!(!tracks_env("FORGE_MAX_MEMORY"));
        assert!(!tracks_env("FORGE_SCHEDULER_MEM"));
        assert!(!tracks_env(crate::timings::ENV));
        // What rustc no longer sees cannot have been in the key.
        assert!(FRONT_END_ONLY_ENV.iter().all(|name| !tracks_env(name)));
    }

    #[test]
    fn subcommand_settings_are_not_in_the_key() {
        // Read only by `forge watch`, `docker`, `self-update`, `deps`,
        // `audit` and `install`: setting one must not rebuild anything.
        for name in ["FORGE_WATCH_POLL", "FORGE_DOCKER", "FORGE_REPO", "FORGE_INDEX_URL", "FORGE_ADVISORY_DB_URL", "FORGE_CARGO_INSTALL"] {
            assert!(!tracks_env(name), "{name} is in the key");
        }
        assert!(tracks_env("FORGE_OPT") && tracks_env("FORGE_LTO"));
    }

    /// `FORGE_TIME=1` only prints timings: turning it on to see why a
    /// rebuild is slow must not change the key of any unit, nor must the
    /// file `forge` gives the plugin for them (#1347).
    #[test]
    fn timings_are_not_in_the_key() {
        for name in [forge::ir::time::ENV, forge::ir::time::LOG_ENV] {
            assert!(!tracks_env(name) && !keys_env(name), "{name}");
        }
        let f = Fixture::new("forge-time-key");
        let cmdline = f.cmdline();
        let inv = parse_invocation(&cmdline).unwrap();
        let key = |extra: Option<(&str, &str)>| {
            let vars = [("FORGE_LTO", "auto"), ("CARGO_PKG_VERSION", "1.2.3")];
            let env = key_env(vars.into_iter().chain(extra).map(|(k, v)| (OsString::from(k), OsString::from(v))));
            level1_key(&f.ctx, &inv, "/reg/foo-1.2.3", &f.paths, &env, &[], true).0
        };
        assert_eq!(key(None), key(Some(("FORGE_TIME", "1"))));
        assert_eq!(key(None), key(Some(("__FORGE_TIME_LOG", "/tmp/forge-session-0/time.log"))));
        assert_ne!(key(None), key(Some(("FORGE_OPT", "1"))));
    }

    /// `FORGE_LAZY_LIBS` reaches a key as `forge:deferred-native-code`,
    /// for the libraries whose native code it defers: not as a variable
    /// that would give every other unit (proc-macros first) a key per value.
    #[test]
    fn lazy_libs_reach_the_key_only_through_the_libraries_they_defer() {
        assert!(tracks_env("FORGE_LAZY_LIBS") && !keys_env("FORGE_LAZY_LIBS"));
        for name in ["FORGE_LTO", "FORGE_OPT", "FORGE_LTO_RAW", "CARGO_PKG_NAME", "OUT_DIR", "FORGE_STORE"] {
            assert_eq!(keys_env(name), tracks_env(name), "{name}");
        }
        let f = Fixture::new("lazy-libs-key");
        let cmdline = f.cmdline();
        let inv = parse_invocation(&cmdline).unwrap();
        let key = |lazy: Option<&str>, deferred: bool| {
            let vars = [("FORGE_LTO", Some("auto")), ("FORGE_LAZY_LIBS", lazy), ("CARGO_PKG_VERSION", Some("1.2.3"))];
            let env = key_env(vars.iter().filter_map(|(k, v)| Some((OsString::from(k), OsString::from((*v)?)))));
            assert!(env.contains_key("FORGE_LTO") && !env.contains_key("FORGE_LAZY_LIBS"));
            let extra: Vec<String> = deferred.then(|| "forge:deferred-native-code".to_string()).into_iter().collect();
            level1_key(&f.ctx, &inv, "/reg/foo-1.2.3", &f.paths, &env, &extra, true).0
        };
        assert_eq!(key(None, false), key(Some("0"), false));
        assert_eq!(key(None, false), key(Some("1"), false));
        assert_ne!(key(None, true), key(Some("0"), false));
    }

    #[test]
    fn parallel_map_keeps_the_order_and_stops_after_a_failure() {
        for workers in [1, 4] {
            let all = parallel_map((0..40).collect(), workers, |x: u32| x * 2, |_| false);
            assert_eq!(all, (0..40).map(|x| Some(x * 2)).collect::<Vec<_>>());
            // Results before the failure are all there; the one after it,
            // with one thread, is never computed.
            let stopped = parallel_map((0..40).collect(), workers, |x: u32| x, |&x| x == 10);
            assert!(stopped[..=10].iter().all(Option::is_some));
            if workers == 1 {
                assert!(stopped[11..].iter().all(Option::is_none));
            }
        }
        assert!(parallel_map(Vec::<u8>::new(), 4, |x| x, |_| false).is_empty());
    }

    #[test]
    #[cfg(unix)]
    fn a_workspace_is_found_by_any_spelling_and_not_where_paths_are_decided() {
        let mut c = Checkout::new("spelling");
        let key = c.key_in(&c.cmd, &c.root);
        let root = c.root.to_str().unwrap().to_owned();
        let same = Workspace { real: root.clone(), spelled: root.clone(), manifest_dir: format!("{root}/crates/foo") };
        assert_eq!(c.workspace(&c.cmd), Some(same.clone()));
        assert_eq!(same.remap_args(&c.root).collect::<Vec<_>>(), [format!("--remap-path-prefix={root}=.")]);
        assert_eq!(same.remap_cwd_arg(&c.root), Some(("-Zremap-cwd-prefix=.".into(), true)));
        let subdir = c.root.join("crates/foo");
        assert_eq!(
            same.remap_args(&subdir).collect::<Vec<_>>(),
            [format!("--remap-path-prefix={root}=/forge-workspace")]
        );
        assert_eq!(
            same.remap_cwd_arg(&subdir),
            Some(("-Zremap-cwd-prefix=/forge-workspace/crates/foo".into(), false))
        );
        for flag in ["--remap-path-prefix=/x=/y", "-C instrument-coverage", "-C incremental=/x", "-Zremap-cwd-prefix=."] {
            assert_eq!(c.workspace(&format!("{} {flag}", c.cmd)), None, "{flag}");
        }
        let link = c.f.dir.canonicalize().unwrap().join("link");
        std::os::unix::fs::symlink(&c.root, &link).unwrap();
        c.f.env.insert("CARGO_MANIFEST_DIR".into(), link.join("crates/foo").to_str().unwrap().into());
        let linked = c.workspace(&c.cmd).unwrap();
        assert_eq!(linked, Workspace { real: root, spelled: link.to_str().unwrap().into(), manifest_dir: link.join("crates/foo").to_str().unwrap().into() });
        let linked_args: Vec<_> = linked.remap_args(&c.root).collect();
        assert_eq!(linked_args.len(), 2);
        assert!(linked_args.iter().all(|a| a.ends_with("=.")), "{linked_args:?}");
        assert_eq!(linked.remap_cwd_arg(&link), Some(("-Zremap-cwd-prefix=.".into(), true)));
        c.f.paths.workspace = Some(linked);
        c.f.env.insert("CARGO_MANIFEST_PATH".into(), link.join("crates/foo/Cargo.toml").to_str().unwrap().into());
        assert_eq!(key, c.key_in(&c.cmd, &c.root), "the spelling is not in the key");
        // A package elsewhere.
        c.f.env.insert("CARGO_MANIFEST_DIR".into(), c.f.dir.to_str().unwrap().into());
        assert_eq!(c.workspace(&c.cmd), None);
        c.f.ctx.workspace_root = None;
        assert_eq!(c.workspace(&c.cmd), None);
    }

    #[test]
    fn workspace_paths_in_dep_info_are_the_current_checkout_s() {
        let paths = |root: &str, spelled: &str| Paths {
            target_dir: format!("{spelled}/target"),
            out_dir: format!("{spelled}/target/release/deps"),
            build_out: None,
            workspace: Some(Workspace { real: root.into(), spelled: spelled.into(), manifest_dir: spelled.into() }),
            unmap_workspace: None,
        };
        let rule = |root: &str, spelled: &str| {
            let esc = |s: &str| s.replace(' ', "\\ ");
            let (real, src) = (esc(root), esc(spelled));
            format!("{spelled}/target/release/deps/x.rmeta: src/lib.rs {src}/a.rs {real}/b.rs {src}/target/g.rs\n\n{src}/a.rs:\n{real}/b.rs:\n{src}/target/g.rs:\n# env-dep:HERE={spelled}/x\n")
        };
        let checkouts = [("/w/one", "/w/one"), ("/private/var/two", "/var/two"), ("/x/a b/c", "/x/a b/c"), ("/real", "/a/longer/link to it")];
        for from in checkouts {
            let text = rule(from.0, from.1);
            let saved = paths(from.0, from.1).depinfo_paths(&text, false).unwrap().into_owned();
            assert!(!saved.contains(from.0) && !saved.contains(from.1), "{saved}");
            assert_eq!(paths(from.0, from.1).depinfo_paths(&saved, true).unwrap(), text);
        }
        // With one spelling each, also from one checkout to another.
        let saved = paths("/w/one", "/w/one").depinfo_paths(&rule("/w/one", "/w/one"), false).unwrap().into_owned();
        assert_eq!(paths("/x/a b/c", "/x/a b/c").depinfo_paths(&saved, true).unwrap(), rule("/x/a b/c", "/x/a b/c"));

        let p = paths("/w/one", "/w/one");
        assert_eq!(p.norm_input("/w/one/src/lib.rs"), "$WORKSPACE/src/lib.rs");
        assert_eq!(p.norm_input("/w/one/target/g.rs"), "$TARGET/g.rs");
        assert_eq!(p.norm_input("/w/one-more/src/lib.rs"), "/w/one-more/src/lib.rs");
        assert_eq!(p.resolve_input("$WORKSPACE/src/lib.rs").unwrap().as_ref(), Path::new("/w/one/src/lib.rs"));
        // Relative workspace remapping (`unmap_workspace: None`) does not
        // rewrite `/forge-workspace`, while `OUT_DIR` is still unmapped.
        let p_rel = Paths { build_out: Some(("/t d/build/x/out".into(), "/forge-out-dir/x".into())), ..p };
        assert_eq!(p_rel.unmap("--> /forge-workspace/target/g.rs:1:2"), "--> /forge-workspace/target/g.rs:1:2");
        assert_eq!(p_rel.unmap("--> /forge-out-dir/x/g.rs:1:2 /forge-out-dir/xy/g.rs"), "--> /t d/build/x/out/g.rs:1:2 /forge-out-dir/xy/g.rs");
        // Subdirectory fallback remapping (`unmap_workspace: Some(...)`) unmaps
        // `/forge-workspace` back to the checkout for cargo and the reader.
        let p = Paths { unmap_workspace: Some("/w/one".into()), ..p_rel };
        assert_eq!(p.unmap("--> /forge-workspace/target/g.rs:1:2"), "--> /w/one/target/g.rs:1:2");
        assert_eq!(p.unmap("--> /forge-out-dir/x/g.rs:1:2 /forge-out-dir/xy/g.rs"), "--> /t d/build/x/out/g.rs:1:2 /forge-out-dir/xy/g.rs");
        assert_eq!(
            p.unmap_depinfo("x: /forge-workspace/a.rs /forge-out-dir/x/g.rs\n\n/forge-out-dir/x/g.rs:\n# env-dep:A=/forge-workspace\n"),
            "x: /w/one/a.rs /t\\ d/build/x/out/g.rs\n\n/t\\ d/build/x/out/g.rs:\n# env-dep:A=/forge-workspace\n"
        );
        // A checkout whose own name is the placeholder's.
        let p = Paths { unmap_workspace: Some("/w/forge-workspace".into()), ..paths("/w/forge-workspace", "/w/forge-workspace") };
        assert_eq!(p.unmap_depinfo("/w/forge-workspace/t/x: /forge-workspace/a.rs\n"), "/w/forge-workspace/t/x: /w/forge-workspace/a.rs\n");
    }

    #[test]
    fn build_out_is_unmapped_without_workspace() {
        let p = Paths {
            target_dir: "/t".into(),
            out_dir: "/t/release/deps".into(),
            build_out: Some(("/t d/build/x/out".into(), "/forge-out-dir/x".into())),
            workspace: None,
            unmap_workspace: None,
        };
        assert_eq!(p.unmap("--> /forge-out-dir/x/g.rs:1:2 /forge-out-dir/xy/g.rs"), "--> /t d/build/x/out/g.rs:1:2 /forge-out-dir/xy/g.rs");
        assert_eq!(
            p.unmap_depinfo("x: /forge-out-dir/x/g.rs\n\n/forge-out-dir/x/g.rs:\n"),
            "x: /t\\ d/build/x/out/g.rs\n\n/t\\ d/build/x/out/g.rs:\n"
        );
    }

    #[test]
    #[cfg(windows)]
    fn windows_backslash_paths_are_unmapped_and_escaped() {
        let p = Paths {
            target_dir: r"C:\work\repo\target".into(),
            out_dir: r"C:\work\repo\target\release\deps".into(),
            build_out: Some((r"C:\t d\build\x\out".into(), "/forge-out-dir/x".into())),
            workspace: Some(Workspace {
                real: r"C:\work\repo".into(),
                spelled: r"C:\work\repo".into(),
                manifest_dir: r"C:\work\repo".into(),
            }),
            unmap_workspace: Some(r"C:\work\repo".into()),
        };
        assert_eq!(p.unmap(r"--> /forge-workspace\sub\mod.rs:1:2"), r"--> C:\work\repo\sub\mod.rs:1:2");
        assert_eq!(p.unmap(r"--> /forge-out-dir/x\gen.rs:1:2"), r"--> C:\t d\build\x\out\gen.rs:1:2");
        assert_eq!(
            p.unmap(r#"{"file_name":"/forge-workspace\\sub\\mod.rs","rendered":" --> /forge-workspace\\sub\\mod.rs:1:1"}"#),
            r#"{"file_name":"C:\\work\\repo\\sub\\mod.rs","rendered":" --> C:\\work\\repo\\sub\\mod.rs:1:1"}"#
        );
        assert_eq!(
            p.unmap(r#"{"file_name":"/forge-out-dir/x\\gen.rs"}"#),
            r#"{"file_name":"C:\\t d\\build\\x\\out\\gen.rs"}"#
        );
        assert_eq!(
            p.unmap_depinfo("x: /forge-workspace\\a.rs /forge-out-dir/x\\gen.rs\n\n/forge-workspace\\a.rs:\n/forge-out-dir/x\\gen.rs:\n"),
            "x: C:\\work\\repo\\a.rs C:\\t\\ d\\build\\x\\out\\gen.rs\n\nC:\\work\\repo\\a.rs:\nC:\\t\\ d\\build\\x\\out\\gen.rs:\n"
        );
        assert_eq!(replace_path(r"C:\proj\ 2\a.rs", r"C:\proj", "X", Text::Inputs), r"C:\proj\ 2\a.rs");
    }

    #[test]
    #[cfg(unix)]
    fn a_unit_compiled_during_a_gc_is_not_stored_and_does_not_wait() {
        let mut f = Fixture::new("compile-during-gc");
        f.paths.workspace = None;
        let session = f.dir.join("session");
        f.ctx.session = Some(session.clone());
        let source = f.dir.join("lib.rs");
        fs::write(&source, "").unwrap();
        let old = UNIX_EPOCH + std::time::Duration::from_secs(1_000_000_000);
        fs::File::options().write(true).open(&source).unwrap().set_modified(old).unwrap();
        let inv_line = f.cmdline();
        let inv = parse_invocation(&inv_line).unwrap();
        let store = Store::open(&f.ctx.store_root).unwrap();
        let k1 = "a".repeat(64);
        let unit = Unit { llvm_only_marker: None, uses_forge: false, inline_retry: false, ctx: &f.ctx, inv: &inv, paths: &f.paths, store: &store, k1: k1.clone(), complete: true, build_script: None, sdkroot: None, clippy: false, incr: IncrementalPlan::default(), key_parts: None };
        let (out, source) = (inv.out_dir.display(), source.display());
        let compiler = vec!["/bin/sh".to_string()];
        let args = vec!["-c".into(), format!("printf 'ok' > '{out}/libfoo-abc.rlib'; printf 'libfoo-abc.rlib: {source}\\n\\n{source}:\\n' > '{out}/foo-abc.d'")];
        // What `forge store gc` holds while it collects.
        let gc = fs::File::options().read(true).write(true).create(true).truncate(false).open(f.ctx.store_root.join("v2/gc.lock")).unwrap();
        gc.lock().unwrap();
        let started = std::time::Instant::now();
        assert_eq!(unit.compile(&compiler, &args, &[], None, &HashMap::new()), 0);
        assert!(started.elapsed() < std::time::Duration::from_secs(10), "waited {:?} for the gc", started.elapsed());
        assert_eq!(fs::read(inv.out_dir.join("libfoo-abc.rlib")).unwrap(), b"ok");
        assert_eq!(store.manifests(&k1).count(), 0);
        assert!(fs::read_to_string(&session).unwrap().ends_with("\tthe store is being collected\n"));
        gc.unlock().unwrap();
        assert_eq!(unit.compile(&compiler, &args, &[], None, &HashMap::new()), 0);
        assert_eq!(store.manifests(&k1).count(), 1, "{}", fs::read_to_string(&session).unwrap());
    }

    /// Single-flight (#732) while a background `gc` (`store.max_size`) holds
    /// the store's lock: the leader compiles, cannot store and reports
    /// `unshareable`; its waiter wakes and compiles for itself. Neither waits
    /// for the `gc`, and neither waits for the other once the leader is done.
    #[test]
    #[cfg(unix)]
    fn single_flight_during_a_gc_compiles_without_storing_or_deadlocking() {
        let mut f = Fixture::new("single-flight-during-gc");
        let session = f.dir.join("session");
        f.ctx.session = Some(session.clone());
        let source = f.dir.join("lib.rs");
        fs::write(&source, "pub fn foo() {}\n").unwrap();
        // Older than the compilation, on a coarse clock too: an input, not an output.
        let old = UNIX_EPOCH + std::time::Duration::from_secs(1_000_000_000);
        fs::File::options().write(true).open(&source).unwrap().set_modified(old).unwrap();
        let cmd = f.cmdline().replace("/reg/foo-1.2.3/src/lib.rs", source.to_str().unwrap());
        let expanded = args(&cmd);
        let inv = Invocation::parse(expanded.iter().map(String::as_str)).unwrap();
        let (calls, go) = (f.dir.join("calls"), f.dir.join("go"));
        // The first compilation (the leader's) runs until the test says `go`.
        let (out, src) = (inv.out_dir.display(), source.display());
        let script = format!(
            "echo x >> '{calls}'; if [ \"$(wc -l < '{calls}')\" -eq 1 ]; then i=0; while [ ! -e '{go}' ] && [ $i -lt 400 ]; do sleep 0.05; i=$((i+1)); done; fi; \
             printf ok > '{out}/libfoo-abc.rlib'; printf 'libfoo-abc.rlib: {src}\\n\\n{src}:\\n' > '{out}/foo-abc.d'",
            calls = calls.display(),
            go = go.display(),
        );
        let compiler = vec!["/bin/sh".to_string()];
        let rargs: Vec<String> = ["-c".into(), script, "sh".into()].into_iter().chain(expanded.iter().cloned()).collect();
        let store = Store::open(&f.ctx.store_root).unwrap();
        let gc = fs::File::options().read(true).write(true).create(true).truncate(false).open(f.ctx.store_root.join("v2/gc.lock")).unwrap();
        gc.lock().unwrap();
        let calls_made = || fs::read_to_string(&calls).map_or(0, |text| text.lines().count());
        let wait_for = |what: &str, done: &dyn Fn() -> bool| {
            let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
            while !done() {
                assert!(std::time::Instant::now() < deadline, "timed out waiting for {what}");
                std::thread::sleep(std::time::Duration::from_millis(10));
            }
        };
        let started = std::time::Instant::now();
        std::thread::scope(|s| {
            let run = || run_unit(&f.ctx, &inv, &compiler, &rargs, &expanded, None, false, None, false).code;
            let leader = s.spawn(run);
            wait_for("the leader to compile", &|| calls_made() == 1);
            let locks: Vec<PathBuf> = fs::read_dir(f.ctx.store_root.join("v2/inflight"))
                .unwrap()
                .flat_map(|shard| fs::read_dir(shard.unwrap().path()).unwrap())
                .map(|lock| lock.unwrap().path())
                .collect();
            let [lock] = &locks[..] else { panic!("one unit in flight: {locks:?}") };
            assert!(fs::read_to_string(lock).unwrap().contains("state=running"));
            let waiter = s.spawn(run);
            // The waiter neither compiles nor finishes while the leader runs.
            std::thread::sleep(std::time::Duration::from_millis(500));
            assert_eq!(calls_made(), 1, "the waiter compiled while the leader ran");
            assert!(!waiter.is_finished());
            fs::write(&go, "").unwrap();
            assert_eq!(leader.join().unwrap(), 0);
            assert!(fs::read_to_string(lock).unwrap().contains("state=unshareable"), "{}", fs::read_to_string(lock).unwrap());
            assert_eq!(waiter.join().unwrap(), 0);
        });
        assert!(started.elapsed() < std::time::Duration::from_secs(30), "took {:?}", started.elapsed());
        assert_eq!(calls_made(), 2, "the waiter restored instead of compiling");
        let log = fs::read_to_string(&session).unwrap();
        assert_eq!(log.lines().filter(|line| line.ends_with("\tthe store is being collected")).count(), 2, "{log}");
        assert_eq!(store.status().units, 0);
        assert_eq!(fs::read(inv.out_dir.join("libfoo-abc.rlib")).unwrap(), b"ok");
    }

    #[test]
    fn unit_compile_unmaps_build_out_depinfo_without_workspace() {
        let mut f = Fixture::new("compile-build-out-unmap");
        let build_out = f.dir.join("build-out");
        fs::create_dir_all(&build_out).unwrap();
        let generated = build_out.join("gen.rs");
        fs::write(&generated, "pub fn gen() {}\n").unwrap();
        f.paths.workspace = None;
        f.paths.build_out = Some((build_out.to_str().unwrap().into(), "/forge-out-dir/foo".into()));
        let cmd = f.cmdline();
        let inv = parse_invocation(&cmd).unwrap();
        let store = Store::new(&f.ctx.store_root);
        let k1 = "a".repeat(64);
        let unit = Unit {
            llvm_only_marker: None,
            uses_forge: false,
            inline_retry: false,
            ctx: &f.ctx,
            inv: &inv,
            paths: &f.paths,
            store: &store,
            k1: k1.clone(),
            complete: true,
            sdkroot: None,
            clippy: false,
            incr: IncrementalPlan::default(),
            build_script: None,
            key_parts: None,
        };
        #[cfg(unix)]
        let (compiler, args) = {
            let out = inv.out_dir.display();
            (
                vec!["/bin/sh".into()],
                vec![
                    "-c".into(),
                    format!("printf 'ok' > \"{out}/libfoo-abc.rlib\"; printf 'libfoo-abc.rlib: /forge-out-dir/foo/gen.rs\\n\\n/forge-out-dir/foo/gen.rs:\\n' > \"{out}/foo-abc.d\""),
                ],
            )
        };
        #[cfg(windows)]
        let (compiler, args) = {
            let out = inv.out_dir.to_string_lossy().replace('/', "\\");
            let rustc = f.dir.join("rustc.cmd");
            let script = format!(
                "@echo off\r\necho ok>\"{out}\\libfoo-abc.rlib\"\r\n(\r\necho libfoo-abc.rlib: /forge-out-dir/foo/gen.rs\r\necho.\r\necho /forge-out-dir/foo/gen.rs:\r\n)>\"{out}\\foo-abc.d\"\r\n"
            );
            fs::write(&rustc, script).unwrap();
            (vec![rustc.to_str().unwrap().into()], Vec::<String>::new())
        };
        assert_eq!(unit.compile(&compiler, &args, &[], None, &HashMap::new()), 0);
        let dep = fs::read_to_string(inv.out_dir.join("foo-abc.d")).unwrap();
        assert!(!dep.contains("/forge-out-dir/foo"), "{dep}");
        assert!(dep.contains(&format!("{}/gen.rs", build_out.display())), "{dep}");
        let (_, m) = store.manifests(&k1).next().unwrap();
        let cached = String::from_utf8(store.read_replay(&m.depinfo.unwrap().1).unwrap()).unwrap();
        assert!(!cached.contains("/forge-out-dir/foo"), "{cached}");
        assert!(cached.contains("$FORGE{BUILD_OUT}/gen.rs"), "{cached}");
    }

    #[test]
    #[cfg(windows)]
    fn windows_json_diagnostics_relocate_across_checkouts() {
        let ws = Workspace {
            real: r"C:\work\real_a".into(),
            spelled: r"C:\work\link_a".into(),
            manifest_dir: r"C:\work\link_a".into(),
        };
        assert!(ws.leaks_into(br#"{"file_name":"C:\\work\\link_a\\sub\\mod.rs"}"#));
        assert!(ws.leaks_into(br#"{"file_name":"C:\\work\\real_a\\sub\\mod.rs"}"#));
        assert!(!ws.leaks_into(br#"{"file_name":"C:\\work\\other\\sub\\mod.rs"}"#));

        let paths_a = Paths {
            target_dir: r"C:\work\link_a\target".into(),
            out_dir: r"C:\work\link_a\target\release\deps".into(),
            build_out: None,
            workspace: Some(ws),
            unmap_workspace: None,
        };
        let paths_b = Paths {
            target_dir: r"C:\work\repo_b\target".into(),
            out_dir: r"C:\work\repo_b\target\release\deps".into(),
            build_out: None,
            workspace: Some(Workspace {
                real: r"C:\work\repo_b".into(),
                spelled: r"C:\work\repo_b".into(),
                manifest_dir: r"C:\work\repo_b".into(),
            }),
            unmap_workspace: None,
        };
        let msg_a = r#"{"file_name":"C:\\work\\link_a\\sub\\mod.rs","other":"C:\\work\\real_a\\sub\\other.rs"}"#;
        let templated = paths_a.to_template(msg_a).unwrap();
        assert!(!templated.contains("link_a") && !templated.contains("real_a"), "{templated}");
        assert_eq!(
            paths_b.expand_template(&templated).unwrap(),
            r#"{"file_name":"C:\\work\\repo_b\\sub\\mod.rs","other":"C:\\work\\repo_b\\sub\\other.rs"}"#
        );

        let mut a = Fixture::new("win-json-a");
        let mut b = Fixture::new("win-json-b");
        b.ctx.store_root = a.ctx.store_root.clone();
        let root_a = a.dir.join("repo_a");
        let root_b = b.dir.join("repo_b");
        for root in [&root_a, &root_b] {
            fs::create_dir_all(root.join("sub")).unwrap();
            fs::write(root.join("sub/mod.rs"), "pub fn m() {}\n").unwrap();
            fs::create_dir_all(root.join("target/release/deps")).unwrap();
        }
        let make_paths = |root: &Path| {
            let s = root.to_str().unwrap().to_owned();
            Paths {
                target_dir: format!(r"{s}\target"),
                out_dir: format!(r"{s}\target\release\deps"),
                build_out: None,
                workspace: Some(Workspace { real: s.clone(), spelled: s.clone(), manifest_dir: s.clone() }),
                unmap_workspace: Some(s),
            }
        };
        a.paths = make_paths(&root_a);
        b.paths = make_paths(&root_b);
        let cmd_for = |p: &Paths| {
            format!(
                "--crate-name foo src/lib.rs --crate-type lib --emit=dep-info,metadata,link -C metadata=abc -C extra-filename=-abc --error-format=json --out-dir {}",
                p.out_dir
            )
        };
        let (cmd_a, cmd_b) = (cmd_for(&a.paths), cmd_for(&b.paths));
        let (inv_a, inv_b) = (parse_invocation(&cmd_a).unwrap(), parse_invocation(&cmd_b).unwrap());
        let k1 = "b".repeat(64);
        let rkey = rendered_key(&k1, &inv_a);
        assert_eq!(rkey, rendered_key(&k1, &inv_b));

        let rustc = a.dir.join("rustc.cmd");
        let out_a = &a.paths.out_dir;
        let script = format!(
            "@echo off\r\necho ok>\"{out_a}\\libfoo-abc.rlib\"\r\n(\r\necho libfoo-abc.rlib: /forge-workspace\\sub\\mod.rs\r\necho.\r\necho /forge-workspace\\sub\\mod.rs:\r\n)>\"{out_a}\\foo-abc.d\"\r\necho {{\"$message_type\":\"diagnostic\",\"message\":\"unused\",\"spans\":[{{\"file_name\":\"/forge-workspace\\\\sub\\\\mod.rs\"}}],\"rendered\":\" --> /forge-workspace\\\\sub\\\\mod.rs:1:1\\n\"}} 1>&2\r\n"
        );
        fs::write(&rustc, script).unwrap();
        let store = Store::new(&a.ctx.store_root);
        let unit_a = Unit {
            llvm_only_marker: None,
            uses_forge: false,
            inline_retry: false,
            ctx: &a.ctx,
            inv: &inv_a,
            paths: &a.paths,
            store: &store,
            k1: k1.clone(),
            complete: true,
            sdkroot: None,
            clippy: false,
            incr: IncrementalPlan::default(),
            build_script: None,
            key_parts: None,
        };
        assert_eq!(unit_a.compile(&[rustc.to_str().unwrap().into()], &[], &[], None, &HashMap::new()), 0);

        let (manifest_path, manifest) = store.manifests(&rkey).next().expect("stored manifest");
        let stored_stderr = String::from_utf8(store.read_replay(&manifest.stderr).unwrap()).unwrap();
        assert!(!stored_stderr.contains("repo_a"), "{stored_stderr}");
        assert!(stored_stderr.contains("$FORGE{WORKSPACE_JSON}"), "{stored_stderr}");

        let unit_b = Unit {
            llvm_only_marker: None,
            uses_forge: false,
            inline_retry: false,
            ctx: &b.ctx,
            inv: &inv_b,
            paths: &b.paths,
            store: &store,
            k1,
            complete: true,
            sdkroot: None,
            clippy: false,
            incr: IncrementalPlan::default(),
            build_script: None,
            key_parts: None,
        };
        assert!(unit_b.restore(&rkey, &manifest_path, &manifest).unwrap());
        let restored = b.paths.expand_template(&stored_stderr).unwrap();
        let esc_b = root_b.to_str().unwrap().replace('\\', r"\\");
        assert!(!restored.contains("repo_a"), "{restored}");
        assert!(restored.contains(&format!(r#""file_name":"{esc_b}\\sub\\mod.rs""#)), "{restored}");
        assert!(restored.contains(&format!(r" --> {esc_b}\\sub\\mod.rs:1:1")), "{restored}");
    }

    #[test]
    #[cfg(windows)]
    fn windows_workspace_verbatim_slashes_and_wide_leaks() {
        let f = Fixture::new("win-ws-relocate");
        let root = f.dir.join("repo");
        let pkg = root.join("crates").join("app");
        fs::create_dir_all(&pkg).unwrap();
        let canon = root.canonicalize().unwrap();
        assert!(canon.to_str().unwrap().starts_with(r"\\?\"));
        let stripped = strip_verbatim(&canon);
        assert!(!stripped.to_str().unwrap().starts_with(r"\\?\"));
        assert_eq!(stripped.canonicalize().unwrap(), canon);
        // UNC verbatim paths stay untouched.
        let unc = Path::new(r"\\?\UNC\server\share\repo");
        assert_eq!(strip_verbatim(unc), unc);

        // `Workspace::of_relocatable` strips `\\?\` for `real` and preserves `manifest`'s spelling
        // (including 8.3 short `%TEMP%` names such as `RUNNER~1` and lowercase drive letters).
        let mut ctx = f.ctx.clone();
        ctx.workspace_root = Some(canon.clone());
        let cmdline = f.cmdline();
        let inv = parse_invocation(&cmdline).unwrap();
        let ws = Workspace::of_relocatable(&ctx, &inv, &pkg, Some(pkg.to_str().unwrap())).unwrap();
        assert_eq!(ws.real, stripped.to_str().unwrap());
        assert_eq!(ws.spelled, root.to_str().unwrap());
        let plain_pkg = stripped.join("crates").join("app");
        let ws_plain = Workspace::of_relocatable(&ctx, &inv, &plain_pkg, Some(plain_pkg.to_str().unwrap())).unwrap();
        assert_eq!(ws_plain.real, stripped.to_str().unwrap());
        assert_eq!(ws_plain.spelled, ws_plain.real);
        // Lowercase drive letter (`c:\...`, e.g. VS Code / rust-analyzer) stays distinct from
        // canonical `C:\...` so byte-based `relative()` and leak scanning cover both spellings.
        let stripped_str = stripped.to_str().unwrap();
        let mut chars = stripped_str.chars();
        let drive = chars.next().unwrap();
        assert!(drive.is_ascii_alphabetic());
        let lower_root = format!("{}{}", drive.to_ascii_lowercase(), chars.as_str());
        let lower_pkg = format!(r"{lower_root}\crates\app");
        let ws_lower = Workspace::of_relocatable(&ctx, &inv, &plain_pkg, Some(&lower_pkg)).unwrap();
        assert_eq!(ws_lower.real, stripped_str);
        assert_eq!(ws_lower.spelled, lower_root);
        assert_ne!(ws_lower.spelled, ws_lower.real);
        assert_eq!(ws_lower.relative(&format!(r"{lower_root}\crates\app\src\lib.rs")), Some(r"\crates\app\src\lib.rs"));
        assert_eq!(ws_lower.relative(&format!(r"{stripped_str}\crates\app\src\lib.rs")), Some(r"\crates\app\src\lib.rs"));
        assert!(ws_lower.leaks_into(lower_root.as_bytes()));
        assert!(ws_lower.leaks_into(&win_utf16le(&lower_root)));
        assert!(ws_lower.leaks_into(stripped_str.as_bytes()));
        assert_eq!(ws_lower.classify_leak(lower_root.as_bytes()), Some(WorkspaceLeak::Checkout));
        assert_eq!(ws_lower.classify_leak(stripped_str.as_bytes()), Some(WorkspaceLeak::Hard));

        assert!(ws.cwd_is_root(&root));
        assert!(!ws.cwd_is_root(&pkg));
        assert_eq!(ws.remap_cwd_arg(&root), Some(("-Zremap-cwd-prefix=.".into(), true)));
        assert_eq!(
            ws.remap_cwd_arg(&pkg),
            Some(("-Zremap-cwd-prefix=/forge-workspace/crates/app".into(), false))
        );

        // `Workspace::relative` accepts exact `\` and `/` root spellings, and rejects mixed roots.
        let win_ws = Workspace {
            real: r"C:\work\with space".into(),
            spelled: r"C:\work\with space".into(),
            manifest_dir: r"C:\work\with space\crates\a".into(),
        };
        assert_eq!(win_ws.relative(r"C:\work\with space\crates\a\src\lib.rs"), Some(r"\crates\a\src\lib.rs"));
        assert_eq!(win_ws.relative(r"C:\work\with space/crates/a/src/lib.rs"), Some("/crates/a/src/lib.rs"));
        assert_eq!(win_ws.relative("C:/work/with space/crates/a/src/lib.rs"), Some("/crates/a/src/lib.rs"));
        assert_eq!(win_ws.relative(r"C:/work\with space\crates\a\src\lib.rs"), None);
        assert_eq!(win_ws.relative(r"C:\work\with space-other\src\lib.rs"), None);

        // `contains_root` / `leaks_into` catches raw, JSON, forward-slash, and UTF-16LE spellings.
        assert!(win_ws.leak_scanner().max_len() >= win_utf16le(&win_ws.real).len());
        assert!(win_ws.leaks_into(br"C:\work\with space\src\lib.rs"));
        assert!(win_ws.leaks_into(br"C:\\work\\with space\\src\\lib.rs"));
        assert!(win_ws.leaks_into(b"C:/work/with space/src/lib.rs"));
        assert!(win_ws.leaks_into(&win_utf16le(r"C:\work\with space\src\lib.rs")));
        assert!(win_ws.leaks_into(&win_utf16le("C:/work/with space/src/lib.rs")));
        assert!(!win_ws.leaks_into(b"/forge-workspace/src/lib.rs"));

        // Forward-slash workspace paths round-trip through templates and dep-info across checkouts.
        let paths_a = Paths {
            target_dir: r"C:\work\with space\target".into(),
            out_dir: r"C:\work\with space\target\debug\deps".into(),
            build_out: None,
            workspace: Some(win_ws),
            unmap_workspace: None,
        };
        let paths_b = Paths {
            target_dir: r"D:\other repo\target".into(),
            out_dir: r"D:\other repo\target\debug\deps".into(),
            build_out: None,
            workspace: Some(Workspace {
                real: r"D:\other repo".into(),
                spelled: r"D:\other repo".into(),
                manifest_dir: r"D:\other repo\crates\a".into(),
            }),
            unmap_workspace: None,
        };
        let dep_a = "C:\\work\\with space\\target\\debug\\deps\\a.d: C:/work/with\\ space/src/lib.rs\n\nC:/work/with\\ space/src/lib.rs:\n";
        let templated = paths_a.depinfo_paths(dep_a, false).unwrap();
        assert!(templated.contains("$FORGE{WORKSPACE_SLASH}"), "{templated}");
        assert!(!templated.contains("with space") && !templated.contains(r"with\ space"), "{templated}");
        let expanded = paths_b.depinfo_paths(&templated, true).unwrap();
        assert_eq!(expanded, "D:\\other repo\\target\\debug\\deps\\a.d: D:/other\\ repo/src/lib.rs\n\nD:/other\\ repo/src/lib.rs:\n");
    }

    #[test]
    fn only_whole_paths_are_replaced() {
        let inputs = |text: &str| replace_path(text, "/tmp/proj", "X", Text::Inputs).into_owned();
        assert_eq!(inputs("/tmp/proj/a.rs /tmp/proj\n/tmp/proj/b.rs:\n/tmp/proj:\n"), "X/a.rs X\nX/b.rs:\nX:\n");
        for other in ["/tmp/proj~shared/a.rs", "/tmp/proj-2/a.rs", "/tmp/proj\\ 2/a.rs", "/tmp/proj,v/a.rs", "/tmp/proj'/a.rs", "/tmp/proj:x/a.rs", "/tmp/proj=/a.rs", "/tmp/projé/a.rs", "/b/tmp/proj/a.rs", "b\\ /tmp/proj/a.rs"] {
            for text in [other.to_owned(), format!("src/lib.rs {other} src/b.rs"), format!("{other}:\n")] {
                assert_eq!(inputs(&text), text);
            }
        }
        let message = |text: &str| replace_path(text, "/tmp/proj", "X", Text::Message).into_owned();
        assert_eq!(message(r#"{"file":"/tmp/proj/a.rs","rendered":"\u001b[1;94m--> \u001b[0m/tmp/proj/a.rs:1\n/tmp/proj\n\"/tmp/proj\" `/tmp/proj`"}"#),
            r#"{"file":"X/a.rs","rendered":"\u001b[1;94m--> \u001b[0mX/a.rs:1\nX\n\"X\" `X`"}"#);
        for other in ["/tmp/proj~shared/a.rs", "/tmp/proj shared/a.rs", "/tmp/proj-2", "/b/tmp/proj/a.rs", "b/m/tmp/proj", r"b\\n/tmp/proj/"] {
            assert_eq!(message(&format!("--> {other}")), format!("--> {other}"));
        }
        // The same through dep-info as a whole: nothing is lost or moved.
        let ws = Workspace { real: "/tmp/proj".into(), spelled: "/tmp/proj".into(), manifest_dir: "/tmp/proj".into() };
        let paths = Paths { target_dir: "/out".into(), out_dir: "/out/deps".into(), build_out: None, workspace: Some(ws), unmap_workspace: None };
        let text = "/out/deps/x.d: /tmp/proj/a.rs /tmp/proj~shared/input.rs\n\n/tmp/proj/a.rs:\n/tmp/proj~shared/input.rs:\n";
        let saved = paths.depinfo_paths(text, false).unwrap();
        assert_eq!(saved, "$FORGE{OUT}/x.d: $FORGE{WORKSPACE}/a.rs /tmp/proj~shared/input.rs\n\n$FORGE{WORKSPACE}/a.rs:\n/tmp/proj~shared/input.rs:\n");
        assert_eq!(paths.depinfo_paths(&saved, true).unwrap(), text);
    }

    #[test]
    fn both_spellings_of_the_root_are_restored_where_there_is_one() {
        let paths = |real: &str, spelled: &str| Paths {
            target_dir: format!("{spelled}/target"),
            out_dir: format!("{spelled}/target/release/deps"),
            build_out: None,
            workspace: Some(Workspace { real: real.into(), spelled: spelled.into(), manifest_dir: spelled.into() }),
            unmap_workspace: None,
        };
        let rule = |real: &str, spelled: &str| format!("{spelled}/target/release/deps/x.d: {spelled}/a.rs {real}/b.rs\n\n{spelled}/a.rs:\n{real}/b.rs:\n");
        let message = |real: &str, spelled: &str| format!("{{\"file\":\"{spelled}/a.rs\",\"other\":\"{real}/b.rs\"}}\n");
        let checkouts = [("/private/var/link", "/var/link"), ("/w/one", "/w/one"), ("/r", "/a/longer/link"), ("/x/a b", "/x/a b")];
        for from in checkouts {
            let (linked, saved_message) = (paths(from.0, from.1), message(from.0, from.1));
            let rule_text = rule(&from.0.replace(' ', "\\ "), from.1).replace(" /x/a b", " /x/a\\ b").replace("\n/x/a b", "\n/x/a\\ b");
            let saved = linked.depinfo_paths(&rule_text, false).unwrap();
            assert_eq!(saved.contains("$FORGE{WORKSPACE_REAL}"), from.0 != from.1);
            let saved_message = linked.to_template(&saved_message).unwrap();
            let to = paths("/w/two", "/w/two");
            assert_eq!(to.depinfo_paths(&saved, true).unwrap(), rule("/w/two", "/w/two"));
            assert_eq!(to.expand_template(&saved_message).unwrap(), message("/w/two", "/w/two"));
        }
        // What has no value here is not restored.
        let to = paths("/w/two", "/w/two");
        for marker in ["$FORGE{BUILD_OUT}", "$FORGE{NEW}"] {
            assert!(to.depinfo_paths(&format!("x: {marker}/a.rs\n"), true).is_none());
            assert!(to.depinfo_paths(&format!("{marker}\n"), true).is_none());
            assert!(to.expand_template(marker).is_none());
        }
        let alone = Paths { workspace: None, ..to };
        assert!(alone.depinfo_paths("x: $FORGE{WORKSPACE_REAL}/a.rs\n", true).is_none());
    }

    #[test]
    #[cfg(unix)]
    fn only_a_unit_that_does_not_know_its_checkout_is_shared() {
        let (mut a, mut b) = (Checkout::new("share-a"), Checkout::new("share-b"));
        b.f.ctx.store_root = a.f.ctx.store_root.clone();
        let store = Store::new(&a.f.ctx.store_root);
        let k1 = a.key_in(&a.cmd, &a.root);
        let found = |c: &Checkout| store.manifests(&k1).find(|(_, m)| inputs_match(m, &c.f.paths, false, false, |k| c.f.env.get(k).cloned(), &mut HashMap::new()));

        // The path in an output, by either name: not stored at all.
        assert_eq!(a.compile(&format!("<{}>", a.root.display()), ""), "output embeds the workspace path");
        assert_eq!(store.manifests(&k1).count(), 0);
        let mut named = Checkout::new("share-link");
        let link = named.f.dir.join("link");
        std::os::unix::fs::symlink(&named.root, &link).unwrap();
        named.f.paths.workspace.as_mut().unwrap().spelled = link.to_str().unwrap().into();
        assert_eq!(named.compile(&format!("<{}/src>", link.display()), ""), "output embeds the workspace path");

        // When the output embeds the canonical real path through a symlinked
        // checkout, even an expected `CARGO_MANIFEST_DIR` read must stay hard
        // (uncacheable), while embedding only the spelled path is checkout-scoped.
        let link_read = format!("'# env-dep:CARGO_MANIFEST_DIR={}'", link.join("crates/foo").display());
        let named_rlib = Path::new(&named.f.paths.out_dir).join("libfoo-abc.rlib");
        let _ = fs::remove_file(&named_rlib);
        assert_eq!(named.compile(&format!("<{}/src>", named.root.display()), &link_read), "output embeds the workspace path");
        let _ = fs::remove_file(&named_rlib);
        assert_eq!(named.compile(&format!("<{}/src>", link.display()), &link_read), "stored for this checkout only");

        // The variable read, though the output does not show it.
        let read = format!("'# env-dep:CARGO_MANIFEST_DIR={}'", a.root.join("crates/foo").display());
        assert_eq!(a.compile("code", &read), "stored for this checkout only");
        assert!(found(&a).is_some() && found(&b).is_none());
        for (path, _) in store.manifests(&k1).collect::<Vec<_>>() {
            fs::remove_file(path).unwrap();
        }

        // An unrelated manifest-reading proc-macro sitting in `-L dependency=`
        // (with no `--extern` referencing it) must NOT poison this unit.
        let mac = Path::new(&a.f.paths.out_dir).join("libmac-1.dylib");
        fs::write(&mac, "reads CARGO_MANIFEST_DIR").unwrap();
        let with_unrelated_dep_dir = format!("{} -L dependency={}", a.cmd, a.f.paths.out_dir);
        assert!(!parse_invocation(&with_unrelated_dep_dir).unwrap().loads_manifest_reader());

        // A proc-macro directly in `--extern` that looks for the package:
        // rustc says nothing of what it read, so the unit stays checkout-only.
        let with_macro = format!("{} --extern mac={} -L dependency={}", a.cmd, mac.display(), a.f.paths.out_dir);
        let alone = std::mem::replace(&mut a.cmd, with_macro);
        let k1_mac = a.key_in(&a.cmd, &a.root);
        assert_eq!(a.compile("code", ""), "stored for this checkout only");
        assert!(store.manifests(&k1_mac).next().is_some());
        for (path, _) in store.manifests(&k1_mac).collect::<Vec<_>>() {
            fs::remove_file(path).unwrap();
        }
        fs::write(&mac, "reads nothing of the package").unwrap();
        assert!(!parse_invocation(&a.cmd).unwrap().loads_manifest_reader());
        a.cmd = alone;

        // Nothing of the kind: shared, and dep-info is the other checkout's.
        assert_eq!(a.compile("code", "'# env-dep:CARGO_PKG_FORGE_UNSET'"), "stored");
        let (path, m) = found(&b).expect("a hit in the other checkout");
        let inv = parse_invocation(&b.cmd).unwrap();
        let unit = Unit { llvm_only_marker: None, uses_forge: false, inline_retry: false, ctx: &b.f.ctx, inv: &inv, paths: &b.f.paths, store: &store, k1: k1.clone(), complete: true, build_script: None, sdkroot: None, clippy: false, incr: IncrementalPlan::default(), key_parts: None };
        assert!(unit.restore(&unit.k1, &path, &m).unwrap());
        let dep = fs::read_to_string(Path::new(&b.f.paths.out_dir).join("foo-abc.d")).unwrap();
        assert!(dep.contains(&format!("\n{}:\n", b.root.join("crates/foo/src/lib.rs").display())), "{dep}");
        assert!(!dep.contains(a.root.to_str().unwrap()), "{dep}");
        // Another source is another unit.
        fs::write(b.root.join("crates/foo/src/lib.rs"), "pub fn bar() {}\n").unwrap();
        assert!(found(&b).is_none() && found(&a).is_some());
    }

    #[test]
    fn workspace_leak_classification_rejects_canonical_path_through_symlink() {
        let same = Workspace { real: "/work/repo".into(), spelled: "/work/repo".into(), manifest_dir: "/work/repo/crates/a".into() };
        assert_eq!(same.classify_leak(b"no path here"), None);
        assert_eq!(same.classify_leak(b"at /work/repo/crates/a"), Some(WorkspaceLeak::Checkout));

        let linked = Workspace {
            real: "/private/var/repo".into(),
            spelled: "/var/repo".into(),
            manifest_dir: "/var/repo/crates/a".into(),
        };
        assert_eq!(linked.classify_leak(b"clean output"), None);
        assert_eq!(linked.classify_leak(b"spelled /var/repo/crates/a"), Some(WorkspaceLeak::Checkout));
        assert_eq!(linked.classify_leak(b"canonical /private/var/repo/crates/a"), Some(WorkspaceLeak::Hard));
        assert_eq!(
            linked.classify_leak(b"both /var/repo and /private/var/repo"),
            Some(WorkspaceLeak::Hard)
        );
    }

    #[test]
    fn system_lib_dir_predicate_matches_standard_unix_dirs_only() {
        for ok in [
            "/usr/lib",
            "/usr/lib64",
            "/lib",
            "/lib64",
            "/usr/lib/x86_64-linux-gnu",
            "/usr/lib/aarch64-linux-gnu",
            "/lib/x86_64-linux-musl",
        ] {
            assert!(is_system_lib_path(Path::new(ok)), "{ok}");
        }
        for bad in [
            "usr/lib",
            "/usr/local/lib",
            "/opt/homebrew/lib",
            "/usr/lib/x86_64-linux-gnu/subdir",
            "/usr/lib/pkgconfig",
            "/tmp/lib",
        ] {
            assert!(!is_system_lib_path(Path::new(bad)), "{bad}");
        }
        #[cfg(unix)]
        {
            assert!(is_system_lib_dir(Path::new("/usr/lib")));
            assert!(!is_system_lib_dir(Path::new("relative/usr/lib")));
            assert!(!is_system_lib_dir(Path::new("/tmp")));
        }
    }

    #[test]
    fn system_lib_dir_key_handles_static_dylib_fallback_verbatim_and_linker_scripts() {
        let dir = store::test_dir("sys-lib-dir-key");
        let canon = fs::canonicalize(&dir).unwrap();
        let out = if cfg!(windows) { "C:/t/deps" } else { "/t/deps" };
        let key_for = |target: &str, flags: &str| {
            let cmd = format!(
                "--crate-name foo --edition=2021 src/lib.rs --crate-type bin --emit=dep-info,link \
                 -C opt-level=3 -C metadata=abc -C extra-filename=-abc --out-dir {out} --target {target} {flags}"
            );
            let inv = parse_invocation(&cmd).unwrap();
            system_lib_dir_key_in(&canon, &inv)
        };

        // Any `+verbatim` modifier must bail out so we never mis-key verbatim archives as absent.
        for verbatim in [
            "-l static:+verbatim=libfoo.a",
            "-l dylib:+verbatim=foo.so",
            "-l static:+whole-archive,+verbatim=libfoo.a",
        ] {
            assert!(key_for("x86_64-unknown-linux-gnu", verbatim).is_none(), "{verbatim}");
        }
        // `-verbatim` is explicitly not `+verbatim`.
        assert!(key_for("x86_64-unknown-linux-gnu", "-l static:-verbatim=missing").is_some());

        // Normal static `.a`: hashed by content; absent vs present differs; thin archives bail out.
        let absent_key = key_for("x86_64-unknown-linux-gnu", "-l static=alpha").expect("absent static archive");
        let alpha_a = canon.join("libalpha.a");
        fs::write(&alpha_a, b"!<arch>\nfirst").unwrap();
        let present_key1 = key_for("x86_64-unknown-linux-gnu", "-l static=alpha").expect("present static archive");
        assert_ne!(absent_key, present_key1);
        fs::write(&alpha_a, b"!<arch>\nsecond").unwrap();
        let present_key2 = key_for("x86_64-unknown-linux-gnu", "-l static=alpha").expect("updated static archive");
        assert_ne!(present_key1, present_key2);
        fs::write(&alpha_a, b"!<thin>\nfoo.o").unwrap();
        assert!(key_for("x86_64-unknown-linux-gnu", "-l static=alpha").is_none(), "thin archive must bail out");
        fs::remove_file(&alpha_a).unwrap();

        // Normal ELF `.so` (direct and via symlink) is accepted; GNU ld linker script `.so` is rejected.
        let dylib_absent = key_for("x86_64-unknown-linux-gnu", "-l beta").expect("absent dylib");
        let beta_so = canon.join("libbeta.so");
        fs::write(&beta_so, b"/* GNU ld script */\nGROUP ( /lib/x86_64-linux-gnu/libc.so.6 )\n").unwrap();
        assert!(key_for("x86_64-unknown-linux-gnu", "-l beta").is_none(), "linker script .so must bail out");
        let beta_so_1 = canon.join("libbeta.so.1");
        fs::write(&beta_so_1, b"\x7fELF\x02\x01\x01\x00").unwrap();
        fs::remove_file(&beta_so).unwrap();
        #[cfg(unix)]
        std::os::unix::fs::symlink(&beta_so_1, &beta_so).unwrap();
        #[cfg(not(unix))]
        fs::write(&beta_so, b"\x7fELF\x02\x01\x01\x00").unwrap();
        let dylib_elf = key_for("x86_64-unknown-linux-gnu", "-l beta").expect("ELF .so");
        assert_ne!(dylib_absent, dylib_elf);
        fs::remove_file(&beta_so).unwrap();
        fs::remove_file(&beta_so_1).unwrap();

        // Dylib `-l gamma` with no `.so` falls back to hashing `libgamma.a` (like GNU ld).
        let fallback_absent = key_for("x86_64-unknown-linux-gnu", "-l gamma").expect("no .so or .a");
        let gamma_a = canon.join("libgamma.a");
        fs::write(&gamma_a, b"!<arch>\nv1").unwrap();
        let fallback_k1 = key_for("x86_64-unknown-linux-gnu", "-l gamma").expect("fallback to libgamma.a");
        assert_ne!(fallback_absent, fallback_k1);
        fs::write(&gamma_a, b"!<arch>\nv2").unwrap();
        let fallback_k2 = key_for("x86_64-unknown-linux-gnu", "-l gamma").expect("updated fallback .a");
        assert_ne!(fallback_k1, fallback_k2);
        fs::write(&gamma_a, b"INPUT(-lother)\n").unwrap();
        assert!(key_for("x86_64-unknown-linux-gnu", "-l gamma").is_none(), "non-archive fallback .a must bail out");
        fs::remove_file(&gamma_a).unwrap();

        // Apple target uses `.dylib` with Mach-O magic and falls back to `.a`.
        let delta_dylib = canon.join("libdelta.dylib");
        fs::write(&delta_dylib, b"not a macho").unwrap();
        assert!(key_for("aarch64-apple-darwin", "-l delta").is_none(), "non-Mach-O .dylib must bail out");
        fs::write(&delta_dylib, b"\xcf\xfa\xed\xfe\x00\x00\x00\x00").unwrap();
        let mac_dylib_key = key_for("aarch64-apple-darwin", "-l delta").expect("Mach-O .dylib");
        fs::remove_file(&delta_dylib).unwrap();
        let delta_a = canon.join("libdelta.a");
        fs::write(&delta_a, b"!<arch>\nmac-fallback").unwrap();
        let mac_fallback_key = key_for("aarch64-apple-darwin", "-l delta").expect("macOS .a fallback");
        assert_ne!(mac_dylib_key, mac_fallback_key);

        // Library rename `-l orig:renamed` hashes `librenamed.a`.
        assert!(key_for("x86_64-unknown-linux-gnu", "-l static=orig:delta").is_some());
        fs::write(&delta_a, b"!<thin>\n").unwrap();
        assert!(key_for("x86_64-unknown-linux-gnu", "-l static=orig:delta").is_none(), "rename must resolve libdelta.a");

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn source_links_static_native_detects_attributes_and_skips_unrelated_calls() {
        for yes in [
            r#"#[link(name = "foo", kind = "static")]"#,
            r#"#[link (name = "foo", kind = "static")]"#,
            "#[link\n\t(name = \"foo\", kind = \"static\")]",
            r#"#[cfg_attr(target_os = "linux", link(name = "foo", kind = "static"))]"#,
            r#"#[link(name = "foo", kind = "raw-dylib")]"#,
            r#"#[link(name = "libfoo.a", modifiers = "+verbatim")]"#,
        ] {
            assert!(source_links_static_native(yes.as_bytes()), "{yes}");
        }
        for no in [
            r#"#[link(name = "z")]"#,
            r#"std::fs::hard_link(src, static_dst);"#,
            r#"std::os::unix::fs::symlink(src, static_dst);"#,
            r#"unsafe { libc::unlink(static_path) };"#,
            r#"fn link_static_libs(x: &'static str) {}"#,
        ] {
            assert!(!source_links_static_native(no.as_bytes()), "{no}");
        }
    }

    #[test]
    fn a_cold_build_drops_only_cargo_s_incremental_flag() {
        let cargo_s = "--crate-name a -C opt-level=0 -C incremental=/t/debug/incremental -C debuginfo=2 src/lib.rs";
        let without = Some(args("--crate-name a -C opt-level=0 -C debuginfo=2 src/lib.rs"));
        for out in ["/t/debug/deps", "/t/debug/build/a/0123/out", "/t/debug/examples"] {
            assert_eq!(without_cargo_incremental(&args(cargo_s), Path::new(out)), without);
        }
        for user_s in ["-Cincremental=/x", "--codegen=incremental=/x", "-C incremental=/x", "--codegen incremental=/x", "-Cincremental=/t/debug/incremental", "-C incremental=/t/debug/incremental", "-C incremental=/x/incremental"] {
            // With cargo's own flag, and (a release profile) without.
            for given in [format!("{cargo_s} {user_s}"), format!("--crate-name a -C opt-level=3 {user_s} src/lib.rs")] {
                let kept = without_cargo_incremental(&args(&given), Path::new("/t/debug/deps"));
                // One flag that is cargo's to the letter: see asks_for_incremental.
                let same = user_s == "-C incremental=/t/debug/incremental" && !given.starts_with(cargo_s);
                assert_eq!(kept.is_some(), same, "{given}");
            }
        }
        for name in ["RUSTFLAGS", "CARGO_ENCODED_RUSTFLAGS", "CARGO_BUILD_RUSTFLAGS", "CARGO_TARGET_AARCH64_APPLE_DARWIN_RUSTFLAGS"] {
            assert!(asks_for_incremental(name, "-C\x1fincremental=/x") && !asks_for_incremental(name, "-Copt-level=1"));
        }
        assert!(!asks_for_incremental("RUSTDOC", "incremental=/x"));
    }

    #[test]
    fn cold_builds_strip_incremental_unless_link_blocked() {
        // `parse` takes only an absolute output directory.
        let t = if cfg!(windows) { "C:/t" } else { "/t" };
        let base = format!("--emit=dep-info,link --out-dir {t}/debug/deps -C incremental={t}/debug/incremental");
        let strips = |extra: &str, lib: Option<&str>| {
            let cmd = format!("{extra} {base} src/lib.rs");
            parse_invocation(&cmd).unwrap().strip_cold_incremental(lib.map(OsStr::new))
        };
        // Storable libraries, proc-macros, test harnesses, build scripts, and binaries populate the store.
        assert!(strips("--crate-name mylib --crate-type lib", None));
        assert!(strips("--crate-name mylib --crate-type rlib", None));
        assert!(strips("--crate-name mymacro --crate-type proc-macro", None));
        assert!(strips("--crate-name mylib --test", None));
        assert!(strips("--crate-name mybin --crate-type bin --test", None));
        assert!(strips("--crate-name build_script_build --crate-type bin", None));
        assert!(strips("--crate-name myapp --crate-type bin", None));
        assert!(strips("--crate-name myapp", None));
        // Targets already blocked from caching (MSVC link with LIB) keep incremental.
        assert!(!strips("--crate-name mylib --test --target x86_64-pc-windows-msvc", Some("C:\\sdk")));
        assert!(!strips("--crate-name myapp --crate-type bin --target x86_64-pc-windows-msvc", Some("C:\\sdk")));
        // Non-link MSVC libs are not blocked by LIB and still strip cold incremental.
        assert!(strips("--crate-name mylib --crate-type rlib --target x86_64-pc-windows-msvc", Some("C:\\sdk")));
        // Units with flags that block workspace relocation are checkout-only and keep incremental.
        for blocker in [
            "--remap-path-prefix=/a=/b",
            "--remap-path-scope=macro",
            "-C instrument-coverage",
            "-Cinstrument_coverage",
            "-Z remap-cwd-prefix=.",
        ] {
            assert!(!strips(&format!("--crate-name mylib --crate-type lib {blocker}"), None), "{blocker}");
        }
    }

    #[test]
    fn cold_builds_keep_incremental_for_manifest_reading_proc_macros() {
        let f = Fixture::new("cold-incr-manifest-reader");
        let deps = Path::new(&f.paths.out_dir);
        let reader_mac = deps.join("libsqlx_macros-1.so");
        let plain_mac = deps.join("libserde_derive-1.so");
        let clean_lib = deps.join("libserde-1.rmeta");
        let dirty_lib = deps.join("libsqlx-1.rmeta");
        let unknown_lib = deps.join("libext-1.rmeta");
        fs::write(&reader_mac, b"reads CARGO_MANIFEST_DIR at macro expansion").unwrap();
        fs::write(&plain_mac, b"pure syntax transform macro").unwrap();
        fs::write(&clean_lib, b"clean lib metadata").unwrap();
        fs::write(&dirty_lib, b"sqlx lib metadata").unwrap();
        fs::write(&unknown_lib, b"built outside forge").unwrap();
        write_manifest_reader_with_stamp(&plain_mac, false, &hash::hex_of(b"pure syntax transform macro"), None, None);
        write_manifest_reader_with_stamp(&clean_lib, false, &hash::hex_of(b"clean lib metadata"), None, None);
        write_manifest_reader_with_stamp(&dirty_lib, true, &hash::hex_of(b"sqlx lib metadata"), None, None);

        let base = format!(
            "--crate-name app --crate-type bin --emit=dep-info,link --out-dir {} -C incremental={}/release/incremental src/main.rs",
            f.paths.out_dir, f.paths.target_dir
        );
        // Plain shareable unit without manifest-reading proc-macros strips cold incremental.
        let with_plain = format!("{base} --extern serde_derive={} -L dependency={}", plain_mac.display(), deps.display());
        assert!(parse_invocation(&with_plain).unwrap().strip_cold_incremental(None));
        // Unrelated manifest-reading dylib in `-L dependency=` does NOT poison
        // a unit with no `--extern` or only known-clean library `--extern`s.
        let with_dep_dir_only = format!("{base} -L dependency={}", deps.display());
        assert!(parse_invocation(&with_dep_dir_only).unwrap().strip_cold_incremental(None));
        let with_clean_lib = format!("{base} --extern serde={} -L dependency={}", clean_lib.display(), deps.display());
        assert!(parse_invocation(&with_clean_lib).unwrap().strip_cold_incremental(None));
        // Direct `--extern` manifest-reading proc-macro keeps `-C incremental`.
        let with_reader = format!("{base} --extern sqlx_macros={}", reader_mac.display());
        assert!(!parse_invocation(&with_reader).unwrap().strip_cold_incremental(None));
        // Transitive manifest-reading proc-macro via library sidecar keeps `-C incremental`.
        let with_dirty_lib = format!("{base} --extern sqlx={} -L dependency={}", dirty_lib.display(), deps.display());
        assert!(!parse_invocation(&with_dirty_lib).unwrap().strip_cold_incremental(None));
        // Unknown library (no Forge sidecar) with manifest-reading dylib in `-L dependency=`
        // conservatively keeps `-C incremental`.
        let with_unknown_lib = format!("{base} --extern ext={} -L dependency={}", unknown_lib.display(), deps.display());
        assert!(!parse_invocation(&with_unknown_lib).unwrap().strip_cold_incremental(None));
        // Removing the manifest-reading dylib restores stripping for unknown-library units.
        fs::remove_file(&reader_mac).unwrap();
        assert!(parse_invocation(&with_unknown_lib).unwrap().strip_cold_incremental(None));
    }

    #[test]
    fn loads_manifest_reader_scopes_to_dependency_graph() {
        let f = Fixture::new("scoped-manifest-reader");
        let deps = Path::new(&f.paths.out_dir);
        let reader_mac = deps.join("libsqlx_macros-123.so");
        let plain_mac = deps.join("libserde_derive-123.so");
        let unknown_dylib = deps.join("libuntracked_dylib-123.so");
        let reexporter_dylib = deps.join("libreexport_dylib-123.so");
        let clean_lib = deps.join("libclean-1.rlib");
        let reexporter_lib = deps.join("libsqlx-1.rlib");
        fs::write(&reader_mac, b"uses CARGO_MANIFEST_DIR").unwrap();
        fs::write(&plain_mac, b"plain proc macro").unwrap();
        fs::write(&unknown_dylib, b"plain rust dylib built outside forge").unwrap();
        fs::write(&reexporter_dylib, b"rust dylib re-exporting proc macro without direct ref").unwrap();
        fs::write(&clean_lib, b"clean bytes").unwrap();
        fs::write(&reexporter_lib, b"sqlx bytes").unwrap();
        write_manifest_reader_with_stamp(&plain_mac, false, &hash::hex_of(b"plain proc macro"), None, None);
        write_manifest_reader_with_stamp(
            &reexporter_dylib,
            true,
            &hash::hex_of(b"rust dylib re-exporting proc macro without direct ref"),
            None,
            None,
        );
        write_manifest_reader_with_stamp(&clean_lib, false, &hash::hex_of(b"clean bytes"), None, None);
        write_manifest_reader_with_stamp(&reexporter_lib, true, &hash::hex_of(b"sqlx bytes"), None, None);

        let base = format!("--crate-name leaf --crate-type lib --emit=dep-info,link --out-dir {} src/lib.rs", f.paths.out_dir);

        // Negative: unrelated manifest reader in `-L dependency=` does not poison
        // when all `--extern`s (libraries and dylibs) have verified clean sidecars.
        let clean_cmd = format!("{base} --extern clean={} --extern serde_derive={} -L dependency={}", clean_lib.display(), plain_mac.display(), deps.display());
        assert!(!parse_invocation(&clean_cmd).unwrap().loads_manifest_reader());

        // Negative: bare `--extern serde_derive` resolves only to the verified-clean dylib.
        let bare_clean = format!("{base} --extern serde_derive -L dependency={}", deps.display());
        assert!(!parse_invocation(&bare_clean).unwrap().loads_manifest_reader());

        // Positive: bare `--extern sqlx_macros` resolves to the manifest-reading dylib.
        let bare_reader = format!("{base} --extern sqlx_macros -L dependency={}", deps.display());
        assert!(parse_invocation(&bare_reader).unwrap().loads_manifest_reader());

        // Positive: Rust `crate-type = ["dylib"]` crate re-exporting a manifest-reading
        // proc-macro has `.manifest-reader = 1` even though its own bytes lack CARGO_MANIFEST_.
        let reexport_dylib_cmd = format!("{base} --extern reexport_dylib={} -L dependency={}", reexporter_dylib.display(), deps.display());
        assert!(parse_invocation(&reexport_dylib_cmd).unwrap().loads_manifest_reader());
        // Even without `-L dependency=`, the dylib's verified `2\t1` sidecar propagates.
        let reexport_dylib_no_depdir = format!("{base} --extern reexport_dylib={}", reexporter_dylib.display());
        assert!(parse_invocation(&reexport_dylib_no_depdir).unwrap().loads_manifest_reader());

        // Positive: unknown dylib (no Forge sidecar) conservatively falls back to `-L dependency=` scan.
        let unknown_dylib_cmd = format!("{base} --extern untracked_dylib={} -L dependency={}", unknown_dylib.display(), deps.display());
        assert!(parse_invocation(&unknown_dylib_cmd).unwrap().loads_manifest_reader());

        // Positive: transitive library with `.manifest-reader = 1`.
        let transitive_cmd = format!("{base} --extern sqlx={} -L dependency={}", reexporter_lib.display(), deps.display());
        assert!(parse_invocation(&transitive_cmd).unwrap().loads_manifest_reader());

        // Positive: stale sidecar (library modified after recording `0`) falls back conservatively.
        fs::write(&clean_lib, b"modified clean bytes").unwrap();
        assert!(parse_invocation(&clean_cmd).unwrap().loads_manifest_reader());

        // Positive: `-L all=` search dir can load direct `extern crate` without `--extern`.
        let search_all = format!("{base} -L {}", deps.display());
        assert!(parse_invocation(&search_all).unwrap().loads_manifest_reader());
    }

    #[cfg(unix)]
    #[test]
    fn pre_unlink_allows_rustc_rewrite_of_readonly_and_hardlinked_outputs() {
        use std::os::unix::fs::{MetadataExt, PermissionsExt};

        let a = Checkout::new("pre-unlink");
        let out_dir = Path::new(&a.f.paths.out_dir);
        let store_blob = a.f.dir.join("blob.rlib");
        fs::write(&store_blob, b"original blob bytes").unwrap();
        fs::set_permissions(&store_blob, fs::Permissions::from_mode(0o444)).unwrap();

        // Hardlink the unit's own output (`libfoo-abc.rlib`) and an unrelated
        // crate's output (`libother-xyz.rlib`) from the read-only blob.
        let own_rlib = out_dir.join("libfoo-abc.rlib");
        let other_rlib = out_dir.join("libother-xyz.rlib");
        fs::hard_link(&store_blob, &own_rlib).unwrap();
        fs::hard_link(&store_blob, &other_rlib).unwrap();
        assert_eq!(fs::symlink_metadata(&own_rlib).unwrap().nlink(), 3);
        assert_eq!(fs::symlink_metadata(&own_rlib).unwrap().permissions().mode() & 0o777, 0o444);

        // Compiling `foo` proactively unlinks `libfoo-abc.rlib` before running
        // the compiler, so overwriting succeeds without EACCES and leaves the
        // store blob and unrelated crate's `.rlib` untouched.
        assert_eq!(a.compile("new compiled bytes", ""), "stored");
        assert_eq!(fs::read(&own_rlib).unwrap(), b"new compiled bytes");
        assert_eq!(fs::read(&store_blob).unwrap(), b"original blob bytes");
        assert_eq!(fs::read(&other_rlib).unwrap(), b"original blob bytes");
        assert_ne!(fs::symlink_metadata(&own_rlib).unwrap().ino(), fs::symlink_metadata(&store_blob).unwrap().ino());
        assert_eq!(fs::symlink_metadata(&store_blob).unwrap().nlink(), 2);
    }

    #[cfg(unix)]
    #[test]
    fn bypassed_explicit_output_flag_does_not_unlink_user_readonly_file() {
        use std::os::unix::fs::PermissionsExt;

        let dir = store::test_dir("no-unlink-explicit-o");
        let user_out = dir.join("user_readonly_output");
        fs::write(&user_out, b"precious user file").unwrap();
        fs::set_permissions(&user_out, fs::Permissions::from_mode(0o444)).unwrap();

        // Use `true` as a dummy compiler that exits 0 without touching `-o`;
        // `Invocation::parse` returns `None` for any `-o`, so `wrapper::run`
        // must pass through without deleting the caller's read-only `-o` file.
        let code = run(&[
            "true".into(),
            "--crate-name".into(),
            "demo".into(),
            "-o".into(),
            user_out.to_string_lossy().into_owned(),
            "src/lib.rs".into(),
        ]);
        assert_eq!(code, 0);
        assert!(user_out.exists(), "wrapper::run must not delete a user's read-only -o file");
        assert_eq!(fs::read(&user_out).unwrap(), b"precious user file");
        assert_eq!(fs::symlink_metadata(&user_out).unwrap().permissions().mode() & 0o777, 0o444);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn exec_hardlink_eligibility_matches_only_build_scripts_and_proc_macros() {
        let t = if cfg!(windows) { "C:/t" } else { "/t" };
        let eligible_with = |flags: &str, rel: &str, exec: bool, has_cargo_bin_name: bool| {
            let cmd = format!("{flags} --emit=dep-info,link --out-dir {t}/debug/deps src/lib.rs");
            let inv = parse_invocation(&cmd).unwrap();
            inv.is_exec_hardlink_eligible_output_with_bin_name(
                &Output {
                    rel: rel.into(),
                    sha: "0".repeat(64),
                    size: 128,
                    exec,
                },
                has_cargo_bin_name,
            )
        };
        let eligible = |flags: &str, rel: &str, exec: bool| eligible_with(flags, rel, exec, false);

        let bs_plain = "--crate-name build_script_build --crate-type bin";
        assert!(eligible(bs_plain, "build_script_build", true));
        assert!(!eligible(bs_plain, "build_script_build", false));
        assert!(!eligible(bs_plain, "build_script_build.pdb", true));
        assert!(!eligible(bs_plain, "build_script_build.dSYM/Contents/Resources/DWARF/build_script_build", true));

        let bs_hashed = "--crate-name build_script_custom --crate-type bin -C extra-filename=-a1b2c3";
        assert!(eligible(bs_hashed, "build_script_custom-a1b2c3", true));
        assert!(!eligible(bs_hashed, "build_script_custom", true));

        // User `[[bin]]` targets named `build_script_*` always have `CARGO_BIN_NAME`
        // set by Cargo and must never be treated as build scripts.
        let user_bs_bin = "--crate-name build_script_tool --crate-type bin -C extra-filename=-deadbeef";
        assert!(!eligible_with(user_bs_bin, "build_script_tool-deadbeef", true, true));
        assert!(!eligible_with(bs_plain, "build_script_build", true, true));

        let pm = "--crate-name my_macro --crate-type proc-macro -C extra-filename=-deadbeef";
        assert!(eligible(pm, "libmy_macro-deadbeef.so", true));
        assert!(eligible(pm, "libmy_macro-deadbeef.dylib", true));
        assert!(!eligible(pm, "libmy_macro-deadbeef.dylib", false));
        assert!(!eligible(pm, "libmy_macro-deadbeef.rlib", true));
        assert!(!eligible(pm, "sub/libmy_macro-deadbeef.so", true));

        // Final binaries, tests, cdylib, dylib, and regular libs must stay copied.
        assert!(!eligible("--crate-name rg --crate-type bin", "rg", true));
        assert!(!eligible("--crate-name build_script_build --crate-type bin --test", "build_script_build", true));
        assert!(!eligible("--crate-name native_ext --crate-type cdylib", "libnative_ext.so", true));
        assert!(!eligible("--crate-name native_ext --crate-type cdylib", "libnative_ext.dylib", true));
        assert!(!eligible("--crate-name dyn_lib --crate-type dylib", "libdyn_lib.so", true));
        assert!(!eligible("--crate-name dyn_lib --crate-type dylib", "libdyn_lib.dylib", true));
        assert!(!eligible("--crate-name corelib --crate-type lib", "libcorelib.rlib", false));
        assert!(!eligible("--crate-name corelib --crate-type lib", "libcorelib.so", true));

        // Internal fresh-profile session flag must never affect unit cache keys.
        assert!(!tracks_env("__FORGE_FRESH_PROFILE"));
    }

    #[test]
    fn final_links_are_what_no_crate_is_built_on() {
        let t = if cfg!(windows) { "C:/t" } else { "/t" };
        let final_link = |unit: &str, emit: &str| {
            parse_invocation(&format!("{unit} --emit={emit} --out-dir {t}/debug/deps src/lib.rs")).unwrap().links_final_artifact()
        };
        for unit in [
            "--crate-name myapp --crate-type bin",
            "--crate-name myapp",
            "--crate-name mylib --test",
            "--crate-name mymacro --crate-type proc-macro --test",
            "--crate-name myapp --crate-type bin --test",
            "--crate-name plugin --crate-type cdylib",
            "--crate-name archive --crate-type staticlib",
        ] {
            assert!(final_link(unit, "dep-info,link"), "{unit}");
            // `cargo check --tests`: metadata only, nothing linked.
            assert!(!final_link(unit, "dep-info,metadata"), "{unit}");
        }
        for unit in [
            "--crate-name mylib --crate-type lib",
            "--crate-name mylib --crate-type rlib",
            "--crate-name mymacro --crate-type proc-macro",
            "--crate-name shared --crate-type dylib",
            "--crate-name both --crate-type cdylib --crate-type rlib",
            "--crate-name build_script_build --crate-type bin",
        ] {
            assert!(!final_link(unit, "dep-info,metadata,link"), "{unit}");
        }
    }

    #[test]
    fn link_steps_need_complete_dependency_ids() {
        let f = Fixture::new("link");
        let bin = f.cmdline().replace("--crate-type lib", "--crate-type bin");
        let inv = parse_invocation(&bin).unwrap();
        assert!(inv.is_link());
        let complete = |f: &Fixture| level1_key(&f.ctx, &inv, "/p", &f.paths, &f.env, &[], true).1;
        assert!(!complete(&f), "a dependency built outside forge has no id");
        let dep = Path::new(&f.paths.out_dir).join("libdep-1.rmeta");
        let sha = file_sha(&dep).unwrap();
        write_id(&dep, "id", &sha, false);
        assert!(!complete(&f), "incompleteness propagates");
        write_id(&dep, "id", &sha, true);
        assert!(complete(&f));
    }

    #[test]
    fn depinfo_lists_sources_and_env() {
        let text = "/t/out/libfoo.rmeta: src/lib.rs src/a\\ b.rs /t/build/out/gen.rs\n\n/t/out/foo.d: src/lib.rs src/a\\ b.rs\n\n\
                    src/lib.rs:\nsrc/a\\ b.rs:\n/t/build/out/gen.rs:\n\n# env-dep:CARGO_PKG_NAME=foo\n# env-dep:OUT_DIR=/t/build/out\n# env-dep:MISSING\n";
        let (files, env) = parse_depinfo(text);
        let (_, escaped) = parse_depinfo(r"# env-dep:LITERAL=C:\\new\\repo
# env-dep:BREAKS=one\ntwo\rend
");
        assert_eq!(escaped, [
            ("LITERAL".into(), Some(r"C:\new\repo".into())),
            ("BREAKS".into(), Some("one\ntwo\rend".into())),
        ]);
        assert_eq!(files, ["src/lib.rs", "src/a b.rs", "/t/build/out/gen.rs"]);
        assert!(matches!(files[0], Cow::Borrowed(_)));
        assert!(matches!(files[1], Cow::Owned(_)));
        assert_eq!(
            env,
            [("CARGO_PKG_NAME".to_string(), Some("foo".to_string())), ("OUT_DIR".to_string(), Some("/t/build/out".to_string())), ("MISSING".to_string(), None)]
        );
    }

    #[test]
    fn templates_relocate_paths() {
        let p = Paths {
            target_dir: "/a/target".into(),
            out_dir: "/a/target/release/deps".into(),
            build_out: Some(("/a/target/release/build/x/out".into(), "/forge-out-dir/x".into())),
            workspace: None,
            unmap_workspace: None,
        };
        let q = Paths {
            target_dir: "/b/t".into(),
            out_dir: "/b/t/release/deps".into(),
            build_out: Some(("/b/t/release/build/x/out".into(), "/forge-out-dir/x".into())),
            workspace: None,
            unmap_workspace: None,
        };
        let text = "/a/target/release/deps/libx.rmeta: /reg/x/lib.rs /a/target/release/build/x/out/gen.rs\n";
        let t = p.to_template(text).unwrap();
        assert!(!t.contains("/a/"));
        assert_eq!(p.expand_template(&t).unwrap(), text);
        assert_eq!(q.expand_template(&t).unwrap(), "/b/t/release/deps/libx.rmeta: /reg/x/lib.rs /b/t/release/build/x/out/gen.rs\n");
        assert_eq!(p.norm_input("/a/target/release/build/x/out/gen.rs"), "$OUT_DIR/gen.rs");
        assert_eq!(p.norm_input("/forge-out-dir/x/gen.rs"), "$OUT_DIR/gen.rs");
        assert_eq!(q.resolve_input("$OUT_DIR/gen.rs").unwrap().as_ref(), Path::new("/b/t/release/build/x/out/gen.rs"));
        assert!(p.to_template("already has $FORGE{OUT} in it").is_none());
        assert!(matches!(p.to_template("announcement").unwrap(), Cow::Borrowed(_)));
        assert!(matches!(p.resolve_input("src/lib.rs").unwrap(), Cow::Borrowed(_)));
    }

    #[test]
    fn depinfo_relocates_between_plain_and_space_containing_targets() {
        let paths = |root: &str| Paths { target_dir: root.into(), out_dir: format!("{root}/deps"), build_out: None, workspace: None, unmap_workspace: None };
        let rule = |root: &str| {
            let src = format!("{}/gen.rs", root.replace(' ', r"\ "));
            format!("{root}/deps/lib.rmeta: {src} src/a\\ b.rs\n\n{src}:\n# env-dep:OUT_DIR={root}\n")
        };
        for from in ["/target", "/first worktree/target"] {
            let rule_text = rule(from);
            let saved = paths(from).depinfo_paths(&rule_text, false).unwrap();
            for to in ["/other", "/another target"] {
                assert_eq!(paths(to).depinfo_paths(&saved, true).unwrap(), rule(to));
            }
        }
    }

    #[test]
    #[cfg(not(windows))]
    fn cross_msvc_linker_default_respects_explicit_codegen_options() {
        let f = Fixture::new("msvc-linker");
        let lib = f.cmdline() + " --target=x86_64-pc-windows-msvc";
        let bin = lib.replace("--crate-type lib", "--crate-type bin");
        let step = |cmdline: &str| {
            let args = args(cmdline);
            let inv = Invocation::parse(args.iter().map(String::as_str)).unwrap();
            let mut extra = Vec::new();
            assert_eq!(link_step(&f.ctx, &inv, &args, &mut extra), None);
            extra
        };
        assert!(step(&lib).is_empty());
        assert_eq!(step(&bin), ["-Clinker=rust-lld"]);
        for option in [
            "-Clinker=lld-link", "-C linker=lld-link", "--codegen=linker=lld-link", "--codegen linker=lld-link",
            "-Clinker-flavor=msvc", "-C linker-flavor=msvc", "--codegen=linker-flavor=msvc", "--codegen linker-flavor=msvc",
        ] {
            assert!(step(&format!("{bin} {option}")).is_empty(), "{option}");
        }
    }

    #[test]
    #[cfg(windows)]
    fn msvc_host_links_write_no_pdb_and_reproducible_stamps() {
        let f = Fixture::new("msvc-host-link");
        let step = |cmdline: &str| {
            let args = args(cmdline);
            let inv = Invocation::parse(args.iter().map(String::as_str)).unwrap();
            let mut extra = Vec::new();
            assert_eq!(link_step(&f.ctx, &inv, &args, &mut extra), None);
            extra.join(" ")
        };
        let lib = f.cmdline();
        let proc_macro = lib.replace("--crate-type lib", "--crate-type proc-macro") + " -C strip=debuginfo";
        let script = lib.replace("--crate-type lib", "--crate-type bin").replace("--crate-name foo", "--crate-name build_script_build")
            + " -C strip=debuginfo";
        let flags = "-Clink-arg=/DEBUG:NONE -Clink-arg=/Brepro";
        if !HOST_TARGET.ends_with("-windows-msvc") {
            assert_eq!(step(&proc_macro), "");
            return;
        }
        assert_eq!(step(&proc_macro), flags);
        assert_eq!(step(&script), flags);
        for linker in ["-C linker=rust-lld.exe", "-Clinker=C:/VS/bin/link.exe", "-C linker=lld-link", "-C linker-flavor=msvc"] {
            assert_eq!(step(&format!("{script} {linker}")), flags, "{linker}");
        }
        // Debug info asked for, a library, an executable that ships, another linker.
        assert_eq!(step(&script.replace(" -C strip=debuginfo", " -C debuginfo=2")), "");
        assert_eq!(step(&lib), "");
        assert_eq!(step(&script.replace("build_script_build", "app")), "");
        for linker in ["-C linker=x86_64-w64-mingw32-gcc", "-C linker-flavor=gnu-lld", "-Clinker=C:/tools/my-linker.exe"] {
            assert_eq!(step(&format!("{script} {linker}")), "", "{linker}");
        }
        assert_eq!(step(&format!("{script} --target x86_64-pc-windows-gnu")), "");
    }

    #[test]
    fn msvc_objects_are_named_from_a_fixed_directory() {
        let f = Fixture::new("msvc-objname");
        let remap = |cmdline: &str, remap: bool| msvc_object_dir_remap(&parse_invocation(cmdline).unwrap(), remap);
        let msvc = f.cmdline() + " --target x86_64-pc-windows-msvc";
        let out_dir = format!("{}/release/deps", f.paths.target_dir);
        assert_eq!(remap(&msvc, true), Some(format!("--remap-path-prefix={out_dir}=/forge-objects")));
        // Output directories with spaces still remap CodeView S_OBJNAME.
        let spaced = f.dir.join("with space").join("release").join("deps");
        let spaced_str = spaced.to_str().unwrap();
        let spaced_inv = Invocation::parse([
            "--crate-name", "foo", "src/lib.rs", "--crate-type", "lib", "--emit=dep-info,link",
            "--out-dir", spaced_str, "--target", "x86_64-pc-windows-msvc",
        ]).unwrap();
        assert_eq!(
            msvc_object_dir_remap(&spaced_inv, true),
            Some(format!("--remap-path-prefix={spaced_str}=/forge-objects"))
        );
        // Real paths asked for, or another target.
        assert_eq!(remap(&msvc, false), None);
        assert_eq!(remap(&(f.cmdline() + " --target x86_64-unknown-linux-gnu"), true), None);
        assert_eq!(remap(&(f.cmdline() + " --target x86_64-pc-windows-gnu"), true), None);
    }

    #[test]
    #[cfg(target_os = "macos")]
    fn link_steps_use_what_the_front_end_found() {
        let mut f = Fixture::new("linkstep");
        let session = f.dir.join("session");
        fs::File::create_new(&session).unwrap();
        f.ctx.session = Some(session.clone());
        let step = |f: &Fixture, cmdline: &str| {
            let a = args(cmdline);
            let mut extra = Vec::new();
            let sdk = link_step(&f.ctx, &Invocation::parse(a.iter().map(String::as_str)).unwrap(), &a, &mut extra);
            (extra.join(" "), sdk)
        };
        let lib = f.cmdline();
        let bin = lib.replace("--crate-type lib", "--crate-type bin") + " -C strip=debuginfo";
        let script = bin.replace("--crate-name foo", "--crate-name build_script_build");
        let mac = lib.replace("--crate-type lib", "--crate-type proc-macro") + " -C strip=debuginfo";
        // Before the front-end has its answers, only what needs none.
        assert_eq!(step(&f, &bin), (String::new(), None));
        assert_eq!(step(&f, &script), ("-Cstrip=none -Clink-arg=-Wl,-S".to_string(), None));
        fs::write(link_tools_file(&session), "/tools/cc\n/sdks/MacOSX.sdk\n").unwrap();
        let sdk = std::env::var_os("SDKROOT").is_none().then(|| "/sdks/MacOSX.sdk".to_string());
        // A library does not link; an executable keeps its `strip`.
        assert_eq!(step(&f, &lib), (String::new(), None));
        assert_eq!(step(&f, &bin), ("-Clinker=/tools/cc".to_string(), sdk.clone()));
        assert_eq!(step(&f, &script), ("-Cstrip=none -Clink-arg=-Wl,-S -Clinker=/tools/cc".to_string(), sdk.clone()));
        assert_eq!(step(&f, &mac), ("-Cstrip=none -Clink-arg=-Wl,-S -Clinker=/tools/cc".to_string(), sdk.clone()));
        // The user's linker stays, and so does another target's.
        assert_eq!(step(&f, &(bin.clone() + " -C linker=/my/ld")), (String::new(), sdk.clone()));
        assert_eq!(step(&f, &(bin.clone() + " --target aarch64-unknown-linux-gnu")), (String::new(), None));
        // An answer that is not a path is no answer.
        fs::write(link_tools_file(&session), "\n/sdks/MacOSX.sdk\n").unwrap();
        assert_eq!(step(&f, &bin), (String::new(), sdk));
    }

    #[test]
    fn cross_musl_doctests_default_to_rust_lld() {
        let host = "aarch64-apple-darwin";
        let target = "x86_64-unknown-linux-musl";
        let flags = |command: &str| rustdoc_linker_flags(host, command.split_whitespace());
        assert_eq!(flags("--test --target=x86_64-unknown-linux-musl src/lib.rs"), MUSL_LINKER_FLAGS);
        assert_eq!(flags("--test --target i686-unknown-linux-musl src/lib.rs --test-args -Clinker=ignored"), MUSL_LINKER_FLAGS);
        assert!(flags("--target=x86_64-unknown-linux-musl src/lib.rs").is_empty());
        assert!(flags("--test src/lib.rs").is_empty());
        assert!(flags("--test --target aarch64-apple-darwin src/lib.rs").is_empty());
        assert!(rustdoc_linker_flags(target, ["--test", "--target", target].into_iter()).is_empty());

        for opt_out in [
            "-C linker=musl-gcc",
            "--codegen=linker_flavor=gnu-cc",
            "-Ctarget_feature=-crt-static",
            "-Clink_self_contained=-linker",
            "-Clinker_features=-lld",
        ] {
            assert!(flags(&format!("--test --target {target} src/lib.rs {opt_out}")).is_empty(), "{opt_out}");
        }
    }

    #[test]
    fn rustdoc_defaults_cross_msvc_doctests_to_rust_lld() {
        let flags = |host, command: &str| rustdoc_linker_flags(host, command.split_whitespace());
        let host = "aarch64-apple-darwin";
        let target = "--target=x86_64-pc-windows-msvc";
        let doctest = format!("--test {target}");
        assert_eq!(flags(host, &doctest), ["-Clinker=rust-lld"]);
        assert!(flags(host, target).is_empty());
        assert!(flags("x86_64-pc-windows-gnu", &doctest).is_empty());
        for option in [
            "-Clinker=lld-link",
            "-C linker=lld-link",
            "--codegen=linker-flavor=msvc",
            "--codegen linker_flavor=msvc",
        ] {
            assert!(flags(host, &format!("{doctest} {option}")).is_empty(), "{option}");
        }
    }

    #[test]
    fn rustdoc_argfiles_are_read_as_rustdoc_reads_them() {
        let dir = crate::private_tmp::PrivateDir::new("rustdoc-argfile-test").unwrap();
        let at = |name: &str| OsString::from(format!("@{}", dir.path().join(name).display()));
        let os = |args: &[&str]| args.iter().map(OsString::from).collect::<Vec<_>>();
        // As Cargo writes it: one argument a line, here with Windows line
        // ends, an empty argument, and a line that is not expanded again.
        fs::write(dir.path().join("cargo"), "--test\r\nsrc/lib.rs\n--target\nx86_64-pc-windows-msvc\n\n@nested\n").unwrap();
        fs::write(dir.path().join("more"), "--cfg\ndocsrs").unwrap();
        let cargo = ["--test", "src/lib.rs", "--target", "x86_64-pc-windows-msvc", "", "@nested"];
        assert_eq!(expand_rustdoc_argfiles(&[at("cargo")]), Some(os(&cargo)));
        // Each one, in place, among other arguments.
        let mixed = [os(&["-Zunstable-options"]), vec![at("more")], os(&["--edition=2021"]), vec![at("cargo")]].concat();
        let expanded = [&["-Zunstable-options", "--cfg", "docsrs", "--edition=2021"][..], &cargo].concat();
        assert_eq!(expand_rustdoc_argfiles(&mixed), Some(os(&expanded)));
        // No argfile, or one rustdoc will report.
        assert_eq!(expand_rustdoc_argfiles(&os(&["--test", "src/lib.rs"])), None);
        assert_eq!(expand_rustdoc_argfiles(&[at("missing")]), None);
        // The options Forge reads are in the file.
        let args = expand_rustdoc_argfiles(&[at("cargo")]).unwrap();
        let host = "aarch64-apple-darwin";
        assert_eq!(rustdoc_linker_flags(host, args.iter().map(|arg| arg.to_str().unwrap())), ["-Clinker=rust-lld"]);

        // A file Forge writes reads back the same.
        let (written, arg) = write_rustdoc_argfile(&args).unwrap();
        assert!(arg.to_str().unwrap().starts_with('@'));
        assert_eq!(expand_rustdoc_argfiles(std::slice::from_ref(&arg)), Some(args));
        let path = written.path().to_path_buf();
        drop(written);
        assert!(!path.exists());
        // What a line cannot hold is refused, not changed.
        for arg in ["two\nlines", "carriage return\r"] {
            assert_eq!(write_rustdoc_argfile(&os(&[arg])).unwrap_err().kind(), io::ErrorKind::InvalidInput, "{arg:?}");
        }
    }

    #[test]
    fn linux_musl_targets_use_forge_and_default_to_rust_lld() {
        let f = Fixture::new("musl-cross");
        let lib = f.cmdline();
        let bin = lib.replace("--crate-type lib", "--crate-type bin");
        let test_bin = format!("{lib} --test");
        let cross_unwind = Ctx { cross: true, unwind: true, ..f.ctx.clone() };
        let cross_abort = Ctx { cross: true, unwind: false, ..f.ctx.clone() };

        for target in ["x86_64-unknown-linux-musl", "aarch64-unknown-linux-musl"] {
            assert!(supported_target(target), "{target} must be accepted");
            let t_lib = format!("{lib} --target {target}");
            let t_bin = format!("{bin} --target {target}");
            let t_bin_unwind = t_bin.replace("-C panic=abort ", "");
            let t_test = format!("{test_bin} --target {target}");

            // Both panic=abort and panic=unwind units use Forge when cross-compiling.
            assert!(parse_invocation(&t_lib).unwrap().uses_forge(&cross_abort), "{target} abort lib");
            assert!(parse_invocation(&t_bin).unwrap().uses_forge(&cross_abort), "{target} abort bin");
            assert!(parse_invocation(&t_bin_unwind).unwrap().uses_forge(&cross_unwind), "{target} unwind bin");
            assert!(parse_invocation(&t_test).unwrap().uses_forge(&cross_unwind), "{target} test bin");

            let pick = |ctx: &Ctx, cmdline: &str| {
                let a = args(cmdline);
                let inv = Invocation::parse(a.iter().map(String::as_str)).unwrap();
                let mut extra = Vec::new();
                let used = default_cross_linker(ctx, &inv, &mut extra);
                (used, extra)
            };

            // Link steps (bin, --test) get rust-lld by default; rlib does not.
            assert_eq!(pick(&cross_abort, &t_lib), (false, Vec::new()));
            let want = vec!["-Clinker=rust-lld".to_string(), "-Clinker-flavor=ld.lld".to_string()];
            assert_eq!(pick(&cross_abort, &t_bin), (true, want.clone()));
            assert_eq!(pick(&cross_unwind, &t_bin_unwind), (true, want.clone()));
            assert_eq!(pick(&cross_unwind, &t_test), (true, want.clone()));

            // Native musl host targeting itself keeps the native linker.
            let native = Ctx { host: target.into(), ..cross_abort.clone() };
            assert_eq!(pick(&native, &t_bin), (false, Vec::new()));

            // Any user-configured linker or linker-flavor is respected (Cargo passes
            // CARGO_TARGET_<TRIPLE>_LINKER, .cargo/config.toml, --config, and RUSTFLAGS
            // through these flags).
            for override_flag in [
                "-C linker=x86_64-linux-musl-gcc",
                "-Clinker=/opt/musl/bin/musl-gcc",
                "--codegen linker=zig",
                "--codegen=linker=clang",
                "-C linker-flavor=gnu-cc",
                "-Clinker-flavor=gcc",
                "--codegen=linker-flavor=ld",
                "-C target-feature=-crt-static",
                "-C link-self-contained=no",
                "-C link-self-contained=-libc",
                "-Clinker_flavor=gnu-cc",
                "--codegen=target_feature=-crt-static",
                "-Clinker-features=-lld",
                "-C linker_features=-lld",
                "-C link_self_contained=no",
                "-C link-self-contained=n",
                "-C link-self-contained=-crto",
                "-C link-self-contained=-crt-objects",
                "-C link-self-contained=-linker",
            ] {
                let cmd = format!("{t_bin} {override_flag}");
                assert_eq!(pick(&cross_abort, &cmd), (false, Vec::new()), "{target} with {override_flag}");
            }

            for flags in [
                "-C target-feature=-crt-static,+crt-static",
                "-C target_feature=+crt-static,-crt-static",
                "-C target_feature=+crt-static -C target-feature=-crt-static",
                "-C link-self-contained=no -C link-self-contained",
                "-C link-self-contained=n -C link_self_contained=yes",
                "-C link-self-contained=no -C link-self-contained=y",
                "-C link-self-contained=no -C link-self-contained=on",
                "-C link-self-contained=-crto -C link-self-contained=+crto",
                "-C link-self-contained=-linker -C link-self-contained=+linker",
                "-Clinker-features=+lld",
            ] {
                assert_eq!(pick(&cross_abort, &format!("{t_bin} {flags}")), (true, want.clone()), "{flags}");
            }

            // A source file named `linker.rs` does not suppress default linker selection.
            let linker_src = t_bin.replace("/reg/foo-1.2.3/src/lib.rs", "/reg/foo-1.2.3/src/linker.rs");
            assert_eq!(pick(&cross_abort, &linker_src), (true, want));
        }

        // Non-musl Linux targets and host binaries are untouched.
        let pick_default = |cmdline: &str| {
            let a = args(cmdline);
            let inv = Invocation::parse(a.iter().map(String::as_str)).unwrap();
            let mut extra = Vec::new();
            default_cross_linker(&cross_abort, &inv, &mut extra);
            extra
        };
        assert!(pick_default(&bin).is_empty());
        assert!(pick_default(&format!("{bin} --target x86_64-unknown-linux-gnu")).is_empty());
        assert!(pick_default(&format!("{bin} --target aarch64-unknown-linux-gnu")).is_empty());
        assert!(pick_default(&format!("{bin} --target aarch64-linux-android")).is_empty());
    }

    #[test]
    fn finds_outputs_by_name() {
        let f = Fixture::new("outputs");
        let out = Path::new(&f.paths.out_dir);
        let before = SystemTime::now();
        for name in ["libfoo-abc.rlib", "libfoo-abc.rmeta", "foo-abc.d", "foo-abc.1.rcgu.o", "libfoo-abcd.rlib", "libfoobar-abc.rlib"] {
            fs::write(out.join(name), name).unwrap();
        }
        let cmd = f.cmdline();
        let inv = parse_invocation(&cmd).unwrap();
        let names: Vec<String> = collect_outputs(&inv, before, &HashSet::new(), Some(&HashMap::new())).unwrap().into_iter().map(|o| o.rel).collect();
        assert_eq!(names, ["foo-abc.1.rcgu.o", "libfoo-abc.rlib", "libfoo-abc.rmeta"]);
        // Files older than the compilation are leftovers, not outputs.
        let later = SystemTime::now() + std::time::Duration::from_secs(5);
        assert!(collect_outputs(&inv, later, &HashSet::new(), None).unwrap().is_empty());
        // Unless rustc reported them.
        let reported = HashSet::from(["libfoo-abc.rmeta".to_string()]);
        let names: Vec<String> = collect_outputs(&inv, later, &reported, None).unwrap().into_iter().map(|o| o.rel).collect();
        assert_eq!(names, ["libfoo-abc.rmeta"]);
    }

    #[test]
    fn failed_restore_keeps_the_previous_outputs_and_cleans_staging_files() {
        let f = Fixture::new("failed-unit-restore");
        let cmd = f.cmdline();
        let inv = parse_invocation(&cmd).unwrap();
        let store = Store::new(&f.ctx.store_root);
        let unit = Unit { llvm_only_marker: None, uses_forge: false, inline_retry: false, ctx: &f.ctx, inv: &inv, paths: &f.paths, store: &store, k1: "k1".into(), complete: true, build_script: None, sdkroot: None, clippy: false, incr: IncrementalPlan::default(), key_parts: None };
        let mut m = Manifest { stderr: store.ingest_replay(b"").unwrap(), ..Manifest::default() };
        let name = "libfoo-abc.rlib";
        let old = inv.out_dir.join(name);
        fs::write(&old, b"previous output").unwrap();
        m.outputs.push(Output { rel: name.into(), sha: store.ingest_bytes(b"new output").unwrap(), size: 10, exec: false });
        let sha = store.ingest_bytes(b"metadata").unwrap();
        let blob = store.blob_path(&sha);
        let other = inv.out_dir.join("libfoo-abc.rmeta");
        m.outputs.push(Output { rel: "libfoo-abc.rmeta".into(), sha, size: 8, exec: false });
        let manifest = f.dir.join("manifest");
        for bad in [Some(&b"bad data"[..]), Some(&b"short"[..]), None] {
            if let Some(bytes) = bad { fs::write(&blob, bytes).unwrap(); } else { fs::remove_file(&blob).unwrap(); }
            assert!(unit.restore("k1", &manifest, &m).is_err());
            assert_eq!(fs::read(&old).unwrap(), b"previous output");
            assert!(!other.exists());
            assert!(!id_file(&old).exists());
            assert!(fs::read_dir(inv.out_dir).unwrap().all(|e| !e.unwrap().file_name().to_string_lossy().starts_with(".forge-tmp-")));
        }
        store.ingest_bytes(b"metadata").unwrap();
        m.outputs[1].size = u64::MAX;
        let error = unit.restore("k1", &manifest, &m).unwrap_err();
        assert_eq!(error.kind(), io::ErrorKind::InvalidData);
        assert_eq!(fs::read(&old).unwrap(), b"previous output");
        assert!(!other.exists());
        assert!(!id_file(&old).exists());
        m.outputs[1].size = 8;
        assert!(unit.restore("k1", &manifest, &m).unwrap());
        assert_eq!(fs::read(&old).unwrap(), b"new output");
        assert_eq!(fs::read(&other).unwrap(), b"metadata");
        assert_eq!(extern_id(&old), (unit_id("k1", &m.outputs[0].sha), true));
    }

    #[test]
    fn the_rust_src_root_of_a_build_std_crate() {
        let args = |a: &[&str]| a.iter().map(|s| s.to_string()).collect::<Vec<_>>();
        let std = args(&["--crate-name", "std", "/h/.rustup/tc/lib/rustlib/src/rust/library/std/src/lib.rs", "-Zforce-unstable-if-unmarked"]);
        assert_eq!(rust_src_root(&std), Some("/h/.rustup/tc/lib/rustlib/src/rust"));
        let win = args(&["C:\\tc\\lib\\rustlib\\src\\rust\\library\\core\\src\\lib.rs"]);
        assert_eq!(rust_src_root(&win), Some("C:\\tc\\lib\\rustlib\\src\\rust"));
        assert_eq!(rust_src_root(&args(&["src/main.rs"])), None);
    }

    #[test]
    fn codegen_extra_filename_accepts_underscores_and_codegen_forms() {
        let f = Fixture::new("extra-filename-underscores");
        let base = f.cmdline();
        for variant in [
            "-C extra-filename=-abc",
            "-Cextra-filename=-abc",
            "-C extra_filename=-abc",
            "-Cextra_filename=-abc",
            "--codegen extra_filename=-abc",
            "--codegen=extra_filename=-abc",
            "--codegen=extra-filename=-abc",
        ] {
            let cmd = base.replace("-C extra-filename=-abc", variant);
            let inv = parse_invocation(&cmd).expect(variant);
            assert_eq!(inv.extra_filename, "-abc", "{variant}");
            assert_eq!(inv.output_stem(), "foo-abc", "{variant}");
        }
    }

    /// Every top-level rustc option that takes its value as the next argument
    /// (`rustc_optgroups` in rustc_session's `config.rs`, rustc
    /// 1.102.0-nightly 8eb778d04094d3af4b26580cab327e0413eb1e02), with a
    /// sample value. Both spellings of an option are listed.
    ///
    /// `--print`, `--explain` and `-o` are not compilations: `parse` declines
    /// them whatever their value, so only their presence in the tables is
    /// checked.
    const RUSTC_OPTIONS_WITH_VALUE: &[(&str, &str)] = &[
        ("--cfg", "feature=\"x\""),
        ("--check-cfg", "cfg(feature)"),
        ("-L", "native=/x"),
        ("-l", "foo"),
        ("--crate-type", "lib"),
        ("--crate-name", "w"),
        ("--edition", "2021"),
        ("--emit", "metadata"),
        ("--print", "crate-name"),
        ("-o", "out"),
        ("--out-dir", "/tmp/out"),
        ("--explain", "E0001"),
        ("--target", "x86_64-unknown-linux-gnu"),
        ("--allow", "warnings"),
        ("-A", "warnings"),
        ("--warn", "warnings"),
        ("-W", "warnings"),
        ("--force-warn", "warnings"),
        ("--deny", "warnings"),
        ("-D", "warnings"),
        ("--forbid", "warnings"),
        ("-F", "warnings"),
        ("--cap-lints", "allow"),
        ("--codegen", "opt-level=1"),
        ("-C", "opt-level=1"),
        ("--extern", "extra=/x/libextra.rlib"),
        ("--sysroot", "/sysroot"),
        ("-Z", "unstable-options"),
        ("--error-format", "json"),
        ("--json", "artifacts"),
        ("--color", "always"),
        ("--diagnostic-width", "80"),
        ("--remap-path-prefix", "/a=/b"),
        ("--remap-path-scope", "macro"),
        ("--jobs", "2"),
        ("-j", "2"),
        ("--jobs-frontend", "2"),
        ("--jobs-backend", "2"),
        ("--jobs-linker", "2"),
    ];

    /// The rustc options that take no value (`rustc_optgroups` kinds `Flag`
    /// and `FlagMulti` at the pinned commit), both spellings.
    const RUSTC_FLAGS: &[&str] = &["-h", "--help", "-g", "-O", "--test", "-V", "--version", "-v", "--verbose"];

    #[test]
    fn the_terminator_makes_the_rest_file_names_like_rustc() {
        let f = Fixture::new("terminator");
        let input = "/reg/foo-1.2.3/src/lib.rs";
        let without_input = f.cmdline().replace(input, "");
        // getopts: after `--` every argument is free, so an option's spelling is
        // a file name, and no option reads the value that follows it.
        let spellings = RUSTC_OPTIONS_WITH_VALUE.iter().map(|&(flag, _)| flag).chain(RUSTC_FLAGS.iter().copied());
        for flag in spellings {
            let cmd = format!("{without_input} -- {flag}");
            let inv = parse_invocation(&cmd).unwrap_or_else(|| panic!("`{flag}` after `--` is a file name"));
            assert_eq!(inv.hashed.last(), Some(&("input", flag)), "`{flag}` after `--` is a file name");
        }
        for &(flag, value) in RUSTC_OPTIONS_WITH_VALUE {
            assert!(parse_invocation(&format!("{without_input} -- {flag} {value}")).is_none(), "`{flag}` reads no value after `--`");
        }
        // An option after `--` is not read; without it, the same words are.
        assert!(parse_invocation(&format!("{without_input} {input} -- -C opt-level=3")).is_none());
        assert!(parse_invocation(&format!("{without_input} {input} -C opt-level=3")).is_some());
        // The terminator is nothing rustc reads, so it is not in the key.
        let cmd = f.cmdline();
        let plain = parse_invocation(&cmd).unwrap();
        let ended_cmd = format!("{cmd} --");
        let ended = parse_invocation(&ended_cmd).unwrap();
        assert_eq!(plain.hashed, ended.hashed);
    }

    #[test]
    fn flags_added_to_a_terminated_command_line_go_before_the_terminator() {
        let compiler = [String::from("rustc")];
        let extra = ["-Zcodegen-backend=/plugin.dylib".to_string()];
        let ran = |args: &[String]| -> Vec<String> {
            command(&compiler, args, &extra, None, false).0.get_args().map(|a| a.to_string_lossy().into_owned()).collect()
        };
        assert_eq!(ran(&args("a.rs")), ["a.rs", "-Zcodegen-backend=/plugin.dylib"]);
        assert_eq!(ran(&args("a.rs -- b.rs")), ["a.rs", "-Zcodegen-backend=/plugin.dylib", "--", "b.rs"]);
    }

    #[test]
    fn arguments_too_long_for_a_windows_command_line_go_in_an_argfile() {
        let compiler = ["C:\\toolchains\\bin\\rustc.exe"];
        let args: Vec<String> = (0..2000).map(|k| format!("--extern=dep{k}=C:\\target\\release\\deps\\libdep{k}.rlib")).collect();
        let all: Vec<&str> = args.iter().map(String::as_str).collect();
        assert!(long_args_file(&compiler, &all[..10], WINDOWS_COMMAND_LINE).is_none(), "a short command line stays as it is");
        let (dir, at) = long_args_file(&compiler, &all, WINDOWS_COMMAND_LINE).unwrap();
        let path = at.strip_prefix('@').unwrap();
        assert!(Path::new(path).starts_with(dir.path()));
        let text = fs::read_to_string(path).unwrap();
        assert_eq!(text.lines().collect::<Vec<_>>(), all, "one argument a line, in order");
        let two_lines = ["a\nb"; 2000];
        assert!(long_args_file(&compiler, &two_lines, WINDOWS_COMMAND_LINE).is_none(), "an argument of two lines cannot go in the file");
    }

    #[test]
    fn long_args_file_skips_nested_at_argfiles_and_counts_compiler_and_quoting() {
        let compiler = ["C:\\toolchains\\bin\\rustc.exe"];
        let args: Vec<String> = (0..2000).map(|k| format!("--extern=dep{k}=C:\\target\\release\\deps\\libdep{k}.rlib")).collect();
        let mut with_at: Vec<&str> = args.iter().map(String::as_str).collect();
        assert!(windows_command_line_utf16_len(&compiler, &with_at) > WINDOWS_COMMAND_LINE);
        assert!(long_args_file(&compiler, &with_at, WINDOWS_COMMAND_LINE).is_some());
        with_at.push("@C:\\extra\\rustc.rsp");
        assert!(
            long_args_file(&compiler, &with_at, WINDOWS_COMMAND_LINE).is_none(),
            "rustc does not expand @file inside an argfile"
        );
        // Verify exact Windows quoting length (quotes, escaped quotes, trailing backslashes)
        // and inclusion of the compiler path in the limit check.
        assert_eq!(windows_quoted_utf16_len("plain", false), 5);
        assert_eq!(windows_quoted_utf16_len("plain", true), 7);
        assert_eq!(windows_quoted_utf16_len("a\\\"b", false), 8); // "a\\\"b"
        assert_eq!(windows_quoted_utf16_len("dir with space\\", false), 18); // "dir with space\\"
        let short_args = ["--cfg=foo"];
        let exact = windows_command_line_utf16_len(&compiler, &short_args);
        assert!(long_args_file(&compiler, &short_args, exact).is_none());
        assert!(long_args_file(&compiler, &short_args, exact - 1).is_some());
    }

    #[test]
    fn every_rustc_option_with_a_separate_value_is_read_as_its_option() {
        let f = Fixture::new("value-options");
        let base = f.cmdline();
        for &(flag, value) in RUSTC_OPTIONS_WITH_VALUE {
            let known = if flag.starts_with("--") { LONG_WITH_VALUE.contains(&flag) } else { SHORT_WITH_VALUE.contains(&flag) };
            assert!(known, "`{flag}` takes the next argument");
            if matches!(flag, "--print" | "--explain" | "-o") {
                continue;
            }
            // `parse` declines an `--out-dir` that is not absolute, and the
            // table's sample is not one on Windows: use the fixture's.
            let value = if flag == "--out-dir" { f.paths.out_dir.as_str() } else { value };
            let cmd = format!("{base} {flag} {value}");
            let inv = parse_invocation(&cmd).unwrap_or_else(|| panic!("`{flag} {value}` is a compilation"));
            assert!(!inv.hashed.contains(&("input", value)), "`{flag}` reads `{value}` as its value, not as the input: {:?}", inv.hashed);
            let attached = if flag.starts_with("--") { format!("{flag}={value}") } else { format!("{flag}{value}") };
            let inline_cmd = format!("{base} {attached}");
            let inline = parse_invocation(&inline_cmd).unwrap_or_else(|| panic!("`{attached}` is a compilation"));
            assert_eq!(inv.hashed, inline.hashed, "`{flag} {value}` and `{attached}` name the same option");
        }
    }

    #[test]
    fn workspace_of_respects_underscore_coverage_and_remap_options() {
        let mut f = Fixture::new("workspace-underscore-opts");
        let root = f.dir.join("proj");
        let member = root.join("crates/foo");
        fs::create_dir_all(member.join("src")).unwrap();
        let root = root.canonicalize().unwrap();
        let member = member.canonicalize().unwrap();
        f.ctx.workspace_root = Some(root.clone());
        let manifest = member.to_str().unwrap();
        let base = format!(
            "--crate-name foo crates/foo/src/lib.rs --crate-type lib --emit=dep-info,metadata,link \
             -C metadata=abc -C extra-filename=-abc --out-dir {}",
            f.paths.out_dir
        );
        assert!(
            Workspace::of(&f.ctx, &parse_invocation(&base).unwrap(), &root, Some(manifest)).is_some(),
            "baseline workspace should be shareable"
        );
        for flag in [
            "-C instrument-coverage",
            "-C instrument_coverage",
            "-Cinstrument_coverage",
            "-C instrument_coverage=all",
            "--codegen instrument_coverage",
            "--codegen=instrument_coverage",
            "-Zremap-cwd-prefix=.",
            "-Z remap_cwd_prefix=.",
            "-Zremap_cwd_prefix=.",
            "-Z remap_cwd_prefix",
        ] {
            let cmd = format!("{base} {flag}");
            let inv = parse_invocation(&cmd).unwrap();
            assert_eq!(Workspace::of(&f.ctx, &inv, &root, Some(manifest)), None, "{flag}");
        }
    }

    #[test]
    fn sysroot_crate_detection_accepts_underscores() {
        let to_strings = |slice: &[&str]| slice.iter().map(|s| (*s).to_string()).collect::<Vec<_>>();
        for positive in [
            &["-Z", "force-unstable-if-unmarked"][..],
            &["-Zforce-unstable-if-unmarked"][..],
            &["-Z", "force_unstable_if_unmarked"][..],
            &["-Zforce_unstable_if_unmarked"][..],
            &["-Z", "force_unstable-if-unmarked"][..],
        ] {
            assert!(is_sysroot_crate(&to_strings(positive)), "{positive:?}");
        }
        for negative in [
            &["-Z", "threads=4"][..],
            &["-Zforce_unstable_if_unmarked=yes"][..],
            &["-Z"][..],
        ] {
            assert!(!is_sysroot_crate(&to_strings(negative)), "{negative:?}");
        }
    }

    #[test]
    fn sysroot_opt_level_3_downgrades_to_opt_level_2_for_all_spellings() {
        let mut f = Fixture::new("sysroot-o3-spellings");
        f.ctx.no_store = true;
        let seen = f.dir.join("seen.txt");
        let (compiler, prefix): (Vec<String>, Vec<String>) = if cfg!(windows) {
            let script = f.dir.join("fake-rustc.cmd");
            fs::write(&script, "@echo off\r\n> \"%~dp0seen.txt\" echo %*\r\n").unwrap();
            (vec![script.to_string_lossy().into_owned()], Vec::new())
        } else {
            (
                vec!["/bin/sh".into()],
                vec![
                    "-c".into(),
                    format!("printf '%s\\n' \"$@\" > '{}'", seen.display()),
                    "sh".into(),
                ],
            )
        };
        let marker = f.dir.join("llvm.marker");
        let base = f.cmdline();
        let run_with = |cmd: &str| {
            let _ = fs::remove_file(&seen);
            let mut rargs = prefix.clone();
            let expanded = args(cmd);
            rargs.extend(expanded.iter().cloned());
            let inv = Invocation::parse(expanded.iter().map(String::as_str)).unwrap();
            let code = run_unit(&f.ctx, &inv, &compiler, &rargs, &expanded, Some(&marker), false, None, false).code;
            assert_eq!(code, 0, "cmd={cmd}");
            fs::read_to_string(&seen).unwrap()
        };

        for sysroot_flag in ["-Z force-unstable-if-unmarked", "-Z force_unstable_if_unmarked", "-Zforce_unstable_if_unmarked"] {
            for opt_flag in [
                "-C opt-level=3",
                "-Copt-level=3",
                "-C opt_level=3",
                "-Copt_level=3",
                "--codegen opt-level=3",
                "--codegen=opt-level=3",
                "--codegen opt_level=3",
                "--codegen=opt_level=3",
            ] {
                let cmd = format!("{} {sysroot_flag}", base.replace("-C opt-level=3", opt_flag));
                let out = run_with(&cmd);
                assert!(
                    out.split_whitespace().any(|a| a.trim_matches('"') == "-Copt-level=2"),
                    "expected -Copt-level=2 for `{sysroot_flag}` + `{opt_flag}`, got: {out}"
                );
            }
        }

        // -O2 on sysroot and -O3 on non-sysroot must not inject -Copt-level=2.
        let sysroot_o2 = format!("{} -Z force_unstable_if_unmarked", base.replace("-C opt-level=3", "-C opt_level=2"));
        assert!(!run_with(&sysroot_o2).split_whitespace().any(|a| a.trim_matches('"') == "-Copt-level=2"));
        let non_sysroot_o3 = base.replace("-C opt-level=3", "-Copt_level=3");
        assert!(!run_with(&non_sysroot_o3).split_whitespace().any(|a| a.trim_matches('"') == "-Copt-level=2"));
    }

    #[test]
    fn native_linux_gnu_defaults_to_bundled_rust_lld() {
        let f = Fixture::new("linux-gnu-lld");
        let sysroot = f.dir.join("sysroot");
        let lib = f.cmdline();
        let bin = lib.replace("--crate-type lib", "--crate-type bin");
        let test_bin = format!("{lib} --test");
        let proc_macro = lib.replace("--crate-type lib", "--crate-type proc-macro");
        let check_only = bin.replace("--emit=dep-info,metadata,link", "--emit=dep-info,metadata");

        let pick_with = |ctx: &Ctx, rustc: Option<&str>, cmdline: &str, tail: &[&str]| {
            let mut a = args(cmdline);
            a.extend(tail.iter().map(|s| (*s).to_string()));
            let inv = Invocation::parse(a.iter().map(String::as_str)).unwrap();
            let mut extra = Vec::new();
            let tag = default_linux_gnu_linker(ctx, &inv, rustc, &mut extra);
            (tag, extra)
        };
        let pick = |ctx: &Ctx, rustc: Option<&str>, cmdline: &str| pick_with(ctx, rustc, cmdline, &[]);

        for host in ["aarch64-unknown-linux-gnu", "x86_64-unknown-linux-gnu"] {
            let gcc_ld = sysroot.join("lib").join("rustlib").join(host).join("bin").join("gcc-ld");
            let ld_lld = gcc_ld.join("ld.lld");
            let base_ctx = Ctx {
                host: host.into(),
                sysroot: Some(sysroot.clone()),
                no_lld: NoLld::Off,
                ..f.ctx.clone()
            };

            // Missing `gcc-ld/ld.lld` on disk -> untouched.
            assert_eq!(pick(&base_ctx, None, &bin), (None, Vec::new()), "{host} missing ld.lld");

            // `DisableRustc` passes `-Clinker-features=-lld` on x86_64 even without `gcc-ld/ld.lld`,
            // and stays untouched on aarch64 (where the flag is unstable).
            let disable_rustc = Ctx { no_lld: NoLld::DisableRustc, ..base_ctx.clone() };
            let want_disable = if host == "x86_64-unknown-linux-gnu" {
                (Some("forge:linux-no-lld".to_string()), vec!["-Clinker-features=-lld".to_string()])
            } else {
                (None, Vec::new())
            };
            assert_eq!(pick(&disable_rustc, None, &bin), want_disable, "{host} disable_rustc without ld.lld");

            fs::create_dir_all(&gcc_ld).unwrap();
            fs::write(&ld_lld, b"fake ld.lld").unwrap();
            let want_b = format!("-Clink-arg=-B{}", gcc_ld.display());
            let want = (Some("forge:linux-rust-lld".to_string()), vec![want_b.clone(), "-Clink-arg=-fuse-ld=lld".to_string()]);

            // Native link units (implicit host and explicit `--target <host>`) get bundled rust-lld
            // with rust-lld's default parallelism (no unconditional `--threads` cap).
            assert_eq!(pick(&base_ctx, None, &bin), want, "{host} native bin");
            assert_eq!(pick(&base_ctx, None, &format!("{bin} --target {host}")), want, "{host} explicit host bin");
            assert_eq!(pick(&base_ctx, None, &test_bin), want, "{host} test bin");
            assert_eq!(pick(&base_ctx, None, &proc_macro), want, "{host} proc-macro");

            // Non-link units (rlib, check-only) stay untouched.
            assert_eq!(pick(&base_ctx, None, &lib), (None, Vec::new()), "{host} rlib");
            assert_eq!(pick(&base_ctx, None, &check_only), (None, Vec::new()), "{host} check");

            // `FORGE_NO_LLD=1`: `SkipForge` disables injection on all Linux GNU hosts;
            // `DisableRustc` also passes `-Clinker-features=-lld` on x86_64 link units only.
            let skip_forge = Ctx { no_lld: NoLld::SkipForge, ..base_ctx.clone() };
            assert_eq!(pick(&skip_forge, None, &bin), (None, Vec::new()), "{host} skip_forge");
            assert_eq!(pick(&disable_rustc, None, &bin), want_disable, "{host} disable_rustc bin");
            assert_eq!(pick(&disable_rustc, None, &lib), (None, Vec::new()), "{host} disable_rustc rlib");
            assert_eq!(pick(&disable_rustc, None, &check_only), (None, Vec::new()), "{host} disable_rustc check");
            assert_eq!(pick(&disable_rustc, None, &format!("{bin} -Clinker-features=+lld")), (None, Vec::new()), "{host} disable_rustc explicit +lld");
            assert_eq!(pick(&disable_rustc, None, &format!("{bin} -Clinker-features=-lld")), (None, Vec::new()), "{host} disable_rustc explicit -lld");
            assert_eq!(pick(&disable_rustc, None, &format!("{bin} -Clink-arg=-B/usr/libexec/mold")), (None, Vec::new()), "{host} disable_rustc explicit -B");

            // Fallback to deriving sysroot from rustc path when `ctx.sysroot` is None.
            let no_ctx_sysroot = Ctx { sysroot: None, ..base_ctx.clone() };
            let fake_rustc = sysroot.join("bin").join("rustc");
            assert_eq!(pick(&no_ctx_sysroot, fake_rustc.to_str(), &bin), want, "{host} rustc sysroot fallback");
            assert_eq!(pick(&no_ctx_sysroot, None, &bin), (None, Vec::new()), "{host} no sysroot");

            // Explicit `--sysroot` on command line overrides `ctx.sysroot`.
            let alt_sysroot = f.dir.join("alt-sysroot");
            assert_eq!(
                pick(&base_ctx, None, &format!("{bin} --sysroot {}", alt_sysroot.display())),
                (None, Vec::new()),
                "{host} alt sysroot missing ld.lld"
            );

            // Explicit linker / flavor / `-fuse-ld=` / `-B<dir>` / `-Zgcc-ld=` / `-Clinker-features=-lld` opt-outs.
            for opt_out in [
                "-Clinker=clang",
                "-C linker=/usr/bin/gcc",
                "--codegen=linker=mold",
                "-Clinker-flavor=gcc",
                "--codegen=linker_flavor=gnu-cc",
                "-Clinker-features=-lld",
                "-C linker_features=-lld",
                "-Clink-arg=-fuse-ld=mold",
                "-C link_arg=-fuse-ld=bfd",
                "--codegen=link-arg=-fuse-ld=gold",
                "-Clink-args=-fuse-ld=mold",
                "-Zpre-link-arg=-fuse-ld=lld",
                "-Z pre_link_args=-fuse-ld=bfd",
                "-Clink-arg=--ld-path=/opt/ld",
                "-Clink-arg=-B/usr/libexec/mold",
                "-C link_arg=-B/usr/libexec/mold",
                "-Zpre-link-arg=-B/usr/libexec/mold",
                "-Clink-arg=-B -Clink-arg=/usr/libexec/mold",
                "-Zgcc-ld=disabled",
                "-Z gcc_ld=lld",
                "-Clink-self-contained=-linker",
                "-Clink-self-contained=no",
            ] {
                assert_eq!(pick(&base_ctx, None, &format!("{bin} {opt_out}")), (None, Vec::new()), "{host} {opt_out}");
            }
            // Space-separated `-B <dir>` inside a single `-Clink-args=` / `-Zpre-link-args=` token.
            for multi_b in [
                "-Clink-args=-B /usr/libexec/mold",
                "-Zpre-link-args=-B /usr/libexec/mold",
            ] {
                assert_eq!(pick_with(&base_ctx, None, &bin, &[multi_b]), (None, Vec::new()), "{host} {multi_b}");
            }

            // Unrelated link args (including `-Wl,-Bsymbolic`) and re-enabled features still get rust-lld.
            for allowed in [
                "-Clink-arg=-Wl,--as-needed",
                "-Clink-arg=-Wl,-Bsymbolic",
                "-Clinker-features=+lld",
                "-Clink-self-contained=-linker,+linker",
            ] {
                assert_eq!(pick(&base_ctx, None, &format!("{bin} {allowed}")), want, "{host} {allowed}");
            }

            // Cross targets on a Linux GNU host do not trigger native GNU lld injection.
            let other_gnu = if host.starts_with("aarch64-") { "x86_64-unknown-linux-gnu" } else { "aarch64-unknown-linux-gnu" };
            for cross_target in [other_gnu, "aarch64-unknown-linux-musl", "x86_64-pc-windows-msvc", "wasm32-unknown-unknown", "wasm32-wasip2"] {
                assert_eq!(pick(&base_ctx, None, &format!("{bin} --target {cross_target}")), (None, Vec::new()), "{host} -> {cross_target}");
                assert_eq!(pick(&disable_rustc, None, &format!("{bin} --target {cross_target}")), (None, Vec::new()), "{host} disable_rustc -> {cross_target}");
            }
        }

        // Non-Linux-GNU hosts never trigger native Linux GNU lld injection (even when targeting Linux GNU).
        for non_linux_host in ["aarch64-apple-darwin", "x86_64-pc-windows-msvc", "aarch64-unknown-linux-musl"] {
            let ctx = Ctx { host: non_linux_host.into(), sysroot: Some(sysroot.clone()), ..f.ctx.clone() };
            assert_eq!(pick(&ctx, None, &bin), (None, Vec::new()), "{non_linux_host}");
            assert_eq!(pick(&ctx, None, &format!("{bin} --target aarch64-unknown-linux-gnu")), (None, Vec::new()), "{non_linux_host} cross");
        }
    }

    #[test]
    fn native_linux_gnu_lld_choice_is_reflected_in_level1_key() {
        let f = Fixture::new("linux-gnu-lld-key");
        let sysroot = f.dir.join("sysroot");
        for host in ["aarch64-unknown-linux-gnu", "x86_64-unknown-linux-gnu"] {
            let gcc_ld = sysroot.join("lib").join("rustlib").join(host).join("bin").join("gcc-ld");
            fs::create_dir_all(&gcc_ld).unwrap();
            fs::write(gcc_ld.join("ld.lld"), b"fake ld.lld").unwrap();
        }

        let lib = f.cmdline();
        let bin = lib.replace("--crate-type lib", "--crate-type bin");
        let key_for = |ctx: &Ctx, cmdline: &str| {
            let inv = parse_invocation(cmdline).unwrap();
            let mut extra = Vec::new();
            let mut hashed_extra = Vec::new();
            if let Some(tag) = default_linux_gnu_linker(ctx, &inv, None, &mut extra) {
                hashed_extra.push(tag.to_string());
            }
            level1_key(ctx, &inv, "/p", &f.paths, &f.env, &hashed_extra, true).0
        };

        let aarch64_lld = Ctx { host: "aarch64-unknown-linux-gnu".into(), sysroot: Some(sysroot.clone()), no_lld: NoLld::Off, ..f.ctx.clone() };
        let aarch64_no_lld = Ctx { no_lld: NoLld::SkipForge, ..aarch64_lld.clone() };
        assert_ne!(key_for(&aarch64_lld, &bin), key_for(&aarch64_no_lld, &bin));
        assert_eq!(key_for(&aarch64_lld, &lib), key_for(&aarch64_no_lld, &lib));

        let x86_lld = Ctx { host: "x86_64-unknown-linux-gnu".into(), sysroot: Some(sysroot.clone()), no_lld: NoLld::Off, ..f.ctx.clone() };
        let x86_disable_rustc = Ctx { no_lld: NoLld::DisableRustc, ..x86_lld.clone() };
        let x86_no_sysroot = Ctx { sysroot: None, no_lld: NoLld::Off, ..x86_lld.clone() };
        let x86_no_sysroot_disable = Ctx { sysroot: None, no_lld: NoLld::DisableRustc, ..x86_lld.clone() };
        assert_ne!(key_for(&x86_lld, &bin), key_for(&x86_disable_rustc, &bin));
        assert_ne!(key_for(&x86_no_sysroot, &bin), key_for(&x86_no_sysroot_disable, &bin));
        assert_eq!(key_for(&x86_lld, &lib), key_for(&x86_disable_rustc, &lib));
    }

    #[test]
    fn forge_linker_env_roundtrip_and_validation() {
        let cases = [
            ForgeLinker::Lld,
            ForgeLinker::System { disable_rustc_lld: false },
            ForgeLinker::System { disable_rustc_lld: true },
            ForgeLinker::External {
                kind: ExternalLinkerKind::Wild,
                shim_dir: PathBuf::from("/tmp/forge/linkers/wild-abc"),
                version: "Wild version 0.4.0".into(),
                disable_rustc_lld: false,
            },
            ForgeLinker::External {
                kind: ExternalLinkerKind::Mold,
                shim_dir: PathBuf::from("/tmp/forge/linkers/mold-def"),
                version: "mold 2.34.1".into(),
                disable_rustc_lld: true,
            },
        ];
        assert_eq!(ForgeLinker::Default.encode_env(), None);
        for case in cases {
            let encoded = case.encode_env().unwrap();
            assert_eq!(ForgeLinker::parse_env(&encoded), Some(case), "{encoded}");
        }
        for bad in ["", "gold", "lld\textra", "wild\t/only-dir", "wild\t\tver", "wild\t/dir\tver\tunknown"] {
            assert_eq!(ForgeLinker::parse_env(bad), None, "{bad}");
        }
        assert!(!tracks_env("FORGE_LINKER"));
    }

    #[test]
    fn linux_gnu_external_linker_wild_and_mold_flags_and_keys() {
        let f = Fixture::new("linux-gnu-external-linker");
        let sysroot = f.dir.join("sysroot");
        let shim = f.dir.join("linkers/wild-0123456789abcdef");
        fs::create_dir_all(&shim).unwrap();
        fs::write(shim.join("ld"), b"fake wild").unwrap();
        let lib = f.cmdline();
        let bin = lib.replace("--crate-type lib", "--crate-type bin");

        for host in ["x86_64-unknown-linux-gnu", "aarch64-unknown-linux-gnu"] {
            let gcc_ld = sysroot.join("lib").join("rustlib").join(host).join("bin").join("gcc-ld");
            fs::create_dir_all(&gcc_ld).unwrap();
            fs::write(gcc_ld.join("ld.lld"), b"fake ld.lld").unwrap();

            let wild_ctx = Ctx {
                host: host.into(),
                sysroot: Some(sysroot.clone()),
                linker: ForgeLinker::External {
                    kind: ExternalLinkerKind::Wild,
                    shim_dir: shim.clone(),
                    version: "Wild version 0.4.0".into(),
                    disable_rustc_lld: host == "x86_64-unknown-linux-gnu",
                },
                ..f.ctx.clone()
            };
            let inv_bin = parse_invocation(&bin).unwrap();
            let sel = select_linux_gnu_linker(&wild_ctx, &inv_bin, None).unwrap();
            assert_eq!(sel.tag, "forge:linux-linker=wild:Wild version 0.4.0");
            if host == "x86_64-unknown-linux-gnu" {
                assert_eq!(sel.flags, vec!["-Clinker-features=-lld".to_string(), format!("-Clink-arg=-B{}", shim.display())]);
            } else {
                assert_eq!(sel.flags, vec![format!("-Clink-arg=-B{}", shim.display())]);
            }
            let fb = sel.fallback.as_ref().expect("external linker must have fallback");
            assert_eq!(fb.primary_name, "wild");
            assert_eq!(fb.fallback_name, "rust-lld");
            assert_eq!(fb.fallback_tag, Some("forge:linux-rust-lld"));
            assert_eq!(fb.fallback_flags, vec![format!("-Clink-arg=-B{}", gcc_ld.display()), "-Clink-arg=-fuse-ld=lld".to_string()]);

            // Non-link rlib stays untouched (store key shared across linkers).
            let inv_lib = parse_invocation(&lib).unwrap();
            assert_eq!(select_linux_gnu_linker(&wild_ctx, &inv_lib, None), None);

            // Explicit user linker opt-out still respected.
            let explicit_cmd = format!("{bin} -Clinker=clang");
            let inv_explicit = parse_invocation(&explicit_cmd).unwrap();
            assert_eq!(select_linux_gnu_linker(&wild_ctx, &inv_explicit, None), None);
            let fuse_cmd = format!("{bin} -Clink-arg=-fuse-ld=bfd");
            let inv_fuse = parse_invocation(&fuse_cmd).unwrap();
            assert_eq!(select_linux_gnu_linker(&wild_ctx, &inv_fuse, None), None);

            // Store key differentiates `wild` vs `mold` vs `lld` on bins, NOT on rlibs.
            let mold_ctx = Ctx {
                linker: ForgeLinker::External {
                    kind: ExternalLinkerKind::Mold,
                    shim_dir: shim.clone(),
                    version: "mold 2.34.1".into(),
                    disable_rustc_lld: false,
                },
                ..wild_ctx.clone()
            };
            let lld_ctx = Ctx { linker: ForgeLinker::Default, ..wild_ctx.clone() };
            let key_for = |ctx: &Ctx, inv: &Invocation| {
                let mut hashed = Vec::new();
                if let Some(sel) = select_host_linker(ctx, inv, None) {
                    hashed.push(sel.tag);
                }
                level1_key(ctx, inv, "/p", &f.paths, &f.env, &hashed, true).0
            };
            assert_ne!(key_for(&wild_ctx, &inv_bin), key_for(&mold_ctx, &inv_bin));
            assert_ne!(key_for(&wild_ctx, &inv_bin), key_for(&lld_ctx, &inv_bin));
            assert_eq!(key_for(&wild_ctx, &inv_lib), key_for(&lld_ctx, &inv_lib));
        }

        // Missing `ld` inside shim degrades cleanly to bundled `rust-lld`.
        fs::remove_file(shim.join("ld")).unwrap();
        let degraded_ctx = Ctx {
            host: "x86_64-unknown-linux-gnu".into(),
            sysroot: Some(sysroot.clone()),
            linker: ForgeLinker::External {
                kind: ExternalLinkerKind::Wild,
                shim_dir: shim.clone(),
                version: "Wild version 0.4.0".into(),
                disable_rustc_lld: true,
            },
            ..f.ctx.clone()
        };
        let inv_bin = parse_invocation(&bin).unwrap();
        let sel = select_linux_gnu_linker(&degraded_ctx, &inv_bin, None).unwrap();
        assert_eq!(sel.tag, "forge:linux-rust-lld");
        assert!(sel.fallback.is_none());
    }

    #[test]
    fn windows_msvc_opt_in_lld_flags_and_keys() {
        let f = Fixture::new("windows-msvc-lld");
        let sysroot = f.dir.join("sysroot");
        let host = WINDOWS_MSVC;
        let bin_dir = sysroot.join("lib").join("rustlib").join(host).join("bin");
        let lib = f.cmdline();
        let bin = lib.replace("--crate-type lib", "--crate-type bin");
        let proc_macro = lib.replace("--crate-type lib", "--crate-type proc-macro");

        let default_ctx = Ctx { host: host.into(), sysroot: Some(sysroot.clone()), linker: ForgeLinker::Default, ..f.ctx.clone() };
        let lld_ctx = Ctx { linker: ForgeLinker::Lld, ..default_ctx.clone() };
        let sys_ctx = Ctx { linker: ForgeLinker::System { disable_rustc_lld: false }, ..default_ctx.clone() };

        let inv_bin = parse_invocation(&bin).unwrap();
        let inv_lib = parse_invocation(&lib).unwrap();
        let inv_pm = parse_invocation(&proc_macro).unwrap();

        // Without `rust-lld` in sysroot -> untouched.
        let mut extra = Vec::new();
        assert_eq!(default_windows_msvc_linker(&lld_ctx, &inv_bin, None, &mut extra), None);
        assert!(extra.is_empty());

        fs::create_dir_all(&bin_dir).unwrap();
        fs::write(bin_dir.join("rust-lld.exe"), b"fake rust-lld").unwrap();

        // Default and `system` stay on `link.exe` (untouched).
        assert_eq!(default_windows_msvc_linker(&default_ctx, &inv_bin, None, &mut extra), None);
        assert_eq!(default_windows_msvc_linker(&sys_ctx, &inv_bin, None, &mut extra), None);
        assert!(extra.is_empty());

        // Opt-in `FORGE_LINKER=lld` injects `-Clinker=rust-lld`, tags `forge:windows-lld-link`,
        // and sets up fallback to `link.exe`.
        let sel = select_windows_msvc_linker(&lld_ctx, &inv_bin, None).unwrap();
        assert_eq!(sel.flags, vec!["-Clinker=rust-lld".to_string()]);
        assert_eq!(sel.tag, "forge:windows-lld-link");
        let fb = sel.fallback.as_ref().expect("windows lld must have fallback");
        assert_eq!(fb.primary_name, "lld-link");
        assert_eq!(fb.fallback_name, "link.exe");
        assert!(fb.fallback_flags.is_empty());
        assert_eq!(fb.fallback_tag, None);

        // Proc-macros also get `-Clinker=rust-lld`; rlibs and explicit linkers stay untouched.
        assert_eq!(default_windows_msvc_linker(&lld_ctx, &inv_pm, None, &mut extra), Some("forge:windows-lld-link"));
        assert_eq!(extra, vec!["-Clinker=rust-lld".to_string()]);
        extra.clear();
        assert_eq!(default_windows_msvc_linker(&lld_ctx, &inv_lib, None, &mut extra), None);
        for explicit in ["-Clinker=link.exe", "-Clinker-flavor=msvc", "-Clinker-features=-lld"] {
            let exp_cmd = format!("{bin} {explicit}");
            let inv_exp = parse_invocation(&exp_cmd).unwrap();
            assert_eq!(default_windows_msvc_linker(&lld_ctx, &inv_exp, None, &mut extra), None, "{explicit}");
        }
        assert!(extra.is_empty());

        // Store key differentiates Windows `lld` vs `link.exe` on link units, not rlibs.
        let key_for = |ctx: &Ctx, inv: &Invocation| {
            let mut hashed = Vec::new();
            if let Some(sel) = select_host_linker(ctx, inv, None) {
                hashed.push(sel.tag);
            }
            level1_key(ctx, inv, "/p", &f.paths, &f.env, &hashed, true).0
        };
        assert_ne!(key_for(&lld_ctx, &inv_bin), key_for(&default_ctx, &inv_bin));
        assert_eq!(key_for(&lld_ctx, &inv_lib), key_for(&default_ctx, &inv_lib));
    }

    #[test]
    fn linker_fallback_cache_ttl_and_bounded_pruning() {
        let dir = store::test_dir("linker-fallback-cache");
        let marker = dir.join(format!("{LINKER_FALLBACK_PREFIX}0123456789abcdef01234567"));
        assert!(!has_fresh_linker_fallback_marker(&marker));
        write_linker_fallback_marker(&marker, "forge: wild link failed, retried with rust-lld\n");
        assert!(has_fresh_linker_fallback_marker(&marker));

        // Expired marker is ignored and deleted.
        let expired = dir.join(format!("{LINKER_FALLBACK_PREFIX}fedcba9876543210fedcba98"));
        fs::write(&expired, b"old\n").unwrap();
        let old_time = SystemTime::now() - LINKER_FALLBACK_TTL - std::time::Duration::from_secs(60);
        fs::File::options().write(true).open(&expired).unwrap().set_modified(old_time).unwrap();
        assert!(!has_fresh_linker_fallback_marker(&expired));
        assert!(!expired.exists());

        // Bounded pruning caps entries at MAX_LINKER_FALLBACK_ENTRIES and ignores unrelated files.
        let unrelated = dir.join("probe-keepme");
        fs::write(&unrelated, b"keep").unwrap();
        for i in 0..(MAX_LINKER_FALLBACK_ENTRIES + 10) {
            let p = dir.join(format!("{LINKER_FALLBACK_PREFIX}{i:024x}"));
            fs::write(&p, b"x").unwrap();
        }
        prune_linker_fallback_cache(&dir);
        let remaining = fs::read_dir(&dir)
            .unwrap()
            .flatten()
            .filter(|e| e.file_name().to_str().is_some_and(|n| n.starts_with(LINKER_FALLBACK_PREFIX)))
            .count();
        assert_eq!(remaining, MAX_LINKER_FALLBACK_ENTRIES);
        assert!(unrelated.exists());

        let _ = fs::remove_dir_all(&dir);
    }

    #[cfg(unix)]
    #[test]
    fn linker_fallback_retry_handles_wild_and_windows_lld_failures_and_caches_marker() {
        use std::os::unix::fs::PermissionsExt;

        let f = Fixture::new("linker-fallback-retry");
        let cache_dir = f.dir.join("cache");
        let log_file = f.dir.join("invocations.log");
        let script_path = f.dir.join("fake-rustc.sh");

        // Mock rustc: logs its arguments, fails with a link error when given
        // `-Clink-arg=-B/shim-wild` or `-Clinker=rust-lld`, and succeeds otherwise.
        let script = format!(
            "#!/bin/sh\n\
             echo \"$*\" >> \"{}\"\n\
             for a in \"$@\"; do\n\
               if [ \"$a\" = \"-Clink-arg=-B/shim-wild\" ]; then\n\
                 echo 'error: linking with `cc` failed: exit status: 1' >&2\n\
                 exit 1\n\
               fi\n\
               if [ \"$a\" = \"-Clinker=rust-lld\" ]; then\n\
                 echo 'error: linking with `rust-lld` failed: exit code: 1' >&2\n\
                 exit 1\n\
               fi\n\
               if [ \"$a\" = \"--fail-compile\" ]; then\n\
                 echo 'error[E0308]: mismatched types' >&2\n\
                 exit 1\n\
               fi\n\
               if [ \"$a\" = \"--fail-always-link\" ]; then\n\
                 echo 'error: linking with `cc` failed: exit status: 1' >&2\n\
                 exit 1\n\
               fi\n\
             done\n\
             exit 0\n",
            log_file.display()
        );
        fs::write(&script_path, script).unwrap();
        fs::set_permissions(&script_path, fs::Permissions::from_mode(0o755)).unwrap();

        let cmdline = f.cmdline().replace("--crate-type lib", "--crate-type bin");
        let inv = parse_invocation(&cmdline).unwrap();
        let store = Store::new(&f.ctx.store_root);
        let compiler = vec![script_path.to_string_lossy().into_owned()];
        let unit = Unit {
            llvm_only_marker: None,
            uses_forge: false,
            inline_retry: false,
            ctx: &f.ctx,
            inv: &inv,
            paths: &f.paths,
            store: &store,
            k1: "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef".into(),
            complete: true,
            build_script: None,
            sdkroot: None,
            clippy: false,
            incr: IncrementalPlan::default(),
            key_parts: None,
        };

        // 1. Linux GNU `wild` fails at link time -> retries once with `rust-lld` -> succeeds & writes marker.
        let wild_marker = linker_fallback_marker_path(&cache_dir, &unit.k1, &f.ctx, &inv, "forge:linux-linker=wild:0.4");
        let wild_fb = LinkerFallback {
            spec: LinkerFallbackSpec {
                primary_name: "wild",
                fallback_name: "rust-lld",
                primary_flags: vec!["-Clinker-features=-lld".into(), "-Clink-arg=-B/shim-wild".into()],
                fallback_flags: vec!["-Clink-arg=-B/sysroot/gcc-ld".into(), "-Clink-arg=-fuse-ld=lld".into()],
                primary_tag: "forge:linux-linker=wild:0.4".into(),
                fallback_tag: Some("forge:linux-rust-lld"),
            },
            marker_path: wild_marker.clone(),
        };
        let (res, outcome) = unit.compile_with_outcome(
            &compiler,
            &[],
            &wild_fb.spec.primary_flags,
            Some("test"),
            &HashMap::new(),
            Some(&wild_fb),
        );
        assert_eq!(res.code, 0);
        assert_eq!(outcome, store::InflightOutcome::Unshareable);
        assert!(has_fresh_linker_fallback_marker(&wild_marker));
        let lines: Vec<String> = fs::read_to_string(&log_file).unwrap().lines().map(String::from).collect();
        assert_eq!(lines.len(), 2);
        assert!(lines[0].contains("-Clink-arg=-B/shim-wild"));
        assert!(lines[1].contains("-Clink-arg=-fuse-ld=lld") && !lines[1].contains("-B/shim-wild"));

        // 1b. Next build sees the cached negative marker -> swaps straight to `rust-lld` without wasting a failing attempt!
        let _ = fs::remove_file(&log_file);
        let mut next_extra = wild_fb.spec.primary_flags.clone();
        let mut next_hashed = vec![wild_fb.spec.primary_tag.clone()];
        let next_fb = apply_linker_fallback_if_cached(
            wild_fb.spec.clone(),
            wild_marker.clone(),
            &mut next_extra,
            Some(&mut next_hashed),
        );
        assert!(next_fb.is_none());
        assert_eq!(next_extra, wild_fb.spec.fallback_flags);
        assert_eq!(next_hashed, vec!["forge:linux-rust-lld".to_string()]);
        let (res, _) = unit.compile_with_outcome(&compiler, &[], &next_extra, Some("test"), &HashMap::new(), next_fb.as_ref());
        assert_eq!(res.code, 0);
        let lines: Vec<String> = fs::read_to_string(&log_file).unwrap().lines().map(String::from).collect();
        assert_eq!(lines.len(), 1);
        assert!(lines[0].contains("-Clink-arg=-fuse-ld=lld"));

        // 2. Windows MSVC `lld-link` fails -> retries once with `link.exe` (empty flags) -> succeeds & writes marker.
        let _ = fs::remove_file(&log_file);
        let win_marker = linker_fallback_marker_path(&cache_dir, "abcdef0123456789abcdef0123456789", &f.ctx, &inv, "forge:windows-lld-link");
        let win_fb = LinkerFallback {
            spec: LinkerFallbackSpec {
                primary_name: "lld-link",
                fallback_name: "link.exe",
                primary_flags: vec!["-Clinker=rust-lld".into()],
                fallback_flags: Vec::new(),
                primary_tag: "forge:windows-lld-link".into(),
                fallback_tag: None,
            },
            marker_path: win_marker.clone(),
        };
        let (res, _) = unit.compile_with_outcome(
            &compiler,
            &[],
            &win_fb.spec.primary_flags,
            Some("test"),
            &HashMap::new(),
            Some(&win_fb),
        );
        assert_eq!(res.code, 0);
        assert!(has_fresh_linker_fallback_marker(&win_marker));
        let lines: Vec<String> = fs::read_to_string(&log_file).unwrap().lines().map(String::from).collect();
        assert_eq!(lines.len(), 2);
        assert!(lines[0].contains("-Clinker=rust-lld"));
        assert!(!lines[1].contains("-Clinker=rust-lld"));

        // 3. Non-linker compile error -> no retry, no marker.
        let _ = fs::remove_file(&log_file);
        let compile_err_marker = cache_dir.join(format!("{LINKER_FALLBACK_PREFIX}compileerr00000000000000"));
        let compile_fb = LinkerFallback { marker_path: compile_err_marker.clone(), ..wild_fb.clone() };
        let (res, outcome) = unit.compile_with_outcome(
            &compiler,
            &["--fail-compile".into()],
            &compile_fb.spec.primary_flags,
            Some("test"),
            &HashMap::new(),
            Some(&compile_fb),
        );
        assert_eq!(res.code, 1);
        assert_eq!(outcome, store::InflightOutcome::Failed);
        assert!(!compile_err_marker.exists());
        assert_eq!(fs::read_to_string(&log_file).unwrap().lines().count(), 1);

        // 4. Persistent link failure (fallback also fails) -> retries once, fails, writes NO marker.
        let _ = fs::remove_file(&log_file);
        let persist_marker = cache_dir.join(format!("{LINKER_FALLBACK_PREFIX}persist00000000000000000"));
        let persist_fb = LinkerFallback { marker_path: persist_marker.clone(), ..wild_fb };
        let (res, outcome) = unit.compile_with_outcome(
            &compiler,
            &["--fail-always-link".into()],
            &persist_fb.spec.primary_flags,
            Some("test"),
            &HashMap::new(),
            Some(&persist_fb),
        );
        assert_eq!(res.code, 1);
        assert_eq!(outcome, store::InflightOutcome::Failed);
        assert!(!persist_marker.exists());
        assert_eq!(fs::read_to_string(&log_file).unwrap().lines().count(), 2);
    }

    #[test]
    fn single_flight_key_differentiates_divergent_workspace_root_sources() {
        let f = Fixture::new("sf-key");
        let wt1_src = f.dir.join("wt1/src/lib.rs");
        let wt2_src = f.dir.join("wt2/src/lib.rs");
        let wt3_src = f.dir.join("wt3/src/lib.rs");
        fs::create_dir_all(wt1_src.parent().unwrap()).unwrap();
        fs::create_dir_all(wt2_src.parent().unwrap()).unwrap();
        fs::create_dir_all(wt3_src.parent().unwrap()).unwrap();
        fs::write(&wt1_src, b"pub fn v() -> u32 { 1 }\n").unwrap();
        fs::write(&wt2_src, b"pub fn v() -> u32 { 1 }\n").unwrap();
        fs::write(&wt3_src, b"pub fn v() -> u32 { 2 }\n").unwrap();

        let k1 = "a".repeat(64);
        let ws_paths = Paths {
            out_dir: f.paths.out_dir.clone(),
            target_dir: f.paths.target_dir.clone(),
            build_out: None,
            workspace: Some(Workspace {
                real: f.dir.to_string_lossy().into_owned(),
                spelled: f.dir.to_string_lossy().into_owned(),
                manifest_dir: f.dir.join("wt1").to_string_lossy().into_owned(),
            }),
            unmap_workspace: None,
        };

        let make_cmd = |src: &Path| {
            format!(
                "--crate-name demo --edition=2021 {} --crate-type lib --emit=dep-info,metadata,link --out-dir {}",
                src.display(),
                f.paths.out_dir
            )
        };
        let c1 = make_cmd(&wt1_src);
        let c2 = make_cmd(&wt2_src);
        let c3 = make_cmd(&wt3_src);
        let inv1 = parse_invocation(&c1).unwrap();
        let inv2 = parse_invocation(&c2).unwrap();
        let inv3 = parse_invocation(&c3).unwrap();

        let sf1 = single_flight_key(&k1, &inv1, &ws_paths);
        let sf2 = single_flight_key(&k1, &inv2, &ws_paths);
        let sf3 = single_flight_key(&k1, &inv3, &ws_paths);

        assert_eq!(sf1.len(), 64);
        assert!(sf1.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f')));
        assert_eq!(sf1, sf2, "identical workspace root sources must share single-flight key");
        assert_ne!(sf1, sf3, "divergent workspace root sources must get distinct single-flight keys");
        assert_ne!(sf1, k1, "workspace single-flight key must incorporate root source bytes");

        // Non-workspace crate (e.g. registry dependency) keeps k1 directly.
        let reg_sf = single_flight_key(&k1, &inv1, &f.paths);
        assert_eq!(reg_sf, k1);
    }

    #[test]
    fn forge_store_incremental_opt_in_parsing_and_key_exclusion() {
        assert!(!tracks_env("FORGE_STORE_INCREMENTAL"));
        assert!(!tracks_env("FORGE_STORE_INCR_MAX_SIZE"));
        for on in ["1", "true", "TRUE", "True", "yes", "YES", "on", "ON", " 1 ", " true "] {
            assert!(parse_bool_opt_in(on), "expected opt-in for {on:?}");
        }
        for off in ["", "0", "false", "FALSE", "no", "off", "2", "anything"] {
            assert!(!parse_bool_opt_in(off), "expected opt-out for {off:?}");
        }
    }

    #[test]
    fn stable_llvm_never_enables_remap_cwd_prefix_or_rustc_bootstrap() {
        let f = Fixture::new("stable-llvm-no-bootstrap");
        let stable_ctx = Ctx {
            rustc_bootstrap: true,
            rustc_nightly: false,
            allow_unstable_remap: true,
            ..f.ctx.clone()
        };
        let nightly_ctx = Ctx {
            rustc_bootstrap: false,
            rustc_nightly: true,
            allow_unstable_remap: true,
            ..f.ctx.clone()
        };
        // Stable + `--llvm` (`uses_forge == false`): NEVER enables `-Zremap-cwd-prefix`.
        assert!(!stable_ctx.can_use_remap_cwd_prefix(false));
        // Stable + Forge plugin (`uses_forge == true` and `rustc_bootstrap == true`): allowed.
        assert!(stable_ctx.can_use_remap_cwd_prefix(true));
        // Stable + Forge plugin when bootstrap is off: disallowed.
        let stable_no_boot = Ctx { rustc_bootstrap: false, ..stable_ctx.clone() };
        assert!(!stable_no_boot.can_use_remap_cwd_prefix(true));
        // Nightly: allowed for both Forge and `--llvm` without RUSTC_BOOTSTRAP.
        assert!(nightly_ctx.can_use_remap_cwd_prefix(false));
        assert!(nightly_ctx.can_use_remap_cwd_prefix(true));
        // Disallowed when front-end did not grant unstable remap.
        let disallowed = Ctx { allow_unstable_remap: false, ..nightly_ctx.clone() };
        assert!(!disallowed.can_use_remap_cwd_prefix(true));
        // `-Zthreads` follows `RUSTC_BOOTSTRAP` the same way: on stable, only
        // the units Forge compiles, which have it for the backend already.
        assert!(!stable_ctx.can_use_frontend_threads(false));
        assert!(stable_ctx.can_use_frontend_threads(true));
        assert!(!stable_no_boot.can_use_frontend_threads(true));
        assert!(nightly_ctx.can_use_frontend_threads(false));
        assert!(nightly_ctx.can_use_frontend_threads(true));
    }

    /// The `-Zthreads` and `RUSTC_BOOTSTRAP` each unit's rustc gets.
    #[cfg(unix)]
    #[test]
    fn stable_frontend_threads_only_where_forge_sets_rustc_bootstrap() {
        let mut f = Fixture::new("stable-frontend-threads");
        f.ctx.no_store = true;
        f.ctx.threads = Some("4".into());
        f.ctx.llvm_threads = Some("4".into());
        f.ctx.adaptive_threads = Some(AdaptiveThreads::MinBytes(SMALL_CRATE_SOURCE));
        let stable = Ctx { rustc_nightly: false, rustc_bootstrap: true, ..f.ctx.clone() };
        let seen = f.dir.join("seen.txt");
        let compiler = vec!["/bin/sh".to_string()];
        let script = format!("printf '%s\\n' \"RUSTC_BOOTSTRAP=${{RUSTC_BOOTSTRAP-}}\" \"$@\" > '{}'", seen.display());
        let marker = f.dir.join("llvm.marker");
        let run = |ctx: &Ctx, cmd: &str, forge: bool| -> (String, Vec<String>) {
            let _ = fs::remove_file(&seen);
            let expanded = args(cmd);
            let rargs: Vec<String> = ["-c".into(), script.clone(), "sh".into()].into_iter().chain(expanded.iter().cloned()).collect();
            let inv = Invocation::parse(expanded.iter().map(String::as_str)).unwrap();
            let code = run_unit(ctx, &inv, &compiler, &rargs, &expanded, forge.then_some(marker.as_path()), false, None, false).code;
            assert_eq!(code, 0, "{cmd}");
            let text = fs::read_to_string(&seen).unwrap();
            let mut lines = text.lines().map(str::to_owned);
            let bootstrap = lines.next().unwrap();
            (bootstrap, lines.filter(|a| a.starts_with("-Zthreads")).collect())
        };
        let big = f.cmdline();
        let boot = |v: &str| format!("RUSTC_BOOTSTRAP={v}");
        // Forge adds nothing to what the tests were started with.
        let inherited = std::env::var("RUSTC_BOOTSTRAP").unwrap_or_default();
        // A unit Forge compiles on stable: `RUSTC_BOOTSTRAP=1` for the
        // backend, and the build's threads with it.
        assert_eq!(run(&stable, &big, true), (boot("1"), vec!["-Zthreads=4".to_string()]));
        // A unit LLVM compiles on stable: neither, whatever the front-end said.
        assert_eq!(run(&stable, &big, false), (boot(&inherited), vec![]));
        // A check (metadata only) on stable: neither.
        let check = big.replace("--emit=dep-info,metadata,link", "--emit=dep-info,metadata");
        assert_eq!(run(&stable, &check, false), (boot(&inherited), vec![]));
        // A crate with less than 150 kB of source keeps one thread (#1235).
        let small = f.dir.join("small/src/lib.rs");
        fs::create_dir_all(small.parent().unwrap()).unwrap();
        fs::write(&small, "pub fn f() {}\n").unwrap();
        let small_cmd = big.replace("/reg/foo-1.2.3/src/lib.rs", small.to_str().unwrap());
        assert_eq!(run(&stable, &small_cmd, true), (boot("1"), vec![]));
        // Without `__FORGE_RUSTC_BOOTSTRAP` (`RUSTC_BOOTSTRAP=-1` clears it,
        // and the threads, in `Ctx::from_env`): no `-Zthreads` either.
        let no_bootstrap = Ctx { rustc_bootstrap: false, ..stable.clone() };
        assert_eq!(run(&no_bootstrap, &big, true).1, Vec::<String>::new());
        // Nightly: every unit, without `RUSTC_BOOTSTRAP`.
        let nightly = Ctx { rustc_nightly: true, rustc_bootstrap: false, ..f.ctx.clone() };
        assert_eq!(run(&nightly, &big, false), (boot(&inherited), vec!["-Zthreads=4".to_string()]));
        assert_eq!(run(&nightly, &big, true), (boot(&inherited), vec!["-Zthreads=4".to_string()]));
    }

    /// #1346: with `FORGE_STORE_INCREMENTAL=1` and `CARGO_TARGET_DIR` outside
    /// the workspace (no relative `--out-dir`, so no `-Zremap-cwd-prefix`), a
    /// cold miss still warms the checkout's own incremental directory, and
    /// nothing of that session (which names the checkout) enters the store.
    #[test]
    fn incremental_plan_warms_a_local_session_with_an_outside_target_dir() {
        let incr = Path::new("/shared/target/debug/incremental");
        let budget = store::DEFAULT_INCR_MAX_BYTES;
        let outside = IncrementalPlan::new(Some(incr), true, false, false, budget, None);
        assert_eq!(outside.cargo_dir, Some(incr));
        assert!(outside.fresh_on_miss);
        assert!(!outside.store_session && !outside.stage_pending && !outside.materialize_pending);
        assert!(outside.rel_out_dir.is_none());

        // A workspace-relative `--out-dir`: the portable session as before.
        let rel = Some(("target/debug/deps", "/ws/target/debug/deps"));
        let inside = IncrementalPlan::new(Some(incr), true, false, true, budget, rel);
        assert!(inside.fresh_on_miss && inside.store_session && inside.stage_pending);
        assert!(!inside.materialize_pending);
        assert_eq!(inside.rel_out_dir, rel);

        // Zero incremental budget disables pack caching and pending pointers while preserving local warming.
        let zero_budget = IncrementalPlan::new(Some(incr), true, false, true, 0, rel);
        assert!(zero_budget.fresh_on_miss);
        assert!(!zero_budget.store_session && !zero_budget.stage_pending && !zero_budget.materialize_pending);

        // Warm edits only consume pointers a portable session staged.
        let warm_inside = IncrementalPlan::new(Some(incr), false, true, true, budget, rel);
        assert!(warm_inside.materialize_pending);
        assert!(!warm_inside.fresh_on_miss && !warm_inside.store_session && !warm_inside.stage_pending);
        let warm_outside = IncrementalPlan::new(Some(incr), false, true, false, budget, None);
        assert!(!warm_outside.materialize_pending && !warm_outside.fresh_on_miss);
        assert!(!warm_outside.store_session && !warm_outside.stage_pending);

        // `FORGE_STORE_INCREMENTAL=0`: no unit takes part, wherever the
        // target directory is.
        for (use_cwd_remap, rel_out_dir) in [(false, None), (true, rel)] {
            let off = IncrementalPlan::new(Some(incr), false, false, use_cwd_remap, budget, rel_out_dir);
            assert!(!off.fresh_on_miss && !off.store_session && !off.stage_pending && !off.materialize_pending);
        }
    }

    #[test]
    fn incremental_warming_defaults_on_locally_and_off_in_ci() {
        let budget = store::DEFAULT_INCR_MAX_BYTES;
        let resolve = |uses_forge: bool, max_bytes: u64, env: &[(&str, &str)]| {
            resolve_incremental_warming(uses_forge, max_bytes, |name| {
                env.iter().find_map(|(k, v)| (*k == name).then(|| OsString::from(v)))
            })
        };

        // Unset locally with budget > 0: portable zstd pack caching is default ON.
        assert_eq!(resolve(true, budget, &[]), (true, true));
        assert_eq!(resolve(false, budget, &[]), (true, true));

        // Unset locally with budget == 0: store pack caching is disabled; Forge keeps local warming.
        assert_eq!(resolve(true, 0, &[]), (true, false));
        assert_eq!(resolve(false, 0, &[]), (false, false));

        // Unset with falsy CI vars still counts as local.
        assert_eq!(resolve(true, budget, &[("CI", "false")]), (true, true));
        assert_eq!(resolve(true, budget, &[("CI", "0")]), (true, true));
        assert_eq!(resolve(true, budget, &[("CI", "")]), (true, true));

        // Unset in CI: default warming and pack caching stay off for both backends.
        for ci in [("CI", "true"), ("CI", "1"), ("GITHUB_ACTIONS", "true"), ("GITLAB_CI", "true")] {
            assert_eq!(resolve(true, budget, &[ci]), (false, false), "ci={ci:?}");
            assert_eq!(resolve(false, budget, &[ci]), (false, false), "ci={ci:?}");
        }

        // Explicit opt-out disables warming and pack caching everywhere (any non-true value).
        for off in ["0", "false", "no", "off", ""] {
            assert_eq!(resolve(true, budget, &[("FORGE_STORE_INCREMENTAL", off)]), (false, false), "off={off:?}");
            assert_eq!(resolve(false, budget, &[("FORGE_STORE_INCREMENTAL", off)]), (false, false), "llvm+off={off:?}");
        }

        // Explicit opt-in enables portable session caching even in CI and with LLVM (when budget > 0),
        // and respects `incr_max_size == 0` disabling pack caching.
        for on in ["1", "true", "TRUE", "yes", "on"] {
            assert_eq!(resolve(true, budget, &[("FORGE_STORE_INCREMENTAL", on)]), (true, true), "on={on:?}");
            assert_eq!(
                resolve(true, budget, &[("FORGE_STORE_INCREMENTAL", on), ("CI", "true")]),
                (true, true),
                "ci+on={on:?}"
            );
            assert_eq!(
                resolve(true, budget, &[("FORGE_STORE_INCREMENTAL", on), ("GITHUB_ACTIONS", "true")]),
                (true, true),
                "gha+on={on:?}"
            );
            assert_eq!(
                resolve(false, budget, &[("FORGE_STORE_INCREMENTAL", on), ("CI", "true")]),
                (true, true),
                "llvm+ci+on={on:?}"
            );
            assert_eq!(
                resolve(true, 0, &[("FORGE_STORE_INCREMENTAL", on)]),
                (false, false),
                "zero-budget+on={on:?}"
            );
        }
    }

    #[test]
    fn warm_unmap_workspace_restores_paths_without_affecting_keys() {
        let plain = Paths {
            target_dir: "/t".into(),
            out_dir: "/t/debug/deps".into(),
            build_out: None,
            workspace: None,
            unmap_workspace: None,
        };
        let warm = Paths {
            unmap_workspace: Some("/w/one".into()),
            ..plain
        };
        // Diagnostics (rendered and JSON) and dep-info unmap `/forge-workspace`.
        assert_eq!(warm.unmap(" --> /forge-workspace/src/included.rs:1:26"), " --> /w/one/src/included.rs:1:26");
        assert_eq!(
            warm.unmap(r#"{"spans":[{"file_name":"/forge-workspace/src/included.rs"}]}"#),
            r#"{"spans":[{"file_name":"/w/one/src/included.rs"}]}"#
        );
        assert_eq!(
            warm.unmap_depinfo("/t/debug/deps/libx.d: /forge-workspace/src/included.rs\n\n/forge-workspace/src/included.rs:\n"),
            "/t/debug/deps/libx.d: /w/one/src/included.rs\n\n/w/one/src/included.rs:\n"
        );
        // Key normalization and store templating stay unchanged (`workspace` is None).
        assert_eq!(warm.norm_workspace("/w/one/src/lib.rs"), "/w/one/src/lib.rs");
        assert_eq!(warm.norm_input("/w/one/src/lib.rs"), "/w/one/src/lib.rs");
        assert!(warm.resolve_input("$WORKSPACE/src/lib.rs").is_none());
        assert_eq!(warm.to_template("/w/one/src/lib.rs").unwrap(), "/w/one/src/lib.rs");
    }

    #[test]
    #[cfg(target_os = "macos")]
    fn macos_oso_prefix_keeps_target_dir_for_in_workspace_links_and_omits_warm() {
        let dir = std::env::temp_dir().join(format!("forge-macos-oso-prefix-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let ws_root = dir.join("ws");
        let subdir = ws_root.join("crates/app");
        let target_in = ws_root.join("target");
        let target_alt = ws_root.join("target-alt");
        let target_out = dir.join("outside-target");
        for p in [&subdir, &target_in, &target_alt, &target_out] {
            fs::create_dir_all(p).unwrap();
        }
        let ws_real = ws_root.canonicalize().unwrap();
        let ws = Workspace {
            real: ws_real.to_str().unwrap().to_owned(),
            spelled: ws_root.to_str().unwrap().to_owned(),
            manifest_dir: subdir.to_str().unwrap().to_owned(),
        };

        let debug_bin_line = format!(
            "--crate-name app --crate-type bin --emit=dep-info,link -C debuginfo=2 --out-dir {}/debug/deps src/main.rs",
            target_in.display()
        );
        let debug_bin = parse_invocation(&debug_bin_line).unwrap();
        // In-workspace target at root: strips `.`, keys `forge:oso-rel=target`.
        assert_eq!(
            macos_oso_prefix(&debug_bin, false, Some(target_in.to_str().unwrap()), Some(&ws), &ws_real, None),
            Some(("-Clink-arg=-Wl,-oso_prefix,.".into(), Some("forge:oso-rel=target".into())))
        );
        // Custom in-workspace target-alt: distinct `forge:oso-rel=target-alt` key.
        assert_eq!(
            macos_oso_prefix(&debug_bin, false, Some(target_alt.to_str().unwrap()), Some(&ws), &ws_real, None),
            Some(("-Clink-arg=-Wl,-oso_prefix,.".into(), Some("forge:oso-rel=target-alt".into())))
        );
        // Subdirectory CWD: strips canonical workspace root explicitly.
        assert_eq!(
            macos_oso_prefix(&debug_bin, false, Some(target_in.to_str().unwrap()), Some(&ws), &subdir, None),
            Some((format!("-Clink-arg=-Wl,-oso_prefix,{}/", ws.real), Some("forge:oso-rel=target".into())))
        );
        // Non-relocated build (workspace=None) with target inside cwd: strips `.`.
        assert_eq!(
            macos_oso_prefix(&debug_bin, false, Some(target_in.to_str().unwrap()), None, &ws_real, None),
            Some(("-Clink-arg=-Wl,-oso_prefix,.".into(), Some("forge:oso-rel=target".into())))
        );
        // External CARGO_TARGET_DIR: strips target_dir with no oso-rel key tag.
        assert_eq!(
            macos_oso_prefix(&debug_bin, false, Some(target_out.to_str().unwrap()), Some(&ws), &ws_real, None),
            Some((format!("-Clink-arg=-Wl,-oso_prefix,{}/", target_out.display()), None))
        );
        // Stripped --release link: strips `.` without oso-rel key tag so it shares across external targets.
        let release_bin_line = format!(
            "--crate-name app --crate-type bin --emit=dep-info,link -C opt-level=3 -C strip=debuginfo --out-dir {}/release/deps src/main.rs",
            target_in.display()
        );
        let release_bin = parse_invocation(&release_bin_line).unwrap();
        assert_eq!(
            macos_oso_prefix(&release_bin, false, Some(target_in.to_str().unwrap()), Some(&ws), &ws_real, None),
            Some(("-Clink-arg=-Wl,-oso_prefix,.".into(), None))
        );
        // Warm incremental link: omitted completely (keeps absolute N_OSO paths).
        let warm_bin_line = format!(
            "--crate-name app --crate-type bin --emit=dep-info,link -C debuginfo=2 -C incremental={}/debug/incremental --out-dir {}/debug/deps src/main.rs",
            target_in.display(),
            target_in.display()
        );
        let warm_bin = parse_invocation(&warm_bin_line).unwrap();
        assert_eq!(warm_bin.uncacheable, Some("incremental"));
        assert_eq!(
            macos_oso_prefix(&warm_bin, false, Some(target_in.to_str().unwrap()), Some(&ws), &ws_real, None),
            None
        );
        // Non-link rlib and proc-macro: omitted.
        let rlib_line = format!(
            "--crate-name base --crate-type lib --emit=dep-info,metadata,link -C debuginfo=2 --out-dir {}/debug/deps src/lib.rs",
            target_in.display()
        );
        let rlib = parse_invocation(&rlib_line).unwrap();
        assert_eq!(macos_oso_prefix(&rlib, false, Some(target_in.to_str().unwrap()), Some(&ws), &ws_real, None), None);
        let proc_macro_line = format!(
            "--crate-name pm --crate-type proc-macro --emit=dep-info,link --out-dir {}/debug/deps src/lib.rs",
            target_in.display()
        );
        let proc_macro = parse_invocation(&proc_macro_line).unwrap();
        assert_eq!(macos_oso_prefix(&proc_macro, false, Some(target_in.to_str().unwrap()), Some(&ws), &ws_real, None), None);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn warm_portable_incremental_matches_cold_checkout_remap_gate() {
        // `Invocation::parse` requires an absolute `--out-dir`.
        let out_dir = if cfg!(windows) { r"C:\t\debug\deps" } else { "/t/debug/deps" };
        let unix_args = [
            "--crate-name", "foo", "--target", "x86_64-unknown-linux-gnu", "--out-dir", out_dir, "src/lib.rs",
        ];
        let unix_inv = Invocation::parse(unix_args).unwrap();
        let msvc_args = [
            "--crate-name", "foo", "--target", "x86_64-pc-windows-msvc", "--out-dir", out_dir, "src/lib.rs",
        ];
        let msvc_inv = Invocation::parse(msvc_args).unwrap();
        let safe_out = (out_dir.to_string(), "/forge-out-dir/foo".to_string());

        // Warm primary package with template-safe `OUT_DIR` (`build.rs`) is gated off just like cold.
        assert!(checkout_remaps(&unix_inv, Some(&safe_out), true, true)[1].is_some());
        // Non-workspace dependency with spaces in `OUT_DIR` still remaps `OUT_DIR`.
        let spaced_out = (format!("{out_dir} with space"), "/forge-out-dir/foo".to_string());
        assert_eq!(
            checkout_remaps(&unix_inv, Some(&spaced_out), false, false)[1].as_deref(),
            Some(format!("--remap-path-prefix={out_dir} with space=/forge-out-dir/foo").as_str())
        );
        // Template-unsafe `OUT_DIR` is not remapped on cold builds, so it does not gate warm either.
        for bad in ["$bad", "#bad", "\"bad", ": bad"] {
            let unsafe_out = (format!("{out_dir}{bad}"), "/forge-out-dir/foo".to_string());
            assert_eq!(checkout_remaps(&unix_inv, Some(&unsafe_out), true, true), [None, None]);
        }
        // Warm primary package on MSVC is gated off just like cold.
        assert!(checkout_remaps(&msvc_inv, None, true, true)[0].is_some());
        // Plain warm primary package without `OUT_DIR` on Unix stays eligible.
        assert_eq!(checkout_remaps(&unix_inv, None, true, true), [None, None]);
        assert_eq!(checkout_remaps(&msvc_inv, Some(&safe_out), false, true), [None, None]);
    }

    #[test]
    fn relative_out_dir_and_expansion_helpers() {
        let dir = store::test_dir("rel-out-dir");
        let ws = dir.join("ws");
        let out = ws.join("target/debug/deps");
        fs::create_dir_all(&out).unwrap();
        assert_eq!(relative_out_dir(&ws, &out), Some("target/debug/deps".into()));
        let outside = dir.join("other-target/debug/deps");
        fs::create_dir_all(&outside).unwrap();
        assert_eq!(relative_out_dir(&ws, &outside), None);

        let orig = args("--crate-name foo --out-dir /abs/ws/target/debug/deps src/lib.rs");
        assert_eq!(
            rewrite_out_dir_arg(&orig, "target/debug/deps"),
            Some(args("--crate-name foo --out-dir target/debug/deps src/lib.rs"))
        );
        let eq_orig = args("--crate-name foo --out-dir=/abs/ws/target/debug/deps src/lib.rs");
        assert_eq!(
            rewrite_out_dir_arg(&eq_orig, "target/debug/deps"),
            Some(args("--crate-name foo --out-dir=target/debug/deps src/lib.rs"))
        );

        let art = br#"{"$message_type":"artifact","artifact":"target/debug/deps/libfoo-1.rmeta","emit":"metadata"}"#;
        let expanded = expand_rel_out_dir_in_artifact(art, "target/debug/deps", "/abs/ws/target/debug/deps").unwrap();
        assert_eq!(
            String::from_utf8(expanded).unwrap(),
            r#"{"$message_type":"artifact","artifact":"/abs/ws/target/debug/deps/libfoo-1.rmeta","emit":"metadata"}"#
        );

        let dep = "target/debug/deps/libfoo-1.rlib: crates/foo/src/lib.rs\n\ncrates/foo/src/lib.rs:\n# comment\n";
        assert_eq!(
            expand_rel_out_dir_in_depinfo(dep, "target/debug/deps", "/abs/ws/target/debug/deps"),
            "/abs/ws/target/debug/deps/libfoo-1.rlib: crates/foo/src/lib.rs\n\ncrates/foo/src/lib.rs:\n# comment\n"
        );

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn incremental_session_capture_skips_locks_working_and_leaks_and_installs_cleanly() {
        let dir = store::test_dir("capture-incr");
        let fresh = dir.join("fresh");
        let crate_dir = "foo-1r88w697il4xo";
        let session_dir = "s-1000-2000-abcdef";
        let session_path = fresh.join(crate_dir).join(session_dir);
        fs::create_dir_all(&session_path).unwrap();
        fs::write(session_path.join("dep-graph.bin"), b"clean-dep-graph").unwrap();
        fs::write(session_path.join("query-cache.bin"), b"clean-query-cache").unwrap();
        fs::write(session_path.join("stale.lock"), b"ignored-lock").unwrap();
        fs::create_dir_all(session_path.join("s-1000-2000-working")).unwrap();
        fs::write(session_path.join("s-1000-2000-working/tmp.bin"), b"ignored-working").unwrap();
        // Sibling lockfile and working dir in crate_dir must not confuse locate_finalized_session.
        fs::write(fresh.join(crate_dir).join("s-1000-2000.lock"), b"").unwrap();
        fs::create_dir_all(fresh.join(crate_dir).join("s-9999-9999-working")).unwrap();

        let (found_crate, found_session, found_path) = locate_finalized_session(&fresh).unwrap();
        assert_eq!(found_crate, crate_dir);
        assert_eq!(found_session, session_dir);
        assert_eq!(found_path, session_path);

        let store = Store::open(&dir.join("store")).unwrap();
        let captured = collect_incremental_session_for_store(
            &store,
            &found_crate,
            &found_session,
            &found_path,
            &fresh,
            store::DEFAULT_INCR_MAX_BYTES,
            0,
            |_| false,
        )
        .unwrap();
        assert_eq!(captured.pack.file_count, 2);
        assert_eq!(
            captured.pack.raw_bytes,
            (b"clean-dep-graph".len() + b"clean-query-cache".len()) as u64
        );
        drop(captured);

        // A path leak in any session file rejects storing the incremental session.
        assert!(
            collect_incremental_session_for_store(
                &store,
                &found_crate,
                &found_session,
                &found_path,
                &fresh,
                store::DEFAULT_INCR_MAX_BYTES,
                b"clean-query".len(),
                |data| contains(data, b"clean-query"),
            )
            .is_none()
        );

        // Installing moves the session into real_incr_dir with its empty .lock file.
        let real_incr = dir.join("real-incr");
        install_fresh_session(&real_incr, &found_crate, &found_session, &found_path);
        assert!(real_incr.join(crate_dir).join(session_dir).join("dep-graph.bin").is_file());
        assert!(real_incr.join(crate_dir).join("s-1000-2000.lock").is_file());

        // Installing again does not clobber the existing finalized session.
        let second_path = dir.join("second-session");
        fs::create_dir_all(&second_path).unwrap();
        fs::write(second_path.join("dep-graph.bin"), b"second").unwrap();
        install_fresh_session(&real_incr, crate_dir, "s-3000-4000-fedcba", &second_path);
        assert!(!real_incr.join(crate_dir).join("s-3000-4000-fedcba").exists());

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn unit_restore_stages_pending_ptr_and_materializes_lazily_with_graceful_degradation() {
        let f = Fixture::new("restore-lazy-incr");
        let cmd = f.cmdline();
        let inv = parse_invocation(&cmd).unwrap();
        let store = Store::open(&f.ctx.store_root).unwrap();
        let rlib = inv.out_dir.join("libfoo-abc.rlib");
        fs::write(&rlib, b"good-rlib").unwrap();
        let rlib_sha = hash::hex_of(b"good-rlib");
        store.ingest_file(&rlib, &rlib_sha).unwrap();
        fs::remove_file(&rlib).unwrap();

        let dep_sha = store.ingest_bytes(b"dep-graph").unwrap();
        let k1 = "a".repeat(64);
        let k2 = "b".repeat(64);
        let m = Manifest {
            crate_name: "foo".into(),
            outputs: vec![Output { rel: "libfoo-abc.rlib".into(), sha: rlib_sha, size: 9, exec: false }],
            stderr: store.ingest_replay(b"").unwrap(),
            ..Manifest::default()
        };
        let session = store::IncrementalSession {
            crate_dir: "foo-1abc".into(),
            session_dir: "s-1000-2000-abcdef".into(),
            payload: store::IncrementalPayload::V1(vec![store::IncrementalFile {
                name: "dep-graph.bin".into(),
                sha: dep_sha,
                size: 9,
            }]),
        };
        store.write_manifest(&k1, &k2, &m).unwrap();
        store.write_incremental(&k1, &k2, &session).unwrap();

        let manifest_path = f.ctx.store_root.join("v2/units/aa").join(&k1).join(&k2);
        let incr_dir = f.dir.join("proj/target/release/incremental");
        let unit = Unit {
            llvm_only_marker: None,
            uses_forge: false,
            inline_retry: false,
            ctx: &f.ctx,
            inv: &inv,
            paths: &f.paths,
            store: &store,
            k1: k1.clone(),
            complete: true,
            sdkroot: None,
            clippy: false,
            incr: IncrementalPlan { cargo_dir: Some(&incr_dir), stage_pending: true, ..IncrementalPlan::default() },
            build_script: None,
            key_parts: None,
        };
        // 1. Cold store hit restores compiled output and stages ONLY a tiny pointer file (lazy).
        assert!(unit.restore(&k1, &manifest_path, &m).unwrap());
        assert_eq!(fs::read(&rlib).unwrap(), b"good-rlib");
        assert!(!store::has_finalized_incremental_session(&incr_dir.join("foo-1abc")));
        let ptr_path = pending_ptr_path(&incr_dir, &inv.output_stem()).unwrap();
        assert!(ptr_path.is_file(), "expected lazy pending pointer at {}", ptr_path.display());

        // 2. Warm edit consumes pointer and materializes the finalized session + sibling .lock.
        assert!(materialize_pending_incremental(&store, &incr_dir, &inv.output_stem()));
        assert!(!ptr_path.exists(), "pointer must be consumed on warm edit");
        assert!(store::has_finalized_incremental_session(&incr_dir.join("foo-1abc")));
        assert!(incr_dir.join("foo-1abc/s-1000-2000.lock").is_file());

        // 3. Missing optional incremental blob degrades gracefully without failing unit restore.
        let missing_sha = "9".repeat(64);
        let broken_session = store::IncrementalSession {
            crate_dir: "foo-missing".into(),
            session_dir: "s-1000-2000-abcdef".into(),
            payload: store::IncrementalPayload::V1(vec![store::IncrementalFile {
                name: "dep-graph.bin".into(),
                sha: missing_sha,
                size: 10,
            }]),
        };
        let k2_bad = "c".repeat(64);
        store.write_manifest(&k1, &k2_bad, &m).unwrap();
        store.write_incremental(&k1, &k2_bad, &broken_session).unwrap();
        let bad_manifest_path = f.ctx.store_root.join("v2/units/aa").join(&k1).join(&k2_bad);
        let incr_dir2 = f.dir.join("proj2/target/release/incremental");
        let unit2 = Unit {
            incr: IncrementalPlan { cargo_dir: Some(&incr_dir2), stage_pending: true, ..IncrementalPlan::default() },
            ..unit
        };
        assert!(unit2.restore(&k1, &bad_manifest_path, &m).unwrap());
        assert_eq!(fs::read(&rlib).unwrap(), b"good-rlib");
        assert!(!materialize_pending_incremental(&store, &incr_dir2, &inv.output_stem()));
        assert!(!store::has_finalized_incremental_session(&incr_dir2.join("foo-missing")));

        // 4. V2 solid-zstd pack lazy restore touches v2/incr/ mtime on BOTH HIT and Edit 1.
        let src_file = f.dir.join("v2-dep-graph.bin");
        fs::write(&src_file, b"v2-solid-zstd-dep-graph-data").unwrap();
        let staged = store
            .stage_incremental_pack(
                "foo-v2",
                "s-2000-3000-abcdef",
                &[("dep-graph.bin".into(), src_file, 28)],
                16 << 20,
                0,
                |_| false,
            )
            .unwrap()
            .unwrap();
        let k2_v2 = "d".repeat(64);
        store.write_manifest(&k1, &k2_v2, &m).unwrap();
        assert!(store.write_incremental_pack(&k1, &k2_v2, staged).unwrap());
        let v2_incr_record = store.incr_path(&k1, &k2_v2);
        let old_time = SystemTime::now() - std::time::Duration::from_secs(600);
        fs::File::options().write(true).open(&v2_incr_record).unwrap().set_modified(old_time).unwrap();

        let v2_manifest_path = f.ctx.store_root.join("v2/units/aa").join(&k1).join(&k2_v2);
        let incr_dir3 = f.dir.join("proj3/target/release/incremental");
        let unit3 = Unit {
            incr: IncrementalPlan { cargo_dir: Some(&incr_dir3), stage_pending: true, ..IncrementalPlan::default() },
            ..unit2
        };
        assert!(unit3.restore(&k1, &v2_manifest_path, &m).unwrap());
        let hit_mtime = fs::metadata(&v2_incr_record).unwrap().modified().unwrap();
        assert!(hit_mtime > old_time, "store HIT must refresh v2/incr/ LRU mtime");
        assert!(!store::has_finalized_incremental_session(&incr_dir3.join("foo-v2")));

        // Backdate again before Edit 1 materialization and verify materialize refreshes mtime too.
        fs::File::options().write(true).open(&v2_incr_record).unwrap().set_modified(old_time).unwrap();
        assert!(materialize_pending_incremental(&store, &incr_dir3, &inv.output_stem()));
        let edit_mtime = fs::metadata(&v2_incr_record).unwrap().modified().unwrap();
        assert!(edit_mtime > old_time, "Edit 1 materialization must refresh v2/incr/ LRU mtime");
        assert_eq!(
            fs::read(incr_dir3.join("foo-v2/s-2000-3000-abcdef/dep-graph.bin")).unwrap(),
            b"v2-solid-zstd-dep-graph-data"
        );
    }

    #[test]
    fn s3_env_vars_are_not_hashed_and_target_cpu_native_is_detected() {
        for name in [
            "FORGE_STORE_S3_BUCKET",
            "FORGE_STORE_S3_REGION",
            "FORGE_STORE_S3_ENDPOINT",
            "FORGE_STORE_S3_PREFIX",
            "FORGE_STORE_S3_PATH_STYLE",
            "FORGE_STORE_S3_READ_ONLY",
            "FORGE_STORE_S3_ALLOW_HTTP",
            "FORGE_STORE_S3_TIMEOUT_SECS",
            "FORGE_STORE_S3_ACCESS_KEY_ID",
            "FORGE_STORE_S3_SECRET_ACCESS_KEY",
            "FORGE_STORE_S3_SESSION_TOKEN",
        ] {
            assert!(!tracks_env(name), "{name} must never enter cache keys");
        }
        // AWS_* is also not unconditionally tracked in k1 (only tracked in k2
        // when rustc explicitly emits `# env-dep:AWS_*` via env!/option_env!).
        for name in ["AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY", "AWS_SESSION_TOKEN", "AWS_REGION", "AWS_DEFAULT_REGION"] {
            assert!(!tracks_env(name), "{name} should not enter k1 unconditionally");
        }

        let out_dir = if cfg!(windows) { r"C:\tmp\out" } else { "/tmp/out" };
        let is_native = |extra: &[&str]| {
            let mut args = vec!["--crate-name", "demo", "--emit=dep-info,link", "--out-dir", out_dir, "src/lib.rs"];
            args.extend_from_slice(extra);
            Invocation::parse(args).unwrap().is_target_cpu_native()
        };
        assert!(!is_native(&[]));
        assert!(!is_native(&["-C", "target-cpu=x86-64-v3"]));
        assert!(is_native(&["-C", "target-cpu=native"]));
        assert!(is_native(&["-C", "target_cpu=native"]));
        assert!(is_native(&["-Ctarget-cpu=native"]));
        assert!(is_native(&["--codegen=target-cpu=native"]));
        assert!(!is_native(&["-C", "target-cpu=native", "-C", "target-cpu=generic"]));
        assert!(is_native(&["-C", "target-cpu=generic", "-C", "target-cpu=native"]));

        // Verify non-link units (rlib/lib/rmeta) vs linked units (bin/dylib/proc-macro/test).
        let is_link = |extra: &[&str]| {
            let mut args = vec!["--crate-name", "demo", "--out-dir", out_dir, "src/lib.rs"];
            args.extend_from_slice(extra);
            Invocation::parse(args).unwrap().is_link()
        };
        assert!(!is_link(&["--crate-type", "rlib", "--emit=dep-info,metadata,link"]));
        assert!(!is_link(&["--crate-type", "lib", "--emit=dep-info,metadata,link"]));
        assert!(!is_link(&["--crate-type", "bin", "--emit=dep-info,metadata"]));
        assert!(is_link(&["--crate-type", "bin", "--emit=dep-info,link"]));
        assert!(is_link(&["--crate-type", "dylib", "--emit=dep-info,link"]));
        assert!(is_link(&["--crate-type", "proc-macro", "--emit=dep-info,link"]));
        assert!(is_link(&["--test", "--emit=dep-info,link"]));
    }

    #[test]
    fn loads_impure_macro_scopes_and_propagates_transitively() {
        let dir = store::test_dir("impure-macro-graph");
        let target_dir = dir.join("target");
        let deps = target_dir.join("debug/deps");
        fs::create_dir_all(&deps).unwrap();
        let dylib_ext = if cfg!(windows) {
            "dll"
        } else if cfg!(target_os = "macos") {
            "dylib"
        } else {
            "so"
        };
        let pure_mac = deps.join(format!("libpure_mac.{dylib_ext}"));
        let impure_mac = deps.join(format!("libimpure_mac.{dylib_ext}"));
        let clean_lib = deps.join("libclean_lib.rlib");
        let reexport_lib = deps.join("libreexport_lib.rlib");
        let unknown_lib = deps.join("libunknown_lib.rlib");
        let unsidecared_pure_mac = deps.join(format!("libunsidecared_pure.{dylib_ext}"));

        // Minimal ELF64 proc-macro dylib importing `socket@GLIBC_2.2.5` so
        // `macro_scan::dylib_is_impure` detects it identically on every OS.
        let impure_elf_bytes = {
            let mut strtab = vec![0u8];
            let sym_name = strtab.len() as u32;
            strtab.extend_from_slice(b"socket@GLIBC_2.2.5\0");
            strtab.extend_from_slice(b"__rustc_proc_macro_decls_2222__\0");
            let mut dynsym = vec![0u8; 24];
            dynsym.extend_from_slice(&sym_name.to_le_bytes());
            dynsym.push(0x12);
            dynsym.push(0);
            dynsym.extend_from_slice(&0u16.to_le_bytes());
            dynsym.extend_from_slice(&0u64.to_le_bytes());
            dynsym.extend_from_slice(&0u64.to_le_bytes());
            let str_off = 64usize;
            let dyn_off = str_off + strtab.len();
            let sh_off = dyn_off + dynsym.len();
            let mut buf = vec![0u8; 64];
            buf[0..6].copy_from_slice(b"\x7fELF\x02\x01");
            buf[6] = 1;
            buf[0x28..0x30].copy_from_slice(&(sh_off as u64).to_le_bytes());
            buf[0x3a..0x3c].copy_from_slice(&64u16.to_le_bytes());
            buf[0x3c..0x3e].copy_from_slice(&3u16.to_le_bytes());
            buf.extend_from_slice(&strtab);
            buf.extend_from_slice(&dynsym);
            let push_sh = |out: &mut Vec<u8>, sh_type: u32, off: usize, size: usize, link: u32, entsize: u64| {
                let mut sh = [0u8; 64];
                sh[4..8].copy_from_slice(&sh_type.to_le_bytes());
                sh[0x18..0x20].copy_from_slice(&(off as u64).to_le_bytes());
                sh[0x20..0x28].copy_from_slice(&(size as u64).to_le_bytes());
                sh[0x28..0x2c].copy_from_slice(&link.to_le_bytes());
                sh[0x38..0x40].copy_from_slice(&entsize.to_le_bytes());
                out.extend_from_slice(&sh);
            };
            push_sh(&mut buf, 0, 0, 0, 0, 0);
            push_sh(&mut buf, 3, str_off, strtab.len(), 0, 0);
            push_sh(&mut buf, 11, dyn_off, dynsym.len(), 1, 24);
            buf
        };

        fs::write(&pure_mac, b"pure __rustc_proc_macro_decls_1111__ placeholder").unwrap();
        fs::write(&impure_mac, &impure_elf_bytes).unwrap();
        fs::write(&unsidecared_pure_mac, b"pure __rustc_proc_macro_decls_3333__ no sidecar").unwrap();
        fs::write(&clean_lib, b"clean lib bytes").unwrap();
        fs::write(&reexport_lib, b"reexport lib bytes").unwrap();
        fs::write(&unknown_lib, b"unknown lib bytes").unwrap();

        let pure_sha = hash::hex_of(b"pure __rustc_proc_macro_decls_1111__ placeholder");
        let impure_sha = hash::hex_of(&impure_elf_bytes);
        write_impure_macro_with_stamp(&pure_mac, ImpureDep::Clean, &pure_sha, None, None);
        write_impure_macro_with_stamp(&impure_mac, ImpureDep::Clean, &impure_sha, None, None);
        assert_eq!(cached_impure_macro(&pure_mac), Some(false));
        assert_eq!(cached_impure_macro(&impure_mac), Some(true));

        write_impure_macro_with_stamp(&clean_lib, ImpureDep::Clean, &hash::hex_of(b"clean lib bytes"), None, None);
        write_impure_macro_with_stamp(
            &reexport_lib,
            ImpureDep::VerifiedImpure,
            &hash::hex_of(b"reexport lib bytes"),
            None,
            None,
        );
        // FallbackImpure must not persist a `1` sidecar onto a non-dylib rlib.
        let unrelated_lib = deps.join("libunrelated.rlib");
        fs::write(&unrelated_lib, b"unrelated").unwrap();
        write_impure_macro_with_stamp(
            &unrelated_lib,
            ImpureDep::FallbackImpure,
            &hash::hex_of(b"unrelated"),
            None,
            None,
        );
        assert_eq!(cached_impure_macro(&unrelated_lib), None);

        // Missing file (ENOENT) must not be falsely flagged as impure.
        let missing_mac = deps.join(format!("libmissing.{dylib_ext}"));
        assert!(!dylib_is_impure_cached(&missing_mac));

        let dep_flag = format!("dependency={}", deps.display());
        let out_dir = deps.to_string_lossy().into_owned();
        let eval = |externs: &[String]| {
            let mut cmd = vec![
                "--crate-name".to_string(),
                "app".to_string(),
                "--emit=dep-info,link".to_string(),
                "--out-dir".to_string(),
                out_dir.clone(),
                "-L".to_string(),
                dep_flag.clone(),
            ];
            for e in externs {
                cmd.push("--extern".to_string());
                cmd.push(e.clone());
            }
            cmd.push("src/lib.rs".to_string());
            Invocation::parse(cmd.iter().map(String::as_str)).unwrap().loads_impure_macro()
        };

        // Unrelated clean crate with pure macro + clean rlib in shared deps/ stays Clean.
        assert_eq!(
            eval(&[
                format!("pure_mac={}", pure_mac.display()),
                format!("clean_lib={}", clean_lib.display()),
            ]),
            ImpureDep::Clean
        );
        // Un-sidecared pure proc-macro dylib stays Clean without triggering a dep-dir scan.
        assert_eq!(
            eval(&[format!("unsidecared_pure={}", unsidecared_pure_mac.display())]),
            ImpureDep::Clean
        );
        // Direct impure proc-macro is VerifiedImpure.
        assert_eq!(eval(&[format!("impure_mac={}", impure_mac.display())]), ImpureDep::VerifiedImpure);
        // Transitive re-export via rlib (without naming impure_mac) is VerifiedImpure.
        assert_eq!(eval(&[format!("reexport_lib={}", reexport_lib.display())]), ImpureDep::VerifiedImpure);
        // Unknown rlib without Forge sidecar falls back conservatively to FallbackImpure.
        assert_eq!(eval(&[format!("unknown_lib={}", unknown_lib.display())]), ImpureDep::FallbackImpure);

        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn side_effect_snapshot_watches_only_non_cargo_target_dirs_and_direct_macros() {
        let dir = store::test_dir("side-effect-snapshot");
        let manifest = dir.join("pkg");
        let target = dir.join("target");
        let out_dir = target.join("debug/deps");
        fs::create_dir_all(&out_dir).unwrap();
        fs::create_dir_all(&manifest).unwrap();
        fs::write(manifest.join("Cargo.toml"), "[package]\nname=\"pkg\"\n").unwrap();

        let dylib_ext = if cfg!(windows) {
            "dll"
        } else if cfg!(target_os = "macos") {
            "dylib"
        } else {
            "so"
        };
        let pm = out_dir.join(format!("libdemo_mac.{dylib_ext}"));
        fs::write(&pm, b"header __rustc_proc_macro_decls_deadbeef__ tail").unwrap();

        // A unit with NO direct proc-macro in `--extern` never takes a snapshot,
        // even when a proc-macro dylib sits in `-L dependency=`.
        let dep_flag = format!("dependency={}", out_dir.display());
        let no_pm_args = [
            "--crate-name".to_string(),
            "unrelated".to_string(),
            "--emit=dep-info,link".to_string(),
            "--out-dir".to_string(),
            out_dir.to_string_lossy().into_owned(),
            "-L".to_string(),
            dep_flag,
            "src/lib.rs".to_string(),
        ];
        let no_pm_inv = Invocation::parse(no_pm_args.iter().map(String::as_str)).unwrap();
        assert!(SideEffectSnapshot::capture(&no_pm_inv, &target).is_none());

        let inv_args = [
            "--crate-name".to_string(),
            "app".to_string(),
            "--emit=dep-info,link".to_string(),
            "--out-dir".to_string(),
            out_dir.to_string_lossy().into_owned(),
            "--extern".to_string(),
            format!("demo_mac={}", pm.display()),
            "src/lib.rs".to_string(),
        ];
        let inv = Invocation::parse(inv_args.iter().map(String::as_str)).unwrap();
        let snap = SideEffectSnapshot::capture(&inv, &target).expect("direct proc-macro takes snapshot");

        // Writing inside Cargo's own `target/debug/deps`, `target/.forge-ids/`,
        // or `CARGO_MANIFEST_DIR` (e.g. editor swap / WAL file) is ignored.
        fs::write(out_dir.join("libapp.rlib"), b"ok").unwrap();
        fs::create_dir_all(target.join(".forge-ids")).unwrap();
        fs::write(target.join(".forge-ids/demo"), b"1\n").unwrap();
        fs::write(manifest.join("dev.db-wal"), b"wal-bytes").unwrap();
        assert!(!snap.detect_mutations());
        assert_eq!(inv.output_stem(), "app");

        // Writing a side-effect file into a non-Cargo directory under `target/` is detected.
        let gen_dir = target.join("gen-out");
        fs::create_dir_all(&gen_dir).unwrap();
        fs::write(gen_dir.join("query.json"), b"{}").unwrap();
        assert!(snap.detect_mutations());

        // Overflow cap test: exceeding max_entries sets `truncated` without cap-shift bugs.
        for i in 0..5 {
            fs::write(gen_dir.join(format!("f{i}.txt")), b"x").unwrap();
        }
        let capped = scan_non_cargo_target_files(&target, &out_dir, 3);
        assert!(capped.truncated);
        assert_eq!(capped.files.len(), 3);
        let uncapped = scan_non_cargo_target_files(&target, &out_dir, 32);
        assert!(!uncapped.truncated);
        assert_eq!(uncapped.files.len(), 6);

        fs::remove_dir_all(dir).unwrap();
    }

    #[cfg(any(unix, windows))]
    #[test]
    fn extern_id_v3_hits_and_invalidates_on_mtime_preserving_rewrite() {
        let dir = store::test_dir("extern-stamp-v3");
        let rlib = dir.join("libdemo-1234.rlib");
        fs::write(&rlib, b"first-content").unwrap();

        let (bytes, stamp) = read_with_stamp(&rlib).unwrap();
        let stamp = stamp.expect("platform with FileIdentity produces a stamp");
        assert!(!stamp.contains(['\t', '\n']), "stamp must fit a single record field: {stamp:?}");
        assert!(
            stamp.bytes().all(|b| b.is_ascii_hexdigit() || b == b':'),
            "stamp must be valid in .forge-ids: {stamp:?}"
        );

        let sha = hash::hex_of(&bytes);
        let k1 = "1".repeat(64);
        write_id_with_stamp(&rlib, &k1, &sha, true, Some(&stamp));
        write_manifest_reader_stamp_only(&rlib, true, Some(&stamp));
        write_impure_macro_stamp_only(&rlib, ImpureDep::VerifiedImpure, Some(&stamp));

        // Wait past the filesystem clock tick so settled() holds.
        std::thread::sleep(std::time::Duration::from_millis(50));

        // v3 stamp hit must NOT hash the artifact bytes.
        let _ = take_extern_hash_count();
        assert_eq!(extern_id(&rlib), (unit_id(&k1, &sha), true));
        assert_eq!(take_extern_hash_count(), 0, "settled v3 record must avoid BLAKE3 re-hash");
        assert_eq!(cached_manifest_reader(&rlib), Some(true));
        assert_eq!(cached_impure_macro(&rlib), Some(true));

        // Same-length, mtime-preserving rewrite must invalidate the v3 stamp
        // (Unix st_ctime / Windows ChangeTime) and fall back to hashing.
        let old_mtime = fs::metadata(&rlib).unwrap().modified().unwrap();
        std::thread::sleep(std::time::Duration::from_millis(25));
        let mut f = fs::File::options().write(true).truncate(true).open(&rlib).unwrap();
        f.write_all(b"other-content").unwrap();
        f.set_modified(old_mtime).unwrap();
        drop(f);

        let new_sha = hash::hex_of(b"other-content");
        let _ = take_extern_hash_count();
        assert_eq!(extern_id(&rlib), (format!("raw:{new_sha}"), false));
        assert_eq!(take_extern_hash_count(), 1, "modified artifact must re-hash");
        // Stamp-only sidecars (`sha == "-"`) must return None once invalidated.
        assert_eq!(cached_manifest_reader(&rlib), None);
        assert_eq!(cached_impure_macro(&rlib), None);

        let _ = fs::remove_dir_all(&dir);
    }

    #[cfg(any(unix, windows))]
    #[test]
    fn extern_id_v4_warm_incr_record_falls_back_to_on_demand_hash() {
        let dir = store::test_dir("extern-v4-fallback");
        let rlib = dir.join("libincr-1234.rlib");
        fs::write(&rlib, b"version-one").unwrap();

        let stamp = extern_stamp_path(&rlib).expect("FileIdentity stamp");
        write_warm_incr_id_with_stamp(&rlib, Some(&stamp));
        let raw_record = fs::read_to_string(id_file(&rlib)).unwrap();
        assert_eq!(raw_record, format!("v4\t-\t-\t0\t{stamp}\n"));
        assert!(is_artifact_record("/.forge-ids/libincr-1234.rlib", raw_record.as_bytes()));

        std::thread::sleep(std::time::Duration::from_millis(50));

        // A cacheable consumer reading a v4 record must hash on demand and mark complete=false.
        let _ = take_extern_hash_count();
        let sha1 = hash::hex_of(b"version-one");
        assert_eq!(extern_id(&rlib), (format!("raw:{sha1}"), false));
        assert_eq!(take_extern_hash_count(), 1);

        // Editing the incremental producer changes the on-demand raw hash.
        fs::write(&rlib, b"version-two").unwrap();
        let stamp2 = extern_stamp_path(&rlib).expect("FileIdentity stamp");
        write_warm_incr_id_with_stamp(&rlib, Some(&stamp2));
        let sha2 = hash::hex_of(b"version-two");
        let _ = take_extern_hash_count();
        assert_eq!(extern_id(&rlib), (format!("raw:{sha2}"), false));
        assert_eq!(take_extern_hash_count(), 1);
        assert_ne!(sha1, sha2);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn forge_config_lint_flag_only_for_non_clippy_forge_units_and_keeps_k1_stable() {
        let mut f = Fixture::new("forge-config-lint-flag");
        f.ctx.backend = Some("/plugin/librustc_codegen_forge.dylib".into());
        f.ctx.host_macros = false;

        let target_cmd = f.cmdline();
        let target_inv = parse_invocation(&target_cmd).unwrap();
        assert_eq!(target_inv.config_scope(&f.ctx), ConfigScope::Target);

        let host_cmd = target_cmd.replace("--crate-type lib", "--crate-type proc-macro");
        let host_inv = parse_invocation(&host_cmd).unwrap();
        assert_eq!(host_inv.config_scope(&f.ctx), ConfigScope::Host);

        let env = |k: &str| match k {
            "__FORGE_CONFIG_ID" => Some("0123456789abcdef9999999999999999".to_string()),
            "__FORGE_HOST_CONFIG_ID" => Some("fedcba98765432109999999999999999".to_string()),
            _ => None,
        };

        // Non-clippy Forge unit gets the 16-char config lint flag.
        let flag = forge_config_lint_flag(&f.ctx, &target_inv, true, false, env);
        assert_eq!(flag.as_deref(), Some("-Aclippy::forge_config_0123456789abcdef"));

        // LLVM units, host-scope LLVM units, and clippy-driver units get none.
        assert_eq!(forge_config_lint_flag(&f.ctx, &target_inv, false, false, env), None);
        assert_eq!(forge_config_lint_flag(&f.ctx, &host_inv, false, false, env), None);
        let clippy = format!("/tc/bin/clippy-driver{}", std::env::consts::EXE_SUFFIX);
        assert!(is_clippy_driver(&clippy));
        assert_eq!(
            forge_config_lint_flag(&f.ctx, &target_inv, true, is_clippy_driver(&clippy), env),
            None,
        );

        // Short or non-alphanumeric config ids are ignored safely.
        assert_eq!(forge_config_lint_flag(&f.ctx, &target_inv, true, false, |_| Some("0123456789abcde".into())), None);
        assert_eq!(forge_config_lint_flag(&f.ctx, &target_inv, true, false, |_| Some("0123456789abcd-f".into())), None);

        // The flag is added after `let mut hashed_extra = extra.clone();`, so K1 does not move.
        let mut extra = Vec::new();
        default_cross_linker(&f.ctx, &target_inv, &mut extra);
        let hashed_extra_without = extra.clone();
        let mut extra_with = extra.clone();
        let hashed_extra_with = extra_with.clone();
        if let Some(flag) = forge_config_lint_flag(&f.ctx, &target_inv, true, false, env) {
            extra_with.push(flag);
        }
        assert_eq!(extra_with.len(), hashed_extra_with.len() + 1);
        assert_eq!(extra_with.last().map(String::as_str), Some("-Aclippy::forge_config_0123456789abcdef"));
        let k1_without = level1_key(&f.ctx, &target_inv, "/p", &f.paths, &f.env, &hashed_extra_without, true).0;
        let k1_with = level1_key(&f.ctx, &target_inv, "/p", &f.paths, &f.env, &hashed_extra_with, true).0;
        assert_eq!(k1_without, k1_with);
    }

    #[test]
    fn rustc_accepts_forge_config_lint_flag_with_deny_warnings() {
        let dir = store::test_dir("rustc-forge-config-lint");
        let src = dir.join("lib.rs");
        fs::write(&src, "#![forbid(warnings)]\n#![deny(unknown_lints)]\npub fn answer() -> u32 { 42 }\n").unwrap();
        let rustc = option_env!("RUSTC")
            .map(PathBuf::from)
            .filter(|p| p.is_file())
            .or_else(|| {
                let exe = if cfg!(windows) { "rustc.exe" } else { "rustc" };
                let sibling = Path::new(env!("CARGO")).parent()?.join(exe);
                sibling.is_file().then_some(sibling)
            })
            .unwrap_or_else(|| PathBuf::from("rustc"));
        let out = std::process::Command::new(rustc)
            .args([
                "--crate-type=lib",
                "--edition=2021",
                "-Dwarnings",
                "-Dunknown-lints",
                "-Aclippy::forge_config_0123456789abcdef",
            ])
            .arg(&src)
            .arg("--out-dir")
            .arg(&dir)
            .output()
            .unwrap();
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(out.status.success(), "rustc failed: {stderr}");
        assert!(stderr.is_empty(), "expected empty stderr with -Dwarnings, got: {stderr}");
        let _ = fs::remove_dir_all(&dir);
    }

    #[cfg(unix)]
    #[test]
    fn warm_incremental_fast_lane_retires_stale_records_and_writes_rmeta_in_before_line() {
        use std::os::unix::fs::PermissionsExt;

        let f = Fixture::new("warm-incr-before-line");
        let out = PathBuf::from(&f.paths.out_dir);
        let stem = "foo-abc";
        let rmeta = out.join(format!("lib{stem}.rmeta"));
        let rlib = out.join(format!("lib{stem}.rlib"));
        let incr_dir = f.dir.join("incr");
        fs::create_dir_all(&incr_dir).unwrap();

        let cmd = format!("{} -C incremental={}", f.cmdline(), incr_dir.display());
        let inv = parse_invocation(&cmd).unwrap();
        assert_eq!(inv.uncacheable, Some("incremental"));
        let store = Store::new(&f.ctx.store_root);
        let unit = Unit {
            llvm_only_marker: None,
            uses_forge: false,
            inline_retry: false,
            ctx: &f.ctx,
            inv: &inv,
            paths: &f.paths,
            store: &store,
            k1: String::new(),
            complete: false,
            build_script: None,
            sdkroot: None,
            clippy: false,
            incr: IncrementalPlan::default(),
            key_parts: None,
        };

        let seed_stale = || {
            for art in [&rmeta, &rlib] {
                fs::write(art, b"stale-artifact").unwrap();
                let stamp = extern_stamp_path(art).unwrap();
                let sha = hash::hex_of(b"stale-artifact");
                write_id_with_stamp(art, &"9".repeat(64), &sha, true, Some(&stamp));
                write_manifest_reader_stamp_only(art, true, Some(&stamp));
                write_impure_macro_stamp_only(art, ImpureDep::VerifiedImpure, Some(&stamp));
                write_proc_macro_marker(art, true, Some(&stamp));
            }
        };

        let write_script = |path: &Path, body: &str| {
            fs::write(path, body).unwrap();
            fs::set_permissions(path, fs::Permissions::from_mode(0o755)).unwrap();
            while let Err(e) = std::process::Command::new(path).arg("--ready").status() {
                assert_eq!(e.raw_os_error(), Some(libc::ETXTBSY), "{e}");
                std::thread::sleep(std::time::Duration::from_millis(10));
            }
        };

        // 1. Even if rustc fails immediately, stale id + sidecar files for BOTH
        //    `.rmeta` and `.rlib` are already retired before rustc runs.
        seed_stale();
        let fail_rustc = f.dir.join("fail-rustc");
        write_script(&fail_rustc, "#!/bin/sh\n[ \"$1\" = --ready ] && exit 0\nexit 1\n");
        let code = unit.compile(&[fail_rustc.to_str().unwrap().to_string()], &[], &[], Some("incremental"), &HashMap::new());
        assert_eq!(code, 1);
        for art in [&rmeta, &rlib] {
            assert!(!id_file(art).exists(), "stale id file survived for {}", art.display());
            assert!(!manifest_reader_file(art).exists(), "stale manifest-reader survived for {}", art.display());
            assert!(!impure_macro_file(art).exists(), "stale impure-macro survived for {}", art.display());
            assert!(!proc_macro_marker_file(art).exists(), "stale proc-macro marker survived for {}", art.display());
        }

        // 2. On a normal warm-incremental compile, `before_line` writes the v4
        //    `.rmeta` record and stamp-only sidecars BEFORE rustc exits (and
        //    before Cargo receives the artifact line), with zero output hashing.
        seed_stale();
        let ok_rustc = f.dir.join("ok-rustc");
        let observed = f.dir.join("observed-in-flight");
        let rmeta_id = id_file(&rmeta);
        let rmeta_mr = manifest_reader_file(&rmeta);
        let rmeta_imp = impure_macro_file(&rmeta);
        let rlib_id = id_file(&rlib);
        write_script(
            &ok_rustc,
            &format!(
                "#!/bin/sh\n\
                 [ \"$1\" = --ready ] && exit 0\n\
                 printf 'new-meta' > '{rmeta}'\n\
                 printf '{{\"$message_type\":\"artifact\",\"artifact\":\"{rmeta}\",\"emit\":\"metadata\"}}\\n' >&2\n\
                 i=0\n\
                 while [ $i -lt 100 ]; do\n\
                     if [ -f '{rmeta_id}' ] && [ -f '{rmeta_mr}' ] && [ -f '{rmeta_imp}' ]; then\n\
                         printf 'ok' > '{observed}'\n\
                         break\n\
                     fi\n\
                     sleep 0.02\n\
                     i=$((i + 1))\n\
                 done\n\
                 [ ! -f '{rlib_id}' ] || exit 42\n\
                 printf 'new-rlib' > '{rlib}'\n\
                 printf '{{\"$message_type\":\"artifact\",\"artifact\":\"{rlib}\",\"emit\":\"link\"}}\\n' >&2\n",
                rmeta = rmeta.display(),
                rlib = rlib.display(),
                rmeta_id = rmeta_id.display(),
                rmeta_mr = rmeta_mr.display(),
                rmeta_imp = rmeta_imp.display(),
                rlib_id = rlib_id.display(),
                observed = observed.display(),
            ),
        );
        reset_hash_counts();
        let code = unit.compile(&[ok_rustc.to_str().unwrap().to_string()], &[], &[], Some("incremental"), &HashMap::new());
        assert_eq!(code, 0);
        assert_eq!(last_output_hash_count(), 0, "warm-incremental fast lane must hash zero outputs");
        assert_eq!(
            fs::read_to_string(&observed).unwrap_or_default(),
            "ok",
            "before_line must write v4 .rmeta record and sidecars before rustc finishes",
        );

        for art in [&rmeta, &rlib] {
            let id_text = fs::read_to_string(id_file(art)).unwrap();
            assert!(id_text.starts_with("v4\t-\t-\t0\t"), "expected v4 record for {}, got {id_text:?}", art.display());
            let mr_text = fs::read_to_string(manifest_reader_file(art)).unwrap();
            assert!(mr_text.starts_with("2\t0\t-\t"), "expected stamp-only manifest-reader for {}, got {mr_text:?}", art.display());
            let imp_text = fs::read_to_string(impure_macro_file(art)).unwrap();
            assert!(imp_text.starts_with("2\t0\t-\t"), "expected stamp-only impure-macro for {}, got {imp_text:?}", art.display());
        }
    }
}
