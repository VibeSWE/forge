//! Opt-in automatic dev dylib (`FORGE_DEV_DYLIB=1`) for third-party
//! dependencies on native Linux GNU and macOS dev links.
//!
//! When enabled, the wrapper:
//! 1. Records each compiled or restored `.rlib`'s crate name, third-party
//!    status, `--extern` artifact edges, and native `-L` / `-l` metadata in
//!    `<out_dir>/.forge-ids/<rlib>.forge-graph`.
//! 2. On eligible dev `bin` / `--test` link units, computes the transitive
//!    third-party closure `T` (excluding workspace crates, `[patch]` / local
//!    path dependencies, and anything depending on them) and checks the
//!    link-section registry deny-list.
//! 3. Compiles and caches a single `libforge_devdeps-<hash>.{so,dylib}`
//!    containing `T` (`-C prefer-dynamic`) under `deps/` and
//!    `$FORGE_HOME/cache/dev-dylib/`, guarded by a file lock so parallel test
//!    harness links build it once and reuse it.
//! 4. Relinks the unit with `-Zunstable-options --extern
//!    force:forge_devdeps=<dylib>` and relative, sysroot and absolute `deps/`
//!    rpaths, marking the unit uncacheable (`"dev-dylib"`).
//! 5. Automatically falls back to a normal static link on dylib build failure
//!    or dylib/linker failure, recording a bounded 7-day negative cache entry
//!    under `$FORGE_HOME/cache/dev-dylib-fallback-<hash>`. When the static
//!    retry fails at link time too and `FORGE_LINKER` picked a fallible
//!    linker (`wild`, `mold`), that linker's `rust-lld` fallback runs next.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet, VecDeque};
use std::ffi::OsStr;
use std::fs::{self, File};
use std::path::{Component, Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use crate::file_lock::LockedFile;
use crate::hash::Hasher;
use crate::private_tmp::PrivateDir;
use crate::store;
use crate::wrapper::{
    Ctx, Invocation, codegen_options, extern_id, is_dylib_path, is_linker_failure, is_proc_macro_dylib_fast,
    is_sysroot_crate, rustc_sysroot, same_flag_name, FRONT_END_ONLY_ENV, LLVM_CODEGEN_ENV,
};

/// User-facing opt-in environment variable.
pub(crate) const ENV_FLAG: &str = "FORGE_DEV_DYLIB";

/// Internal environment variable forwarded from front-end to wrapper.
pub(crate) const INTERNAL_ENV_FLAG: &str = "__FORGE_DEV_DYLIB";

/// Internal marker telling the wrapper that workspace relocation is disabled
/// even when `__FORGE_WORKSPACE_ROOT` is forwarded for `dev_dylib`.
pub(crate) const INTERNAL_NO_RELOCATE_ENV: &str = "__FORGE_NO_RELOCATE";

/// Crates whose link-section or init-section registration semantics can break
/// or silently lose entries across a dynamic library boundary.
pub(crate) const DENY_LIST: &[&str] = &[
    "linkme",
    "inventory",
    "ctor",
    "dtor",
    "typetag",
    "distributed_slice",
];

const GRAPH_HEADER: &str = "forge-graph-v1";
const FALLBACK_PREFIX: &str = "dev-dylib-fallback-";
const FALLBACK_TTL: Duration = Duration::from_secs(7 * 24 * 3600);
const MAX_FALLBACK_ENTRIES: usize = 256;
const MAX_CACHED_DYLIBS: usize = 64;

const SYSROOT_CRATES: &[&str] = &[
    "std",
    "core",
    "alloc",
    "proc_macro",
    "test",
    "panic_unwind",
    "panic_abort",
    "compiler_builtins",
    "std_detect",
    "rustc_std_workspace_core",
    "rustc_std_workspace_alloc",
    "rustc_std_workspace_std",
];

/// Parses an opt-in boolean toggle (`FORGE_DEV_DYLIB`). Strictly off unless
/// explicitly set to a truthy value (`1`, `true`, `on`, `yes`).
pub(crate) fn parse_toggle(val: Option<&str>) -> bool {
    let Some(raw) = val else {
        return false;
    };
    matches!(raw.trim().to_ascii_lowercase().as_str(), "1" | "true" | "on" | "yes")
}

fn is_sysroot_crate_name(name: &str) -> bool {
    let normalized = name.replace('-', "_");
    SYSROOT_CRATES.contains(&normalized.as_str())
}

fn extern_crate_name(spec: &str) -> &str {
    spec.rsplit(':').next().unwrap_or(spec)
}

fn extern_has_force_modifier(spec: &str) -> bool {
    let Some((mods, _)) = spec.split_once(':') else {
        return false;
    };
    mods.split(',').any(|m| m == "force")
}

/// Canonicalizes `p` if it exists on disk, otherwise returns `p` unchanged.
fn best_canonical(p: &Path) -> PathBuf {
    p.canonicalize().unwrap_or_else(|_| p.to_path_buf())
}

/// Decides whether a crate with `CARGO_MANIFEST_DIR` is a third-party registry
/// or git dependency.
///
/// Rule (intentionally conservative so `[patch]` and sibling path dependencies
/// outside the workspace are never misclassified as third-party):
/// - Primary packages (`CARGO_PRIMARY_PACKAGE` set) are never third-party.
/// - `manifest_dir` must be an absolute path inside `<cargo_home>/registry/src`
///   or `<cargo_home>/git/checkouts`.
/// - If `workspace_root` itself lives inside those Cargo cache directories
///   (e.g. compiling directly inside a registry checkout), returns `false`.
/// - If `manifest_dir` is under `workspace_root`, returns `false` unless
///   `cargo_home` itself is configured inside `workspace_root`.
pub(crate) fn is_third_party_crate(
    manifest_dir: Option<&Path>,
    workspace_root: Option<&Path>,
    cargo_home: Option<&Path>,
    is_primary_package: bool,
) -> bool {
    if is_primary_package {
        return false;
    }
    let Some(manifest) = manifest_dir.filter(|p| p.is_absolute()) else {
        return false;
    };
    let Some(ch) = cargo_home.filter(|p| !p.as_os_str().is_empty()) else {
        return false;
    };
    let canon_manifest = best_canonical(manifest);
    let canon_ch = best_canonical(ch);
    let reg_src = canon_ch.join("registry").join("src");
    let git_checkouts = canon_ch.join("git").join("checkouts");
    let in_cargo_cache = canon_manifest.starts_with(&reg_src) || canon_manifest.starts_with(&git_checkouts);
    if !in_cargo_cache {
        return false;
    }
    if let Some(ws) = workspace_root {
        let canon_ws = best_canonical(ws);
        if canon_ws.starts_with(&reg_src) || canon_ws.starts_with(&git_checkouts) {
            return false;
        }
        if canon_manifest.starts_with(&canon_ws) && !canon_ch.starts_with(&canon_ws) {
            return false;
        }
    }
    true
}

/// Path to the `.forge-graph` sidecar for an `.rlib` artifact, stored under
/// `<parent>/.forge-ids/<filename>.forge-graph` alongside Forge's other
/// per-artifact metadata records.
pub(crate) fn graph_file(rlib: &Path) -> PathBuf {
    let mut name = rlib.file_name().unwrap_or_default().to_os_string();
    name.push(".forge-graph");
    rlib.parent().unwrap_or(Path::new(".")).join(".forge-ids").join(name)
}

/// Recognizes a valid `.forge-graph` sidecar inside `.forge-ids/` so directory
/// hashing treats it as a Forge artifact record.
pub(crate) fn is_graph_record(name: &str, bytes: &[u8]) -> bool {
    let in_ids = name.rsplit_once('/').is_some_and(|(dir, file)| {
        dir.rsplit('/').next() == Some(".forge-ids") && file.ends_with(".forge-graph")
    });
    if !in_ids {
        return false;
    }
    let Ok(text) = std::str::from_utf8(bytes) else {
        return false;
    };
    parse_graph_text(text).is_some()
}

/// Dependency and native-search metadata recorded for a compiled `.rlib`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct CrateGraphRecord {
    pub crate_name: String,
    pub is_third_party: bool,
    pub externs: Vec<(String, PathBuf)>,
    pub has_unknown_bare_extern: bool,
    pub native_dirs: Vec<(String, String)>,
    pub native_libs: Vec<String>,
}

fn serialize_graph(rec: &CrateGraphRecord) -> Option<String> {
    let clean = |s: &str| !s.contains('\n') && !s.contains('\r') && !s.contains('\t');
    if !clean(&rec.crate_name) {
        return None;
    }
    let mut out = String::with_capacity(256);
    out.push_str(GRAPH_HEADER);
    out.push('\n');
    out.push_str("crate\t");
    out.push_str(&rec.crate_name);
    out.push('\n');
    out.push_str("third_party\t");
    out.push(if rec.is_third_party { '1' } else { '0' });
    out.push('\n');
    if rec.has_unknown_bare_extern {
        out.push_str("unknown_bare_extern\t1\n");
    }
    for (spec, path) in &rec.externs {
        let Some(p) = path.to_str() else { continue };
        if clean(spec) && clean(p) {
            out.push_str("extern\t");
            out.push_str(spec);
            out.push('\t');
            out.push_str(p);
            out.push('\n');
        }
    }
    for (kind, dir) in &rec.native_dirs {
        if clean(kind) && clean(dir) {
            out.push_str("native_dir\t");
            out.push_str(kind);
            out.push('\t');
            out.push_str(dir);
            out.push('\n');
        }
    }
    for lib in &rec.native_libs {
        if clean(lib) {
            out.push_str("native_lib\t");
            out.push_str(lib);
            out.push('\n');
        }
    }
    Some(out)
}

fn parse_graph_text(text: &str) -> Option<CrateGraphRecord> {
    let mut lines = text.lines();
    if lines.next()? != GRAPH_HEADER {
        return None;
    }
    let mut crate_name = None;
    let mut is_third_party = None;
    let mut has_unknown_bare_extern = false;
    let mut externs = Vec::new();
    let mut native_dirs = Vec::new();
    let mut native_libs = Vec::new();
    for line in lines {
        if line.is_empty() {
            continue;
        }
        let mut parts = line.split('\t');
        match parts.next()? {
            "crate" => {
                let name = parts.next()?;
                if parts.next().is_some() || name.is_empty() {
                    return None;
                }
                crate_name = Some(name.to_string());
            }
            "third_party" => {
                let flag = parts.next()?;
                if parts.next().is_some() {
                    return None;
                }
                is_third_party = match flag {
                    "1" => Some(true),
                    "0" => Some(false),
                    _ => return None,
                };
            }
            "unknown_bare_extern" => {
                let flag = parts.next()?;
                if parts.next().is_some() || flag != "1" {
                    return None;
                }
                has_unknown_bare_extern = true;
            }
            "extern" => {
                let spec = parts.next()?;
                let path = parts.next()?;
                if parts.next().is_some() || spec.is_empty() || path.is_empty() {
                    return None;
                }
                externs.push((spec.to_string(), PathBuf::from(path)));
            }
            "native_dir" => {
                let kind = parts.next()?;
                let dir = parts.next()?;
                if parts.next().is_some() || kind.is_empty() || dir.is_empty() {
                    return None;
                }
                native_dirs.push((kind.to_string(), dir.to_string()));
            }
            "native_lib" => {
                let lib = parts.next()?;
                if parts.next().is_some() || lib.is_empty() {
                    return None;
                }
                native_libs.push(lib.to_string());
            }
            _ => return None,
        }
    }
    Some(CrateGraphRecord {
        crate_name: crate_name?,
        is_third_party: is_third_party?,
        externs,
        has_unknown_bare_extern,
        native_dirs,
        native_libs,
    })
}

fn write_file_atomic(path: &Path, bytes: &[u8]) -> std::io::Result<()> {
    let Some(dir) = path.parent() else {
        return Err(std::io::Error::new(std::io::ErrorKind::InvalidInput, "no parent dir"));
    };
    fs::create_dir_all(dir)?;
    let name = path.file_name().and_then(OsStr::to_str).unwrap_or("tmp");
    let unique = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos());
    let tmp = dir.join(format!(".{name}.forge-tmp-{}-{unique}", std::process::id()));
    let write_res = fs::write(&tmp, bytes);
    if let Err(e) = write_res {
        let _ = fs::remove_file(&tmp);
        return Err(e);
    }
    if let Err(e) = fs::rename(&tmp, path) {
        let _ = fs::remove_file(&tmp);
        return Err(e);
    }
    Ok(())
}

/// Builds a [`CrateGraphRecord`] for an `.rlib` invocation and writes it
/// atomically to `<parent>/.forge-ids/<rlib>.forge-graph`.
///
/// Only called when `ctx.dev_dylib` is enabled and `artifact` is an `.rlib`.
pub(crate) fn record_rlib_graph(ctx: &Ctx, inv: &Invocation<'_>, artifact: &Path) {
    if !ctx.dev_dylib {
        return;
    }
    if !artifact.extension().and_then(OsStr::to_str).is_some_and(|e| e.eq_ignore_ascii_case("rlib")) {
        return;
    }
    let manifest_dir = std::env::var_os("CARGO_MANIFEST_DIR").map(PathBuf::from);
    let is_primary = std::env::var_os("CARGO_PRIMARY_PACKAGE").is_some();
    let cargo_home = crate::audit::cargo_home();
    let is_third_party = is_third_party_crate(
        manifest_dir.as_deref(),
        ctx.workspace_root.as_deref(),
        Some(&cargo_home),
        is_primary,
    );
    let mut externs = Vec::new();
    let mut has_unknown_bare_extern = false;
    for e in &inv.externs {
        match e.path {
            Some(p) => externs.push((e.spec.to_string(), PathBuf::from(p))),
            None => {
                if !is_sysroot_crate_name(extern_crate_name(e.spec)) {
                    has_unknown_bare_extern = true;
                }
            }
        }
    }
    let native_dirs: Vec<(String, String)> = inv
        .search_dirs
        .iter()
        .map(|(k, d)| ((*k).to_string(), (*d).to_string()))
        .collect();
    let native_libs: Vec<String> = inv
        .hashed
        .iter()
        .filter(|&&(flag, _)| flag == "-l")
        .map(|&(_, val)| val.to_string())
        .collect();
    let rec = CrateGraphRecord {
        crate_name: inv.crate_name.to_string(),
        is_third_party,
        externs,
        has_unknown_bare_extern,
        native_dirs,
        native_libs,
    };
    if let Some(text) = serialize_graph(&rec) {
        let _ = write_file_atomic(&graph_file(artifact), text.as_bytes());
    }
}

pub(crate) fn read_rlib_graph(rlib: &Path) -> Option<CrateGraphRecord> {
    let text = fs::read_to_string(graph_file(rlib)).ok()?;
    parse_graph_text(&text)
}

/// Inputs for preflight eligibility checks (parameterized so every OS/target
/// and flag combination can be unit tested on any host).
pub(crate) struct PreflightInput<'a> {
    pub host_os: &'a str,
    pub host_triple: &'a str,
    pub inv: &'a Invocation<'a>,
    pub expanded: &'a [String],
    pub has_cargo_bin_name: bool,
    pub can_use_unstable: bool,
    pub clippy: bool,
    pub sysroot: Option<&'a Path>,
    /// `FORGE_LTO` as the wrapper sees it.
    pub forge_lto: Option<&'a str>,
}

/// Validated preflight context needed to build and link against the dev dylib.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct PreflightOk {
    pub target: String,
    pub is_macos: bool,
    pub opt_level: String,
    pub rustlib_dir: PathBuf,
}

fn target_feature_crt_static(inv: &Invocation<'_>) -> bool {
    let mut crt_static = false;
    for (key, value) in codegen_options(inv.hashed.iter().copied()) {
        if key.as_ref() == "target-feature" {
            for feat in value.unwrap_or_default().split(',') {
                match feat.trim() {
                    "+crt-static" => crt_static = true,
                    "-crt-static" => crt_static = false,
                    _ => {}
                }
            }
        }
    }
    crt_static
}

fn last_opt_level<'a>(inv: &'a Invocation<'a>) -> &'a str {
    let mut last = "0";
    for (key, value) in codegen_options(inv.hashed.iter().copied()) {
        if key.as_ref() == "opt-level"
            && let Some(v) = value
        {
            last = v;
        }
    }
    last
}

fn has_prefer_dynamic(inv: &Invocation<'_>) -> bool {
    codegen_options(inv.hashed.iter().copied()).any(|(key, _)| key.as_ref() == "prefer-dynamic")
}

/// Forge's whole-program LTO (`FORGE_LTO`, read by the plugin as on unless
/// empty, `0`, or `local`). The front-end sets it for a profile with `lto` and
/// sets `lto = false` for Cargo, so rustc sees no `-C lto`.
fn forge_lto_enabled(forge_lto: Option<&str>) -> bool {
    forge_lto.is_some_and(|v| !matches!(v, "" | "0" | "local"))
}

/// `-Zsanitizer=...` or `-Cinstrument-coverage` (any value but off): their
/// runtimes and instrumentation need every crate built and linked the same
/// way, which a prebuilt dylib of the dependencies does not guarantee.
fn uses_sanitizer_or_coverage(inv: &Invocation<'_>) -> bool {
    let sanitizer = inv.hashed.iter().any(|&(flag, value)| {
        flag == "-Z" && same_flag_name(value.split_once('=').map_or(value, |(key, _)| key), "sanitizer")
    });
    sanitizer
        || codegen_options(inv.hashed.iter().copied()).any(|(key, value)| {
            key == "instrument-coverage" && !matches!(value, Some("no" | "n" | "off" | "false"))
        })
}

fn uses_build_std(inv: &Invocation<'_>, expanded: &[String]) -> bool {
    if is_sysroot_crate(expanded) {
        return true;
    }
    // Cargo `-Zbuild-std` passes `--extern core=/.../libcore-*.rlib` / `std=...`
    // explicitly to link units.
    inv.externs.iter().any(|e| {
        e.path.is_some()
            && matches!(
                extern_crate_name(e.spec),
                "core" | "alloc" | "std" | "compiler_builtins" | "panic_unwind" | "panic_abort"
            )
    })
}

/// Checks all static preflight eligibility gates for `FORGE_DEV_DYLIB=1`.
pub(crate) fn check_preflight(input: &PreflightInput<'_>) -> Result<PreflightOk, &'static str> {
    if input.clippy {
        return Err("clippy");
    }
    if !input.can_use_unstable {
        return Err("unstable options unavailable");
    }
    if !matches!(input.host_os, "linux" | "macos") {
        return Err("unsupported host OS");
    }
    let target = input.inv.target.unwrap_or(input.host_triple);
    if target != input.host_triple {
        return Err("cross target");
    }
    let is_macos = match input.host_os {
        "macos" => {
            if !target.ends_with("-apple-darwin") {
                return Err("unsupported macOS target");
            }
            true
        }
        "linux" => {
            if !target.ends_with("-unknown-linux-gnu") {
                return Err("only Linux GNU supported");
            }
            false
        }
        _ => return Err("unsupported host OS"),
    };
    if !input.inv.emit.contains(&"link") {
        return Err("not a link unit");
    }
    if input.inv.is_build_script(input.has_cargo_bin_name) {
        return Err("build script");
    }
    // Only pure `bin` crates or `--test` harnesses (excluding proc-macro/dylib/cdylib/staticlib).
    let has_disallowed_crate_type = input
        .inv
        .crate_types
        .iter()
        .any(|t| matches!(*t, "dylib" | "cdylib" | "staticlib" | "proc-macro"));
    if has_disallowed_crate_type {
        return Err("disallowed crate type");
    }
    let is_eligible_kind = if input.inv.is_test {
        true
    } else {
        !input.inv.crate_types.is_empty() && input.inv.crate_types.iter().all(|t| *t == "bin")
    };
    if !is_eligible_kind {
        return Err("not bin or test harness");
    }
    let opt_level = last_opt_level(input.inv);
    if !matches!(opt_level, "0" | "1") {
        return Err("opt-level > 1");
    }
    if input.inv.has_explicit_lto() {
        return Err("lto enabled");
    }
    if forge_lto_enabled(input.forge_lto) {
        return Err("forge lto enabled");
    }
    if uses_sanitizer_or_coverage(input.inv) {
        return Err("sanitizer or coverage enabled");
    }
    if input.inv.panic_abort || input.inv.explicit_panic.is_some_and(|p| p != "unwind") {
        return Err("panic != unwind");
    }
    if target_feature_crt_static(input.inv) {
        return Err("crt-static enabled");
    }
    if uses_build_std(input.inv, input.expanded) {
        return Err("build-std enabled");
    }
    if has_prefer_dynamic(input.inv) {
        return Err("prefer-dynamic already set");
    }
    if input.inv.externs.iter().any(|e| extern_has_force_modifier(e.spec)) {
        return Err("explicit --extern force: present");
    }
    let Some(sysroot) = input.sysroot else {
        return Err("sysroot unknown");
    };
    let rustlib_dir = sysroot.join("lib").join("rustlib").join(target).join("lib");
    if rustlib_dir.to_str().is_none_or(|s| s.contains(',')) {
        return Err("sysroot path contains comma or non-UTF-8");
    }
    Ok(PreflightOk {
        target: target.to_string(),
        is_macos,
        opt_level: opt_level.to_string(),
        rustlib_dir,
    })
}

fn rustlib_has_dynamic_std(rustlib_dir: &Path, is_macos: bool) -> bool {
    let ext = if is_macos { "dylib" } else { "so" };
    let Ok(rd) = fs::read_dir(rustlib_dir) else {
        return false;
    };
    rd.flatten().any(|entry| {
        let name = entry.file_name();
        let Some(s) = name.to_str() else { return false };
        s.starts_with("libstd-") && s.ends_with(&format!(".{ext}"))
    })
}

/// One third-party `.rlib` member included in closure `T`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct ThirdPartyMember {
    pub crate_name: String,
    pub rlib_path: PathBuf,
    pub native_dirs: Vec<(String, String)>,
}

/// Result of walking `.forge-graph` edges from a link unit's `--extern`s.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum ClosureResult {
    Empty,
    NonProcMacroDylibExtern,
    DenyListed(String),
    Ready {
        members: Vec<ThirdPartyMember>,
        native_dirs: Vec<(String, String)>,
    },
}

fn resolve_extern_rlib(path: &Path) -> Option<PathBuf> {
    let ext = path.extension().and_then(OsStr::to_str)?;
    if ext.eq_ignore_ascii_case("rlib") {
        Some(path.to_path_buf())
    } else if ext.eq_ignore_ascii_case("rmeta") {
        Some(path.with_extension("rlib"))
    } else {
        None
    }
}

/// Walks the recorded `.forge-graph` edges from `inv.externs` to compute the
/// maximal third-party closure `T` whose entire transitive dependency closure
/// is third-party (+ sysroot) and checks the deny-list.
pub(crate) fn compute_closure(inv: &Invocation<'_>) -> ClosureResult {
    let direct: Vec<(String, PathBuf)> = inv
        .externs
        .iter()
        .filter_map(|e| e.path.map(|p| (e.spec.to_string(), PathBuf::from(p))))
        .collect();
    compute_closure_with(
        &direct,
        |p| p.is_file(),
        read_rlib_graph,
        is_proc_macro_dylib_fast,
    )
}

/// Parameterized closure computation for deterministic unit testing.
pub(crate) fn compute_closure_with(
    direct_externs: &[(String, PathBuf)],
    rlib_exists: impl Fn(&Path) -> bool,
    read_graph: impl Fn(&Path) -> Option<CrateGraphRecord>,
    is_proc_macro_dylib: impl Fn(&Path) -> bool,
) -> ClosureResult {
    struct LoadedNode {
        crate_name: String,
        is_third_party: bool,
        has_ineligible_dep: bool,
        edges: Vec<PathBuf>,
        native_dirs: Vec<(String, String)>,
    }

    let mut nodes: HashMap<PathBuf, LoadedNode> = HashMap::new();
    let mut queue: VecDeque<PathBuf> = VecDeque::new();
    let mut queued: HashSet<PathBuf> = HashSet::new();

    for (_, path) in direct_externs {
        if is_dylib_path(path) {
            if !is_proc_macro_dylib(path) {
                return ClosureResult::NonProcMacroDylibExtern;
            }
            continue;
        }
        if let Some(rlib) = resolve_extern_rlib(path) {
            let key = best_canonical(&rlib);
            if rlib_exists(&key) && queued.insert(key.clone()) {
                queue.push_back(key);
            }
        }
    }

    while let Some(rlib_key) = queue.pop_front() {
        let Some(rec) = read_graph(&rlib_key) else {
            nodes.insert(
                rlib_key,
                LoadedNode {
                    crate_name: String::new(),
                    is_third_party: false,
                    has_ineligible_dep: true,
                    edges: Vec::new(),
                    native_dirs: Vec::new(),
                },
            );
            continue;
        };
        let mut has_ineligible_dep = rec.has_unknown_bare_extern;
        let mut edges = Vec::new();
        for (_, dep_path) in &rec.externs {
            if is_dylib_path(dep_path) {
                // Proc-macros run at compile time and are not linked into the
                // dylib; non-proc-macro Rust dylibs are excluded conservatively.
                if !is_proc_macro_dylib(dep_path) {
                    has_ineligible_dep = true;
                }
                continue;
            }
            let Some(dep_rlib) = resolve_extern_rlib(dep_path) else {
                has_ineligible_dep = true;
                continue;
            };
            let dep_key = best_canonical(&dep_rlib);
            if !rlib_exists(&dep_key) {
                has_ineligible_dep = true;
                continue;
            }
            edges.push(dep_key.clone());
            if queued.insert(dep_key.clone()) {
                queue.push_back(dep_key);
            }
        }
        nodes.insert(
            rlib_key,
            LoadedNode {
                crate_name: rec.crate_name,
                is_third_party: rec.is_third_party,
                has_ineligible_dep,
                edges,
                native_dirs: rec.native_dirs,
            },
        );
    }

    // Memoized DFS: a node is in T iff it is third-party, has no ineligible
    // dependencies, and every transitive rlib dependency is also in T.
    #[derive(Clone, Copy, PartialEq, Eq)]
    enum State {
        Visiting,
        InT,
        NotInT,
    }

    fn eval(key: &Path, nodes: &HashMap<PathBuf, LoadedNode>, memo: &mut HashMap<PathBuf, State>) -> bool {
        if let Some(&st) = memo.get(key) {
            return st == State::InT;
        }
        let Some(node) = nodes.get(key) else {
            memo.insert(key.to_path_buf(), State::NotInT);
            return false;
        };
        if !node.is_third_party || node.has_ineligible_dep {
            memo.insert(key.to_path_buf(), State::NotInT);
            return false;
        }
        memo.insert(key.to_path_buf(), State::Visiting);
        let mut all_ok = true;
        for dep in &node.edges {
            if !eval(dep, nodes, memo) {
                all_ok = false;
                break;
            }
        }
        memo.insert(key.to_path_buf(), if all_ok { State::InT } else { State::NotInT });
        all_ok
    }

    let mut memo: HashMap<PathBuf, State> = HashMap::new();
    let mut keys: Vec<PathBuf> = nodes.keys().cloned().collect();
    keys.sort();
    for key in &keys {
        eval(key, &nodes, &mut memo);
    }

    let mut members: Vec<ThirdPartyMember> = Vec::new();
    for key in keys {
        if memo.get(&key) == Some(&State::InT)
            && let Some(node) = nodes.get(&key)
        {
            members.push(ThirdPartyMember {
                crate_name: node.crate_name.clone(),
                rlib_path: key,
                native_dirs: node.native_dirs.clone(),
            });
        }
    }

    if members.is_empty() {
        return ClosureResult::Empty;
    }

    members.sort_by(|a, b| a.crate_name.cmp(&b.crate_name).then_with(|| a.rlib_path.cmp(&b.rlib_path)));

    for member in &members {
        let normalized = member.crate_name.replace('-', "_");
        if DENY_LIST.contains(&normalized.as_str()) {
            return ClosureResult::DenyListed(member.crate_name.clone());
        }
    }

    let mut seen_dirs: HashSet<(String, String)> = HashSet::new();
    let mut native_dirs: Vec<(String, String)> = Vec::new();
    for member in &members {
        for pair in &member.native_dirs {
            if seen_dirs.insert(pair.clone()) {
                native_dirs.push(pair.clone());
            }
        }
    }

    ClosureResult::Ready { members, native_dirs }
}

/// Generates the wrapper crate source that forces rustc to link every member of
/// `T` into `libforge_devdeps` using unique `forge_dep_<i>` aliases so
/// multi-version duplicate crate names (e.g. `syn` 1.x and 2.x) never collide.
pub(crate) fn generate_dylib_source(member_count: usize) -> String {
    let mut src = String::with_capacity(32 + member_count * 32);
    src.push_str("#![allow(warnings)]\n");
    for i in 0..member_count {
        src.push_str(&format!("extern crate forge_dep_{i} as _;\n"));
    }
    src
}

/// Filename of the cached dev dylib for a 16-hex short hash.
pub(crate) fn dylib_filename(short_hash: &str, is_macos: bool) -> String {
    if is_macos {
        format!("libforge_devdeps-{short_hash}.dylib")
    } else {
        format!("libforge_devdeps-{short_hash}.so")
    }
}

/// Resolves the `target/<profile>/deps` directory where `libforge_devdeps`
/// should be placed so binaries (`target/<profile>/<bin>`), examples
/// (`target/<profile>/examples/<ex>`), and test harnesses (classic
/// `target/<profile>/deps/` or Cargo's `target/<profile>/build/<pkg>/<hash>/out/`)
/// all share one cached dylib per profile.
pub(crate) fn resolve_deps_dir(out_dir: &Path, dep_dirs: &[&str]) -> PathBuf {
    if out_dir.file_name() == Some(OsStr::new("deps")) {
        return out_dir.to_path_buf();
    }
    // Cargo's per-unit build-dir layout: `<profile>/build/<pkg>/<hash>/out`.
    if out_dir.file_name() == Some(OsStr::new("out"))
        && let Some(hash_dir) = out_dir.parent()
        && let Some(pkg_dir) = hash_dir.parent()
        && let Some(build_dir) = pkg_dir.parent()
        && build_dir.file_name() == Some(OsStr::new("build"))
        && let Some(profile_dir) = build_dir.parent()
    {
        return profile_dir.join("deps");
    }
    let profile_dir = out_dir.parent();
    for d in dep_dirs {
        let p = Path::new(d);
        if p.file_name() == Some(OsStr::new("deps"))
            && (p.parent() == Some(out_dir) || (profile_dir.is_some() && p.parent() == profile_dir))
        {
            return p.to_path_buf();
        }
    }
    let child_deps = out_dir.join("deps");
    if child_deps.is_dir() {
        return child_deps;
    }
    out_dir.to_path_buf()
}

/// Computes a relative path from `from_dir` to `to_dir` using lexical
/// components (after canonicalizing if available), joined with `/` on every
/// host: it only ever becomes an ELF or Mach-O rpath.
fn relative_path(from_dir: &Path, to_dir: &Path) -> Option<String> {
    let from = best_canonical(from_dir);
    let to = best_canonical(to_dir);
    let from_comps: Vec<Component<'_>> = from.components().collect();
    let to_comps: Vec<Component<'_>> = to.components().collect();
    if from_comps.first() != to_comps.first() {
        return None;
    }
    let mut common = 0;
    while common < from_comps.len() && common < to_comps.len() && from_comps[common] == to_comps[common] {
        common += 1;
    }
    let mut parts: Vec<&str> = vec![".."; from_comps.len() - common];
    for comp in &to_comps[common..] {
        parts.push(comp.as_os_str().to_str()?);
    }
    Some(parts.join("/"))
}

/// Computes deduplicated rpath entries for the link unit so the binary locates
/// `libforge_devdeps-<hash>.{so,dylib}` whether launched from `deps/` (tests
/// and Cargo's unhardlinked binary), `target/<profile>/` (Cargo's hardlinked
/// binary), or `target/<profile>/examples/`, plus `<sysroot>/lib/rustlib/<host>/lib`
/// for `libstd-*` and `libtest-*`, and last the absolute `deps_dir` for a
/// binary Cargo uplifts out of an external `build.build-dir`.
pub(crate) fn compute_rpaths(
    out_dir: &Path,
    deps_dir: &Path,
    rustlib_dir: &Path,
    is_macos: bool,
) -> Option<Vec<String>> {
    let origin = if is_macos { "@loader_path" } else { "$ORIGIN" };
    let mut entries: Vec<String> = Vec::with_capacity(5);
    let mut push_unique = |entry: String| -> bool {
        if entry.contains(',') {
            return false;
        }
        if !entries.contains(&entry) {
            entries.push(entry);
        }
        true
    };

    if let Some(rel) = relative_path(out_dir, deps_dir) {
        if rel.is_empty() {
            // `out_dir == deps_dir` (Cargo `target/<profile>/deps`):
            // test harnesses execute in `deps/`; bins are hardlinked up one level
            // into `target/<profile>/` so they also need `<origin>/deps`.
            if !push_unique(origin.to_string()) || !push_unique(format!("{origin}/deps")) {
                return None;
            }
        } else {
            if !push_unique(format!("{origin}/{rel}")) {
                return None;
            }
            // Also include `<origin>`, `<origin>/deps`, and `<origin>/../deps`
            // when not already covered so binaries hardlinked into `<profile>/`
            // or `<profile>/examples/` or run from `deps/` always find the dylib.
            if !push_unique(origin.to_string())
                || !push_unique(format!("{origin}/deps"))
                || !push_unique(format!("{origin}/../deps"))
            {
                return None;
            }
        }
    } else {
        let deps_str = deps_dir.to_str()?;
        if !push_unique(deps_str.to_string()) {
            return None;
        }
    }

    let rustlib_str = rustlib_dir.to_str()?;
    if !push_unique(rustlib_str.to_string()) {
        return None;
    }

    // Final fallback: with Cargo's `build.build-dir` outside `target/`, the
    // uplifted `target/<profile>/<bin>` is far from `deps/`, and none of the
    // relative entries reach it. Optional, so a path with a comma (which
    // `-Wl,-rpath,` would split) is left out rather than disabling the dylib.
    let abs_deps = if deps_dir.is_absolute() { deps_dir.to_path_buf() } else { best_canonical(deps_dir) };
    if abs_deps.is_absolute()
        && let Some(abs) = abs_deps.to_str()
    {
        push_unique(abs.to_string());
    }

    Some(entries)
}

/// Propagated `-C` codegen flags that affect ABI, ISA, or symbol mangling of
/// the dev dylib.
const DYLIB_CODEGEN_KEYS: &[&str] = &[
    "target-cpu",
    "target-feature",
    "relocation-model",
    "code-model",
    "symbol-mangling-version",
    "force-frame-pointers",
];

fn collect_propagated_codegen_flags(inv: &Invocation<'_>) -> Vec<(String, Option<String>)> {
    let mut flags = Vec::new();
    for (k, v) in codegen_options(inv.hashed.iter().copied()) {
        if DYLIB_CODEGEN_KEYS.contains(&k.as_ref()) {
            flags.push((k.into_owned(), v.map(str::to_owned)));
        }
    }
    flags
}

/// The user's own linker choice on the link unit (`-C linker`,
/// `-C linker-flavor`, `-C linker-features`), forwarded to the dylib build
/// and part of its `T` hash.
fn user_linker_flags(inv: &Invocation<'_>) -> Vec<String> {
    codegen_options(inv.hashed.iter().copied())
        .filter(|(k, _)| matches!(k.as_ref(), "linker" | "linker-flavor" | "linker-features"))
        .filter_map(|(k, v)| v.map(|val| format!("-C{k}={val}")))
        .collect()
}

/// Extracts Forge-injected linker flags (macOS `-Clinker=<cc>`, Linux
/// `-Clink-arg=-B...`, `-Clink-arg=-fuse-ld=...`, `-Clinker-features=...`) from
/// `extra` so `forge_devdeps` uses the exact same linker as the link unit.
fn extract_injected_linker_flags(extra: &[String]) -> Vec<String> {
    extra
        .iter()
        .filter(|arg| {
            arg.starts_with("-Clinker=")
                || arg.starts_with("-Clinker-flavor=")
                || arg.starts_with("-Clinker-features=")
                || arg.starts_with("-Clink-arg=-B")
                || arg.starts_with("-Clink-arg=-fuse-ld=")
        })
        .cloned()
        .collect()
}

/// Computes a deterministic 64-hex content hash for closure `T` and toolchain /
/// codegen settings. Independent of checkout / target directory paths so
/// multiple worktrees with identical lockfiles share the same cached dylib.
#[allow(clippy::too_many_arguments)]
pub(crate) fn compute_t_hash(
    rustc_id: &str,
    backend_id: &str,
    target: &str,
    opt_level: &str,
    inv: &Invocation<'_>,
    linker_flags: &[String],
    members: &[ThirdPartyMember],
    native_dirs: &[(String, String)],
) -> String {
    let mut h = Hasher::derive_key("forge dev-dylib v1");
    h.field(rustc_id);
    h.field(backend_id);
    h.field(target);
    h.field(opt_level);
    for (k, v) in collect_propagated_codegen_flags(inv) {
        h.field(&k);
        h.field(v.as_deref().unwrap_or(""));
    }
    h.field(linker_flags.len().to_string());
    for lf in linker_flags {
        h.field(lf);
    }
    let user_linker = user_linker_flags(inv);
    h.field(user_linker.len().to_string());
    for lf in &user_linker {
        h.field(lf);
    }
    // Sort members by (crate_name, rlib_id) so hash is checkout-path-independent.
    let mut keyed_members: Vec<(&str, String)> = members
        .iter()
        .map(|m| {
            let (id, _) = extern_id(&m.rlib_path);
            (m.crate_name.as_str(), id)
        })
        .collect();
    keyed_members.sort();
    h.field(keyed_members.len().to_string());
    for (name, id) in &keyed_members {
        h.field(name);
        h.field(id);
    }
    // Include sorted native library names if any (native_dirs can be target-dir
    // specific, so hash the relative count / crate-level native_libs rather than
    // absolute OUT_DIR paths to preserve cross-worktree sharing).
    let mut sorted_dir_kinds: BTreeMap<&str, usize> = BTreeMap::new();
    for (k, _) in native_dirs {
        *sorted_dir_kinds.entry(k.as_str()).or_default() += 1;
    }
    for (k, count) in sorted_dir_kinds {
        h.field(k);
        h.field(count.to_string());
    }
    h.hex()
}

/// Path to the negative fallback cache marker for `t_hash`.
pub(crate) fn fallback_marker_path(cache_dir: &Path, t_hash: &str) -> PathBuf {
    let prefix = t_hash.get(..24).unwrap_or(t_hash);
    cache_dir.join(format!("{FALLBACK_PREFIX}{prefix}"))
}

/// Returns true if a non-expired negative cache marker exists at `path`.
pub(crate) fn has_fresh_fallback_marker(path: &Path) -> bool {
    let Ok(md) = fs::metadata(path) else {
        return false;
    };
    if !md.is_file() {
        return false;
    }
    if let Ok(mtime) = md.modified()
        && let Ok(age) = SystemTime::now().duration_since(mtime)
        && age > FALLBACK_TTL
    {
        let _ = fs::remove_file(path);
        return false;
    }
    true
}

/// Writes a negative cache marker atomically and prunes expired or excess
/// markers in the same cache directory.
pub(crate) fn write_fallback_marker(path: &Path, note: &str) {
    let Some(dir) = path.parent() else {
        return;
    };
    if store::create_private_dir_all(dir).is_err() {
        return;
    }
    if write_file_atomic(path, note.as_bytes()).is_ok() {
        prune_fallback_cache(dir);
    }
}

fn prune_fallback_cache(cache_dir: &Path) {
    let Ok(entries) = fs::read_dir(cache_dir) else {
        return;
    };
    let now = SystemTime::now();
    let mut kept: Vec<(PathBuf, SystemTime)> = Vec::new();
    for entry in entries.flatten() {
        let file_name = entry.file_name();
        let Some(name) = file_name.to_str() else { continue };
        if !name.starts_with(FALLBACK_PREFIX) || name.contains(".forge-tmp-") {
            continue;
        }
        let path = entry.path();
        let Ok(md) = entry.metadata() else { continue };
        if !md.is_file() {
            continue;
        }
        let mtime = md.modified().unwrap_or(UNIX_EPOCH);
        if now.duration_since(mtime).is_ok_and(|age| age > FALLBACK_TTL) {
            let _ = fs::remove_file(&path);
        } else {
            kept.push((path, mtime));
        }
    }
    if kept.len() > MAX_FALLBACK_ENTRIES {
        kept.sort_by_key(|(_, mtime)| *mtime);
        let drop_count = kept.len() - MAX_FALLBACK_ENTRIES;
        for (path, _) in kept.into_iter().take(drop_count) {
            let _ = fs::remove_file(path);
        }
    }
}

fn prune_dylib_cache(dylib_cache_dir: &Path) {
    let Ok(entries) = fs::read_dir(dylib_cache_dir) else {
        return;
    };
    let mut dylibs: Vec<(PathBuf, SystemTime)> = Vec::new();
    for entry in entries.flatten() {
        let file_name = entry.file_name();
        let Some(name) = file_name.to_str() else { continue };
        if !name.starts_with("libforge_devdeps-") || name.contains(".forge-tmp-") {
            continue;
        }
        let path = entry.path();
        let Ok(md) = entry.metadata() else { continue };
        if !md.is_file() {
            continue;
        }
        dylibs.push((path, md.modified().unwrap_or(UNIX_EPOCH)));
    }
    if dylibs.len() > MAX_CACHED_DYLIBS {
        dylibs.sort_by_key(|(_, mtime)| *mtime);
        let drop_count = dylibs.len() - MAX_CACHED_DYLIBS;
        for (path, _) in dylibs.into_iter().take(drop_count) {
            let _ = fs::remove_file(path);
        }
    }
}

/// Materializes `src` at `dest` atomically (preferring hardlink when on the
/// same filesystem, falling back to copy + atomic rename).
fn publish_dylib_atomic(src: &Path, dest: &Path) -> std::io::Result<()> {
    let Some(dir) = dest.parent() else {
        return Err(std::io::Error::new(std::io::ErrorKind::InvalidInput, "no dest parent"));
    };
    fs::create_dir_all(dir)?;
    let name = dest.file_name().and_then(OsStr::to_str).unwrap_or("libforge_devdeps");
    let unique = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos());
    let tmp = dir.join(format!(".{name}.forge-tmp-{}-{unique}", std::process::id()));
    let _ = fs::remove_file(&tmp);
    let staged = fs::hard_link(src, &tmp).or_else(|_| fs::copy(src, &tmp).map(|_| ()));
    if let Err(e) = staged {
        let _ = fs::remove_file(&tmp);
        return Err(e);
    }
    if let Err(e) = fs::rename(&tmp, dest) {
        let _ = fs::remove_file(&tmp);
        return Err(e);
    }
    Ok(())
}

/// Active dev-dylib fallback plan carried across the link unit's rustc run.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct DevDylibFallback {
    pub injected_flags: Vec<String>,
    pub marker_path: PathBuf,
    pub dylib_hash: String,
}

/// Outcome of preparing dev-dylib linkage for a link unit.
pub(crate) enum PrepareOutcome {
    /// Not applicable (feature off, preflight rejected, empty `T`, or cached
    /// negative fallback). Proceed with normal static link silently.
    Inactive,
    /// Skipped with a concise user-facing diagnostic (deny-listed crate or
    /// dylib compilation failure). Proceed with normal static link.
    SkippedWithNote { note: String, detail: String },
    /// Dylib is ready on disk; append `fallback.injected_flags` to `extra`,
    /// mark unit uncacheable (`"dev-dylib"`), and retry statically on failure.
    Ready {
        fallback: DevDylibFallback,
        dylib_built: bool,
        member_count: usize,
    },
}

/// Removes the contiguous `injected` slice from `extra` when retrying a failed
/// dev-dylib link statically.
pub(crate) fn strip_injected_flags(extra: &[String], injected: &[String]) -> Option<Vec<String>> {
    if injected.is_empty() || injected.len() > extra.len() {
        return None;
    }
    let pos = extra.windows(injected.len()).position(|w| w == injected)?;
    let mut out = Vec::with_capacity(extra.len() - injected.len());
    out.extend_from_slice(&extra[..pos]);
    out.extend_from_slice(&extra[pos + injected.len()..]);
    Some(out)
}

/// Returns true when rustc's failure output looks like a link or
/// dependency-format failure attributable to dev-dylib injection (as opposed to
/// an ordinary compile error in the user's crate).
pub(crate) fn is_dev_dylib_failure(stderr: &[u8]) -> bool {
    if is_linker_failure(stderr) {
        return true;
    }
    let text = String::from_utf8_lossy(stderr);
    text.lines().any(|line| {
        line.contains("forge_devdeps")
            || line.contains("cannot satisfy dependencies so")
            || line.contains("cannot prefer dynamic")
            || line.contains("multiple matching crates")
            || line.contains("found invalid metadata files for crate")
            || line.contains("E0460")
            || line.contains("E0463")
            || line.contains("E0464")
            || line.contains("E0465")
            || line.contains("E0519")
            || (line.contains("error") && (line.contains("dylib") || line.contains("dynamic linking")))
    })
}

/// Why [`build_dev_dylib`] produced no dylib.
#[derive(Debug)]
enum BuildError {
    /// rustc ran and failed to compile or link the dylib, or wrote none: the
    /// same `T` fails the same way, so the negative cache records it.
    Rustc(String),
    /// Local setup or I/O (temp dir, source file, spawning rustc, publishing
    /// the dylib): it may pass next time, so nothing is cached.
    Local(String),
}

#[allow(clippy::too_many_arguments)]
fn build_dev_dylib(
    ctx: &Ctx,
    inv: &Invocation<'_>,
    preflight: &PreflightOk,
    compiler: &[String],
    sdkroot: Option<&str>,
    uses_forge: bool,
    bootstrap: bool,
    linker_flags: &[String],
    members: &[ThirdPartyMember],
    native_dirs: &[(String, String)],
    short_hash: &str,
    dylib_name: &str,
    global_cache_path: Option<&Path>,
    deps_dylib_path: &Path,
) -> Result<(), BuildError> {
    let build_dir = PrivateDir::new("dev-dylib").map_err(|e| BuildError::Local(format!("temp dir failed: {e}")))?;
    let src_path = build_dir.path().join("forge_devdeps.rs");
    let src = generate_dylib_source(members.len());
    fs::write(&src_path, src.as_bytes()).map_err(|e| BuildError::Local(format!("write source failed: {e}")))?;

    let mut cmd = Command::new(&compiler[0]);
    cmd.args(&compiler[1..]);
    cmd.args([
        "--edition=2021",
        "--crate-name",
        "forge_devdeps",
        "--crate-type",
        "dylib",
        "-C",
        "prefer-dynamic",
        "-C",
        &format!("metadata={short_hash}"),
        "-C",
        &format!("extra-filename=-{short_hash}"),
        "-C",
        &format!("opt-level={}", preflight.opt_level),
    ]);
    cmd.arg("--out-dir").arg(build_dir.path());
    if uses_forge
        && let Some(backend) = ctx.backend.as_deref()
    {
        cmd.arg(format!("-Zcodegen-backend={backend}"));
    }
    if let Some((_, sysroot_arg)) = inv.hashed.iter().rev().find(|(flag, _)| *flag == "--sysroot") {
        cmd.arg("--sysroot").arg(sysroot_arg);
    }
    for (k, v) in collect_propagated_codegen_flags(inv) {
        match v {
            Some(val) => cmd.arg(format!("-C{k}={val}")),
            None => cmd.arg(format!("-C{k}")),
        };
    }
    for lf in linker_flags {
        cmd.arg(lf);
    }
    // Also forward any explicit user linker choice from `inv.hashed`.
    cmd.args(user_linker_flags(inv));
    if preflight.is_macos {
        cmd.arg(format!("-Clink-arg=-Wl,-install_name,@rpath/{dylib_name}"));
    } else {
        cmd.arg(format!("-Clink-arg=-Wl,-soname,{dylib_name}"));
    }

    // Add dependency search dirs (from link unit + every member's parent dir).
    let mut dep_dirs_seen: BTreeSet<String> = BTreeSet::new();
    for d in &inv.dep_dirs {
        dep_dirs_seen.insert((*d).to_string());
    }
    for m in members {
        if let Some(parent) = m.rlib_path.parent().and_then(Path::to_str) {
            dep_dirs_seen.insert(parent.to_string());
        }
    }
    for d in dep_dirs_seen {
        cmd.arg("-L").arg(format!("dependency={d}"));
    }

    // Add native/framework search dirs from `T` and the link unit.
    let mut native_seen: BTreeSet<(String, String)> = BTreeSet::new();
    for (k, d) in native_dirs {
        native_seen.insert((k.clone(), d.clone()));
    }
    for (k, d) in &inv.search_dirs {
        native_seen.insert(((*k).to_string(), (*d).to_string()));
    }
    for (k, d) in native_seen {
        if k == "all" {
            cmd.arg("-L").arg(d);
        } else {
            cmd.arg("-L").arg(format!("{k}={d}"));
        }
    }

    // Add `--extern forge_dep_<i>=<rlib>` (plus sibling `.rmeta` when present,
    // required by toolchains using `-Zembed-metadata=no` stub rlibs) for every
    // member in `T`.
    for (i, m) in members.iter().enumerate() {
        let Some(p) = m.rlib_path.to_str() else {
            return Err(BuildError::Local("non-UTF-8 rlib path".to_string()));
        };
        cmd.arg("--extern").arg(format!("forge_dep_{i}={p}"));
        let rmeta = m.rlib_path.with_extension("rmeta");
        if rmeta.is_file()
            && let Some(rmeta_str) = rmeta.to_str()
        {
            cmd.arg("--extern").arg(format!("forge_dep_{i}={rmeta_str}"));
        }
    }
    cmd.arg(&src_path);

    if bootstrap {
        cmd.env("RUSTC_BOOTSTRAP", "1");
    }
    if let Some(sdk) = sdkroot {
        cmd.env("SDKROOT", sdk);
    }
    cmd.env_remove(LLVM_CODEGEN_ENV);
    cmd.env_remove("__FORGE_LAZY_LIB");
    for name in FRONT_END_ONLY_ENV {
        cmd.env_remove(name);
    }
    crate::s3::strip_child_env(&mut cmd);

    cmd.stdin(Stdio::null()).stdout(Stdio::piped()).stderr(Stdio::piped());
    let output = cmd.output().map_err(|e| BuildError::Local(format!("failed to spawn rustc: {e}")))?;
    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        let first_err = stderr
            .lines()
            .find(|l| l.contains("error"))
            .or_else(|| stderr.lines().find(|l| !l.trim().is_empty()))
            .unwrap_or("rustc exited with non-zero status");
        return Err(BuildError::Rustc(first_err.trim().to_string()));
    }

    let built = build_dir.path().join(dylib_name);
    if !built.is_file() {
        return Err(BuildError::Rustc(format!("expected dylib output missing: {dylib_name}")));
    }

    if let Some(cache_path) = global_cache_path {
        if let Some(cache_parent) = cache_path.parent() {
            let _ = store::create_private_dir_all(cache_parent);
        }
        if publish_dylib_atomic(&built, cache_path).is_ok() {
            if let Some(cache_parent) = cache_path.parent() {
                prune_dylib_cache(cache_parent);
            }
            publish_dylib_atomic(cache_path, deps_dylib_path)
                .map_err(|e| BuildError::Local(format!("publish dylib failed: {e}")))?;
            return Ok(());
        }
    }

    publish_dylib_atomic(&built, deps_dylib_path).map_err(|e| BuildError::Local(format!("publish dylib failed: {e}")))?;
    Ok(())
}

/// Runs preflight, closure `T` computation, deny-list check, negative cache
/// lookup, and (if needed) locked dylib compilation for a link unit.
#[allow(clippy::too_many_arguments)]
pub(crate) fn prepare_link(
    ctx: &Ctx,
    inv: &Invocation<'_>,
    compiler: &[String],
    expanded: &[String],
    extra: &[String],
    sdkroot: Option<&str>,
    uses_forge: bool,
    bootstrap: bool,
    clippy: bool,
    cache_dir: &Path,
) -> PrepareOutcome {
    if !ctx.dev_dylib {
        return PrepareOutcome::Inactive;
    }
    let has_cargo_bin_name = std::env::var_os("CARGO_BIN_NAME").is_some();
    let can_use_unstable = ctx.can_use_dev_dylib_unstable(uses_forge);
    let sysroot = rustc_sysroot(ctx, inv, compiler.last().map(String::as_str));
    let forge_lto = std::env::var("FORGE_LTO").ok();
    let preflight = match check_preflight(&PreflightInput {
        host_os: std::env::consts::OS,
        host_triple: &ctx.host,
        inv,
        expanded,
        has_cargo_bin_name,
        can_use_unstable,
        clippy,
        sysroot,
        forge_lto: forge_lto.as_deref(),
    }) {
        Ok(ok) => ok,
        Err(_) => return PrepareOutcome::Inactive,
    };
    if !rustlib_has_dynamic_std(&preflight.rustlib_dir, preflight.is_macos) {
        return PrepareOutcome::Inactive;
    }

    let (members, native_dirs) = match compute_closure(inv) {
        ClosureResult::Empty | ClosureResult::NonProcMacroDylibExtern => return PrepareOutcome::Inactive,
        ClosureResult::DenyListed(bad) => {
            let note = format!(
                "forge: dev-dylib skipped for `{}`: `{bad}` uses link-section registration; using static link",
                inv.crate_name
            );
            return PrepareOutcome::SkippedWithNote {
                note,
                detail: format!("deny-listed:{bad}"),
            };
        }
        ClosureResult::Ready { members, native_dirs } => (members, native_dirs),
    };

    let deps_dir = resolve_deps_dir(inv.out_dir, &inv.dep_dirs);
    let Some(rpaths) = compute_rpaths(inv.out_dir, &deps_dir, &preflight.rustlib_dir, preflight.is_macos) else {
        return PrepareOutcome::Inactive;
    };

    let linker_flags = extract_injected_linker_flags(extra);
    let backend_id = if uses_forge { ctx.backend_id.as_str() } else { "llvm" };
    let t_hash = compute_t_hash(
        &ctx.rustc_id,
        backend_id,
        &preflight.target,
        &preflight.opt_level,
        inv,
        &linker_flags,
        &members,
        &native_dirs,
    );
    let marker_path = fallback_marker_path(cache_dir, &t_hash);
    if has_fresh_fallback_marker(&marker_path) {
        return PrepareOutcome::Inactive;
    }

    let short_hash = &t_hash[..16];
    let dylib_name = dylib_filename(short_hash, preflight.is_macos);
    let deps_dylib_path = deps_dir.join(&dylib_name);
    let global_cache_dir = (!ctx.no_store).then(|| cache_dir.join("dev-dylib"));
    let global_cache_path = global_cache_dir.as_ref().map(|d| d.join(&dylib_name));

    let mut dylib_built = false;
    if !deps_dylib_path.is_file() {
        // Acquire exclusive lock per `t_hash` so concurrent test harness links
        // build `libforge_devdeps` once and reuse it.
        let lock_dir = global_cache_dir
            .clone()
            .unwrap_or_else(|| deps_dir.join(".forge-ids"));
        let _ = store::create_private_dir_all(&lock_dir);
        let lock_path = lock_dir.join(format!("dev-dylib-{short_hash}.lock"));
        let _lock = File::options()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .open(&lock_path)
            .ok()
            .and_then(|f| LockedFile::exclusive(f).ok());

        // Re-check after acquiring the lock: the link that held it may have
        // failed to build the dylib (or to link against it) and recorded the
        // negative marker, which the links waiting on it must not repeat.
        if has_fresh_fallback_marker(&marker_path) {
            return PrepareOutcome::Inactive;
        }
        if !deps_dylib_path.is_file() {
            let mut restored_from_cache = false;
            if let Some(cache_path) = global_cache_path.as_deref()
                && cache_path.is_file()
                && publish_dylib_atomic(cache_path, &deps_dylib_path).is_ok()
            {
                restored_from_cache = true;
            }
            if !restored_from_cache {
                match build_dev_dylib(
                    ctx,
                    inv,
                    &preflight,
                    compiler,
                    sdkroot,
                    uses_forge,
                    bootstrap,
                    &linker_flags,
                    &members,
                    &native_dirs,
                    short_hash,
                    &dylib_name,
                    global_cache_path.as_deref(),
                    &deps_dylib_path,
                ) {
                    Ok(()) => dylib_built = true,
                    Err(err) => {
                        let (err, persistent) = match err {
                            BuildError::Rustc(err) => (err, true),
                            BuildError::Local(err) => (err, false),
                        };
                        let note = format!(
                            "forge: dev-dylib build failed for `{}`, falling back to static link ({err})",
                            inv.crate_name
                        );
                        if persistent {
                            write_fallback_marker(&marker_path, &format!("{note}\n"));
                        }
                        let kind = if persistent { "build-failed" } else { "build-io-failed" };
                        return PrepareOutcome::SkippedWithNote {
                            note,
                            detail: format!("{kind}:{err}"),
                        };
                    }
                }
            }
        }
    }

    let Some(dylib_str) = deps_dylib_path.to_str() else {
        return PrepareOutcome::Inactive;
    };
    let mut injected_flags = Vec::with_capacity(2 + rpaths.len());
    injected_flags.push("-Zunstable-options".to_string());
    injected_flags.push(format!("--extern=force:forge_devdeps={dylib_str}"));
    for rp in rpaths {
        injected_flags.push(format!("-Clink-arg=-Wl,-rpath,{rp}"));
    }

    PrepareOutcome::Ready {
        fallback: DevDylibFallback {
            injected_flags,
            marker_path,
            dylib_hash: short_hash.to_string(),
        },
        dylib_built,
        member_count: members.len(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse_inv<'a>(args: &[&'a str]) -> Invocation<'a> {
        Invocation::parse(args.iter().copied()).expect("valid compilation invocation")
    }

    /// `<temp>/proj/target/debug/<sub>`: `Invocation::parse` needs an
    /// absolute `--out-dir`, and `/tmp/...` is not one on Windows.
    fn proj_out_dir(sub: &str) -> String {
        std::env::temp_dir()
            .join("proj")
            .join("target")
            .join("debug")
            .join(sub)
            .to_string_lossy()
            .into_owned()
    }

    fn base_bin_args(out_dir: &str) -> Vec<&str> {
        vec![
            "--crate-name",
            "app",
            "src/main.rs",
            "--crate-type",
            "bin",
            "--emit=dep-info,link",
            "--out-dir",
            out_dir,
        ]
    }

    #[test]
    fn toggle_parsing_is_strictly_opt_in() {
        assert!(!parse_toggle(None));
        assert!(!parse_toggle(Some("")));
        assert!(!parse_toggle(Some("0")));
        assert!(!parse_toggle(Some("false")));
        assert!(!parse_toggle(Some("off")));
        assert!(!parse_toggle(Some("no")));
        assert!(!parse_toggle(Some("auto")));
        assert!(parse_toggle(Some("1")));
        assert!(parse_toggle(Some("true")));
        assert!(parse_toggle(Some("TRUE")));
        assert!(parse_toggle(Some("on")));
        assert!(parse_toggle(Some("yes")));
    }

    #[test]
    fn third_party_classification_excludes_workspace_and_patch_path_deps() {
        let dir = store::test_dir("dev-dylib-third-party");
        let ws = dir.join("workspace");
        let ws_member = ws.join("crates/core");
        let patch_outside = dir.join("patched-serde");
        let cargo_home = dir.join("cargo-home");
        let reg_crate = cargo_home.join("registry/src/index.crates.io-abc/serde-1.0.215");
        let git_crate = cargo_home.join("git/checkouts/foo-1234/deadbeef");
        for p in [&ws_member, &patch_outside, &reg_crate, &git_crate] {
            fs::create_dir_all(p).unwrap();
        }

        // Real registry & git deps outside workspace are third-party.
        assert!(is_third_party_crate(Some(&reg_crate), Some(&ws), Some(&cargo_home), false));
        assert!(is_third_party_crate(Some(&git_crate), Some(&ws), Some(&cargo_home), false));
        // Primary package is never third-party, even if located inside cargo_home.
        assert!(!is_third_party_crate(Some(&reg_crate), Some(&ws), Some(&cargo_home), true));
        // Workspace crate is never third-party.
        assert!(!is_third_party_crate(Some(&ws_member), Some(&ws), Some(&cargo_home), false));
        // `[patch]` or sibling path dep outside workspace is NEVER misclassified as third-party.
        assert!(!is_third_party_crate(Some(&patch_outside), Some(&ws), Some(&cargo_home), false));
        // Building inside a registry crate checkout itself is not third-party.
        assert!(!is_third_party_crate(Some(&reg_crate), Some(&reg_crate), Some(&cargo_home), false));
        // Missing manifest or relative manifest is conservatively false.
        assert!(!is_third_party_crate(None, Some(&ws), Some(&cargo_home), false));
        assert!(!is_third_party_crate(Some(Path::new("crates/foo")), Some(&ws), Some(&cargo_home), false));

        // CI layout where CARGO_HOME is inside the workspace root still classifies registry deps properly.
        let ci_ch = ws.join(".cargo");
        let ci_reg = ci_ch.join("registry/src/idx/itoa-1.0.0");
        fs::create_dir_all(&ci_reg).unwrap();
        assert!(is_third_party_crate(Some(&ci_reg), Some(&ws), Some(&ci_ch), false));

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn graph_record_round_trips_and_validates() {
        let rec = CrateGraphRecord {
            crate_name: "dep_b".into(),
            is_third_party: true,
            externs: vec![("dep_a".into(), PathBuf::from("/tmp/deps/libdep_a-111.rmeta"))],
            has_unknown_bare_extern: false,
            native_dirs: vec![("native".into(), "/tmp/build/out".into())],
            native_libs: vec!["static=foo".into()],
        };
        let text = serialize_graph(&rec).unwrap();
        assert!(is_graph_record("/deps/.forge-ids/libdep_b-222.rlib.forge-graph", text.as_bytes()));
        assert!(!is_graph_record("/deps/libdep_b-222.rlib.forge-graph", text.as_bytes()));
        assert_eq!(parse_graph_text(&text), Some(rec));
        assert_eq!(parse_graph_text("bad-header\n"), None);
    }

    #[test]
    fn preflight_checks_os_target_crate_type_opt_panic_lto_crt_static_and_build_std() {
        let sysroot = Path::new("/opt/rust/sysroot");
        let deps_out = proj_out_dir("deps");
        let check_lto = |host_os: &str, host_triple: &str, extra: &[&str], bin_name: bool, forge_lto: Option<&str>| {
            let mut args = base_bin_args(&deps_out);
            args.extend_from_slice(extra);
            let expanded: Vec<String> = args.iter().map(|s| (*s).to_string()).collect();
            let inv = parse_inv(&args);
            check_preflight(&PreflightInput {
                host_os,
                host_triple,
                inv: &inv,
                expanded: &expanded,
                has_cargo_bin_name: bin_name,
                can_use_unstable: true,
                clippy: false,
                sysroot: Some(sysroot),
                forge_lto,
            })
        };
        let check = |host_os: &str, host_triple: &str, extra: &[&str], bin_name: bool| {
            check_lto(host_os, host_triple, extra, bin_name, None)
        };

        // Native Linux GNU & macOS pass at default (opt-level=0) and opt-level=1.
        assert!(check("linux", "x86_64-unknown-linux-gnu", &[], true).is_ok());
        assert!(check("linux", "x86_64-unknown-linux-gnu", &["-Copt-level=1"], true).is_ok());
        assert!(check("macos", "aarch64-apple-darwin", &[], true).is_ok());
        assert!(check("macos", "aarch64-apple-darwin", &["-C", "opt-level=1"], true).is_ok());

        // Windows & Linux musl & cross targets are rejected.
        assert_eq!(check("windows", "x86_64-pc-windows-msvc", &[], true), Err("unsupported host OS"));
        assert_eq!(check("linux", "x86_64-unknown-linux-musl", &[], true), Err("only Linux GNU supported"));
        assert_eq!(
            check("macos", "aarch64-apple-darwin", &["--target", "x86_64-unknown-linux-gnu"], true),
            Err("cross target")
        );

        // Opt-level 2/3/s/z rejected.
        for lvl in ["2", "3", "s", "z"] {
            let flag = format!("-Copt-level={lvl}");
            assert_eq!(check("macos", "aarch64-apple-darwin", &[&flag], true), Err("opt-level > 1"));
        }

        // LTO, panic=abort, +crt-static, prefer-dynamic, --extern force:, -Zbuild-std rejected.
        assert_eq!(check("macos", "aarch64-apple-darwin", &["-Clto=thin"], true), Err("lto enabled"));
        assert_eq!(check("macos", "aarch64-apple-darwin", &["-Clto"], true), Err("lto enabled"));
        assert!(check("macos", "aarch64-apple-darwin", &["-Clto=off"], true).is_ok());
        assert_eq!(check("macos", "aarch64-apple-darwin", &["-Cpanic=abort"], true), Err("panic != unwind"));
        assert_eq!(
            check("linux", "x86_64-unknown-linux-gnu", &["-Ctarget-feature=+crt-static"], true),
            Err("crt-static enabled")
        );
        assert!(
            check(
                "linux",
                "x86_64-unknown-linux-gnu",
                &["-Ctarget-feature=+crt-static,-crt-static"],
                true
            )
            .is_ok()
        );
        assert_eq!(
            check("macos", "aarch64-apple-darwin", &["-Cprefer-dynamic"], true),
            Err("prefer-dynamic already set")
        );
        assert_eq!(
            check("macos", "aarch64-apple-darwin", &["--extern", "force:foo=/tmp/libfoo.dylib"], true),
            Err("explicit --extern force: present")
        );
        assert_eq!(
            check("macos", "aarch64-apple-darwin", &["--extern", "std=/tmp/libstd-123.rlib"], true),
            Err("build-std enabled")
        );

        // Forge whole-program LTO (`FORGE_LTO` set and not `0`): rustc sees no
        // `-C lto`, as the front-end sets `lto = false` for Cargo.
        for on in ["1", "auto", "fat"] {
            assert_eq!(
                check_lto("linux", "x86_64-unknown-linux-gnu", &[], true, Some(on)),
                Err("forge lto enabled"),
                "FORGE_LTO={on}"
            );
        }
        for off in ["0", "", "local"] {
            assert!(check_lto("linux", "x86_64-unknown-linux-gnu", &[], true, Some(off)).is_ok(), "FORGE_LTO={off:?}");
        }

        // Sanitizers and coverage instrumentation.
        for flags in [
            &["-Zsanitizer=address"][..],
            &["-Z", "sanitizer=thread"][..],
            &["-Cinstrument-coverage"][..],
            &["-C", "instrument-coverage=all"][..],
            &["-Cinstrument_coverage=yes"][..],
        ] {
            assert_eq!(
                check("macos", "aarch64-apple-darwin", flags, true),
                Err("sanitizer or coverage enabled"),
                "{flags:?}"
            );
        }
        assert!(check("macos", "aarch64-apple-darwin", &["-Cinstrument-coverage=off"], true).is_ok());

        // Test harness passes (even with `--crate-type lib --test` as Cargo invokes unit tests).
        let unit_test_args = [
            "--crate-name", "ws", "src/lib.rs", "--crate-type", "lib", "--test",
            "--emit=dep-info,link", "--out-dir", deps_out.as_str(),
        ];
        let unit_test_exp: Vec<String> = unit_test_args.iter().map(|s| (*s).to_string()).collect();
        let unit_test_inv = parse_inv(&unit_test_args);
        assert!(check_preflight(&PreflightInput {
            host_os: "macos",
            host_triple: "aarch64-apple-darwin",
            inv: &unit_test_inv,
            expanded: &unit_test_exp,
            has_cargo_bin_name: false,
            can_use_unstable: true,
            clippy: false,
            sysroot: Some(sysroot),
            forge_lto: None,
        })
        .is_ok());

        // Disallowed crate types: lib, rlib, dylib, cdylib, staticlib, proc-macro, build script.
        for ty in ["lib", "rlib", "dylib", "cdylib", "staticlib", "proc-macro"] {
            let args = [
                "--crate-name", "foo", "src/lib.rs", "--crate-type", ty,
                "--emit=dep-info,link", "--out-dir", deps_out.as_str(),
            ];
            let exp: Vec<String> = args.iter().map(|s| (*s).to_string()).collect();
            let inv = parse_inv(&args);
            assert!(
                check_preflight(&PreflightInput {
                    host_os: "macos",
                    host_triple: "aarch64-apple-darwin",
                    inv: &inv,
                    expanded: &exp,
                    has_cargo_bin_name: false,
                    can_use_unstable: true,
                    clippy: false,
                    sysroot: Some(sysroot),
                    forge_lto: None,
                })
                .is_err(),
                "crate-type={ty} must be rejected"
            );
        }

        let bs_out = proj_out_dir("build/foo");
        let bs_args = [
            "--crate-name", "build_script_build", "build.rs", "--crate-type", "bin",
            "--emit=dep-info,link", "--out-dir", bs_out.as_str(),
        ];
        let bs_exp: Vec<String> = bs_args.iter().map(|s| (*s).to_string()).collect();
        let bs_inv = parse_inv(&bs_args);
        assert_eq!(
            check_preflight(&PreflightInput {
                host_os: "macos",
                host_triple: "aarch64-apple-darwin",
                inv: &bs_inv,
                expanded: &bs_exp,
                has_cargo_bin_name: false,
                can_use_unstable: true,
                clippy: false,
                sysroot: Some(sysroot),
                forge_lto: None,
            }),
            Err("build script")
        );
    }

    #[test]
    fn closure_excludes_workspace_and_dependents_and_handles_multi_version_and_denylist() {
        let p = |name: &str| PathBuf::from(format!("/fake/deps/{name}"));
        let rec = |crate_name: &str, tp: bool, externs: &[(&str, &str)]| CrateGraphRecord {
            crate_name: crate_name.into(),
            is_third_party: tp,
            externs: externs.iter().map(|(s, f)| ((*s).into(), p(f))).collect(),
            has_unknown_bare_extern: false,
            native_dirs: Vec::new(),
            native_libs: Vec::new(),
        };

        // Graph:
        // - ws_lib (workspace) -> dep_b (3p, via pipelined .rmeta), syn_v1 (3p), syn_v2 (3p)
        // - dep_b (3p) -> dep_a (3p), pm_derive (proc-macro .dylib)
        // - tp_above_patch (3p) -> patched_local (not 3p), dep_a (3p)
        // Expected T: {dep_a, dep_b, syn (v1), syn (v2)}
        // Excluded: ws_lib, patched_local, tp_above_patch (depends on patched_local)
        let mut graphs: HashMap<PathBuf, CrateGraphRecord> = HashMap::new();
        graphs.insert(p("libdep_a-1.rlib"), rec("dep_a", true, &[]));
        graphs.insert(
            p("libdep_b-2.rlib"),
            rec("dep_b", true, &[("dep_a", "libdep_a-1.rmeta"), ("pm_derive", "libpm_derive-9.dylib")]),
        );
        graphs.insert(p("libsyn-100.rlib"), rec("syn", true, &[]));
        graphs.insert(p("libsyn-200.rlib"), rec("syn", true, &[]));
        graphs.insert(p("libpatched_local-3.rlib"), rec("patched_local", false, &[]));
        graphs.insert(
            p("libtp_above_patch-4.rlib"),
            rec("tp_above_patch", true, &[("patched_local", "libpatched_local-3.rmeta"), ("dep_a", "libdep_a-1.rmeta")]),
        );
        graphs.insert(
            p("libws_lib-5.rlib"),
            rec(
                "ws_lib",
                false,
                &[
                    ("dep_b", "libdep_b-2.rmeta"),
                    ("syn1", "libsyn-100.rmeta"),
                    ("syn2", "libsyn-200.rmeta"),
                    ("tp_above_patch", "libtp_above_patch-4.rmeta"),
                ],
            ),
        );

        let direct = vec![("ws_lib".into(), p("libws_lib-5.rlib"))];
        let res = compute_closure_with(
            &direct,
            |path| graphs.contains_key(path),
            |path| graphs.get(path).cloned(),
            |path| path.file_name().and_then(OsStr::to_str) == Some("libpm_derive-9.dylib"),
        );
        let ClosureResult::Ready { members, .. } = res else {
            panic!("expected Ready closure, got {res:?}");
        };
        let names: Vec<(&str, &Path)> = members.iter().map(|m| (m.crate_name.as_str(), m.rlib_path.as_path())).collect();
        assert_eq!(
            names,
            vec![
                ("dep_a", p("libdep_a-1.rlib").as_path()),
                ("dep_b", p("libdep_b-2.rlib").as_path()),
                ("syn", p("libsyn-100.rlib").as_path()),
                ("syn", p("libsyn-200.rlib").as_path()),
            ]
        );

        // Generated source assigns distinct aliases for multi-version `syn`.
        let src = generate_dylib_source(members.len());
        assert!(src.contains("extern crate forge_dep_2 as _;"));
        assert!(src.contains("extern crate forge_dep_3 as _;"));

        // Deny-list check: adding `linkme` / `inventory` / `ctor` anywhere in T triggers DenyListed.
        for denied in ["linkme", "inventory", "ctor", "dtor", "typetag", "distributed_slice"] {
            let mut g2 = graphs.clone();
            g2.insert(p("libbad-7.rlib"), rec(denied, true, &[]));
            g2.insert(p("libws_bad-8.rlib"), rec("ws_bad", false, &[("bad", "libbad-7.rmeta")]));
            let r2 = compute_closure_with(
                &[("ws_bad".into(), p("libws_bad-8.rlib"))],
                |path| g2.contains_key(path),
                |path| g2.get(path).cloned(),
                |_| false,
            );
            assert_eq!(r2, ClosureResult::DenyListed(denied.to_string()));
        }
    }

    #[test]
    fn rpaths_handle_profile_bin_deps_test_and_examples_on_macos_and_linux() {
        let dir = store::test_dir("dev-dylib-rpaths");
        let debug = dir.join("target/debug");
        let deps = debug.join("deps");
        let examples = debug.join("examples");
        let rustlib = dir.join("sysroot/lib/rustlib/host/lib");
        for p in [&deps, &examples, &rustlib] {
            fs::create_dir_all(p).unwrap();
        }
        let rustlib_s = rustlib.to_string_lossy().into_owned();
        // Last on every layout: the absolute `deps/` (an external `build.build-dir`).
        let deps_s = deps.to_string_lossy().into_owned();

        // macOS: binary/test in `deps/` needs both `@loader_path` and `@loader_path/deps`
        // (Cargo hardlinks binaries up to `target/debug/<bin>`).
        let mac_deps = compute_rpaths(&deps, &deps, &rustlib, true).unwrap();
        assert_eq!(mac_deps, vec!["@loader_path", "@loader_path/deps", &rustlib_s, &deps_s]);

        // macOS: binary in `target/debug/`
        let mac_debug = compute_rpaths(&debug, &deps, &rustlib, true).unwrap();
        assert_eq!(mac_debug, vec!["@loader_path/deps", "@loader_path", "@loader_path/../deps", &rustlib_s, &deps_s]);

        // macOS: example in `target/debug/examples/`
        let mac_ex = compute_rpaths(&examples, &deps, &rustlib, true).unwrap();
        assert_eq!(mac_ex, vec!["@loader_path/../deps", "@loader_path", "@loader_path/deps", &rustlib_s, &deps_s]);

        // Cargo per-unit build-dir layout: `target/debug/build/<pkg>/<hash>/out` -> `target/debug/deps`
        let unit_out = debug.join("build/app/deadbeef/out");
        fs::create_dir_all(&unit_out).unwrap();
        assert_eq!(resolve_deps_dir(&unit_out, &[]), deps);
        let mac_new = compute_rpaths(&unit_out, &deps, &rustlib, true).unwrap();
        assert_eq!(
            mac_new,
            vec![
                "@loader_path/../../../../deps",
                "@loader_path",
                "@loader_path/deps",
                "@loader_path/../deps",
                &rustlib_s,
                &deps_s,
            ]
        );

        // Linux: `$ORIGIN` equivalents
        let lin_deps = compute_rpaths(&deps, &deps, &rustlib, false).unwrap();
        assert_eq!(lin_deps, vec!["$ORIGIN", "$ORIGIN/deps", &rustlib_s, &deps_s]);
        let lin_ex = compute_rpaths(&examples, &deps, &rustlib, false).unwrap();
        assert_eq!(lin_ex, vec!["$ORIGIN/../deps", "$ORIGIN", "$ORIGIN/deps", &rustlib_s, &deps_s]);
        let lin_new = compute_rpaths(&unit_out, &deps, &rustlib, false).unwrap();
        assert_eq!(
            lin_new,
            vec!["$ORIGIN/../../../../deps", "$ORIGIN", "$ORIGIN/deps", "$ORIGIN/../deps", &rustlib_s, &deps_s]
        );

        // The absolute fallback is left out (not the whole dylib) when a comma
        // would split `-Wl,-rpath,`.
        let comma_deps = dir.join("a,b/target/debug/deps");
        fs::create_dir_all(&comma_deps).unwrap();
        assert_eq!(compute_rpaths(&comma_deps, &comma_deps, &rustlib, false).unwrap(), vec!["$ORIGIN", "$ORIGIN/deps", &rustlib_s]);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn negative_fallback_cache_writes_reads_and_respects_ttl() {
        let dir = store::test_dir("dev-dylib-neg-cache");
        let marker = fallback_marker_path(&dir, "0123456789abcdef0123456789abcdef");
        assert!(!has_fresh_fallback_marker(&marker));
        write_fallback_marker(&marker, "forge: dev-dylib failed\n");
        assert!(has_fresh_fallback_marker(&marker));
        assert!(marker.file_name().unwrap().to_string_lossy().starts_with(FALLBACK_PREFIX));
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn failure_classifier_distinguishes_dylib_and_link_errors_from_user_type_errors() {
        assert!(is_dev_dylib_failure(b"error: cannot satisfy dependencies so `foo` only shows up once\n"));
        assert!(is_dev_dylib_failure(b"error: linking with `cc` failed: exit status: 1\n"));
        assert!(is_dev_dylib_failure(b"error[E0464]: multiple matching crates for `forge_devdeps`\n"));
        assert!(!is_dev_dylib_failure(b"error[E0308]: mismatched types\n  --> src/main.rs:3:5\n"));
    }

    #[test]
    fn t_hash_covers_user_linker_choice() {
        let deps_out = proj_out_dir("deps");
        let hash = |extra: &[&str]| {
            let mut args = base_bin_args(&deps_out);
            args.extend_from_slice(extra);
            let inv = parse_inv(&args);
            compute_t_hash("rustc 1.0", "llvm", "x86_64-unknown-linux-gnu", "0", &inv, &[], &[], &[])
        };
        let base = hash(&[]);
        assert_eq!(base, hash(&["-Copt-level=0"]));
        let linker = hash(&["-Clinker=clang"]);
        let flavor = hash(&["-Clinker-flavor=gnu-lld-cc"]);
        let features = hash(&["-Clinker-features=-lld"]);
        assert_ne!(base, linker);
        assert_ne!(base, flavor);
        assert_ne!(base, features);
        assert_ne!(linker, hash(&["-Clinker=gcc"]));
        assert_ne!(linker, flavor);
    }

    #[test]
    fn strip_injected_flags_removes_exact_slice() {
        let extra = vec![
            "-Zcodegen-backend=/path/plugin.dylib".to_string(),
            "-Zunstable-options".to_string(),
            "--extern=force:forge_devdeps=/tmp/libforge_devdeps-1234.dylib".to_string(),
            "-Clink-arg=-Wl,-rpath,@loader_path".to_string(),
            "-Cincremental=/tmp/incr".to_string(),
        ];
        let injected = vec![
            "-Zunstable-options".to_string(),
            "--extern=force:forge_devdeps=/tmp/libforge_devdeps-1234.dylib".to_string(),
            "-Clink-arg=-Wl,-rpath,@loader_path".to_string(),
        ];
        assert_eq!(
            strip_injected_flags(&extra, &injected),
            Some(vec![
                "-Zcodegen-backend=/path/plugin.dylib".to_string(),
                "-Cincremental=/tmp/incr".to_string(),
            ])
        );
    }
}
