//! `forge <cargo command>`: cargo, with the Forge backend and the shared
//! build store.
//!
//! Every command line cargo accepts is accepted: `forge` runs the real
//! cargo with the same arguments. For the commands that compile it also
//! installs itself as `RUSTC_WRAPPER` (see `wrapper.rs`), which is where the
//! backend is chosen and the store is consulted. Everything else (`fmt`,
//! `metadata`, `add`, third-party subcommands, ...) is handed to cargo
//! untouched.

use std::borrow::Cow;
use std::collections::{BTreeMap, HashMap, HashSet, VecDeque};
use std::ffi::{OsStr, OsString};
use std::fs;
use std::io::Write;
#[cfg(unix)]
use std::os::unix::ffi::{OsStrExt, OsStringExt};
#[cfg(unix)]
use std::os::unix::fs::MetadataExt;
use std::path::{Path, PathBuf};
use std::io::{self, Read};
use std::process::{Command, Stdio};
use std::sync::Mutex;
use std::time::{Duration, Instant, SystemTime};

use crate::install::Json;
use crate::power::{self, Budget, Host, JobSettings, Jobs, Machine, Mode};
use crate::scheduler;
use crate::hash::{self, Hasher};
use crate::store::{self, GcOpts, Store, human, parse_size};
use crate::wrapper::{ConfigScope, FORGE_TARGETS, HOST_TARGET};

#[cfg(not(any(windows, target_os = "linux")))]
pub(crate) const PLUGIN: &str = "librustc_codegen_forge.dylib";
#[cfg(target_os = "linux")]
pub(crate) const PLUGIN: &str = "librustc_codegen_forge.so";
#[cfg(windows)]
pub(crate) const PLUGIN: &str = "rustc_codegen_forge.dll";

/// Can Forge compile the host's proc-macros (`--host-macros`) here: the
/// shared libraries rustc loads into itself. Where it can, it does unless
/// told not to (see [`host_macros`]).
const HOST_MACRO_HOST: bool = cfg!(any(
    all(target_os = "macos", any(target_arch = "aarch64", target_arch = "x86_64")),
    all(target_os = "linux", target_env = "gnu", any(target_arch = "aarch64", target_arch = "x86_64")),
));

/// The file cargo builds the plugin as, and `forge setup` installs, on a
/// host running `os` ([`std::env::consts::OS`]).
pub(crate) fn plugin_file_name(os: &str) -> &'static str {
    match os {
        "windows" => "rustc_codegen_forge.dll",
        "macos" | "ios" => "librustc_codegen_forge.dylib",
        _ => "librustc_codegen_forge.so",
    }
}

/// How `forge` treats a cargo subcommand.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Kind {
    /// Produces code that ships: Forge backend + store.
    Codegen,
    /// Test and bench harnesses (they catch panics): Forge backend +
    /// store, always unwinding.
    Tests,
    /// Generates no target code. `check`, `clippy`, `doc` and `fix` compile
    /// the host code of the build (build scripts, proc-macros and their
    /// libraries) as `build` does, with the Forge backend where `build`
    /// uses it: the units are the same ones in cargo's target directory.
    /// `package` and `publish` use the store without selecting the Forge
    /// backend, and still generate target code in their verification
    /// builds.
    Check,
    /// Does not compile, or is not cargo's own: passed through.
    Plain,
}

pub fn kind_of(subcommand: &str) -> Kind {
    match subcommand {
        "build" | "b" | "run" | "r" | "rustc" | "install" => Kind::Codegen,
        "test" | "t" | "bench" => Kind::Tests,
        "check" | "c" | "clippy" | "doc" | "d" | "rustdoc" | "fix" | "package" | "publish" => Kind::Check,
        _ => Kind::Plain,
    }
}

/// Frontend-only subcommands (`check`, `clippy`, `doc`, `fix`) that do not
/// perform full target codegen verification builds (unlike `package`/`publish`).
pub(crate) fn is_frontend_check(subcommand: Option<&str>) -> bool {
    matches!(subcommand, Some("check" | "c" | "clippy" | "doc" | "d" | "rustdoc" | "fix"))
}

/// Global options affecting Cargo configuration discovery.
#[derive(Debug, Default, PartialEq, Eq, Clone)]
pub struct ConfigArgs {
    pub(crate) overrides: Vec<String>,
    pub(crate) directory: Option<PathBuf>,
    unstable: Vec<String>,
}

/// A cargo command line, split into what `forge` consumes and what cargo
/// gets.
#[derive(Debug, Default, PartialEq, Eq)]
pub struct CargoArgs {
    pub toolchain: Option<String>,
    pub subcommand: Option<String>,
    /// Everything for cargo, in order, without forge's own flags.
    pub cargo: Vec<String>,
    pub llvm: bool,
    pub unwind: bool,
    pub no_store: bool,
    /// `--host-macros` (`Some(true)`) or `--no-host-macros` (`Some(false)`),
    /// the last one given: whether Forge compiles proc-macros and host
    /// libraries too. `None` leaves it to `FORGE_HOST_MACROS`, then to the
    /// default (see [`host_macros`]).
    pub host_macros: Option<bool>,
    /// `--no-llvm-fallback`: fail instead of compiling target code with
    /// LLVM (also `FORGE_NO_LLVM_FALLBACK=1`).
    pub no_llvm_fallback: bool,
    /// `--explain-misses` (also `FORGE_EXPLAIN_MISSES=1`): record what went
    /// into the key of every unit stored or reused, and say why units were
    /// compiled instead of taken from the store. Off, no unit pays for it.
    pub explain_misses: bool,
    pub quiet: bool,
    /// `--offline` or `--frozen` passed to Cargo (also disables remote S3 cache).
    pub offline: bool,
    pub profile: String,
    pub targets: Vec<String>,
    /// `--power`.
    pub power: Option<String>,
    /// `-j` / `--jobs`, which cargo gets too.
    pub jobs: Option<String>,
    /// Where the subcommand is in `cargo`.
    pub subcommand_at: usize,
    /// Global options needed to query the same configuration as the build.
    pub config_args: ConfigArgs,
    /// The directory of the package the command is about, when it is not
    /// the current one: `--manifest-path`, or `install --path`.
    pub project: Option<PathBuf>,
    /// `forge timings`: the event log cargo and every process it starts
    /// get as `FORGE_TIMINGS_LOG` (set on the child, not on this process).
    pub timings_log: Option<PathBuf>,
}

fn flag_value(args: &[String], a: &str, flag: &str, i: &mut usize) -> Option<String> {
    if let Some(v) = a.strip_prefix(flag).and_then(|r| r.strip_prefix('=')) {
        return Some(v.to_string());
    }
    if flag.len() == 2 && let Some(v) = a.strip_prefix(flag).filter(|v| !v.is_empty()) {
        return Some(v.to_string());
    }
    if a == flag {
        let v = args.get(*i).cloned();
        // The value stays in place for cargo; the loop must skip it.
        *i += v.is_some() as usize;
        return v;
    }
    None
}

/// Cargo lets short options cluster: `-qr` is `-q -r`, and the value of one
/// that takes a value ends the cluster (`-qj4` is `-q -j 4`). A cluster that
/// starts with one of the flags `forge` reads itself (`-v`, `-q`, `-r`) is
/// expanded into the arguments it stands for; others (`-j4`, `-pfoo`) are
/// already read as they are, or left to Cargo.
fn expand_short_options(args: &[String]) -> Vec<String> {
    let mut out = Vec::with_capacity(args.len());
    let mut rest = args;
    while let Some((arg, tail)) = rest.split_first() {
        rest = tail;
        if arg == "--" {
            out.push(arg.clone());
            out.extend(tail.iter().cloned());
            break;
        }
        let Some(cluster) = arg.strip_prefix('-').filter(|c| !c.is_empty() && !arg.starts_with("--")) else {
            out.push(arg.clone());
            continue;
        };
        let chars: Vec<char> = cluster.chars().collect();
        // Only a real cluster, and only one that starts with a flag: `-j4`
        // is `-j`'s value, not `-j -4`.
        let mut known = chars.len() > 1 && matches!(chars[0], 'v' | 'q' | 'r');
        let mut parts = Vec::new();
        for (k, &c) in chars.iter().enumerate() {
            if matches!(c, 'v' | 'q' | 'r') {
                parts.push(format!("-{c}"));
            } else if matches!(c, 'j' | 'Z' | 'C' | 'm') {
                parts.push(format!("-{c}"));
                let rest: String = chars[k + 1..].iter().collect();
                // Cargo drops the `=` between a short option and its value.
                let value = rest.strip_prefix('=').unwrap_or(&rest);
                if !value.is_empty() || rest.starts_with('=') {
                    parts.push(value.to_string());
                }
                break;
            } else {
                known = false;
                break;
            }
        }
        if known {
            out.extend(parts);
        } else {
            out.push(arg.clone());
        }
    }
    out
}

pub fn parse_cargo_args(args: &[String]) -> CargoArgs {
    let mut out = CargoArgs { profile: "dev".into(), ..CargoArgs::default() };
    let mut args = args;
    let mut install_path = None;
    if let Some(t) = args.first().and_then(|a| a.strip_prefix('+')).filter(|t| !t.is_empty()) {
        out.toolchain = Some(t.to_string());
        args = &args[1..];
    }
    // Cargo clusters short options (`-qr`, `-qj4`): read them as the
    // separate arguments they stand for.
    let expanded = expand_short_options(args);
    let args = expanded.as_slice();
    let mut i = 0;
    while i < args.len() {
        let a = args[i].as_str();
        i += 1;
        if a == "--" {
            // The rest belongs to the program / test harness.
            out.cargo.push(a.to_string());
            out.cargo.extend(args[i..].iter().cloned());
            break;
        }
        let value_of = |flag: &str, i: &mut usize| flag_value(args, a, flag, i);
        match a {
            "--llvm" => out.llvm = true,
            "--unwind" => out.unwind = true,
            "--no-store" => out.no_store = true,
            "--host-macros" => out.host_macros = Some(true),
            "--no-host-macros" => out.host_macros = Some(false),
            "--no-llvm-fallback" => out.no_llvm_fallback = true,
            "--explain-misses" => out.explain_misses = true,
            "--power" => {
                // (A missing value is refused like a wrong one.)
                out.power = Some(args.get(i).cloned().unwrap_or_default());
                i += 1;
            }
            _ if a.starts_with("--power=") => out.power = a.strip_prefix("--power=").map(str::to_string),
            _ => {
                let before = i;
                if let Some(v) = value_of("--config", &mut i) {
                    out.config_args.overrides.push(v);
                } else if let Some(v) = value_of("-C", &mut i) {
                    out.config_args.directory = Some(v.into());
                } else if let Some(v) = value_of("-Z", &mut i) {
                    out.config_args.unstable.push(v);
                } else if out.subcommand.is_none() {
                    // Other global options that take a value.
                    if matches!(a, "--color" | "--explain") {
                        i += 1;
                    } else if !a.starts_with('-') {
                        out.subcommand = Some(a.to_string());
                        out.subcommand_at = out.cargo.len();
                    }
                } else if a == "--release" || a == "-r" {
                    out.profile = "release".into();
                } else if let Some(p) = value_of("--profile", &mut i) {
                    out.profile = p;
                } else if let Some(t) = value_of("--target", &mut i) {
                    out.targets.push(t);
                } else if let Some(j) = value_of("--jobs", &mut i).or_else(|| value_of("-j", &mut i)) {
                    out.jobs = Some(j);
                } else if let Some(m) = value_of("--manifest-path", &mut i).or_else(|| value_of("-m", &mut i)) {
                    out.project = Path::new(&m).parent().map(Path::to_path_buf);
                } else if let Some(p) = value_of("--path", &mut i) {
                    install_path = Some(PathBuf::from(p));
                }
                if a == "-q" || a == "--quiet" {
                    out.quiet = true;
                }
                if a == "--offline" || a == "--frozen" {
                    out.offline = true;
                }
                out.cargo.push(a.to_string());
                out.cargo.extend(args[before..i.min(args.len())].iter().cloned());
            }
        }
    }
    if matches!(out.subcommand.as_deref(), Some("install")) {
        if out.profile == "dev" {
            out.profile = "release".into();
        }
        if out.cargo.iter().any(|a| a == "--debug") {
            out.profile = "dev".into();
        }
        out.project = install_path;
    }
    if matches!(out.subcommand.as_deref(), Some("bench")) && out.profile == "dev" {
        out.profile = "bench".into();
    }
    out
}

#[derive(Default)]
struct Profile<'a> {
    panic: Option<&'a str>,
    lto: Option<&'a str>,
    rustflags: Option<Vec<String>>,
    release: bool,
    /// Is `opt-level` more than 0? `None` when the profile does not set it.
    optimized: Option<bool>,
    /// Packages given an explicit non-zero `opt-level` in `[profile.<name>.package.<pkg>]`
    /// (typically host proc-macro/build-script dependencies like `syn` or `proc-macro2`
    /// that LLVM links and therefore must keep their native code).
    eager_crates: Vec<String>,
    /// True if `[profile.<name>.package."*"]` sets a non-zero `opt-level`.
    eager_all: bool,
}

fn profile_opt_level_nonzero(table: &toml_edit::Item) -> bool {
    let Some(opt) = table.get("opt-level") else { return false };
    if let Some(n) = opt.as_integer() {
        return n != 0;
    }
    opt.as_str().is_some_and(|s| s != "0")
}

/// Extracts the package name from a Cargo `[profile.<name>.package.<spec>]` key
/// (e.g. `serde`, `serde@1.0`, `registry+https://...#serde@1.0`, or
/// `path+file:///.../my-pkg#0.1.0`).
fn profile_package_name(spec: &str) -> &str {
    if let Some((before_hash, fragment)) = spec.split_once('#') {
        let frag_name = fragment.split(['@', ':']).next().unwrap_or("");
        if !frag_name.is_empty() && !frag_name.as_bytes()[0].is_ascii_digit() {
            return frag_name;
        }
        let stem = before_hash.rsplit('/').next().unwrap_or(before_hash);
        return stem.split(['@', ':', '?']).next().unwrap_or(stem);
    }
    let pkg = spec.rsplit('/').next().unwrap_or(spec);
    pkg.split(['@', ':']).next().unwrap_or(pkg)
}

fn is_deferred_target(t: &str) -> bool {
    t.contains("-apple-")
        || (t.starts_with("x86_64-") && t.contains("-windows-"))
        || ((t.starts_with("x86_64-") || t.starts_with("aarch64-"))
            && (t.ends_with("-linux-gnu") || t.ends_with("-linux-musl")))
}

fn profile_settings<'a>(manifest: Option<&'a toml_edit::Document<impl AsRef<str>>>, name: &'a str) -> Profile<'a> {
    let profiles = manifest.and_then(|doc| doc.get("profile"));
    let mut settings = Profile::default();
    let mut next = Some(name);
    let mut seen_profiles = HashSet::new();
    let mut seen_star = false;
    let mut seen_pkgs: HashSet<&str> = HashSet::new();
    while let Some(name) = next {
        let profile = profiles.and_then(|p| p.get(name));
        // Cargo supplies these parents even without a [profile.bench] or
        // [profile.test] table. An explicit inherits takes precedence.
        next = profile.and_then(|p| p.get("inherits")).and_then(|v| v.as_str()).or(match name {
            "bench" => Some("release"),
            "test" => Some("dev"),
            _ => None,
        });
        if next.is_some() && !seen_profiles.insert(name) {
            break; // Let Cargo diagnose the cycle.
        }
        settings.release = name == "release";
        let Some(profile) = profile else { continue };
        settings.panic = settings.panic.or_else(|| profile.get("panic").and_then(|v| v.as_str()));
        settings.lto = settings.lto.or_else(|| {
            let lto = profile.get("lto")?;
            lto.as_str().or_else(|| lto.as_bool().map(|b| if b { "true" } else { "false" }))
        });
        settings.rustflags = settings.rustflags.or_else(|| profile.get("rustflags").and_then(toml_rustflags));
        settings.optimized = settings.optimized.or_else(|| profile.get("opt-level").map(|_| profile_opt_level_nonzero(profile)));
        if let Some(pkgs) = profile.get("package").and_then(|p| p.as_table()) {
            for (spec, item) in pkgs.iter() {
                if item.get("opt-level").is_none() {
                    continue;
                }
                let nonzero = profile_opt_level_nonzero(item);
                if spec == "*" {
                    if !seen_star {
                        seen_star = true;
                        settings.eager_all = nonzero;
                    }
                } else {
                    let pkg = profile_package_name(spec);
                    if !pkg.is_empty() && seen_pkgs.insert(pkg) && nonzero {
                        settings.eager_crates.push(pkg.to_owned());
                    }
                }
            }
        }
    }
    settings.eager_crates.sort();
    settings.eager_crates.dedup();
    settings
}

fn invocation_dir_from(directory: Option<&Path>) -> PathBuf {
    let mut dir = std::env::current_dir().unwrap_or_default();
    if let Some(d) = directory {
        dir.push(d);
    }
    fs::canonicalize(&dir).unwrap_or(dir)
}

pub(crate) fn invocation_dir(parsed: &CargoArgs) -> PathBuf {
    invocation_dir_from(parsed.config_args.directory.as_deref())
}

/// Does a cargo configuration file that applies from `cwd` (its `.cargo`
/// directories and `CARGO_HOME`) contain one of `needles`?
fn cargo_config_mentions_from(cwd: &Path, needles: &[&str]) -> bool {
    let cargo_home = std::env::var_os("CARGO_HOME").map(|p| cwd.join(p)).unwrap_or_else(|| home().join(".cargo"));
    let dirs = cwd.ancestors().map(|d| d.join(".cargo")).chain(std::iter::once(cargo_home));
    for dir in dirs {
        for name in ["config.toml", "config"] {
            if fs::read_to_string(dir.join(name)).is_ok_and(|t| needles.iter().any(|n| t.contains(n))) {
                return true;
            }
        }
    }
    false
}

/// Does a sequence of rustc flag tokens end with an explicit `-C panic=unwind`
/// (and not a later `-C panic=abort` or `-C panic=immediate-abort`)?
fn flags_select_panic_unwind<'a>(tokens: impl IntoIterator<Item = &'a str>) -> bool {
    let mut explicit_panic = None;
    let mut iter = tokens.into_iter();
    while let Some(arg) = iter.next() {
        let codegen = match arg {
            "-C" | "--codegen" => iter.next(),
            _ => arg.strip_prefix("-C").or_else(|| arg.strip_prefix("--codegen=")),
        };
        if let Some(option) = codegen
            && let Some(value) = option.strip_prefix("panic=")
        {
            explicit_panic = Some(value);
        }
    }
    explicit_panic.is_some_and(|v| !crate::wrapper::is_panic_abort(v))
}

/// Extract rustflags tokens from a Cargo config value (string or string array).
fn toml_rustflags(item: &toml_edit::Item) -> Option<Vec<String>> {
    if let Some(s) = item.as_str() {
        return Some(s.split_whitespace().map(str::to_owned).collect());
    }
    if let Some(arr) = item.as_array() {
        let mut out = Vec::new();
        for elem in arr.iter() {
            if let Some(s) = elem.as_str() {
                out.push(s.to_owned());
            }
        }
        return Some(out);
    }
    None
}

/// Read Cargo config documents that apply to `cwd` and `--config` overrides,
/// ordered from lowest to highest precedence (CARGO_HOME, ancestors, cwd, `--config`).
fn cargo_config_docs(cwd: &Path, overrides: &[String], cargo_home: &Path) -> Vec<toml_edit::Document<String>> {
    let mut dirs: Vec<PathBuf> = cwd.ancestors().map(|d| d.join(".cargo")).collect();
    dirs.push(cargo_home.to_path_buf());
    dirs.reverse();
    let mut docs = Vec::new();
    for dir in dirs {
        for name in ["config.toml", "config"] {
            if let Ok(text) = fs::read_to_string(dir.join(name))
                && let Ok(doc) = toml_edit::Document::parse(text)
            {
                docs.push(doc);
                break;
            }
        }
    }
    for spec in overrides {
        let path = cwd.join(spec);
        let text = if !spec.contains('=') && path.is_file() {
            fs::read_to_string(path).ok()
        } else {
            Some(spec.clone())
        };
        if let Some(text) = text
            && let Ok(doc) = toml_edit::Document::parse(text)
        {
            docs.push(doc);
        }
    }
    docs
}

/// Does a build for `targets` explicitly pass `-C panic=unwind` to `rustc` on
/// any `wasm32-*` target? All four supported `wasm32-*` targets default to
/// `panic = "abort"` in `rustc`, and Cargo omits `-C panic=unwind` even when
/// the profile sets `panic = "unwind"` or runs tests, so wasm32 only unwinds
/// when rustflags explicitly request `-C panic=unwind`.
fn wasm_panic_unwind_with(
    cwd: &Path,
    overrides: &[String],
    targets: &[String],
    env: impl Fn(&str) -> Option<String>,
) -> bool {
    let wasm_targets: Vec<&str> = targets.iter().map(String::as_str).filter(|t| crate::wrapper::is_wasm32(t)).collect();
    if wasm_targets.is_empty() {
        return false;
    }
    if let Some(val) = env("CARGO_ENCODED_RUSTFLAGS") {
        return flags_select_panic_unwind(val.split('\x1f'));
    }
    if let Some(val) = env("RUSTFLAGS") {
        return flags_select_panic_unwind(val.split_whitespace());
    }
    let cargo_home = env("CARGO_HOME").map(|p| cwd.join(p)).unwrap_or_else(|| home().join(".cargo"));
    let docs = cargo_config_docs(cwd, overrides, &cargo_home);
    let build_env = env("CARGO_BUILD_RUSTFLAGS");
    let build_config = docs.iter().rev().find_map(|doc| {
        doc.get("build").and_then(|b| b.get("rustflags")).and_then(toml_rustflags)
    });
    for target in wasm_targets {
        let target_var = format!("CARGO_TARGET_{}_RUSTFLAGS", target.to_uppercase().replace(['-', '.'], "_"));
        if let Some(val) = env(&target_var) {
            if flags_select_panic_unwind(val.split_whitespace()) {
                return true;
            }
            continue;
        }
        let mut target_flags = Vec::new();
        for doc in &docs {
            let Some(table) = doc.get("target").and_then(|t| t.as_table_like()) else { continue };
            for (key, item) in table.iter() {
                let matches = key == target
                    || (key.starts_with("cfg(") && (key.contains("wasm") || key == "cfg(all())"));
                if matches
                    && let Some(flags) = item.get("rustflags").and_then(toml_rustflags)
                {
                    target_flags.extend(flags);
                }
            }
        }
        if !target_flags.is_empty() {
            if flags_select_panic_unwind(target_flags.iter().map(String::as_str)) {
                return true;
            }
            continue;
        }
        if let Some(val) = &build_env {
            if flags_select_panic_unwind(val.split_whitespace()) {
                return true;
            }
            continue;
        }
        if let Some(flags) = &build_config
            && flags_select_panic_unwind(flags.iter().map(String::as_str))
        {
            return true;
        }
    }
    false
}

fn wasm_panic_unwind(cwd: &Path, overrides: &[String], targets: &[String]) -> bool {
    wasm_panic_unwind_with(cwd, overrides, targets, |name| std::env::var(name).ok())
}

/// Does `flags` (rust flags, or a cargo configuration) name what turns
/// WebAssembly exception handling on: `+exception-handling`, or the
/// `bleeding-edge` CPU, which has it?
fn mentions_wasm_exception_handling(flags: &str) -> bool {
    flags.contains("+exception-handling") || flags.contains("bleeding-edge")
}

/// May the rust flags of a build run from `cwd` with the cargo arguments
/// `cargo` turn `exception-handling` on for wasm32? Those of the
/// environment (`RUSTFLAGS`, `CARGO_ENCODED_RUSTFLAGS`,
/// `CARGO_BUILD_RUSTFLAGS`, `CARGO_TARGET_<TRIPLE>_RUSTFLAGS`), of a
/// `--config` argument and of the cargo configuration files. Forge then
/// compiles the wasm32 units that unwind with the feature, and the wrapper
/// decides for each unit from the flags rustc gets
/// ([`crate::wrapper::wasm_exception_handling`]).
fn wasm_exception_handling_possible(cwd: &Path, cargo: &[String]) -> bool {
    std::env::vars_os().any(|(name, value)| {
        name.to_str().is_some_and(|name| name.ends_with("RUSTFLAGS")) && value.to_str().is_some_and(mentions_wasm_exception_handling)
    }) || cargo.iter().any(|arg| mentions_wasm_exception_handling(arg))
        || cargo_config_mentions_from(cwd, &["+exception-handling", "bleeding-edge"])
}

/// Does a cargo configuration file that applies here (`.cargo/config.toml`
/// of this directory and its parents, and of `CARGO_HOME`) contain one of
/// `needles`?
pub fn cargo_config_mentions(needles: &[&str]) -> bool {
    cargo_config_mentions_from(&std::env::current_dir().unwrap_or_default(), needles)
}

/// An existing `rustc-wrapper` configuration Forge overrides for this build.
#[derive(Debug, PartialEq, Eq)]
struct ReplacedWrapper {
    source: &'static str,
    value: String,
}

/// Reads an active `rustc-wrapper` from environment variables or plain Cargo
/// config files. Returns `Err(())` when Cargo itself should resolve it
/// (`include` directives, unreadable files, or non-string values).
fn read_rustc_wrapper(
    dirs: impl IntoIterator<Item = PathBuf>,
    env_wrapper: Option<&OsStr>,
    env_build_wrapper: Option<&OsStr>,
) -> Result<Option<ReplacedWrapper>, ()> {
    if let Some(val) = env_wrapper {
        let s = val.to_string_lossy();
        return Ok((!s.is_empty()).then(|| ReplacedWrapper { source: "RUSTC_WRAPPER", value: s.into_owned() }));
    }
    if let Some(val) = env_build_wrapper {
        let s = val.to_string_lossy();
        return Ok((!s.is_empty()).then(|| ReplacedWrapper { source: "CARGO_BUILD_RUSTC_WRAPPER", value: s.into_owned() }));
    }
    for dir in dirs {
        let path = config_file(&dir);
        let text = match fs::read_to_string(&path) {
            Ok(text) => text,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => continue,
            Err(_) => return Err(()),
        };
        let Ok(doc) = toml_edit::Document::parse(text) else { return Err(()) };
        if let Some(wrapper) = doc.get("build").and_then(|b| b.get("rustc-wrapper")) {
            let Some(s) = wrapper.as_str() else { return Err(()) };
            return Ok((!s.is_empty()).then(|| ReplacedWrapper { source: "build.rustc-wrapper", value: s.to_owned() }));
        }
        if doc.contains_key("include") {
            return Err(());
        }
    }
    Ok(None)
}

/// Any `rustc-wrapper` Cargo would use (`RUSTC_WRAPPER`, `--config`,
/// `CARGO_BUILD_RUSTC_WRAPPER`, or `.cargo/config.toml`).
fn configured_rustc_wrapper(args: &CargoArgs, tc: &Toolchain) -> Option<ReplacedWrapper> {
    if let Some(val) = std::env::var_os("RUSTC_WRAPPER") {
        let s = val.to_string_lossy();
        return (!s.is_empty()).then(|| ReplacedWrapper { source: "RUSTC_WRAPPER", value: s.into_owned() });
    }
    let Ok(place) = ConfigPlace::of(args) else { return None };
    let query = || match query_config(tc, &args.config_args, &place, "build.rustc-wrapper") {
        Ok(Some(Json::Str(s))) if !s.is_empty() => Some(ReplacedWrapper { source: "build.rustc-wrapper", value: s }),
        _ => None,
    };
    if !args.config_args.overrides.is_empty() {
        return query();
    }
    match read_rustc_wrapper(place.dirs(), None, std::env::var_os("CARGO_BUILD_RUSTC_WRAPPER").as_deref()) {
        Ok(found) => found,
        Err(()) => query(),
    }
}

fn wrapper_override_note(
    replaced: &ReplacedWrapper,
    no_store: bool,
    store_root: &Path,
    native_cache_root: Option<&Path>,
) -> String {
    if no_store {
        format!("replacing {}={} for this build", replaced.source, replaced.value)
    } else if let Some(native) = native_cache_root {
        format!(
            "replacing {}={} for this build (first build populates {} and {})",
            replaced.source,
            replaced.value,
            store_root.display(),
            native.display(),
        )
    } else {
        format!(
            "replacing {}={} for this build (first build populates {})",
            replaced.source,
            replaced.value,
            store_root.display(),
        )
    }
}

/// Cargo's `build.jobs`, `CARGO_BUILD_JOBS` included. As for the targets
/// ([`effective_targets`]), plain files are read here; `--config` and included
/// files are cargo's to resolve. `?`: cargo could not.
fn config_jobs(args: &CargoArgs, tc: &Toolchain) -> Option<String> {
    let unknown = || Some("?".to_string());
    let Ok(place) = ConfigPlace::of(args) else { return unknown() };
    let query = || match query_config(tc, &args.config_args, &place, "build.jobs") {
        Ok(Some(Json::Num(jobs) | Json::Str(jobs))) => Some(jobs),
        Ok(None) => None,
        _ => unknown(),
    };
    if !args.config_args.overrides.is_empty() {
        // (They win over the variable.)
        return query();
    }
    if let Some(jobs) = std::env::var("CARGO_BUILD_JOBS").ok().filter(|v| !v.trim().is_empty()) {
        return Some(jobs);
    }
    for dir in place.dirs() {
        let path = config_file(&dir);
        let text = match fs::read_to_string(&path) {
            Ok(text) => text,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => continue,
            Err(_) => return query(),
        };
        let Ok(doc) = toml_edit::Document::parse(text) else { return query() };
        // A file's own value wins over the ones it includes.
        if let Some(jobs) = doc.get("build").and_then(|b| b.get("jobs")) {
            return jobs.as_integer().map(|n| n.to_string()).or_else(|| jobs.as_str().map(str::to_string)).or_else(query);
        }
        if doc.contains_key("include") {
            return query();
        }
    }
    None
}

/// What `--power`, `-j` and their variables come to.
fn power_plan(parsed: &CargoArgs, tc: &Toolchain) -> Result<(Budget, Jobs), String> {
    let var = |name: &str| std::env::var(name).ok();
    let mode = Mode::choose(parsed.power.as_deref(), var("FORGE_POWER").as_deref())?;
    let budget = Budget::of_for(mode, is_frontend_check(parsed.subcommand.as_deref()), &Host).with_threads(var("FORGE_THREADS").as_deref())?;
    let forge = var("FORGE_JOBS").filter(|v| !v.trim().is_empty());
    let cargo = if parsed.jobs.is_some() || forge.is_some() { None } else { config_jobs(parsed, tc) };
    let settings = JobSettings {
        flag: parsed.jobs.as_deref(),
        forge: forge.as_deref(),
        cargo: cargo.as_deref(),
        jobserver: power::inherited_jobserver(|name| var(name).filter(|v| !v.is_empty())),
    };
    let jobs = Jobs::choose(&settings, &budget, Host.cores())?;
    Ok((budget, jobs))
}

/// `CARGO_ENCODED_RUSTDOCFLAGS` that makes rustdoc compile the doc tests
/// with the backend `plugin`, keeping the flags the user gave (`encoded`:
/// that variable, `plain`: `RUSTDOCFLAGS`, which it replaces). None when
/// the flags come from a cargo config, which a variable would override.
/// The boolean indicates whether Forge added a backend of its own.
fn doctest_flags(encoded: Option<&str>, plain: Option<&str>, in_config: bool, plugin: &str) -> Option<(String, bool)> {
    let mut flags: Vec<&str> = match (encoded, plain) {
        (Some(e), _) => e.split('\x1f').collect(),
        (None, Some(p)) => p.split_whitespace().collect(),
        (None, None) if in_config => return None,
        (None, None) => Vec::new(),
    };
    if flags.iter().any(|f| doctest_backend_flag(f).is_some()) {
        // The user chose a backend for the doc tests.
        return Some((flags.join("\x1f"), false));
    }
    let backend = format!("-Zcodegen-backend={plugin}");
    flags.push(&backend);
    Some((flags.join("\x1f"), true))
}

/// The backend `-Zcodegen-backend` selects in rustdoc's flags (separated
/// by `\x1f`, as [`doctest_flags`] makes them): rustdoc takes the last one.
fn doctest_backend(flags: &str) -> Option<&str> {
    flags.split('\x1f').rev().find_map(doctest_backend_flag)
}

/// The backend one rustdoc flag selects: `-Zcodegen-backend=<backend>`,
/// or `codegen-backend=<backend>` after a separate `-Z`, with `_` for `-`
/// as rustc accepts (`""` without a value).
fn doctest_backend_flag(flag: &str) -> Option<&str> {
    let option = flag.strip_prefix("-Z").unwrap_or(flag);
    let (name, backend) = option.split_once('=').unwrap_or((option, ""));
    crate::wrapper::same_flag_name(name, "codegen-backend").then_some(backend)
}

/// Drop the backend flag Forge added if this rustdoc invocation unwinds for
/// wasm32 without exception handling
/// ([`crate::wrapper::wasm_exception_handling`]), or asks for WebAssembly
/// 1.0 (MVP) code ([`crate::wrapper::wasm1_feature`]). Cargo's rustdoc
/// flags apply to every selected target.
pub(super) fn gate_doctest_backend(args: &mut Vec<OsString>, backend_flag: &OsStr, host: &str) {
    let mut target = host;
    let mut explicit_panic = None;
    let mut codegen_options = Vec::new();
    let mut iter = args.iter();
    while let Some(arg) = iter.next() {
        let Some(arg) = arg.to_str() else { continue };
        let explicit_target = match arg {
            "--target" => iter.next().and_then(|value| value.to_str()),
            _ => arg.strip_prefix("--target="),
        };
        if let Some(value) = explicit_target {
            target = value;
            continue;
        }
        let codegen = match arg {
            "-C" | "--codegen" => iter.next().and_then(|value| value.to_str()),
            _ => arg.strip_prefix("-C").or_else(|| arg.strip_prefix("--codegen=")),
        };
        if let Some(option) = codegen {
            codegen_options.push(("-C", option));
            if let Some(value) = option.strip_prefix("panic=") {
                explicit_panic = Some(value);
            }
        }
    }
    let wasm = crate::wrapper::is_wasm32(target);
    let wasm_eh = wasm && crate::wrapper::wasm_exception_handling(codegen_options.iter().copied());
    let wasm1 = wasm && crate::wrapper::wasm1_feature(codegen_options.into_iter()).is_some();
    if (wasm1 || !crate::wrapper::allows_forge_unwind(target, explicit_panic, wasm_eh))
        && let Some(index) = args.iter().rposition(|arg| arg == backend_flag)
    {
        args.remove(index);
    }
}

pub(crate) fn read_manifest(dir: &Path) -> Option<toml_edit::Document<String>> {
    toml_edit::Document::parse(fs::read_to_string(dir.join("Cargo.toml")).ok()?).ok()
}

/// The workspace manifest above the package, or the nearest manifest when
/// the package is standalone. Reuse the package manifest for root selection.
fn workspace_manifest<'a>(start: &Path, project: Option<&'a toml_edit::Document<String>>) -> Option<Cow<'a, toml_edit::Document<String>>> {
    let mut nearest = project.map(Cow::Borrowed);
    if project.is_some_and(|doc| doc.contains_key("workspace")) {
        return nearest;
    }
    for dir in start.ancestors().skip(1) {
        if let Some(doc) = read_manifest(dir) {
            if doc.contains_key("workspace") {
                return Some(Cow::Owned(doc));
            }
            nearest.get_or_insert(Cow::Owned(doc));
        }
    }
    nearest
}

/// The root of the workspace of the package in `start`, the way
/// [`workspace_manifest`] finds its manifest. Canonical. What counts is
/// that the workspace's crates are below it: a root that is too high up
/// only means that fewer checkouts share units.
pub(crate) fn workspace_root(start: &Path) -> Option<PathBuf> {
    let mut nearest = None;
    for dir in start.ancestors() {
        if let Some(doc) = read_manifest(dir) {
            if doc.contains_key("workspace") {
                nearest = Some(dir);
                break;
            }
            nearest.get_or_insert(dir);
        }
    }
    nearest?.canonicalize().ok()
}

/// The root of the workspace Cargo builds the package at or above `dir` in,
/// canonical. [`workspace_root`] knows neither `exclude` nor
/// `package.workspace`: use this where a root that is too high up would do
/// harm. `Err` when Cargo finds none, or an inconsistent one.
#[cfg(any(target_os = "linux", target_os = "macos"))]
pub(crate) fn cargo_workspace_root(dir: &Path) -> Result<PathBuf, String> {
    // Asked for an installed toolchain, rustup before 1.28 also downloads the
    // components and targets that the project's file lists, and fails when it
    // cannot. This question does not need them.
    let installed = || {
        if std::env::var_os("RUSTUP_TOOLCHAIN").is_some_and(|name| !name.is_empty()) {
            return None;
        }
        let (_, name) = project_toolchain(dir)?;
        toolchain_dirs(&rustup_home(), &name).iter().find_map(|dir| Toolchain::in_dir(dir, Source::Project))
    };
    // Tools that the user names are used as given, or not at all: a broken one
    // is not replaced. rustup's own proxies ask rustup, like no name at all.
    let cargo = std::env::var_os("FORGE_CARGO").map(PathBuf::from);
    let rustc = std::env::var_os("FORGE_RUSTC").map(PathBuf::from);
    let rustc = rustc.or_else(|| Some(cargo.as_ref()?.with_file_name("rustc")));
    let named = cargo.iter().chain(&rustc).any(|tool| !resolve_tool(tool.as_os_str()).is_some_and(|tool| is_rustup_proxy(&tool)));
    let tc = find_toolchain_in(None, dir).or_else(|e| {
        if named {
            return Err(e);
        }
        installed().ok_or_else(|| format!("{e}; a toolchain that the project names must be installed first"))
    })?;
    let mut query = Command::new(&tc.cargo);
    query.current_dir(dir).args(["locate-project", "--workspace", "--message-format", "plain"]);
    let out = crate::child::output(&mut query).map_err(|e| format!("cargo locate-project: {e}"))?;
    if !out.status.success() {
        return Err(String::from_utf8_lossy(&out.stderr).trim().to_owned());
    }
    let manifest = String::from_utf8(out.stdout).map_err(|e| format!("cargo locate-project: {e}"))?;
    Path::new(manifest.trim_end_matches('\n'))
        .parent()
        .and_then(|root| root.canonicalize().ok())
        .ok_or_else(|| format!("cargo locate-project: unexpected answer {manifest:?}"))
}

#[cfg(not(test))]
fn env_var_os(name: &str) -> Option<OsString> {
    std::env::var_os(name)
}

#[cfg(test)]
fn env_var_os(name: &str) -> Option<OsString> {
    tests::test_env_var_os(name)
}

#[cfg(not(test))]
fn env_forge_home() -> PathBuf {
    store::forge_home()
}

#[cfg(test)]
fn env_forge_home() -> PathBuf {
    tests::test_env_forge_home()
}

#[cfg(not(test))]
fn env_has_profile_dir_name() -> bool {
    std::env::vars_os().any(|(k, v)| {
        !v.is_empty()
            && k.to_str()
                .is_some_and(|s| s.starts_with("CARGO_PROFILE_") && s.ends_with("_DIR_NAME"))
    })
}

#[cfg(test)]
fn env_has_profile_dir_name() -> bool {
    tests::test_env_has_profile_dir_name()
}

#[cfg(not(test))]
fn apply_test_env_to_command(_cmd: &mut Command) {}

#[cfg(test)]
fn apply_test_env_to_command(cmd: &mut Command) {
    tests::apply_test_env_to_command(cmd);
}

/// Where `cwd`'s Cargo target directory is expected to live, for diagnostic
/// checks (`forge doctor`, `forge store status`). Not called on the build
/// hot path.
pub(crate) fn project_target_dir(cwd: &Path) -> PathBuf {
    let var = |name: &str| env_var_os(name).filter(|v| !v.is_empty());
    if let Some(dir) = var("CARGO_TARGET_DIR").or_else(|| var("CARGO_BUILD_TARGET_DIR")) {
        return cwd.join(dir);
    }
    workspace_root(cwd).map(|root| root.join("target")).unwrap_or_else(|| cwd.to_path_buf())
}

/// Marker left by `forge worktree seed` inside each seeded profile directory
/// (containing only third-party dependencies, no workspace crates or
/// incremental sessions yet) so the first `forge build` treats workspace
/// crates as cold and restores them from the shared store.
pub(crate) const SEEDED_MARKER: &str = ".forge-seeded";

/// `None` when the profile directory cannot be determined (unknown targets,
/// invalid profile name, or unresolved build/target directory).
#[derive(Debug, Clone, PartialEq, Eq)]
struct BuildDirUnresolved(String);

impl BuildDirUnresolved {
    fn new(reason: impl Into<String>) -> Self {
        Self(reason.into())
    }

    fn silent() -> Self {
        Self(String::new())
    }
}

/// Profile directories under `target` for the profile directory `name`
/// (already resolved through `profile_dir_name`) and target `triples`.
#[cfg(test)]
fn profile_dirs(target: &Path, name: &str, triples: &[String]) -> Option<Vec<PathBuf>> {
    profile_dirs_with_host(target, name, triples, None)
}

fn profile_dirs_with_host(target: &Path, name: &str, triples: &[String], host: Option<&str>) -> Option<Vec<PathBuf>> {
    // Cargo prepares the host's directory too when it builds for a target.
    if triples.is_empty() {
        return Some(vec![target.join(name)]);
    }
    let mut dirs = Vec::with_capacity(triples.len());
    // A target specification's directory is named after the file.
    for t in triples {
        let triple_dir = if t == "host-tuple" {
            let host = host?;
            if host.is_empty() || host.contains(['/', '\\']) || matches!(host, "." | "..") {
                return None;
            }
            OsStr::new(host)
        } else if t.ends_with(".json") {
            Path::new(t).file_stem()?
        } else {
            OsStr::new(t)
        };
        dirs.push(target.join(triple_dir).join(name));
    }
    Some(dirs)
}

fn dirs_are_cold(dirs: &[PathBuf]) -> bool {
    dirs.iter().all(|dir| !dir.exists() || dir.join(SEEDED_MARKER).is_file())
}

/// The targets Cargo builds for, as far as they can be told in-process the
/// way [`effective_targets`] tells them: explicit `--target` first, then
/// `CARGO_BUILD_TARGET` and Cargo configuration. `None` when only Cargo can
/// resolve them (`--config` overrides, `include`s, or configuration that is
/// unreadable or ambiguous), so callers leave the decision to Cargo.
#[cfg(test)]
fn configured_targets(parsed: &CargoArgs) -> Option<Vec<String>> {
    let cwd = invocation_dir(parsed);
    configured_targets_in(parsed, &cwd, None)
}

fn configured_targets_in(parsed: &CargoArgs, cwd: &Path, tc: Option<&Toolchain>) -> Option<Vec<String>> {
    if !parsed.targets.is_empty() {
        return Some(parsed.targets.clone());
    }
    let place = ConfigPlace::in_dir(cwd, parsed).ok()?;
    if !parsed.config_args.overrides.is_empty() {
        return tc.and_then(|tc| query_targets(tc, &parsed.config_args, &place).ok());
    }
    let env_target = env_var_os("CARGO_BUILD_TARGET");
    match read_targets(place.dirs(), env_target.as_deref()).ok()? {
        Some(targets) => Some(targets),
        None => tc.and_then(|tc| query_targets(tc, &parsed.config_args, &place).ok()),
    }
}

/// Profile directories that `parsed` builds into, or `None` when the
/// build/target directory, profile, or targets cannot be resolved.
#[cfg(test)]
fn target_profile_dirs(parsed: &CargoArgs, cwd: &Path, root: &Path) -> Option<Vec<PathBuf>> {
    target_profile_dirs_with(parsed, cwd, root, Some(root), None, None, None).ok()
}

fn target_profile_dirs_with(
    parsed: &CargoArgs,
    cwd: &Path,
    project_dir: &Path,
    ws_root_hint: Option<&Path>,
    tc: Option<&Toolchain>,
    known_targets: Option<&[String]>,
    pre_resolved_build_dir: Option<&Result<PathBuf, BuildDirUnresolved>>,
) -> Result<Vec<PathBuf>, BuildDirUnresolved> {
    let owned;
    let build_dir = match pre_resolved_build_dir {
        Some(Ok(dir)) => dir.as_path(),
        Some(Err(err)) => return Err(err.clone()),
        None => {
            owned = resolve_build_dir_exact(parsed, cwd, project_dir, ws_root_hint, tc)?;
            owned.as_path()
        }
    };
    let Some(prof) = profile_dir_name(&parsed.profile) else {
        return Err(BuildDirUnresolved::silent());
    };
    let targets = match known_targets {
        Some(targets) => Cow::Borrowed(targets),
        None => {
            let Some(targets) = configured_targets_in(parsed, cwd, tc) else {
                return Err(BuildDirUnresolved::silent());
            };
            Cow::Owned(targets)
        }
    };
    profile_dirs_with_host(build_dir, prof, &targets, tc.map(Toolchain::host)).ok_or_else(BuildDirUnresolved::silent)
}

/// Is this the first build of its profile in a build/target directory cargo has
/// not used yet (or freshly seeded by `forge worktree seed`)?
#[cfg(test)]
fn cold_target(parsed: &CargoArgs, cwd: &Path, root: &Path) -> bool {
    target_profile_dirs(parsed, cwd, root).is_some_and(|dirs| dirs_are_cold(&dirs))
}

/// Seeded-profile markers to clear once the first build in a seeded target succeeds.
#[cfg(test)]
fn seeded_markers_to_clear(parsed: &CargoArgs, cwd: &Path, root: &Path) -> Vec<PathBuf> {
    target_profile_dirs(parsed, cwd, root)
        .unwrap_or_default()
        .into_iter()
        .map(|dir| dir.join(SEEDED_MARKER))
        .filter(|marker| marker.is_file())
        .collect()
}

fn dir_is_absent_or_empty(dir: &Path) -> bool {
    match fs::symlink_metadata(dir) {
        Err(e) if e.kind() == io::ErrorKind::NotFound => true,
        Ok(md) if md.is_dir() => fs::read_dir(dir).is_ok_and(|mut rd| rd.next().is_none()),
        _ => false,
    }
}

/// True only when `profile_dir` does not exist yet or is a real directory
/// whose `.fingerprint/`, `deps/`, and `build/` subdirectories are all absent
/// or empty (covering both classic Cargo and Cargo's `build/<pkg>/<hash>/`
/// layout). Fails closed on symlinks, non-directories, or IO errors.
fn profile_dir_is_fresh(profile_dir: &Path) -> bool {
    match fs::symlink_metadata(profile_dir) {
        Err(e) if e.kind() == io::ErrorKind::NotFound => true,
        Ok(md) if md.is_dir() => {
            dir_is_absent_or_empty(&profile_dir.join(".fingerprint"))
                && dir_is_absent_or_empty(&profile_dir.join("deps"))
                && dir_is_absent_or_empty(&profile_dir.join("build"))
        }
        _ => false,
    }
}

/// Every profile directory Cargo can write into for `(target_dir, prof, targets)`:
/// always includes the host profile directory (`target_dir/<prof>`, where build
/// scripts and proc-macros are compiled even during `--target` builds) plus
/// every explicit target triple's profile directory.
///
/// Cargo's `"host-tuple"` target alias resolves to `host` (failing closed with
/// `None` if `host` is unavailable or invalid).
fn all_profile_dirs(target_dir: &Path, prof: &str, targets: &[String], host: &str) -> Option<Vec<PathBuf>> {
    let mut dirs = Vec::with_capacity(1 + targets.len());
    dirs.push(target_dir.join(prof));
    for t in targets {
        let triple_dir = if t == "host-tuple" {
            if host.is_empty() || host.contains(['/', '\\']) || matches!(host, "." | "..") {
                return None;
            }
            OsStr::new(host)
        } else if t.ends_with(".json") {
            Path::new(t).file_stem()?
        } else {
            OsStr::new(t)
        };
        dirs.push(target_dir.join(triple_dir).join(prof));
    }
    Some(dirs)
}

/// Returns `true` ONLY when every profile directory Cargo will write into
/// during this invocation is verified to have absent or empty `.fingerprint/`,
/// `deps/`, and `build/` directories before Cargo starts.
///
/// Always fails closed (`false`) if Cargo config, unstable flags, env vars,
/// or manifest resolution leave any ambiguity about where Cargo puts artifacts.
#[allow(clippy::too_many_arguments)]
fn fresh_profile_target(
    parsed: &CargoArgs,
    cwd: &Path,
    project_dir: &Path,
    tc: &Toolchain,
    elsewhere: bool,
    has_temp_target: bool,
    known_targets: Option<&[String]>,
    pre_resolved_build_dir: Option<&Result<PathBuf, BuildDirUnresolved>>,
) -> bool {
    if parsed.no_store {
        return false;
    }
    if elsewhere {
        return has_temp_target;
    }
    if env_has_profile_dir_name()
        || parsed.config_args.unstable.iter().any(|z| z.contains("target-applies-to-host"))
    {
        return false;
    }
    let overrides = inspect_config_overrides(cwd, &parsed.config_args.overrides);
    if overrides.sets_dir_name_or_unknown {
        return false;
    }
    let Ok(place) = ConfigPlace::in_dir(cwd, parsed) else {
        return false;
    };
    if config_sets_profile_dir_name(place.dirs()) != Ok(false) {
        return false;
    }
    if project_dir != cwd {
        let project_dirs = project_dir.ancestors().map(|d| d.join(".cargo"));
        if config_sets_profile_dir_name(project_dirs) != Ok(false) {
            return false;
        }
    }
    let owned;
    let build_dir = match pre_resolved_build_dir {
        Some(Ok(dir)) => dir.as_path(),
        Some(Err(_)) => return false,
        None => {
            let Ok(dir) = resolve_build_dir_exact(parsed, cwd, project_dir, None, Some(tc)) else {
                return false;
            };
            owned = dir;
            owned.as_path()
        }
    };
    if workspace_manifest(project_dir, read_manifest(project_dir).as_ref()).is_none() {
        return false;
    }
    let Some(prof) = profile_dir_name(&parsed.profile) else {
        return false;
    };
    // The targets the backend was chosen for, when it was: the same
    // answer, without asking Cargo again where only it can tell.
    let targets = match known_targets {
        Some(targets) => Cow::Borrowed(targets),
        None => match effective_targets(parsed, tc) {
            Ok(targets) => Cow::Owned(targets),
            Err(_) => return false,
        },
    };
    let Some(dirs) = all_profile_dirs(build_dir, prof, &targets, tc.host()) else {
        return false;
    };
    dirs.iter().all(|dir| profile_dir_is_fresh(dir))
}

/// The value of cargo's `--target-dir`.
fn target_dir_arg(args: &[String]) -> Option<PathBuf> {
    let mut args = args.iter().take_while(|a| *a != "--");
    let mut found = None;
    while let Some(arg) = args.next() {
        if arg == "--target-dir" {
            found = args.next().map(PathBuf::from);
        } else if let Some(dir) = arg.strip_prefix("--target-dir=") {
            found = Some(PathBuf::from(dir));
        }
    }
    found
}

/// Why a toolchain was taken.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Source {
    /// `FORGE_CARGO`.
    ForgeCargo,
    /// `+toolchain`.
    Argument,
    /// `RUSTUP_TOOLCHAIN`.
    Env,
    /// The project's `rust-toolchain.toml` / `rust-toolchain`.
    Project,
    /// rustup's default toolchain (`settings.toml`).
    Default,
    /// The one `forge setup` recorded in the plugin's marker.
    Marker,
    /// The installed one the plugin links against.
    Plugin,
    /// rustup's floating `nightly`.
    Nightly,
    /// Whatever rustup picks here.
    Rustup,
    /// Pre-installed `rustc` / `cargo` resolved from `RUSTC` / `CARGO` / `PATH` without rustup.
    Path,
}

impl Source {
    /// The user named this toolchain.
    pub(crate) fn chosen(self) -> bool {
        matches!(self, Source::ForgeCargo | Source::Argument | Source::Env)
    }
}

pub(crate) struct Toolchain {
    cargo: PathBuf,
    pub(crate) rustc: PathBuf,
    /// `rustc -vV`.
    pub(crate) version: String,
    pub(crate) source: Source,
    /// Directory where this toolchain was resolved, used when a launcher or
    /// shim needs to be queried again (such as `--print sysroot`).
    dir: Option<PathBuf>,
    /// Cached result of `direct_toolchain_binary(&self.rustc).is_some()`.
    /// `None` in synthetic test fixtures (computed on demand).
    direct_rustc: Option<bool>,
}

impl Toolchain {
    /// The `cargo` of this toolchain (what cargo puts in `CARGO`).
    pub(crate) fn cargo_path(&self) -> &Path {
        &self.cargo
    }

    fn is_direct_rustc(&self) -> bool {
        self.direct_rustc.unwrap_or_else(|| direct_toolchain_binary(&self.rustc).is_some())
    }

    fn new(cargo: PathBuf, rustc: PathBuf, source: Source) -> Option<Toolchain> {
        Toolchain::new_in(cargo, rustc, source, None)
    }

    fn new_in(cargo: PathBuf, rustc: PathBuf, source: Source, dir: Option<&Path>) -> Option<Toolchain> {
        let rustc_direct = direct_toolchain_binary(&rustc);
        let version = tool_version_with_direct(&rustc, dir, "rustc", |v| v.contains("host: "), rustc_direct.as_ref())?;
        // When `cargo` canonicalizes into the same sysroot as a direct `rustc`,
        // reuse the already-scanned sysroot driver list instead of walking
        // `sysroot/{lib,bin}` a second time.
        let rustc_sysroot = rustc_direct
            .as_ref()
            .and_then(|(canon, drivers)| Some((canon.parent()?.parent()?, drivers.as_slice())));
        let cargo_direct = direct_toolchain_binary_with_drivers(&cargo, rustc_sysroot);
        tool_version_with_direct(&cargo, dir, "cargo", |v| v.starts_with("cargo "), cargo_direct.as_ref()).map(|_| Toolchain {
            cargo,
            rustc,
            version,
            source,
            dir: dir.map(Path::to_path_buf),
            direct_rustc: Some(rustc_direct.is_some()),
        })
    }

    fn in_dir(dir: &Path, source: Source) -> Option<Toolchain> {
        Toolchain::new(tool_in(dir, "cargo"), tool_in(dir, "rustc"), source)
    }

    pub(crate) fn cargo(&self) -> &Path {
        &self.cargo
    }

    pub(crate) fn sysroot(&self) -> &Path {
        self.rustc.parent().and_then(Path::parent).unwrap_or(Path::new(""))
    }

    /// rustup's name for it, without the host.
    pub(crate) fn name(&self) -> Option<String> {
        let dir = self.sysroot();
        if dir.parent()?.file_name()? != "toolchains" {
            return None;
        }
        let name = dir.file_name()?.to_str()?;
        Some(name.strip_suffix(HOST_TARGET).and_then(|n| n.strip_suffix('-')).unwrap_or(name).to_owned())
    }

    /// The name that will still mean this rustc after a `rustup update`:
    /// `nightly` is named by the date of its channel manifest, `stable` by
    /// its release version.
    fn pinned_name(&self) -> Option<String> {
        let name = self.name()?;
        if name == "nightly" {
            let manifest = fs::read_to_string(self.sysroot().join("lib/rustlib/multirust-channel-manifest.toml")).unwrap_or_default();
            let date = manifest.lines().take(10).find_map(|l| l.strip_prefix("date = \"")?.strip_suffix('"'));
            return Some(date.map_or(name, |date| format!("nightly-{date}")));
        }
        if name == "stable" {
            return Some(self.release().map_or(name, str::to_owned));
        }
        Some(name)
    }

    pub(crate) fn release(&self) -> Option<&str> {
        self.version.lines().find_map(|l| l.strip_prefix("release: ")).map(str::trim).filter(|r| !r.is_empty())
    }

    /// Whether this toolchain matches a requested channel/version name such as
    /// `1.100.1`, `1.100.1-<host>`, `stable`, or `nightly`.
    pub(crate) fn matches_channel(&self, channel: &str) -> bool {
        if let Some(name) = self.name()
            && (channel == name || channel == format!("{name}-{HOST_TARGET}"))
        {
            return true;
        }
        if let Some(release) = self.release() {
            if channel == release || channel == format!("{release}-{HOST_TARGET}") {
                return true;
            }
            if channel == "stable" && !self.nightly() && !release.contains("beta") {
                return true;
            }
            if channel == "nightly" && self.nightly() {
                return true;
            }
        }
        false
    }

    /// Whether this is the rustc whose internals (`rustc_driver-<hash>`) a
    /// plugin links against.
    fn has_driver(&self, driver: &str) -> bool {
        if has_driver(self.sysroot(), driver) {
            return true;
        }
        // Another rustc's library is there: no need to ask.
        if has_driver(self.sysroot(), "rustc_driver-") {
            return false;
        }
        // `FORGE_RUSTC` can be a launcher, outside of its toolchain.
        let mut cmd = Command::new(&self.rustc);
        cmd.args(["--print", "sysroot"]);
        if let Some(dir) = self.dir.as_deref().filter(|d| d.is_dir()) {
            cmd.current_dir(dir);
        }
        let out = crate::child::output(&mut cmd).ok().filter(|o| o.status.success());
        out.and_then(|o| String::from_utf8(o.stdout).ok()).is_some_and(|s| has_driver(Path::new(s.trim_end()), driver))
    }

    pub(crate) fn nightly(&self) -> bool {
        self.version.lines().any(|l| l.starts_with("release:") && (l.contains("nightly") || l.contains("dev")))
    }

    pub(crate) fn host(&self) -> &str {
        self.version.lines().find_map(|l| l.strip_prefix("host: ")).unwrap_or("")
    }
}

fn home() -> PathBuf {
    std::env::home_dir().unwrap_or_default()
}

/// The rustup proxy, which resolves the toolchain the way `cargo` does for
/// the user. Not the first `cargo` on PATH: that may be another shim.
pub(super) fn proxy(tool: &str) -> PathBuf {
    let cargo_home = std::env::var_os("CARGO_HOME").map(PathBuf::from).unwrap_or_else(|| home().join(".cargo"));
    let p = cargo_home.join("bin").join(format!("{tool}{}", std::env::consts::EXE_SUFFIX));
    if p.exists() { p } else { PathBuf::from(tool) }
}

/// The cargo that commands without compilation receive.
fn pass_through_cargo() -> PathBuf {
    std::env::var_os("FORGE_CARGO")
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
        .unwrap_or_else(|| proxy("cargo"))
}

/// What the cargo other commands pass through to prints for `args`
/// (`--version`, `+nightly -vV`...), without the last newline. None when that
/// cargo is missing or fails; its errors go to our stderr.
pub(crate) fn cargo_version(args: &[String]) -> Option<String> {
    let mut cmd = Command::new(pass_through_cargo());
    cmd.args(args).stdin(Stdio::null()).stderr(Stdio::inherit());
    let out = crate::child::output(&mut cmd).ok()?;
    let text = String::from_utf8(out.stdout).ok().filter(|text| out.status.success() && !text.trim().is_empty())?;
    Some(text.trim_end().to_string())
}

/// Whether `a` and `b` are the same program: one file, or copies of it
/// (rustup's proxies are hard links or copies of `rustup`).
pub(crate) fn same_program(a: &Path, b: &Path) -> bool {
    if let (Ok(ca), Ok(cb)) = (a.canonicalize(), b.canonicalize())
        && ca == cb
    {
        return true;
    }
    let (Ok(ma), Ok(mb)) = (std::fs::metadata(a), std::fs::metadata(b)) else { return false };
    // Hard links (how rustup installs its proxies) are one file: no need
    // to read twice the ~20 MB of `rustup` in every build to know it.
    if ma.len() == mb.len()
        && let (Some(ia), Some(ib)) = (
            store::FileIdentity::from_path_with_metadata(a, &ma),
            store::FileIdentity::from_path_with_metadata(b, &mb),
        )
        && ia.same_file(&ib)
    {
        return true;
    }
    ma.len() == mb.len() && std::fs::read(a).ok().is_some_and(|da| std::fs::read(b).ok().is_some_and(|db| da == db))
}

/// Whether pass-through selected a real file other than rustup's proxy.
fn non_proxy_cargo(pass_through: &Path) -> bool {
    pass_through.is_file() && !same_program(pass_through, &proxy("rustup"))
}

/// Explain the split without changing which cargo either kind of command runs.
fn cargo_notice(compiling: &Path, pass_through: &Path) -> Option<String> {
    if !non_proxy_cargo(pass_through) || same_program(pass_through, compiling) {
        return None;
    }
    Some(format!(
        "compiling commands use {}; pass-through commands use {}",
        compiling.display(),
        pass_through.display()
    ))
}

/// One line printed by `xcrun <args>`, an existing absolute path.
pub(super) fn xcrun(args: &[&str]) -> Option<String> {
    let out = Command::new("/usr/bin/xcrun").args(args).stderr(Stdio::null()).output().ok()?;
    let line = String::from_utf8(out.stdout).ok()?.trim_end().to_string();
    (out.status.success() && line.starts_with('/') && !line.contains('\n') && Path::new(&line).exists()).then_some(line)
}

/// What every link step of the build would ask `xcrun` (see
/// `wrapper::link_step`): the compiler driver behind `/usr/bin/cc`, when
/// that is the `cc` rustc would run, and the macOS SDK, when `SDKROOT`
/// does not name one already. Asked on two threads while cargo starts,
/// and left in a file next to the session log: cargo is not kept waiting,
/// and a link step that comes before the answers runs as it always did.
struct LinkTools(Option<(PathBuf, std::sync::Arc<std::sync::Mutex<bool>>)>);

impl LinkTools {
    fn find(session: &Path) -> LinkTools {
        if !cfg!(target_os = "macos") || !Path::new("/usr/bin/xcrun").exists() {
            return LinkTools(None);
        }
        let file = crate::wrapper::link_tools_file(session);
        let out = file.clone();
        // Set once the build is over: the answers are not wanted any more.
        let over = std::sync::Arc::new(std::sync::Mutex::new(false));
        let build_over = over.clone();
        std::thread::spawn(move || {
            let path = std::env::var_os("PATH").unwrap_or_default();
            let first_cc = std::env::split_paths(&path).map(|d| d.join("cc")).find(|p| p.is_file());
            let shim = first_cc.as_deref() == Some(Path::new("/usr/bin/cc"));
            let cc = std::thread::spawn(move || if shim { xcrun(&["-f", "cc"]) } else { None });
            let sdk = if std::env::var_os("SDKROOT").is_some() { None } else { xcrun(&["--sdk", "macosx", "--show-sdk-path"]) };
            let cc = cc.join().ok().flatten();
            let Ok(over) = build_over.lock() else { return };
            if *over {
                return;
            }
            // Written whole, then renamed: a wrapper reads both answers or none.
            let tmp = out.with_extension("link-tmp");
            if fs::write(&tmp, format!("{}\n{}\n", cc.unwrap_or_default(), sdk.unwrap_or_default())).is_ok() {
                let _ = fs::rename(&tmp, &out);
            }
        });
        LinkTools(Some((file, over)))
    }

    /// The build is over. Does not wait for `xcrun` (a build with nothing
    /// to do is over before it answers).
    fn remove(self) {
        if let Some((file, over)) = self.0
            && let Ok(mut over) = over.lock()
        {
            *over = true;
            let _ = fs::remove_file(file);
        }
    }
}

fn tool_in(dir: &Path, name: &str) -> PathBuf {
    dir.join("bin").join(format!("{name}{}", std::env::consts::EXE_SUFFIX))
}

fn rustc_version(rustc: &Path) -> Option<String> {
    rustc_version_in(rustc, None)
}

fn rustc_version_in(rustc: &Path, dir: Option<&Path>) -> Option<String> {
    tool_version_in(rustc, dir, "rustc", |v| v.contains("host: "))
}

fn cargo_works(cargo: &Path) -> bool {
    cargo_works_in(cargo, None)
}

fn cargo_works_in(cargo: &Path, dir: Option<&Path>) -> bool {
    tool_version_in(cargo, dir, "cargo", |v| v.starts_with("cargo ")).is_some()
}

/// Whether `tool` is a rustup proxy (a symlink, hardlink, or copy of `rustup`).
fn is_rustup_proxy(tool: &Path) -> bool {
    let canon = tool.canonicalize().unwrap_or_else(|_| tool.to_path_buf());
    if canon.file_stem().and_then(OsStr::to_str).is_some_and(|s| s.eq_ignore_ascii_case("rustup")) {
        return true;
    }
    let rustup_exe = format!("rustup{}", std::env::consts::EXE_SUFFIX);
    for candidate in [proxy("rustup"), tool.with_file_name(&rustup_exe), canon.with_file_name(&rustup_exe)] {
        if candidate.is_file() && same_program(tool, &candidate) {
            return true;
        }
    }
    false
}

/// Whether `path` is a text script or Windows command shim rather than a native
/// executable binary.
fn is_script_file(path: &Path) -> bool {
    if path.extension().and_then(OsStr::to_str).is_some_and(|ext| {
        ext.eq_ignore_ascii_case("cmd")
            || ext.eq_ignore_ascii_case("bat")
            || ext.eq_ignore_ascii_case("ps1")
            || ext.eq_ignore_ascii_case("sh")
    }) {
        return true;
    }
    let Ok(mut file) = fs::File::open(path) else {
        return true;
    };
    let mut head = [0u8; 2];
    match file.read(&mut head) {
        Ok(2) => &head == b"#!",
        _ => true,
    }
}

/// Whether `path` looks like a version-manager shim (mise, asdf, rtx, volta,
/// proto, anyenv, etc.) whose target toolchain depends on `cwd` or environment.
fn is_known_shim_path(path: &Path) -> bool {
    if path.file_stem().and_then(OsStr::to_str).is_some_and(|stem| {
        matches!(
            stem.to_ascii_lowercase().as_str(),
            "rustup" | "mise" | "rtx" | "asdf" | "volta" | "volta-shim" | "proto" | "proto-shim" | "anyenv" | "sccache"
        )
    }) {
        return true;
    }
    path.components().any(|c| {
        matches!(c, std::path::Component::Normal(name) if name.to_str().is_some_and(|s| s.eq_ignore_ascii_case("shims")))
    })
}

/// Sorted `rustc_driver-*` library filenames in `sysroot/{lib,bin}`.
fn sysroot_drivers(sysroot: &Path) -> Vec<String> {
    let mut drivers: Vec<String> = ["lib", "bin"]
        .iter()
        .filter_map(|d| fs::read_dir(sysroot.join(d)).ok())
        .flat_map(|rd| rd.flatten())
        .map(|e| e.file_name().to_string_lossy().into_owned())
        .filter(|name| name.contains("rustc_driver-"))
        .collect();
    drivers.sort();
    drivers.dedup();
    drivers
}

/// Returns `(canonical_path, sysroot_drivers)` only when `tool` is a direct,
/// self-contained toolchain binary (not a rustup proxy, shell script, or
/// version-manager shim) whose `-vV` output depends solely on the binary and
/// its toolchain sysroot.
fn direct_toolchain_binary(tool: &Path) -> Option<(PathBuf, Vec<String>)> {
    direct_toolchain_binary_with_drivers(tool, None)
}

fn direct_toolchain_binary_with_drivers(tool: &Path, known_sysroot: Option<(&Path, &[String])>) -> Option<(PathBuf, Vec<String>)> {
    let canon = tool.canonicalize().ok()?;
    if is_rustup_proxy(tool) || is_known_shim_path(tool) || is_known_shim_path(&canon) || is_script_file(&canon) {
        return None;
    }
    let bin = canon.parent()?;
    let sysroot = bin.parent()?;
    let drivers = match known_sysroot {
        Some((ks, d)) if ks == sysroot => d.to_vec(),
        _ => sysroot_drivers(sysroot),
    };
    let has_rustlib = sysroot.join("lib").join("rustlib").is_dir() || sysroot.join("lib64").join("rustlib").is_dir();
    let under_toolchains = sysroot.parent().and_then(Path::file_name) == Some(OsStr::new("toolchains"));
    if drivers.is_empty() && !has_rustlib && !under_toolchains {
        return None;
    }
    Some((canon, drivers))
}

/// If `tool` is a rustup proxy, ask `rustup which <kind>` in `dir` for the
/// real toolchain binary behind it so Forge invokes and identifies that binary
/// directly. Falls back to `tool` if `rustup` cannot resolve it (in which case
/// `tool_cache` still bypasses caching for the proxy).
fn unwrap_rustup_proxy(tool: PathBuf, kind: &str, dir: Option<&Path>) -> PathBuf {
    if !is_rustup_proxy(&tool) {
        return tool;
    }
    let rustup_exe = format!("rustup{}", std::env::consts::EXE_SUFFIX);
    let sibling = tool.with_file_name(&rustup_exe);
    let rustup = if sibling.is_file() {
        sibling
    } else if let Some(p) = resolve_rustup(&rustup_home()) {
        p
    } else {
        return tool;
    };
    let mut cmd = Command::new(rustup);
    cmd.args(["which", kind]);
    if let Some(dir) = dir.filter(|d| d.is_dir()) {
        cmd.current_dir(dir);
    }
    let Some(out) = crate::child::output(&mut cmd).ok().filter(|o| o.status.success()) else {
        return tool;
    };
    let resolved = PathBuf::from(String::from_utf8_lossy(&out.stdout).trim());
    if resolved.is_file() && !is_rustup_proxy(&resolved) { resolved } else { tool }
}

/// Query `<rustc> --print sysroot` in `dir` (if `dir` is a directory).
fn rustc_sysroot_in(rustc: &Path, dir: Option<&Path>) -> Option<PathBuf> {
    let mut cmd = Command::new(rustc);
    cmd.args(["--print", "sysroot"]);
    if let Some(dir) = dir.filter(|d| d.is_dir()) {
        cmd.current_dir(dir);
    }
    let out = crate::child::output(&mut cmd).ok().filter(|o| o.status.success())?;
    let text = String::from_utf8(out.stdout).ok()?;
    let trimmed = text.trim();
    (!trimmed.is_empty()).then(|| PathBuf::from(trimmed))
}

/// A directory outside any project worktree used to detect whether a custom
/// wrapper script resolves a different sysroot depending on `cwd`.
fn neutral_probe_dir() -> PathBuf {
    #[cfg(unix)]
    {
        PathBuf::from("/")
    }
    #[cfg(not(unix))]
    {
        std::env::temp_dir()
    }
}

/// If `rustc` is a non-direct shim (such as `mise`, `asdf`, `rtx`, `volta`,
/// `proto`, a fallback rustup proxy, a native shim binary, or a cwd-dependent
/// wrapper script), resolve its underlying direct toolchain binary via
/// `<rustc> --print sysroot` in `dir`.
///
/// Only unwraps when `<sysroot>/bin/rustc` is a `direct_toolchain_binary` and
/// its `-vV` matches `<rustc> -vV` in `dir`, so custom wrappers that alter
/// behavior or mock `-vV` (such as instrumentation scripts or Nix wrappers)
/// are never bypassed.
fn unwrap_shim_rustc(rustc: PathBuf, dir: Option<&Path>) -> PathBuf {
    if direct_toolchain_binary(&rustc).is_some() {
        return rustc;
    }
    let canon = rustc.canonicalize().unwrap_or_else(|_| rustc.clone());
    let known_or_native =
        is_rustup_proxy(&rustc) || is_known_shim_path(&rustc) || is_known_shim_path(&canon) || !is_script_file(&canon);
    let abs_rustc = if rustc.is_absolute() {
        rustc.clone()
    } else {
        std::env::current_dir().map(|cwd| cwd.join(&rustc)).unwrap_or_else(|_| rustc.clone())
    };
    let Some(shim_version) = rustc_version_in(&abs_rustc, dir) else {
        return rustc;
    };
    // For custom scripts outside known shim paths, check cwd-dependence via
    // `-vV` before running `--print sysroot`, so non-cwd-dependent custom
    // wrappers (such as Nix wrappers or test scripts that only handle `-vV`)
    // are never probed with extra flags or bypassed.
    if !known_or_native {
        let neutral = neutral_probe_dir();
        if rustc_version_in(&abs_rustc, Some(&neutral)).as_deref() == Some(shim_version.as_str()) {
            return rustc;
        }
    }
    let Some(sysroot) = rustc_sysroot_in(&abs_rustc, dir) else {
        return rustc;
    };
    let candidate = tool_in(&sysroot, "rustc");
    if direct_toolchain_binary(&candidate).is_none() {
        return rustc;
    }
    let Some(direct_version) = rustc_version(&candidate) else {
        return rustc;
    };
    if direct_version == shim_version { candidate } else { rustc }
}

/// If `cargo` is a non-direct shim and `rustc` resolved to a direct toolchain
/// binary, unwrap `cargo` to `<rustc_dir>/cargo` when it is also a direct
/// toolchain binary whose `-vV` matches `<cargo> -vV` in `dir`.
fn unwrap_shim_cargo(cargo: PathBuf, rustc: &Path, dir: Option<&Path>, allow_script: bool) -> PathBuf {
    if direct_toolchain_binary(&cargo).is_some() || direct_toolchain_binary(rustc).is_none() {
        return cargo;
    }
    let canon = cargo.canonicalize().unwrap_or_else(|_| cargo.clone());
    let known_or_native =
        is_rustup_proxy(&cargo) || is_known_shim_path(&cargo) || is_known_shim_path(&canon) || !is_script_file(&canon);
    if !known_or_native && !allow_script {
        return cargo;
    }
    let candidate = rustc.with_file_name(format!("cargo{}", std::env::consts::EXE_SUFFIX));
    if direct_toolchain_binary(&candidate).is_none() {
        return cargo;
    }
    let Some(shim_version) = tool_version_in(&cargo, dir, "cargo", |v| v.starts_with("cargo ")) else {
        return cargo;
    };
    let Some(direct_version) = tool_version_in(&candidate, None, "cargo", |v| v.starts_with("cargo ")) else {
        return cargo;
    };
    if direct_version == shim_version { candidate } else { cargo }
}

fn tool_file_identity(path: &Path, h: &mut Hasher) -> Option<()> {
    let md = fs::metadata(path).ok()?;
    h.field(path.as_os_str().as_encoded_bytes());
    h.field(format!("{} {:?} {:?}", md.len(), md.modified().ok(), md.permissions()));
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        h.field(format!("{} {} {}.{}", md.dev(), md.ino(), md.ctime(), md.ctime_nsec()));
    }
    Some(())
}

/// Atomically writes a small cache file under `$FORGE_HOME/cache` so parallel
/// builds across worktrees never observe a half-written cache entry.
pub(crate) fn write_cache_atomic(path: &Path, content: &str) -> std::io::Result<()> {
    static NEXT_TMP: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    store::with_private_parent(path, || {
        let seq = NEXT_TMP.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let name = path.file_name().unwrap_or_default().to_string_lossy();
        let tmp = path.with_file_name(format!(".{name}.tmp.{}.{seq}", std::process::id()));
        if let Err(e) = fs::write(&tmp, content) {
            let _ = fs::remove_file(&tmp);
            return Err(e);
        }
        if let Err(e) = fs::rename(&tmp, path) {
            let _ = fs::remove_file(&tmp);
            return Err(e);
        }
        Ok(())
    })
}

/// What `<tool> -vV` prints when executed in `dir` (if `dir` is a directory),
/// if it is `valid`.
fn tool_version_in(tool: &Path, dir: Option<&Path>, name: &str, valid: fn(&str) -> bool) -> Option<String> {
    let direct = direct_toolchain_binary(tool);
    tool_version_with_direct(tool, dir, name, valid, direct.as_ref())
}

fn tool_version_with_direct(
    tool: &Path,
    dir: Option<&Path>,
    name: &str,
    valid: fn(&str) -> bool,
    direct: Option<&(PathBuf, Vec<String>)>,
) -> Option<String> {
    // `rustc -vV` costs ~20 ms: remember it per direct toolchain binary.
    // Proxies, shims, and wrapper scripts return `None` from `tool_cache` and
    // are always queried live in `dir`.
    let cache = direct.and_then(|(canon, drivers)| tool_cache_from_direct(canon, drivers, name));
    if let Some(cache) = &cache
        && let Ok(v) = fs::read_to_string(cache)
        && valid(&v)
    {
        return Some(v);
    }
    let mut cmd = Command::new(tool);
    cmd.arg("-vV");
    if let Some(dir) = dir.filter(|d| d.is_dir()) {
        cmd.current_dir(dir);
    }
    let out = crate::child::output(&mut cmd).ok()?;
    let v = String::from_utf8(out.stdout).ok().filter(|v| out.status.success() && valid(v))?;
    if let Some(cache) = &cache {
        let _ = write_cache_atomic(cache, &v);
    }
    Some(v)
}

/// Computes `__FORGE_RUSTC_ID` for `tc`.
///
/// Direct toolchain binaries stay on the `v2` key domain so existing warm
/// stores remain reusable. Non-direct tools (proxies, shims, and wrapper
/// scripts) move to the `v3` domain so builds cannot hit entries that an older
/// Forge release may have stored under a stale `tool_cache` version.
fn compute_rustc_id(tc: &Toolchain) -> String {
    let domain = if tc.is_direct_rustc() {
        "forge store v2 rustc id"
    } else {
        "forge store v3 rustc id"
    };
    let mut rustc_id = Hasher::derive_key(domain);
    rustc_id.field(&tc.version);
    rustc_id.field(tc.rustc.as_os_str().as_encoded_bytes());
    rustc_id.hex()
}

/// Where `$FORGE_HOME/cache` keeps the `-vV` answer `name` about a direct
/// toolchain binary at `tool`. Returns `None` for rustup proxies, shims, and
/// wrapper scripts whose output depends on `cwd` or environment. Another
/// binary renamed over this one can have the same length and time (written in
/// the same clock tick): its inode, change time, and sysroot driver names tell
/// them apart.
#[cfg(all(test, unix))]
fn tool_cache(tool: &Path, name: &str) -> Option<PathBuf> {
    let (canon, drivers) = direct_toolchain_binary(tool)?;
    tool_cache_from_direct(&canon, &drivers, name)
}

fn tool_cache_from_direct(canon: &Path, drivers: &[String], name: &str) -> Option<PathBuf> {
    let mut h = Hasher::derive_key("forge store v3 tool version");
    tool_file_identity(canon, &mut h)?;
    for driver in drivers {
        h.field(driver);
    }
    Some(store::forge_home().join("cache").join(format!("{name}-{}", &h.hex()[..24])))
}

/// The toolchain file rustup would obey in `dir`, and what it asks for.
pub(crate) fn project_toolchain(dir: &Path) -> Option<(PathBuf, String)> {
    dir.ancestors().flat_map(|d| [d.join("rust-toolchain"), d.join("rust-toolchain.toml")]).find_map(|file| {
        let text = fs::read_to_string(&file).ok()?;
        let channel = match toml_edit::Document::parse(text.as_str()) {
            Ok(doc) => {
                let get = |key| doc.get("toolchain").and_then(|t| t.get(key)).and_then(|v| v.as_str()).map(str::to_owned);
                get("channel").or_else(|| get("path"))?
            }
            // The old format: just the name.
            Err(_) => text.lines().next()?.trim().to_owned(),
        };
        Some((file, channel))
    })
}

fn rustup_default_toolchain(rustup_home: &Path) -> Option<String> {
    let text = fs::read_to_string(rustup_home.join("settings.toml")).ok()?;
    let doc = toml_edit::Document::parse(text.as_str()).ok()?;
    doc.get("default_toolchain")?.as_str().map(str::trim).filter(|s| !s.is_empty()).map(str::to_owned)
}

/// The toolchain to build with: `+name` if given, else the active project's
/// or rustup default's when a plugin matches it, else the one a plugin was
/// installed for, else nightly, else whatever rustup picks here.
pub(crate) fn find_toolchain(explicit: Option<&str>) -> Result<Toolchain, String> {
    find_toolchain_in(explicit, &std::env::current_dir().unwrap_or_default())
}

pub(crate) fn find_toolchain_in(explicit: Option<&str>, dir: &Path) -> Result<Toolchain, String> {
    let plugins = find_plugins();
    let project = project_toolchain(dir).map(|(_, ch)| ch);
    find_toolchain_for(explicit, &plugins, project.as_deref(), Some(dir))
}

pub(crate) fn rustup_home() -> PathBuf {
    std::env::var_os("RUSTUP_HOME").map(PathBuf::from).unwrap_or_else(|| home().join(".rustup"))
}

fn toolchain_from_env(rustup_home: &Path, plugins: &[PathBuf]) -> Option<String> {
    let name = std::env::var("RUSTUP_TOOLCHAIN").ok().filter(|name| !name.is_empty())?;
    if name.contains("nightly") {
        return Some(name);
    }
    let tc = toolchain_dirs(rustup_home, &name).iter().find_map(|dir| Toolchain::in_dir(dir, Source::Env))?;
    plugins.iter().any(|p| plugin_mismatch(p, &tc).is_none()).then_some(name)
}

/// Whether `FORGE_OFFLINE` disables network access (`1`, `true`, `yes`, or any
/// non-empty value other than `0` / `false` / `no` / `off`).
pub(crate) fn offline_mode() -> bool {
    std::env::var("FORGE_OFFLINE").ok().is_some_and(|v| {
        let v = v.trim();
        !v.is_empty() && !matches!(v.to_ascii_lowercase().as_str(), "0" | "false" | "no" | "off")
    })
}

/// Locate an executable named `spec` on `PATH`, or directly if `spec` contains
/// a path separator.
fn resolve_tool(spec: &OsStr) -> Option<PathBuf> {
    let p = Path::new(spec);
    if p.components().count() > 1 || p.is_absolute() {
        return p.is_file().then(|| p.to_path_buf());
    }
    let path_var = std::env::var_os("PATH")?;
    let dirs: Vec<PathBuf> = std::env::split_paths(&path_var).collect();
    #[cfg(unix)]
    {
        crate::native_cache::find(&dirs, spec)
    }
    #[cfg(not(unix))]
    {
        let exe = if p.extension().is_none() && !std::env::consts::EXE_SUFFIX.is_empty() {
            let mut s = spec.to_os_string();
            s.push(std::env::consts::EXE_SUFFIX);
            PathBuf::from(s)
        } else {
            p.to_path_buf()
        };
        dirs.iter().map(|d| d.join(&exe)).find(|c| c.is_file())
    }
}

/// Locate `rustup` only when it is on `PATH` or when `rustup_home/toolchains`
/// exists alongside `$CARGO_HOME/bin/rustup`. Avoids spawning `rustup` in
/// rustup-free environments.
fn resolve_rustup(rustup_home: &Path) -> Option<PathBuf> {
    if let Some(p) = resolve_tool(OsStr::new("rustup")) {
        return Some(p);
    }
    if rustup_home.join("toolchains").is_dir() {
        let p = proxy("rustup");
        if p.is_file() {
            return Some(p);
        }
    }
    None
}

/// Resolves `CARGO` from the environment, ignoring a value that points back at
/// `forge` itself (for example, inside a third-party Cargo subcommand launched
/// by `forge <subcmd>`).
fn cargo_from_env() -> Option<PathBuf> {
    let path = std::env::var_os("CARGO")
        .filter(|v| !v.is_empty())
        .and_then(|v| resolve_tool(&v))?;
    if std::env::current_exe().ok().is_some_and(|exe| same_program(&path, &exe)) {
        return None;
    }
    Some(path)
}

/// Resolve a pre-installed `rustc` + `cargo` from `RUSTC` / `CARGO` / `PATH`
/// without invoking `rustup`.
fn find_path_toolchain(source: Source, dir: Option<&Path>) -> Option<Toolchain> {
    let rustc = std::env::var_os("RUSTC")
        .filter(|v| !v.is_empty())
        .and_then(|v| resolve_tool(&v))
        .or_else(|| resolve_tool(OsStr::new("rustc")))?;
    let rustc = unwrap_rustup_proxy(rustc, "rustc", dir);
    let rustc = unwrap_shim_rustc(rustc, dir);
    let cargo = cargo_from_env()
        .or_else(|| {
            let sibling = rustc.with_file_name(format!("cargo{}", std::env::consts::EXE_SUFFIX));
            sibling.is_file().then_some(sibling)
        })
        .or_else(|| resolve_tool(OsStr::new("cargo")))?;
    let cargo = unwrap_rustup_proxy(cargo, "cargo", dir);
    let cargo = unwrap_shim_cargo(cargo, &rustc, dir, false);
    Toolchain::new_in(cargo, rustc, source, dir)
}

/// Whether the environment names the toolchain, which may not work.
pub(crate) fn toolchain_chosen() -> bool {
    std::env::var_os("FORGE_CARGO").is_some()
        || std::env::var_os("FORGE_RUSTC").is_some()
        || toolchain_from_env(&rustup_home(), &find_plugins()).is_some()
}

pub(crate) fn toolchain_installed(rustup_home: &Path, name: &str) -> bool {
    toolchain_dirs(rustup_home, name).iter().any(|dir| Toolchain::in_dir(dir, Source::Marker).is_some())
}

fn find_toolchain_for(explicit: Option<&str>, plugins: &[PathBuf], project_channel: Option<&str>, dir: Option<&Path>) -> Result<Toolchain, String> {
    if let Some(cargo) = std::env::var_os("FORGE_CARGO").map(PathBuf::from) {
        let rustc = std::env::var_os("FORGE_RUSTC")
            .map(PathBuf::from)
            .unwrap_or_else(|| cargo.with_file_name(format!("rustc{}", std::env::consts::EXE_SUFFIX)));
        let same_dir = cargo.parent() == rustc.parent();
        let cargo = unwrap_rustup_proxy(cargo, "cargo", dir);
        let rustc_orig = unwrap_rustup_proxy(rustc, "rustc", dir);
        let rustc = unwrap_shim_rustc(rustc_orig.clone(), dir);
        let cargo = unwrap_shim_cargo(cargo, &rustc, dir, same_dir && rustc != rustc_orig);
        return Toolchain::new_in(cargo, rustc, Source::ForgeCargo, dir)
            .ok_or_else(|| "FORGE_CARGO / FORGE_RUSTC do not point to a working toolchain".to_string());
    }
    if let Some(rustc) = std::env::var_os("FORGE_RUSTC").map(PathBuf::from) {
        let rustc = unwrap_rustup_proxy(rustc, "rustc", dir);
        let rustc = unwrap_shim_rustc(rustc, dir);
        let cargo = {
            let sibling = rustc.with_file_name(format!("cargo{}", std::env::consts::EXE_SUFFIX));
            sibling
                .is_file()
                .then_some(sibling)
                .or_else(cargo_from_env)
                .or_else(|| resolve_tool(OsStr::new("cargo")))
        }
        .map(|cargo| {
            let cargo = unwrap_rustup_proxy(cargo, "cargo", dir);
            unwrap_shim_cargo(cargo, &rustc, dir, false)
        });
        return cargo
            .and_then(|cargo| Toolchain::new_in(cargo, rustc, Source::ForgeCargo, dir))
            .ok_or_else(|| "FORGE_CARGO / FORGE_RUSTC do not point to a working toolchain".to_string());
    }
    let home = rustup_home();
    // Like rustup itself, an explicit `+toolchain` wins, then RUSTUP_TOOLCHAIN.
    // Without this, a newer `nightly-<host>` directory installed next to a
    // pinned nightly would silently replace the rustc the plugin was built for.
    let from_env = toolchain_from_env(&home, plugins);
    let selected = explicit.map(|n| (n, Source::Argument)).or(from_env.as_deref().map(|n| (n, Source::Env)));
    find_rustup_toolchain(&home, selected, plugins, project_channel, dir)
}

/// The directories rustup's toolchain `name` can have.
fn toolchain_dirs(rustup_home: &Path, name: &str) -> [PathBuf; 2] {
    [format!("{name}-{HOST_TARGET}"), name.to_string()].map(|dir| rustup_home.join("toolchains").join(dir))
}

/// What keeps the installed toolchain `name` from being used: the tool it
/// lacks. None if it works, or is not installed at all.
pub(crate) fn missing_tool(rustup_home: &Path, name: &str) -> Option<&'static str> {
    let dir = toolchain_dirs(rustup_home, name).into_iter().find(|dir| dir.is_dir())?;
    if rustc_version(&tool_in(&dir, "rustc")).is_none() {
        return Some("rustc");
    }
    (!cargo_works(&tool_in(&dir, "cargo"))).then_some("cargo")
}

fn find_rustup_toolchain(rustup_home: &Path, selected: Option<(&str, Source)>, plugins: &[PathBuf], project_channel: Option<&str>, dir: Option<&Path>) -> Result<Toolchain, String> {
    let direct = |name: &str, source: Source| toolchain_dirs(rustup_home, name).iter().find_map(|dir| Toolchain::in_dir(dir, source));
    let via_rustup = |name: Option<&str>, source: Source| {
        let rustup = resolve_rustup(rustup_home)?;
        let which = |tool: &str| {
            let mut c = Command::new(&rustup);
            c.args(["which", tool]);
            if let Some(n) = name {
                c.args(["--toolchain", n]);
            }
            if let Some(d) = dir.filter(|d| d.is_dir()) {
                c.current_dir(d);
            }
            let out = crate::child::output(&mut c).ok().filter(|o| o.status.success())?;
            Some(PathBuf::from(String::from_utf8(out.stdout).ok()?.trim()))
        };
        Toolchain::new_in(which("cargo")?, which("rustc")?, source, dir)
    };
    if let Some((name, source)) = selected {
        return direct(name, source)
            .or_else(|| via_rustup(Some(name), source))
            .or_else(|| {
                if missing_tool(rustup_home, name).is_some() {
                    return None;
                }
                find_path_toolchain(source, dir).filter(|tc| tc.matches_channel(name))
            })
            .ok_or_else(|| match missing_tool(rustup_home, name) {
                Some(tool) => format!("toolchain `{name}` has no working {tool}"),
                None => format!("toolchain `{name}` not found"),
            });
    }
    let matching_plugin = |tc: &Toolchain| plugins.iter().find(|p| plugin_mismatch(p, tc).is_none());
    // Project `rust-toolchain.toml` / `rust-toolchain` when one of our plugins
    // matches it (e.g. a nightly-2026-11-13 project when both stable and
    // nightly plugins are installed).
    if let Some(channel) = project_channel
        && let Some(tc) = direct(channel, Source::Project)
        && matching_plugin(&tc).is_some()
    {
        return Ok(tc);
    }
    // Rustup's default toolchain when one of our plugins matches it. If the
    // default is floating (`stable`/`nightly`) and the matching plugin's
    // pinned toolchain is also installed, prefer the pinned one so a
    // concurrent `rustup update` cannot shift it.
    if let Some(default) = rustup_default_toolchain(rustup_home)
        && let Some(tc) = direct(&default, Source::Default)
        && let Some(plugin) = matching_plugin(&tc)
    {
        let floating = matches!(tc.name().as_deref(), Some("stable" | "nightly" | "beta"));
        if floating
            && let Some(marker) = Marker::read(plugin)
            && marker.built_for(&tc)
            && let Some(pinned) = marker.toolchain.as_deref()
            && !matches!(pinned, "stable" | "nightly" | "beta")
            && let Some(pinned_tc) = direct(pinned, Source::Marker)
        {
            return Ok(pinned_tc);
        }
        return Ok(tc);
    }
    // Only if it is installed (no rustup, which would install it): the
    // plugin's rustc stays there when `rustup update` replaces `nightly`/`stable`.
    // Not a plugin for another machine: its toolchain cannot load it either.
    for plugin in plugins {
        let pinned = Marker::read(plugin).filter(|m| !m.foreign()).and_then(|m| m.toolchain);
        if let Some(tc) = pinned.and_then(|name| direct(&name, Source::Marker)) {
            return Ok(tc);
        }
    }
    let tc = direct("nightly", Source::Nightly).or_else(|| via_rustup(None, Source::Rustup));
    // A plugin without such a marker, or whose toolchain has another name now.
    if !plugins.is_empty() && tc.as_ref().is_none_or(|tc| matching_plugin(tc).is_none()) {
        for plugin in plugins {
            if let Some(tc) = plugin_driver(plugin).and_then(|driver| toolchain_with_driver(rustup_home, &driver)) {
                return Ok(tc);
            }
        }
    }
    tc.or_else(|| direct("stable", Source::Default))
        .or_else(|| find_path_toolchain(Source::Path, dir))
        .ok_or_else(|| "no Rust toolchain found (install rustup, or ensure rustc and cargo are on PATH)".to_string())
}

/// The installed toolchain that has `driver`, under the name that lasts.
fn toolchain_with_driver(rustup_home: &Path, driver: &str) -> Option<Toolchain> {
    let mut dirs: Vec<PathBuf> = fs::read_dir(rustup_home.join("toolchains")).ok()?.flatten().map(|e| e.path()).collect();
    dirs.retain(|dir| has_driver(dir, driver));
    dirs.sort_by_key(|dir| {
        let name = dir.file_name().unwrap_or_default().to_string_lossy().into_owned();
        let short = name.strip_suffix(HOST_TARGET).and_then(|n| n.strip_suffix('-')).unwrap_or(&name);
        let pinned = short.starts_with("nightly-2")
            || (short.as_bytes().first().is_some_and(u8::is_ascii_digit)
                && short.bytes().filter(|&b| b == b'.').count() >= 2);
        let minor = short.as_bytes().first().is_some_and(u8::is_ascii_digit);
        (!pinned, !minor, name)
    });
    dirs.iter().find_map(|dir| Toolchain::in_dir(dir, Source::Plugin))
}

fn has_driver(sysroot: &Path, driver: &str) -> bool {
    // (The DLL is in `bin`.)
    ["lib", "bin"].iter().filter_map(|d| fs::read_dir(sysroot.join(d)).ok()).flat_map(|rd| rd.flatten())
        .any(|e| e.file_name().to_string_lossy().contains(driver))
}

/// The `DT_NEEDED` entries of a 64-bit little-endian ELF shared object
/// (Linux Arm64 and x64), the libraries the dynamic loader opens with it.
/// None: not such an ELF file, or a malformed one.
fn elf_needed(data: &[u8]) -> Option<Vec<&str>> {
    const PT_LOAD: u32 = 1;
    const PT_DYNAMIC: u32 = 2;
    const DT_NULL: u64 = 0;
    const DT_NEEDED: u64 = 1;
    const DT_STRTAB: u64 = 5;
    const DT_STRSZ: u64 = 10;
    // ELF magic, ELFCLASS64, ELFDATA2LSB.
    if data.get(..6)? != b"\x7fELF\x02\x01" {
        return None;
    }
    let u16_at = |at: usize| Some(u16::from_le_bytes(data.get(at..at.checked_add(2)?)?.try_into().ok()?));
    let u32_at = |at: usize| Some(u32::from_le_bytes(data.get(at..at.checked_add(4)?)?.try_into().ok()?));
    let u64_at = |at: usize| Some(u64::from_le_bytes(data.get(at..at.checked_add(8)?)?.try_into().ok()?));
    let (phoff, phentsize, phnum) = (usize::try_from(u64_at(0x20)?).ok()?, usize::from(u16_at(0x36)?), usize::from(u16_at(0x38)?));
    if phentsize < 0x38 {
        return None;
    }
    let mut loads = Vec::new();
    let mut dynamic = None;
    for i in 0..phnum {
        let ph = phoff.checked_add(i.checked_mul(phentsize)?)?;
        let (offset, vaddr, filesz) = (
            u64_at(ph.checked_add(0x08)?)?,
            u64_at(ph.checked_add(0x10)?)?,
            u64_at(ph.checked_add(0x20)?)?,
        );
        match u32_at(ph)? {
            PT_LOAD => loads.push((vaddr, offset, filesz)),
            PT_DYNAMIC => dynamic = Some((offset, filesz)),
            _ => {}
        }
    }
    let (dyn_offset, dyn_size) = dynamic?;
    // `DT_STRTAB` is an address: where the segment that holds it is in the file.
    let file_offset = |addr: u64| {
        loads.iter().find(|&&(vaddr, _, size)| addr >= vaddr && addr - vaddr < size).and_then(|&(vaddr, offset, _)| {
            usize::try_from((addr - vaddr).checked_add(offset)?).ok()
        })
    };
    let (mut needed, mut strtab, mut strsz) = (Vec::new(), None, None);
    let start = usize::try_from(dyn_offset).ok()?;
    let dyn_end = start.checked_add(usize::try_from(dyn_size).ok()?)?;
    let mut entry = start;
    while entry.checked_add(16).is_some_and(|end| end <= dyn_end) {
        match (u64_at(entry)?, u64_at(entry + 8)?) {
            (DT_NULL, _) => break,
            (DT_NEEDED, name) => needed.push(name),
            (DT_STRTAB, addr) => strtab = Some(addr),
            (DT_STRSZ, sz) => strsz = Some(sz),
            _ => {}
        }
        entry += 16;
    }
    let strtab = file_offset(strtab?)?;
    let strtab_slice = match strsz {
        Some(sz) => data.get(strtab..strtab.checked_add(usize::try_from(sz).ok()?)?)?,
        None => data.get(strtab..)?,
    };
    needed.into_iter().map(|name| {
        let rest = strtab_slice.get(usize::try_from(name).ok()?..)?;
        std::str::from_utf8(&rest[..memchr::memchr(0, rest)?]).ok()
    }).collect()
}

/// `rustc_driver-<hash>` from the ELF plugin's `librustc_driver-<hash>.so`
/// dependency.
fn elf_plugin_driver(data: &[u8]) -> Option<String> {
    elf_needed(data)?.into_iter().find_map(|lib| {
        let driver = lib.strip_prefix("lib")?.strip_suffix(".so")?;
        let hash = driver.strip_prefix("rustc_driver-")?;
        (hash.len() >= 8 && hash.bytes().all(|b| b.is_ascii_hexdigit())).then(|| driver.to_owned())
    })
}

fn scan_plugin_driver(data: &[u8]) -> Option<String> {
    // An ELF plugin says exactly: its dynamic section (never fall back to a
    // raw byte scan on ELF files). Mach-O and PE: the name is near the start.
    if data.starts_with(b"\x7fELF") {
        return elf_plugin_driver(data);
    }
    const PREFIX: &[u8] = b"rustc_driver-";
    let find_in = |slice: &[u8]| {
        memchr::memmem::find_iter(slice, PREFIX).find_map(|at| {
            let hash = data[at + PREFIX.len()..].iter().take_while(|b| b.is_ascii_hexdigit()).count();
            (hash >= 8).then(|| String::from_utf8_lossy(&data[at..at + PREFIX.len() + hash]).into_owned())
        })
    };
    // Mach-O LC_LOAD_DYLIB and ELF dynamic headers sit near the start of the
    // plugin; scan the first 64 KiB before scanning the entire ~10 MB image.
    let head = data.len().min(64 << 10);
    find_in(&data[..head]).or_else(|| if head < data.len() { find_in(data) } else { None })
}

fn plugin_meta_key(canon: &Path, id: &store::FileIdentity) -> String {
    let mut h = Hasher::derive_key("forge store v2 plugin meta");
    h.field(canon.as_os_str().as_encoded_bytes());
    h.field(id.dev.to_string());
    h.field(id.ino.to_string());
    h.field(id.len.to_string());
    h.field(format!("{}:{}", id.mtime, id.mtime_nsec));
    h.field(format!("{}:{}", id.ctime, id.ctime_nsec));
    h.hex()
}

fn valid_plugin_digest(digest: &str) -> bool {
    digest.strip_prefix("blake3-").is_some_and(|hex| hex.len() == 64 && hex.bytes().all(|b| b.is_ascii_hexdigit()))
}

fn compute_plugin_digest(data: &[u8]) -> String {
    format!("blake3-{}", hash::hex_of(data))
}

type PluginInfoMap = HashMap<String, (Option<String>, String)>;

/// Returns `(rustc_driver_name, backend_digest)` for `plugin`, reading the
/// ~10 MB shared library at most once on a miss and zero times when the
/// plugin is settled and matches `$FORGE_HOME/cache/plugin-meta-v1-*`.
fn plugin_info(plugin: &Path) -> std::io::Result<(Option<String>, String)> {
    static CACHE: Mutex<Option<PluginInfoMap>> = Mutex::new(None);
    let started = SystemTime::now();
    let canon = plugin.canonicalize().unwrap_or_else(|_| plugin.to_path_buf());
    let md = fs::metadata(&canon)?;
    let id = store::FileIdentity::from_path_with_metadata(&canon, &md);
    let meta_key = id.filter(|id| id.settled(started)).map(|id| plugin_meta_key(&canon, &id));
    let cache_file = |key: &str| store::forge_home().join("cache").join(format!("plugin-meta-v1-{}", &key[..24.min(key.len())]));
    if let Some(ref key) = meta_key {
        if let Some(entry) = CACHE.lock().unwrap().as_ref().and_then(|m| m.get(key)).cloned() {
            return Ok(entry);
        }
        let cache_path = cache_file(key);
        if let Ok(text) = fs::read_to_string(&cache_path)
            && let Some(rest) = text.trim_end_matches('\n').strip_prefix("v1\t")
        {
            let mut parts = rest.split('\t');
            if let (Some(k), Some(digest), Some(driver), None) =
                (parts.next(), parts.next(), parts.next(), parts.next())
                && k == key
                && valid_plugin_digest(digest)
            {
                let driver = (!driver.is_empty()).then(|| driver.to_string());
                let digest = digest.to_string();
                CACHE.lock().unwrap().get_or_insert_with(HashMap::new).insert(key.clone(), (driver.clone(), digest.clone()));
                return Ok((driver, digest));
            }
        }
    }
    let data = fs::read(&canon)?;
    let driver = scan_plugin_driver(&data);
    let digest = compute_plugin_digest(&data);
    if let Some(key) = meta_key
        && store::FileIdentity::from_path(&canon).map(|now| plugin_meta_key(&canon, &now)).as_deref() == Some(key.as_str())
    {
        CACHE.lock().unwrap().get_or_insert_with(HashMap::new).insert(key.clone(), (driver.clone(), digest.clone()));
        let cache_path = cache_file(&key);
        let driver_str = driver.as_deref().unwrap_or("");
        if !driver_str.contains(['\t', '\n', '\r']) && store::create_private_dir_all(cache_path.parent().unwrap()).is_ok() {
            let _ = crate::wrapper::write_artifact_record(&cache_path, &format!("v1\t{key}\t{digest}\t{driver_str}\n"));
        }
    }
    Ok((driver, digest))
}

/// The compiler library the plugin links against, `rustc_driver-<hash>`: the
/// hash is another one in every build of rustc.
fn plugin_driver(plugin: &Path) -> Option<String> {
    plugin_info(plugin).ok().and_then(|(driver, _)| driver)
}

/// Why `plugin` does not load into the rustc of `tc`: for builds and for
/// `forge doctor`. A marker that names this rustc is not enough, the plugin
/// may have been replaced under it.
pub(crate) fn plugin_mismatch(plugin: &Path, tc: &Toolchain) -> Option<String> {
    let line = |v: &str| v.lines().next().unwrap_or("?").to_string();
    let marker = Marker::read(plugin);
    if let Some(m) = &marker && !m.built_for(tc) {
        let (built, this) = (line(&m.version), line(&tc.version));
        // Same release for another machine: an x64 and an Arm64 toolchain.
        let host = |v: &str| v.lines().find_map(|l| l.strip_prefix("host: ")).map(str::to_owned);
        if built == this && let (Some(a), Some(b)) = (host(&m.version), host(&tc.version)) && a != b {
            return Some(format!("the Forge plugin was built for `{built}` on {a}, not on {b}"));
        }
        return Some(format!("the Forge plugin was built for `{built}`, not `{this}`"));
    }
    let driver = plugin_driver(plugin).filter(|driver| !tc.has_driver(driver))?;
    Some(match marker {
        Some(_) => format!("the Forge plugin links against another rustc than its marker says ({driver})"),
        None => format!("the Forge plugin was built for another rustc ({driver}) than `{}`", line(&tc.version)),
    })
}

/// Whether `plugin` links against this rustc, whatever the marker says.
/// None: the plugin does not say what it links against.
pub(crate) fn plugin_links_to(plugin: &Path, tc: &Toolchain) -> Option<bool> {
    plugin_driver(plugin).map(|driver| tc.has_driver(&driver))
}

/// All Forge plugins in `$FORGE_HOME/backend`: the top-level plugin plus any
/// per-toolchain subdirectories (`backend/<toolchain>/<PLUGIN>`), in
/// deterministic order.
fn installed_plugins(backend_dir: &Path) -> Vec<PathBuf> {
    let mut out = Vec::new();
    let top = backend_dir.join(PLUGIN);
    if top.is_file() {
        out.push(top);
    }
    if let Ok(rd) = fs::read_dir(backend_dir) {
        let mut subdirs: Vec<PathBuf> = rd.flatten().map(|e| e.path()).filter(|p| p.is_dir()).collect();
        subdirs.sort();
        for dir in subdirs {
            let candidate = dir.join(PLUGIN);
            if candidate.is_file() {
                out.push(candidate);
            }
        }
    }
    out
}

/// Plugins discovered from an explicit `FORGE_BACKEND` path: either a direct
/// plugin file or a backend directory containing `PLUGIN` directly and/or
/// under `<toolchain>/<PLUGIN>`. Always returns regular file paths.
pub(crate) fn plugins_from_backend_path(path: &Path) -> Vec<PathBuf> {
    if path.is_file() {
        return vec![path.to_path_buf()];
    }
    if path.is_dir() {
        let mut found = installed_plugins(path);
        let mut seen = HashSet::new();
        found.retain(|p| seen.insert(p.canonicalize().unwrap_or_else(|_| p.clone())));
        return found;
    }
    Vec::new()
}

/// Error message when `FORGE_BACKEND` points to `path` and yields no plugin.
pub(crate) fn forge_backend_error(path: &Path) -> String {
    if path.is_dir() {
        format!(
            "FORGE_BACKEND: no {PLUGIN} found in {}; expected {PLUGIN} or <toolchain>/{PLUGIN} inside it, or a direct path to {PLUGIN}",
            path.display()
        )
    } else {
        format!("FORGE_BACKEND: {} is not a file or backend directory", path.display())
    }
}

/// Every discovered Forge plugin, in priority order: `FORGE_BACKEND` alone if
/// set (as a file or backend directory), otherwise installed plugins under
/// `$FORGE_HOME/backend/` and any plugin built next to the `forge` binary. An
/// explicit `FORGE_HOME` prefers its installed plugins over a sibling next to
/// `forge`.
pub(crate) fn find_plugins() -> Vec<PathBuf> {
    if let Some(p) = std::env::var_os("FORGE_BACKEND").map(PathBuf::from) {
        return plugins_from_backend_path(&p);
    }
    let exe_dir = std::env::current_exe().ok().and_then(|e| e.canonicalize().ok()).and_then(|e| e.parent().map(Path::to_path_buf));
    let sibling = exe_dir.as_ref().map(|d| d.join(PLUGIN)).filter(|p| p.is_file());
    let installed = installed_plugins(&store::forge_home().join("backend"));
    let mut all = Vec::with_capacity(installed.len() + usize::from(sibling.is_some()));
    if std::env::var_os("FORGE_HOME").is_some() {
        all.extend(installed);
        all.extend(sibling);
    } else {
        all.extend(sibling);
        all.extend(installed);
        if let Some(bundled) = exe_dir.as_ref().and_then(|d| d.parent()).map(|p| installed_plugins(&p.join("backend"))) {
            all.extend(bundled);
        }
    }
    let mut seen = HashSet::new();
    all.retain(|p| seen.insert(p.canonicalize().unwrap_or_else(|_| p.clone())));
    all
}

/// The best Forge plugin for `tc` from `plugins`: one whose marker and
/// `rustc_driver-<hash>` match `tc`, falling back to the primary installed
/// plugin so callers can report a clear mismatch.
pub(crate) fn select_plugin_for(plugins: &[PathBuf], tc: &Toolchain) -> Option<PathBuf> {
    let matching: Vec<&PathBuf> = plugins.iter().filter(|p| plugin_mismatch(p, tc).is_none()).collect();
    if let Some(&with_marker) = matching.iter().find(|p| Marker::read(p).is_some()) {
        return Some(with_marker.clone());
    }
    let parent_is = |p: &Path, tag: &str| p.parent().and_then(Path::file_name).and_then(OsStr::to_str) == Some(tag);
    if let Some(release) = tc.release()
        && let Some(&by_dir) = matching.iter().find(|p| parent_is(p, release))
    {
        return Some(by_dir.clone());
    }
    if let Some(pinned) = tc.pinned_name()
        && let Some(&by_dir) = matching.iter().find(|p| parent_is(p, &pinned))
    {
        return Some(by_dir.clone());
    }
    if let Some(name) = tc.name()
        && let Some(&by_dir) = matching.iter().find(|p| parent_is(p, &name))
    {
        return Some(by_dir.clone());
    }
    if let Some(&matched) = matching.first() {
        return Some(matched.clone());
    }
    plugins.first().cloned()
}

/// The best Forge plugin for `tc`: one whose marker and `rustc_driver-<hash>`
/// match `tc`, falling back to the primary installed plugin so callers can
/// report a clear mismatch.
pub(crate) fn find_plugin_for(tc: &Toolchain) -> Option<PathBuf> {
    let plugins = find_plugins();
    select_plugin_for(&plugins, tc)
}

pub(crate) fn allow_untrusted_plugin() -> bool {
    std::env::var_os("FORGE_ALLOW_UNTRUSTED_BACKEND").is_some_and(|v| !v.is_empty() && v != "0")
}

/// Where the plugin at `path` really is (every symbolic link resolved), if
/// no other local user could replace it there; otherwise why. Each
/// component of the path, and of every link target met on the way, is
/// inspected in turn: the file and every directory it is reached through
/// must belong to this user or to root, and must not be writable by others:
/// by every user (a sticky directory like `/tmp` excepted, where only an
/// entry's owner can rename it) or by a group other users can be in (only
/// root's group and this user's private group are trusted, and in a Linux
/// user namespace none). Inside a user namespace, the directories above the
/// home directory may belong to the owner unmapped files show as (see
/// `trust.rs`). Anything that cannot be inspected is untrusted. Load the
/// returned path, not `path`: no one else can change what it leads to.
#[cfg(unix)]
pub(crate) fn trusted_plugin(path: &Path) -> Result<PathBuf, String> {
    resolve_trusted(path, false, crate::trust::Writers::current())
        .map_err(|why| format!("the Forge plugin is untrusted: {why}"))
}

#[cfg(not(unix))]
pub(crate) fn trusted_plugin(path: &Path) -> Result<PathBuf, String> {
    Ok(path.to_path_buf())
}

/// Why another local user could replace the plugin at `path`, or `None`
/// (see [`trusted_plugin`]).
pub(crate) fn untrusted_plugin(path: &Path) -> Option<String> {
    trusted_plugin(path).err()
}

/// Why another local user could change what is in the directory `dir`, or
/// the resolved trusted path (the rules of [`trusted_plugin`]).
#[cfg(unix)]
pub(crate) fn trusted_dir(dir: &Path) -> Result<PathBuf, String> {
    resolve_trusted(dir, true, crate::trust::Writers::current())
}

#[cfg(not(unix))]
pub(crate) fn trusted_dir(dir: &Path) -> Result<PathBuf, String> {
    Ok(dir.to_path_buf())
}

/// Why another local user could change what is in the directory `dir`, or
/// `None` (the rules of [`trusted_plugin`]).
#[cfg(all(test, unix))]
pub(crate) fn untrusted_dir(dir: &Path) -> Option<String> {
    trusted_dir(dir).err()
}

/// [`trusted_plugin`] (`want_dir`: of a directory) by the rules of `writers`.
#[cfg(unix)]
fn resolve_trusted(path: &Path, want_dir: bool, writers: &crate::trust::Writers) -> Result<PathBuf, String> {
    use std::path::Component;
    let check = |p: &Path, md: &fs::Metadata| -> Result<(), String> {
        let mode = md.mode();
        let dir = md.is_dir();
        let sticky = dir && mode & 0o1000 != 0;
        let what = if dir { "the directory " } else { "" };
        if !writers.owner(p, md.uid()) {
            let outside = if writers.unmapped.as_ref().is_some_and(|u| u.uid == md.uid()) { " outside this user namespace" } else { "" };
            Err(format!("{what}{} belongs to another user{outside} (uid {})", p.display(), md.uid()))
        } else if mode & 0o002 != 0 && !sticky {
            Err(format!("{what}{} is writable by every user (mode {:o})", p.display(), mode & 0o7777))
        } else if mode & 0o020 != 0 && !sticky && !writers.group(md.gid()) {
            Err(format!("{what}{} is writable by group {}, which other users can be in (mode {:o})", p.display(), md.gid(), mode & 0o7777))
        } else {
            Ok(())
        }
    };
    let inspect = |p: &Path| fs::symlink_metadata(p).map_err(|e| format!("cannot inspect {}: {e}", p.display()));
    enum Part {
        Root,
        Up,
        Name(std::ffi::OsString),
    }
    // What is left to walk, next component last.
    let push = |todo: &mut Vec<Part>, p: &Path| {
        let parts: Vec<Part> = p.components().filter_map(|c| match c {
            Component::RootDir => Some(Part::Root),
            Component::ParentDir => Some(Part::Up),
            Component::Normal(name) => Some(Part::Name(name.to_os_string())),
            _ => None,
        }).collect();
        todo.extend(parts.into_iter().rev());
    };
    let abs = std::path::absolute(path).map_err(|e| format!("cannot inspect {}: {e}", path.display()))?;
    let mut todo = Vec::new();
    push(&mut todo, &abs);
    let mut resolved = PathBuf::from("/");
    let mut last = None;
    let mut links = 0;
    while let Some(part) = todo.pop() {
        match part {
            Part::Root => {
                resolved = PathBuf::from("/");
                let md = inspect(&resolved)?;
                check(&resolved, &md)?;
                last = Some(md);
            }
            // `resolved` has no links left: its parent was checked on the way.
            Part::Up => {
                resolved.pop();
                last = Some(inspect(&resolved)?);
            }
            Part::Name(name) => {
                let next = resolved.join(name);
                let md = inspect(&next)?;
                if md.file_type().is_symlink() {
                    // Even in a sticky directory, another user can create a
                    // symlink pointing anywhere; only trust links owned by
                    // this user or root.
                    if !writers.owner(&next, md.uid()) {
                        return Err(format!("symbolic link {} belongs to another user (uid {})", next.display(), md.uid()));
                    }
                    links += 1;
                    if links > 40 {
                        return Err(format!("too many symbolic links in {}", path.display()));
                    }
                    let target = fs::read_link(&next).map_err(|e| format!("cannot inspect {}: {e}", next.display()))?;
                    push(&mut todo, &target);
                    continue;
                }
                check(&next, &md)?;
                if !md.is_dir() && !todo.is_empty() {
                    return Err(format!("{} is not a directory", next.display()));
                }
                resolved = next;
                last = Some(md);
            }
        }
    }
    match last {
        Some(md) if md.is_dir() == want_dir && (want_dir || md.is_file()) => Ok(resolved),
        _ if want_dir => Err(format!("{} is not a directory", resolved.display())),
        _ => Err(format!("{} is not a regular file", resolved.display())),
    }
}

/// Digest of the backend plugin, cached by settled file metadata when possible.
fn backend_digest(plugin: &Path) -> std::io::Result<String> {
    plugin_info(plugin).map(|(_, digest)| digest)
}

pub(crate) fn version_marker(plugin: &Path) -> PathBuf {
    plugin.with_extension("rustc-version")
}

/// Where cargo looks for its configuration.
struct ConfigPlace {
    cwd: PathBuf,
    cargo_home: PathBuf,
    /// None: only `cargo_home`.
    start: Option<PathBuf>,
}

impl ConfigPlace {
    fn from_config(config_args: &ConfigArgs) -> Result<ConfigPlace, String> {
        let mut cwd = std::env::current_dir().map_err(|e| e.to_string())?;
        if let Some(dir) = &config_args.directory {
            cwd = cwd.join(dir).canonicalize().map_err(|e| format!("{}: {e}", dir.display()))?;
        }
        let cargo_home = env_var_os("CARGO_HOME").map(|p| cwd.join(p)).unwrap_or_else(|| home().join(".cargo"));
        Ok(ConfigPlace { start: Some(cwd.clone()), cwd, cargo_home })
    }

    fn of(args: &CargoArgs) -> Result<ConfigPlace, String> {
        let mut place = Self::from_config(&args.config_args)?;
        if args.subcommand.as_deref() == Some("install") {
            // Registry installs ignore local config. Path installs start at the package.
            place.start = args.project.as_ref().map(|p| place.cwd.join(p).canonicalize()).transpose().map_err(|e| e.to_string())?;
        }
        Ok(place)
    }

    /// Like [`Self::of`], using an already-resolved invocation directory `cwd`
    /// instead of reading `std::env::current_dir()`.
    fn in_dir(cwd: &Path, args: &CargoArgs) -> Result<ConfigPlace, String> {
        let cwd = cwd.to_path_buf();
        let cargo_home = env_var_os("CARGO_HOME").map(|p| cwd.join(p)).unwrap_or_else(|| home().join(".cargo"));
        let start = if args.subcommand.as_deref() == Some("install") {
            args.project.as_ref().map(|p| cwd.join(p).canonicalize()).transpose().map_err(|e| e.to_string())?
        } else {
            Some(cwd.clone())
        };
        Ok(ConfigPlace { start, cwd, cargo_home })
    }

    /// The directories that can have a configuration file, nearest first.
    fn dirs(&self) -> impl Iterator<Item = PathBuf> {
        self.start.iter().flat_map(|p| p.ancestors().map(|d| d.join(".cargo"))).chain(std::iter::once(self.cargo_home.clone()))
    }
}

/// As in cargo, `config` hides `config.toml`.
pub(crate) fn config_file(dir: &Path) -> PathBuf {
    let legacy = dir.join("config");
    if legacy.exists() { legacy } else { dir.join("config.toml") }
}

/// What `forge setup` writes next to the plugin: `rustc -vV` of the rustc it
/// was built for (the commit is in there), and rustup's name for that
/// toolchain as a last line, `toolchain: nightly-2026-11-13`. Older markers,
/// and those of a toolchain that is not rustup's, have no such line.
#[derive(Debug, PartialEq, Eq)]
pub(crate) struct Marker {
    pub(crate) version: String,
    pub(crate) toolchain: Option<String>,
}

impl Marker {
    pub(crate) fn read(plugin: &Path) -> Option<Marker> {
        fs::read_to_string(version_marker(plugin)).ok().map(|text| Marker::parse(&text))
    }

    fn parse(text: &str) -> Marker {
        let name = |l: &str| l.strip_prefix("toolchain:").map(|n| n.trim().to_owned());
        Marker {
            version: text.lines().filter(|l| name(l).is_none()).flat_map(|l| [l, "\n"]).collect(),
            toolchain: text.lines().find_map(name).filter(|n| !n.is_empty()),
        }
    }

    fn to_text(&self) -> String {
        let mut text = format!("{}\n", self.version.trim_end());
        if let Some(name) = &self.toolchain {
            text += &format!("toolchain: {name}\n");
        }
        text
    }

    pub(crate) fn built_for(&self, tc: &Toolchain) -> bool {
        self.version.trim_end().lines().eq(tc.version.trim_end().lines())
    }

    /// Built for a rustc of another machine, which no rustc here loads (an
    /// x64 plugin left behind after moving to an Arm64 toolchain). Markers
    /// without a host line say nothing.
    pub(crate) fn foreign(&self) -> bool {
        self.version.lines().find_map(|l| l.strip_prefix("host: ")).is_some_and(|h| h.trim() != HOST_TARGET)
    }
}

/// Cargo resolves config from its invocation directory, regardless of --manifest-path.
/// Read simple target settings in-process. Cargo handles merged arrays, includes
/// and --config overrides, which can themselves be paths or TOML expressions.
fn effective_targets(args: &CargoArgs, tc: &Toolchain) -> Result<Vec<String>, String> {
    if !args.targets.is_empty() {
        return Ok(args.targets.clone());
    }
    let place = ConfigPlace::of(args)?;
    let query = || query_targets(tc, &args.config_args, &place);
    if !args.config_args.overrides.is_empty() {
        return query();
    }

    let env_target = env_var_os("CARGO_BUILD_TARGET");
    match read_targets(place.dirs(), env_target.as_deref())? {
        Some(targets) => Ok(targets),
        None => query(),
    }
}

/// The targets of a build ([`effective_targets`]); none when cargo builds
/// for the host, or when they could not be told.
pub(crate) fn build_targets(args: &CargoArgs, tc: &Toolchain) -> Vec<String> {
    effective_targets(args, tc).unwrap_or_else(|_| args.targets.clone())
}

/// Resolve the program before switching to the test package's directory.
fn resolve_runner(mut words: Vec<String>, root: &Path) -> Vec<String> {
    if let Some(program) = words.first_mut() {
        let path = Path::new(program.as_str());
        if path.is_relative() && (program.contains('/') || program.contains('\\')) {
            *program = root.join(path).to_string_lossy().into_owned();
        }
    }
    words
}

/// Evaluates what is inside a `cfg(...)` (`unix`, `target_os = "linux"`,
/// `all(...)`, `any(...)`, `not(...)`) against `rustc --print cfg` lines.
/// None: not an expression.
pub(crate) fn cfg_matches(expression: &str, cfgs: &[String]) -> Option<bool> {
    fn eval(text: &mut &str, cfgs: &[String]) -> Option<bool> {
        *text = text.trim_start();
        let end = text.find(|c: char| !(c.is_alphanumeric() || c == '_')).unwrap_or(text.len());
        let (name, rest) = text.split_at(end);
        if name.is_empty() {
            return None;
        }
        *text = rest.trim_start();
        if let Some(rest) = text.strip_prefix('(') {
            *text = rest;
            let mut values = Vec::new();
            loop {
                *text = text.trim_start();
                if let Some(rest) = text.strip_prefix(')') {
                    *text = rest;
                    break;
                }
                values.push(eval(text, cfgs)?);
                *text = text.trim_start();
                match text.strip_prefix(',') {
                    Some(rest) => *text = rest,
                    None if text.starts_with(')') => {}
                    None => return None,
                }
            }
            return match name {
                "all" => Some(values.iter().all(|v| *v)),
                "any" => Some(values.iter().any(|v| *v)),
                "not" if values.len() == 1 => Some(!values[0]),
                _ => None,
            };
        }
        if let Some(rest) = text.strip_prefix('=') {
            let (value, rest) = rest.trim_start().strip_prefix('"')?.split_once('"')?;
            *text = rest;
            return Some(cfgs.iter().any(|cfg| cfg.strip_prefix(name).and_then(|c| c.strip_prefix("=\"")).and_then(|c| c.strip_suffix('"')) == Some(value)));
        }
        Some(cfgs.iter().any(|cfg| cfg == name))
    }
    let mut text = expression;
    let value = eval(&mut text, cfgs)?;
    text.trim().is_empty().then_some(value)
}

/// The runner among cargo's `target` tables for `triple`: the one of
/// `[target.<triple>]`, or of a `[target.'cfg(...)']` that `cfgs` (asked
/// for only when needed) matches.
fn runner_in(doc: &toml_edit::Document<impl AsRef<str>>, cwd: &Path, triple: &str, cfgs: impl FnOnce() -> Vec<String>) -> Option<Vec<String>> {
    let tables = doc.get("target")?.as_table()?;
    let runner = |table: &toml_edit::Item| {
        let value = table.get("runner")?.as_value()?;
        let (words, program) = if let Some(line) = value.as_str() {
            (line.split_whitespace().map(str::to_owned).collect::<Vec<_>>(), value)
        } else {
            let array = value.as_array()?;
            (array.iter().map(|w| w.as_str().map(str::to_owned)).collect::<Option<_>>()?, array.get(0)?)
        };
        if words.is_empty() {
            return None;
        }
        // Cargo prints the defining file after the value (after each word for an array).
        // Inline --config uses the invocation directory.
        let line = doc.raw().get(program.span()?.end..)?.lines().next().unwrap_or("");
        let file = line.split_once('#').map(|(_, origin)| Path::new(origin.trim_start()));
        let root = file.filter(|p| p.is_absolute()).and_then(Path::parent).and_then(Path::parent).unwrap_or(cwd);
        Some(resolve_runner(words, root))
    };
    if let Some(words) = tables.get(triple).and_then(runner) {
        return Some(words);
    }
    let mut conditional = tables.iter().filter_map(|(key, table)| Some((key.strip_prefix("cfg(")?.strip_suffix(')')?, runner(table)?))).peekable();
    conditional.peek()?;
    let cfgs = cfgs();
    conditional.find(|(expression, _)| cfg_matches(expression, &cfgs) == Some(true)).map(|(_, words)| words)
}

/// What cargo runs the binaries of `triple` with, if anything: the
/// program and first arguments of `CARGO_TARGET_<TRIPLE>_RUNNER`, or of
/// `target.<triple>.runner` / `target.'cfg(...)'.runner` in cargo's
/// configuration (`--config` included: cargo itself is asked).
pub(crate) fn target_runner(args: &CargoArgs, tc: Option<&Toolchain>, triple: &str) -> Result<Option<Vec<String>>, String> {
    if triple.is_empty() {
        return Ok(None);
    }
    let variable = format!("CARGO_TARGET_{}_RUNNER", triple.to_uppercase().replace(['-', '.'], "_"));
    if let Ok(line) = std::env::var(&variable) {
        let words: Vec<String> = line.split_whitespace().map(str::to_owned).collect();
        if !words.is_empty() {
            return Ok(Some(resolve_runner(words, &ConfigPlace::of(args)?.cwd)));
        }
    }
    // Most builds have no runner: cargo is only asked when a file may name one.
    let plain = args.config_args.overrides.is_empty() && args.config_args.directory.is_none();
    if plain && !cargo_config_mentions(&["runner", "include"]) {
        return Ok(None);
    }
    let Some(tc) = tc else { return Err("no toolchain to ask".into()) };
    let place = ConfigPlace::of(args)?;
    let Some(text) = config_output(tc, &args.config_args, &place, "target", "--show-origin")? else { return Ok(None) };
    let doc = toml_edit::Document::parse(text).map_err(|e| format!("reading Cargo target configuration: {e}"))?;
    Ok(runner_in(&doc, &place.cwd, triple, || {
        let mut cmd = Command::new(&tc.rustc);
        cmd.args(["--print", "cfg", "--target", triple]);
        if place.cwd.is_dir() {
            cmd.current_dir(&place.cwd);
        }
        let out = crate::child::output(&mut cmd).ok().filter(|o| o.status.success());
        out.map(|o| String::from_utf8_lossy(&o.stdout).lines().map(str::to_owned).collect()).unwrap_or_default()
    }))
}

/// The `CARGO_PKG_*` variables cargo sets when it runs a package's tests
/// and binaries, by manifest path, for the workspace containing `manifest`.
/// Fields a manifest leaves out are empty, as with cargo.
pub(crate) fn package_env(args: &CargoArgs, tc: &Toolchain, manifest: &Path) -> HashMap<PathBuf, Vec<(String, String)>> {
    let mut query = Command::new(&tc.cargo);
    if let Some(dir) = &args.config_args.directory {
        query.current_dir(dir);
    }
    for flag in &args.config_args.unstable {
        query.arg("-Z").arg(flag);
    }
    query.env("RUSTC", &tc.rustc).args(["metadata", "--format-version=1", "--no-deps", "--offline", "--manifest-path"]).arg(manifest);
    for value in &args.config_args.overrides {
        query.arg("--config").arg(value);
    }
    let Some(metadata) = crate::child::output(&mut query).ok().filter(|o| o.status.success()).and_then(|o| serde_json::from_slice::<serde_json::Value>(&o.stdout).ok()) else {
        return HashMap::new();
    };
    package_env_of(&metadata)
}

fn package_env_of(metadata: &serde_json::Value) -> HashMap<PathBuf, Vec<(String, String)>> {
    let text = |v: &serde_json::Value| v.as_str().unwrap_or("").to_string();
    metadata["packages"].as_array().into_iter().flatten().filter_map(|p| {
        let authors = p["authors"].as_array().into_iter().flatten().filter_map(|a| a.as_str()).collect::<Vec<_>>().join(":");
        let vars = vec![
            ("CARGO_PKG_AUTHORS".to_string(), authors),
            ("CARGO_PKG_DESCRIPTION".to_string(), text(&p["description"])),
            ("CARGO_PKG_HOMEPAGE".to_string(), text(&p["homepage"])),
            ("CARGO_PKG_REPOSITORY".to_string(), text(&p["repository"])),
            ("CARGO_PKG_LICENSE".to_string(), text(&p["license"])),
            ("CARGO_PKG_LICENSE_FILE".to_string(), text(&p["license_file"])),
            ("CARGO_PKG_RUST_VERSION".to_string(), text(&p["rust_version"])),
            ("CARGO_PKG_README".to_string(), text(&p["readme"])),
        ];
        Some((PathBuf::from(p["manifest_path"].as_str()?), vars))
    }).collect()
}

/// Cargo's `[env]`, which it also sets for the programs it runs (tests
/// included): `(name, value, force)`. Without `force`, a variable that is
/// already set keeps its value. A `relative` value is a path read from the
/// directory that holds the nearest `.cargo/config.toml`.
pub(crate) fn config_env(args: &CargoArgs, tc: Option<&Toolchain>) -> Result<Vec<(String, String, bool)>, String> {
    // Most builds have none: cargo is only asked when a file may set one.
    let plain = args.config_args.overrides.is_empty() && args.config_args.directory.is_none();
    if plain && !cargo_config_mentions(&["env", "include"]) {
        return Ok(Vec::new());
    }
    let Some(tc) = tc else { return Err("no toolchain to ask".into()) };
    let place = ConfigPlace::of(args)?;
    let Some(Json::Obj(vars)) = query_config(tc, &args.config_args, &place, "env")? else { return Ok(Vec::new()) };
    let root = place.start.as_deref().and_then(|start| start.ancestors().find(|dir| config_file(&dir.join(".cargo")).is_file()));
    Ok(env_entries(&vars, root))
}

/// The entries of an `[env]` table: `NAME = "value"` or `NAME = { value,
/// force, relative }`.
fn env_entries(vars: &[(String, Json)], root: Option<&Path>) -> Vec<(String, String, bool)> {
    vars.iter()
        .filter_map(|(name, entry)| {
            let (value, force, relative) = match entry {
                Json::Str(value) => (value.clone(), false, false),
                Json::Obj(fields) => {
                    let field = |key: &str| fields.iter().find(|(k, _)| k == key).map(|(_, v)| v);
                    let Some(Json::Str(value)) = field("value") else { return None };
                    (value.clone(), matches!(field("force"), Some(Json::Bool(true))), matches!(field("relative"), Some(Json::Bool(true))))
                }
                _ => return None,
            };
            let value = match root {
                Some(root) if relative => root.join(&value).to_string_lossy().into_owned(),
                _ => value,
            };
            Some((name.clone(), value, force))
        })
        .collect()
}

/// `None` leaves resolution to Cargo. A list may have more entries in a
/// lower-priority config, so finish walking the hierarchy before using it.
fn read_targets(dirs: impl Iterator<Item = PathBuf>, env_target: Option<&OsStr>) -> Result<Option<Vec<String>>, String> {
    let mut array_targets = None;
    for dir in dirs {
        let path = config_file(&dir);
        let data = match fs::read_to_string(&path) {
            Ok(data) => data,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => continue,
            Err(_) if array_targets.is_some() => return Ok(None),
            Err(e) => return Err(format!("{}: {e}", path.display())),
        };
        let doc = match toml_edit::Document::parse(data) {
            Ok(doc) => doc,
            Err(_) if array_targets.is_some() => return Ok(None),
            Err(e) => return Err(format!("{}: {e}", path.display())),
        };
        let target = doc.get("build").and_then(|b| b.get("target"));
        if array_targets.is_none() && let Some(target) = target.and_then(|t| t.as_str()) {
            return Ok(Some(vec![env_target.and_then(OsStr::to_str).unwrap_or(target).to_owned()]));
        }
        if doc.contains_key("include") {
            return Ok(None);
        }
        if let Some(target) = target {
            if array_targets.is_some() || env_target.is_some() {
                return Ok(None);
            }
            let Some(array) = target.as_array() else { return Ok(None) };
            let Some(values) = array.iter().map(|v| v.as_str().map(str::to_owned)).collect::<Option<Vec<_>>>() else { return Ok(None) };
            array_targets = Some(values);
        }
    }
    let targets = array_targets.unwrap_or_else(|| env_target.and_then(OsStr::to_str).into_iter().map(str::to_owned).collect());
    Ok(Some(targets))
}

/// The value cargo itself gives `key`.
fn query_config(tc: &Toolchain, opts: &ConfigArgs, place: &ConfigPlace, key: &str) -> Result<Option<Json>, String> {
    config_output(tc, opts, place, key, "--format=json-value")?.map(|text| Json::parse(&text).ok_or_else(|| format!("expected JSON for Cargo {key}"))).transpose()
}

fn config_output(tc: &Toolchain, opts: &ConfigArgs, place: &ConfigPlace, key: &str, format: &str) -> Result<Option<String>, String> {
    let ConfigPlace { cwd, cargo_home, start } = place;
    let start = start.as_deref();
    let mut query = Command::new(&tc.cargo);
    apply_test_env_to_command(&mut query);
    query.current_dir(start.unwrap_or(Path::new("/"))).env("CARGO_HOME", cargo_home);
    if !tc.nightly() || crate::wrapper::rustc_bootstrap_disabled() {
        query.env("RUSTC_BOOTSTRAP", "1");
    }
    for flag in &opts.unstable {
        query.arg("-Z").arg(flag);
    }
    for value in &opts.overrides {
        // Cargo resolves --config paths relative to the invocation directory,
        // even when an install discovers config from a different directory.
        query.arg("--config");
        let path = cwd.join(value);
        if start != Some(cwd) && path.is_file() {
            query.arg(path);
        } else {
            query.arg(value);
        }
    }
    query.args(["-Zunstable-options", "config", "get", key, format, "--color=never"]);
    let output = crate::child::output(&mut query).map_err(|e| format!("querying Cargo {key}: {e}"))?;
    if !output.status.success() {
        let err = String::from_utf8_lossy(&output.stderr);
        if err.lines().any(|l| l == format!("error: config value `{key}` is not set")) {
            return Ok(None);
        }
        return Err(format!("querying Cargo {key}: {}", err.trim()));
    }
    Ok(Some(String::from_utf8_lossy(&output.stdout).into_owned()))
}

fn query_targets(tc: &Toolchain, opts: &ConfigArgs, place: &ConfigPlace) -> Result<Vec<String>, String> {
    match query_config(tc, opts, place, "build.target")? {
        None => Ok(Vec::new()),
        Some(Json::Str(target)) => Ok(vec![target]),
        Some(Json::Arr(targets)) => targets.into_iter().map(|t| match t {
            Json::Str(target) => Ok(target),
            _ => Err("expected a string in Cargo build.target".into()),
        }).collect(),
        _ => Err("expected a string or array in Cargo build.target".into()),
    }
}

/// Why a build is LLVM's.
#[derive(Debug, PartialEq, Eq)]
enum Llvm {
    /// Nothing to generate.
    NoCode,
    /// The user asked for it, or the target is not one of Forge's.
    Expected(String),
    /// The plugin is missing or not this rustc's: `forge doctor`.
    Broken(String),
}

impl From<String> for Llvm {
    fn from(why: String) -> Llvm {
        Llvm::Expected(why)
    }
}

/// Why a rustc whose host is `host` cannot load the plugin this `forge`
/// goes with: the plugin is built for the machine `forge` runs on.
pub(crate) fn host_mismatch(host: &str) -> Option<String> {
    if !crate::wrapper::host_supported(HOST_TARGET) {
        return Some(format!("the Forge plugin does not run on {HOST_TARGET} hosts"));
    }
    (host != HOST_TARGET).then(|| format!("the Forge plugin requires a {HOST_TARGET} host (host is {host})"))
}

/// The backend and effective target list for this build, or why LLVM is used.
///
/// A check (`check`, `clippy`, `doc`, `fix`) generates no target code, but
/// compiles host code: build scripts, proc-macros and their libraries.
/// Cargo keeps one copy of those units for every command of a profile, so
/// they are compiled as `build` compiles them, with the same settings: a
/// check that gave them to LLVM would have cargo compile them again, and
/// everything that depends on them, each time the user goes from one
/// command to the other. Where `build` would use LLVM, so does the check,
/// and says nothing of it.
fn choose_backend(args: &CargoArgs, kind: Kind, tc: &Toolchain) -> Result<(PathBuf, Vec<String>), Llvm> {
    if args.llvm {
        return Err(Llvm::Expected("--llvm".into()));
    }
    match kind {
        Kind::Codegen | Kind::Tests => forge_backend(args, tc),
        Kind::Check if is_frontend_check(args.subcommand.as_deref()) => forge_backend(args, tc).map_err(|_| Llvm::NoCode),
        _ => Err(Llvm::NoCode),
    }
}

/// The Forge backend for a build that generates code, or why it cannot be
/// used.
fn forge_backend(args: &CargoArgs, tc: &Toolchain) -> Result<(PathBuf, Vec<String>), Llvm> {
    if crate::wrapper::rustc_bootstrap_disabled() {
        return Err(Llvm::Expected("RUSTC_BOOTSTRAP=-1 disables -Zcodegen-backend".into()));
    }
    let toolchain = |why: String| if tc.source.chosen() { Llvm::Expected(why) } else { Llvm::Broken(why) };
    if let Some(why) = host_mismatch(tc.host()) {
        return Err(toolchain(why));
    }
    let mut targets = effective_targets(args, tc)?;
    for t in &mut targets {
        if t == "host-tuple" {
            *t = tc.host().to_owned();
        }
    }
    if let Some(t) = targets.iter().map(String::as_str).chain(targets.is_empty().then_some(tc.host()))
        .find(|t| crate::wrapper::is_experimental_windows(t))
        && !crate::wrapper::supported_target(t)
    {
        return Err(Llvm::Expected(crate::wrapper::WINDOWS_OPT_IN.into()));
    }
    if let Some(t) = targets.iter().find(|t| !crate::wrapper::supported_target(t)) {
        return Err(Llvm::Expected(format!("the Forge backend only targets {} (not {t})", FORGE_TARGETS.join(", "))));
    }
    let plugin = find_plugin_for(tc).ok_or_else(|| Llvm::Broken(missing_plugin_reason()))?;
    // rustc runs the plugin's code: one that another user could have
    // replaced is not loaded unless the user says so. rustc gets the path
    // that was checked, with no link left in it that could be swapped.
    let checked = match trusted_plugin(&plugin) {
        Ok(checked) => checked,
        Err(why) => {
            if !allow_untrusted_plugin() {
                return Err(Llvm::Broken(format!("{why}: not loading it (set FORGE_ALLOW_UNTRUSTED_BACKEND=1 to load it anyway)")));
            }
            eprintln!("forge: warning: {why}; loading it because FORGE_ALLOW_UNTRUSTED_BACKEND is set");
            plugin.clone()
        }
    };
    // The plugin links against rustc's internals: it only loads into the
    // exact rustc it was built for.
    if let Some(why) = plugin_mismatch(&plugin, tc) {
        return Err(Llvm::Broken(why));
    }
    Ok((checked, targets))
}

/// `FORGE_BUILD_STD=1`: the cargo arguments that also build the standard
/// library (`-Zbuild-std`) with the profile of the build, so that Forge
/// compiles it too. The store shares it like any dependency: one build per
/// toolchain, target and set of flags, whatever the project.
///
/// Opt-in: measured on synbench and realworld, a Forge-built std makes the
/// binary larger and slower than the toolchain's LLVM-built one today.
fn build_std_args(parsed: &CargoArgs, tc: &Toolchain, targets: &[String], wasm_unwind: bool) -> Result<Vec<String>, String> {
    if !tc.nightly() {
        return Err("requires a nightly toolchain".into());
    }
    if !matches!(parsed.subcommand.as_deref(), Some("build" | "b" | "run" | "r")) {
        return Err("only for `build` and `run`".into());
    }
    if parsed.cargo.iter().any(|a| a.starts_with("-Zbuild-std") || a == "build-std") {
        return Ok(parsed.cargo.clone());
    }
    let sysroot = tc.rustc.parent().and_then(Path::parent).unwrap_or(Path::new(""));
    if !sysroot.join("lib/rustlib/src/rust/library/std/Cargo.toml").exists() {
        return Err("the toolchain has no `rust-src` component (`rustup component add rust-src`)".into());
    }
    // WebAssembly aborts unless the build unwinds with exception handling
    // (`wasm_unwind`): `panic_unwind` does not build there otherwise, and
    // cargo builds what the program needs from `std,panic_abort`. One
    // `-Zbuild-std` list serves every target of the build, so wasm32 next
    // to a native target (which needs `panic_unwind`) has none that fits.
    let all = || targets.iter().map(String::as_str).chain(targets.is_empty().then_some(tc.host()));
    let wasm = all().filter(|t| t.starts_with("wasm32")).count();
    if wasm != 0 && wasm != all().count() {
        return Err("wasm32 and native targets in one build (build them separately)".into());
    }
    let crates = if wasm != 0 && !wasm_unwind { "std,panic_abort" } else { "std,panic_unwind,panic_abort" };
    let mut extra = vec![format!("-Zbuild-std={crates}")];
    if targets.is_empty() {
        // `-Zbuild-std` needs an explicit target: the binary goes to
        // `target/<triple>/<profile>` instead of `target/<profile>`.
        extra.push(format!("--target={}", tc.host()));
    }
    // After the subcommand, before the program's own arguments.
    let mut args = parsed.cargo.clone();
    let end = args.iter().position(|a| a == "--").unwrap_or(args.len());
    args.splice(end..end, extra);
    Ok(args)
}

fn missing_plugin_reason_with(forge_backend: Option<&Path>, forge_home_set: bool) -> String {
    if let Some(p) = forge_backend {
        if p.is_dir() {
            return forge_backend_error(p);
        }
        return "the Forge plugin is missing".into();
    }
    if forge_home_set {
        "the Forge plugin is missing under FORGE_HOME (use FORGE_STORE to move only the build store)".into()
    } else {
        "the Forge plugin is missing".into()
    }
}

fn missing_plugin_reason() -> String {
    let backend = std::env::var_os("FORGE_BACKEND").map(PathBuf::from);
    missing_plugin_reason_with(
        backend.as_deref(),
        std::env::var_os("FORGE_HOME").is_some_and(|v| !v.is_empty()),
    )
}

/// The line that says a whole build is LLVM's because the installation is
/// broken.
fn broken_warning(why: &str) -> String {
    format!("forge: warning: {why}: compiling everything with LLVM (`forge doctor` says what is wrong, `forge setup` installs the plugin again)")
}

/// `__FORGE_THREADS` (or `__FORGE_LLVM_THREADS`) for this build: none,
/// rustc's default. `threads` is the mode's number, or `FORGE_THREADS`'s when
/// that is set (`asked`). A build LLVM got by accident does not pay for the
/// parallel frontend too.
fn frontend_threads(threads: usize, asked: bool, broken: bool) -> Option<usize> {
    if broken && !asked { Some(1) } else { (threads > 1).then_some(threads) }
}

/// Explicit frontend thread configuration parsed from `RUSTFLAGS`,
/// `CARGO_ENCODED_RUSTFLAGS`, Cargo config `rustflags`, `profile-rustflags`,
/// or `forge rustc -- ...`. Used only for accurate `FORGE_VERBOSE` reporting:
/// `wrapper::frontend_threads_arg` already leaves units that carry their own
/// `--jobs-frontend` or `-Zthreads` untouched without broadcasting them into
/// build-wide `__FORGE_THREADS` (which would alter store keys of host/dep units).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ExplicitFrontendThreads {
    /// Explicit positive thread count (e.g. `--jobs-frontend=16`, `-Zthreads=1`).
    Count(usize),
    /// Non-numeric or zero value (e.g. `-Zthreads=0`, meaning rustc's own default):
    /// leave `-Zthreads` unset so Forge neither caps nor conflicts with rustc.
    Passthrough,
}

fn parse_explicit_thread_value(val: &str) -> ExplicitFrontendThreads {
    match val.trim().parse::<usize>() {
        Ok(n) if n > 0 => ExplicitFrontendThreads::Count(n),
        _ => ExplicitFrontendThreads::Passthrough,
    }
}

/// Extracts the last explicit `--jobs-frontend` or `-Zthreads` setting from
/// rustc flag tokens.
fn rustflags_frontend_threads<'a>(tokens: impl IntoIterator<Item = &'a str>) -> Option<ExplicitFrontendThreads> {
    let mut found = None;
    let mut iter = tokens.into_iter();
    while let Some(arg) = iter.next() {
        if arg == "--jobs-frontend" {
            found = Some(iter.next().map_or(ExplicitFrontendThreads::Passthrough, parse_explicit_thread_value));
        } else if let Some(val) = arg.strip_prefix("--jobs-frontend=") {
            found = Some(parse_explicit_thread_value(val));
        } else if arg == "-Z" {
            if let Some(next) = iter.next() {
                if let Some(val) = next.strip_prefix("threads=") {
                    found = Some(parse_explicit_thread_value(val));
                } else if next == "threads" {
                    found = Some(ExplicitFrontendThreads::Passthrough);
                }
            }
        } else if let Some(rest) = arg.strip_prefix("-Z") {
            if let Some(val) = rest.strip_prefix("threads=") {
                found = Some(parse_explicit_thread_value(val));
            } else if rest == "threads" {
                found = Some(ExplicitFrontendThreads::Passthrough);
            }
        }
    }
    found
}

/// Reads Cargo config files applicable to `cwd` (`$CARGO_HOME`, ancestors, `cwd`)
/// in lowest-to-highest precedence order. Matches Cargo's `config` > `config.toml` rule.
fn read_cargo_config_texts(cwd: &Path, cargo_home: &Path) -> Vec<(PathBuf, String)> {
    let mut dirs: Vec<PathBuf> = cwd.ancestors().map(|d| d.join(".cargo")).collect();
    dirs.push(cargo_home.to_path_buf());
    dirs.reverse();
    let mut out = Vec::new();
    for dir in dirs {
        for name in ["config", "config.toml"] {
            let path = dir.join(name);
            if let Ok(text) = fs::read_to_string(&path) {
                out.push((path, text));
                break;
            }
        }
    }
    out
}

fn get_config_texts<'a>(cache: &'a mut Option<Vec<(PathBuf, String)>>, cwd: &Path) -> &'a [(PathBuf, String)] {
    cache.get_or_insert_with(|| {
        let cargo_home = std::env::var_os("CARGO_HOME").map(|p| cwd.join(p)).unwrap_or_else(|| home().join(".cargo"));
        read_cargo_config_texts(cwd, &cargo_home)
    })
}

/// Returns whether `time.log` must be created for this build.
/// Avoids creating/opening/reading/deleting `time.log` on normal builds where
/// `FORGE_TIME` is unset in the environment and not mentioned in Cargo config.
fn time_log_needed(env_enabled: bool, overrides: &[String], config_texts: &[(PathBuf, String)]) -> bool {
    env_enabled
        || overrides
            .iter()
            .any(|o| !o.contains('=') || o.contains(forge::ir::time::ENV) || o.contains("include"))
        || config_texts
            .iter()
            .any(|(_, text)| text.contains(forge::ir::time::ENV) || text.contains("include"))
}

fn target_cfg_atom_matches(atom: &str, target: &str) -> bool {
    let atom = atom.trim();
    if atom == "windows" {
        return target.contains("-windows-");
    }
    if atom == "unix" {
        return !target.contains("-windows-") && !target.starts_with("wasm");
    }
    let Some((key, raw_val)) = atom.split_once('=') else {
        return false;
    };
    let key = key.trim();
    let val = raw_val.trim().trim_matches('"');
    match key {
        "target_os" => match val {
            "windows" => target.contains("-windows-"),
            "macos" => target.contains("-apple-darwin"),
            "ios" => target.contains("-apple-ios"),
            "linux" => target.contains("-linux-"),
            "android" => target.contains("-android"),
            "freebsd" => target.contains("-freebsd"),
            "wasi" => target.contains("-wasi"),
            "none" => target.ends_with("-none") || target.contains("-none-"),
            other => target.contains(&format!("-{other}")),
        },
        "target_arch" => target.starts_with(&format!("{val}-")),
        "target_env" => !val.is_empty() && (target.ends_with(&format!("-{val}")) || target.contains(&format!("-{val}-"))),
        "target_vendor" => target.contains(&format!("-{val}-")),
        _ => false,
    }
}

fn target_cfg_expr_matches(expr: &str, target: &str) -> bool {
    let expr = expr.trim();
    if let Some(inner) = expr.strip_prefix("all(").and_then(|s| s.strip_suffix(')')) {
        let inner = inner.trim();
        return inner.is_empty() || split_cfg_args(inner).all(|part| target_cfg_expr_matches(part, target));
    }
    if let Some(inner) = expr.strip_prefix("any(").and_then(|s| s.strip_suffix(')')) {
        return split_cfg_args(inner).any(|part| target_cfg_expr_matches(part, target));
    }
    if let Some(inner) = expr.strip_prefix("not(").and_then(|s| s.strip_suffix(')')) {
        return !target_cfg_expr_matches(inner, target);
    }
    target_cfg_atom_matches(expr, target)
}

fn split_cfg_args(s: &str) -> impl Iterator<Item = &str> {
    let mut parts = Vec::new();
    let mut depth = 0usize;
    let mut in_str = false;
    let mut start = 0usize;
    for (idx, b) in s.bytes().enumerate() {
        match b {
            b'"' => in_str = !in_str,
            b'(' if !in_str => depth += 1,
            b')' if !in_str => depth = depth.saturating_sub(1),
            b',' if !in_str && depth == 0 => {
                parts.push(s[start..idx].trim());
                start = idx + 1;
            }
            _ => {}
        }
    }
    let tail = s[start..].trim();
    if !tail.is_empty() {
        parts.push(tail);
    }
    parts.into_iter()
}

fn target_table_key_matches(key: &str, target: &str) -> bool {
    if key == target {
        return true;
    }
    key.strip_prefix("cfg(")
        .and_then(|s| s.strip_suffix(')'))
        .is_some_and(|expr| target_cfg_expr_matches(expr, target))
}

fn collect_config_docs_with_includes(
    path: &Path,
    text: &str,
    depth: usize,
    out: &mut Vec<toml_edit::Document<String>>,
) {
    let Ok(doc) = toml_edit::Document::parse(text.to_owned()) else {
        return;
    };
    if depth < 4
        && let Some(parent) = path.parent()
        && let Some(inc) = doc.get("include")
    {
        let mut inc_paths: Vec<String> = Vec::new();
        if let Some(s) = inc.as_str() {
            inc_paths.push(s.to_owned());
        } else if let Some(arr) = inc.as_array() {
            for elem in arr.iter() {
                if let Some(s) = elem.as_str() {
                    inc_paths.push(s.to_owned());
                } else if let Some(tbl) = elem.as_inline_table()
                    && let Some(s) = tbl.get("path").and_then(|v| v.as_str())
                {
                    inc_paths.push(s.to_owned());
                }
            }
        }
        for rel in inc_paths {
            let inc_path = parent.join(rel);
            if let Ok(inc_text) = fs::read_to_string(&inc_path) {
                collect_config_docs_with_includes(&inc_path, &inc_text, depth + 1, out);
            }
        }
    }
    out.push(doc);
}

fn config_docs_for_thread_scan(
    cwd: &Path,
    overrides: &[String],
    config_texts: &[(PathBuf, String)],
) -> Vec<toml_edit::Document<String>> {
    let mentions_hint = |s: &str| s.contains("jobs-frontend") || s.contains("threads") || s.contains("include");
    let maybe_relevant = config_texts.iter().any(|(_, text)| mentions_hint(text))
        || overrides.iter().any(|o| !o.contains('=') || mentions_hint(o));
    if !maybe_relevant {
        return Vec::new();
    }
    let mut docs = Vec::new();
    for (path, text) in config_texts {
        if mentions_hint(text) {
            collect_config_docs_with_includes(path, text, 0, &mut docs);
        }
    }
    for spec in overrides {
        let path = cwd.join(spec);
        if !spec.contains('=') && path.is_file() {
            if let Ok(text) = fs::read_to_string(&path)
                && mentions_hint(&text)
            {
                collect_config_docs_with_includes(&path, &text, 0, &mut docs);
            }
        } else if mentions_hint(spec)
            && let Ok(doc) = toml_edit::Document::parse(spec.clone())
        {
            docs.push(doc);
        }
    }
    docs
}

fn profile_rustflags_from_docs(docs: &[toml_edit::Document<String>], profile_name: &str) -> Option<ExplicitFrontendThreads> {
    let mut found = None;
    for doc in docs {
        let Some(profiles) = doc.get("profile") else { continue };
        let mut name = profile_name;
        let mut chain = Vec::new();
        for _ in 0..8 {
            let Some(tbl) = profiles.get(name) else { break };
            if let Some(flags) = tbl.get("rustflags").and_then(toml_rustflags) {
                chain.push(flags);
            }
            let Some(parent) = tbl.get("inherits").and_then(|v| v.as_str()) else { break };
            name = parent;
        }
        // Apply inherited profile first, then child profile so child wins.
        for flags in chain.into_iter().rev() {
            if let Some(explicit) = rustflags_frontend_threads(flags.iter().map(String::as_str)) {
                found = Some(explicit);
            }
        }
    }
    found
}

/// Detects an explicit user `--jobs-frontend` or `-Zthreads` across Cargo's
/// rustflags sources (`CARGO_ENCODED_RUSTFLAGS`, `RUSTFLAGS`,
/// `CARGO_TARGET_<TRIPLE>_RUSTFLAGS`, `CARGO_BUILD_RUSTFLAGS`,
/// `CARGO_PROFILE_<PROFILE>_RUSTFLAGS`, Cargo config `build`/`target`/`profile`
/// rustflags, `Cargo.toml` `[profile.<p>].rustflags`, `--config`, and
/// `forge rustc -- ...`).
#[allow(clippy::too_many_arguments)]
fn explicit_rustflags_frontend_threads_with(
    cwd: &Path,
    subcommand: Option<&str>,
    cargo_args: &[String],
    overrides: &[String],
    config_texts: &[(PathBuf, String)],
    profile_name: &str,
    manifest_profile_rustflags: Option<&[String]>,
    targets: &[String],
    host: &str,
    env: impl Fn(&str) -> Option<String>,
) -> Option<ExplicitFrontendThreads> {
    let docs = config_docs_for_thread_scan(cwd, overrides, config_texts);

    // 1. Base rustflags (Cargo precedence: CARGO_ENCODED_RUSTFLAGS > RUSTFLAGS > target > build).
    let mut result = if let Some(val) = env("CARGO_ENCODED_RUSTFLAGS") {
        rustflags_frontend_threads(val.split('\x1f'))
    } else if let Some(val) = env("RUSTFLAGS") {
        rustflags_frontend_threads(val.split_whitespace())
    } else {
        let active_targets: Vec<&str> = if targets.is_empty() {
            vec![host]
        } else {
            targets.iter().map(String::as_str).collect()
        };
        let build_env = env("CARGO_BUILD_RUSTFLAGS");
        let build_config = docs.iter().rev().find_map(|doc| {
            doc.get("build").and_then(|b| b.get("rustflags")).and_then(toml_rustflags)
        });
        let mut found_target_or_build = None;
        for target in active_targets {
            let target_var = format!("CARGO_TARGET_{}_RUSTFLAGS", target.to_uppercase().replace(['-', '.'], "_"));
            if let Some(val) = env(&target_var) {
                if let Some(explicit) = rustflags_frontend_threads(val.split_whitespace()) {
                    found_target_or_build = Some(explicit);
                }
                continue;
            }
            let mut target_flags = Vec::new();
            for doc in &docs {
                let Some(table) = doc.get("target").and_then(|t| t.as_table_like()) else { continue };
                for (key, item) in table.iter() {
                    if target_table_key_matches(key, target)
                        && let Some(flags) = item.get("rustflags").and_then(toml_rustflags)
                    {
                        target_flags.extend(flags);
                    }
                }
            }
            if !target_flags.is_empty() {
                if let Some(explicit) = rustflags_frontend_threads(target_flags.iter().map(String::as_str)) {
                    found_target_or_build = Some(explicit);
                }
                continue;
            }
            if let Some(val) = &build_env {
                if let Some(explicit) = rustflags_frontend_threads(val.split_whitespace()) {
                    found_target_or_build = Some(explicit);
                }
                continue;
            }
            if let Some(flags) = &build_config
                && let Some(explicit) = rustflags_frontend_threads(flags.iter().map(String::as_str))
            {
                found_target_or_build = Some(explicit);
            }
        }
        found_target_or_build
    };

    // 2. Profile rustflags (`-Zprofile-rustflags`), appended after base rustflags by Cargo.
    if let Some(flags) = manifest_profile_rustflags
        && let Some(explicit) = rustflags_frontend_threads(flags.iter().map(String::as_str))
    {
        result = Some(explicit);
    }
    if let Some(explicit) = profile_rustflags_from_docs(&docs, profile_name) {
        result = Some(explicit);
    }
    let profile_var = format!("CARGO_PROFILE_{}_RUSTFLAGS", profile_name.to_uppercase().replace('-', "_"));
    if let Some(val) = env(&profile_var)
        && let Some(explicit) = rustflags_frontend_threads(val.split_whitespace())
    {
        result = Some(explicit);
    }

    // 3. `forge rustc ... -- <rustc flags>`.
    if subcommand == Some("rustc")
        && let Some(pos) = cargo_args.iter().position(|a| a == "--")
        && let Some(explicit) = rustflags_frontend_threads(cargo_args[pos + 1..].iter().map(String::as_str))
    {
        result = Some(explicit);
    }

    result
}

/// Label for `FORGE_VERBOSE`'s front-end thread count: reflects an explicit
/// `--jobs-frontend` / `-Zthreads` in rustflags when present, otherwise the
/// build's `__FORGE_THREADS` budget (default 1).
fn verbose_frontend_threads_label(threads: Option<usize>, explicit: Option<ExplicitFrontendThreads>) -> String {
    match explicit {
        Some(ExplicitFrontendThreads::Count(n)) => n.to_string(),
        Some(ExplicitFrontendThreads::Passthrough) => "user".to_string(),
        None => threads.unwrap_or(1).to_string(),
    }
}

/// Environment variable enabling opt-in front-end startup timing spans
/// (`FORGE_TRACE=front`, `FORGE_TRACE=all`, `FORGE_TRACE=1`, or comma-separated
/// list containing `front`). Stripped unconditionally from Cargo's environment
/// so it can never reach `wrapper::tracks_env` or split store keys.
const FORGE_TRACE_ENV: &str = "FORGE_TRACE";

fn trace_enables(val: Option<&OsStr>, target: &str) -> bool {
    let Some(s) = val.and_then(OsStr::to_str) else {
        return false;
    };
    s.split(',').any(|part| {
        let p = part.trim();
        p.eq_ignore_ascii_case(target) || p.eq_ignore_ascii_case("all") || p == "1"
    })
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(usize)]
enum FrontSpan {
    ArgsAndAlias = 0,
    StoreAndToolchain = 1,
    PowerAndSession = 2,
    ChooseBackend = 3,
    ManifestAndProfile = 4,
    FpInvalidate = 5,
    ColdAndFrontend = 6,
    SchedulerStart = 7,
    CargoWait = 8,
    PostCargo = 9,
}

impl FrontSpan {
    const COUNT: usize = 10;
    const ALL: [(FrontSpan, &'static str); Self::COUNT] = [
        (FrontSpan::ArgsAndAlias, "args_and_alias"),
        (FrontSpan::StoreAndToolchain, "store_and_toolchain"),
        (FrontSpan::PowerAndSession, "power_and_session"),
        (FrontSpan::ChooseBackend, "choose_backend"),
        (FrontSpan::ManifestAndProfile, "manifest_and_profile"),
        (FrontSpan::FpInvalidate, "fp_invalidate"),
        (FrontSpan::ColdAndFrontend, "cold_and_frontend"),
        (FrontSpan::SchedulerStart, "scheduler_start"),
        (FrontSpan::CargoWait, "cargo_wait"),
        (FrontSpan::PostCargo, "post_cargo"),
    ];
}

struct FrontTraceInner {
    started: Instant,
    active: Option<(FrontSpan, Instant)>,
    spans: [Duration; FrontSpan::COUNT],
}

/// Lightweight opt-in startup span tracer for `front::cargo_with` / `front::run_cargo`.
/// When disabled (`FrontTrace(None)`), all operations are a single branch on `None`
/// with zero `Instant::now()` calls and zero allocations.
struct FrontTrace(Option<FrontTraceInner>);

impl FrontTrace {
    fn from_env() -> Self {
        Self::from_var(std::env::var_os(FORGE_TRACE_ENV).as_deref())
    }

    fn from_var(val: Option<&OsStr>) -> Self {
        if trace_enables(val, "front") {
            Self::enabled()
        } else {
            Self(None)
        }
    }

    fn enabled() -> Self {
        Self(Some(FrontTraceInner {
            started: Instant::now(),
            active: None,
            spans: [Duration::ZERO; FrontSpan::COUNT],
        }))
    }

    fn enter(&mut self, span: FrontSpan) {
        if let Some(inner) = self.0.as_mut() {
            let now = Instant::now();
            if let Some((prev, start)) = inner.active.replace((span, now)) {
                inner.spans[prev as usize] += now.saturating_duration_since(start);
            }
        }
    }

    fn pause(&mut self) {
        if let Some(inner) = self.0.as_mut()
            && let Some((prev, start)) = inner.active.take()
        {
            inner.spans[prev as usize] += start.elapsed();
        }
    }

    fn disarm(&mut self) {
        self.0 = None;
    }

    fn format_summary(&mut self) -> Option<String> {
        use std::fmt::Write as _;
        self.pause();
        let inner = self.0.as_ref()?;
        let total = inner.started.elapsed();
        let mut out = String::from("forge: trace front (ms):\n");
        for (span, name) in FrontSpan::ALL {
            let ms = inner.spans[span as usize].as_secs_f64() * 1e3;
            let _ = writeln!(out, "  {name:<20} {ms:>8.2} ms");
        }
        let total_ms = total.as_secs_f64() * 1e3;
        let _ = writeln!(out, "  {:<20} {total_ms:>8.2} ms", "total");
        Some(out)
    }

    fn finish(&mut self) {
        if let Some(summary) = self.format_summary() {
            eprint!("{summary}");
        }
        self.0 = None;
    }

    fn finish_noop_hit(&mut self, hit_elapsed: Duration) {
        use std::fmt::Write as _;
        if let Some(inner) = self.0.take() {
            let total = inner.started.elapsed();
            let mut out = String::from("forge: trace front (ms):\n");
            let hit_ms = hit_elapsed.as_secs_f64() * 1e3;
            let total_ms = total.as_secs_f64() * 1e3;
            let _ = writeln!(out, "  {:<20} {hit_ms:>8.2} ms", "noop_seal_hit");
            let _ = writeln!(out, "  {:<20} {total_ms:>8.2} ms", "total");
            eprint!("{out}");
        }
    }
}

impl Drop for FrontTrace {
    fn drop(&mut self) {
        self.finish();
    }
}

/// Which units of a build may get `-Zthreads`, an option rustc takes on a
/// nightly toolchain, or on a stable one with `RUSTC_BOOTSTRAP=1`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ThreadsScope {
    /// A nightly rustc: every unit.
    Every,
    /// A stable rustc with the Forge backend: the units Forge compiles, which
    /// get `RUSTC_BOOTSTRAP=1` for the backend anyway
    /// (`wrapper::Ctx::can_use_frontend_threads`), if the rustc runs the
    /// parallel frontend ([`stable_parallel_frontend`]). LLVM's units, build
    /// scripts and checks keep one thread: Forge never sets
    /// `RUSTC_BOOTSTRAP=1` on them.
    Forge,
    /// `RUSTC_BOOTSTRAP=-1`, or a stable rustc without the Forge backend.
    None,
}

fn frontend_threads_scope(nightly: bool, stable_bootstrap: bool, bootstrap_disabled: bool) -> ThreadsScope {
    if bootstrap_disabled {
        ThreadsScope::None
    } else if nightly {
        ThreadsScope::Every
    } else if stable_bootstrap {
        ThreadsScope::Forge
    } else {
        ThreadsScope::None
    }
}

/// Where `$FORGE_HOME/cache` remembers whether `rustc` (at `version`) supports
/// `-Zthreads` on stable. Including `version` (live-verified `rustc -vV`) keeps
/// answers isolated even when `rustc` is a wrapper or shim at a constant path.
fn threads_probe_cache(rustc: &Path, version: &str) -> Option<PathBuf> {
    let canon = rustc.canonicalize().ok()?;
    let mut h = Hasher::derive_key("forge store v3 rustc threads");
    h.field(version);
    tool_file_identity(&canon, &mut h)?;
    if let Some((_, drivers)) = direct_toolchain_binary(&canon) {
        for driver in drivers {
            h.field(driver);
        }
    }
    Some(store::forge_home().join("cache").join(format!("rustc-threads-{}", &h.hex()[..24])))
}

/// Does the stable `rustc` run the parallel frontend? It compiles an empty
/// library with `-Zthreads=2` and `RUSTC_BOOTSTRAP=1`, and must succeed
/// without a word on stderr ([`probe_parallel_frontend`]). The releases
/// Forge has plugins for do; a rustc that refuses the option or warns about
/// it keeps one thread instead of failing the build. Asked once per toolchain
/// (`$FORGE_HOME/cache`).
fn stable_parallel_frontend(rustc: &Path, version: &str, dir: &Path) -> bool {
    match threads_probe_cache(rustc, version) {
        Some(cache) => remembered_answer(&cache, || probe_parallel_frontend_in(rustc, Some(dir), THREADS_PROBE_TIMEOUT)),
        None => probe_parallel_frontend_in(rustc, Some(dir), THREADS_PROBE_TIMEOUT).unwrap_or(false),
    }
}

/// The yes or no kept in `cache`, or else `ask`'s, kept there for next
/// time. No answer from `ask` is a no, and is asked again next time.
fn remembered_answer(cache: &Path, ask: impl FnOnce() -> Option<bool>) -> bool {
    match fs::read_to_string(cache).as_deref() {
        Ok("1") => return true,
        Ok("0") => return false,
        _ => {}
    }
    let Some(answer) = ask() else {
        return false;
    };
    let _ = write_cache_atomic(cache, if answer { "1" } else { "0" });
    answer
}

/// How long [`probe_parallel_frontend`] waits for rustc, which takes well
/// under a second: past that, a machine too busy to say, or a hang.
const THREADS_PROBE_TIMEOUT: Duration = Duration::from_secs(30);

/// `Some(true)` if `rustc` compiles an empty library with `-Zthreads=2`
/// (and `RUSTC_BOOTSTRAP=1`) without a word on stderr, `Some(false)` if it
/// rejects or warns about `-Zthreads` / `-Z` on stable, `None` if it could
/// not be run, was killed by a signal, timed out, or failed/warned for an
/// unrelated reason (so transient failures never poison the cache).
#[cfg(all(test, unix))]
fn probe_parallel_frontend(rustc: &Path, timeout: Duration) -> Option<bool> {
    probe_parallel_frontend_in(rustc, None, timeout)
}

fn probe_parallel_frontend_in(rustc: &Path, dir: Option<&Path>, timeout: Duration) -> Option<bool> {
    let out = crate::private_tmp::PrivateDir::new("threads-probe").ok()?;
    let mut cmd = Command::new(rustc);
    cmd.args(["-Zthreads=2", "--crate-type=lib", "--crate-name=forge_threads_probe", "--emit=metadata", "--out-dir"])
        .arg(out.path())
        .arg("-")
        .env("RUSTC_BOOTSTRAP", "1")
        .env_remove("MAKEFLAGS")
        .env_remove("MFLAGS")
        .env_remove("CARGO_MAKEFLAGS")
        .env_remove("RUSTC_LOG")
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::piped());
    if let Some(dir) = dir.filter(|d| d.is_dir()) {
        cmd.current_dir(dir);
    }
    let child = crate::child::spawn(&mut cmd);
    let mut child = child.ok()?;
    let stderr = child.stderr.take();
    let said = std::thread::spawn(move || {
        let mut text = Vec::new();
        if let Some(mut stderr) = stderr {
            let _ = stderr.read_to_end(&mut text);
        }
        text
    });
    let start = Instant::now();
    let status = loop {
        match child.try_wait() {
            Ok(Some(status)) => break status,
            Ok(None) if start.elapsed() < timeout => std::thread::sleep(Duration::from_millis(5)),
            Ok(None) => {
                let _ = child.kill();
                let _ = child.wait();
                return None;
            }
            Err(_) => return None,
        }
    };
    status.code()?;
    let said = said.join().unwrap_or_default();
    if status.success() && said.iter().all(u8::is_ascii_whitespace) {
        return Some(true);
    }
    let text = String::from_utf8_lossy(&said);
    if text.contains("threads") || text.contains("only accepted on the nightly compiler") || text.contains("unknown unstable option") {
        Some(false)
    } else {
        None
    }
}

/// The line that says a crate is compiled with LLVM because the Forge
/// backend failed on it: now (`earlier` false) or in a build before this
/// one. A panic of the plugin is named as such, with its message.
fn fallback_warning(krate: &str, reason: &str, earlier: bool) -> String {
    // A proc-macro compiled by Forge (`--host-macros`) that rustc could
    // not load or run: it goes back to LLVM with its host libraries.
    if let Some(what) = reason.strip_prefix(crate::wrapper::HOST_REASON) {
        let what = format!("the proc-macro `{krate}`, compiled by the Forge backend, {what}");
        return if earlier {
            format!("forge: warning: {what} in an earlier build: `{krate}` and the host libraries it links are compiled with LLVM")
        } else {
            format!("forge: warning: {what}: using LLVM for it and for the host libraries it links, and continuing the build")
        };
    }
    if let Some(mac) = reason.strip_prefix(crate::wrapper::HOST_LIB_REASON) {
        return format!("forge: warning: `{krate}` (a host library of the proc-macro {mac}) is compiled with LLVM");
    }
    if let Some(what) = restored_crash(krate, reason) {
        return format!("forge: warning: {what}: using LLVM for that crate in this build only, and continuing");
    }
    let what = backend_failure(krate, reason);
    if earlier {
        format!("forge: warning: {what} in an earlier build: `{krate}` is compiled with LLVM")
    } else {
        format!("forge: warning: {what}: using LLVM for that crate and continuing the build")
    }
}

/// The units LLVM compiled after the backend failed on them, within the
/// build (the wrapper's `LLVM_RETRY` lines): said as a fallback that ran
/// cargo again is, once for each crate not in `warned`, which gets it.
fn retry_warnings(log: &str, warned: &mut Vec<String>) -> Vec<String> {
    let mut out = Vec::new();
    for line in log.lines() {
        let f: Vec<&str> = line.split('\t').collect();
        if f[0] != crate::wrapper::LLVM_RETRY || f.len() < 2 || warned.iter().any(|w| w == f[1]) {
            continue;
        }
        out.push(fallback_warning(f[1], f.get(4).unwrap_or(&""), false));
        warned.push(f[1].to_string());
    }
    out
}

/// A profile with `lto = "off"` passes `-C lto=off` to rustc, which then
/// does not hand an optimized crate's codegen units back to be linked into
/// one module: Forge optimizes each codegen unit alone (no inlining across
/// them, duplicated `#[inline]` bodies), and the executable gets no
/// whole-program mode either. `lto = false` keeps the per-crate merge.
/// Nothing is said when `FORGE_LTO` is set: the user chose.
fn lto_off_warning(profile: &str, lto: Option<&str>, user_set_lto: bool) -> Option<String> {
    (lto == Some("off") && !user_set_lto).then(|| {
        format!(
            "forge: warning: profile `{profile}` sets lto = \"off\": rustc then skips Forge's per-crate merge of codegen units and whole-program mode, \
             which makes binaries larger; use `lto = false` to keep the per-crate merge, or remove the key for whole-program mode too \
             (set FORGE_LTO=local for per-crate merge without whole-program mode, FORGE_LTO=1/auto for whole-program mode, or FORGE_LTO=0 to keep \"off\" and silence this)"
        )
    })
}

/// Front-end decision for `FORGE_LTO` and Cargo's profile LTO setting when
/// invoking Cargo under the Forge backend.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct LtoPlan {
    /// `Some(Some(v))` sets `FORGE_LTO=v`, `Some(None)` removes `FORGE_LTO`
    /// from Cargo's environment, and `None` leaves the inherited value as-is.
    forge_lto: Option<Option<&'static str>>,
    /// Whether to set the profile's `lto = false` so Cargo omits
    /// `-C lto` / `-C lto=off` (keeping Forge's per-crate CGU merge).
    force_cargo_lto_false: bool,
    /// Whether to warn that the profile sets `lto = "off"`.
    warn_lto_off: bool,
}

fn plan_forge_lto(
    profile_release: bool,
    generates_code: bool,
    profile_lto: Option<&str>,
    user_forge_lto: Option<&str>,
) -> LtoPlan {
    let user_set_lto = user_forge_lto.is_some();
    let is_local = user_forge_lto == Some("local");
    let user_enables_lto = user_forge_lto.is_some_and(|v| !v.is_empty() && v != "0");
    let warn_lto_off = profile_release && generates_code && profile_lto == Some("off") && !user_set_lto;
    let forge_lto = if is_local {
        // `FORGE_LTO=local` asks for Forge's per-crate CGU merge without
        // whole-program LTO. Removing `FORGE_LTO` ensures both deployed and
        // new plugins keep whole-program LTO off and share store keys with
        // profiles that set `lto = false`.
        Some(None)
    } else if user_set_lto {
        None
    } else {
        match profile_lto {
            Some("false" | "off") => None,
            Some(_) => Some(Some("1")),
            None if profile_release => Some(Some("auto")),
            None => None,
        }
    };
    let force_cargo_lto_false = profile_lto != Some("off") || is_local || user_enables_lto;
    LtoPlan { forge_lto, force_cargo_lto_false, warn_lto_off }
}

impl LtoPlan {
    fn apply_cargo_lto(self, cmd: &mut Command, args: &mut Vec<String>, parsed: &CargoArgs, var: &str) {
        // Cargo also reads CARGO_PROFILE_RELEASE_LTO_LTO as a child of
        // profile.release.lto. Both '-' and '_' become separators. Keep
        // such names in one quoted TOML key, after validating the name.
        let profile = &parsed.profile;
        if profile.contains(['-', '_']) && profile_dir_name(profile).is_some() {
            let value = if self.force_cargo_lto_false {
                "false"
            } else if effective_env(cmd, var).as_deref() == Some(OsStr::new("off")) {
                "'off'"
            } else {
                return;
            };
            cmd.env_remove(var);
            // `run` can take program arguments even without a `--`.
            args.insert(parsed.subcommand_at + 1, format!("--config=profile.'{profile}'.lto={value}"));
        } else if self.force_cargo_lto_false {
            cmd.env(var, "false");
        }
    }
}

fn exdev_note(text: &str) -> Option<String> {
    let store = text
        .lines()
        .find_map(|line| line.strip_prefix("exdev\t"))
        .filter(|s| !s.is_empty())?;
    Some(format!(
        "forge: note: store ({store}) and target are on different filesystems; reflinks disabled — move store with 'forge store config set --project <path>'"
    ))
}

fn show_build_summary(parsed: &CargoArgs) -> bool {
    !parsed.quiet && !matches!(parsed.subcommand.as_deref(), Some("run" | "r"))
}

/// Once per build: the scheduler held compilations back for memory (its
/// `memwait` lines), why, and how to turn that off. Silent parallelism
/// drops read as a slow machine. Sizes are in GiB, the unit of
/// `FORGE_MAX_MEMORY` (`8G` is 8 GiB).
fn memory_notes(text: &str) -> Vec<String> {
    use crate::size::human;
    let (mut units, mut ms, mut low, mut budget) = (0u64, 0u64, None::<u64>, None::<u64>);
    let mut heavy = BTreeMap::<u64, (u64, u64)>::new();
    for line in text.lines() {
        let mut fields = line.split('\t');
        if fields.next() != Some(scheduler::MEMORY_WAIT) {
            continue;
        }
        let (Some(_), Some(value), Some(wait), Some(why), None) = (
            fields.next(),
            fields.next(),
            fields.next(),
            fields.next(),
            fields.next(),
        ) else {
            continue;
        };
        let (Ok(value), Ok(wait)) = (value.parse::<u64>(), wait.parse::<u64>()) else {
            continue;
        };
        match why {
            "low" => low = Some(low.map_or(value, |b| b.min(value))),
            "budget" => budget = Some(value),
            "heavy" if value > 0 => {
                let (count, total) = heavy.entry(value).or_default();
                *count += 1;
                *total = total.saturating_add(wait);
                continue;
            }
            _ => continue,
        }
        units += 1;
        ms = ms.saturating_add(wait);
    }
    let secs = ms as f64 / 1000.0;
    let pressure = match (low, budget) {
        (Some(available), Some(budget)) => Some(format!(
            "forge: note: memory ran low ({} available) and the scheduler's memory budget ({}) was full, so fewer rustc ran at once: {units} waited {secs:.1} s in all. FORGE_MAX_MEMORY sets the budget, FORGE_SCHEDULER_MEM=0 turns the memory limit off",
            human(available),
            human(budget)
        )),
        (Some(available), None) => Some(format!(
            "forge: note: memory ran low ({} available), so fewer rustc ran at once: {units} waited {secs:.1} s for it in all. FORGE_SCHEDULER_MEM=0 turns the memory limit off",
            human(available)
        )),
        (None, Some(budget)) => Some(format!(
            "forge: note: {units} rustc waited {secs:.1} s in all to fit the scheduler's memory budget ({}). FORGE_MAX_MEMORY sets it, FORGE_SCHEDULER_MEM=0 turns the limit off",
            human(budget)
        )),
        (None, None) => None,
    };
    let mut notes: Vec<_> = pressure.into_iter().collect();
    for (limit, (count, total)) in heavy {
        let secs = total as f64 / 1000.0;
        notes.push(format!(
            "forge: note: {count} rustc waited {secs:.1} s in all because the scheduler limited heavy crates to {limit} at a time. FORGE_SCHEDULER_MEM=0 turns the memory limit off"
        ));
    }
    notes
}

fn s3_note(text: &str) -> Option<String> {
    let mut first_reason: Option<&str> = None;
    let mut count = 0u64;
    for line in text.lines() {
        let mut fields = line.split('\t');
        let (Some("s3-err"), Some(_), Some(_), Some(_), Some(detail), None) =
            (fields.next(), fields.next(), fields.next(), fields.next(), fields.next(), fields.next())
        else {
            continue;
        };
        if first_reason.is_none() && !detail.is_empty() {
            first_reason = Some(detail);
        }
        count += 1;
    }
    let reason = first_reason?;
    if count > 1 {
        let extra = count - 1;
        Some(format!(
            "forge: warning: remote S3 cache error ({reason}; +{extra} more); fell back to local compilation"
        ))
    } else {
        Some(format!(
            "forge: warning: remote S3 cache error ({reason}); fell back to local compilation"
        ))
    }
}

/// rustc crashed on `krate` with a session the store restored: said without
/// naming the backend, which that does not incriminate.
fn restored_crash(krate: &str, reason: &str) -> Option<String> {
    let how = reason.strip_prefix(crate::wrapper::RESTORED_REASON)?;
    Some(format!("rustc crashed on `{krate}` with an incremental session restored from the store (it {how})"))
}

/// What the Forge backend did on `krate`: it panicked, or does not support
/// something in it yet.
fn backend_failure(krate: &str, reason: &str) -> String {
    match reason.strip_prefix(crate::wrapper::PANIC_REASON) {
        Some(p) => format!("the Forge backend panicked on `{krate}` ({p})"),
        None => format!("the Forge backend cannot compile `{krate}` yet ({reason})"),
    }
}

/// Whether Forge compiles the proc-macros and host libraries of a build
/// (see `wrapper.rs`, "Host code"), and whether that was asked for rather
/// than the default: `(on, asked)`. The last of `--host-macros` and
/// `--no-host-macros` decides; without either, `FORGE_HOST_MACROS` (`env`):
/// `0`, `false`, `no` or `off` (any case) turn it off, any other value
/// that is not empty turns it on. Without either, it is on: it only
/// changes anything where [`HOST_MACRO_HOST`] holds.
fn host_macros(parsed: &CargoArgs, env: Option<&str>) -> (bool, bool) {
    if let Some(on) = parsed.host_macros {
        return (on, true);
    }
    match env.map(str::trim).filter(|v| !v.is_empty()) {
        Some(v) => (!["0", "false", "no", "off"].iter().any(|off| v.eq_ignore_ascii_case(off)), true),
        None => (true, false),
    }
}

/// `--no-llvm-fallback` (or `FORGE_NO_LLVM_FALLBACK=1`): the build fails
/// rather than compile target code with LLVM.
fn no_llvm_fallback(parsed: &CargoArgs) -> bool {
    parsed.no_llvm_fallback || std::env::var("FORGE_NO_LLVM_FALLBACK").is_ok_and(|v| !v.is_empty() && v != "0")
}

/// The error of a `--no-llvm-fallback` build that would have compiled
/// target code with LLVM: `why` says which.
fn refused_error(why: &str) -> String {
    format!("forge: error: {why}, and --no-llvm-fallback forbids that (drop the option to allow LLVM)")
}

/// Ends a build that cannot be what its options ask for (one with
/// `--no-llvm-fallback` that would give target code to LLVM, say), before
/// cargo runs and before anything in the target directory changes.
fn refuse(errors: Vec<String>, link_tools: LinkTools, rustc_version: String) -> CargoRun {
    // Even with --quiet.
    for error in &errors {
        eprintln!("{error}");
    }
    link_tools.remove();
    CargoRun { code: 101, stdout: String::new(), rustc_version }
}

/// Does this command run doc tests? As cargo decides: `test`, without
/// `--no-run`, and either `--doc` or no selection of other targets.
fn runs_doctests(parsed: &CargoArgs) -> bool {
    if !matches!(parsed.subcommand.as_deref(), Some("test" | "t")) {
        return false;
    }
    let (mut no_run, mut doc, mut selected) = (false, false, false);
    for arg in parsed.cargo.iter().skip(parsed.subcommand_at + 1).take_while(|a| *a != "--") {
        match arg.split_once('=').map_or(arg.as_str(), |(flag, _)| flag) {
            "--no-run" => no_run = true,
            "--doc" => doc = true,
            "--lib" | "--bins" | "--bin" | "--tests" | "--test" | "--examples" | "--example" | "--benches" | "--bench" | "--all-targets" => selected = true,
            _ => {}
        }
    }
    !no_run && (doc || !selected)
}

/// The error of a `--no-llvm-fallback` build for a whole build LLVM would
/// get; `None` when there is no code to generate.
fn whole_build_refusal(llvm: &Llvm) -> Option<String> {
    match llvm {
        Llvm::NoCode => None,
        Llvm::Expected(why) if why == "--llvm" => Some("forge: error: --llvm and --no-llvm-fallback contradict each other".into()),
        Llvm::Expected(why) | Llvm::Broken(why) => Some(refused_error(&format!("this build would compile everything with LLVM ({why})"))),
    }
}

/// `--explain-misses` (or `FORGE_EXPLAIN_MISSES=1`): record key inputs and
/// explain the misses of this build.
fn explain_misses(parsed: &CargoArgs) -> bool {
    parsed.explain_misses || std::env::var_os("FORGE_EXPLAIN_MISSES").is_some_and(|v| !v.is_empty() && v != "0")
}

fn summarize(text: &str) -> Option<String> {
    let (mut hits, mut hit_bytes, mut hit_ms, mut misses, mut stored) = (0u64, 0u64, 0u64, 0u64, 0u64);
    let (mut cloned, mut hardlinked, mut copied) = (false, false, false);
    let (mut native_hits, mut native_misses) = (0u64, 0u64);
    let (mut s3_hits, mut s3_puts) = (0u64, 0u64);
    let mut backend_reused = std::collections::BTreeSet::new();
    for line in text.lines() {
        let mut fields = line.split('\t');
        let (Some(kind), Some(_), Some(bytes), Some(ms), Some(detail), None) =
            (fields.next(), fields.next(), fields.next(), fields.next(), fields.next(), fields.next())
        else { continue };
        match kind {
            "hit" => {
                hits += 1;
                hit_bytes += bytes.parse::<u64>().unwrap_or(0);
                hit_ms += ms.parse::<u64>().unwrap_or(0);
                match detail {
                    "clone" => cloned = true,
                    "hardlink" => hardlinked = true,
                    _ => copied = true,
                }
            }
            "miss" => {
                misses += 1;
                stored += detail.starts_with("stored") as u64;
            }
            "cc-hit" => native_hits += 1,
            "cc-miss" => native_misses += 1,
            "s3-hit" => s3_hits += 1,
            "s3-put" => s3_puts += 1,
            crate::wrapper::BACKEND_REUSE_EVENT => {
                backend_reused.insert(line.split('\t').nth(1).unwrap_or_default());
            }
            _ => {}
        }
    }
    if hits + misses == 0 {
        return None;
    }
    let how = match (cloned, hardlinked, copied) {
        (_, true, false) => "hardlinked, no extra disk",
        (_, true, true) => "hardlinked & copied",
        (_, false, true) => "copied",
        (_, false, false) => "cloned, no extra disk",
    };
    let mut s = format!("forge: {hits} unit{} from the store", if hits == 1 { "" } else { "s" });
    if hits > 0 {
        s += &format!(" ({} {how}; {:.1} s of rustc skipped)", human(hit_bytes), hit_ms as f64 / 1000.0);
    }
    s += &format!(", {misses} compiled ({stored} added to the store)");
    // Compiled units, not store hits: rustc ran, the optimizer did not.
    if !backend_reused.is_empty() {
        let n = backend_reused.len();
        s += &format!("; backend: {n} compiled unit{} reused optimized code", if n == 1 { "" } else { "s" });
    }
    if s3_hits + s3_puts > 0 {
        s += &format!("; remote S3: {s3_hits} hit{}, {s3_puts} uploaded", if s3_hits == 1 { "" } else { "s" });
    }
    if native_hits + native_misses > 0 {
        s += &format!("; C/C++: {native_hits} object{} reused, {native_misses} compiled", if native_hits == 1 { "" } else { "s" });
    }
    Some(s)
}

/// Whether the build compiled a unit or a C/C++ object, and so may have
/// added to the stores.
fn compiled_anything(log: &str) -> bool {
    log.lines().any(|line| line.starts_with("miss\t") || line.starts_with("cc-miss\t"))
}

/// The stores `forge store gc --auto` collects: the build's, and (on Unix)
/// the C/C++ object cache.
fn auto_gc_roots(store_root: &Path) -> Vec<PathBuf> {
    vec![
        store_root.to_path_buf(),
        #[cfg(unix)]
        crate::native_objects::default_root(),
    ]
}

/// Whether a build starts `forge store gc --auto`: when one of the stores it
/// collects (`auto_gc_roots`) is due.
fn auto_gc_due(roots: &[PathBuf]) -> bool {
    roots.iter().any(|root| Store::new(root).auto_gc_due())
}

/// Runs throttled incremental pack LRU eviction (`v2/incr-packs/` via
/// `v2/incr.gc`, even when `store.max_size` is unset), and with
/// `store.max_size` set, starts `forge store gc --auto` on the store the build
/// used without waiting for it. Back-to-back builds start no background
/// process while within [`store::AUTO_GC_INTERVAL`].
fn collect_after_build(store_root: &Path) {
    let home = store::forge_home();
    let incr_max = store::resolve_incr_max_size(&home);
    Store::new(store_root).maybe_gc_incremental(incr_max);
    let Ok(Some((_, cfg))) = store::load_trusted_config_strict(&home) else { return };
    if cfg.max_size.is_none() || !auto_gc_due(&auto_gc_roots(store_root)) {
        return;
    }
    let Ok(exe) = std::env::current_exe() else { return };
    let mut cmd = Command::new(exe);
    cmd.args(["store", "gc", "--auto"])
        .env("FORGE_STORE", store_root)
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null());
    // Out of the terminal's process group: a Ctrl-C meant for the next
    // command does not stop a collection halfway.
    #[cfg(unix)]
    std::os::unix::process::CommandExt::process_group(&mut cmd, 0);
    #[cfg(windows)]
    {
        const CREATE_NEW_PROCESS_GROUP: u32 = 0x0000_0200;
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        std::os::windows::process::CommandExt::creation_flags(&mut cmd, CREATE_NEW_PROCESS_GROUP | CREATE_NO_WINDOW);
    }
    if let Ok(mut child) = crate::child::spawn(&mut cmd) {
        // Reaped here when this process outlives it; adopted by init otherwise.
        std::thread::spawn(move || child.wait());
    }
}

/// Runs cargo for `args` (everything after `forge`). Returns the exit code.
pub fn cargo(args: &[String]) -> i32 {
    cargo_with(args, None)
}

const ENV_FROM_PLUGIN: &str = "__FORGE_FROM_PLUGIN";
const ENV_PLUGIN_TOOLCHAIN: &str = "__FORGE_PLUGIN_TOOLCHAIN";
const ENV_INHERITED_RUSTC: &str = "__FORGE_INHERITED_RUSTC";
const ENV_INHERITED_CARGO_BUILD_RUSTC: &str = "__FORGE_INHERITED_CARGO_BUILD_RUSTC";
const ENV_INHERITED_RUSTC_WRAPPER: &str = "__FORGE_INHERITED_RUSTC_WRAPPER";
const ENV_INHERITED_RUSTC_WORKSPACE_WRAPPER: &str = "__FORGE_INHERITED_RUSTC_WORKSPACE_WRAPPER";
const ENV_INHERITED_CARGO_BUILD_RUSTC_WRAPPER: &str = "__FORGE_INHERITED_CARGO_BUILD_RUSTC_WRAPPER";
const ENV_INHERITED_CARGO_BUILD_RUSTC_WORKSPACE_WRAPPER: &str = "__FORGE_INHERITED_CARGO_BUILD_RUSTC_WORKSPACE_WRAPPER";
const ENV_INHERITED_RUSTDOC: &str = "__FORGE_INHERITED_RUSTDOC";
const ENV_INHERITED_CARGO_BUILD_RUSTDOC: &str = "__FORGE_INHERITED_CARGO_BUILD_RUSTDOC";
const ENV_INHERITED_RUSTUP_TOOLCHAIN: &str = "__FORGE_INHERITED_RUSTUP_TOOLCHAIN";

/// Tool variables snapshotted across third-party Cargo plugins.
/// `(env_var, snapshot_var, treat_empty_as_override)` where wrapper variables
/// treat an explicit change to `""` (clearing a wrapper) as a plugin override.
const PLUGIN_TOOL_VARS: &[(&str, &str, bool)] = &[
    ("RUSTC", ENV_INHERITED_RUSTC, false),
    ("CARGO_BUILD_RUSTC", ENV_INHERITED_CARGO_BUILD_RUSTC, false),
    ("RUSTC_WRAPPER", ENV_INHERITED_RUSTC_WRAPPER, true),
    ("RUSTC_WORKSPACE_WRAPPER", ENV_INHERITED_RUSTC_WORKSPACE_WRAPPER, true),
    ("CARGO_BUILD_RUSTC_WRAPPER", ENV_INHERITED_CARGO_BUILD_RUSTC_WRAPPER, true),
    ("CARGO_BUILD_RUSTC_WORKSPACE_WRAPPER", ENV_INHERITED_CARGO_BUILD_RUSTC_WORKSPACE_WRAPPER, true),
    ("RUSTDOC", ENV_INHERITED_RUSTDOC, false),
    ("CARGO_BUILD_RUSTDOC", ENV_INHERITED_CARGO_BUILD_RUSTDOC, false),
];

/// Whether this `forge` process was invoked nested via `CARGO=<forge>` from a
/// third-party `cargo-*` subcommand launched by `forge <subcmd>`.
pub(crate) fn from_plugin() -> bool {
    std::env::var_os(ENV_FROM_PLUGIN).is_some_and(|v| !v.is_empty())
}

fn clear_plugin_env(cmd: &mut Command) {
    cmd.env_remove(ENV_FROM_PLUGIN);
    cmd.env_remove(ENV_PLUGIN_TOOLCHAIN);
    cmd.env_remove(ENV_INHERITED_RUSTUP_TOOLCHAIN);
    for &(_, snapshot, _) in PLUGIN_TOOL_VARS {
        cmd.env_remove(snapshot);
    }
    if let Some(cargo) = std::env::var_os("CARGO").filter(|v| !v.is_empty())
        && let Ok(exe) = std::env::current_exe()
        && resolve_tool(&cargo).is_some_and(|p| same_program(&p, &exe))
    {
        cmd.env_remove("CARGO");
    }
}

/// Encodes an inherited env var value with a leading `=` so an explicitly set
/// empty string `""` (`"="`) remains distinguishable from unset (`None`) across
/// platforms.
fn encode_inherited_var(val: &OsStr) -> OsString {
    let mut out = OsString::with_capacity(val.len() + 1);
    out.push("=");
    out.push(val);
    out
}

fn var_changed_by_plugin_with(
    var_val: Option<&OsStr>,
    inherited_encoded: Option<&OsStr>,
    self_exe: Option<&Path>,
    treat_empty_as_override: bool,
) -> bool {
    let Some(val) = var_val else {
        // A plugin unsetting a previously inherited non-empty tool/wrapper var
        // (e.g. `env_remove("RUSTC_WRAPPER")`) is also a plugin override.
        return inherited_encoded.is_some_and(|inh| !inh.is_empty() && inh != OsStr::new("="));
    };
    if val.is_empty() && !treat_empty_as_override {
        return false;
    }
    if inherited_encoded.is_some_and(|inh| inh == encode_inherited_var(val)) {
        return false;
    }
    if !val.is_empty()
        && let Some(exe) = self_exe
        && resolve_tool(val).is_some_and(|p| same_program(&p, exe))
    {
        return false;
    }
    true
}

/// Whether a third-party Cargo plugin (e.g. `cargo-miri`) installed its own
/// `RUSTC`, `CARGO_BUILD_RUSTC`, `RUSTC_WRAPPER`, `RUSTC_WORKSPACE_WRAPPER`,
/// `CARGO_BUILD_RUSTC_WRAPPER`, `CARGO_BUILD_RUSTC_WORKSPACE_WRAPPER`,
/// `RUSTDOC`, or `CARGO_BUILD_RUSTDOC` (or explicitly cleared a wrapper var to
/// `""`, or unset a previously inherited non-empty tool/wrapper var) before
/// invoking nested `$CARGO`. When true, Forge passes through directly to plain
/// `cargo` without overwriting those variables.
fn plugin_custom_tool_override() -> bool {
    if !from_plugin() {
        return false;
    }
    let self_exe = std::env::current_exe().ok();
    PLUGIN_TOOL_VARS.iter().any(|&(var, inherited, treat_empty)| {
        let cur = std::env::var_os(var);
        let inh = std::env::var_os(inherited);
        var_changed_by_plugin_with(cur.as_deref(), inh.as_deref(), self_exe.as_deref(), treat_empty)
    })
}

fn plugin_explicit_toolchain_with(
    is_from_plugin: bool,
    plugin_tc: Option<&str>,
    inherited_rustup_tc: Option<&str>,
    current_rustup_tc: Option<&str>,
) -> Option<String> {
    if !is_from_plugin {
        return None;
    }
    let current = current_rustup_tc.map(str::trim).filter(|s| !s.is_empty());
    let plugin = plugin_tc.map(str::trim).filter(|s| !s.is_empty());
    let inherited = inherited_rustup_tc.map(str::trim).filter(|s| !s.is_empty());
    if let Some(tc) = plugin {
        if let Some(cur) = current
            && cur != tc
        {
            return Some(cur.to_string());
        }
        return Some(tc.to_string());
    }
    if let Some(cur) = current
        && Some(cur) != inherited
    {
        return Some(cur.to_string());
    }
    None
}

fn plugin_explicit_toolchain() -> Option<String> {
    let plugin_tc = std::env::var(ENV_PLUGIN_TOOLCHAIN).ok();
    let inherited_tc = std::env::var(ENV_INHERITED_RUSTUP_TOOLCHAIN).ok();
    let current_tc = std::env::var("RUSTUP_TOOLCHAIN").ok();
    plugin_explicit_toolchain_with(
        from_plugin(),
        plugin_tc.as_deref(),
        inherited_tc.as_deref(),
        current_tc.as_deref(),
    )
}

fn exec_pass_through_cargo(
    args: &[String],
    parsed: &CargoArgs,
    cargo_bin: &Path,
    timings_log: Option<&Path>,
    prefer_resolved_toolchain: bool,
) -> i32 {
    let resolved_tc = if prefer_resolved_toolchain
        && let Some(tc_name) = parsed.toolchain.as_deref()
    {
        let dir = invocation_dir(parsed);
        find_toolchain_in(Some(tc_name), &dir).ok()
    } else {
        None
    };
    let mut cmd = if let Some(tc) = &resolved_tc {
        let mut c = Command::new(tc.cargo());
        if tc.name().is_some()
            && let Some(name) = tc.rustc.parent().and_then(Path::parent).and_then(Path::file_name)
        {
            c.env("RUSTUP_TOOLCHAIN", name);
        }
        let pass_args = if args.first().is_some_and(|a| a.starts_with('+')) {
            &args[1..]
        } else {
            args
        };
        c.args(pass_args);
        c
    } else {
        let mut c = Command::new(cargo_bin);
        c.args(args);
        c
    };
    clear_plugin_env(&mut cmd);
    if offline_mode() && std::env::var_os("CARGO_NET_OFFLINE").is_none() {
        cmd.env("CARGO_NET_OFFLINE", "true");
    }
    if let Some(log) = timings_log {
        cmd.env(crate::timings::ENV, log);
    }
    finish(crate::child::status(&mut cmd))
}

/// [`cargo`], with `FORGE_TIMINGS_LOG` set to `timings_log` in the
/// environment of cargo (and so of every process it starts).
pub fn cargo_with(args: &[String], timings_log: Option<&Path>) -> i32 {
    let mut trace = FrontTrace::from_env();
    // Direct no-op seal fast path: runs BEFORE alias expansion, toolchain
    // lookup, plugin checks, or TOML parsing.
    let noop_state = if let Some(eligible) = crate::noop_seal::check_eligible(args, timings_log) {
        let hit_start = Instant::now();
        match crate::noop_seal::try_fast_path(eligible) {
            crate::noop_seal::FastPathProbe::HitExitZero => {
                trace.finish_noop_hit(hit_start.elapsed());
                return 0;
            }
            crate::noop_seal::FastPathProbe::RunNormal(state) => Some(*state),
        }
    } else {
        None
    };
    trace.enter(FrontSpan::ArgsAndAlias);
    let (mut parsed, is_plain_alias, expanded_external) = match expand_alias_outcome(args) {
        AliasExpansion::Build(p) => (*p, true, None),
        AliasExpansion::External(expanded) => (parse_cargo_args(&expanded.args), false, Some(expanded)),
        AliasExpansion::Plain => (parse_cargo_args(args), true, None),
        AliasExpansion::None => (parse_cargo_args(args), false, None),
    };
    let (effective_args, alias_starts) = expanded_external
        .as_ref()
        .map_or((args, &[][..]), |e| (&e.args[..], &e.alias_starts[..]));
    if parsed.toolchain.is_none() {
        parsed.toolchain = plugin_explicit_toolchain();
    }
    parsed.timings_log = timings_log.map(Path::to_path_buf);
    let kind = parsed.subcommand.as_deref().map_or(Kind::Plain, kind_of);
    trace.pause();
    if plugin_custom_tool_override() {
        trace.disarm();
        if kind != Kind::Plain && no_llvm_fallback(&parsed) {
            eprintln!(
                "{}",
                refused_error("a cargo subcommand overrode RUSTC/RUSTC_WRAPPER/RUSTDOC and would bypass Forge")
            );
            return 101;
        }
        let cargo_bin = pass_through_cargo();
        return exec_pass_through_cargo(args, &parsed, &cargo_bin, timings_log, true);
    }
    if kind == Kind::Plain {
        trace.disarm();
        // Cargo's own non-compiling commands reject Forge's flags; third-party
        // `cargo-<subcmd>` plugins get their own arguments unchanged, with
        // `CARGO` pointed at `forge` so nested `$CARGO check|build|test` calls
        // route through Forge automatically. Cargo `[alias]` entries shadow
        // external plugins, matching Cargo's own precedence, while aliases that
        // expand to an external plugin still launch that plugin via Forge.
        let builtin = parsed.subcommand.as_deref().is_some_and(|sub| PLAIN_BUILTINS.contains(&sub));
        let cargo_bin = pass_through_cargo();
        let resolve_tc_bin = |tc: Option<&str>| {
            tc.and_then(|tc| {
                let dir = invocation_dir(&parsed);
                find_toolchain_in(Some(tc), &dir)
                    .ok()
                    .and_then(|t| t.cargo().parent().map(Path::to_path_buf))
            })
        };
        if !builtin
            && !is_plain_alias
            && let Some(ext) = direct_external_subcommand(effective_args, alias_starts)
            && let Ok(forge_exe) = std::env::current_exe()
        {
            let tc_bin = resolve_tc_bin(ext.toolchain.or(parsed.toolchain.as_deref()));
            if let Some(plugin) = find_external_subcommand(ext.subcommand, &cargo_bin, tc_bin.as_deref()) {
                if let Err(code) = check_cargo_globals(&cargo_bin, &ext) {
                    return code;
                }
                let mut cmd = Command::new(plugin);
                cmd.args(ext.args).env("CARGO", forge_exe).env(ENV_FROM_PLUGIN, "1");
                if let Some(dir) = ext.directory {
                    cmd.current_dir(dir);
                }
                if !from_plugin() {
                    for &(var, snapshot, _) in PLUGIN_TOOL_VARS {
                        match std::env::var_os(var) {
                            Some(v) => {
                                cmd.env(snapshot, encode_inherited_var(&v));
                            }
                            None => {
                                cmd.env_remove(snapshot);
                            }
                        }
                    }
                    match std::env::var_os("RUSTUP_TOOLCHAIN") {
                        Some(v) => {
                            cmd.env(ENV_INHERITED_RUSTUP_TOOLCHAIN, v);
                        }
                        None => {
                            cmd.env_remove(ENV_INHERITED_RUSTUP_TOOLCHAIN);
                        }
                    }
                }
                if let Some(tc) = ext.toolchain {
                    cmd.env("RUSTUP_TOOLCHAIN", tc).env(ENV_PLUGIN_TOOLCHAIN, tc);
                }
                if ext.no_llvm_fallback {
                    cmd.env("FORGE_NO_LLVM_FALLBACK", "1");
                }
                if let Some(hm) = ext.host_macros {
                    cmd.env("FORGE_HOST_MACROS", if hm { "1" } else { "0" });
                }
                if ext.explain_misses {
                    cmd.env("FORGE_EXPLAIN_MISSES", "1");
                }
                if offline_mode() && std::env::var_os("CARGO_NET_OFFLINE").is_none() {
                    cmd.env("CARGO_NET_OFFLINE", "true");
                }
                if let Some(log) = timings_log {
                    cmd.env(crate::timings::ENV, log);
                }
                return finish(crate::child::status(&mut cmd));
            }
        }
        if !builtin
            && !is_plain_alias
            && no_llvm_fallback(&parsed)
            && let Some(sub) = parsed.subcommand.as_deref()
            && find_external_subcommand(sub, &cargo_bin, resolve_tc_bin(parsed.toolchain.as_deref()).as_deref()).is_some()
        {
            eprintln!(
                "{}",
                refused_error(&format!(
                    "external subcommand `{sub}` would run through plain cargo and bypass Forge (move the flags before `{sub}` after it)"
                ))
            );
            return 101;
        }
        let args = if builtin { without_forge_flags(args) } else { args.to_vec() };
        if !from_plugin() && !parsed.quiet && non_proxy_cargo(&cargo_bin) {
            let dir = invocation_dir(&parsed);
            if let Ok(tc) = find_toolchain_in(parsed.toolchain.as_deref(), &dir)
                && let Some(notice) = cargo_notice(tc.cargo(), &cargo_bin)
            {
                eprintln!("forge: {notice}");
            }
        }
        return exec_pass_through_cargo(&args, &parsed, &cargo_bin, timings_log, from_plugin());
    }
    if parsed.subcommand.as_deref() == Some("install") {
        // `install --path`: the project's release build, and a copy.
        trace.disarm();
        if let Some(code) = crate::install::run(&mut parsed) {
            return code;
        }
        trace = FrontTrace::from_env();
    }
    let noop_state = if matches!(kind, Kind::Codegen | Kind::Check) { noop_state } else { None };
    run_cargo_traced(&parsed, kind, false, trace, noop_state).code
}

/// Cargo's own commands that `kind_of` passes through: an alias of the same
/// name is ignored.
const PLAIN_BUILTINS: &[&str] = &[
    "add", "clean", "config", "fetch", "generate-lockfile", "git-checkout", "help", "info", "init", "locate-project",
    "login", "logout", "metadata", "new", "owner", "pkgid", "read-manifest", "remove", "report", "rm", "search", "tree",
    "uninstall", "update", "vendor", "verify-project", "version", "yank",
];

#[derive(Debug, PartialEq, Eq)]
struct DirectExternal<'a> {
    subcommand: &'a str,
    toolchain: Option<&'a str>,
    args: &'a [String],
    no_llvm_fallback: bool,
    host_macros: Option<bool>,
    explain_misses: bool,
    /// Cargo parses the command line and each alias separately.
    globals: Vec<&'a str>,
    alias_globals: Vec<Vec<&'a str>>,
    /// Only a command-line `-C` changes the directory before alias expansion.
    directory: Option<&'a str>,
}

/// Parses `[+toolchain] [global options]... <subcmd> [args...]` when `<subcmd>`
/// is a candidate third-party Cargo subcommand that can be launched directly
/// with `CARGO=<forge>` without altering any argument after `<subcmd>`.
///
/// Cargo reads its global options (`--offline`, `--config`, `-Z`, ...) itself
/// and does not pass them on to the subcommand; only `-C` has an effect on it.
/// Keep each parse separate for [`check_cargo_globals`].
///
/// Returns `None` for an option that is neither Forge's nor one of those, so
/// that Cargo reports it (or answers it, such as `--list`).
fn direct_external_subcommand<'a>(
    args: &'a [String],
    mut alias_starts: &[usize],
) -> Option<DirectExternal<'a>> {
    let mut i = 0;
    let toolchain = if let Some(tc) = args.first().and_then(|a| a.strip_prefix('+')).filter(|t| !t.is_empty()) {
        i = 1;
        Some(tc)
    } else {
        None
    };
    let mut no_llvm_fallback = false;
    let mut host_macros = None;
    let mut explain_misses = false;
    let mut typed = Vec::new();
    let mut alias_globals = Vec::with_capacity(alias_starts.len());
    let mut directory = None;
    while let Some(arg) = args.get(i).map(String::as_str) {
        // An alias with no options has the same start as the next one.
        while alias_starts.first() == Some(&i) {
            alias_globals.push(Vec::new());
            alias_starts = &alias_starts[1..];
        }
        let command_line = alias_globals.is_empty();
        let globals = alias_globals.last_mut().unwrap_or(&mut typed);
        match arg {
            "--quiet" | "--verbose" | "--offline" | "--locked" | "--frozen" => {
                globals.push(arg);
                i += 1;
            }
            // `-q`, `-v`, `-vv`, `-qv`
            a if a.strip_prefix('-').is_some_and(|f| !f.is_empty() && f.chars().all(|c| matches!(c, 'q' | 'v'))) => {
                globals.push(arg);
                i += 1;
            }
            // Cargo prints the unstable flags and exits before dispatching a subcommand.
            "-Zhelp" | "-Z=help" => return None,
            "--color" | "--config" | "-C" | "-Z" => {
                let value = args.get(i + 1)?;
                if arg == "-Z" && value == "help" {
                    return None;
                }
                if arg == "-C" && command_line {
                    directory = Some(value.as_str());
                }
                globals.extend([arg, value.as_str()]);
                i += 2;
            }
            a if ["--color=", "--config=", "-C", "-Z"].iter().any(|flag| a.starts_with(flag)) => {
                if command_line && let Some(dir) = a.strip_prefix("-C") {
                    directory = Some(dir.strip_prefix('=').unwrap_or(dir));
                }
                globals.push(arg);
                i += 1;
            }
            "--no-llvm-fallback" => {
                no_llvm_fallback = true;
                i += 1;
            }
            "--host-macros" => {
                host_macros = Some(true);
                i += 1;
            }
            "--no-host-macros" => {
                host_macros = Some(false);
                i += 1;
            }
            "--explain-misses" => {
                explain_misses = true;
                i += 1;
            }
            a if a.starts_with('-') || a.starts_with('+') => return None,
            sub => {
                if kind_of(sub) != Kind::Plain || PLAIN_BUILTINS.contains(&sub) {
                    return None;
                }
                return Some(DirectExternal {
                    subcommand: sub,
                    toolchain,
                    args: &args[i..],
                    no_llvm_fallback,
                    host_macros,
                    explain_misses,
                    globals: typed,
                    alias_globals,
                    directory,
                });
            }
        }
    }
    None
}

/// Ask Cargo to check each set of global options before starting a plugin.
/// `version` applies the options without needing a project. `--help` only
/// checks their syntax, as Cargo does for intermediate alias expansions.
fn check_cargo_globals(cargo_bin: &Path, ext: &DirectExternal) -> Result<(), i32> {
    let check = |globals: &[&str], dir: Option<&str>, action: &str, verbosity: Option<&str>| {
        let mut cmd = Command::new(cargo_bin);
        if let Some(tc) = ext.toolchain {
            cmd.arg(format!("+{tc}"));
        }
        if let Some(dir) = dir {
            cmd.current_dir(dir);
        }
        cmd.args(globals)
            .arg(action)
            .args(verbosity)
            .stdout(Stdio::null());
        clear_plugin_env(&mut cmd);
        match finish(crate::child::status(&mut cmd)) {
            0 => Ok(()),
            code => Err(code),
        }
    };

    // A single quiet or verbose flag on its own needs no Cargo process.
    let trivial = |flags: &[&str]| matches!(flags, [] | ["-q" | "--quiet" | "-v" | "--verbose"]);
    if !trivial(&ext.globals) {
        check(&ext.globals, None, "version", None)?;
    }
    let Some((last, intermediate)) = ext.alias_globals.split_last() else {
        return Ok(());
    };
    for flags in intermediate {
        if !trivial(flags) {
            check(flags, ext.directory, "--help", None)?;
        }
    }

    // Cargo parses an alias's -C (including duplicate checks) but never
    // changes directory a second time.
    let mut flags = Cow::Borrowed(last);
    if let Some(i) = flags.iter().position(|a| a.starts_with("-C")) {
        check(&flags, ext.directory, "--help", None)?;
        let len = if flags[i] == "-C" { 2 } else { 1 };
        flags.to_mut().drain(i..i + len);
    }
    // Cargo combines verbosity from the command line and final alias only.
    // Put the typed flag after `version` so Cargo accepts -q on both sides
    // but still diagnoses a conflict between -q and -v in either order.
    let verbosity = ext
        .globals
        .iter()
        .copied()
        .find(|a| matches!(*a, "-q" | "--quiet" | "--verbose") || a.starts_with("-v"));
    if !trivial(&flags) || (!flags.is_empty() && verbosity.is_some()) {
        check(&flags, ext.directory, "version", verbosity)?;
    }
    Ok(())
}

/// Locates `cargo-<subcommand>` using Cargo's external subcommand search order:
/// an explicit `+toolchain` bin directory (matching rustup prepending it to
/// `$PATH`), `$PATH` (with `$CARGO_HOME/bin` prepended only when it is not
/// already on `$PATH`), and the `cargo` binary's directory as a fallback.
fn find_external_subcommand(subcommand: &str, cargo_bin: &Path, toolchain_bin: Option<&Path>) -> Option<PathBuf> {
    let cargo_home = std::env::var_os("CARGO_HOME")
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
        .unwrap_or_else(|| home().join(".cargo"));
    let path_var = std::env::var_os("PATH");
    find_external_subcommand_in(subcommand, &cargo_home.join("bin"), cargo_bin, toolchain_bin, path_var.as_deref())
}

fn same_dir_entry(a: &Path, b: &Path) -> bool {
    if a == b {
        return true;
    }
    matches!((fs::canonicalize(a), fs::canonicalize(b)), (Ok(ca), Ok(cb)) if ca == cb)
}

fn find_external_subcommand_in(
    subcommand: &str,
    cargo_home_bin: &Path,
    cargo_bin: &Path,
    toolchain_bin: Option<&Path>,
    path_var: Option<&OsStr>,
) -> Option<PathBuf> {
    if subcommand.is_empty() || subcommand == "." || subcommand == ".." || subcommand.contains(['/', '\\']) {
        return None;
    }
    let path_dirs: Vec<PathBuf> = path_var.map(std::env::split_paths).into_iter().flatten().collect();
    let mut dirs = Vec::new();
    if let Some(dir) = toolchain_bin.filter(|d| !d.as_os_str().is_empty()) {
        dirs.push(dir.to_path_buf());
    }
    if !cargo_home_bin.as_os_str().is_empty()
        && !path_dirs.iter().any(|d| same_dir_entry(d, cargo_home_bin))
    {
        dirs.push(cargo_home_bin.to_path_buf());
    }
    dirs.extend(path_dirs);
    if let Some(dir) = cargo_bin.parent().filter(|d| !d.as_os_str().is_empty())
        && !dirs.iter().any(|d| same_dir_entry(d, dir))
    {
        dirs.push(dir.to_path_buf());
    }
    let bin_name = format!("cargo-{subcommand}{}", std::env::consts::EXE_SUFFIX);
    #[cfg(unix)]
    {
        crate::native_cache::find(&dirs, OsStr::new(&bin_name))
    }
    #[cfg(not(unix))]
    {
        dirs.iter().map(|d| d.join(&bin_name)).find(|c| c.is_file())
    }
}

/// `args` without the flags `parse_cargo_args` takes for `forge` (`--llvm`,
/// `--power eco`, ...), up to a `--`.
fn without_forge_flags(args: &[String]) -> Vec<String> {
    let mut out = Vec::with_capacity(args.len());
    let mut i = 0;
    while i < args.len() {
        let a = args[i].as_str();
        i += 1;
        match a {
            "--" => {
                out.extend(args[i - 1..].iter().cloned());
                break;
            }
            "--llvm" | "--unwind" | "--no-store" | "--host-macros" | "--no-host-macros" | "--no-llvm-fallback"
            | "--explain-misses" => {}
            "--power" => i += 1,
            _ if a.starts_with("--power=") => {}
            _ => out.push(a.to_string()),
        }
    }
    out
}

/// Prefix of raw `forge` arguments up to the subcommand token, without
/// consuming Forge flags or touching anything after the subcommand.
#[derive(Debug, Default, PartialEq, Eq)]
struct RawHead {
    toolchain: Option<String>,
    config_args: ConfigArgs,
    subcommand_at: usize,
}

fn scan_raw_head(args: &[String]) -> Option<RawHead> {
    let mut head = RawHead::default();
    let mut i = 0;
    if let Some(t) = args.first().and_then(|a| a.strip_prefix('+')).filter(|t| !t.is_empty()) {
        head.toolchain = Some(t.to_string());
        i = 1;
    }
    while i < args.len() {
        let pos = i;
        let a = args[i].as_str();
        i += 1;
        if a == "--" {
            return None;
        }
        if a == "--power" {
            i += 1;
            continue;
        }
        if let Some(v) = flag_value(args, a, "--config", &mut i) {
            head.config_args.overrides.push(v);
        } else if let Some(v) = flag_value(args, a, "-C", &mut i) {
            head.config_args.directory = Some(v.into());
        } else if let Some(v) = flag_value(args, a, "-Z", &mut i) {
            head.config_args.unstable.push(v);
        } else if matches!(a, "--color" | "--explain") {
            i += 1;
        } else if !a.starts_with('-') {
            head.subcommand_at = pos;
            return Some(head);
        }
    }
    None
}

#[derive(Debug)]
struct ExternalAlias {
    args: Vec<String>,
    /// Positions where each alias replaced its name in `args`.
    alias_starts: Vec<usize>,
}

#[derive(Debug)]
enum AliasExpansion {
    /// The subcommand is not a Cargo alias (or is a built-in command).
    None,
    /// The subcommand is a Cargo alias expanding to a compiling command Forge handles.
    Build(Box<CargoArgs>),
    /// The subcommand is a Cargo alias expanding to a third-party external
    /// subcommand (not a built-in, cycle, or empty alias), carrying the
    /// expanded command line for direct plugin dispatch with `CARGO=<forge>`.
    External(ExternalAlias),
    /// The subcommand is a Cargo alias that stays on plain Cargo (plain built-in,
    /// cycle, or empty). External plugin dispatch must not shadow it.
    Plain,
}

fn expand_alias_outcome_with(
    args: &[String],
    mut lookup: impl FnMut(&str) -> Option<Vec<String>>,
) -> AliasExpansion {
    let Some(mut head) = scan_raw_head(args) else {
        return AliasExpansion::None;
    };
    let first = args[head.subcommand_at].as_str();
    if kind_of(first) != Kind::Plain || PLAIN_BUILTINS.contains(&first) {
        return AliasExpansion::None;
    }
    let mut expanded = args.to_vec();
    let mut seen = HashSet::new();
    let mut alias_starts = Vec::new();
    // Aliases may name aliases; stop immediately on cycles and cap depth defensively.
    for _ in 0..16 {
        let name = expanded[head.subcommand_at].clone();
        if !seen.insert(name.clone()) {
            return AliasExpansion::Plain;
        }
        let Some(words) = lookup(&name) else {
            return if alias_starts.is_empty() {
                AliasExpansion::None
            } else {
                AliasExpansion::External(ExternalAlias { args: expanded, alias_starts })
            };
        };
        alias_starts.push(head.subcommand_at);
        if words.is_empty() {
            return AliasExpansion::Plain;
        }
        expanded.splice(head.subcommand_at..=head.subcommand_at, words);
        let Some(next_head) = scan_raw_head(&expanded) else {
            return AliasExpansion::Plain;
        };
        head = next_head;
        let sub = expanded[head.subcommand_at].as_str();
        if kind_of(sub) != Kind::Plain {
            return AliasExpansion::Build(Box::new(parse_cargo_args(&expanded)));
        }
        if PLAIN_BUILTINS.contains(&sub) {
            return AliasExpansion::Plain;
        }
    }
    AliasExpansion::Plain
}

#[cfg(test)]
fn expand_alias_with(
    args: &[String],
    lookup: impl FnMut(&str) -> Option<Vec<String>>,
) -> Option<CargoArgs> {
    match expand_alias_outcome_with(args, lookup) {
        AliasExpansion::Build(parsed) => Some(*parsed),
        AliasExpansion::None | AliasExpansion::External(_) | AliasExpansion::Plain => None,
    }
}

/// `args` parsed with a cargo alias (`rr = "run --release"`) replaced at its
/// raw command position before Forge flags are interpreted. Distinguishes
/// non-aliases from aliases that stay on plain Cargo so external plugin
/// dispatch never shadows a Cargo `[alias]`.
fn expand_alias_outcome(args: &[String]) -> AliasExpansion {
    let Some(initial) = scan_raw_head(args) else {
        return AliasExpansion::None;
    };
    let first = args[initial.subcommand_at].as_str();
    if kind_of(first) != Kind::Plain || PLAIN_BUILTINS.contains(&first) {
        return AliasExpansion::None;
    }
    // Most projects have no alias: cargo is only asked when one may be set.
    let dir = invocation_dir_from(initial.config_args.directory.as_deref());
    let in_env = std::env::vars_os().any(|(k, _)| k.to_str().is_some_and(|k| k.starts_with("CARGO_ALIAS_")));
    if initial.config_args.overrides.is_empty() && !in_env && !cargo_config_mentions_from(&dir, &["alias", "include"]) {
        return AliasExpansion::None;
    }
    // Cargo loads the alias table before expansion. Options introduced by
    // an alias (in particular -C) cannot change where the next one is found.
    let Ok(tc) = find_toolchain_in(initial.toolchain.as_deref(), &dir) else {
        return AliasExpansion::None;
    };
    let Ok(place) = ConfigPlace::from_config(&initial.config_args) else {
        return AliasExpansion::None;
    };
    expand_alias_outcome_with(args, |name| {
        let value =
            query_config(&tc, &initial.config_args, &place, &format!("alias.{name}")).ok()??;
        match value {
            Json::Str(s) => Some(s.split_whitespace().map(str::to_string).collect()),
            Json::Arr(items) => items
                .into_iter()
                .map(|i| match i {
                    Json::Str(s) => Some(s),
                    _ => None,
                })
                .collect(),
            _ => None,
        }
    })
}

/// What a cargo run left behind.
pub struct CargoRun {
    pub code: i32,
    /// cargo's standard output, when it was captured.
    pub stdout: String,
    /// `rustc -vV` of the toolchain that compiled.
    pub rustc_version: String,
}

fn rustc_version_at_least(version: &str, min_major: u32, min_minor: u32) -> bool {
    let Some(release) = version.lines().find_map(|l| l.strip_prefix("release: ")) else {
        return false;
    };
    let mut parts = release.split(['.', '-']);
    let Some(major) = parts.next().and_then(|s| s.parse::<u32>().ok()) else {
        return false;
    };
    let Some(minor) = parts.next().and_then(|s| s.parse::<u32>().ok()) else {
        return false;
    };
    (major, minor) >= (min_major, min_minor)
}

/// Value of `__FORGE_NO_LLD` forwarded to the wrapper on native Linux GNU hosts.
/// Returns `None` on other hosts so `FORGE_NO_LLD=1` never alters Cargo's
/// `compilation_config` digest where it has no effect. On Windows MSVC, where it
/// has one, it is forwarded as `__FORGE_LINKER=system` (see `resolve_build_linker_with`).
fn linux_gnu_no_lld_env(host: &str, rustc_version: &str, no_lld: bool) -> Option<&'static str> {
    if !no_lld || !host.ends_with("-unknown-linux-gnu") {
        return None;
    }
    // Rust 1.90 enabled `rust-lld` by default and stabilized `-Clinker-features=-lld`
    // on `x86_64-unknown-linux-gnu`; the flag remains unstable on other Linux GNU
    // targets (such as `aarch64-unknown-linux-gnu`) and on Rust < 1.90.
    if host == "x86_64-unknown-linux-gnu" && rustc_version_at_least(rustc_version, 1, 90) {
        Some("disable-rustc")
    } else {
        Some("1")
    }
}

/// Meta-flag enabling Forge's opt-in preview speedups at once (`1`, `true`, `yes`, `on`):
/// - `FORGE_FAST_NOOP=1` (direct no-op build seal)
/// - `FORGE_CGU_CACHE=1` (per-CGU function opt/codegen cache at O1+)
/// - `FORGE_LINKER=auto` (fast linker selection with automatic fallback; below `[build] linker`)
///
/// Any explicitly set individual flag (or `[build] linker` in config.toml) always wins over
/// `FORGE_TURBO`. Excluded from `wrapper::tracks_env` and stripped from Cargo's child
/// environment so flipping it never splits unrelated store keys.
pub(crate) const FORGE_TURBO_ENV: &str = "FORGE_TURBO";

/// Per-CGU O1+ function opt/codegen cache environment variable read by the plugin.
pub(crate) const FORGE_CGU_CACHE_ENV: &str = "FORGE_CGU_CACHE";

/// Parse `FORGE_TURBO`:
/// - `1`, `true`, `yes`, `on` (ASCII case-insensitive, trimmed) -> `(true, None)`
/// - `0`, `false`, `no`, `off`, empty, or unset -> `(false, None)`
/// - anything else -> `(false, Some(warning))`
pub(crate) fn parse_turbo_var(val: Option<&OsStr>) -> (bool, Option<String>) {
    let Some(raw) = val else {
        return (false, None);
    };
    let Some(s) = raw.to_str() else {
        return (
            false,
            Some("unknown FORGE_TURBO value (non-UTF-8; expected 1, true, yes, on, 0, false, no, or off); ignoring FORGE_TURBO".into()),
        );
    };
    let trimmed = s.trim();
    if trimmed.is_empty() {
        return (false, None);
    }
    match trimmed.to_ascii_lowercase().as_str() {
        "1" | "true" | "yes" | "on" => (true, None),
        "0" | "false" | "no" | "off" => (false, None),
        _ => (
            false,
            Some(format!(
                "unknown FORGE_TURBO value `{trimmed}` (expected 1, true, yes, on, 0, false, no, or off); ignoring FORGE_TURBO"
            )),
        ),
    }
}

/// Whether `FORGE_TURBO` is currently enabled in the process environment.
pub(crate) fn turbo_enabled() -> bool {
    parse_turbo_var(std::env::var_os(FORGE_TURBO_ENV).as_deref()).0
}

/// Effective `FORGE_CGU_CACHE` setting resolved by the front-end.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum CguCacheSetting {
    Off,
    On,
    Verify,
}

impl CguCacheSetting {
    pub(crate) fn as_str(self) -> &'static str {
        match self {
            Self::Off => "0",
            Self::On => "1",
            Self::Verify => "verify",
        }
    }
}

/// Source of an effective turbo-managed feature setting.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum SettingSource {
    ExplicitEnv,
    Turbo,
    Default,
}

/// Resolve effective `FORGE_CGU_CACHE` from explicit env and `FORGE_TURBO`.
/// Any explicit non-empty `FORGE_CGU_CACHE` always wins over `FORGE_TURBO`.
pub(crate) fn resolve_cgu_cache_setting(
    env_val: Option<&OsStr>,
    turbo: bool,
) -> (CguCacheSetting, SettingSource) {
    if let Some(raw) = env_val
        && raw.to_str().is_none_or(|s| !s.trim().is_empty())
    {
        let mode = match raw.to_str().map(|s| s.trim().to_ascii_lowercase()).as_deref() {
            Some("verify") => CguCacheSetting::Verify,
            Some("1" | "true" | "yes" | "on") => CguCacheSetting::On,
            _ => CguCacheSetting::Off,
        };
        return (mode, SettingSource::ExplicitEnv);
    }
    if turbo {
        (CguCacheSetting::On, SettingSource::Turbo)
    } else {
        (CguCacheSetting::Off, SettingSource::Default)
    }
}

/// Snapshot of active `FORGE_TURBO` state and per-feature overrides for `forge doctor`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct TurboStatus {
    pub enabled: bool,
    pub warning: Option<String>,
    pub fast_noop: crate::noop_seal::Mode,
    pub fast_noop_explicit: bool,
    pub cgu_cache: CguCacheSetting,
    pub cgu_cache_explicit: bool,
}

pub(crate) fn resolve_turbo_status(
    turbo_env: Option<&OsStr>,
    fast_noop_env: Option<&OsStr>,
    cgu_cache_env: Option<&OsStr>,
) -> TurboStatus {
    let (enabled, warning) = parse_turbo_var(turbo_env);
    let fast_noop_explicit = fast_noop_env.is_some_and(|v| v.to_str().is_none_or(|s| !s.trim().is_empty()));
    let fast_noop = crate::noop_seal::Mode::from_vars(fast_noop_env, turbo_env);
    let (cgu_cache, cgu_source) = resolve_cgu_cache_setting(cgu_cache_env, enabled);
    TurboStatus {
        enabled,
        warning,
        fast_noop,
        fast_noop_explicit,
        cgu_cache,
        cgu_cache_explicit: cgu_source == SettingSource::ExplicitEnv,
    }
}

pub(crate) fn describe_turbo_status() -> TurboStatus {
    let turbo = std::env::var_os(FORGE_TURBO_ENV);
    let fast_noop = std::env::var_os(crate::noop_seal::FORGE_FAST_NOOP_ENV);
    let cgu_cache = std::env::var_os(FORGE_CGU_CACHE_ENV);
    resolve_turbo_status(turbo.as_deref(), fast_noop.as_deref(), cgu_cache.as_deref())
}

/// Where the active linker setting came from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum LinkerSource {
    EnvForgeLinker,
    EnvForgeNoLld,
    Config,
    Turbo,
    Default,
}

impl LinkerSource {
    pub(crate) fn label(self) -> &'static str {
        match self {
            Self::EnvForgeLinker => "FORGE_LINKER",
            Self::EnvForgeNoLld => "FORGE_NO_LLD=1",
            Self::Config => "[build] linker in config.toml",
            Self::Turbo => "FORGE_TURBO",
            Self::Default => "default",
        }
    }
}

/// Resolved linker configuration for one build (and for `forge doctor`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct ResolvedLinker {
    /// Value for `__FORGE_LINKER` forwarded to the wrapper, if non-default.
    pub env_linker: Option<String>,
    /// Value for `__FORGE_NO_LLD` forwarded to the wrapper on Linux GNU `system`.
    pub env_no_lld: Option<&'static str>,
    /// One-time actionable warning (missing explicit external linker, unsupported host, or invalid value).
    pub warning: Option<String>,
    /// Short active linker kind for display (`wild`, `mold`, `lld`, `system`, `link.exe`, `ld-prime`).
    pub active_kind: &'static str,
    /// Sanitized version string for external linkers (`wild` / `mold`), if probed.
    pub version: Option<String>,
    /// Resolved executable path (external linker binary or bundled `rust-lld`), if known.
    pub path: Option<PathBuf>,
    /// Where the active preference came from.
    pub source: LinkerSource,
}

/// Resolve the user's linker preference with precedence:
/// `FORGE_LINKER` env > `FORGE_NO_LLD=1` env (`system`) > `[build] linker` in `$FORGE_HOME/config.toml` > `FORGE_TURBO` (`auto`) > host default.
fn resolve_linker_setting(
    env_linker: Option<&str>,
    env_no_lld: bool,
    config_linker: Result<Option<String>, String>,
    turbo: bool,
) -> (Option<crate::wrapper::LinkerPreference>, Option<String>, LinkerSource) {
    use crate::wrapper::LinkerPreference;
    let mut warning = None;
    if let Some(raw) = env_linker.map(str::trim).filter(|s| !s.is_empty()) {
        if let Some(pref) = LinkerPreference::parse(raw) {
            return (Some(pref), None, LinkerSource::EnvForgeLinker);
        }
        warning = Some(format!(
            "unknown FORGE_LINKER value `{raw}` (expected auto, wild, mold, lld, or system); ignoring FORGE_LINKER"
        ));
    }
    if env_no_lld {
        return (Some(LinkerPreference::System), warning, LinkerSource::EnvForgeNoLld);
    }
    match config_linker {
        Ok(Some(raw)) if !raw.trim().is_empty() => {
            let trimmed = raw.trim();
            match LinkerPreference::parse(trimmed) {
                Some(pref) => return (Some(pref), warning, LinkerSource::Config),
                None => {
                    let cfg_warn = format!(
                        "unknown [build] linker value `{trimmed}` in config.toml (expected auto, wild, mold, lld, or system); ignoring [build] linker"
                    );
                    warning = warning.or(Some(cfg_warn));
                }
            }
        }
        Ok(_) => {}
        Err(why) => {
            let cfg_warn = format!("ignoring invalid [build] in config.toml ({why})");
            warning = warning.or(Some(cfg_warn));
        }
    }
    if turbo {
        (Some(LinkerPreference::Auto), warning, LinkerSource::Turbo)
    } else {
        (None, warning, LinkerSource::Default)
    }
}

/// Does `FORGE_HOST_LINKER` keep the configured linker for build scripts and
/// proc-macros, and what to say about a value Forge does not know? Only Windows
/// MSVC hosts change that linker: elsewhere the variable does nothing, and must
/// not change what cargo records.
fn resolve_keep_host_linker(host: &str, raw: Option<&str>) -> (bool, Option<String>) {
    let Some(raw) = raw.filter(|_| host.ends_with("-pc-windows-msvc")) else { return (false, None) };
    match crate::wrapper::parse_keep_host_linker(raw) {
        Some(keep) => (keep, None),
        None => (
            false,
            Some(format!("unknown FORGE_HOST_LINKER value `{}` (expected keep or auto); ignoring FORGE_HOST_LINKER", raw.trim())),
        ),
    }
}

/// Find the first executable file named `name` in absolute `path_env` entries,
/// returning its canonical path when available. Non-absolute entries (such as
/// `.` or empty `PATH` segments) are skipped so an untrusted repository
/// checkout cannot shadow `wild` or `mold`.
fn find_executable_on_path(path_env: Option<&OsStr>, name: &str) -> Option<PathBuf> {
    let path_env = path_env?;
    let file_name = if cfg!(windows) && !name.ends_with(std::env::consts::EXE_SUFFIX) {
        format!("{name}{}", std::env::consts::EXE_SUFFIX)
    } else {
        name.to_string()
    };
    for dir in std::env::split_paths(path_env) {
        if !dir.is_absolute() {
            continue;
        }
        let candidate = dir.join(&file_name);
        let Ok(md) = fs::metadata(&candidate) else {
            continue;
        };
        if !md.is_file() {
            continue;
        }
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            if md.permissions().mode() & 0o111 == 0 {
                continue;
            }
        }
        return Some(fs::canonicalize(&candidate).unwrap_or(candidate));
    }
    None
}

/// Sanitize `<linker> --version` output to a single clean, bounded line safe
/// for tab-separated environment transport and cache keys.
fn sanitize_linker_version(raw: &str) -> Option<String> {
    const MAX_LEN: usize = 128;
    let first_line = raw.lines().map(str::trim).find(|l| !l.is_empty())?;
    let mut out = String::with_capacity(first_line.len().min(MAX_LEN));
    let mut prev_space = false;
    for ch in first_line.chars() {
        if out.chars().count() >= MAX_LEN {
            break;
        }
        if ch.is_control() || ch == '\t' || ch == ' ' {
            if !prev_space && !out.is_empty() {
                out.push(' ');
                prev_space = true;
            }
        } else {
            out.push(ch);
            prev_space = false;
        }
    }
    let trimmed = out.trim();
    (!trimmed.is_empty()).then(|| trimmed.to_string())
}

fn probe_external_linker_version(bin: &Path) -> Result<String, String> {
    let mut cmd = Command::new(bin);
    cmd.arg("--version").stdin(Stdio::null());
    let out = crate::child::output(&mut cmd).map_err(|e| format!("failed to run `{}`: {e}", bin.display()))?;
    if !out.status.success() {
        return Err(format!("`{} --version` exited with {}", bin.display(), out.status));
    }
    let stdout = String::from_utf8_lossy(&out.stdout);
    let stderr = String::from_utf8_lossy(&out.stderr);
    sanitize_linker_version(&stdout)
        .or_else(|| sanitize_linker_version(&stderr))
        .ok_or_else(|| format!("`{} --version` produced empty version output", bin.display()))
}

#[cfg(unix)]
static SHIM_TMP_SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Create or verify `$FORGE_HOME/linkers/<kind>-<hash>/ld -> <canonical_bin>`
/// using an atomic temp symlink + rename so concurrent builds never race.
fn ensure_linker_shim(
    forge_home: &Path,
    kind: crate::wrapper::ExternalLinkerKind,
    canonical_bin: &Path,
    version: &str,
) -> Result<PathBuf, String> {
    let mut h = Hasher::derive_key("forge linker shim v1");
    h.field(kind.as_str());
    h.field(canonical_bin.to_string_lossy().as_ref());
    h.field(version);
    let shim_dir = forge_home.join("linkers").join(format!("{}-{}", kind.as_str(), &h.hex()[..24]));
    let dir_str = shim_dir
        .to_str()
        .ok_or_else(|| format!("linker shim directory {} is not valid UTF-8", shim_dir.display()))?;
    if dir_str.contains(['\t', '\n', '\r', '\0']) {
        return Err(format!("linker shim directory {} contains control characters", shim_dir.display()));
    }
    #[cfg(unix)]
    {
        let ld_path = shim_dir.join("ld");
        if fs::read_link(&ld_path).is_ok_and(|target| target == canonical_bin) {
            return Ok(shim_dir);
        }
        store::create_private_dir_all(&shim_dir)
            .map_err(|e| format!("cannot create {}: {e}", shim_dir.display()))?;
        let seq = SHIM_TMP_SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let tmp = shim_dir.join(format!(".ld.tmp-{}-{seq}", std::process::id()));
        let _ = fs::remove_file(&tmp);
        std::os::unix::fs::symlink(canonical_bin, &tmp)
            .map_err(|e| format!("cannot symlink {} -> {}: {e}", tmp.display(), canonical_bin.display()))?;
        if let Err(e) = fs::rename(&tmp, &ld_path) {
            let _ = fs::remove_file(&tmp);
            return Err(format!("cannot install {}: {e}", ld_path.display()));
        }
        Ok(shim_dir)
    }
    #[cfg(not(unix))]
    {
        let _ = (canonical_bin, version, shim_dir);
        Err("external Linux linker shims are only supported on Unix".to_string())
    }
}

fn try_resolve_external_linux_linker(
    kind: crate::wrapper::ExternalLinkerKind,
    forge_home: &Path,
    path_env: Option<&OsStr>,
    disable_rustc_lld: bool,
    create_shim: bool,
) -> Result<(PathBuf, String, Option<String>), String> {
    let bin = find_executable_on_path(path_env, kind.as_str())
        .ok_or_else(|| format!("`{}` was not found on PATH", kind.as_str()))?;
    let version = probe_external_linker_version(&bin)?;
    let env_val = if create_shim {
        let shim_dir = ensure_linker_shim(forge_home, kind, &bin, &version)?;
        crate::wrapper::ForgeLinker::External { kind, shim_dir, version: version.clone(), disable_rustc_lld }.encode_env()
    } else {
        None
    };
    Ok((bin, version, env_val))
}

#[allow(clippy::too_many_arguments)]
fn resolve_build_linker_with(
    host: &str,
    rustc_version: &str,
    sysroot: Option<&Path>,
    forge_home: &Path,
    path_env: Option<&OsStr>,
    env_linker: Option<&str>,
    env_no_lld: bool,
    config_linker: Result<Option<String>, String>,
    turbo: bool,
    create_shim: bool,
) -> ResolvedLinker {
    use crate::wrapper::{ExternalLinkerKind, ForgeLinker, LinkerPreference};
    let (pref, mut warning, source) = resolve_linker_setting(env_linker, env_no_lld, config_linker, turbo);

    if host.ends_with("-unknown-linux-gnu") {
        let disable_rustc_lld = host == "x86_64-unknown-linux-gnu" && rustc_version_at_least(rustc_version, 1, 90);
        let bundled_lld = sysroot.and_then(|s| crate::wrapper::bundled_linux_lld_path(s, host));
        let default_lld = |warning: Option<String>, source: LinkerSource| ResolvedLinker {
            env_linker: None,
            env_no_lld: None,
            warning,
            active_kind: "lld",
            version: None,
            path: bundled_lld.clone(),
            source,
        };
        return match pref.unwrap_or(LinkerPreference::Lld) {
            LinkerPreference::Lld => default_lld(warning, source),
            LinkerPreference::System => ResolvedLinker {
                env_linker: None,
                env_no_lld: linux_gnu_no_lld_env(host, rustc_version, true),
                warning,
                active_kind: "system",
                version: None,
                path: None,
                source,
            },
            LinkerPreference::Auto => {
                for kind in [ExternalLinkerKind::Wild, ExternalLinkerKind::Mold] {
                    if let Ok((bin, version, env_linker)) =
                        try_resolve_external_linux_linker(kind, forge_home, path_env, disable_rustc_lld, create_shim)
                    {
                        return ResolvedLinker {
                            env_linker,
                            env_no_lld: None,
                            warning,
                            active_kind: kind.as_str(),
                            version: Some(version),
                            path: Some(bin),
                            source,
                        };
                    }
                }
                default_lld(warning, source)
            }
            LinkerPreference::Wild | LinkerPreference::Mold => {
                let kind = if pref == Some(LinkerPreference::Wild) {
                    ExternalLinkerKind::Wild
                } else {
                    ExternalLinkerKind::Mold
                };
                match try_resolve_external_linux_linker(kind, forge_home, path_env, disable_rustc_lld, create_shim) {
                    Ok((bin, version, env_linker)) => ResolvedLinker {
                        env_linker,
                        env_no_lld: None,
                        warning,
                        active_kind: kind.as_str(),
                        version: Some(version),
                        path: Some(bin),
                        source,
                    },
                    Err(reason) => {
                        let name = kind.as_str();
                        warning = Some(format!(
                            "FORGE_LINKER={name} requested, but {reason} (install {name} or use FORGE_LINKER=auto|lld); falling back to rust-lld"
                        ));
                        default_lld(warning, source)
                    }
                }
            }
        };
    }

    if host.ends_with("-pc-windows-msvc") {
        let bundled_lld = sysroot.and_then(|s| crate::wrapper::bundled_windows_rust_lld_path(s, host));
        return match pref {
            Some(LinkerPreference::Lld) => ResolvedLinker {
                env_linker: ForgeLinker::Lld.encode_env(),
                env_no_lld: None,
                warning,
                active_kind: "lld",
                version: None,
                path: bundled_lld,
                source,
            },
            Some(kind @ (LinkerPreference::Wild | LinkerPreference::Mold)) => ResolvedLinker {
                env_linker: None,
                env_no_lld: None,
                warning: Some(format!(
                    "FORGE_LINKER={} is only supported on Linux GNU hosts; using default link.exe",
                    kind.as_str()
                )),
                active_kind: "link.exe",
                version: None,
                path: None,
                source,
            },
            // The wrapper then leaves the linker of build scripts and
            // proc-macros alone too (`FORGE_HOST_LINKER`).
            Some(LinkerPreference::System) => ResolvedLinker {
                env_linker: ForgeLinker::System { disable_rustc_lld: false }.encode_env(),
                env_no_lld: None,
                warning,
                active_kind: "link.exe",
                version: None,
                path: None,
                source,
            },
            None | Some(LinkerPreference::Auto) => ResolvedLinker {
                env_linker: None,
                env_no_lld: None,
                warning,
                active_kind: "link.exe",
                version: None,
                path: None,
                source,
            },
        };
    }

    let active_kind = if host.ends_with("-apple-darwin") { "ld-prime" } else { "system" };
    if let Some(kind @ (LinkerPreference::Wild | LinkerPreference::Mold)) = pref {
        warning = Some(format!(
            "FORGE_LINKER={} is only supported on Linux GNU hosts; using default {active_kind}",
            kind.as_str()
        ));
    }
    ResolvedLinker {
        env_linker: None,
        env_no_lld: None,
        warning,
        active_kind,
        version: None,
        path: None,
        source,
    }
}

/// Non-mutating active linker description for `forge doctor`.
pub(crate) fn describe_active_linker(host: &str, rustc_version: &str, sysroot: Option<&Path>) -> ResolvedLinker {
    let forge_home = store::forge_home();
    let env_linker = std::env::var("FORGE_LINKER").ok();
    let env_no_lld = std::env::var_os("FORGE_NO_LLD").is_some_and(|v| !v.is_empty() && v != "0");
    let config_linker = store::load_trusted_build_linker(&forge_home);
    let path_env = std::env::var_os("PATH");
    let turbo = turbo_enabled();
    resolve_build_linker_with(
        host,
        rustc_version,
        sysroot,
        &forge_home,
        path_env.as_deref(),
        env_linker.as_deref(),
        env_no_lld,
        config_linker,
        turbo,
        false,
    )
}

/// Settings added by the wrapper are invisible to Cargo's command-line
/// fingerprint. The wrapper records a digest of them as an environment
/// dependency in every successful compilation's dep-info, including store
/// hits: the digest of the unit's scope (`wrapper::ConfigScope`), so that
/// cargo compiles a unit again when a setting it depends on changes, and
/// only then.
///
/// - Target code depends on all of them.
/// - The host code LLVM compiles in a Forge build (proc-macros; the build
///   scripts and host libraries of a cross or `panic = "abort"` build)
///   depends on what makes it host code (`__FORGE_UNWIND`, `__FORGE_CROSS`,
///   `__FORGE_HOST_MACROS`) and on what LLVM is told: not on the plugin, nor
///   on its settings (`FORGE_LTO`, `FORGE_LAZY_LIBS`, ...). A new plugin, or
///   a build that goes on with whole libraries, leaves it alone.
/// - A unit that only writes metadata depends on what changes the paths in
///   it, whoever generates the code of the build.
///
/// `__FORGE_CROSS` (a build with `--target` for another machine) only
/// changes the ids of the units it can give to another backend
/// (`cross_moves`), so that a build for this machine and a cross build
/// share their host code in one target directory, as plain cargo's do.
fn compilation_config<'a>(
    scope: ConfigScope,
    inherited: impl Iterator<Item = (OsString, OsString)>,
    overrides: impl Iterator<Item = (&'a OsStr, Option<&'a OsStr>)>,
) -> String {
    // Not `__FORGE_THREADS`: what rustc compiles with another number of
    // front-end threads is as good (the option is UNTRACKED there), and the
    // power mode sets it. A laptop that is unplugged does not build
    // everything again.
    // `settings` are always hashed. `options` only when the option is on:
    // the id of a build without it is what it always was.
    // `__FORGE_NO_LLVM_FALLBACK`: cargo must compile again what an earlier
    // build may have given to LLVM.
    // `plugin`: the `FORGE_*` settings the plugin reads.
    let (context, settings, options, plugin): (&str, &[&str], &[&str], bool) = match scope {
        ConfigScope::Target => (
            "forge store v2 cargo config",
            &["__FORGE_BACKEND_ID", "__FORGE_UNWIND", "__FORGE_CROSS"],
            &["__FORGE_HOST_MACROS", "__FORGE_RELOCATE", "__FORGE_EAGER_CRATES", "__FORGE_NO_LLD", "__FORGE_LINKER", "__FORGE_HOST_LINKER", "__FORGE_NO_LLVM_FALLBACK", "__FORGE_DEV_DYLIB",
              crate::wrapper::PGO_USE_ID_ENV, crate::wrapper::PGO_HOST_ENV],
            true,
        ),
        ConfigScope::Host => (
            "forge store v2 cargo host config",
            &["__FORGE_UNWIND", "__FORGE_CROSS"],
            &["__FORGE_HOST_MACROS", "__FORGE_RELOCATE", "__FORGE_NO_LLD", "__FORGE_LINKER", "__FORGE_HOST_LINKER"],
            false,
        ),
        ConfigScope::Check => ("forge store v2 cargo check config", &[], &["__FORGE_RELOCATE"], false),
    };
    let codegen = |name: &str| {
        name != FORGE_TRACE_ENV
            && name != crate::noop_seal::FORGE_FAST_NOOP_ENV
            && name != FORGE_TURBO_ENV
            && name != FORGE_CGU_CACHE_ENV
            && ((plugin && name.starts_with("FORGE_")) || name.ends_with("_DEPLOYMENT_TARGET"))
            && crate::wrapper::tracks_env(name)
    };
    let keep = |name: &str| settings.contains(&name) || options.contains(&name) || codegen(name);
    let mut vars: BTreeMap<String, OsString> = inherited.filter_map(|(name, value)| {
        let name = name.into_string().ok().filter(|name| keep(name))?;
        Some((name, value))
    }).collect();
    for (name, value) in overrides {
        let Some(name) = name.to_str().filter(|name| keep(name)) else { continue };
        if let Some(value) = value {
            vars.insert(name.to_owned(), value.to_owned());
        } else {
            vars.remove(name);
        }
    }
    let set = |name: &str| vars.get(name).is_some_and(|v| !v.is_empty());
    let cross = cross_moves(scope, set("__FORGE_UNWIND"), set("__FORGE_HOST_MACROS"));
    let mut h = Hasher::derive_key(context);
    for &name in settings {
        h.field(name);
        // Where a cross build changes nothing, it has the id of a build
        // for this machine, which keeps the one it always had.
        let value = vars.get(name).and_then(|v| v.to_str()).unwrap_or_default();
        h.field(if name == "__FORGE_CROSS" && !cross { "" } else { value });
    }
    for &name in options {
        if let Some(value) = vars.get(name).and_then(|v| v.to_str()) {
            h.field(name);
            h.field(value);
        }
    }
    for (name, value) in vars {
        if codegen(&name) && let Some(value) = value.to_str() {
            h.field(name);
            h.field(value);
        }
    }
    h.hex()
}

/// Can `__FORGE_CROSS` give a unit of this scope to another backend? Does
/// it change the scope's configuration id (`compilation_config`)?
///
/// Cargo compiles the proc-macros, the build scripts and the libraries
/// they link for this machine, without `--target`, in both builds, and
/// they are the same units. Only in an unwinding build does a cross build
/// change their side (`wrapper::Invocation::target_code`): the libraries
/// and build scripts are target code in a build for this machine, and host
/// code in a cross build. The proc-macros are host code in both, and so is
/// all that both builds of a `panic = "abort"` build have in common (target
/// code has `-C panic=abort`, which cargo never gives host code).
///
/// - Host scope (LLVM's host code): a library or build script that LLVM
///   compiled in a cross build is target code in a build for this machine,
///   and must be compiled again by Forge.
/// - Target scope (Forge's units): without `--host-macros`, a cross build
///   gives the libraries back to LLVM. With the option, Forge compiles them
///   and the proc-macros in both builds. A build script Forge compiled for
///   this machine is the same program for a cross build (which would
///   compile it with LLVM), and the cross build keeps it, as a Forge build
///   keeps the host code plain cargo compiled with LLVM.
/// - Check scope: no backend sees it.
fn cross_moves(scope: ConfigScope, unwinds: bool, host_macros: bool) -> bool {
    match scope {
        ConfigScope::Target => unwinds && !host_macros,
        ConfigScope::Host => unwinds,
        ConfigScope::Check => false,
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum RlibRoots {
    Library,
    Examples,
    LibraryAndExamples,
}

/// Fast check of whether a single package manifest unambiguously publishes an
/// rlib/lib target without invoking `cargo metadata`.
fn manifest_package_publishes_rlib(pkg_dir: &Path, doc: &toml_edit::Document<String>) -> Option<bool> {
    let pkg = doc.get("package")?.as_table()?;
    if let Some(lib) = doc.get("lib") {
        let lib = lib.as_table()?;
        if lib.get("required-features").is_some() {
            return None;
        }
        if lib.get("proc-macro").and_then(|v| v.as_bool()) == Some(true) {
            return Some(false);
        }
        let crate_types = lib.get("crate-type").or_else(|| lib.get("crate_type"));
        return match crate_types {
            None => Some(true),
            Some(item) => {
                let arr = item.as_array()?;
                let mut publishes = false;
                for v in arr {
                    let s = v.as_str()?;
                    if s == "lib" || s == "rlib" {
                        publishes = true;
                    }
                }
                Some(publishes)
            }
        };
    }
    let autolib = pkg.get("autolib").and_then(|v| v.as_bool()) != Some(false);
    Some(autolib && pkg_dir.join("src/lib.rs").is_file())
}

fn manifest_has_path_dep_outside(pkg_dir: &Path, doc: &toml_edit::Document<String>, known: &HashSet<PathBuf>) -> bool {
    let has_outside = |table: &toml_edit::Table| -> bool {
        table.iter().any(|(_, item)| {
            let Some(path) = item.get("path").and_then(|v| v.as_str()) else { return false };
            let dep_dir = pkg_dir.join(path);
            if known.contains(&dep_dir) {
                return false;
            }
            dep_dir.canonicalize().ok().is_none_or(|c| !known.contains(&c))
        })
    };
    for key in ["dependencies", "dev-dependencies", "build-dependencies"] {
        if let Some(t) = doc.get(key).and_then(|v| v.as_table()) && has_outside(t) {
            return true;
        }
    }
    if let Some(ws_deps) = doc.get("workspace").and_then(|w| w.get("dependencies")).and_then(|v| v.as_table())
        && has_outside(ws_deps)
    {
        return true;
    }
    if let Some(targets) = doc.get("target").and_then(|v| v.as_table()) {
        for (_, target) in targets.iter() {
            let Some(target) = target.as_table() else { continue };
            for key in ["dependencies", "dev-dependencies", "build-dependencies"] {
                if let Some(t) = target.get(key).and_then(|v| v.as_table()) && has_outside(t) {
                    return true;
                }
            }
        }
    }
    false
}

/// Fast local check for common `[lib]`, `-p <pkg>`, and `--workspace` /
/// virtual-workspace manifests to avoid spawning `cargo metadata --no-deps --offline`.
/// Returns `None` whenever the manifest uses features, excludes, implicit
/// path-dependency members, or globs that Cargo itself should resolve.
fn fast_workspace_rlib_selection(dir: &Path, workspace: bool, packages: &[&str]) -> Option<bool> {
    if packages.iter().any(|p| p.contains(['*', '?', '[', '@', ':', '/', '#'])) {
        return None;
    }
    let doc = read_manifest(dir)?;
    let ws = doc.get("workspace").and_then(|w| w.as_table());
    if let Some(exclude) = ws.and_then(|w| w.get("exclude"))
        && !exclude.as_array()?.is_empty()
    {
        return None;
    }
    let wanted: HashSet<&str> = packages.iter().copied().collect();
    if wanted.is_empty() {
        if !workspace && doc.get("package").is_some() && ws.is_none_or(|w| w.get("default-members").is_none()) {
            return manifest_package_publishes_rlib(dir, &doc);
        }
    } else if ws.is_none() {
        if wanted.len() == 1
            && let Some(name) = doc.get("package").and_then(|p| p.get("name")).and_then(|n| n.as_str())
            && wanted.contains(name)
        {
            return manifest_package_publishes_rlib(dir, &doc);
        }
        return None;
    }
    let ws = ws?;
    if wanted.is_empty() && !workspace && (doc.get("package").is_some() || ws.get("default-members").is_some()) {
        return None;
    }
    let members = ws.get("members")?.as_array()?;
    let mut member_dirs: Vec<PathBuf> = Vec::new();
    let mut seen_dirs: HashSet<PathBuf> = HashSet::new();
    let mut push_dir = |p: PathBuf| {
        if let Ok(canon) = p.canonicalize() {
            if seen_dirs.insert(canon) {
                seen_dirs.insert(p.clone());
                member_dirs.push(p);
            }
        } else if seen_dirs.insert(p.clone()) {
            member_dirs.push(p);
        }
    };
    if doc.get("package").is_some() {
        push_dir(dir.to_path_buf());
    }
    let mut complete = true;
    for item in members {
        let pat = item.as_str()?.trim_end_matches('/');
        if pat.is_empty() || pat == "." {
            push_dir(dir.to_path_buf());
        } else if !pat.contains(['*', '?', '[']) {
            let mdir = dir.join(pat);
            if !mdir.join("Cargo.toml").is_file() {
                return None;
            }
            push_dir(mdir);
        } else if let Some(prefix) = pat.strip_suffix("/*")
            && !prefix.contains(['*', '?', '['])
        {
            let Ok(entries) = fs::read_dir(dir.join(prefix)) else {
                return None;
            };
            for entry in entries {
                let Ok(entry) = entry else { return None };
                let path = entry.path();
                if !path.is_dir() {
                    continue;
                }
                if entry.file_name().to_str().is_none() {
                    complete = false;
                    continue;
                }
                if path.join("Cargo.toml").is_file() {
                    push_dir(path);
                }
            }
        } else {
            complete = false;
        }
    }
    let mut matched: HashSet<String> = HashSet::new();
    let mut publishes = false;
    let mut inspected: Vec<(PathBuf, toml_edit::Document<String>)> = Vec::new();
    let mut any_unknown = false;
    for mdir in member_dirs {
        let Some(mdoc) = read_manifest(&mdir) else {
            complete = false;
            continue;
        };
        if mdir != dir && mdoc.contains_key("workspace") {
            complete = false;
            continue;
        }
        let Some(name) = mdoc.get("package").and_then(|p| p.get("name")).and_then(|n| n.as_str()) else {
            complete = false;
            continue;
        };
        if !wanted.is_empty() {
            if !wanted.contains(name) {
                continue;
            }
            matched.insert(name.to_owned());
            match manifest_package_publishes_rlib(&mdir, &mdoc) {
                Some(true) => publishes = true,
                Some(false) => {}
                None => return None,
            }
            if matched.len() == wanted.len() {
                return Some(publishes);
            }
        } else {
            match manifest_package_publishes_rlib(&mdir, &mdoc) {
                Some(true) => return Some(true),
                Some(false) => inspected.push((mdir, mdoc)),
                None => any_unknown = true,
            }
        }
    }
    if !wanted.is_empty() {
        return (matched.len() == wanted.len()).then_some(publishes);
    }
    if !complete || any_unknown {
        return None;
    }
    if manifest_has_path_dep_outside(dir, &doc, &seen_dirs)
        || inspected.iter().any(|(mdir, mdoc)| manifest_has_path_dep_outside(mdir, mdoc, &seen_dirs))
    {
        return None;
    }
    Some(false)
}

/// Cargo's local metadata already contains the selected workspace's packages,
/// default members and target kinds. Asking for --no-deps leaves registry
/// access, lockfile resolution and downloads to the actual build.
fn workspace_rlib_selection(tc: &Toolchain, dir: &Path, overrides: &[String], workspace: bool, packages: &[&str], roots: RlibRoots) -> Option<bool> {
    if workspace && !packages.is_empty() {
        return None;
    }
    if overrides.is_empty() && roots == RlibRoots::Library
        && let Some(publishes) = fast_workspace_rlib_selection(dir, workspace, packages)
    {
        return Some(publishes);
    }
    let metadata = workspace_metadata(tc, &dir.join("Cargo.toml"), overrides).ok()?;
    metadata_publishes_rlib(&metadata, workspace, packages, roots)
}

pub(crate) fn workspace_metadata(tc: &Toolchain, manifest: &Path, overrides: &[String]) -> Result<serde_json::Value, String> {
    let mut query = Command::new(&tc.cargo);
    for value in overrides {
        query.arg("--config").arg(value);
    }
    query
        .env("RUSTC", &tc.rustc)
        .args(["metadata", "--format-version=1", "--no-deps", "--offline", "--manifest-path"])
        .arg(manifest);
    let output = crate::child::output(&mut query).map_err(|e| format!("cargo metadata: {e}"))?;
    if !output.status.success() {
        return Err(format!("cargo metadata: {}", String::from_utf8_lossy(&output.stderr).trim()));
    }
    serde_json::from_slice(&output.stdout).map_err(|e| format!("cargo metadata: {e}"))
}

fn metadata_publishes_rlib(metadata: &serde_json::Value, workspace: bool, packages: &[&str], roots: RlibRoots) -> Option<bool> {
    let defaults = metadata["workspace_default_members"].as_array()?;
    let defaults: HashSet<_> = if !workspace && packages.is_empty() {
        defaults.iter().filter_map(|id| id.as_str()).collect()
    } else {
        HashSet::new()
    };
    let packages: HashSet<_> = packages.iter().copied().collect();
    let mut matched = HashSet::new();
    let mut publishes = false;
    for package in metadata["packages"].as_array()? {
        let name = package["name"].as_str()?;
        if !packages.is_empty() {
            if !packages.contains(&name) {
                continue;
            }
            matched.insert(name);
        } else if !workspace && !package["id"].as_str().is_some_and(|id| defaults.contains(id)) {
            continue;
        }
        for target in package["targets"].as_array()? {
            let kinds = target["kind"].as_array()?;
            if roots != RlibRoots::Library && kinds.iter().any(|k| k == "example")
                && target["crate_types"].as_array()?.iter().any(|ty| ty == "lib" || ty == "rlib")
            {
                // Cargo resolves example names, globs and required features.
                return None;
            }
            if roots != RlibRoots::Examples && kinds.iter().any(|k| k == "lib" || k == "rlib") {
                if target.get("required-features").is_some_and(|f| f.as_array().is_none_or(|a| !a.is_empty())) {
                    return None;
                }
                publishes = true;
            }
        }
    }
    // Globs, package IDs and non-workspace packages need Cargo's full selector.
    (packages.len() == matched.len()).then_some(publishes)
}

/// Decide simple root selections from the local manifest. A unit-graph
/// query would resolve the registry and download packages before the actual
/// build, even when its only question is whether src/lib.rs is a root.
fn local_rlib_selection(args: &[String], dir: &Path, manifest: Option<&toml_edit::Document<String>>, workspace_selection: impl FnOnce(bool, &[&str], RlibRoots) -> Option<bool>) -> Option<bool> {
    let mut args = args.iter().map(String::as_str);
    let mut executable_roots = false;
    let mut examples = false;
    let mut configured = false;
    let mut lib = false;
    let mut packages = Vec::new();
    let mut workspace = false;
    while let Some(arg) = args.next() {
        let (flag, inline) = arg.split_once('=').map_or((arg, None), |(k, v)| (k, Some(v)));
        let mut value = || inline.or_else(|| args.next());
        match flag {
            "build" | "b" | "--release" | "-r" | "--locked" | "--offline" | "--frozen" | "--quiet" | "-q"
            | "--all-features" | "--no-default-features" | "--verbose" | "-v" | "-vv"
            | "--keep-going" | "--ignore-rust-version" | "--timings" | "--future-incompat-report" if inline.is_none() => {}
            "--target" | "--target-dir" | "--jobs" | "-j" | "--features" | "-F" | "--profile" | "--message-format" | "--color"
                if value().is_some() => {}
            "--manifest-path" if Path::new(value()?).file_name()? == "Cargo.toml" => {}
            "--config" if value().is_some() => configured = true,
            // Cargo builds test and bench roots in test mode (including the
            // library harness). None publishes a standalone library.
            "--bins" | "--tests" | "--benches" if inline.is_none() => executable_roots = true,
            "--bin" | "--test" | "--bench" if value().is_some() => executable_roots = true,
            "--lib" if inline.is_none() => lib = true,
            "--examples" if inline.is_none() => examples = true,
            "--example" if value().is_some() => examples = true,
            "--all-targets" if inline.is_none() => { lib = true; examples = true; }
            "-p" | "--package" => packages.push(value()?),
            "--workspace" | "--all" if inline.is_none() => workspace = true,
            _ if arg.starts_with("-j") && arg.len() > 2 && arg[2..].bytes().all(|c| c.is_ascii_digit()) => {}
            // Short flags with an attached value, as Cargo accepts them.
            _ if arg.starts_with("-p") && arg.len() > 2 => packages.push(&arg[2..]),
            _ if arg.starts_with("-F") && arg.len() > 2 => {}
            _ => return None,
        }
    }
    if examples {
        let roots = if lib { RlibRoots::LibraryAndExamples } else { RlibRoots::Examples };
        return workspace_selection(workspace, &packages, roots);
    }
    if executable_roots && !lib {
        return Some(false);
    }
    // A command-line config can change Cargo's workspace interpretation.
    // Let Cargo read it from the original invocation directory.
    if configured || workspace || !packages.is_empty() {
        return workspace_selection(workspace, &packages, RlibRoots::Library);
    }
    let doc = manifest?;
    let package = doc.get("package").and_then(|p| p.as_table());
    if package.is_none() || doc.contains_key("lib") || doc.get("workspace").is_some_and(|w| w.get("default-members").is_some()) {
        return workspace_selection(false, &[], RlibRoots::Library);
    }
    let package = package?;
    let implicit = package.get("autolib").and_then(|v| v.as_bool()) != Some(false) && dir.join("src/lib.rs").is_file();
    Some(implicit)
}

/// The options of `check`, `clippy`, `doc` and `fix` that `build` does not
/// take. None has a value, and none selects a package or a target.
const CHECK_ONLY_FLAGS: &[&str] = &[
    "--no-deps", "--fix", "--allow-dirty", "--allow-staged", "--allow-no-vcs", "--broken-code", "--edition", "--edition-idioms",
    "--document-private-items", "--open",
];

/// The `cargo build` of what a `cargo check`, `clippy`, `doc` or `fix`
/// command line selects: the same packages and targets, without the options
/// `build` does not take, and without the arguments after `--`, which are
/// clippy's.
fn build_of_check(args: &[String], subcommand_at: usize) -> Vec<String> {
    let end = args.iter().position(|a| a == "--").unwrap_or(args.len());
    let mut build = Vec::with_capacity(end);
    for (i, arg) in args[..end].iter().enumerate() {
        if i == subcommand_at {
            build.push("build".to_owned());
        } else if i < subcommand_at || !CHECK_ONLY_FLAGS.contains(&arg.as_str()) {
            build.push(arg.clone());
        }
    }
    build
}

/// Cargo can publish an rlib for use by plain rustc. Its whole dependency
/// closure needs native objects, including when Cargo reuses a dependency
/// from a previous executable build. Ask Cargo which targets it selected:
/// a workspace's default members and explicit package/target selectors can
/// both change the answer without changing any compiler arguments.
///
/// `check`, `clippy`, `doc` and `fix` publish nothing, and are asked what
/// the build of the same selection publishes: their host code is that
/// build's, compiled with its settings (see `choose_backend`).
fn publishes_rlib(parsed: &CargoArgs, toolchain: &Toolchain, dir: &Path, manifest: Option<&toml_edit::Document<String>>) -> bool {
    let build;
    let args = match parsed.subcommand.as_deref() {
        Some("rustc") => return true, // arbitrary trailing rustc arguments
        Some("b" | "build") => &parsed.cargo,
        Some("c" | "check" | "clippy" | "d" | "doc" | "fix") => {
            build = build_of_check(&parsed.cargo, parsed.subcommand_at);
            &build
        }
        _ => return false,
    };
    if let Some(publishes) = local_rlib_selection(args, dir, manifest, |all, names, roots| workspace_rlib_selection(toolchain, dir, &parsed.config_args.overrides, all, names, roots)) {
        return publishes;
    }
    let mut query = Command::new(&toolchain.cargo);
    if !toolchain.nightly() {
        query.env("RUSTC_BOOTSTRAP", "1");
    }
    query.env("RUSTC", &toolchain.rustc).args(args).args(["-Zunstable-options", "--unit-graph"]);
    let graph = crate::child::output(&mut query);
    let roots_publish = || -> Option<bool> {
        let output = graph.ok()?;
        if !output.status.success() {
            return None;
        }
        let graph: serde_json::Value = serde_json::from_slice(&output.stdout).ok()?;
        let units = graph["units"].as_array()?;
        for index in graph["roots"].as_array()? {
            let unit = units.get(usize::try_from(index.as_u64()?).ok()?)?;
            if unit["mode"].as_str()? == "build" && unit["target"]["crate_types"].as_array()?.iter().any(|ty| ty == "lib" || ty == "rlib") {
                return Some(true);
            }
        }
        Some(false)
    };
    roots_publish().unwrap_or(true)
}

/// Where it is noted that the builds of `dir` with this plugin have a
/// unit LLVM links, and keep the native code of their libraries
/// (`FORGE_LAZY_LIBS=0`).
fn eager_note_path(cmd: &Command, store_root: &Path, dir: &Path) -> Option<PathBuf> {
    let backend = cmd.get_envs().find(|(k, _)| *k == "__FORGE_BACKEND_ID")?.1?.to_owned();
    let mut h = Hasher::derive_key("forge store v2 eager libs");
    h.field(backend.to_string_lossy().as_bytes());
    h.field(dir.to_string_lossy().as_bytes());
    Some(store_root.join(store::STORE_VERSION).join("eager").join(h.hex()))
}

/// What the process `cmd` starts will find in the variable `name`.
fn effective_env(cmd: &Command, name: &str) -> Option<OsString> {
    match cmd.get_envs().find(|(k, _)| *k == name) {
        Some((_, value)) => value.map(OsStr::to_owned),
        None => std::env::var_os(name),
    }
}

/// The libraries of the build `cmd` runs keep their native code
/// (`FORGE_LAZY_LIBS=0`): something links them that cannot make it. Nothing
/// is set when no library would be without it (`wrapper::defers_native_code`):
/// the variable is in the configuration id of target code, and a build it
/// changes nothing for keeps the units of the other commands.
fn keep_native_code(cmd: &mut Command) {
    let var = |name: &str| effective_env(cmd, name).and_then(|v| v.into_string().ok());
    if crate::wrapper::defers_native_code(var("FORGE_LTO").as_deref(), var("FORGE_LAZY_LIBS").as_deref()) {
        cmd.env("FORGE_LAZY_LIBS", "0");
    }
}

/// The native PGO of a build.
#[derive(Debug, Default, PartialEq, Eq)]
struct Pgo {
    /// `FORGE_PGO_GEN`: the program gets counters.
    counters: bool,
    /// `FORGE_PGO_USE`: the profile's path, and the id of its contents.
    profile: Option<(PathBuf, String)>,
}

impl Pgo {
    /// What `FORGE_PGO_GEN` and `FORGE_PGO_USE` ask for, or why they cannot
    /// have it. The plugin refuses the same settings, but crate by crate:
    /// LLVM would compile each of them, and go on doing so in later builds.
    fn new(counters: Option<&OsStr>, profile: Option<&OsStr>) -> Result<Pgo, String> {
        let set = |v: Option<&OsStr>| v.filter(|v| !v.to_string_lossy().trim().is_empty()).map(Path::new).map(Path::to_owned);
        let (counters, profile) = (set(counters), set(profile));
        if counters.is_some() && profile.is_some() {
            return Err("FORGE_PGO_GEN and FORGE_PGO_USE cannot be set at the same time".into());
        }
        if let Some(dir) = &counters
            && (dir.extension().is_some_and(|e| e.eq_ignore_ascii_case("fprof")) || (dir.exists() && !dir.is_dir()))
        {
            return Err(format!("FORGE_PGO_GEN takes a directory, not a file (`{}`)", dir.display()));
        }
        let profile = match profile {
            Some(path) => {
                let contents = forge::ir::pgo::PgoProfile::load(&path).map_err(|why| format!("FORGE_PGO_USE: {why}"))?;
                Some((std::path::absolute(&path).unwrap_or(path), crate::hash::hex(&contents.content_hash())))
            }
            None => None,
        };
        Ok(Pgo { counters: counters.is_some(), profile })
    }

    /// Tells the wrapper. `has_target`: cargo is given a `--target`.
    /// `optimized`: the `opt-level` of the profile is not 0.
    fn set_env(&self, cmd: &mut Command, subcommand: Option<&str>, has_target: bool, optimized: bool) {
        use crate::wrapper::{PGO_GEN_OUT_ENV, PGO_HOST_ENV, PGO_HOST_NO_OPT, PGO_HOST_NO_TARGET, PGO_NOWHERE, PGO_USE_ENV, PGO_USE_ID_ENV};
        if let Some((path, id)) = &self.profile {
            // rustc does not run in this directory for every crate.
            cmd.env(PGO_USE_ENV, path).env(PGO_USE_ID_ENV, id);
        }
        if self.counters || self.profile.is_some() {
            if has_target {
                cmd.env(PGO_HOST_ENV, PGO_HOST_NO_TARGET);
            } else if optimized {
                cmd.env(PGO_HOST_ENV, PGO_HOST_NO_OPT);
            }
        }
        // Cargo runs the build scripts, and one can link a library that has
        // counters as the program links it too. These commands never run
        // the program: no profile is worth writing.
        if self.counters && matches!(subcommand, Some("build" | "b" | "rustc" | "install" | "check" | "c" | "clippy" | "doc" | "d")) {
            cmd.env(PGO_GEN_OUT_ENV, PGO_NOWHERE);
        }
    }
}

/// Gives `cmd` the configuration ids of the build it runs, one per scope
/// (`compilation_config`): from the effective settings, such as the
/// automatic FORGE_LTO value, rather than just the environment that
/// launched this process.
fn set_config_ids(cmd: &mut Command) {
    for scope in ConfigScope::ALL {
        let id = compilation_config(scope, std::env::vars_os(), cmd.get_envs());
        cmd.env(scope.env(), id);
    }
}

#[cfg(windows)]
fn windows_session(path: &Path) -> std::io::Result<fs::File> {
    use std::os::windows::fs::OpenOptionsExt;
    const FILE_FLAG_DELETE_ON_CLOSE: u32 = 0x0400_0000;
    // Windows closes this non-inherited handle even when the front-end is
    // terminated before Cargo exits. A live wrapper can still append.
    fs::File::options().write(true).create_new(true)
        .custom_flags(FILE_FLAG_DELETE_ON_CLOSE).open(path)
        .or_else(|_| fs::File::create_new(path))
}

/// `FORGE_TIME`'s file in a build's session (`forge_ir::time`): the lines
/// the plugin appends to it, copied to this process's stderr.
struct TimeLines {
    path: PathBuf,
    file: fs::File,
    /// The start of a line not written in full yet.
    partial: Vec<u8>,
}

/// [`TimeLines`] being copied.
enum TimeCopy {
    /// By a thread, every 100 ms until `finish`.
    Streaming(std::sync::Arc<std::sync::atomic::AtomicBool>, std::thread::JoinHandle<()>),
    /// All at once in `finish`.
    AtEnd(TimeLines),
}

impl TimeLines {
    /// The file `time.log` in the session `dir`, empty, open for reading.
    fn create(dir: &crate::private_tmp::PrivateDir) -> Option<TimeLines> {
        dir.create_file("time.log").ok()?;
        let path = dir.path().join("time.log");
        let file = fs::File::open(&path).ok()?;
        Some(TimeLines { path, file, partial: Vec::new() })
    }

    /// Writes to `out` the lines appended since the last call, and with
    /// `end` the rest, ended.
    fn copy(&mut self, out: &mut impl Write, end: bool) {
        let _ = self.file.read_to_end(&mut self.partial);
        let upto = if end { self.partial.len() } else { self.partial.iter().rposition(|&b| b == b'\n').map_or(0, |at| at + 1) };
        if upto == 0 {
            return;
        }
        let mut lines: Vec<u8> = self.partial.drain(..upto).collect();
        if !lines.ends_with(b"\n") {
            lines.push(b'\n');
        }
        let _ = out.write_all(&lines);
        let _ = out.flush();
    }

    fn copy_to_stderr(mut self, streaming: bool) -> TimeCopy {
        if !streaming {
            return TimeCopy::AtEnd(self);
        }
        let stop = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        let stopped = stop.clone();
        let thread = std::thread::spawn(move || {
            while !stopped.load(std::sync::atomic::Ordering::Acquire) {
                self.copy(&mut io::stderr(), false);
                std::thread::park_timeout(Duration::from_millis(100));
            }
            self.copy(&mut io::stderr(), true);
        });
        TimeCopy::Streaming(stop, thread)
    }
}

impl TimeCopy {
    /// Cargo is done: what is left of the file, then nothing more.
    fn finish(self) {
        match self {
            TimeCopy::Streaming(stop, thread) => {
                stop.store(true, std::sync::atomic::Ordering::Release);
                thread.thread().unpark();
                let _ = thread.join();
            }
            TimeCopy::AtEnd(mut lines) => lines.copy(&mut io::stderr(), true),
        }
    }
}

/// A fresh private directory for one build's session, and the log in it.
/// The log's siblings (`wrapper::link_tools_file`, `wrapper::memo_dir`)
/// are named after it, so they land in the same directory.
fn private_session() -> Option<(crate::private_tmp::PrivateDir, PathBuf)> {
    let dir = crate::private_tmp::PrivateDir::new("session").ok()?;
    let log = dir.path().join("session.log");
    Some((dir, log))
}

#[derive(Debug, PartialEq, Eq)]
enum ConfigReadError {
    Invalid(PathBuf),
}

#[derive(Debug, Default, PartialEq, Eq)]
struct BuildDirConfig {
    build_dir: Option<(String, PathBuf)>,
    target_dir: Option<(String, PathBuf)>,
    include_before_build_dir: Option<PathBuf>,
    include_before_target_dir: Option<PathBuf>,
}

/// Reads `build.build-dir` and `build.target-dir` from Cargo config files in
/// `dirs` (nearest first) in a single TOML parse pass, ignoring comments.
/// A file's own key wins over its `include`s and over farther files.
fn read_build_dir_config(dirs: impl IntoIterator<Item = PathBuf>) -> Result<BuildDirConfig, ConfigReadError> {
    let mut out = BuildDirConfig::default();
    for dir in dirs {
        let path = config_file(&dir);
        let text = match fs::read_to_string(&path) {
            Ok(text) => text,
            Err(e) if e.kind() == io::ErrorKind::NotFound => continue,
            Err(_) => return Err(ConfigReadError::Invalid(path)),
        };
        let Ok(doc) = toml_edit::Document::parse(text) else {
            return Err(ConfigReadError::Invalid(path));
        };
        let build = doc.get("build");
        if out.build_dir.is_none() && out.include_before_build_dir.is_none() {
            if let Some(value) = build.and_then(|b| b.get("build-dir")) {
                let Some(s) = value.as_str() else {
                    return Err(ConfigReadError::Invalid(path));
                };
                out.build_dir = Some((s.to_owned(), dir.clone()));
            } else if doc.contains_key("include") {
                out.include_before_build_dir = Some(path.clone());
            }
        }
        if out.target_dir.is_none() && out.include_before_target_dir.is_none() {
            if let Some(value) = build.and_then(|b| b.get("target-dir")) {
                let Some(s) = value.as_str() else {
                    return Err(ConfigReadError::Invalid(path));
                };
                out.target_dir = Some((s.to_owned(), dir));
            } else if doc.contains_key("include") {
                out.include_before_target_dir = Some(path);
            }
        }
        if (out.build_dir.is_some() || out.include_before_build_dir.is_some())
            && (out.target_dir.is_some() || out.include_before_target_dir.is_some())
        {
            break;
        }
    }
    Ok(out)
}

/// Returns `Ok(true)` if any plain Cargo config file in `dirs` sets
/// `profile.<name>.dir-name`, `Ok(false)` if none do (comments are ignored),
/// or `Err(())` if an `include` or unreadable/unparseable file leaves it unknown.
fn config_sets_profile_dir_name(dirs: impl IntoIterator<Item = PathBuf>) -> Result<bool, ()> {
    for dir in dirs {
        let path = config_file(&dir);
        let text = match fs::read_to_string(&path) {
            Ok(text) => text,
            Err(e) if e.kind() == io::ErrorKind::NotFound => continue,
            Err(_) => return Err(()),
        };
        let Ok(doc) = toml_edit::Document::parse(text) else {
            return Err(());
        };
        if doc
            .get("profile")
            .and_then(|p| p.as_table_like())
            .is_some_and(|profiles| profiles.iter().any(|(_, v)| v.get("dir-name").is_some()))
        {
            return Ok(true);
        }
        if doc.contains_key("include") {
            return Err(());
        }
    }
    Ok(false)
}

/// Returns `true` if any Cargo config file applying from `cwd` (`.cargo`
/// ancestors plus `CARGO_HOME`) sets `build.build-dir` or `build.target-dir`,
/// or cannot be parsed locally (for example due to `include` or invalid TOML).
/// Comments mentioning `build-dir` or `target-dir` return `false`.
#[cfg(unix)]
pub(crate) fn cargo_config_sets_target_or_build_dir(cwd: &Path) -> bool {
    let cargo_home = env_var_os("CARGO_HOME").map(|p| cwd.join(p)).unwrap_or_else(|| home().join(".cargo"));
    let dirs = cwd.ancestors().map(|d| d.join(".cargo")).chain(std::iter::once(cargo_home));
    match read_build_dir_config(dirs) {
        Ok(cfg) => {
            cfg.build_dir.is_some()
                || cfg.target_dir.is_some()
                || cfg.include_before_build_dir.is_some()
                || cfg.include_before_target_dir.is_some()
        }
        Err(_) => true,
    }
}

fn config_or_overrides_set_target_or_build_dir(parsed: &CargoArgs, cwd: &Path) -> bool {
    let overrides = inspect_config_overrides(cwd, &parsed.config_args.overrides);
    if overrides.needs_cargo_build_dir || overrides.build_dir.is_some() || overrides.target_dir.is_some() {
        return true;
    }
    let Ok(place) = ConfigPlace::in_dir(cwd, parsed) else {
        return true;
    };
    match read_build_dir_config(place.dirs()) {
        Ok(cfg) => {
            cfg.build_dir.is_some()
                || cfg.target_dir.is_some()
                || cfg.include_before_build_dir.is_some()
                || cfg.include_before_target_dir.is_some()
        }
        Err(_) => true,
    }
}

#[derive(Debug, Default)]
struct ConfigOverrideSummary {
    /// Last `build.build-dir` set in `--config`, and whether it came from a file.
    build_dir: Option<(String, bool)>,
    /// Last `build.target-dir` set in `--config`, and whether it came from a file.
    target_dir: Option<(String, bool)>,
    /// True if any `--config` override has `include`, a non-string dir value,
    /// or could not be read/parsed locally.
    needs_cargo_build_dir: bool,
    /// True if any `--config` override sets `profile.*.dir-name`,
    /// `build.target-applies-to-host`, `include`, or could not be read/parsed.
    sets_dir_name_or_unknown: bool,
}

fn inspect_config_overrides(cwd: &Path, overrides: &[String]) -> ConfigOverrideSummary {
    let mut out = ConfigOverrideSummary::default();
    for arg in overrides {
        let candidate = cwd.join(arg);
        let (doc, from_file) = if candidate.is_file() {
            let Ok(text) = fs::read_to_string(&candidate) else {
                out.needs_cargo_build_dir = true;
                out.sets_dir_name_or_unknown = true;
                continue;
            };
            let Ok(doc) = toml_edit::Document::parse(text) else {
                out.needs_cargo_build_dir = true;
                out.sets_dir_name_or_unknown = true;
                continue;
            };
            (doc, true)
        } else {
            let Ok(doc) = toml_edit::Document::parse(arg.clone()) else {
                out.needs_cargo_build_dir = true;
                out.sets_dir_name_or_unknown = true;
                continue;
            };
            (doc, false)
        };
        if doc.contains_key("include") {
            out.needs_cargo_build_dir = true;
            out.sets_dir_name_or_unknown = true;
        }
        if doc
            .get("profile")
            .and_then(|p| p.as_table_like())
            .is_some_and(|profiles| profiles.iter().any(|(_, v)| v.get("dir-name").is_some()))
        {
            out.sets_dir_name_or_unknown = true;
        }
        if let Some(build) = doc.get("build") {
            if build.get("target-applies-to-host").is_some() {
                out.sets_dir_name_or_unknown = true;
            }
            if let Some(val) = build.get("build-dir") {
                match val.as_str() {
                    Some(s) => out.build_dir = Some((s.to_owned(), from_file)),
                    None => out.needs_cargo_build_dir = true,
                }
            }
            if let Some(val) = build.get("target-dir") {
                match val.as_str() {
                    Some(s) => out.target_dir = Some((s.to_owned(), from_file)),
                    None => out.needs_cargo_build_dir = true,
                }
            }
        }
    }
    out
}

/// `build.<key>` (`build-dir`, `target-dir`) as the plain configuration
/// files in `dirs` (nearest first) set it: the string, and the directory of
/// the file that sets it. A file's own value wins over the files it
/// includes and over farther files, as in Cargo. `Err` when only Cargo can
/// tell: an `include`, a file that cannot be read or parsed, a value that
/// is not a string.
#[cfg(test)]
fn read_config_string(dirs: impl IntoIterator<Item = PathBuf>, key: &str) -> Result<Option<(String, PathBuf)>, ()> {
    for dir in dirs {
        let path = config_file(&dir);
        let text = match fs::read_to_string(&path) {
            Ok(text) => text,
            Err(e) if e.kind() == io::ErrorKind::NotFound => continue,
            Err(_) => return Err(()),
        };
        let Ok(doc) = toml_edit::Document::parse(text) else { return Err(()) };
        if let Some(value) = doc.get("build").and_then(|b| b.get(key)) {
            return value.as_str().map(|v| Some((v.to_owned(), dir))).ok_or(());
        }
        if doc.contains_key("include") {
            return Err(());
        }
    }
    Ok(None)
}

/// Expands a `build.build-dir` value relative to `base`, expanding
/// `{workspace-root}` in-process. Returns `Err(())` for templates only Cargo
/// expands (`{workspace-path-hash}`, `{cargo-cache-home}`, or unknown vars).
fn expand_build_dir_value(value: &str, base: &Path, workspace_root: impl FnOnce() -> Option<PathBuf>) -> Result<PathBuf, ()> {
    let mut value = Cow::Borrowed(value);
    if value.contains("{workspace-root}") {
        let root = workspace_root().ok_or(())?;
        value = Cow::Owned(value.replace("{workspace-root}", &root.to_string_lossy()));
    }
    if value.contains('{') {
        return Err(());
    }
    Ok(base.join(value.as_ref()))
}

/// A directory a configuration file in `config_dir` (a `.cargo` directory
/// or `CARGO_HOME`) names: relative to the directory above, as Cargo reads
/// it, with `{workspace-root}` expanded. `Err` for the templates only Cargo
/// expands.
fn config_relative_dir(value: &str, config_dir: &Path, workspace_root: impl FnOnce() -> Option<PathBuf>) -> Result<PathBuf, ()> {
    expand_build_dir_value(value, config_dir.parent().unwrap_or(config_dir), workspace_root)
}

/// Queries Cargo for `(build_directory, target_directory)` via
/// `cargo metadata --format-version=1 --no-deps --offline`.
fn query_build_dir_metadata(
    tc: &Toolchain,
    parsed: &CargoArgs,
    place: &ConfigPlace,
    project_dir: &Path,
) -> Result<(Option<PathBuf>, PathBuf), String> {
    let mut query = Command::new(&tc.cargo);
    apply_test_env_to_command(&mut query);
    query
        .current_dir(place.start.as_deref().unwrap_or(&place.cwd))
        .env("CARGO_HOME", &place.cargo_home)
        .env("RUSTC", &tc.rustc);
    if !parsed.config_args.unstable.is_empty() && !tc.nightly() {
        query.env("RUSTC_BOOTSTRAP", "1");
    }
    for flag in &parsed.config_args.unstable {
        query.arg("-Z").arg(flag);
    }
    for value in &parsed.config_args.overrides {
        query.arg("--config");
        let path = place.cwd.join(value);
        if place.start.as_deref() != Some(&place.cwd) && path.is_file() {
            query.arg(path);
        } else {
            query.arg(value);
        }
    }
    query.args(["metadata", "--format-version=1", "--no-deps", "--offline"]);
    if parsed.project.is_some() {
        query.arg("--manifest-path").arg(project_dir.join("Cargo.toml"));
    }
    let output = crate::child::output(&mut query).map_err(|e| format!("cargo metadata: {e}"))?;
    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        let first = stderr.lines().find(|l| !l.trim().is_empty()).unwrap_or("cargo metadata failed").trim();
        return Err(first.to_owned());
    }
    let metadata: serde_json::Value =
        serde_json::from_slice(&output.stdout).map_err(|e| format!("cargo metadata JSON: {e}"))?;
    let target_dir = metadata["target_directory"]
        .as_str()
        .filter(|s| !s.is_empty())
        .map(PathBuf::from)
        .ok_or_else(|| "cargo metadata omitted target_directory".to_string())?;
    let build_dir = metadata["build_directory"]
        .as_str()
        .filter(|s| !s.is_empty())
        .map(PathBuf::from);
    Ok((build_dir, target_dir))
}

struct BuildDirTemplateSource<'a> {
    kind: &'a str,
    base_dir: &'a Path,
    raw_value: &'a str,
}

fn build_dir_cache_path(
    cache_dir: &Path,
    tc: &Toolchain,
    ws_root: &Path,
    project_dir: &Path,
    source: &BuildDirTemplateSource<'_>,
    place: &ConfigPlace,
    unstable: &[String],
) -> PathBuf {
    let canonical_project = fs::canonicalize(project_dir).unwrap_or_else(|_| project_dir.to_path_buf());
    let mut h = Hasher::derive_key("forge build-dir metadata v1");
    h.field(&tc.version);
    h.field(ws_root.as_os_str().as_encoded_bytes());
    h.field(canonical_project.as_os_str().as_encoded_bytes());
    h.field(source.kind);
    h.field(source.base_dir.as_os_str().as_encoded_bytes());
    h.field(source.raw_value);
    h.field(place.cargo_home.as_os_str().as_encoded_bytes());
    for var in ["CARGO_CACHE_HOME", "XDG_CACHE_HOME", "HOME", "USERPROFILE", "LOCALAPPDATA"] {
        match env_var_os(var) {
            Some(v) => {
                h.field("1");
                h.field(v.as_os_str().as_encoded_bytes());
            }
            None => h.field("0"),
        }
    }
    h.field(unstable.len().to_string());
    for z in unstable {
        h.field(z);
    }
    cache_dir.join(format!("build-dir-v1-{}", &h.hex()[..24]))
}

fn cached_cargo_build_dir(
    tc: &Toolchain,
    parsed: &CargoArgs,
    place: &ConfigPlace,
    project_dir: &Path,
    ws_root: Option<&Path>,
    source: &BuildDirTemplateSource<'_>,
) -> Result<PathBuf, String> {
    let cache_dir = env_forge_home().join("cache");
    cached_cargo_build_dir_in(&cache_dir, tc, parsed, place, project_dir, ws_root, source)
}

fn cached_cargo_build_dir_in(
    cache_dir: &Path,
    tc: &Toolchain,
    parsed: &CargoArgs,
    place: &ConfigPlace,
    project_dir: &Path,
    ws_root: Option<&Path>,
    source: &BuildDirTemplateSource<'_>,
) -> Result<PathBuf, String> {
    let cache_root = ws_root
        .map(Path::to_path_buf)
        .unwrap_or_else(|| fs::canonicalize(project_dir).unwrap_or_else(|_| project_dir.to_path_buf()));
    let cache_path = build_dir_cache_path(
        cache_dir,
        tc,
        &cache_root,
        project_dir,
        source,
        place,
        &parsed.config_args.unstable,
    );
    if let Ok(text) = fs::read_to_string(&cache_path) {
        let trimmed = text.trim_end_matches(['\r', '\n']);
        if !trimmed.is_empty() && !trimmed.contains(['\0', '\n', '\r']) && Path::new(trimmed).is_absolute() {
            return Ok(PathBuf::from(trimmed));
        }
    }
    let (build_dir, _target_dir) = query_build_dir_metadata(tc, parsed, place, project_dir)?;
    let build_dir = build_dir.ok_or_else(|| "cargo metadata did not report build_directory".to_string())?;
    if let Some(s) = build_dir.to_str()
        && !s.is_empty()
        && !s.contains(['\0', '\n', '\r'])
        && build_dir.is_absolute()
    {
        let _ = write_cache_atomic(&cache_path, s);
    }
    Ok(build_dir)
}

fn resolve_via_cargo_metadata_uncached(
    parsed: &CargoArgs,
    cwd: &Path,
    project_dir: &Path,
    place: &ConfigPlace,
    tc: Option<&Toolchain>,
    context: &str,
) -> Result<PathBuf, BuildDirUnresolved> {
    let Some(tc) = tc else {
        return Err(BuildDirUnresolved::new(format!("{context}: requires Cargo to resolve")));
    };
    let (build_dir, target_dir) = query_build_dir_metadata(tc, parsed, place, project_dir)
        .map_err(|e| BuildDirUnresolved::new(format!("{context}: {e}")))?;
    if let Some(cli_target) = target_dir_arg(&parsed.cargo) {
        // `cargo metadata` does not accept `--target-dir`. When `build.build-dir`
        // is set, Cargo still uses `build_directory`; otherwise `--target-dir` wins.
        if let Some(bd) = build_dir {
            if bd != target_dir {
                return Ok(bd);
            }
            match query_config(tc, &parsed.config_args, place, "build.build-dir") {
                Ok(Some(_)) => return Ok(bd),
                Ok(None) => return Ok(cwd.join(cli_target)),
                Err(e) => return Err(BuildDirUnresolved::new(format!("{context}: {e}"))),
            }
        }
        return Ok(cwd.join(cli_target));
    }
    Ok(build_dir.unwrap_or(target_dir))
}

/// Resolves Cargo's build directory (where `deps/`, `incremental/`,
/// `.fingerprint/`, and `build/<pkg>/<hash>/` live) following Cargo's exact
/// precedence across `--config`, environment variables, `.cargo/config[.toml]`,
/// `$CARGO_HOME/config[.toml]`, and `--target-dir`.
///
/// Plain values and `{workspace-root}` resolve in-process without spawning
/// Cargo. Templates only Cargo expands (`{workspace-path-hash}`,
/// `{cargo-cache-home}`) resolve via `cargo metadata --format-version=1 --no-deps --offline`,
/// cached under `$FORGE_HOME/cache/`.
fn resolve_build_dir_exact(
    parsed: &CargoArgs,
    cwd: &Path,
    project_dir: &Path,
    ws_root_hint: Option<&Path>,
    tc: Option<&Toolchain>,
) -> Result<PathBuf, BuildDirUnresolved> {
    let var = |name: &str| env_var_os(name).filter(|v| !v.is_empty());
    let place = ConfigPlace::in_dir(cwd, parsed)
        .map_err(|e| BuildDirUnresolved::new(format!("cannot locate Cargo config: {e}")))?;
    let mut cached_ws_root: Option<Option<PathBuf>> = ws_root_hint.map(|r| Some(r.to_path_buf()));
    let mut ws_root = || cached_ws_root.get_or_insert_with(|| workspace_root(project_dir)).clone();

    let overrides = inspect_config_overrides(cwd, &parsed.config_args.overrides);
    if overrides.needs_cargo_build_dir {
        return resolve_via_cargo_metadata_uncached(parsed, cwd, project_dir, &place, tc, "cannot resolve --config build/target dir");
    }

    // 1. `build.build-dir`: `--config` > `CARGO_BUILD_BUILD_DIR` > config files.
    // When set, Cargo puts intermediate build files (`incremental/`, `deps/`,
    // `.fingerprint/`, `build/`) here even when `--target-dir` or
    // `CARGO_TARGET_DIR` is also set.
    if let Some((val, from_file)) = overrides.build_dir {
        if val.is_empty() {
            return Err(BuildDirUnresolved::new("build.build-dir is empty in --config"));
        }
        if from_file && !Path::new(&val).is_absolute() && !val.starts_with("{workspace-root}") {
            return resolve_via_cargo_metadata_uncached(parsed, cwd, project_dir, &place, tc, "cannot resolve build.build-dir from --config file");
        }
        if let Ok(dir) = expand_build_dir_value(&val, cwd, &mut ws_root) {
            return Ok(dir);
        }
        if from_file {
            return resolve_via_cargo_metadata_uncached(parsed, cwd, project_dir, &place, tc, "cannot resolve build.build-dir from --config file");
        }
        let Some(tc) = tc else {
            return Err(BuildDirUnresolved::new("build.build-dir template in --config requires Cargo to resolve"));
        };
        let root = ws_root();
        let source = BuildDirTemplateSource { kind: "cli", base_dir: cwd, raw_value: &val };
        return cached_cargo_build_dir(tc, parsed, &place, project_dir, root.as_deref(), &source)
            .map_err(|e| BuildDirUnresolved::new(format!("cannot resolve build.build-dir from --config ({e})")));
    }

    if let Some(raw) = var("CARGO_BUILD_BUILD_DIR") {
        if let Some(s) = raw.to_str() {
            if let Ok(dir) = expand_build_dir_value(s, cwd, &mut ws_root) {
                return Ok(dir);
            }
            let Some(tc) = tc else {
                return Err(BuildDirUnresolved::new("CARGO_BUILD_BUILD_DIR template requires Cargo to resolve"));
            };
            let root = ws_root();
            let source = BuildDirTemplateSource { kind: "env", base_dir: cwd, raw_value: s };
            return cached_cargo_build_dir(tc, parsed, &place, project_dir, root.as_deref(), &source)
                .map_err(|e| BuildDirUnresolved::new(format!("cannot resolve CARGO_BUILD_BUILD_DIR ({e})")));
        }
        if raw.as_encoded_bytes().contains(&b'{') {
            return resolve_via_cargo_metadata_uncached(parsed, cwd, project_dir, &place, tc, "cannot resolve CARGO_BUILD_BUILD_DIR");
        }
        return Ok(cwd.join(raw));
    }

    let cfg = read_build_dir_config(place.dirs()).map_err(|e| match e {
        ConfigReadError::Invalid(path) => BuildDirUnresolved::new(format!("cannot parse Cargo config {}", path.display())),
    })?;

    if let Some((val, config_dir)) = cfg.build_dir {
        let cfg_path = config_file(&config_dir);
        if val.is_empty() {
            return Err(BuildDirUnresolved::new(format!("build.build-dir is empty in {}", cfg_path.display())));
        }
        if let Ok(dir) = config_relative_dir(&val, &config_dir, &mut ws_root) {
            return Ok(dir);
        }
        let Some(tc) = tc else {
            return Err(BuildDirUnresolved::new(format!("build.build-dir in {} requires Cargo to resolve", cfg_path.display())));
        };
        let root = ws_root();
        let source = BuildDirTemplateSource { kind: "config", base_dir: &config_dir, raw_value: &val };
        return cached_cargo_build_dir(tc, parsed, &place, project_dir, root.as_deref(), &source)
            .map_err(|e| BuildDirUnresolved::new(format!("build.build-dir in {} could not be resolved ({e})", cfg_path.display())));
    }

    if let Some(inc_path) = cfg.include_before_build_dir {
        return resolve_via_cargo_metadata_uncached(
            parsed,
            cwd,
            project_dir,
            &place,
            tc,
            &format!("cannot resolve included Cargo config from {}", inc_path.display()),
        );
    }

    // 2. `build.build-dir` is not set: target-dir is also the build directory.
    // Cargo precedence: `--target-dir` > `CARGO_TARGET_DIR` > `--config build.target-dir`
    // > `CARGO_BUILD_TARGET_DIR` > config `build.target-dir` > `<workspace-root>/target`.
    if let Some(dir) = target_dir_arg(&parsed.cargo) {
        return Ok(cwd.join(dir));
    }
    if let Some(dir) = var("CARGO_TARGET_DIR") {
        return Ok(cwd.join(dir));
    }
    if let Some((val, from_file)) = overrides.target_dir {
        if val.is_empty() {
            return Err(BuildDirUnresolved::new("build.target-dir is empty in --config"));
        }
        if from_file && !Path::new(&val).is_absolute() {
            return resolve_via_cargo_metadata_uncached(parsed, cwd, project_dir, &place, tc, "cannot resolve build.target-dir from --config file");
        }
        return Ok(cwd.join(val));
    }
    if let Some(dir) = var("CARGO_BUILD_TARGET_DIR") {
        return Ok(cwd.join(dir));
    }
    if let Some((val, config_dir)) = cfg.target_dir {
        let cfg_path = config_file(&config_dir);
        if val.is_empty() {
            return Err(BuildDirUnresolved::new(format!("build.target-dir is empty in {}", cfg_path.display())));
        }
        return Ok(config_dir.parent().unwrap_or(&config_dir).join(val));
    }
    if let Some(inc_path) = cfg.include_before_target_dir {
        return resolve_via_cargo_metadata_uncached(
            parsed,
            cwd,
            project_dir,
            &place,
            tc,
            &format!("cannot resolve included Cargo config from {}", inc_path.display()),
        );
    }
    ws_root()
        .map(|root| root.join("target"))
        .ok_or_else(BuildDirUnresolved::silent)
}

/// Resolves Cargo's build directory (where `.fingerprint/` or `build/<pkg>/<hash>/`
/// lives) for this invocation, falling back to `<workspace-root>/target` if
/// resolution fails.
fn resolve_build_dir(parsed: &CargoArgs, cwd: &Path, project_dir: &Path, tc: &Toolchain) -> PathBuf {
    resolve_build_dir_exact(parsed, cwd, project_dir, None, Some(tc))
        .unwrap_or_else(|_| workspace_root(project_dir).unwrap_or_else(|| project_dir.to_path_buf()).join("target"))
}

/// The directory Cargo writes `profile` into under a target directory:
/// `debug` for `dev` and `test`, `release` for `bench`, the profile's own
/// name otherwise. Cargo refuses `dir-name` in every profile ("not currently
/// allowed"), whether a manifest, a config file, `--config` or
/// `CARGO_PROFILE_<NAME>_DIR_NAME` sets it, so it is not read: a manifest
/// cannot point Forge outside the target directory. `None` for a name Cargo
/// refuses too, so callers leave the decision to it.
fn profile_dir_name(profile: &str) -> Option<&str> {
    match profile {
        "dev" | "test" => Some("debug"),
        "bench" => Some("release"),
        // Cargo's rule for profile names: letters, numbers, `_` and `-`.
        name if !name.is_empty() && name.chars().all(|c| c.is_alphanumeric() || c == '_' || c == '-') => Some(name),
        _ => None,
    }
}

const FP_SCAN_CACHE_FILE: &str = ".forge-fp-scan";
const FP_SCAN_CACHE_MAGIC: &[u8; 5] = b"FFPS\x03";

fn encode_file_identity(id: &store::FileIdentity, out: &mut Vec<u8>) {
    out.extend_from_slice(&id.dev.to_le_bytes());
    out.extend_from_slice(&id.ino.to_le_bytes());
    out.extend_from_slice(&id.len.to_le_bytes());
    out.extend_from_slice(&id.mtime.to_le_bytes());
    out.extend_from_slice(&id.mtime_nsec.to_le_bytes());
    out.extend_from_slice(&id.ctime.to_le_bytes());
    out.extend_from_slice(&id.ctime_nsec.to_le_bytes());
}

fn decode_file_identity(bytes: &[u8], pos: &mut usize) -> Option<store::FileIdentity> {
    let take_u64 = |pos: &mut usize| -> Option<u64> {
        let slice: [u8; 8] = bytes.get(*pos..*pos + 8)?.try_into().ok()?;
        *pos += 8;
        Some(u64::from_le_bytes(slice))
    };
    let take_u128 = |pos: &mut usize| -> Option<u128> {
        let slice: [u8; 16] = bytes.get(*pos..*pos + 16)?.try_into().ok()?;
        *pos += 16;
        Some(u128::from_le_bytes(slice))
    };
    let take_i64 = |pos: &mut usize| -> Option<i64> {
        let slice: [u8; 8] = bytes.get(*pos..*pos + 8)?.try_into().ok()?;
        *pos += 8;
        Some(i64::from_le_bytes(slice))
    };
    Some(store::FileIdentity {
        dev: take_u64(pos)?,
        ino: take_u128(pos)?,
        len: take_u64(pos)?,
        mtime: take_i64(pos)?,
        mtime_nsec: take_i64(pos)?,
        ctime: take_i64(pos)?,
        ctime_nsec: take_i64(pos)?,
    })
}

#[derive(Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
enum WatchedDirKind {
    Root = 0,
    Pkg = 1,
    OtherHashDir = 2,
    FpFineGrained = 3,
    FpClassic = 4,
}

impl WatchedDirKind {
    fn from_u8(v: u8) -> Option<Self> {
        match v {
            0 => Some(Self::Root),
            1 => Some(Self::Pkg),
            2 => Some(Self::OtherHashDir),
            3 => Some(Self::FpFineGrained),
            4 => Some(Self::FpClassic),
            _ => None,
        }
    }
}

struct WatchedDir {
    kind: WatchedDirKind,
    rel_path: OsString,
    stamp: Option<store::FileIdentity>,
}

struct WatchedUnit {
    dir_idx: u32,
    dep_name: OsString,
    stamp: store::FileIdentity,
}

struct FpScanCache {
    non_forge_lib_hashes: Vec<u64>,
    dirs: Vec<WatchedDir>,
    units: Vec<WatchedUnit>,
}

fn encode_os_str(s: &OsStr) -> Option<&[u8]> {
    #[cfg(unix)]
    {
        Some(s.as_bytes())
    }
    #[cfg(not(unix))]
    {
        s.to_str().map(str::as_bytes)
    }
}

fn decode_os_str(raw: &[u8]) -> Option<OsString> {
    #[cfg(unix)]
    {
        Some(OsString::from_vec(raw.to_vec()))
    }
    #[cfg(not(unix))]
    {
        std::str::from_utf8(raw).ok().map(OsString::from)
    }
}

impl FpScanCache {
    fn encode(&self) -> Option<Vec<u8>> {
        let mut out = Vec::with_capacity(self.dirs.len() * 96 + self.units.len() * 80 + 64);
        out.extend_from_slice(FP_SCAN_CACHE_MAGIC);
        out.extend_from_slice(&u32::try_from(self.non_forge_lib_hashes.len()).ok()?.to_le_bytes());
        for &h in &self.non_forge_lib_hashes {
            out.extend_from_slice(&h.to_le_bytes());
        }
        out.extend_from_slice(&u32::try_from(self.dirs.len()).ok()?.to_le_bytes());
        for d in &self.dirs {
            out.push(d.kind as u8);
            let raw = encode_os_str(&d.rel_path)?;
            out.extend_from_slice(&u16::try_from(raw.len()).ok()?.to_le_bytes());
            out.extend_from_slice(raw);
            match d.stamp {
                None => out.push(0),
                Some(st) => {
                    out.push(1);
                    encode_file_identity(&st, &mut out);
                }
            }
        }
        out.extend_from_slice(&u32::try_from(self.units.len()).ok()?.to_le_bytes());
        for u in &self.units {
            out.extend_from_slice(&u.dir_idx.to_le_bytes());
            let raw = encode_os_str(&u.dep_name)?;
            out.extend_from_slice(&u16::try_from(raw.len()).ok()?.to_le_bytes());
            out.extend_from_slice(raw);
            encode_file_identity(&u.stamp, &mut out);
        }
        Some(out)
    }

    fn decode(bytes: &[u8]) -> Option<Self> {
        if bytes.get(..FP_SCAN_CACHE_MAGIC.len()) != Some(FP_SCAN_CACHE_MAGIC) {
            return None;
        }
        let mut pos = FP_SCAN_CACHE_MAGIC.len();
        let take_u8 = |pos: &mut usize| -> Option<u8> {
            let b = *bytes.get(*pos)?;
            *pos += 1;
            Some(b)
        };
        let take_u16 = |pos: &mut usize| -> Option<u16> {
            let s: [u8; 2] = bytes.get(*pos..*pos + 2)?.try_into().ok()?;
            *pos += 2;
            Some(u16::from_le_bytes(s))
        };
        let take_u32 = |pos: &mut usize| -> Option<u32> {
            let s: [u8; 4] = bytes.get(*pos..*pos + 4)?.try_into().ok()?;
            *pos += 4;
            Some(u32::from_le_bytes(s))
        };
        let take_u64 = |pos: &mut usize| -> Option<u64> {
            let s: [u8; 8] = bytes.get(*pos..*pos + 8)?.try_into().ok()?;
            *pos += 8;
            Some(u64::from_le_bytes(s))
        };
        let lib_count = take_u32(&mut pos)? as usize;
        let mut non_forge_lib_hashes = Vec::with_capacity(lib_count.min(1024));
        for _ in 0..lib_count {
            non_forge_lib_hashes.push(take_u64(&mut pos)?);
        }
        let dir_count = take_u32(&mut pos)? as usize;
        let mut dirs = Vec::with_capacity(dir_count.min(4096));
        for _ in 0..dir_count {
            let kind = WatchedDirKind::from_u8(take_u8(&mut pos)?)?;
            let path_len = take_u16(&mut pos)? as usize;
            let raw = bytes.get(pos..pos + path_len)?;
            pos += path_len;
            let rel_path = decode_os_str(raw)?;
            let stamp = match take_u8(&mut pos)? {
                0 => None,
                1 => Some(decode_file_identity(bytes, &mut pos)?),
                _ => return None,
            };
            dirs.push(WatchedDir { kind, rel_path, stamp });
        }
        let unit_count = take_u32(&mut pos)? as usize;
        let mut units = Vec::with_capacity(unit_count.min(4096));
        for _ in 0..unit_count {
            let dir_idx = take_u32(&mut pos)?;
            if dir_idx as usize >= dirs.len() {
                return None;
            }
            let name_len = take_u16(&mut pos)? as usize;
            let raw = bytes.get(pos..pos + name_len)?;
            pos += name_len;
            let dep_name = decode_os_str(raw)?;
            let stamp = decode_file_identity(bytes, &mut pos)?;
            units.push(WatchedUnit { dir_idx, dep_name, stamp });
        }
        if pos != bytes.len() {
            return None;
        }
        Some(Self { non_forge_lib_hashes, dirs, units })
    }
}

fn write_fp_scan_cache(profile_dir: &Path, cache: &FpScanCache) {
    let Some(bytes) = cache.encode() else { return };
    let path = profile_dir.join(FP_SCAN_CACHE_FILE);
    let (tmp, mut file) = loop {
        let tmp = store::temp_sibling(&path);
        if tmp == path {
            continue;
        }
        match fs::File::create_new(&tmp) {
            Ok(file) => break (tmp, file),
            Err(e) if e.kind() == io::ErrorKind::AlreadyExists => continue,
            Err(_) => return,
        }
    };
    let result = file.write_all(&bytes);
    drop(file);
    if result.and_then(|_| fs::rename(&tmp, &path)).is_err() {
        let _ = fs::remove_file(tmp);
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum ScanOutcome {
    CacheHit,
    CleanWritten,
    NeedsPostBuildRefresh,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum UnitLayout {
    FineGrained,
    Classic,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum UnitClass {
    CheckOnly,
    BuildScript,
    ProcMacro,
    Lib,
    TargetCodegen,
}

struct DiscoveredUnit {
    out_dir: Option<PathBuf>,
    unit_hash: String,
    fp_stem: String,
    hash_file: PathBuf,
    dep_file: PathBuf,
    json_file: PathBuf,
    has_forge_dep: bool,
    layout: UnitLayout,
    dir_idx: u32,
    dep_name: OsString,
    dep_stamp: Option<store::FileIdentity>,
}

struct FingerprintMeta {
    profile: u64,
    dep_hashes: Vec<u64>,
}

fn is_hex16(s: &str) -> bool {
    s.len() == 16 && s.bytes().all(|b| b.is_ascii_hexdigit())
}

fn parse_fingerprint_hash(path: &Path) -> Option<u64> {
    let text = fs::read_to_string(path).ok()?;
    let hex = text.trim();
    if hex.len() != 16 {
        return None;
    }
    let mut bytes = [0u8; 8];
    for (i, slot) in bytes.iter_mut().enumerate() {
        *slot = u8::from_str_radix(&hex[i * 2..i * 2 + 2], 16).ok()?;
    }
    Some(u64::from_le_bytes(bytes))
}

fn parse_fingerprint_json(path: &Path) -> Option<FingerprintMeta> {
    let text = fs::read_to_string(path).ok()?;
    let val: serde_json::Value = serde_json::from_str(&text).ok()?;
    let profile = val.get("profile")?.as_u64()?;
    let dep_hashes = val
        .get("deps")
        .and_then(|d| d.as_array())
        .map(|arr| arr.iter().filter_map(|item| item.as_array()?.get(3)?.as_u64()).collect())
        .unwrap_or_default();
    Some(FingerprintMeta { profile, dep_hashes })
}

fn invalidate_unit(u: &DiscoveredUnit) {
    let _ = fs::remove_file(&u.hash_file);
    let _ = fs::remove_file(&u.dep_file);
}

fn proc_macro_cache_file(artifact: &Path) -> PathBuf {
    let mut name = artifact.file_name().unwrap_or_default().to_os_string();
    name.push(".proc-macro");
    artifact.parent().unwrap_or(Path::new(".")).join(".forge-ids").join(name)
}

fn is_proc_macro_dylib(path: &Path) -> bool {
    let started = SystemTime::now();
    let cache = proc_macro_cache_file(path);
    if let Ok(md) = fs::metadata(path)
        && store::settled(&md, started)
        && let Some(cur_stamp) = crate::wrapper::extern_stamp(&md)
        && let Ok(text) = fs::read_to_string(&cache)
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
    let Ok((data, stamp)) = crate::wrapper::read_with_stamp(path) else {
        return false;
    };
    let is_pm = crate::wrapper::contains(&data, b"__rustc_proc_macro_decls_");
    if let Some(st) = stamp {
        let _ = crate::wrapper::write_artifact_record(&cache, &format!("1\t{}\t{st}\n", is_pm as u8));
    }
    is_pm
}

fn depfile_target_paths(text: &str) -> Vec<PathBuf> {
    let mut out = Vec::new();
    for line in text.lines() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let Some((target, deps)) = line.split_once(": ") else { continue };
        if deps.trim().is_empty() {
            continue;
        }
        out.push(PathBuf::from(target.replace("\\ ", " ")));
    }
    out
}

fn classify_artifact_paths(paths: impl IntoIterator<Item = PathBuf>, fp_stem: &str) -> UnitClass {
    let mut has_codegen = false;
    let mut has_rmeta = false;
    let mut non_dylib_codegen = false;
    let mut dylib_artifact: Option<PathBuf> = None;

    for path in paths {
        let Some(name) = path.file_name().and_then(OsStr::to_str) else { continue };
        if name.starts_with('.') || name.ends_with(".dll.lib") {
            continue;
        }
        match path.extension().and_then(OsStr::to_str) {
            Some("d" | "pdb" | "dwp" | "forge-lto" | "o" | "obj" | "exp") => {}
            Some("rmeta") => has_rmeta = true,
            Some("dylib" | "so" | "dll") => {
                has_codegen = true;
                dylib_artifact = Some(path);
            }
            _ => {
                has_codegen = true;
                non_dylib_codegen = true;
            }
        }
    }

    if !has_codegen {
        return UnitClass::CheckOnly;
    }
    if !has_rmeta && !non_dylib_codegen && dylib_artifact.as_deref().is_some_and(is_proc_macro_dylib) {
        return UnitClass::ProcMacro;
    }
    if fp_stem.starts_with("lib-") {
        UnitClass::Lib
    } else {
        UnitClass::TargetCodegen
    }
}

struct DiscoverState {
    scan_started: SystemTime,
    all_settled: bool,
    units: Vec<DiscoveredUnit>,
}

/// All of the small file `f` (a dependency file: a few hundred bytes),
/// read until its end. `read_to_end` first asks for the file's size and
/// position, two more system calls for every unit a scan reads.
fn read_small_file(f: &mut fs::File, out: &mut Vec<u8>) -> io::Result<()> {
    let mut chunk = [0u8; 4096];
    loop {
        match f.read(&mut chunk) {
            Ok(0) => return Ok(()),
            Ok(n) => out.extend_from_slice(&chunk[..n]),
            Err(e) if e.kind() == io::ErrorKind::Interrupted => {}
            Err(e) => return Err(e),
        }
    }
}

fn discover_units_in_fp_dir(
    fp_dir: &Path,
    out_dir: Option<PathBuf>,
    unit_hash: &str,
    layout: UnitLayout,
    dir_idx: u32,
    state: &mut DiscoverState,
) {
    let Ok(entries) = fs::read_dir(fp_dir) else { return };
    // The directory's listing says which files are there, and what they
    // are: no `stat` per hash file. (A link is followed, as `is_file` does.)
    let listed: Vec<(OsString, Option<fs::FileType>)> = entries.flatten().map(|e| (e.file_name(), e.file_type().ok())).collect();
    let is_file = |name: &str| {
        listed.iter().any(|(n, kind)| {
            n == name
                && match kind {
                    Some(kind) if !kind.is_symlink() => kind.is_file(),
                    _ => fp_dir.join(name).is_file(),
                }
        })
    };
    for (name, _) in &listed {
        let Some(name) = name.to_str() else { continue };
        let Some(fp_stem) = name.strip_suffix(".json") else { continue };
        if fp_stem.starts_with("run-build-script-") || fp_stem.starts_with("doc-") {
            continue;
        }
        if !is_file(fp_stem) {
            continue;
        }
        let hash_file = fp_dir.join(fp_stem);
        let dep_name = OsString::from(format!("dep-{fp_stem}"));
        let dep_file = fp_dir.join(&dep_name);
        let Ok(mut f) = fs::File::open(&dep_file) else { continue };
        let mut dep_bytes = Vec::new();
        if read_small_file(&mut f, &mut dep_bytes).is_err() {
            continue;
        }
        let dep_stamp = store::FileIdentity::from_file(&f)
            .filter(|id| dep_bytes.len() as u64 == id.len && id.settled(state.scan_started));
        if dep_stamp.is_none() {
            state.all_settled = false;
        }
        let has_forge_dep = ConfigScope::recorded_in(&dep_bytes);
        state.units.push(DiscoveredUnit {
            out_dir: out_dir.clone(),
            unit_hash: unit_hash.to_owned(),
            fp_stem: fp_stem.to_owned(),
            hash_file,
            dep_file,
            json_file: fp_dir.join(name),
            has_forge_dep,
            layout,
            dir_idx,
            dep_name,
            dep_stamp,
        });
    }
}

fn try_fp_scan_cache(profile_dir: &Path, scan_started: SystemTime) -> bool {
    let cache_path = profile_dir.join(FP_SCAN_CACHE_FILE);
    let Ok(raw) = fs::read(&cache_path) else { return false };
    let Some(mut cache) = FpScanCache::decode(&raw) else { return false };

    // One `stat` per watched directory and dependency file, on several
    // threads: a large workspace has a thousand of them, and the system
    // calls are the whole cost of a build with nothing to do.
    let watched = cache.dirs.len();
    let parts = par_ranges(watched + cache.units.len(), |range| -> Option<Vec<usize>> {
        let mut path_buf = PathBuf::with_capacity(profile_dir.as_os_str().len() + 96);
        let mut changed = Vec::new();
        for i in range {
            path_buf.clear();
            path_buf.push(profile_dir);
            if let Some(dir) = cache.dirs.get(i) {
                path_buf.push(&dir.rel_path);
                match dir.stamp {
                    None => match fs::metadata(&path_buf) {
                        Err(e) if e.kind() == io::ErrorKind::NotFound => {}
                        _ => return None,
                    },
                    Some(expected) => {
                        let matched = store::FileIdentity::from_path(&path_buf)
                            .is_some_and(|id| id.settled(scan_started) && id == expected);
                        if !matched {
                            match dir.kind {
                                WatchedDirKind::Root | WatchedDirKind::Pkg | WatchedDirKind::OtherHashDir => return None,
                                WatchedDirKind::FpFineGrained | WatchedDirKind::FpClassic => changed.push(i),
                            }
                        }
                    }
                }
            } else {
                let unit = &cache.units[i - watched];
                let dir_idx = unit.dir_idx as usize;
                path_buf.push(&cache.dirs[dir_idx].rel_path);
                path_buf.push(&unit.dep_name);
                let matched = store::FileIdentity::from_path(&path_buf)
                    .is_some_and(|id| id.settled(scan_started) && id == unit.stamp);
                if !matched {
                    changed.push(dir_idx);
                }
            }
        }
        Some(changed)
    });
    let mut changed_fp_dirs: HashSet<usize> = HashSet::new();
    for part in parts {
        let Some(changed) = part else { return false };
        changed_fp_dirs.extend(changed);
    }

    if changed_fp_dirs.is_empty() {
        return true;
    }

    // Incremental fast path: when only a handful of fingerprint dirs changed
    // (e.g. an edit-compile loop rebuilding 1-2 crates with Forge or rust-analyzer
    // updating a check-only unit), inspect only those dirs instead of rescanning
    // the whole profile directory.
    if changed_fp_dirs.len() > 32 {
        return false;
    }
    let non_forge_lib_set: HashSet<u64> = cache.non_forge_lib_hashes.iter().copied().collect();
    let empty_classic_depfiles: HashMap<(bool, String), PathBuf> = HashMap::new();
    let mut all_settled = true;
    let mut new_dir_stamps: HashMap<usize, store::FileIdentity> = HashMap::with_capacity(changed_fp_dirs.len());
    let mut new_units: Vec<WatchedUnit> = Vec::new();

    for &dir_idx in &changed_fp_dirs {
        let dir = &cache.dirs[dir_idx];
        let fp_dir = profile_dir.join(&dir.rel_path);
        let store::DirIdentity::Dir(Some(new_stamp)) = store::FileIdentity::dir_from_path(&fp_dir) else {
            return false;
        };
        if !new_stamp.settled(scan_started) {
            all_settled = false;
        }
        new_dir_stamps.insert(dir_idx, new_stamp);

        let (layout, out_dir, unit_hash) = match dir.kind {
            WatchedDirKind::FpFineGrained => {
                let Some(hash_dir) = fp_dir.parent() else { return false };
                let Some(unit_hash) = hash_dir.file_name().and_then(OsStr::to_str) else { return false };
                (UnitLayout::FineGrained, Some(hash_dir.join("out")), unit_hash.to_owned())
            }
            WatchedDirKind::FpClassic => {
                let Some(name) = fp_dir.file_name().and_then(OsStr::to_str) else { return false };
                let Some((_, unit_hash)) = name.rsplit_once('-') else { return false };
                (UnitLayout::Classic, None, unit_hash.to_owned())
            }
            _ => return false,
        };

        let mut discovered = DiscoverState { scan_started, all_settled, units: Vec::new() };
        discover_units_in_fp_dir(
            &fp_dir,
            out_dir,
            &unit_hash,
            layout,
            dir_idx as u32,
            &mut discovered,
        );
        all_settled = discovered.all_settled;

        for u in &discovered.units {
            if u.has_forge_dep {
                if !non_forge_lib_set.is_empty() {
                    let Some(meta) = parse_fingerprint_json(&u.json_file) else { return false };
                    if meta.dep_hashes.iter().any(|h| non_forge_lib_set.contains(h)) {
                        return false;
                    }
                }
            } else if layout == UnitLayout::FineGrained {
                if classify_unit(u, &empty_classic_depfiles) != UnitClass::CheckOnly {
                    return false;
                }
            } else {
                return false;
            }
            if let Some(st) = u.dep_stamp {
                new_units.push(WatchedUnit { dir_idx: u.dir_idx, dep_name: u.dep_name.clone(), stamp: st });
            }
        }
    }

    if all_settled {
        for (dir_idx, st) in new_dir_stamps {
            cache.dirs[dir_idx].stamp = Some(st);
        }
        cache.units.retain(|u| !changed_fp_dirs.contains(&(u.dir_idx as usize)));
        cache.units.extend(new_units);
        write_fp_scan_cache(profile_dir, &cache);
    }
    true
}

fn index_classic_depfiles(dir: &Path, is_example: bool, map: &mut HashMap<(bool, String), PathBuf>) {
    let Ok(entries) = fs::read_dir(dir) else { return };
    for entry in entries.flatten() {
        let name = entry.file_name();
        let Some(name) = name.to_str() else { continue };
        let Some(stem) = name.strip_suffix(".d") else { continue };
        let Some((_, hash)) = stem.rsplit_once('-') else { continue };
        if is_hex16(hash) {
            map.insert((is_example, hash.to_owned()), entry.path());
        }
    }
}

fn classify_unit(u: &DiscoveredUnit, classic_depfiles: &HashMap<(bool, String), PathBuf>) -> UnitClass {
    if u.fp_stem.starts_with("build-script-") {
        return UnitClass::BuildScript;
    }
    match u.layout {
        UnitLayout::FineGrained => {
            let Some(out_dir) = u.out_dir.as_deref() else { return UnitClass::CheckOnly };
            let Ok(entries) = fs::read_dir(out_dir) else { return UnitClass::CheckOnly };
            let paths = entries.flatten().filter_map(|e| {
                let ft = e.file_type().ok()?;
                (!ft.is_dir()).then(|| e.path())
            });
            classify_artifact_paths(paths, &u.fp_stem)
        }
        UnitLayout::Classic => {
            let is_example = u.fp_stem.starts_with("example-");
            let Some(dep_path) = classic_depfiles.get(&(is_example, u.unit_hash.clone())) else {
                return UnitClass::CheckOnly;
            };
            let Ok(text) = fs::read_to_string(dep_path) else { return UnitClass::CheckOnly };
            classify_artifact_paths(depfile_target_paths(&text), &u.fp_stem)
        }
    }
}

/// At most this many threads scan a profile directory's fingerprints, and
/// only with at least `FP_SCAN_PER_THREAD` entries each: the work is
/// `stat`, `readdir` and small reads, system calls that run side by side
/// on the file systems target directories live on, so a workspace of
/// several hundred units is checked in a fraction of the time.
const FP_SCAN_THREADS: usize = 8;
const FP_SCAN_PER_THREAD: usize = 32;

/// `f` over the indices `0..len`, split into contiguous ranges that run on
/// scoped threads; the results come back in the order of the ranges. A
/// small `len`, and a range whose thread cannot be started, run on this
/// thread. A panic in `f` is this thread's.
fn par_ranges<R: Send>(len: usize, f: impl Fn(std::ops::Range<usize>) -> R + Sync) -> Vec<R> {
    let threads = std::thread::available_parallelism()
        .map_or(1, |n| n.get())
        .min(FP_SCAN_THREADS)
        .min(len / FP_SCAN_PER_THREAD)
        .max(1);
    if threads == 1 {
        return vec![f(0..len)];
    }
    let chunk = len.div_ceil(threads);
    let f = &f;
    std::thread::scope(|s| {
        let started: Vec<_> = (0..len)
            .step_by(chunk)
            .map(|start| {
                let range = start..(start + chunk).min(len);
                let thread = std::thread::Builder::new().spawn_scoped(s, {
                    let range = range.clone();
                    move || f(range)
                });
                (range, thread.ok())
            })
            .collect();
        started
            .into_iter()
            .map(|(range, thread)| match thread {
                Some(thread) => thread.join().unwrap_or_else(|panic| std::panic::resume_unwind(panic)),
                None => f(range),
            })
            .collect()
    })
}

/// What a scan of (part of) a profile directory found: the directories to
/// watch, and the units in them (their `dir_idx` index `dirs`).
struct ScanPart {
    dirs: Vec<WatchedDir>,
    found: DiscoverState,
}

impl ScanPart {
    fn new(scan_started: SystemTime) -> ScanPart {
        ScanPart {
            dirs: Vec::new(),
            found: DiscoverState { scan_started, all_settled: cfg!(any(unix, windows)), units: Vec::new() },
        }
    }

    /// Watches the directory `rel_path` (`entry`: `Some(id)` when the
    /// directory exists, `None` when it does not), and returns its index.
    fn record(&mut self, kind: WatchedDirKind, rel_path: OsString, entry: Option<Option<store::FileIdentity>>) -> u32 {
        let stamp = entry.and_then(|id| {
            self.found.all_settled &= id.is_some_and(|id| id.settled(self.found.scan_started));
            id
        });
        let idx = self.dirs.len() as u32;
        self.dirs.push(WatchedDir { kind, rel_path, stamp });
        idx
    }

    /// Adds what another part found after what this one did.
    fn append(&mut self, part: ScanPart) {
        let offset = self.dirs.len() as u32;
        self.dirs.extend(part.dirs);
        self.found.units.extend(part.found.units.into_iter().map(|mut u| {
            u.dir_idx += offset;
            u
        }));
        self.found.all_settled &= part.found.all_settled;
    }
}

/// The entries of `dir` (path, name); none when it cannot be read.
fn dir_entries(dir: &Path) -> Vec<(PathBuf, OsString)> {
    fs::read_dir(dir).map(|rd| rd.flatten().map(|e| (e.path(), e.file_name())).collect()).unwrap_or_default()
}

/// Cargo 1.100+ fine-grained layout, `<profile>/build/<pkg>/<hash>/{fingerprint,out}`:
/// the packages `pkgs` of `build/`.
fn scan_fine_grained_pkgs(pkgs: &[(PathBuf, OsString)], scan_started: SystemTime) -> ScanPart {
    let mut part = ScanPart::new(scan_started);
    for (pkg_path, pkg_name) in pkgs {
        let store::DirIdentity::Dir(pkg_id) = store::FileIdentity::dir_from_path(pkg_path) else {
            continue;
        };
        let mut pkg_rel = PathBuf::from("build");
        pkg_rel.push(pkg_name);
        part.record(WatchedDirKind::Pkg, pkg_rel.clone().into_os_string(), Some(pkg_id));
        let Ok(hashes) = fs::read_dir(pkg_path) else { continue };
        for hash_entry in hashes.flatten() {
            let hash_name = hash_entry.file_name();
            let Some(unit_hash) = hash_name.to_str() else { continue };
            let hash_path = hash_entry.path();
            let fp_dir = hash_path.join("fingerprint");
            match store::FileIdentity::dir_from_path(&fp_dir) {
                store::DirIdentity::Dir(fp_id) => {
                    let fp_rel = pkg_rel.join(&hash_name).join("fingerprint");
                    let dir_idx = part.record(WatchedDirKind::FpFineGrained, fp_rel.into_os_string(), Some(fp_id));
                    discover_units_in_fp_dir(&fp_dir, Some(hash_path.join("out")), unit_hash, UnitLayout::FineGrained, dir_idx, &mut part.found);
                }
                _ => {
                    if let store::DirIdentity::Dir(hash_id) = store::FileIdentity::dir_from_path(&hash_path) {
                        part.record(WatchedDirKind::OtherHashDir, pkg_rel.join(&hash_name).into_os_string(), Some(hash_id));
                    }
                }
            }
        }
    }
    part
}

/// Classic Cargo layout, `<profile>/.fingerprint/<pkg>-<hash>/` + `deps/`:
/// the entries `entries` of `.fingerprint/`.
fn scan_classic_fp_dirs(entries: &[(PathBuf, OsString)], scan_started: SystemTime) -> ScanPart {
    let mut part = ScanPart::new(scan_started);
    for (dir_path, name) in entries {
        let Some(name_str) = name.to_str() else { continue };
        let Some((_, unit_hash)) = name_str.rsplit_once('-') else { continue };
        if !is_hex16(unit_hash) {
            continue;
        }
        let store::DirIdentity::Dir(dir_id) = store::FileIdentity::dir_from_path(dir_path) else {
            continue;
        };
        let fp_rel = Path::new(".fingerprint").join(name);
        let dir_idx = part.record(WatchedDirKind::FpClassic, fp_rel.into_os_string(), Some(dir_id));
        discover_units_in_fp_dir(dir_path, None, unit_hash, UnitLayout::Classic, dir_idx, &mut part.found);
    }
    part
}

/// Every unit of `profile_dir` in both layouts, and the directories that
/// tell when that changes.
fn discover_profile_units(profile_dir: &Path, scan_started: SystemTime) -> ScanPart {
    let mut scan = ScanPart::new(scan_started);
    for (root, classic) in [("build", false), (".fingerprint", true)] {
        let root_dir = profile_dir.join(root);
        match store::FileIdentity::dir_from_path(&root_dir) {
            store::DirIdentity::Dir(root_id) => {
                scan.record(WatchedDirKind::Root, OsString::from(root), Some(root_id));
                let entries = dir_entries(&root_dir);
                let parts = par_ranges(entries.len(), |range| {
                    if classic {
                        scan_classic_fp_dirs(&entries[range], scan_started)
                    } else {
                        scan_fine_grained_pkgs(&entries[range], scan_started)
                    }
                });
                for part in parts {
                    scan.append(part);
                }
            }
            store::DirIdentity::NotFound => {
                scan.record(WatchedDirKind::Root, OsString::from(root), None);
            }
            store::DirIdentity::NotDir | store::DirIdentity::OtherError => scan.found.all_settled = false,
        }
    }
    scan
}

/// Invalidates Cargo fingerprints for target codegen units in `profile_dir`
/// that were built by plain `cargo` (LLVM, lacking any of `forge`'s
/// configuration ids in their recorded dep-info: see `wrapper::ConfigScope`),
/// while preserving check-only `.rmeta` units and host code (build scripts,
/// proc-macros and the libraries only they link) so `cargo check` ↔
/// `forge check` and `cargo check` ↔ `forge build` never thrash. Host code
/// plain cargo compiled is LLVM's, which a Forge build takes as it is
/// whether or not it compiles host code itself (`--host-macros`): rustc
/// loads it, and the program is the same. A unit `forge` compiled is
/// cargo's to compile again: it depends on the configuration id of its
/// scope.
fn invalidate_plain_cargo_units(profile_dir: &Path) -> ScanOutcome {
    scan_plain_cargo_units(profile_dir, true)
}

fn refresh_plain_cargo_scan_cache(profile_dir: &Path) {
    let _ = scan_plain_cargo_units(profile_dir, false);
}

fn scan_plain_cargo_units(profile_dir: &Path, invalidate: bool) -> ScanOutcome {
    if !profile_dir.is_dir() {
        return ScanOutcome::NeedsPostBuildRefresh;
    }
    let scan_started = SystemTime::now();
    if try_fp_scan_cache(profile_dir, scan_started) {
        return ScanOutcome::CacheHit;
    }

    let ScanPart { dirs: watched_dirs, found: DiscoverState { mut all_settled, units, .. } } = discover_profile_units(profile_dir, scan_started);

    let finish_clean = |watched_dirs: Vec<WatchedDir>,
                        units: &[DiscoveredUnit],
                        non_forge_lib_hashes: Vec<u64>,
                        all_settled: bool|
     -> ScanOutcome {
        if all_settled {
            let watched_units: Option<Vec<WatchedUnit>> = units
                .iter()
                .map(|u| {
                    u.dep_stamp.map(|stamp| WatchedUnit {
                        dir_idx: u.dir_idx,
                        dep_name: u.dep_name.clone(),
                        stamp,
                    })
                })
                .collect();
            if let Some(watched_units) = watched_units {
                let cache = FpScanCache {
                    non_forge_lib_hashes,
                    dirs: watched_dirs,
                    units: watched_units,
                };
                write_fp_scan_cache(profile_dir, &cache);
                return ScanOutcome::CleanWritten;
            }
        }
        let _ = fs::remove_file(profile_dir.join(FP_SCAN_CACHE_FILE));
        ScanOutcome::NeedsPostBuildRefresh
    };

    // Fast path: every unit in this profile directory already came from Forge.
    if !units.iter().any(|u| !u.has_forge_dep) {
        return finish_clean(watched_dirs, &units, Vec::new(), all_settled);
    }

    let mut classic_depfiles = HashMap::new();
    if units.iter().any(|u| !u.has_forge_dep && u.layout == UnitLayout::Classic) {
        index_classic_depfiles(&profile_dir.join("deps"), false, &mut classic_depfiles);
        index_classic_depfiles(&profile_dir.join("examples"), true, &mut classic_depfiles);
    }

    let mut classes: Vec<Option<UnitClass>> = vec![None; units.len()];
    let mut has_non_forge_lib = false;
    let mut has_non_forge_candidate = false;
    for (i, u) in units.iter().enumerate() {
        if u.has_forge_dep {
            continue;
        }
        let cls = classify_unit(u, &classic_depfiles);
        classes[i] = Some(cls);
        match cls {
            UnitClass::Lib => {
                has_non_forge_lib = true;
                has_non_forge_candidate = true;
            }
            UnitClass::TargetCodegen => has_non_forge_candidate = true,
            _ => {}
        }
    }
    if !has_non_forge_candidate {
        return finish_clean(watched_dirs, &units, Vec::new(), all_settled);
    }

    // If there are no non-forge `Lib` units, every remaining non-forge unit is
    // already unambiguously classified without parsing fingerprint JSONs.
    if !has_non_forge_lib {
        let mut invalidated_any = false;
        for (i, u) in units.iter().enumerate() {
            if u.has_forge_dep {
                continue;
            }
            if classes[i] == Some(UnitClass::TargetCodegen) {
                invalidated_any = true;
                if invalidate {
                    invalidate_unit(u);
                }
            }
        }
        if invalidated_any {
            if invalidate {
                let _ = fs::remove_file(profile_dir.join(FP_SCAN_CACHE_FILE));
            }
            return ScanOutcome::NeedsPostBuildRefresh;
        }
        return finish_clean(watched_dirs, &units, Vec::new(), all_settled);
    }

    // Classify forge-built units too so we can see target profiles and target
    // dependency edges even when only a library dependency was rebuilt by plain cargo.
    if units.iter().any(|u| u.has_forge_dep && u.layout == UnitLayout::Classic) && classic_depfiles.is_empty() {
        index_classic_depfiles(&profile_dir.join("deps"), false, &mut classic_depfiles);
        index_classic_depfiles(&profile_dir.join("examples"), true, &mut classic_depfiles);
    }
    for (i, u) in units.iter().enumerate() {
        if u.has_forge_dep {
            classes[i] = Some(classify_unit(u, &classic_depfiles));
        }
    }

    let metas: Vec<Option<FingerprintMeta>> = units
        .iter()
        .enumerate()
        .map(|(i, u)| match classes[i] {
            Some(UnitClass::CheckOnly) | None => None,
            _ => parse_fingerprint_json(&u.json_file),
        })
        .collect();

    let mut target_profiles: HashSet<u64> = HashSet::new();
    let mut build_script_profiles: HashSet<u64> = HashSet::new();
    let mut libs_by_hash: HashMap<u64, Vec<usize>> = HashMap::new();
    let mut lib_hashes: Vec<Option<u64>> = vec![None; units.len()];
    for (i, u) in units.iter().enumerate() {
        let Some(meta) = metas[i].as_ref() else { continue };
        match classes[i] {
            Some(UnitClass::TargetCodegen) => {
                target_profiles.insert(meta.profile);
            }
            Some(UnitClass::BuildScript) => {
                build_script_profiles.insert(meta.profile);
            }
            Some(UnitClass::Lib) => {
                if let Some(fp_hash) = parse_fingerprint_hash(&u.hash_file) {
                    lib_hashes[i] = Some(fp_hash);
                    libs_by_hash.entry(fp_hash).or_default().push(i);
                }
            }
            _ => {}
        }
    }
    build_script_profiles.retain(|p| !target_profiles.contains(p));

    let bfs_libs = |seeds: Vec<usize>| -> HashSet<usize> {
        let mut visited: HashSet<usize> = HashSet::new();
        let mut queue: VecDeque<usize> = seeds.into_iter().collect();
        while let Some(cur) = queue.pop_front() {
            let Some(meta) = metas[cur].as_ref() else { continue };
            for &dep_hash in &meta.dep_hashes {
                let Some(candidates) = libs_by_hash.get(&dep_hash) else { continue };
                for &idx in candidates {
                    if visited.insert(idx) {
                        queue.push_back(idx);
                    }
                }
            }
        }
        visited
    };

    let bs_seeds: Vec<usize> = classes
        .iter()
        .enumerate()
        .filter_map(|(i, c)| (*c == Some(UnitClass::BuildScript)).then_some(i))
        .collect();
    let pm_seeds: Vec<usize> = classes
        .iter()
        .enumerate()
        .filter_map(|(i, c)| (*c == Some(UnitClass::ProcMacro)).then_some(i))
        .collect();
    let build_script_reachable = bfs_libs(bs_seeds);
    let proc_macro_reachable = bfs_libs(pm_seeds);

    let mut target_seeds: Vec<usize> = Vec::new();
    for (i, c) in classes.iter().enumerate() {
        match c {
            Some(UnitClass::TargetCodegen) => target_seeds.push(i),
            Some(UnitClass::Lib) => {
                let Some(meta) = metas[i].as_ref() else { continue };
                let is_host_dep = build_script_reachable.contains(&i)
                    || proc_macro_reachable.contains(&i)
                    || build_script_profiles.contains(&meta.profile);
                if !is_host_dep || target_profiles.contains(&meta.profile) {
                    target_seeds.push(i);
                }
            }
            _ => {}
        }
    }
    let mut target_reachable = bfs_libs(target_seeds.clone());
    target_reachable.extend(target_seeds);

    let mut invalidated_any = false;
    let mut non_forge_lib_hashes = Vec::new();
    for (i, u) in units.iter().enumerate() {
        if u.has_forge_dep {
            continue;
        }
        let should_invalidate = match classes[i] {
            Some(UnitClass::CheckOnly | UnitClass::BuildScript | UnitClass::ProcMacro) | None => false,
            Some(UnitClass::TargetCodegen) => true,
            Some(UnitClass::Lib) => {
                let profile = metas[i].as_ref().map(|m| m.profile);
                let is_host_only = !target_reachable.contains(&i)
                    && !profile.is_some_and(|p| target_profiles.contains(&p))
                    && (profile.is_some_and(|p| build_script_profiles.contains(&p))
                        || build_script_reachable.contains(&i)
                        || proc_macro_reachable.contains(&i));
                !is_host_only
            }
        };
        if should_invalidate {
            invalidated_any = true;
            if invalidate {
                invalidate_unit(u);
            }
        } else if classes[i] == Some(UnitClass::Lib) {
            match lib_hashes[i] {
                Some(h) => non_forge_lib_hashes.push(h),
                None => all_settled = false,
            }
        }
    }

    if invalidated_any {
        if invalidate {
            let _ = fs::remove_file(profile_dir.join(FP_SCAN_CACHE_FILE));
        }
        ScanOutcome::NeedsPostBuildRefresh
    } else {
        finish_clean(watched_dirs, &units, non_forge_lib_hashes, all_settled)
    }
}

fn invalidate_plain_cargo_fingerprints(
    parsed: &CargoArgs,
    cwd: &Path,
    project_dir: &Path,
    tc: &Toolchain,
    targets: &[String],
    pre_resolved_build_dir: Option<&Result<PathBuf, BuildDirUnresolved>>,
) -> Vec<(PathBuf, ScanOutcome)> {
    // Cargo refuses the profile name: it builds nothing to invalidate.
    let Some(prof) = profile_dir_name(&parsed.profile) else {
        return Vec::new();
    };
    let build_dir = match pre_resolved_build_dir {
        Some(Ok(dir)) => dir.clone(),
        Some(Err(_)) => workspace_root(project_dir).unwrap_or_else(|| project_dir.to_path_buf()).join("target"),
        None => resolve_build_dir(parsed, cwd, project_dir, tc),
    };
    let mut refresh = Vec::new();
    let mut run_one = |dir: PathBuf| {
        let outcome = invalidate_plain_cargo_units(&dir);
        if outcome != ScanOutcome::CacheHit {
            refresh.push((dir, outcome));
        }
    };
    if targets.is_empty() {
        run_one(build_dir.join(prof));
        return refresh;
    }
    for t in targets {
        let triple_dir = if t.ends_with(".json") {
            Path::new(t).file_stem().map(OsStr::to_os_string)
        } else {
            Some(OsString::from(t))
        };
        if let Some(triple_dir) = triple_dir {
            run_one(build_dir.join(triple_dir).join(prof));
        }
    }
    refresh
}

/// Runs the cargo command `parsed` with the backend, the store and the
/// parallel frontend set up. A path install builds only its selected
/// binaries and consumes Cargo's JSON artifact messages.
pub fn run_cargo(parsed: &CargoArgs, kind: Kind, install_bins: bool) -> CargoRun {
    run_cargo_traced(parsed, kind, install_bins, FrontTrace::from_env(), None)
}

fn emit_note(replay_notes: &mut Vec<String>, quiet: bool, msg: &str) {
    if !quiet {
        let line = format!("forge: {msg}");
        eprintln!("{line}");
        replay_notes.push(line);
    }
}

fn run_cargo_traced(
    parsed: &CargoArgs,
    kind: Kind,
    install_bins: bool,
    mut trace: FrontTrace,
    noop_state: Option<crate::noop_seal::NormalRunState>,
) -> CargoRun {
    let mut replay_notes: Vec<String> = Vec::new();
    trace.enter(FrontSpan::StoreAndToolchain);
    let cwd = invocation_dir(parsed);
    let project_dir = parsed.project.as_ref().map_or_else(|| cwd.clone(), |p| cwd.join(p));
    let store_root = Store::resolve_root(&project_dir).path;
    let tc = match find_toolchain_in(parsed.toolchain.as_deref(), &cwd) {
        Ok(tc) => tc,
        Err(e) => {
            eprintln!("forge: {e}");
            return CargoRun { code: 101, stdout: String::new(), rustc_version: String::new() };
        }
    };
    if !parsed.quiet
        && let Some(notice) = cargo_notice(tc.cargo(), &pass_through_cargo())
    {
        emit_note(&mut replay_notes, parsed.quiet, &notice);
    }
    trace.enter(FrontSpan::PowerAndSession);
    let (budget, jobs) = match power_plan(parsed, &tc) {
        Ok(plan) => plan,
        Err(e) => {
            eprintln!("forge: {e}");
            return CargoRun { code: 101, stdout: String::new(), rustc_version: String::new() };
        }
    };
    // The session log, its link-tool answers and memos live in a fresh
    // private directory: a predictable name in a shared `/tmp` could be a
    // symlink planted by another user (see `private_tmp`).
    let session_dir = private_session();
    let session_path = session_dir.as_ref().map(|(_, log)| log.clone());
    let link_tools = if is_frontend_check(parsed.subcommand.as_deref()) {
        LinkTools(None)
    } else {
        session_path.as_deref().map_or(LinkTools(None), LinkTools::find)
    };
    #[cfg(windows)]
    let owner = session_path.as_deref().and_then(|path| windows_session(path).ok());
    #[cfg(windows)]
    let session = owner.as_ref().and(session_path.as_deref());
    #[cfg(not(windows))]
    let session = session_path.as_deref();
    let read_log = || session.and_then(|path| fs::read_to_string(path).ok()).unwrap_or_default();
    let mut cmd = Command::new(&tc.cargo);
    clear_plugin_env(&mut cmd);
    // Never forward FORGE_TRACE, FORGE_FAST_NOOP, or FORGE_TURBO to Cargo or wrapper
    // subprocesses so they cannot enter `wrapper::tracks_env` and bust store keys.
    let (turbo_on, turbo_warning) = parse_turbo_var(std::env::var_os(FORGE_TURBO_ENV).as_deref());
    cmd.env_remove(FORGE_TRACE_ENV);
    cmd.env_remove(crate::noop_seal::FORGE_FAST_NOOP_ENV);
    cmd.env_remove(FORGE_TURBO_ENV);
    if let Some(ref warn) = turbo_warning {
        emit_note(&mut replay_notes, parsed.quiet, &format!("warning: {warn}"));
    }
    // `FORGE_TURBO`: enable per-CGU O1+ function opt/codegen cache unless `FORGE_CGU_CACHE` is
    // explicitly set by the user.
    let (_, cgu_cache_source) = resolve_cgu_cache_setting(std::env::var_os(FORGE_CGU_CACHE_ENV).as_deref(), turbo_on);
    if cgu_cache_source == SettingSource::Turbo {
        cmd.env(FORGE_CGU_CACHE_ENV, "1");
    }
    // `FORGE_DEV_DYLIB=1` stays a separate, explicit opt-in: `FORGE_TURBO` does not enable it.
    if let Some(log) = &parsed.timings_log {
        cmd.env(crate::timings::ENV, log);
    }
    let mut cached_config_texts: Option<Vec<(PathBuf, String)>> = None;
    // `FORGE_TIME`: the plugin's lines go to a file of the session, which
    // this process copies to its own stderr, and never to rustc's
    // (`forge_ir::time`). Only create `time.log` when `FORGE_TIME` is enabled
    // in the environment or referenced by Cargo configuration / `--config`.
    let time_env_enabled = forge::ir::time::enabled();
    let needs_time_log = if time_env_enabled
        || parsed
            .config_args
            .overrides
            .iter()
            .any(|o| !o.contains('=') || o.contains(forge::ir::time::ENV) || o.contains("include"))
    {
        true
    } else {
        let texts = get_config_texts(&mut cached_config_texts, &cwd);
        time_log_needed(false, &parsed.config_args.overrides, texts)
    };
    let time_lines = if needs_time_log {
        session_dir.as_ref().and_then(|(dir, _)| TimeLines::create(dir))
    } else {
        None
    };
    match &time_lines {
        Some(lines) => cmd.env(forge::ir::time::LOG_ENV, &lines.path),
        None => cmd.env_remove(forge::ir::time::LOG_ENV),
    };
    let mut cargo_args = parsed.cargo.clone();
    // Run the toolchain's binaries directly: no rustup proxy in front of
    // each of the hundreds of rustc processes.
    let bin = tc.rustc.parent().unwrap_or(Path::new(""));
    cmd.env("RUSTC", &tc.rustc);
    let rustdoc = bin.join(format!("rustdoc{}", std::env::consts::EXE_SUFFIX));
    let rustdoc_exists = rustdoc.is_file();
    cmd.env_remove("__FORGE_RUSTDOC").env_remove("__FORGE_RUSTDOC_BACKEND_FLAG");
    if rustdoc_exists {
        cmd.env("RUSTDOC", &rustdoc);
    }
    let current_exe = std::env::current_exe();
    if tc.name().is_some()
        && let Some(name) = bin.parent().and_then(|t| t.file_name())
    {
        cmd.env("RUSTUP_TOOLCHAIN", name);
    }
    if parsed.offline || offline_mode() {
        cmd.env("__FORGE_OFFLINE", "1");
    } else {
        cmd.env_remove("__FORGE_OFFLINE");
    }
    if offline_mode() && std::env::var_os("CARGO_NET_OFFLINE").is_none() {
        cmd.env("CARGO_NET_OFFLINE", "true");
    }
    let path = std::env::var_os("PATH").unwrap_or_default();
    let path = std::env::join_paths(std::iter::once(bin.to_path_buf()).chain(std::env::split_paths(&path))).unwrap_or(path);
    #[cfg(windows)]
    let native_cache_root: Option<PathBuf> = {
        cmd.env("PATH", path);
        None
    };
    #[cfg(unix)]
    let native_cache_root = crate::native_cache::configure(&mut cmd, path, parsed.no_store);
    if let Some(lib) = bin.parent().map(|t| t.join("lib")) {
        let old = std::env::var("DYLD_FALLBACK_LIBRARY_PATH").ok().filter(|v| !v.is_empty());
        let old = old.unwrap_or_else(|| format!("{}/lib:/usr/local/lib:/usr/lib", home().display()));
        cmd.env("DYLD_FALLBACK_LIBRARY_PATH", format!("{}:{old}", lib.display()));
    }

    // `install <crate>` (from a registry or a git repository): cargo builds
    // in a temporary directory it does not mark as a target directory,
    // which the wrapper needs to find to use the store. Give it one.
    let elsewhere = parsed.subcommand.as_deref() == Some("install") && parsed.project.is_none();
    let mut temp_target: Option<crate::private_tmp::PrivateDir> = None;
    let has_target_dir = || ["CARGO_TARGET_DIR", "CARGO_BUILD_TARGET_DIR", "CARGO_BUILD_BUILD_DIR"].iter().any(|v| std::env::var_os(v).is_some())
        || parsed.cargo.iter().any(|a| a.starts_with("--target-dir") || a == "--list")
        || config_or_overrides_set_target_or_build_dir(parsed, &cwd);
    if elsewhere && !has_target_dir() {
        // Private and fresh: another user cannot pre-create it and swap
        // the binaries cargo is about to install.
        match crate::private_tmp::PrivateDir::new("install") {
            Ok(dir) => {
                cmd.env("CARGO_TARGET_DIR", dir.path());
                temp_target = Some(dir);
            }
            Err(e) => emit_note(&mut replay_notes, parsed.quiet, &format!("no private temporary target directory ({e}); cargo picks its own")),
        }
    }

    let rustc_id = compute_rustc_id(&tc);
    cmd.env("__FORGE_RUSTC_ID", &rustc_id);
    // The same installation under another path (`stable`, `1.100.1`) shares
    // the units of the store, once its files are known to be the same.
    let contents = (!parsed.no_store && tc.is_direct_rustc() && tc.name().is_some())
        .then(|| crate::toolchain_id::identify(&tc.rustc, &tc.version, tc.host()))
        .flatten();
    match &contents {
        Some(record) => cmd.env("__FORGE_RUSTC_CONTENTS", record),
        None => cmd.env_remove("__FORGE_RUSTC_CONTENTS"),
    };
    if !tc.is_direct_rustc() {
        let mut vh = Hasher::derive_key("forge store v3 rustc version");
        vh.field(&tc.version);
        cmd.env("__FORGE_RUSTC_UNDIRECT_DIR", &cwd);
        cmd.env("__FORGE_RUSTC_VERSION_HASH", vh.hex());
    } else {
        cmd.env_remove("__FORGE_RUSTC_UNDIRECT_DIR");
        cmd.env_remove("__FORGE_RUSTC_VERSION_HASH");
    }
    if tc.nightly() {
        cmd.env("__FORGE_RUSTC_NIGHTLY", "1");
    } else {
        cmd.env_remove("__FORGE_RUSTC_NIGHTLY");
    }
    cmd.env("__FORGE_HOST", tc.host());
    cmd.env("__FORGE_RUSTC_COMMIT", tc.version.lines().find_map(|l| l.strip_prefix("commit-hash: ")).unwrap_or(""));
    if !tc.sysroot().as_os_str().is_empty() {
        cmd.env("__FORGE_SYSROOT", tc.sysroot());
    } else {
        cmd.env_remove("__FORGE_SYSROOT");
    }
    let env_linker = std::env::var("FORGE_LINKER").ok();
    let no_lld = std::env::var_os("FORGE_NO_LLD").is_some_and(|v| !v.is_empty() && v != "0");
    cmd.env_remove("FORGE_NO_LLD")
        .env_remove("__FORGE_NO_LLD")
        .env_remove("FORGE_LINKER")
        .env_remove("__FORGE_LINKER");
    let forge_home = store::forge_home();
    let config_linker = store::load_trusted_build_linker(&forge_home);
    let path_env = std::env::var_os("PATH");
    let resolved_linker = resolve_build_linker_with(
        tc.host(),
        &tc.version,
        (!tc.sysroot().as_os_str().is_empty()).then(|| tc.sysroot()),
        &forge_home,
        path_env.as_deref(),
        env_linker.as_deref(),
        no_lld,
        config_linker,
        turbo_on,
        true,
    );
    if let Some(ref warn) = resolved_linker.warning {
        emit_note(&mut replay_notes, parsed.quiet, &format!("warning: {warn}"));
    }
    if let Some(mode) = resolved_linker.env_no_lld {
        cmd.env("__FORGE_NO_LLD", mode);
    }
    if let Some(ref val) = resolved_linker.env_linker {
        cmd.env("__FORGE_LINKER", val);
    }
    cmd.env_remove(crate::wrapper::HOST_LINKER_ENV).env_remove(crate::wrapper::INTERNAL_HOST_LINKER_ENV);
    let (keep_host_linker, host_linker_warning) =
        resolve_keep_host_linker(tc.host(), std::env::var(crate::wrapper::HOST_LINKER_ENV).ok().as_deref());
    if let Some(warn) = host_linker_warning {
        emit_note(&mut replay_notes, parsed.quiet, &format!("warning: {warn}"));
    }
    if keep_host_linker {
        cmd.env(crate::wrapper::INTERNAL_HOST_LINKER_ENV, "keep");
    }
    cmd.env_remove("__FORGE_CROSS");
    // Proc-macros and host libraries through Forge too (see `wrapper.rs`,
    // "Host code"), unless `--no-host-macros` or `FORGE_HOST_MACROS=0`
    // says otherwise. The wrapper is told with `__FORGE_HOST_MACROS`; the
    // variable itself is the front-end's, and the plugin never sees it.
    let (host_macros, host_macros_asked) = host_macros(parsed, std::env::var("FORGE_HOST_MACROS").ok().as_deref());
    cmd.env_remove("FORGE_HOST_MACROS").env_remove("__FORGE_HOST_MACROS");
    // `--no-llvm-fallback` / `FORGE_NO_LLVM_FALLBACK=1`: the wrapper is told
    // with `__FORGE_NO_LLVM_FALLBACK`. Target code this build would give to
    // LLVM is a note, or with the option, an error that stops the build.
    let strict = no_llvm_fallback(parsed);
    cmd.env_remove("FORGE_NO_LLVM_FALLBACK").env_remove("__FORGE_NO_LLVM_FALLBACK");
    let dev_dylib = crate::dev_dylib::parse_toggle(std::env::var(crate::dev_dylib::ENV_FLAG).ok().as_deref());
    cmd.env_remove(crate::dev_dylib::ENV_FLAG)
        .env_remove(crate::dev_dylib::INTERNAL_ENV_FLAG)
        .env_remove(crate::dev_dylib::INTERNAL_NO_RELOCATE_ENV);
    if dev_dylib {
        cmd.env(crate::dev_dylib::INTERNAL_ENV_FLAG, "1");
    }
    // The wrapper sets the plugin's LLVM switch for one rustc only.
    cmd.env_remove(crate::wrapper::LLVM_CODEGEN_ENV);
    cmd.env_remove(crate::wrapper::PGO_USE_ID_ENV).env_remove(crate::wrapper::PGO_HOST_ENV);
    if strict {
        cmd.env("__FORGE_NO_LLVM_FALLBACK", "1");
    }
    // Not in the configuration ids: it changes no output.
    cmd.env_remove("__FORGE_LLVM_ASKED");
    if parsed.llvm {
        cmd.env("__FORGE_LLVM_ASKED", "1");
    }
    // The store, the compiler and the plugin whose host code can go back
    // to LLVM during the build (`wrapper::host_generation`).
    let mut host_state = None;
    let mut chosen_plugin: Option<PathBuf> = None;
    let mut chosen_backend_id: Option<String> = None;
    let mut broken = false;
    // A stable toolchain whose units Forge compiles with `RUSTC_BOOTSTRAP=1`.
    let mut stable_bootstrap = false;
    let mut refresh_after_build = Vec::new();
    let mut backend_targets = None;
    let mut cached_ws_root: Option<Option<PathBuf>> = None;
    let mut cached_build_dir: Option<Result<PathBuf, BuildDirUnresolved>> = None;
    let mut profile_rustflags: Option<Vec<String>> = None;
    trace.enter(FrontSpan::ChooseBackend);
    let backend_choice = choose_backend(parsed, kind, &tc);
    trace.enter(FrontSpan::ManifestAndProfile);
    match backend_choice {
        Ok((plugin, targets)) => {
            backend_targets = Some(targets.clone());
            let pgo = match Pgo::new(std::env::var_os(crate::wrapper::PGO_GEN_ENV).as_deref(), std::env::var_os(crate::wrapper::PGO_USE_ENV).as_deref()) {
                Ok(pgo) => pgo,
                Err(why) => return refuse(vec![format!("forge: error: {why}")], link_tools, tc.version),
            };
            // A check takes this path for its host code only: what is said
            // or done about target code is for the commands that have some.
            let generates_code = kind != Kind::Check;
            // Cargo omits --target for build scripts and their host dependencies.
            if targets.iter().any(|t| t != tc.host()) {
                cmd.env("__FORGE_CROSS", "1");
            }
            // The panic strategy stays what cargo makes it (unwinding by
            // default, and always for tests and benches). The wrapper only
            // needs to know which it is: in a `panic = "abort"` build, the
            // units that still unwind are host code and stay on LLVM.
            let prefix = format!("CARGO_PROFILE_{}", parsed.profile.to_uppercase().replace('-', "_"));
            let mut dir = cwd.clone();
            if let Some(project) = &parsed.project {
                dir = dir.join(project);
            }
            // `install <crate>` builds a package from the registry or a git
            // repository: the manifest here says nothing about its profile.
            let project = (!elsewhere).then(|| read_manifest(&dir)).flatten();
            let manifest = (!elsewhere).then(|| workspace_manifest(&dir, project.as_ref())).flatten();
            let profile = profile_settings(manifest.as_deref(), &parsed.profile);
            profile_rustflags = profile.rustflags.clone();
            let configured = std::env::var(format!("{prefix}_PANIC")).ok();
            let panic = configured.as_deref().or(profile.panic).unwrap_or("unwind");
            let panic_abort = crate::wrapper::is_panic_abort(panic);
            let wasm_target = targets.iter().any(|t| crate::wrapper::is_wasm32(t));
            // Doc tests: rustdoc compiles them itself, without the wrapper.
            let doc_flags = (kind == Kind::Tests).then(|| {
                let var = |name: &str| std::env::var(name).ok().filter(|v| !v.is_empty());
                let in_config = cargo_config_mentions_from(&cwd, &["rustdocflags"]);
                doctest_flags(var("CARGO_ENCODED_RUSTDOCFLAGS").as_deref(), var("RUSTDOCFLAGS").as_deref(), in_config, &plugin.to_string_lossy())
            });
            let rustdoc_wrapper = rustdoc_exists.then(|| current_exe.as_ref().ok().cloned()).flatten();
            // The target code this build gives to LLVM, known before
            // anything is changed: `--no-llvm-fallback` stops here.
            // (A check has no target code to give.)
            let mut llvm_units: Vec<&str> = Vec::new();
            // All supported wasm32 targets default to panic = "abort" in rustc,
            // and Cargo omits -C panic=unwind even for tests or panic = "unwind"
            // profiles. wasm32 only unwinds when rustflags pass -C panic=unwind,
            // and Forge compiles that with exception handling.
            let wasm_unwind = wasm_target && wasm_panic_unwind(&cwd, &parsed.config_args.overrides, &targets);
            let wasm_eh = wasm_unwind && wasm_exception_handling_possible(&cwd, &parsed.cargo);
            if generates_code && wasm_unwind && !wasm_eh {
                llvm_units.push("wasm32 units with -Cpanic=unwind without -Ctarget-feature=+exception-handling use LLVM");
            }
            if runs_doctests(parsed) {
                let forge_plugin = plugin.to_string_lossy();
                match &doc_flags {
                    Some(None) => llvm_units.push("rustdocflags are set in a cargo config: doc tests are compiled with LLVM"),
                    Some(Some((_, true))) if wasm_target && rustdoc_wrapper.is_none() => {
                        llvm_units.push("cannot wrap rustdoc: doc tests are compiled with LLVM");
                    }
                    // The user's choice, without the option.
                    Some(Some((flags, false))) if strict && doctest_backend(flags) != Some(forge_plugin.as_ref()) => {
                        llvm_units.push("rustdocflags select another codegen backend (-Zcodegen-backend): doc tests are compiled with it");
                    }
                    _ => {}
                }
            }
            if strict && !llvm_units.is_empty() {
                return refuse(llvm_units.into_iter().map(refused_error).collect(), link_tools, tc.version);
            }
            for why in llvm_units {
                emit_note(&mut replay_notes, parsed.quiet, why);
            }
            // The Forge backend has no LTO. Left on, the crate that links
            // would go to LLVM and find no bitcode in its dependencies.
            let lto_var = format!("{prefix}_LTO");
            let configured_lto = std::env::var(&lto_var).ok();
            let lto = configured_lto.as_deref().or(profile.lto);
            // The profile's LTO becomes Forge's whole-program mode
            // (`FORGE_LTO=1`): rustc itself is told nothing, and the
            // executable links its dependencies' Forge IR. A release
            // profile that does not mention LTO gets the mode too
            // (`FORGE_LTO=auto`: not for test harnesses, and without a
            // warning when a dependency has no IR); one that sets
            // `lto = false` or "off" does not. `FORGE_LTO` set by the user
            // decides either way (`FORGE_LTO=0`: off).
            let user_forge_lto_os = std::env::var_os("FORGE_LTO");
            let user_set_lto = user_forge_lto_os.is_some();
            let lto_plan = plan_forge_lto(
                profile.release,
                generates_code,
                lto,
                user_forge_lto_os.as_deref().map(|v| v.to_str().unwrap_or("")),
            );
            if lto_plan.warn_lto_off
                && let Some(warning) = lto_off_warning(&parsed.profile, lto, user_set_lto)
            {
                eprintln!("{warning}");
                replay_notes.push(warning);
            }
            match lto_plan.forge_lto {
                Some(Some(val)) => {
                    cmd.env("FORGE_LTO", val);
                }
                Some(None) => {
                    cmd.env_remove("FORGE_LTO");
                }
                None => {}
            }
            cmd.env_remove("__FORGE_EAGER_CRATES");
            let lto_mode = effective_env(&cmd, "FORGE_LTO");
            let has_deferred_target = if targets.is_empty() {
                is_deferred_target(tc.host())
            } else {
                targets.iter().any(|t| is_deferred_target(t))
            };
            let user_lazy = std::env::var_os("FORGE_LAZY_LIBS");
            let auto_lto = lto_mode.as_deref() == Some(OsStr::new("auto"));
            let profile_lto = !user_set_lto && lto_mode.as_deref() == Some(OsStr::new("1"));
            if has_deferred_target && user_lazy.as_deref() != Some(OsStr::new("0")) && (auto_lto || profile_lto) {
                if profile.eager_all || (!install_bins && publishes_rlib(parsed, &tc, &dir, project.as_ref())) {
                    cmd.env("FORGE_LAZY_LIBS", "0");
                } else {
                    if profile_lto && user_lazy.is_none() {
                        cmd.env("FORGE_LAZY_LIBS", "1");
                    }
                    if !profile.eager_crates.is_empty() {
                        cmd.env("__FORGE_EAGER_CRATES", profile.eager_crates.join(","));
                    }
                }
            }
            if !panic_abort || kind == Kind::Tests || parsed.unwind {
                cmd.env("__FORGE_UNWIND", "1");
            } else {
                cmd.env_remove("__FORGE_UNWIND");
            }
            let hash = backend_digest(&plugin).unwrap_or_default();
            let backend_id = format!("forge:{hash}");
            chosen_plugin = Some(plugin.clone());
            chosen_backend_id = Some(backend_id.clone());
            cmd.env("__FORGE_BACKEND", &plugin).env("__FORGE_BACKEND_ID", &backend_id);
            if !tc.nightly() {
                cmd.env("__FORGE_RUSTC_BOOTSTRAP", "1");
                stable_bootstrap = true;
            } else {
                cmd.env_remove("__FORGE_RUSTC_BOOTSTRAP");
            }
            // Host code is compiled for the machine that builds: the one
            // the plugin runs on (`choose_backend` checked the toolchain's).
            if host_macros && HOST_MACRO_HOST {
                let state = (store_root.clone(), rustc_id.clone(), backend_id);
                cmd.env("__FORGE_HOST_MACROS", crate::wrapper::host_generation(&state.0, &state.1, &state.2));
                host_state = Some(state);
            } else if host_macros && host_macros_asked {
                emit_note(&mut replay_notes, parsed.quiet, "--host-macros needs a macOS or Linux (glibc) Arm64/x64 host: proc-macros and host libraries are compiled with LLVM");
            }
            // Invalidate any plain-Cargo LLVM target codegen fingerprints in
            // this profile directory so Forge compiles target units instead of
            // silently reusing LLVM artifacts, without touching `check` `.rmeta`
            // or host code (build scripts, proc-macros and their libraries):
            // up to date, plain cargo's LLVM host code is as good as Forge's,
            // and compiling it again here would only have the next `cargo
            // check` (rust-analyzer) compile it again too. Not for a check: it
            // needs none of the target code LLVM made, and the next plain
            // `cargo build` would only compile it again.
            if generates_code && (!elsewhere || temp_target.is_none()) {
                trace.enter(FrontSpan::FpInvalidate);
                let ws_hint = cached_ws_root.get_or_insert_with(|| workspace_root(&project_dir)).clone();
                let resolved = cached_build_dir.get_or_insert_with(|| {
                    resolve_build_dir_exact(parsed, &cwd, &project_dir, ws_hint.as_deref(), Some(&tc))
                });
                refresh_after_build = invalidate_plain_cargo_fingerprints(parsed, &cwd, &dir, &tc, &targets, Some(resolved));
                trace.enter(FrontSpan::ManifestAndProfile);
            }
            if let Some(doc_flags) = doc_flags {
                // Doc tests another backend compiles link the libraries'
                // own objects. Only a command that runs doc tests pays for
                // that: `test --no-run`, or a selection without them,
                // keeps the configuration of `build`.
                let doctests = runs_doctests(parsed);
                match doc_flags {
                    Some((flags, added_backend)) => {
                        let mut forward_flags = true;
                        if added_backend && rustdoc_exists {
                            cmd.env("__FORGE_RUSTDOC_BACKEND_FLAG", format!("-Zcodegen-backend={}", plugin.display()));
                        }
                        if added_backend && wasm_target {
                            // LLVM doc tests need the native objects even
                            // when some libraries were built with panic=abort.
                            if doctests {
                                keep_native_code(&mut cmd);
                            }
                            match &rustdoc_wrapper {
                                Some(exe) => {
                                    cmd.env("RUSTDOC", exe).env("__FORGE_RUSTDOC", &rustdoc);
                                }
                                None => forward_flags = false,
                            }
                        }
                        // Another backend's doc tests link the libraries'
                        // own objects.
                        if doctests && doctest_backend(&flags) != Some(plugin.to_string_lossy().as_ref()) {
                            keep_native_code(&mut cmd);
                        }
                        if forward_flags {
                            cmd.env("CARGO_ENCODED_RUSTDOCFLAGS", flags);
                        }
                    }
                    None => {
                        // They link the libraries' own objects.
                        if doctests {
                            keep_native_code(&mut cmd);
                        }
                    }
                }
            }
            if generates_code && !install_bins && std::env::var("FORGE_BUILD_STD").is_ok_and(|v| !v.is_empty() && v != "0") {
                match build_std_args(parsed, &tc, &targets, wasm_eh) {
                    Ok(args) => cargo_args = args,
                    Err(why) => emit_note(&mut replay_notes, parsed.quiet, &format!("FORGE_BUILD_STD: {why}: linking the toolchain's std")),
                }
            }
            // Apply after build_std_args, which replaces the argument list.
            lto_plan.apply_cargo_lto(&mut cmd, &mut cargo_args, parsed, &lto_var);
            if lto_plan.force_cargo_lto_false && kind == Kind::Tests {
                cmd.env("CARGO_PROFILE_TEST_LTO", "false").env("CARGO_PROFILE_BENCH_LTO", "false");
            }
            let opt_level = std::env::var(format!("{prefix}_OPT_LEVEL")).ok();
            let optimized = opt_level.map(|v| v != "0").or(profile.optimized).unwrap_or(profile.release);
            let has_target = !targets.is_empty() || cargo_args.iter().any(|a| a.starts_with("--target="));
            pgo.set_env(&mut cmd, parsed.subcommand.as_deref(), has_target, optimized);
        }
        Err(llvm) => {
            if strict && let Some(error) = whole_build_refusal(&llvm) {
                return refuse(vec![error], link_tools, tc.version);
            }
            match &llvm {
                Llvm::NoCode => {}
                Llvm::Expected(why) => emit_note(&mut replay_notes, parsed.quiet, &format!("compiling with LLVM: {why}")),
                // Even with --quiet.
                Llvm::Broken(why) => {
                    let msg = broken_warning(why);
                    eprintln!("{msg}");
                    replay_notes.push(msg);
                    broken = true;
                }
            }
            cmd.env_remove("__FORGE_BACKEND").env_remove("__FORGE_BACKEND_ID").env_remove("__FORGE_RUSTC_BOOTSTRAP");
            if std::env::var("FORGE_LTO").as_deref() == Ok("local") {
                cmd.env_remove("FORGE_LTO");
            }
        }
    }
    trace.enter(FrontSpan::ColdAndFrontend);
    let inject_json = noop_state.is_some()
        && !install_bins
        && !cargo_args.iter().any(|a| a == "--message-format" || a.starts_with("--message-format="));
    if inject_json {
        let at = (parsed.subcommand_at + 1).min(cargo_args.len());
        cargo_args.insert(at, "--message-format=json-render-diagnostics".to_string());
        // Piping Cargo's stderr to inspect for warnings would make Cargo see a
        // non-TTY stderr; preserve terminal colors when our stderr is a TTY and
        // neither CLI, env, nor Cargo config specifies an explicit color choice.
        let term_allows_color = match std::env::var_os("TERM") {
            Some(t) if t == "dumb" => false,
            #[cfg(unix)]
            None => false,
            _ => true,
        };
        if std::io::IsTerminal::is_terminal(&io::stderr())
            && noop_state.as_ref().is_some_and(|ns| ns.inv.color.is_none())
            && std::env::var_os("CARGO_TERM_COLOR").is_none()
            && std::env::var_os("NO_COLOR").is_none_or(|v| v.is_empty())
            && std::env::var_os("CLICOLOR").is_none_or(|v| v != "0")
            && term_allows_color
        {
            let texts = get_config_texts(&mut cached_config_texts, &cwd);
            let config_sets_color = parsed.config_args.overrides.iter().any(|o| o.contains("color"))
                || texts.iter().any(|(_, t)| t.contains("color"));
            if !config_sets_color {
                cmd.env("CARGO_TERM_COLOR", "always");
            }
        }
    }
    if jobs.forward {
        // Right after the subcommand: what follows can be the program's.
        let at = parsed.subcommand_at + 1;
        cargo_args.splice(at..at, ["-j".to_string(), jobs.count.to_string()]);
    }
    cmd.args(&cargo_args);
    // Workspace crates are shared between checkouts (see `wrapper.rs`,
    // "Workspace crates"). Cargo's dev builds are incremental, and the
    // store takes none of those: the first build of a target directory has
    // no incremental cache to lose, so the wrapper does without one there.
    cmd.env_remove("__FORGE_WORKSPACE_ROOT")
        .env_remove("__FORGE_COLD_TARGET")
        .env_remove("__FORGE_FRESH_PROFILE")
        .env_remove("__FORGE_RELOCATE")
        .env_remove("__FORGE_ALLOW_UNSTABLE_REMAP");
    let mut resolve_ws_root = || cached_ws_root.get_or_insert_with(|| workspace_root(&project_dir)).clone();
    if cfg!(unix) && crate::store::link_mode() == crate::store::LinkMode::Hardlink {
        let resolved = if !parsed.no_store && !elsewhere {
            let ws_hint = resolve_ws_root();
            Some(&*cached_build_dir.get_or_insert_with(|| {
                resolve_build_dir_exact(parsed, &cwd, &project_dir, ws_hint.as_deref(), Some(&tc))
            }))
        } else {
            None
        };
        if fresh_profile_target(
            parsed,
            &cwd,
            &project_dir,
            &tc,
            elsewhere,
            temp_target.is_some(),
            backend_targets.as_deref(),
            resolved,
        ) {
            cmd.env("__FORGE_FRESH_PROFILE", "1");
        }
    }
    let relocate = !elsewhere && std::env::var("FORGE_RELOCATE_WORKSPACE").map_or(true, |v| v != "0");
    if relocate {
        // What rustc writes depends on it: cargo must compile again when it
        // changes (see `compilation_config`).
        cmd.env("__FORGE_RELOCATE", "1");
    }
    let mut seeded_markers = Vec::new();
    if relocate
        && !parsed.no_store
        && let Some(root) = resolve_ws_root()
    {
        let builds = matches!(parsed.subcommand.as_deref(), Some("build" | "b" | "run" | "r" | "test" | "t"));
        let chosen = ["CARGO_INCREMENTAL", "CARGO_BUILD_INCREMENTAL"].iter().any(|v| std::env::var_os(v).is_some());
        if builds && !chosen {
            let resolved = cached_build_dir.get_or_insert_with(|| {
                resolve_build_dir_exact(parsed, &cwd, &project_dir, Some(&root), Some(&tc))
            });
            match target_profile_dirs_with(
                parsed,
                &cwd,
                &project_dir,
                Some(&root),
                Some(&tc),
                backend_targets.as_deref(),
                Some(resolved),
            ) {
                Ok(dirs) => {
                    if dirs_are_cold(&dirs) {
                        cmd.env("__FORGE_COLD_TARGET", "1");
                        seeded_markers = dirs
                            .into_iter()
                            .map(|dir| dir.join(SEEDED_MARKER))
                            .filter(|marker| marker.is_file())
                            .collect();
                    }
                }
                Err(BuildDirUnresolved(why)) if !why.is_empty() => {
                    emit_note(&mut replay_notes, parsed.quiet, &format!("incremental packs off: {why}"));
                }
                Err(_) => {}
            }
        }
        if !crate::wrapper::rustc_bootstrap_disabled() {
            cmd.env("__FORGE_ALLOW_UNSTABLE_REMAP", "1");
        }
        cmd.env("__FORGE_WORKSPACE_ROOT", root);
    } else if dev_dylib
        && let Some(root) = resolve_ws_root()
    {
        cmd.env("__FORGE_WORKSPACE_ROOT", root);
        if !relocate {
            cmd.env(crate::dev_dylib::INTERNAL_NO_RELOCATE_ENV, "1");
        }
    }
    // rustc's parallel frontend. Measured on cold release builds:
    // 19-26% less wall time for 13-24% more CPU with 4 threads, which is why
    // only `max` has 4 (see `power.rs`). rustc takes the extra threads from
    // its jobserver, so the machine is not oversubscribed. Build scripts and
    // small crates get one thread, unless `FORGE_THREADS` says how many
    // every unit has (see `wrapper::one_frontend_thread`). Units that already
    // carry `--jobs-frontend` or `-Zthreads` in rustflags keep their own flag
    // (`wrapper::frontend_threads_arg`), leaving host/dep store keys intact.
    let asked = std::env::var("FORGE_THREADS").is_ok_and(|v| !v.is_empty());
    let threads = frontend_threads(budget.threads, asked, broken);
    let llvm_threads = frontend_threads(budget.llvm_threads, asked, broken);
    let (threads, llvm_threads) = match frontend_threads_scope(tc.nightly(), stable_bootstrap, crate::wrapper::rustc_bootstrap_disabled()) {
        ThreadsScope::Every => (threads, llvm_threads),
        // Asked of the rustc only when it would get more than one thread.
        ThreadsScope::Forge => (threads.filter(|&n| n == 1 || stable_parallel_frontend(&tc.rustc, &tc.version, &cwd)), None),
        ThreadsScope::None => (None, None),
    };
    for (name, threads) in [("__FORGE_THREADS", threads), ("__FORGE_LLVM_THREADS", llvm_threads)] {
        match threads {
            Some(threads) => cmd.env(name, threads.to_string()),
            None => cmd.env_remove(name),
        };
    }
    if asked || broken {
        cmd.env_remove("__FORGE_ADAPTIVE_THREADS");
    } else {
        let effective_cores = Host.cores().min(jobs.count);
        let packages = if effective_cores <= power::LOW_CORE_LIMIT {
            resolve_ws_root().map_or(0, |root| power::lockfile_packages(&root.join("Cargo.lock")))
        } else {
            0
        };
        let apple_release = tc.host() == "aarch64-apple-darwin" && parsed.profile == "release";
        cmd.env("__FORGE_ADAPTIVE_THREADS", power::adaptive_threads_env(effective_cores, packages, apple_release));
    }
    trace.enter(FrontSpan::SchedulerStart);
    // Every build of the machine shares its cores. A number of jobs the user
    // asked for is theirs to have, if it is more than the mode's.
    let scheduled = if std::env::var("FORGE_SCHEDULER").is_ok_and(|v| v == "0") {
        None
    } else {
        scheduler::Build::start(&store::forge_home().join("scheduler"), budget.jobs.max(jobs.count), jobs.count)
            .map(|build| build.with_jobserver(power::inherited_jobserver(|name| std::env::var(name).ok().filter(|v| !v.is_empty()))))
            .ok()
    };
    match &scheduled {
        Some(build) => build.configure(&mut cmd),
        None => scheduler::disable(&mut cmd),
    }
    // The programs `run`, `test` and `bench` start are the user's: there,
    // only the compilers are clamped, by the wrapper.
    let clamp = budget.background && power::can_clamp();
    let runs_programs = matches!(parsed.subcommand.as_deref(), Some("run" | "r" | "test" | "t" | "bench"));
    cmd.env_remove("__FORGE_CLAMP");
    if clamp && runs_programs {
        cmd.env("__FORGE_CLAMP", "1");
    }
    if std::env::var_os("FORGE_VERBOSE").is_some() {
        let explicit_rustflags = if asked {
            None
        } else {
            let texts = get_config_texts(&mut cached_config_texts, &cwd);
            if profile_rustflags.is_none()
                && !elsewhere
                && (parsed.config_args.unstable.iter().any(|z| z == "profile-rustflags")
                    || texts.iter().any(|(_, t)| t.contains("profile-rustflags")))
            {
                let project = read_manifest(&project_dir);
                let manifest = workspace_manifest(&project_dir, project.as_ref());
                let profile = profile_settings(manifest.as_deref(), &parsed.profile);
                profile_rustflags = profile.rustflags;
            }
            let targets = backend_targets.as_deref().unwrap_or(&parsed.targets);
            explicit_rustflags_frontend_threads_with(
                &cwd,
                parsed.subcommand.as_deref(),
                &parsed.cargo,
                &parsed.config_args.overrides,
                texts,
                &parsed.profile,
                profile_rustflags.as_deref(),
                targets,
                tc.host(),
                |name| std::env::var(name).ok(),
            )
        };
        let thread_label = verbose_frontend_threads_label(threads, explicit_rustflags);
        emit_note(&mut replay_notes, parsed.quiet, &format!("{} jobs, {} front-end thread(s){}", jobs.count, thread_label, if clamp { ", utility QoS" } else { "" }));
    }
    // A unit LLVM links was found here by an earlier build (see below):
    // the libraries keep their native code.
    let note_dir = if parsed.project.is_some() {
        fs::canonicalize(&project_dir).unwrap_or_else(|_| project_dir.clone())
    } else {
        project_dir.clone()
    };
    let eager_note = eager_note_path(&cmd, &store_root, &note_dir);
    if eager_note.as_ref().is_some_and(|p| p.exists()) && std::env::var_os("FORGE_LAZY_LIBS").is_none() {
        cmd.env("FORGE_LAZY_LIBS", "0");
    }
    set_config_ids(&mut cmd);
    match &current_exe {
        Ok(exe) => {
            if !parsed.quiet && let Some(other) = configured_rustc_wrapper(parsed, &tc) {
                emit_note(&mut replay_notes, parsed.quiet, &wrapper_override_note(&other, parsed.no_store, &store_root, native_cache_root.as_deref()));
            }
            if kind == Kind::Tests && rustdoc_exists {
                cmd.env("RUSTDOC", exe).env("__FORGE_RUSTDOC", &rustdoc);
            }
            cmd.env("RUSTC_WRAPPER", exe).env("__FORGE_WRAPPER", "1");
            cmd.env("__FORGE_STORE", &store_root);
            if let Some(path) = session {
                cmd.env("__FORGE_SESSION", path);
            } else {
                cmd.env_remove("__FORGE_SESSION");
            }
            if parsed.no_store {
                cmd.env("__FORGE_NO_STORE", "1");
            }
            // The wrapper's own switch: rustc and the plugin never see it.
            cmd.env_remove("FORGE_EXPLAIN_MISSES");
            if explain_misses(parsed) {
                cmd.env("__FORGE_EXPLAIN", "1");
                cmd.env("__FORGE_EXPLAIN_RUSTC_VERSION", &hash::hex_of(tc.version.as_bytes())[..16]);
            } else {
                cmd.env_remove("__FORGE_EXPLAIN");
                cmd.env_remove("__FORGE_EXPLAIN_RUSTC_VERSION");
            }
        }
        Err(e) => emit_note(&mut replay_notes, parsed.quiet, &format!("cannot find my own path ({e}): building without the store or the Forge backend")),
    }
    // A crate the Forge backend cannot compile yet is recorded by the
    // wrapper, which compiles it with LLVM right away (`LLVM_RETRY` lines).
    // When it cannot (an executable LLVM links needs whole libraries, the
    // retry failed), the unit fails the build once, and cargo is run again
    // with LLVM for that crate.
    let mut stdout = String::new();
    let mut json_capture = crate::noop_seal::CargoJsonCapture::default();
    let mut captured_stderr: Vec<u8> = Vec::new();
    let mut stderr_truncated = false;
    let mut spawn = |cmd: &mut Command| -> std::io::Result<std::process::ExitStatus> {
        let mut clamped = None;
        let cmd = if clamp && !runs_programs { clamped.insert(power::clamped(cmd)) } else { cmd };
        if install_bins || inject_json {
            cmd.stdout(Stdio::piped());
        }
        if inject_json {
            cmd.stderr(Stdio::piped());
        }
        let mut cargo = scheduler::Build::spawn(scheduled.as_ref(), cmd)?;
        // When teeing Cargo's stderr/stdout under `inject_json`, ignore SIGPIPE
        // in the parent while Cargo is running so a closed downstream reader
        // (e.g. `FORGE_FAST_NOOP=1 forge build 2>&1 | head -1`) returns EPIPE
        // instead of killing `forge` mid-build and skipping cleanup.
        #[cfg(unix)]
        struct IgnoreSigpipeGuard(Option<libc::sighandler_t>);
        #[cfg(unix)]
        impl Drop for IgnoreSigpipeGuard {
            fn drop(&mut self) {
                if let Some(prev) = self.0 {
                    // SAFETY: restoring previous SIGPIPE disposition after tee thread has joined.
                    unsafe {
                        libc::signal(libc::SIGPIPE, prev);
                    }
                }
            }
        }
        #[cfg(unix)]
        let _sigpipe_guard = IgnoreSigpipeGuard(if inject_json {
            // SAFETY: setting SIGPIPE to SIG_IGN before spawning the scoped tee thread.
            Some(unsafe { libc::signal(libc::SIGPIPE, libc::SIG_IGN) })
        } else {
            None
        });
        stdout.clear();
        json_capture = crate::noop_seal::CargoJsonCapture::default();
        captured_stderr.clear();
        stderr_truncated = false;
        let child_out = cargo.child.stdout.take();
        let child_err = cargo.child.stderr.take();
        let (read_out, read_err) = std::thread::scope(|s| {
            let err_handle = child_err.map(|err| {
                let cap = &mut captured_stderr;
                let trunc = &mut stderr_truncated;
                s.spawn(move || crate::noop_seal::tee_stderr(err, cap, trunc))
            });
            let read_out = child_out.map(|mut out| {
                if inject_json {
                    json_capture.read_stream(out)
                } else {
                    out.read_to_string(&mut stdout).map(|_| ())
                }
            });
            let read_err = err_handle.map(|h| {
                h.join()
                    .unwrap_or_else(|_| Err(io::Error::other("stderr tee thread panicked")))
            });
            (read_out, read_err)
        });
        let status = cargo.child.wait()?;
        read_out.transpose()?;
        read_err.transpose()?;
        Ok(status)
    };
    // With `FORGE_TIME` on here, as the plugin prints them; otherwise
    // (cargo's `[env]`), once cargo is done.
    trace.enter(FrontSpan::CargoWait);
    let time_copy = time_lines.map(|lines| lines.copy_to_stderr(time_env_enabled));
    let mut run_started = SystemTime::now();
    let mut status = spawn(&mut cmd);
    trace.enter(FrontSpan::PostCargo);
    let mut fallbacks = 0;
    let mut warned: Vec<String> = Vec::new();
    let mut log = read_log();
    let mut eager = false;
    for _ in 0..100 {
        let new: Vec<&str> = log.lines().filter(|l| l.starts_with("fallback\t")).skip(fallbacks).collect();
        // A unit LLVM links needs the native code of its dependencies
        // (the wrapper's `Invocation::deferred_side`): once, the build
        // goes on with the libraries compiled whole, and the next builds
        // of this directory start that way.
        let persist_eager = log.lines().any(|l| l.starts_with("eager\t"));
        let wants_eager = !eager && (persist_eager || log.lines().any(|l| l.starts_with("repair\t")));
        if (new.is_empty() && !wants_eager) || status.as_ref().is_ok_and(|s| s.success()) {
            break;
        }
        if wants_eager {
            eager = true;
            cmd.env("FORGE_LAZY_LIBS", "0");
            if persist_eager && let Some(p) = &eager_note {
                let _ = p.parent().map(fs::create_dir_all);
                let _ = fs::write(p, b"");
            }
            set_config_ids(&mut cmd);
        }
        for line in &new {
            let f: Vec<&str> = line.split('\t').collect();
            eprintln!("{}", fallback_warning(f[1], f.get(4).unwrap_or(&""), false));
            warned.push(f[1].to_string());
        }
        fallbacks += new.len();
        // Host code that went back to LLVM did compile: cargo only
        // compiles it again under another configuration id.
        if let Some((store, rustc_id, backend_id)) = &host_state {
            cmd.env("__FORGE_HOST_MACROS", crate::wrapper::host_generation(store, rustc_id, backend_id));
            set_config_ids(&mut cmd);
        }
        trace.enter(FrontSpan::CargoWait);
        run_started = SystemTime::now();
        status = spawn(&mut cmd);
        trace.enter(FrontSpan::PostCargo);
        log = read_log();
    }
    if let Some(copy) = time_copy {
        copy.finish();
    }
    if status.as_ref().is_ok_and(std::process::ExitStatus::success) {
        for marker in seeded_markers {
            let _ = fs::remove_file(marker);
        }
    }
    for warning in retry_warnings(&log, &mut warned) {
        eprintln!("{warning}");
    }
    // The units an earlier build gave up on are compiled with LLVM without
    // another attempt: say it in every build that has them, including
    // up-to-date proc-macros and host libraries recorded in `.forge-host/`.
    let mut earlier_llvm: Vec<(String, String)> = log
        .lines()
        .filter(|l| l.starts_with("llvm\t"))
        .filter_map(|line| {
            let f: Vec<&str> = line.split('\t').collect();
            (f.len() >= 2).then(|| (f[1].to_string(), f.get(4).copied().unwrap_or("").to_string()))
        })
        .collect();
    if !strict
        && let Some((store_root, _, _)) = &host_state
        && let Some(prof) = profile_dir_name(&parsed.profile)
    {
        let ws_hint = cached_ws_root.get_or_insert_with(|| workspace_root(&project_dir)).clone();
        let build_dir = cached_build_dir.get_or_insert_with(|| {
            resolve_build_dir_exact(parsed, &cwd, &project_dir, ws_hint.as_deref(), Some(&tc))
        });
        if let Ok(dir) = build_dir {
            earlier_llvm.extend(crate::wrapper::persisted_host_llvm_fallbacks(&dir.join(prof), store_root));
        }
    }
    let mut host_lib_earlier: Vec<(String, String)> = Vec::new();
    for (krate, reason) in earlier_llvm {
        if reason.starts_with(crate::wrapper::HOST_LIB_REASON) {
            host_lib_earlier.push((krate, reason));
            continue;
        }
        if !warned.iter().any(|w| w == &krate) {
            let msg = fallback_warning(&krate, &reason, true);
            eprintln!("{msg}");
            replay_notes.push(msg);
            warned.push(krate);
        }
    }
    for (krate, reason) in host_lib_earlier {
        // A host library that went back to LLVM with a proc-macro: skip only
        // when the owning proc-macro was already reported above.
        let owner = reason
            .strip_prefix(crate::wrapper::HOST_LIB_REASON)
            .and_then(|rest| rest.strip_prefix('`'))
            .and_then(|rest| rest.strip_suffix('`'));
        if owner.is_some_and(|mac| warned.iter().any(|w| w == mac)) {
            continue;
        }
        if !warned.iter().any(|w| w == &krate) {
            let msg = fallback_warning(&krate, &reason, true);
            eprintln!("{msg}");
            replay_notes.push(msg);
            warned.push(krate);
        }
    }
    // `--no-llvm-fallback`: what the backend failed on, and LLVM did not
    // compile instead, and the units the wrapper stopped before rustc.
    let mut errors: Vec<String> = Vec::new();
    for line in log.lines() {
        let f: Vec<&str> = line.split('\t').collect();
        let why = match f[0] {
            "refused" => {
                let reason = f.get(4).unwrap_or(&"");
                if let Some(what) = reason.strip_prefix(crate::wrapper::HOST_REASON) {
                    format!(
                        "the proc-macro `{}`, compiled by the Forge backend, {what}: LLVM would compile it and the host libraries it links",
                        f[1]
                    )
                } else {
                    format!("{}: LLVM would compile it", backend_failure(f[1], reason))
                }
            }
            crate::wrapper::REFUSED_UNIT => format!("`{}` {}", f[1], f.get(4).unwrap_or(&"")),
            _ => continue,
        };
        let error = refused_error(&why);
        if !errors.contains(&error) {
            eprintln!("{error}");
            errors.push(error);
        }
    }
    // Such a crash failed the build, and rustc said how: this says that the
    // same command is worth running again. Or the wrapper ran rustc again
    // without the session, and this is all that is said of the crash.
    let mut crashed: Vec<&str> = Vec::new();
    for line in log.lines() {
        let f: Vec<&str> = line.split('\t').collect();
        let then = match f[0] {
            crate::wrapper::RESTORED_CRASH => "the next build compiles it without that session",
            crate::wrapper::RESTORED_KEPT => {
                "that session could not be removed from this target directory, and the next build may crash on it again: check the directory's permissions"
            }
            crate::wrapper::RESTORED_RETRY => "rustc was run again without that session",
            _ => continue,
        };
        if f.len() > 4
            && !crashed.contains(&f[1])
            && let Some(what) = restored_crash(f[1], f[4])
        {
            eprintln!("forge: note: {what}: {then}");
            crashed.push(f[1]);
        }
    }
    // What `--host-macros` saw and did not act on (see `wrapper.rs`, "Host
    // code"), once per crate.
    if host_state.is_some() {
        let failed = !status.as_ref().is_ok_and(|s| s.success());
        let mut noted: Vec<String> = Vec::new();
        for line in log.lines().filter(|line| line.starts_with("host")) {
            let f: Vec<&str> = line.split('\t').collect();
            if f.len() != 5 || noted.iter().any(|n| n == line) {
                continue;
            }
            match f[0] {
                // rustc died once: something else may have killed it.
                "hostretry" => eprintln!("forge: note: rustc {} while compiling `{}`, and compiled it when run again: nothing is blamed", f[4], f[1]),
                // The crate fails the same way whoever compiled its proc-macros.
                "hostclear" => eprintln!(
                    "forge: note: `{}` fails the same way with proc-macros compiled by LLVM: the Forge backend was not to blame, and the fallback is not remembered",
                    f[1]
                ),
                // A proc-macro that panics says what its author made it say,
                // whoever compiled it; a build that fails on one names the
                // option.
                "hostnote" if failed => eprintln!(
                    "forge: note: a proc-macro panicked while compiling `{}`; the Forge backend compiled the proc-macros it can load ({}). If the panic is not the macro's own, build with --no-host-macros to compare.",
                    f[1], f[4]
                ),
                _ => continue,
            }
            noted.push(line.to_string());
        }
    }
    if status.as_ref().is_ok_and(|s| s.success()) {
        for (profile_dir, outcome) in refresh_after_build {
            // No unit went through the wrapper: the scan before the build
            // wrote what it would write again. (Skipping it is only ever
            // slower: the next build checks every stamp it recorded.)
            if outcome == ScanOutcome::CleanWritten && session.is_some() && log.is_empty() {
                continue;
            }
            refresh_plain_cargo_scan_cache(&profile_dir);
        }
    }
    let show_summary = show_build_summary(parsed);
    if std::env::var_os("FORGE_VERBOSE").is_some() {
        // One line per rustc invocation: hit / miss, crate, bytes, ms, detail.
        for line in log.lines() {
            let readable = line.starts_with("explain\t") || line.starts_with(&format!("{}\t", crate::wrapper::IMPURE_EVENT));
            let line = if readable { crate::explain::readable(line) } else { line.to_owned() };
            eprintln!("forge:   {}", line.replace('\t', " "));
        }
    }
    if show_summary && let Some(s) = summarize(&log) {
        eprintln!("{s}");
    }
    // Asked for: even with `--quiet` or `run`.
    if explain_misses(parsed)
        && let Some(why) = crate::explain::summary(&log)
    {
        eprintln!("{why}");
    }
    if (std::env::var_os("FORGE_VERBOSE").is_some() || parsed.timings_log.is_some())
        && let Some(packs) = crate::explain::pack_summary(&log)
    {
        eprintln!("{packs}");
    }
    if show_summary {
        if let Some(note) = exdev_note(&log) {
            eprintln!("{note}");
        }
        if let Some(note) = s3_note(&log) {
            eprintln!("{note}");
        }
        for note in memory_notes(&log) {
            eprintln!("{note}");
        }
    }
    if let Some(ref ns) = noop_state
        && inject_json
    {
        let ws_hint = cached_ws_root.get_or_insert_with(|| workspace_root(&project_dir)).clone();
        let build_dir_res = cached_build_dir.get_or_insert_with(|| {
            resolve_build_dir_exact(parsed, &cwd, &project_dir, ws_hint.as_deref(), Some(&tc))
        });
        let build_dir_opt = build_dir_res.as_ref().ok().map(PathBuf::as_path);
        let prof_dir_name = profile_dir_name(&parsed.profile).unwrap_or(parsed.profile.as_str());
        let project_doc = read_manifest(&project_dir);
        let ws_doc = workspace_manifest(&project_dir, project_doc.as_ref());
        let profile_desc = crate::noop_seal::resolve_profile_description(
            ws_doc.as_deref(),
            &parsed.profile,
            &parsed.config_args.overrides,
        );
        let eff_targets = backend_targets.as_deref().unwrap_or(&parsed.targets);
        let seal_ctx = crate::noop_seal::SealContext {
            state: ns,
            run_started,
            cargo_success: status.as_ref().is_ok_and(std::process::ExitStatus::success),
            capture: &json_capture,
            captured_stderr: &captured_stderr,
            stderr_truncated,
            session_log: &log,
            cwd: &cwd,
            project_dir: &project_dir,
            ws_root: ws_hint.as_deref(),
            build_dir: build_dir_opt,
            profile_name: &parsed.profile,
            profile_dir_name: prof_dir_name,
            profile_desc,
            targets: eff_targets,
            config_overrides: &parsed.config_args.overrides,
            rustc_path: &tc.rustc,
            cargo_path: tc.cargo(),
            rustdoc_path: &rustdoc,
            sysroot: tc.sysroot(),
            host_target: tc.host(),
            plugin_path: chosen_plugin.as_deref(),
            store_root: &store_root,
            rustc_id: &rustc_id,
            backend_id: chosen_backend_id.as_deref(),
            eager_note: eager_note.as_deref(),
            linker_env: resolved_linker.env_linker.as_deref(),
            replay_notes,
        };
        crate::noop_seal::finalize_after_cargo(&seal_ctx);
    }
    if !parsed.no_store && compiled_anything(&log) {
        collect_after_build(&store_root);
    }
    if let Some(path) = session {
        let _ = fs::remove_file(path);
        let _ = fs::remove_file(crate::s3::breaker_file(path));
        let _ = fs::remove_dir_all(crate::wrapper::memo_dir(path));
    }
    link_tools.remove();
    drop(scheduled);
    // The store keeps what was compiled; dropping the directory removes it.
    drop(temp_target);
    trace.finish();
    CargoRun { code: finish(status), stdout, rustc_version: tc.version }
}

fn finish(status: std::io::Result<std::process::ExitStatus>) -> i32 {
    match status {
        // Killed by a signal: 128 + its number, as cargo and the shells say.
        #[cfg(unix)]
        Ok(s) => s.code().unwrap_or_else(|| 128 + std::os::unix::process::ExitStatusExt::signal(&s).unwrap_or(1)),
        #[cfg(not(unix))]
        Ok(s) => s.code().unwrap_or(1),
        Err(e) => {
            eprintln!("forge: cannot run cargo: {e}");
            127
        }
    }
}

/// `N[h|d|w]` (hours, days, weeks; days without a unit, fractions allowed).
fn parse_age(s: &str) -> Option<Duration> {
    let s = s.trim();
    let (num, secs) = match s.chars().last()? {
        'h' => (&s[..s.len() - 1], 3600.0),
        'd' => (&s[..s.len() - 1], 86400.0),
        'w' => (&s[..s.len() - 1], 7.0 * 86400.0),
        _ => (s, 86400.0),
    };
    let n: f64 = num.parse().ok()?;
    if n.is_sign_negative() {
        return None;
    }
    Duration::try_from_secs_f64(n * secs).ok()
}

fn store_config_usage(to_stderr: bool) {
    let text = "usage:\n  \
        forge store config                                show active store and config file\n  \
        forge store config set <PATH>                     set global store path\n  \
        forge store config set --project [DIR] <PATH>     set store path for a project directory (default: .)\n  \
        forge store config unset [--project [DIR]]        remove global or per-project store override\n  \
        forge store config set --max-size <N[K|M|G]>      after a build, collect a store above this size\n  \
        \x20                                                 in the background to 90% of it (store.max_size)\n  \
        forge store config unset --max-size               stop collecting the store after builds\n  \
        forge store config set incr-max-size <N[K|M|G]>   set incremental session pack LRU budget\n  \
        \x20                                                 (store.incr_max_size; default: 384 MiB, 0 disables)\n  \
        forge store config get incr-max-size              show active incremental session pack LRU budget\n  \
        forge store config unset incr-max-size            reset incremental pack budget to default (384 MiB)";
    if to_stderr {
        eprintln!("{text}");
    } else {
        println!("{text}");
    }
}

/// Refuses to rewrite `config.toml` while `[store.s3]` or `[build]` has a
/// parse error so `config set`/`unset` never silently drops those sections.
fn check_s3_preservable(cfg: &store::StoreConfig, cfg_file: &Path) -> Result<(), ()> {
    if let Some(why) = &cfg.s3_error {
        eprintln!(
            "forge: cannot update {}: invalid [store.s3] ({why}); fix or remove [store.s3] first",
            cfg_file.display()
        );
        return Err(());
    }
    if let Some(why) = &cfg.build_error {
        eprintln!(
            "forge: cannot update {}: invalid [build] ({why}); fix or remove [build] first",
            cfg_file.display()
        );
        return Err(());
    }
    Ok(())
}

/// Sets (`Some`) or removes `store.max_size` in `config.toml`.
fn update_max_size(home: &Path, cfg_file: &Path, max_size: Option<u64>) -> i32 {
    if !home.is_absolute() {
        eprintln!("forge: cannot update {}: FORGE_HOME ({}) must be an absolute path", cfg_file.display(), home.display());
        return 1;
    }
    let mut cfg = match store::load_trusted_config_strict(home) {
        Ok(Some((_, cfg))) => cfg,
        Ok(None) => store::StoreConfig::default(),
        Err(why) => {
            eprintln!("forge: cannot update {}: {why}", cfg_file.display());
            return 1;
        }
    };
    if max_size.is_none() && cfg.max_size.is_none() {
        println!("no store max_size configured");
        return 0;
    }
    if check_s3_preservable(&cfg, cfg_file).is_err() {
        return 1;
    }
    cfg.max_size = max_size;
    if let Err(e) = store::save_store_config(home, &cfg) {
        eprintln!("forge: cannot write {}: {e}", cfg_file.display());
        return 1;
    }
    match max_size {
        Some(bytes) => println!("store max_size set to {} ({}): builds collect the store in the background above it", store::format_size(bytes), human(bytes)),
        None => println!("removed store max_size"),
    }
    0
}

/// Sets (`Some`) or removes `store.incr_max_size` in `config.toml`.
fn update_incr_max_size(home: &Path, cfg_file: &Path, incr_max_size: Option<u64>) -> i32 {
    if !home.is_absolute() {
        eprintln!("forge: cannot update {}: FORGE_HOME ({}) must be an absolute path", cfg_file.display(), home.display());
        return 1;
    }
    let mut cfg = match store::load_trusted_config_strict(home) {
        Ok(Some((_, cfg))) => cfg,
        Ok(None) => store::StoreConfig::default(),
        Err(why) => {
            eprintln!("forge: cannot update {}: {why}", cfg_file.display());
            return 1;
        }
    };
    if incr_max_size.is_none() && cfg.incr_max_size.is_none() {
        println!("no store incr_max_size configured (default: {})", human(store::DEFAULT_INCR_MAX_BYTES));
        return 0;
    }
    if check_s3_preservable(&cfg, cfg_file).is_err() {
        return 1;
    }
    cfg.incr_max_size = incr_max_size;
    if let Err(e) = store::save_store_config(home, &cfg) {
        eprintln!("forge: cannot write {}: {e}", cfg_file.display());
        return 1;
    }
    match incr_max_size {
        Some(0) => println!("store incr_max_size set to 0 (0 B): incremental pack caching disabled"),
        Some(bytes) => println!(
            "store incr_max_size set to {} ({}): incremental packs are LRU-evicted above this budget",
            store::format_size(bytes),
            human(bytes)
        ),
        None => println!("removed store incr_max_size (default: {})", human(store::DEFAULT_INCR_MAX_BYTES)),
    }
    if std::env::var_os("FORGE_STORE_INCR_MAX_SIZE").is_some_and(|v| !v.is_empty()) {
        eprintln!("forge: note: FORGE_STORE_INCR_MAX_SIZE is set in the environment and overrides {}", cfg_file.display());
    }
    0
}

fn store_config_cmd(args: &[String]) -> i32 {
    let home = store::forge_home();
    let cwd = std::env::current_dir().unwrap_or_default();
    let cfg_file = store::config_path(&home);
    match args.first().map(String::as_str) {
        None => {
            let env_store = std::env::var_os("FORGE_STORE").filter(|s| !s.is_empty());
            let loaded = store::load_trusted_config_strict(&home);
            if let Err(ref why) = loaded {
                eprintln!("forge: warning: {why}");
            } else if let Ok(Some((_, ref cfg))) = loaded
                && let Some(ref why) = cfg.s3_error
            {
                eprintln!("forge: warning: invalid [store.s3] in {}: {why}", cfg_file.display());
            }
            let resolved = if let Some(s) = env_store {
                store::ResolvedStore { path: PathBuf::from(s), source: store::StoreSource::Env }
            } else if let Ok(Some((_, ref cfg))) = loaded {
                store::resolve_from_config(&home, &cwd, cfg)
            } else {
                store::ResolvedStore { path: home.join("store"), source: store::StoreSource::Default }
            };
            println!("store            {}", resolved.path.display());
            println!("source           {}", resolved.source.label());
            match loaded {
                Ok(Some((raw, _))) if raw.trim().is_empty() => {
                    println!("config           {} (empty)", cfg_file.display());
                }
                Ok(Some((raw, _))) => {
                    println!("config           {}", cfg_file.display());
                    println!("\n{}", raw.trim_end());
                }
                Ok(None) => {
                    println!("config           {} (not set)", cfg_file.display());
                }
                Err(_) => {
                    println!("config           {} (ignored)", cfg_file.display());
                }
            }
            0
        }
        Some("-h" | "--help") => {
            store_config_usage(false);
            0
        }
        Some("get") => {
            let rest = &args[1..];
            if rest.iter().any(|a| a == "-h" || a == "--help") {
                store_config_usage(false);
                return 0;
            }
            match rest {
                [key] if matches!(key.as_str(), "incr-max-size" | "--incr-max-size" | "incr_max_size") => {
                    let (bytes, source) = store::resolve_incr_max_size_with_source(&home);
                    if bytes == 0 {
                        println!("0 (0 B; {}, disabled)", source.label());
                    } else {
                        println!("{} ({}; {})", store::format_size(bytes), human(bytes), source.label());
                    }
                    0
                }
                _ => {
                    store_config_usage(true);
                    2
                }
            }
        }
        Some("set") => {
            let rest = &args[1..];
            if rest.iter().any(|a| a == "-h" || a == "--help") {
                store_config_usage(false);
                return 0;
            }
            let incr_max_size = match rest {
                [key, size] if matches!(key.as_str(), "incr-max-size" | "--incr-max-size" | "incr_max_size") => {
                    Some(size.as_str())
                }
                [flag] if flag.starts_with("--incr-max-size=") => Some(&flag["--incr-max-size=".len()..]),
                [key, ..] if matches!(key.as_str(), "incr-max-size" | "--incr-max-size" | "incr_max_size") => {
                    store_config_usage(true);
                    return 2;
                }
                _ => None,
            };
            if let Some(size) = incr_max_size {
                let Some(bytes) = parse_size(size) else {
                    eprintln!("forge: invalid size `{size}`: expected N[K|M|G] or 0, such as 384M");
                    return 2;
                };
                return update_incr_max_size(&home, &cfg_file, Some(bytes));
            }
            let max_size = match rest {
                [flag, size] if flag == "--max-size" => Some(size.as_str()),
                [flag] if flag.starts_with("--max-size=") => Some(&flag["--max-size=".len()..]),
                _ => None,
            };
            if let Some(size) = max_size {
                let Some(bytes) = parse_size(size).filter(|&bytes| bytes > 0) else {
                    eprintln!("forge: invalid size `{size}`: expected N[K|M|G] above 0, such as 8G");
                    return 2;
                };
                return update_max_size(&home, &cfg_file, Some(bytes));
            }
            let (project_dir, store_arg) = match rest {
                [path] if !path.starts_with('-') => (None, path.as_str()),
                [flag, path] if flag == "--project" && !path.starts_with('-') => (Some("."), path.as_str()),
                [flag, dir, path] if flag == "--project" && !dir.starts_with('-') && !path.starts_with('-') => {
                    (Some(dir.as_str()), path.as_str())
                }
                [flag, path] if flag.starts_with("--project=") && !path.starts_with('-') => {
                    (Some(&flag["--project=".len()..]), path.as_str())
                }
                [path, flag] if !path.starts_with('-') && flag == "--project" => (Some("."), path.as_str()),
                [path, flag] if !path.starts_with('-') && flag.starts_with("--project=") => {
                    (Some(&flag["--project=".len()..]), path.as_str())
                }
                _ => {
                    store_config_usage(true);
                    return 2;
                }
            };
            if store_arg.trim().is_empty() || project_dir.is_some_and(|d| d.trim().is_empty()) {
                store_config_usage(true);
                return 2;
            }
            if !home.is_absolute() {
                eprintln!(
                    "forge: cannot update {}: FORGE_HOME ({}) must be an absolute path",
                    cfg_file.display(),
                    home.display()
                );
                return 1;
            }
            let mut cfg = match store::load_trusted_config_strict(&home) {
                Ok(Some((_, cfg))) => cfg,
                Ok(None) => store::StoreConfig::default(),
                Err(why) => {
                    eprintln!("forge: cannot update {}: {why}", cfg_file.display());
                    return 1;
                }
            };
            let resolved_store = store::resolve_cli_path(store_arg, &cwd);
            let Some(store_str) = resolved_store.to_str() else {
                eprintln!("forge: store path is not valid UTF-8: {}", resolved_store.display());
                return 1;
            };
            if check_s3_preservable(&cfg, &cfg_file).is_err() {
                return 1;
            }
            if let Some(dir_arg) = project_dir {
                let resolved_dir = store::resolve_cli_path(dir_arg, &cwd);
                let Some(dir_str) = resolved_dir.to_str() else {
                    eprintln!("forge: project path is not valid UTF-8: {}", resolved_dir.display());
                    return 1;
                };
                cfg.projects.retain(|k, _| store::canonicalize_project_key(k, &home) != resolved_dir);
                cfg.projects.insert(dir_str.to_owned(), store_str.to_owned());
                if let Err(e) = store::save_store_config(&home, &cfg) {
                    eprintln!("forge: cannot write {}: {e}", cfg_file.display());
                    return 1;
                }
                println!("store for {} set to {}", resolved_dir.display(), resolved_store.display());
            } else {
                cfg.path = Some(store_str.to_owned());
                if let Err(e) = store::save_store_config(&home, &cfg) {
                    eprintln!("forge: cannot write {}: {e}", cfg_file.display());
                    return 1;
                }
                println!("global store set to {}", resolved_store.display());
            }
            if std::env::var_os("FORGE_STORE").is_some_and(|v| !v.is_empty()) {
                eprintln!("forge: note: FORGE_STORE is set in the environment and overrides {}", cfg_file.display());
            }
            0
        }
        Some("unset") => {
            let rest = &args[1..];
            if rest.iter().any(|a| a == "-h" || a == "--help") {
                store_config_usage(false);
                return 0;
            }
            if let [flag] = rest
                && flag == "--max-size"
            {
                return update_max_size(&home, &cfg_file, None);
            }
            if let [key] = rest
                && matches!(key.as_str(), "incr-max-size" | "--incr-max-size" | "incr_max_size")
            {
                return update_incr_max_size(&home, &cfg_file, None);
            }
            let project_dir = match rest {
                [] => None,
                [flag] if flag == "--project" => Some("."),
                [flag, dir] if flag == "--project" && !dir.starts_with('-') => Some(dir.as_str()),
                [flag] if flag.starts_with("--project=") => Some(&flag["--project=".len()..]),
                _ => {
                    store_config_usage(true);
                    return 2;
                }
            };
            if project_dir.is_some_and(|d| d.trim().is_empty()) {
                store_config_usage(true);
                return 2;
            }
            let mut cfg = match store::load_trusted_config_strict(&home) {
                Ok(Some((_, cfg))) => cfg,
                Ok(None) => {
                    println!("no store override configured");
                    return 0;
                }
                Err(why) => {
                    eprintln!("forge: cannot update {}: {why}", cfg_file.display());
                    return 1;
                }
            };
            if let Some(dir_arg) = project_dir {
                let resolved_dir = store::resolve_cli_path(dir_arg, &cwd);
                let before = cfg.projects.len();
                cfg.projects.retain(|k, _| store::canonicalize_project_key(k, &home) != resolved_dir);
                if cfg.projects.len() == before {
                    println!("no project store override configured for {}", resolved_dir.display());
                    return 0;
                }
                if check_s3_preservable(&cfg, &cfg_file).is_err() {
                    return 1;
                }
                if let Err(e) = store::save_store_config(&home, &cfg) {
                    eprintln!("forge: cannot write {}: {e}", cfg_file.display());
                    return 1;
                }
                println!("removed project store override for {}", resolved_dir.display());
            } else {
                if cfg.path.take().is_none() {
                    println!("no global store override configured");
                    return 0;
                }
                if check_s3_preservable(&cfg, &cfg_file).is_err() {
                    return 1;
                }
                if let Err(e) = store::save_store_config(&home, &cfg) {
                    eprintln!("forge: cannot write {}: {e}", cfg_file.display());
                    return 1;
                }
                println!("removed global store override");
            }
            0
        }
        Some(_) => {
            store_config_usage(true);
            2
        }
    }
}

fn store_s3_cmd(args: &[String]) -> i32 {
    match args.first().map(String::as_str) {
        Some("-h" | "--help") => {
            println!("usage: forge store s3 check");
            return 0;
        }
        Some("check") if args.len() == 1 => {}
        Some("check") if args[1..].iter().any(|a| a == "-h" || a == "--help") => {
            println!("usage: forge store s3 check");
            return 0;
        }
        Some("check") => {
            eprintln!("usage: forge store s3 check");
            return 2;
        }
        _ => {
            eprintln!("usage: forge store s3 check");
            return 2;
        }
    }
    let home = store::forge_home();
    let cfg = match crate::s3::resolve_active_config(&home) {
        Ok(Some(cfg)) => cfg,
        Ok(None) => {
            eprintln!(
                "forge: no S3 remote cache configured (set `[store.s3]` in {} or FORGE_STORE_S3_BUCKET)",
                store::config_path(&home).display()
            );
            return 1;
        }
        Err(e) => {
            eprintln!("forge: invalid S3 remote cache config: {e}");
            return 1;
        }
    };
    let endpoint_label = match &cfg.endpoint_raw {
        Some(ep) => ep.as_str(),
        None => "AWS S3 (default)",
    };
    let style = if cfg.path_style { "path-style" } else { "virtual-hosted" };
    let mode = if !cfg.is_read_only() {
        "read-write"
    } else if cfg.read_only_configured {
        "read-only (configured)"
    } else {
        "read-only (no credentials)"
    };
    let creds = cfg.auth.describe();
    println!("bucket           {}", cfg.bucket);
    println!("region           {}", cfg.region);
    println!("endpoint         {endpoint_label}");
    println!("style            {style}");
    println!("prefix           {}", cfg.prefix.as_deref().unwrap_or("(none)"));
    println!("mode             {mode}");
    println!("credentials      {creds}");
    println!("timeout          {}s", cfg.timeout_secs);

    let client = crate::s3::S3Client::new(cfg);
    match client.check_bucket() {
        Ok(code @ 200..=299) => {
            let readiness = if !client.is_read_only() {
                "read-write ready"
            } else {
                "read-only ready (writes disabled)"
            };
            println!("connection       ok (HTTP {code}; {readiness})");
            match client.head_missing_probe() {
                Ok(404) => {
                    println!("missing-key      ok (HTTP 404; s3:ListBucket confirmed)");
                    0
                }
                Ok(403) => {
                    eprintln!(
                        "forge: warning: S3 HEAD on missing key returned HTTP 403 instead of 404 (grant `s3:ListBucket` on this bucket/prefix so cache misses return 404 rather than 403)"
                    );
                    1
                }
                Ok(probe_code @ 200..=299) => {
                    eprintln!(
                        "forge: warning: S3 HEAD on missing key returned HTTP {probe_code} instead of 404 (the probe key exists, so cache misses cannot be told from hits)"
                    );
                    1
                }
                Ok(probe_code) => {
                    eprintln!(
                        "forge: warning: S3 HEAD on missing key returned unexpected HTTP {probe_code}"
                    );
                    1
                }
                Err(e) => {
                    eprintln!("forge: warning: S3 missing-key probe failed: {e}");
                    1
                }
            }
        }
        Ok(401) => {
            eprintln!("forge: S3 bucket check returned HTTP 401 Unauthorized (check credentials)");
            1
        }
        Ok(403) => {
            eprintln!(
                "forge: S3 bucket check returned HTTP 403 Forbidden (check credentials, region, or s3:ListBucket permission)"
            );
            1
        }
        Ok(404) => {
            eprintln!("forge: S3 bucket check returned HTTP 404 Not Found (bucket does not exist)");
            1
        }
        Ok(code @ (301 | 307)) => {
            eprintln!(
                "forge: S3 bucket check returned HTTP {code} redirect (check region or custom endpoint)"
            );
            1
        }
        Ok(code) => {
            eprintln!("forge: S3 bucket check returned HTTP {code}");
            1
        }
        Err(e) => {
            eprintln!("forge: S3 connectivity check failed: {e}");
            1
        }
    }
}

/// The usage line of `forge store status`, `path`, `gc` or `verify`.
fn store_usage(cmd: &str) -> &'static str {
    match cmd {
        "gc" => {
            "usage: forge store gc [--older-than AGE] [--max-size N[K|M|G]] [--all] [--lock-timeout SECS]\n       AGE: a number of days, or 12h / 2w / 1.5d (default: 30 days)\n       --lock-timeout SECS: wait up to this many whole seconds for each store's gc.lock (0: fail if busy; default: wait indefinitely). Does not limit collection time."
        }
        "verify" => "usage: forge store verify [--dry-run]",
        "path" => "usage: forge store path",
        _ => "usage: forge store status",
    }
}

/// The options of `forge store gc`, or None for a usage error. Each one that
/// takes a value also takes it as `--name=VALUE`.
fn gc_options(args: &[String]) -> Option<(GcOpts, Option<Duration>)> {
    let mut lock_timeout = None;
    let mut opts = GcOpts { older_than: Some(Duration::from_secs(30 * 86400)), max_bytes: None, all: false };
    let mut it = args.iter();
    while let Some(a) = it.next() {
        match a.as_str() {
            "--all" => opts.all = true,
            "--older-than" => opts.older_than = Some(parse_age(it.next()?)?),
            "--max-size" => opts.max_bytes = Some(parse_size(it.next()?)?),
            "--lock-timeout" => lock_timeout = Some(Duration::from_secs(it.next()?.parse().ok()?)),
            flag if flag.starts_with("--lock-timeout=") => lock_timeout = Some(Duration::from_secs(flag["--lock-timeout=".len()..].parse().ok()?)),
            flag if flag.starts_with("--older-than=") => opts.older_than = Some(parse_age(&flag["--older-than=".len()..])?),
            flag if flag.starts_with("--max-size=") => opts.max_bytes = Some(parse_size(&flag["--max-size=".len()..])?),
            _ => return None,
        }
    }
    Some((opts, lock_timeout))
}

/// `1 hit`, `2 hits`: a count with its noun in the singular or the plural.
fn counted(n: u64, one: &str, many: &str) -> String {
    format!("{n} {}", if n == 1 { one } else { many })
}

/// `forge store status | gc | verify | explain | path | config | s3 check`.
pub fn store_cmd(args: &[String]) -> i32 {
    match args.first().map(String::as_str) {
        Some("-h" | "--help") => {
            println!(
                "usage: forge store status | gc [--older-than AGE] [--max-size N[K|M|G]] [--all] [--lock-timeout SECS] | verify [--dry-run] | path | config [set [--project [DIR]] PATH | unset [--project [DIR]] | set --max-size N[K|M|G] | unset --max-size | set|get|unset incr-max-size [N[K|M|G]]] | s3 check"
            );
            println!("       AGE: a number of days, or 12h / 2w / 1.5d (default: 30 days)");
            println!("       forge store explain PACKAGE[@VERSION]   {}", crate::explain::STORE_EXPLAIN_HELP);
            return 0;
        }
        Some("config") => return store_config_cmd(&args[1..]),
        Some("s3") => return store_s3_cmd(&args[1..]),
        // Asked for, the usage goes to stdout and runs nothing, even after
        // other options (`forge store gc --all --help`).
        Some(cmd @ ("status" | "path" | "gc" | "verify")) if args[1..].iter().any(|a| a == "-h" || a == "--help") => {
            println!("{}", store_usage(cmd));
            return 0;
        }
        // These take nothing: a typo'd option must not run them.
        Some(cmd @ ("status" | "path")) if args.len() > 1 => {
            eprintln!("{}", store_usage(cmd));
            return 2;
        }
        _ => {}
    }
    let cwd = std::env::current_dir().unwrap_or_default();
    let resolved = Store::resolve_root(&cwd);
    let root = resolved.path;
    let open = || Store::open(&root).map_err(|e| eprintln!("forge: cannot open the store at {}: {e}", root.display()));
    match args.first().map(String::as_str) {
        Some("path") => println!("{}", root.display()),
        Some("explain") => {
            let usage = format!("usage: forge store explain PACKAGE[@VERSION]   {}", crate::explain::STORE_EXPLAIN_HELP);
            let spec = match &args[1..] {
                [flag] if flag == "-h" || flag == "--help" => {
                    println!("{usage}");
                    return 0;
                }
                [spec] if !spec.starts_with('-') => spec,
                _ => {
                    eprintln!("{usage}");
                    return 2;
                }
            };
            let (package, version) = match spec.split_once('@') {
                Some((package, version)) => (package, Some(version)),
                None => (spec.as_str(), None),
            };
            // `""`, `serde@`, `@1.0`: no package, or an empty version.
            if package.is_empty() || version == Some("") {
                eprintln!("{usage}");
                return 2;
            }
            let records: Vec<_> = Store::new(&root)
                .key_records(package, usize::MAX)
                .into_iter()
                .filter_map(|(_, time, text)| Some((time, crate::explain::KeyRecord::parse(&text)?)))
                .collect();
            print!("{}", crate::explain::report(package, version, &records));
        }
        Some("status") | None => {
            let Ok(store) = open() else { return 1 };
            let st = store.status();
            println!("store            {} ({})", root.display(), resolved.source.label());
            println!("compiled units   {} ({} of manifests)", st.units, human(st.manifest_bytes));
            if st.compressed_blobs > 0 {
                println!(
                    "files            {} ({}; {} compressed, {})",
                    st.blobs,
                    human(st.blob_bytes),
                    st.compressed_blobs,
                    human(st.compressed_blob_bytes),
                );
            } else {
                println!("files            {} ({})", st.blobs, human(st.blob_bytes));
            }
            let incr_budget = store::resolve_incr_max_size(&store::forge_home());
            if incr_budget == 0 {
                println!(
                    "incremental      {} / 0 B ({}, disabled)",
                    human(st.incr_bytes),
                    counted(st.incr_sessions, "session", "sessions"),
                );
            } else {
                println!(
                    "incremental      {} / {} ({})",
                    human(st.incr_bytes),
                    human(incr_budget),
                    counted(st.incr_sessions, "session", "sessions"),
                );
            }
            if st.quarantine_bytes > 0 {
                println!("quarantined      {} (failed verification; collected with units as old)", human(st.quarantine_bytes));
            }
            if let Ok(Some((_, cfg))) = store::load_trusted_config_strict(&store::forge_home())
                && let Some(max) = cfg.max_size
            {
                println!("max size         {} (store.max_size: collected in the background after builds)", human(max));
            }
            println!("reused           {}, {:.1} s of rustc skipped", counted(st.hits, "time", "times"), st.hit_ms as f64 / 1000.0);
            if st.backend_reuses > 0 {
                println!("backend reuse    {} rustc ran, then took the optimized code from the backend's records", counted(st.backend_reuses, "time", "times"));
            }
            println!("space saved      {} cloned into target dirs instead of rebuilt and stored again", human(st.hit_bytes_cloned));
            if st.hit_bytes_hardlinked > 0 {
                println!("                 {} hardlinked (read-only) into target dirs", human(st.hit_bytes_hardlinked));
            }
            if st.hit_bytes_copied > 0 {
                println!("                 {} copied (the filesystem cannot clone, or the store is on another volume)", human(st.hit_bytes_copied));
            }
            println!("                 {} of the store shares its blocks with the target dir that built it", human(st.put_bytes_cloned));
            #[cfg(unix)]
            let native_legacy_bytes = {
                let native = Store::new(&crate::native_objects::default_root()).status();
                println!(
                    "C/C++ objects    {} ({}), reused {}, {:.1} s of compilation skipped",
                    native.units, human(native.bytes()), counted(native.hits, "time", "times"), native.hit_ms as f64 / 1000.0
                );
                native.legacy_bytes
            };
            #[cfg(not(unix))]
            let native_legacy_bytes = 0;
            let legacy_bytes = st.legacy_bytes + native_legacy_bytes;
            if legacy_bytes > 0 {
                println!("legacy v1        {} left by an older Forge (`forge store gc` removes it)", human(legacy_bytes));
            }
            match crate::s3::resolve_active_config(&store::forge_home()) {
                Ok(Some(s3)) => {
                    let ep = s3.endpoint_raw.as_deref().unwrap_or("AWS S3");
                    let mode = if s3.is_read_only() { "read-only" } else { "read-write" };
                    let creds = if s3.has_credentials() { "yes" } else { "no" };
                    println!(
                        "remote S3        {} (region {}, {}, {}, credentials: {})",
                        s3.display_uri(),
                        s3.region,
                        ep,
                        mode,
                        creds
                    );
                }
                Ok(None) => {}
                Err(why) => {
                    println!("remote S3        invalid config ({why})");
                }
            }
            if st.s3_hits + st.s3_misses + st.s3_puts + st.s3_errors > 0 {
                println!(
                    "remote stats     {} ({}), {}, {} uploaded ({}), {}",
                    counted(st.s3_hits, "hit", "hits"),
                    human(st.s3_hit_bytes),
                    counted(st.s3_misses, "miss", "misses"),
                    st.s3_puts,
                    human(st.s3_put_bytes),
                    counted(st.s3_errors, "error", "errors")
                );
            }
            let target = project_target_dir(&cwd);
            if store::link_mode() != store::LinkMode::Copy && store::different_filesystems(&root, &target) {
                println!(
                    "note             store and {} are on different filesystems; reflinks disabled",
                    target.display()
                );
                println!("                 move the store with `forge store config set --project <path>`");
            }
        }
        // What a build starts in the background when `store.max_size` is
        // set (see `collect_after_build`). It waits for nothing: a build
        // storing a unit, or another collection, and it leaves.
        Some("gc") if args[1..] == ["--auto"] => {
            let home = store::forge_home();
            let incr_max = store::resolve_incr_max_size(&home);
            let Ok(Some((_, cfg))) = store::load_trusted_config_strict(&home) else { return 0 };
            let Some(max) = cfg.max_size else { return 0 };
            for root in auto_gc_roots(&root) {
                if let Err(e) = Store::new(&root).auto_gc_with_incr(max, Some(incr_max)) {
                    eprintln!("forge: cannot collect the store at {}: {e}", root.display());
                    return 1;
                }
            }
        }
        Some("gc") => {
            let Some((mut opts, lock_timeout)) = gc_options(&args[1..]) else {
                eprintln!("{}", store_usage("gc"));
                return 2;
            };
            let home = store::forge_home();
            let incr_max = store::resolve_incr_max_size(&home);
            // Without `--max-size`, the configured `store.max_size` bounds it.
            if opts.max_bytes.is_none()
                && let Ok(Some((_, cfg))) = store::load_trusted_config_strict(&home)
            {
                opts.max_bytes = cfg.max_size;
            }
            let Ok(store) = open() else { return 1 };
            let collect = |store: &Store| match lock_timeout {
                Some(timeout) => store.gc_with_lock_timeout_and_incr(&opts, Some(incr_max), timeout),
                None => store.gc_with_incr_budget(&opts, incr_max),
            };
            let r = match collect(&store) {
                Ok(r) => r,
                Err(e) => {
                    eprintln!("forge: cannot collect the store at {}: {e}", root.display());
                    return 1;
                }
            };
            if r.blobs_compressed > 0 {
                println!(
                    "removed {} units and {} files ({}); compressed {} cold files ({} saved); {} units left ({})",
                    r.units_removed,
                    r.blobs_removed,
                    human(r.bytes_freed),
                    r.blobs_compressed,
                    human(r.bytes_compressed_saved),
                    r.units_kept,
                    human(r.bytes_left)
                );
            } else {
                println!(
                    "removed {} units and {} files ({}); {} units left ({})",
                    r.units_removed,
                    r.blobs_removed,
                    human(r.bytes_freed),
                    r.units_kept,
                    human(r.bytes_left)
                );
            }
            #[cfg(unix)]
            {
                let native = crate::native_objects::default_root();
                let r = match collect(&Store::new(&native)) {
                    Ok(r) => r,
                    Err(e) => {
                        eprintln!("forge: cannot collect the C/C++ object cache at {}: {e}", native.display());
                        return 1;
                    }
                };
                if r.blobs_compressed > 0 {
                    println!(
                        "removed {} C/C++ objects ({}); compressed {} cold ({} saved); {} left ({})",
                        r.units_removed,
                        human(r.bytes_freed),
                        r.blobs_compressed,
                        human(r.bytes_compressed_saved),
                        r.units_kept,
                        human(r.bytes_left)
                    );
                } else {
                    println!("removed {} C/C++ objects ({}); {} left ({})", r.units_removed, human(r.bytes_freed), r.units_kept, human(r.bytes_left));
                }
            }
        }
        Some("verify") => {
            let dry_run = match &args[1..] {
                [] => false,
                [flag] if flag == "--dry-run" => true,
                _ => {
                    eprintln!("{}", store_usage("verify"));
                    return 2;
                }
            };
            let stores = vec![("store", root.clone())];
            #[cfg(unix)]
            let stores = [stores, vec![("C/C++ objects", crate::native_objects::default_root())]].concat();
            let (mut problems, mut moved, mut gone, mut left) = (0, 0, 0, 0);
            for (what, root) in stores {
                // A version dir that is a link (even a dangling one) is a problem
                // `verify` reports, not an empty store. Only skip NotFound;
                // permission or I/O errors must fail the audit.
                let version_dir = root.join(store::STORE_VERSION);
                match fs::symlink_metadata(&version_dir) {
                    Err(e) if e.kind() == std::io::ErrorKind::NotFound => continue,
                    Err(e) => {
                        eprintln!("forge: cannot inspect {}: {e}", version_dir.display());
                        problems += 1;
                        continue;
                    }
                    Ok(_) => {}
                }
                let r = Store::new(&root).verify(dry_run);
                for line in &r.problems {
                    eprintln!("forge: {line}");
                }
                problems += r.problems.len();
                moved += r.quarantined;
                gone += r.vanished;
                left += r.not_moved;
                println!(
                    "{what:<16} {}: {} files verified, {} damaged; {} units verified, {} damaged; {} quarantined",
                    root.display(), r.blobs_ok, r.blobs_bad, r.units_ok, r.units_bad, r.quarantined
                );
            }
            if problems > 0 {
                if dry_run {
                    eprintln!("forge: {problems} problem(s) found; run `forge store verify` to quarantine them");
                } else {
                    let mut summary = format!("forge: {problems} problem(s) found: {moved} moved to the quarantine");
                    if gone > 0 {
                        summary += &format!(", {gone} already gone");
                    }
                    if left > 0 {
                        summary += &format!(", {left} left in place (see above)");
                    }
                    eprintln!("{summary}; affected units will be rebuilt");
                }
                return 1;
            }

        }
        Some(other) => {
            eprintln!("forge store: unknown command `{other}` (status, gc, verify, explain, path, config, s3)");
            return 2;
        }
    }
    0
}

/// One inode met by a `forge du` invocation. The first operand to reach it
/// owns it and alone counts it: `private` is the part the OS reports no clone
/// shares, and its blocks turn exclusive once all of the inode's links have
/// been seen inside that operand.
#[cfg_attr(not(unix), allow(dead_code))]
#[derive(Clone, Copy)]
struct DuInode {
    owner: usize,
    private: u64,
    links_in_owner: u64,
    exclusive: bool,
}

/// Adds the regular files under `dir`, operand `op` of the invocation, to
/// `total` (`allocated`, `exclusive`, and whether the filesystem cannot tell
/// shared blocks apart). `inodes` is shared by every operand, so a file
/// hard-linked into several of them is counted once, by the first. Its
/// private blocks are exclusive only once all of its `nlink` links are inside
/// that operand: a link left outside keeps them alive, so deleting the
/// directory would free nothing. `private_size` cannot see this itself, as
/// APFS reports the same private size for every link to an inode.
#[cfg(unix)]
fn du_walk(dir: &Path, op: usize, inodes: &mut HashMap<(u64, u64), DuInode>, total: &mut (u64, u64, bool)) {
    let Ok(rd) = fs::read_dir(dir) else { return };
    for e in rd.flatten() {
        let Ok(md) = fs::symlink_metadata(e.path()) else { continue };
        if md.is_dir() {
            du_walk(&e.path(), op, inodes, total);
        } else if md.is_file() {
            let allocated = md.blocks() * 512;
            let entry = inodes.entry((md.dev(), md.ino())).or_insert_with(|| {
                total.0 += allocated;
                let private = match store::private_size(&e.path()) {
                    Some(p) => p.min(allocated),
                    None => {
                        total.2 = true;
                        allocated
                    }
                };
                DuInode { owner: op, private, links_in_owner: 0, exclusive: false }
            });
            // Another operand already counted this file.
            if entry.owner != op {
                continue;
            }
            entry.links_in_owner += 1;
            // `>=` and the flag: a link made during the walk raises `nlink`
            // after some links were seen, and must not count the blocks twice.
            if !entry.exclusive && entry.links_in_owner >= md.nlink() {
                entry.exclusive = true;
                total.1 += entry.private;
            }
        }
    }
}

/// Windows has no inode to tell hard links apart.
#[cfg(not(unix))]
fn du_walk(dir: &Path, _op: usize, _inodes: &mut HashMap<(u64, u64), DuInode>, total: &mut (u64, u64, bool)) {
    fn walk(dir: &Path, total: &mut (u64, u64, bool)) {
        let Ok(rd) = fs::read_dir(dir) else { return };
        for e in rd.flatten() {
            let Ok(md) = fs::symlink_metadata(e.path()) else { continue };
            if md.is_dir() {
                walk(&e.path(), total);
            } else if md.is_file() {
                total.0 += md.len();
            }
        }
    }
    walk(dir, total);
}

/// `forge du [DIR]`: what a directory really costs on disk, given that
/// cloned files share their blocks with the store.
pub fn du_cmd(args: &[String]) -> i32 {
    if args.iter().any(|a| a == "-h" || a == "--help") {
        println!("usage: forge du [DIR]");
        return 0;
    }
    if let Some(opt) = args.iter().find(|a| a.starts_with('-')) {
        eprintln!("forge du: unknown option {opt}\nusage: forge du [DIR]");
        return 2;
    }
    let dirs: Vec<PathBuf> = if args.is_empty() { vec![PathBuf::from("target")] } else { args.iter().map(PathBuf::from).collect() };
    // A mistyped or missing directory is not an empty one.
    if let Some(dir) = dirs.iter().find(|d| !d.is_dir()) {
        eprintln!("forge du: {} is not a directory", dir.display());
        return 1;
    }
    // A file hard-linked into two operands is one file on disk: count it
    // once across the whole invocation, as `du` does for its arguments.
    let mut inodes = HashMap::new();
    for (op, dir) in dirs.iter().enumerate() {
        let mut total = (0, 0, false);
        du_walk(dir, op, &mut inodes, &mut total);
        #[cfg(windows)]
        println!("{}: {} across files", dir.display(), human(total.0));
        #[cfg(unix)]
        println!("{}: {} allocated across files, {} shared with clones, {} exclusive to individual files", dir.display(), human(total.0), human(total.0.saturating_sub(total.1)), human(total.1));
        #[cfg(unix)]
        if total.2 {
            println!("  (this filesystem does not report shared blocks)");
        }
    }
    0
}

fn sanitize_slot(name: &str) -> Option<String> {
    let valid = !name.is_empty()
        && !name.starts_with(['-', '.'])
        && name.chars().all(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.' | '+'));
    valid.then(|| name.to_owned())
}

/// Where inside `backend_dir` to install a plugin built for `tc`. Keeps
/// `$FORGE_HOME/backend/<PLUGIN>` as the primary slot, and places additional
/// plugins for other toolchains in `$FORGE_HOME/backend/<toolchain>/<PLUGIN>`.
fn plugin_dest(backend_dir: &Path, source: &Path, tc: &Toolchain) -> PathBuf {
    if source.starts_with(backend_dir) {
        return source.to_path_buf();
    }
    let top = backend_dir.join(PLUGIN);
    // A plugin for another machine is not kept: nothing here can load it.
    let top_is_other = top.is_file()
        && !Marker::read(&top).is_some_and(|m| m.built_for(tc) || m.foreign())
        && plugin_driver(&top).is_some_and(|d| !tc.has_driver(&d));
    if !top_is_other {
        return top;
    }
    // Reuse an existing per-toolchain slot if one already holds this toolchain.
    for existing in installed_plugins(backend_dir).into_iter().skip(1) {
        if plugin_mismatch(&existing, tc).is_none() || Marker::read(&existing).is_some_and(|m| m.built_for(tc)) {
            return existing;
        }
    }
    let slot = tc
        .pinned_name()
        .or_else(|| tc.name())
        .or_else(|| tc.release().map(str::to_owned))
        .and_then(|s| sanitize_slot(&s))
        .unwrap_or_else(|| "extra".to_owned());
    backend_dir.join(slot).join(PLUGIN)
}

/// When `forge setup` downloads the backend of a release.
#[derive(Debug, Clone, PartialEq)]
enum Download {
    /// When it finds no plugin to install (the default).
    IfMissing,
    Never,
    /// Whatever it finds: of this forge's release, or of the one named.
    Always(Option<crate::self_update::Request>),
}

fn setup_usage() -> String {
    format!(
        "usage: forge setup [--backend PATH/{PLUGIN}]... [--download | --version TAG | --no-download]\n\
         installs the Forge backend plugin and this forge under ~/.forge (FORGE_HOME)\n\
         \x20 (no flag)        the plugin next to forge, in its release's backend/, or already installed;\n\
         \x20                  with none (a tool manager such as mise or ubi installs forge alone), download\n\
         \x20                  this forge's release backend from GitHub, check the release's signature and\n\
         \x20                  SHA-256, and install it\n\
         \x20 --backend PATH   install that plugin (repeatable); never downloads\n\
         \x20 --download       download this forge's release backend even if a plugin is installed\n\
         \x20 --version TAG    download the backend of that release instead (v0.2.0, nightly)\n\
         \x20 --no-download    never download (also --offline, FORGE_OFFLINE=1)"
    )
}

/// `forge setup`'s plugins (`--backend`), and when it downloads one. Err:
/// what is wrong, empty for `--help`.
fn parse_setup_args(args: &[String]) -> Result<(Vec<PathBuf>, Download), String> {
    use crate::self_update::{Request, normalize_tag};
    let release = |tag: &str| match normalize_tag(tag)? {
        Request::Latest => Err(format!("--version names a release (vX.Y.Z or nightly), not {tag}")),
        request => Ok(request),
    };
    let (mut explicit, mut version) = (Vec::new(), None);
    let (mut never, mut always) = (false, false);
    let mut it = args.iter();
    while let Some(arg) = it.next() {
        match arg.as_str() {
            // A following option is not a value: `--backend --help` names no
            // plugin path, as with cargo's own options.
            "--backend" => explicit.push(PathBuf::from(it.next().filter(|v| !v.starts_with('-') || v.as_str() == "-").ok_or("--backend needs a path")?)),
            "--version" => version = Some(release(it.next().filter(|v| !v.starts_with('-')).ok_or("--version needs a release tag")?)?),
            "--download" => always = true,
            "--no-download" | "--offline" => never = true,
            "-h" | "--help" => return Err(String::new()),
            _ => match (arg.strip_prefix("--backend="), arg.strip_prefix("--version=")) {
                (Some(path), _) => explicit.push(PathBuf::from(path)),
                (_, Some(tag)) => version = Some(release(tag)?),
                _ => return Err(format!("unknown argument: {arg}")),
            },
        }
    }
    let download = match (never, always || version.is_some()) {
        (true, true) => return Err("--no-download contradicts --download and --version".into()),
        (true, false) => Download::Never,
        (false, true) => Download::Always(version),
        (false, false) => Download::IfMissing,
    };
    if !explicit.is_empty() && matches!(download, Download::Always(_)) {
        return Err("--backend installs that plugin: it does not go with --download or --version".into());
    }
    Ok((explicit, download))
}

/// What to do when `forge setup` has no plugin and downloads none.
fn no_plugin_hints() -> String {
    format!(
        "  build it in Forge's checkout:       cargo build --release -p rustc_codegen_forge\n\
         \x20 then install it:                    forge setup --backend target/release/{PLUGIN}\n\
         \x20 or install Forge with its backend:  https://github.com/0xtlt/forge#install"
    )
}

/// The release backend `forge setup` installs when it finds no plugin (or
/// `--download` / `--version` asks for one): downloaded, checked and
/// unpacked in a private directory of `home`. Err: why there is none, and
/// what to do instead.
fn download_release(home: &Path, download: &Download) -> Result<crate::self_update::Downloaded, String> {
    use crate::self_update as release;
    let requested = match download {
        Download::Never => return Err(format!("no {PLUGIN} to install, and --no-download is set:\n{}", no_plugin_hints())),
        Download::Always(requested) => requested.as_ref(),
        Download::IfMissing => match std::env::var_os("FORGE_BACKEND") {
            Some(p) => return Err(forge_backend_error(Path::new(&p))),
            None => None,
        },
    };
    // Why there is nothing to install.
    let none = |why: &str| match download {
        Download::Always(_) => format!("not downloading a backend: {why}:\n{}", no_plugin_hints()),
        _ => format!("no {PLUGIN} to install, and {why}:\n{}", no_plugin_hints()),
    };
    if offline_mode() {
        return Err(none("FORGE_OFFLINE is set"));
    }
    let build = release::BuildInfo::current();
    let request = release::setup_release(&build, requested)
        .map_err(|why| format!("{}\n  or download a release's backend:    forge setup --version vX.Y.Z", none(&why)))?;
    let repo = release::release_repo()?;
    let tag = request.resolve(&repo)?;
    store::create_private_dir_all(home).map_err(|e| format!("setup failed: {}: {e}", home.display()))?;
    trusted_dir(home).map_err(|why| {
        let dir = home.display();
        format!("{dir} is untrusted: {why}: not installing there (make it private to you, e.g. `chmod 700 {dir}`, or choose another FORGE_HOME)")
    })?;
    // A nightly forge gets the backend built with it.
    let same_commit = match (requested, build.channel.as_str()) {
        (None, release::NIGHTLY) => build.git_sha.as_deref(),
        _ => None,
    };
    release::download_backend(home, &repo, &tag, same_commit, &release::fetch, &release::Trust::for_tag(&tag))
        .map_err(|e| format!("could not get the backend of the {tag} release: {e}\nNothing was installed. Instead:\n{}", no_plugin_hints()))
}

/// Installs `tc`, the toolchain a downloaded backend is built for, with
/// rustup when it is missing, as install.sh does. A failure is a warning:
/// setup then says which plugin has no rustc.
fn install_release_toolchain(tc: &str) {
    let rustup_home = rustup_home();
    if toolchain_dirs(&rustup_home, tc).iter().any(|dir| dir.is_dir()) {
        return;
    }
    let Some(rustup) = resolve_rustup(&rustup_home) else {
        eprintln!("forge: warning: rustup not found; the backend needs the {tc} toolchain (https://rustup.rs)");
        return;
    };
    eprintln!("forge: installing the {tc} toolchain the backend needs (rustup)");
    let mut cmd = Command::new(rustup);
    cmd.args(crate::self_update::rustup_install_args(tc))
        // Setup's report is on stdout.
        .stdout(std::process::Stdio::from(std::io::stderr()));
    let ok = crate::child::status(&mut cmd).is_ok_and(|s| s.success());
    if !ok {
        eprintln!("forge: warning: rustup could not install the {tc} toolchain");
    }
}

/// `forge setup [--backend PATH]... [--download | --version TAG | --no-download]`:
/// installs the plugin(s) (and this binary) under `~/.forge`, and records the
/// toolchain each plugin was built for. With no plugin to install, it
/// downloads the backend of the release this forge is.
#[cfg(test)]
pub fn setup_cmd(args: &[String]) -> i32 {
    setup_cmd_with_toolchain(None, args)
}

pub fn setup_cmd_with_toolchain(explicit_toolchain: Option<&str>, args: &[String]) -> i32 {
    if args == ["--supports-bin-name"] {
        return 0;
    }
    let (explicit, download) = match parse_setup_args(args) {
        Ok(parsed) => parsed,
        Err(e) if e.is_empty() => {
            println!("{}", setup_usage());
            return 0;
        }
        Err(e) => {
            eprintln!("forge setup: {e}\n{}", setup_usage());
            return 2;
        }
    };
    let is_explicit = !explicit.is_empty();
    let home = store::forge_home();
    // A release's backend: installed from its private directory in the
    // Forge home, which goes away with it.
    let mut downloaded = None;
    let plugins = if is_explicit {
        explicit
    } else {
        let found = if matches!(download, Download::Always(_)) { Vec::new() } else { find_plugins() };
        if found.is_empty() {
            match download_release(&home, &download) {
                Ok(release) => downloaded.insert(release).plugins.clone(),
                Err(e) => {
                    eprintln!("forge: {e}");
                    return 1;
                }
            }
        } else {
            found
        }
    };
    // A downloaded plugin is named by its place in the release archive.
    let shown = |p: &Path| match downloaded.as_ref().and_then(|d| Some((d, p.strip_prefix(&d.unpacked).ok()?))) {
        Some((d, rel)) => format!("{} of {}", rel.display(), d.asset),
        None => p.display().to_string(),
    };
    // What a plugin whose rustc is not installed needs.
    let fix = |p: &Path| -> String {
        let release = downloaded.as_ref().and_then(|d| {
            let dir = p.strip_prefix(&d.unpacked).ok()?.parent()?.file_name()?.to_str()?;
            let tc = if dir == "backend" { d.toolchain.clone()? } else { dir.to_owned() };
            Some(format!("Install it ({}), then run `forge setup --version {}`.", crate::doctor::install_hint(&tc), d.tag))
        });
        release.unwrap_or_else(|| "Install its toolchain, or build the plugin again.".into())
    };
    // Validate every source plugin up front before touching FORGE_HOME.
    let mut sources = Vec::with_capacity(plugins.len());
    for plugin in &plugins {
        let checked = match trusted_plugin(plugin) {
            Ok(checked) => checked,
            Err(why) => {
                if !allow_untrusted_plugin() {
                    eprintln!("forge: {why}: not installing it (set FORGE_ALLOW_UNTRUSTED_BACKEND=1 to install it anyway)");
                    return 1;
                }
                eprintln!("forge: warning: {why}; installing it because FORGE_ALLOW_UNTRUSTED_BACKEND is set");
                plugin.clone()
            }
        };
        sources.push((plugin.clone(), checked));
    }
    // Where it goes must be no one else's to change either: builds load
    // whatever is there. Checked before anything is written, and we write
    // through the resolved trusted directories rather than the raw paths.
    let check_dest = |dir: PathBuf| -> Result<PathBuf, i32> {
        if let Err(e) = store::create_private_dir_all(&dir) {
            eprintln!("forge: setup failed: {}: {e}", dir.display());
            return Err(1);
        }
        match trusted_dir(&dir) {
            Ok(resolved) => Ok(resolved),
            Err(why) => {
                eprintln!(
                    "forge: {} is untrusted: {why}: not installing there (make it private to you, e.g. `chmod 700 {}`, or choose another FORGE_HOME)",
                    dir.display(), dir.display()
                );
                Err(1)
            }
        }
    };
    let Ok(backend_dir) = check_dest(home.join("backend")) else { return 1 };
    let Ok(bin_dir) = check_dest(home.join("bin")) else { return 1 };
    if let Some(tc) = downloaded.as_ref().and_then(|d| d.toolchain.as_deref()) {
        install_release_toolchain(tc);
    }

    let mut resolved = Vec::new();
    let mut skipped: Vec<(PathBuf, String)> = Vec::new();
    // Installed plugins built for another machine: no rustc here loads them,
    // and their marker must not be written again (over a new plugin in
    // their slot, say).
    let mut foreign: Vec<PathBuf> = Vec::new();
    for (plugin, source) in sources {
        if !is_explicit && Marker::read(&plugin).is_some_and(|m| m.foreign()) {
            foreign.push(plugin);
            continue;
        }
        // What the plugin links against decides: the marker must not name the
        // toolchain of another rustc, whatever is selected here. When a
        // rustc_driver hash is present, prefer a pinned rustup toolchain over
        // a floating `stable`/`nightly` alias with the same driver.
        let mut tc = find_toolchain_for(explicit_toolchain, std::slice::from_ref(&plugin), None, None);
        if let Some(driver) = plugin_driver(&plugin) {
            let matches_driver = tc.as_ref().is_ok_and(|tc| tc.has_driver(&driver));
            let floating = tc.as_ref().ok().and_then(Toolchain::name).is_some_and(|n| matches!(n.as_str(), "stable" | "nightly" | "beta"));
            if !matches_driver || floating {
                match toolchain_with_driver(&rustup_home(), &driver) {
                    Some(found) => tc = Ok(found),
                    None if !matches_driver => {
                        if is_explicit || plugins.len() == 1 {
                            eprintln!("forge: {} was built for a rustc that is not installed ({driver}). {}", shown(&plugin), fix(&plugin));
                            return 1;
                        }
                        skipped.push((plugin, driver));
                        continue;
                    }
                    None => {}
                }
            }
        }
        let tc = match tc {
            Ok(tc) => tc,
            Err(e) => {
                if is_explicit || plugins.len() == 1 {
                    eprintln!("forge: {e}");
                    return 1;
                }
                skipped.push((plugin, e));
                continue;
            }
        };
        resolved.push((source, tc));
    }
    if resolved.is_empty() {
        // Every reason there is.
        for plugin in &foreign {
            eprintln!("forge: {} was built for another machine. Build the plugin on this one and pass --backend <path>.", plugin.display());
        }
        if let Some((plugin, driver)) = skipped.first() {
            eprintln!("forge: {} was built for a rustc that is not installed ({driver}). {}", shown(plugin), fix(plugin));
        } else if foreign.is_empty() {
            eprintln!("forge: no Rust toolchain found (install rustup, or ensure rustc and cargo are on PATH)");
        }
        return 1;
    }

    let bin_name = crate::self_update::installed_bin_name(&home);
    let bin = bin_dir.join(crate::self_update::bin_file_name(&bin_name));
    // Where each plugin went, and whether it is a new one (not the plugin
    // already in that slot, installed again in place).
    let mut installed: Vec<(PathBuf, Toolchain, Marker, bool)> = Vec::with_capacity(resolved.len());
    // New plugins whose slot an earlier one took: (plugin, slot).
    let mut shadowed: Vec<(PathBuf, PathBuf)> = Vec::new();
    let same = |a: &Path, b: &Path| a == b || a.canonicalize().is_ok_and(|a| b.canonicalize().is_ok_and(|b| a == b));
    for (source, tc) in resolved {
        let marker = Marker { version: tc.version.clone(), toolchain: tc.pinned_name() };
        let dest = plugin_dest(&backend_dir, &source, &tc);
        let new = !same(&source, &dest);
        // Each slot is listed, and has its marker written, once. A new plugin
        // takes the slot of the one installed there; between new plugins,
        // the first found (`find_plugins`' order) keeps it.
        let slot = installed.iter().position(|(d, ..)| same(d, &dest));
        match slot {
            // An installed plugin whose slot a new one took in this run: gone.
            Some(_) if !new => continue,
            Some(i) if installed[i].3 => {
                shadowed.push((source, dest));
                continue;
            }
            _ => {}
        }
        let step = || -> std::io::Result<()> {
            if let Some(parent) = dest.parent() {
                store::create_private_dir_all(parent)?;
            }
            install_binary(&source, &dest)?;

            // Replaced in one go: a build that runs now reads one or the other.
            let tmp = store::temp_sibling(&version_marker(&dest));
            let written = store::create_private_file(&tmp).and_then(|mut f| std::io::Write::write_all(&mut f, marker.to_text().as_bytes()));
            if let Err(e) = written.and_then(|()| fs::rename(&tmp, version_marker(&dest))) {
                let _ = fs::remove_file(&tmp);
                return Err(e);
            }
            Ok(())
        };
        if let Err(e) = step() {
            eprintln!("forge: setup failed: {e}");
            return 1;
        }
        match slot {
            Some(i) => installed[i] = (dest, tc, marker, new),
            None => installed.push((dest, tc, marker, new)),
        }
    }
    let bin_step = || -> std::io::Result<()> {
        store::create_private_dir_all(&bin_dir)?;
        let exe = std::env::current_exe()?;
        install_binary(&exe, &bin)?;
        if bin_name == crate::self_update::DEFAULT_BIN_NAME {
            ensure_rforge_alias(&bin_dir, &bin, &exe)?;
            let bin_name_file = home.join(crate::self_update::BIN_NAME_FILE);
            if fs::symlink_metadata(&bin_name_file).is_ok_and(|m| m.file_type().is_file()) {
                let _ = fs::remove_file(&bin_name_file);
            }
        } else if crate::self_update::read_recorded_bin_name(&home).as_deref() != Some(bin_name.as_str()) {
            crate::self_update::write_recorded_bin_name(&home, &bin_name)?;
        }
        Ok(())
    };
    if let Err(e) = bin_step() {
        eprintln!("forge: setup failed: {e}");
        return 1;
    }
    if let Some(release) = &downloaded {
        // Which release the backend is from, as install.sh leaves it.
        if let Some(manifest) = &release.manifest {
            let dest = home.join("manifest.json");
            if let Err(e) = fs::rename(manifest, &dest) {
                eprintln!("forge: setup failed: {}: {e}", dest.display());
                return 1;
            }
        }
        let checked = if release.signed { "signature and SHA-256 checked" } else { "SHA-256 checked; nightly releases are not signed" };
        println!("release    {} ({checked})", release.asset);
    }
    for (dest, tc, marker, _) in &installed {
        println!("backend    {}\n           for {}", dest.display(), tc.version.lines().next().unwrap_or(""));
        match &marker.toolchain {
            Some(name) if tc.name().as_ref() == Some(name) => println!("toolchain  {name}"),
            // Floating `nightly` or `stable`, for now.
            Some(name) => println!("toolchain  {name}, not installed under that name: `rustup update` would replace it\n           {}", crate::doctor::install_hint(name)),
            None => println!("toolchain  {} (not rustup's)", tc.rustc.display()),
        }
    }
    for (plugin, driver) in &skipped {
        println!("backend    {} (skipped: matching rustc not installed, {driver})", shown(plugin));
        if downloaded.is_some() {
            println!("           {}", fix(plugin));
        }
    }
    for (plugin, dest) in &shadowed {
        println!("backend    {} (skipped: {} has the plugin found before it)", shown(plugin), dest.display());
    }
    // Unless a plugin for this machine took its place.
    for plugin in foreign.iter().filter(|p| !installed.iter().any(|(d, ..)| same(d, p))) {
        println!("backend    {} (skipped: built for another machine)", plugin.display());
    }
    println!("forge      {}", bin.display());
    for check in [crate::doctor::forge_on_path(), crate::doctor::ccache()].into_iter().flatten() {
        println!("{check}");
    }
    println!("store      {}", Store::default_root().display());
    0
}

fn ensure_rforge_alias(bin_dir: &Path, #[allow(unused_variables)] bin: &Path, #[allow(unused_variables)] current_exe: &Path) -> std::io::Result<()> {
    #[cfg(unix)]
    {
        let alias = bin_dir.join(crate::self_update::ALIAS_BIN_NAME);
        if let Ok(md) = fs::symlink_metadata(&alias) {
            if md.file_type().is_symlink()
                && fs::read_link(&alias).ok().as_deref() == Some(Path::new(crate::self_update::DEFAULT_BIN_NAME))
            {
                return Ok(());
            }
            if md.file_type().is_dir() {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::IsADirectory,
                    format!("{} is a directory", alias.display()),
                ));
            }
        }
        let tmp = store::temp_sibling(&alias);
        std::os::unix::fs::symlink(crate::self_update::DEFAULT_BIN_NAME, &tmp)?;
        if let Err(e) = fs::rename(&tmp, &alias) {
            let _ = fs::remove_file(&tmp);
            return Err(e);
        }
        Ok(())
    }
    #[cfg(windows)]
    {
        let alias = bin_dir.join(crate::self_update::bin_file_name(crate::self_update::ALIAS_BIN_NAME));
        if current_exe.canonicalize().is_ok_and(|a| alias.canonicalize().is_ok_and(|b| a == b)) {
            return Ok(());
        }
        install_binary(bin, &alias)
    }
}

fn install_binary(source: &Path, dest: &Path) -> std::io::Result<()> {
    if source.canonicalize()? == dest.canonicalize().unwrap_or_default() {
        return Ok(());
    }
    // Into a fresh file beside the destination, renamed over it: a build
    // that runs now loads the old file or the whole new one, and a link
    // planted at the destination is replaced rather than written through.
    let copy = |from: &Path, to: &Path| -> std::io::Result<()> {
        let tmp = store::temp_sibling(to);
        let result = store::copy_new(from, &tmp).and_then(|_| {
            #[cfg(unix)]
            {
                use std::os::unix::fs::PermissionsExt;
                let mode = fs::metadata(&tmp)?.permissions().mode();
                fs::set_permissions(&tmp, fs::Permissions::from_mode(mode & 0o755))?;
            }
            fs::rename(&tmp, to)
        });
        if result.is_err() {
            let _ = fs::remove_file(&tmp);
        }
        result
    };
    copy(source, dest)?;
    // The GNU release package keeps the matching DWARF beside each binary.
    #[cfg(windows)]
    {
        let debug = source.with_added_extension("debug");
        if debug.is_file() {
            copy(&debug, &dest.with_added_extension("debug"))?;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn setup_help_is_not_an_unknown_argument() {
        for help in ["--help", "-h"] {
            assert_eq!(setup_cmd(&[help.to_string()]), 0, "{help}");
        }
        assert_eq!(setup_cmd(&["--supports-bin-name".to_string()]), 0);
        assert_eq!(setup_cmd(&["--supports-bin-name".to_string(), "--bogus".to_string()]), 2);
        assert_eq!(setup_cmd(&["--bogus".to_string()]), 2);
        // A following option is not --backend's value (cargo refuses it too).
        for args in [["--backend", "--help"], ["--backend", "-h"], ["--backend", "--force"]] {
            assert_eq!(setup_cmd(&args.map(str::to_string)), 2, "{args:?}");
        }
    }

    #[test]
    fn setup_arguments_say_when_to_download() {
        use crate::self_update::Request;
        let parse = |a: &[&str]| parse_setup_args(&a.iter().map(|s| s.to_string()).collect::<Vec<_>>());
        let none = Vec::<PathBuf>::new();
        assert_eq!(parse(&[]), Ok((none.clone(), Download::IfMissing)));
        assert_eq!(parse(&["--no-download"]), Ok((none.clone(), Download::Never)));
        assert_eq!(parse(&["--offline"]), Ok((none.clone(), Download::Never)));
        assert_eq!(parse(&["--download"]), Ok((none.clone(), Download::Always(None))));
        assert_eq!(parse(&["--version", "0.2.0"]), Ok((none.clone(), Download::Always(Some(Request::Tag("v0.2.0".into()))))));
        assert_eq!(parse(&["--download", "--version=nightly"]), Ok((none, Download::Always(Some(Request::Nightly)))));
        assert_eq!(parse(&["--backend", "p", "--no-download"]), Ok((vec![PathBuf::from("p")], Download::Never)));
        assert_eq!(parse(&["-h"]), Err(String::new()));
        for bad in [
            &["--version", "latest"][..],
            &["--version"],
            &["--version", "--download"],
            &["--no-download", "--download"],
            &["--offline", "--version", "v1.0.0"],
            &["--backend", "p", "--download"],
            &["--backend=p", "--version", "v1.0.0"],
        ] {
            assert!(parse(bad).is_err_and(|e| !e.is_empty()), "{bad:?}");
        }
    }

    /// A Rust-only build has no C/C++ object cache: once the store's
    /// collection has run, the next build starts none, rather than one for
    /// a cache that never gets a `gc.auto`.
    #[test]
    fn a_missing_object_cache_starts_no_collection_on_the_next_build() {
        let dir = store::test_dir("auto-gc-no-object-cache");
        let (store_root, cache) = (dir.join("store"), dir.join("native-cache"));
        Store::open(&store_root).unwrap();
        let roots = [store_root.clone(), cache.clone()];
        assert!(auto_gc_due(&roots), "the first build starts none");
        // What `forge store gc --auto` does with both.
        for root in &roots {
            assert_eq!(Store::new(root).auto_gc(u64::MAX).unwrap(), store::AutoGc::WithinBudget);
        }
        assert!(!cache.exists());
        assert!(!auto_gc_due(&roots), "the second build starts one");
        fs::remove_dir_all(&dir).unwrap();
    }

    /// A minimal 64-bit little-endian ELF shared object whose dynamic
    /// section needs `needed`: the string table is in a segment loaded at
    /// another address than its file offset, as in real ones.
    fn fake_elf(needed: &[&str], padding: usize) -> Vec<u8> {
        const VADDR: u64 = 0x10000;
        let phoff = 64usize;
        let strtab = phoff + 2 * 56 + padding;
        let mut strings = vec![0u8];
        let mut offsets = Vec::new();
        for (i, name) in needed.iter().enumerate() {
            // Symbol names first, as a linker writes them.
            strings.extend_from_slice(format!("_ZN4sym{i}rustc_driver-zz\0").as_bytes());
            offsets.push(strings.len() as u64);
            strings.extend_from_slice(name.as_bytes());
            strings.push(0);
        }
        let dynamic = (strtab + strings.len()).next_multiple_of(8);
        let mut entries: Vec<(u64, u64)> = offsets.iter().map(|&o| (1, o)).collect();
        entries.extend([(14, 0), (5, VADDR + strtab as u64), (0, 0)]);
        let end = dynamic + entries.len() * 16;
        let mut data = vec![0u8; end];
        data[..6].copy_from_slice(b"\x7fELF\x02\x01");
        data[0x10..0x12].copy_from_slice(&3u16.to_le_bytes()); // ET_DYN
        data[0x20..0x28].copy_from_slice(&(phoff as u64).to_le_bytes());
        data[0x36..0x38].copy_from_slice(&56u16.to_le_bytes());
        data[0x38..0x3a].copy_from_slice(&2u16.to_le_bytes());
        let ph = |data: &mut [u8], at: usize, kind: u32, offset: u64, vaddr: u64, size: u64| {
            data[at..at + 4].copy_from_slice(&kind.to_le_bytes());
            data[at + 0x08..at + 0x10].copy_from_slice(&offset.to_le_bytes());
            data[at + 0x10..at + 0x18].copy_from_slice(&vaddr.to_le_bytes());
            data[at + 0x20..at + 0x28].copy_from_slice(&size.to_le_bytes());
        };
        ph(&mut data, phoff, 1, 0, VADDR, end as u64);
        ph(&mut data, phoff + 56, 2, dynamic as u64, VADDR + dynamic as u64, (entries.len() * 16) as u64);
        data[strtab..strtab + strings.len()].copy_from_slice(&strings);
        for (i, (tag, value)) in entries.iter().enumerate() {
            let at = dynamic + i * 16;
            data[at..at + 8].copy_from_slice(&tag.to_le_bytes());
            data[at + 8..at + 16].copy_from_slice(&value.to_le_bytes());
        }
        data
    }

    #[test]
    fn the_linux_plugin_is_a_shared_object() {
        assert_eq!(plugin_file_name("linux"), "librustc_codegen_forge.so");
        assert_eq!(plugin_file_name("macos"), "librustc_codegen_forge.dylib");
        assert_eq!(plugin_file_name("windows"), "rustc_codegen_forge.dll");
        assert_eq!(PLUGIN, plugin_file_name(std::env::consts::OS));
        #[cfg(target_os = "linux")]
        assert!(PLUGIN.ends_with(".so"));
    }

    #[test]
    fn elf_plugins_name_their_rustc_driver_in_the_dynamic_section() {
        const DRIVER: &str = "rustc_driver-0123456789abcdef";
        let libs = ["libstd-fedcba9876543210.so", &format!("lib{DRIVER}.so"), "libc.so.6"];
        for padding in [0, 128 << 10] {
            let elf = fake_elf(&libs, padding);
            assert_eq!(elf_needed(&elf), Some(libs.to_vec()));
            // Not the symbol names before it, even past the first 64 KiB.
            assert_eq!(elf_plugin_driver(&elf).as_deref(), Some(DRIVER));
            assert_eq!(scan_plugin_driver(&elf).as_deref(), Some(DRIVER));
        }
        // An ELF plugin without the driver, a truncated one, and Mach-O.
        let without = fake_elf(&["libstd-fedcba9876543210.so", "librustc_driver-xyz.so"], 0);
        assert_eq!(elf_plugin_driver(&without), None);
        let full = fake_elf(&libs, 0);
        for cut in [3, 16, 64, 100, full.len() - 20] {
            assert_eq!(elf_plugin_driver(&full[..cut]), None, "cut at {cut}");
        }
        let mut big_endian = full.clone();
        big_endian[5] = 2;
        assert_eq!(elf_needed(&big_endian), None);
        let macho = b"\xcf\xfa\xed\xfe....@rpath/librustc_driver-0123456789abcdef.dylib\0";
        assert_eq!(elf_needed(macho), None);
        assert_eq!(scan_plugin_driver(macho).as_deref(), Some(DRIVER));
    }

    #[test]
    fn an_elf_plugin_finds_the_toolchain_with_its_driver() {
        let home = store::test_dir("elf-driver");
        let lib = home.join("toolchains/nightly-2026-11-13-x86_64-unknown-linux-gnu/lib");
        fs::create_dir_all(&lib).unwrap();
        fs::write(lib.join("librustc_driver-0123456789abcdef.so"), "").unwrap();
        let sysroot = lib.parent().unwrap();
        assert!(has_driver(sysroot, "rustc_driver-0123456789abcdef"));
        assert!(!has_driver(sysroot, "rustc_driver-fedcba9876543210"));
        let elf = fake_elf(&["librustc_driver-0123456789abcdef.so"], 0);
        assert!(has_driver(sysroot, &elf_plugin_driver(&elf).unwrap()));
        fs::remove_dir_all(home).unwrap();
    }

    #[test]
    fn only_this_host_s_rustc_loads_the_plugin() {
        assert_eq!(host_mismatch(HOST_TARGET), None);
        let other = if HOST_TARGET == "x86_64-unknown-linux-gnu" { "aarch64-unknown-linux-gnu" } else { "x86_64-unknown-linux-gnu" };
        assert!(host_mismatch(other).unwrap().contains(&format!("requires a {HOST_TARGET} host (host is {other})")));
        for host in ["aarch64-unknown-linux-gnu", "x86_64-unknown-linux-gnu", "aarch64-apple-darwin", "x86_64-apple-darwin"] {
            assert!(crate::wrapper::host_supported(host), "{host}");
            assert!(crate::wrapper::supported_target(host), "{host}");
        }
        for host in ["aarch64-unknown-linux-musl", "riscv64gc-unknown-linux-gnu", "i686-unknown-linux-gnu"] {
            assert!(!crate::wrapper::host_supported(host), "{host}");
        }
        #[cfg(all(target_os = "macos", target_arch = "x86_64"))]
        assert_eq!(HOST_TARGET, "x86_64-apple-darwin");
        #[cfg(all(target_os = "linux", target_env = "gnu", target_arch = "aarch64"))]
        assert_eq!(HOST_TARGET, "aarch64-unknown-linux-gnu");
        #[cfg(all(target_os = "linux", target_env = "gnu", target_arch = "x86_64"))]
        assert_eq!(HOST_TARGET, "x86_64-unknown-linux-gnu");
    }

    #[cfg(unix)]
    #[test]
    fn plugins_other_users_could_replace_are_untrusted() {
        use std::os::unix::fs::PermissionsExt;
        let dir = store::test_dir("plugin-trust").canonicalize().unwrap();
        fs::set_permissions(&dir, fs::Permissions::from_mode(0o755)).unwrap();
        // On macOS a new file takes its directory's group: under
        // `/private/tmp`, `wheel` (gid 0), which every check trusts. The
        // test's files are in this user's group instead.
        // SAFETY: `getegid` cannot fail.
        std::os::unix::fs::chown(&dir, None, Some(unsafe { libc::getegid() })).unwrap();
        let md = fs::metadata(&dir).unwrap();
        let (uid, gid) = (md.uid(), md.gid());
        // The test's group stands for this user's private group.
        let own_group = crate::trust::Writers { euid: uid, groups: vec![0, gid], unmapped: None };
        let check = |path: &Path| resolve_trusted(path, false, &own_group).err();
        let chmod = |path: &Path, mode| fs::set_permissions(path, fs::Permissions::from_mode(mode)).unwrap();
        let plugin = dir.join(PLUGIN);
        fs::write(&plugin, "plugin").unwrap();
        chmod(&plugin, 0o644);
        assert_eq!(check(&plugin), None);
        assert_eq!(resolve_trusted(&plugin, false, &own_group), Ok(plugin.clone()));
        if uid != 0 {
            let other = crate::trust::Writers { euid: uid + 1, ..own_group.clone() };
            assert!(resolve_trusted(&plugin, false, &other).unwrap_err().contains("belongs to another user"));
        }
        chmod(&plugin, 0o666);
        assert!(check(&plugin).unwrap().contains("writable by every user"));
        // The user's private group may write; a shared one (macOS's
        // `staff`) or another group may not.
        chmod(&plugin, 0o664);
        assert_eq!(check(&plugin), None);
        assert!(resolve_trusted(&plugin, false, &crate::trust::Writers::strict(uid)).unwrap_err().contains("writable by group"));
        chmod(&plugin, 0o644);
        chmod(&dir, 0o775);
        assert_eq!(check(&plugin), None);
        let why = format!("the directory {} is writable by group {gid}, which other users can be in (mode 775)", dir.display());
        if gid != 0 {
            assert_eq!(resolve_trusted(&plugin, false, &crate::trust::Writers::strict(uid)), Err(why));
        }
        // A directory above it that everyone can write to, unless it is sticky.
        chmod(&dir, 0o777);
        assert!(check(&plugin).unwrap().contains("the directory"));
        chmod(&dir, 0o1777);
        assert_eq!(check(&plugin), None);
        chmod(&dir, 0o755);
        // A trusted link to a plugin in an open directory, and an open
        // directory holding a link to a trusted plugin.
        let open = dir.join("open");
        fs::create_dir(&open).unwrap();
        chmod(&open, 0o777);
        let elsewhere = open.join(PLUGIN);
        fs::write(&elsewhere, "plugin").unwrap();
        chmod(&elsewhere, 0o644);
        let link = dir.join("link");
        std::os::unix::fs::symlink(&elsewhere, &link).unwrap();
        assert!(check(&link).unwrap().contains("open"));
        fs::remove_file(&elsewhere).unwrap();
        std::os::unix::fs::symlink(&plugin, &elsewhere).unwrap();
        assert!(check(&elsewhere).unwrap().contains("open"));
        // An intermediate link: `dir/via` -> `open/sub`, a directory others
        // could swap, even though the file it reaches is trusted.
        let sub = open.join("sub");
        fs::create_dir(&sub).unwrap();
        fs::write(sub.join(PLUGIN), "plugin").unwrap();
        std::os::unix::fs::symlink(&sub, dir.join("via")).unwrap();
        assert!(check(&dir.join("via").join(PLUGIN)).unwrap().contains("open"));
        // A relative link through a trusted directory resolves to the real
        // path, which is what rustc gets.
        chmod(&open, 0o755);
        std::os::unix::fs::symlink(format!("open/../open/sub/{PLUGIN}"), dir.join("relative")).unwrap();
        assert_eq!(resolve_trusted(&dir.join("relative"), false, &own_group), Ok(sub.join(PLUGIN)));
        // What cannot be inspected is not trusted.
        assert!(check(&dir.join("missing")).unwrap().contains("cannot inspect"));
        std::os::unix::fs::symlink("loop", dir.join("loop")).unwrap();
        assert!(check(&dir.join("loop")).unwrap().contains("too many symbolic links"));
        assert!(check(&dir).unwrap().contains("not a regular file"));
        assert_eq!(resolve_trusted(&dir, true, &own_group), Ok(dir.clone()));
        // In a user namespace, the directories above home may belong to
        // the unmapped owner; nothing else may. (This user stands for it.)
        if uid != 0 {
            let above_home = dir.ancestors().skip(1).map(Path::to_path_buf).collect();
            let sandbox = crate::trust::Writers {
                euid: uid + 1,
                unmapped: Some(crate::trust::Unmapped { uid, above_home }),
                ..own_group.clone()
            };
            let err = resolve_trusted(&plugin, false, &sandbox).unwrap_err();
            assert!(err.contains(&format!("the directory {} belongs to another user outside this user namespace", dir.display())), "{err}");
            let above_dir = crate::trust::Writers {
                unmapped: Some(crate::trust::Unmapped { uid, above_home: dir.ancestors().map(Path::to_path_buf).collect() }),
                ..sandbox.clone()
            };
            assert!(resolve_trusted(&plugin, false, &above_dir).unwrap_err().contains(&format!("{} belongs to another user", plugin.display())));
            assert_eq!(resolve_trusted(&dir, true, &above_dir), Ok(dir.clone()));
        }
        fs::remove_dir_all(dir).unwrap();
    }

    /// The usual places on this machine pass with the real rules: root's
    /// directories, `/tmp` (a link to `/private/tmp` on macOS), the temporary
    /// directory (under `/var`, a link to `/private/var` on macOS) and home.
    #[cfg(unix)]
    #[test]
    fn standard_directories_are_trusted() {
        let temp = std::env::temp_dir();
        for dir in [Path::new("/"), Path::new("/tmp"), temp.as_path()] {
            assert_eq!(untrusted_dir(dir), None, "{}", dir.display());
        }
        let dir = store::test_dir("plugin-trust-standard");
        // The trust check deliberately rejects group-writable files and directories.
        fs::set_permissions(&dir, std::os::unix::fs::PermissionsExt::from_mode(0o755)).unwrap();
        let plugin = dir.join(PLUGIN);
        fs::write(&plugin, "plugin").unwrap();
        fs::set_permissions(&plugin, std::os::unix::fs::PermissionsExt::from_mode(0o644)).unwrap();
        assert_eq!(trusted_plugin(&plugin), Ok(plugin.canonicalize().unwrap()));
        fs::remove_dir_all(dir).unwrap();
        if let Some(home) = std::env::home_dir() {
            // CI homes can be anything; only check one that looks private.
            let writers = crate::trust::Writers::current();
            if fs::metadata(&home).is_ok_and(|md| md.uid() == writers.euid && !writers.others_can_write(md.mode(), md.gid())) {
                assert_eq!(untrusted_dir(&home), None);
            }
        }
    }

    #[test]
    fn plugin_driver_hash_crosses_the_prefix_boundary() {
        const DRIVER: &str = "rustc_driver-0123456789abcdef";
        let mut data = vec![0; (64 << 10) - "rustc_driver-0123456789".len()];
        data.extend_from_slice(DRIVER.as_bytes());
        data.push(0);
        assert_eq!(scan_plugin_driver(&data).as_deref(), Some(DRIVER));
    }

    #[test]
    fn session_files_live_in_a_fresh_private_directory() {
        let (dir, log) = private_session().unwrap();
        let tmp = std::env::temp_dir();
        // Not a guessable name straight in the shared temporary directory.
        assert_ne!(log.parent(), Some(tmp.as_path()));
        assert_eq!(log.parent(), Some(dir.path()));
        for sibling in [crate::wrapper::link_tools_file(&log), crate::wrapper::memo_dir(&log)] {
            assert_eq!(sibling.parent(), Some(dir.path()), "{}", sibling.display());
        }
        #[cfg(unix)]
        assert_eq!(fs::metadata(dir.path()).unwrap().mode() & 0o777, 0o700);
        let (other, _) = private_session().unwrap();
        assert_ne!(other.path(), dir.path());
        let path = dir.path().to_path_buf();
        drop(dir);
        assert!(!path.exists());
    }

    #[cfg(windows)]
    #[test]
    fn session_handle_removes_log_without_frontend_cleanup() {
        use std::io::Write;
        let dir = store::test_dir("session-owner");
        let path = dir.join("session");
        let owner = windows_session(&path).unwrap();
        fs::File::options().append(true).open(&path).unwrap().write_all(b"unit").unwrap();
        assert_eq!(fs::read(&path).unwrap(), b"unit");
        drop(owner);
        assert!(!path.exists());
        fs::remove_dir_all(dir).unwrap();
    }

    #[cfg(unix)]
    #[test]
    fn selected_rustup_toolchain_wins_over_a_newer_nightly_directory() {
        use std::os::unix::fs::PermissionsExt;
        let home = store::test_dir("rustup-selection");
        for (dir, release) in [("nightly", "1.102.0-nightly"), ("nightly-2026-11-13", "1.101.0-nightly")] {
            let bin = home.join("toolchains").join(format!("{dir}-{HOST_TARGET}")).join("bin");
            fs::create_dir_all(&bin).unwrap();
            let rustc = bin.join("rustc");
            fs::write(&rustc, format!("#!/bin/sh\necho 'rustc {release}'\necho 'host: {HOST_TARGET}'\necho 'release: {release}'\n")).unwrap();
            fs::set_permissions(&rustc, fs::Permissions::from_mode(0o755)).unwrap();
            fs::write(bin.join("cargo"), "#!/bin/sh\necho 'cargo 1.102.0-nightly'\n").unwrap();
            fs::set_permissions(bin.join("cargo"), fs::Permissions::from_mode(0o755)).unwrap();
        }
        let select = |name| find_rustup_toolchain(&home, Some((name, Source::Argument)), &[], None, None).unwrap();
        let pinned = select("nightly-2026-11-13");
        assert!(pinned.version.contains("release: 1.101.0-nightly"), "{}", pinned.version);
        let full = format!("nightly-2026-11-13-{HOST_TARGET}");
        assert!(select(&full).version.contains("1.101.0"));
        assert!(find_rustup_toolchain(&home, None, &[], None, None).unwrap().version.contains("1.102.0"));

        // The plugin's toolchain, under its full name or not, comes before a
        // newer `nightly`, and after a selected one.
        let plugin = home.join(PLUGIN);
        fs::write(&plugin, "plugin").unwrap();
        let mark = |toolchain: Option<&str>| {
            let marker = Marker { version: pinned.version.clone(), toolchain: toolchain.map(str::to_owned) };
            fs::write(version_marker(&plugin), marker.to_text()).unwrap();
        };
        let default = || find_rustup_toolchain(&home, None, std::slice::from_ref(&plugin), None, None).unwrap();
        for name in ["nightly-2026-11-13", &full] {
            mark(Some(name));
            let tc = default();
            assert_eq!((tc.source, tc.name().as_deref()), (Source::Marker, Some("nightly-2026-11-13")));
            assert_eq!(plugin_mismatch(&plugin, &tc), None);
        }
        let nightly = find_rustup_toolchain(&home, Some(("nightly", Source::Env)), std::slice::from_ref(&plugin), None, None).unwrap();
        assert_eq!(nightly.source, Source::Env);
        assert!(plugin_mismatch(&plugin, &nightly).unwrap().contains("built for `rustc 1.101.0-nightly`, not `rustc 1.102.0-nightly`"));
        // Not installed, or an older marker: `nightly`.
        for name in [Some("nightly-2026-11-01"), None] {
            mark(name);
            assert_eq!(default().source, Source::Nightly);
        }
        // Unless the plugin says which rustc it links against.
        let lib = pinned.sysroot().join("lib");
        fs::create_dir_all(&lib).unwrap();
        fs::write(lib.join("librustc_driver-0123456789abcdef.dylib"), "").unwrap();
        fs::write(&plugin, b"rustc_driver-x \0@rpath/librustc_driver-0123456789abcdef.dylib\0").unwrap();
        assert_eq!((default().source, default().name().as_deref()), (Source::Plugin, Some("nightly-2026-11-13")));
        fs::remove_file(version_marker(&plugin)).unwrap();
        assert_eq!(default().source, Source::Plugin);
        assert!(plugin_mismatch(&plugin, &nightly).unwrap().contains("rustc_driver-0123456789abcdef"));
        fs::remove_dir_all(home).unwrap();
    }

    #[test]
    fn markers_name_the_toolchain_and_the_older_ones_still_read() {
        let version = "rustc 1.102.0-nightly (8eb778d04 2026-11-12)\ncommit-hash: 8eb778d04094\nhost: h\n";
        let marker = Marker { version: version.into(), toolchain: Some("nightly-2026-11-13".into()) };
        assert_eq!(marker.to_text(), format!("{version}toolchain: nightly-2026-11-13\n"));
        assert_eq!(Marker::parse(&marker.to_text()), marker);
        assert_eq!(Marker::parse(version), Marker { version: version.into(), toolchain: None });
        assert_eq!(Marker::parse(&format!("{version}toolchain:\n")).toolchain, None);
        let tc = |version: &str| Toolchain { cargo: PathBuf::new(), rustc: PathBuf::new(), version: version.into(), source: Source::Nightly, dir: None, direct_rustc: None };
        assert!(marker.built_for(&tc(version)));
        assert!(!marker.built_for(&tc(&version.replace("8eb778d04094", "6181cc4f077f"))));
    }

    #[cfg(unix)]
    #[test]
    fn toolchain_with_driver_prefers_patch_pin_over_minor_channel() {
        use std::os::unix::fs::PermissionsExt;
        let home = store::test_dir("driver-patch-pin");
        let driver = "rustc_driver-fedcba9876543210";
        for dir_name in [format!("1.99-{HOST_TARGET}"), format!("1.99.1-{HOST_TARGET}"), format!("stable-{HOST_TARGET}")] {
            let dir = home.join("toolchains").join(dir_name);
            let bin = dir.join("bin");
            let lib = dir.join("lib");
            fs::create_dir_all(&bin).unwrap();
            fs::create_dir_all(&lib).unwrap();
            let rustc = bin.join("rustc");
            fs::write(&rustc, format!("#!/bin/sh\nprintf 'rustc 1.99.1 (58cf8f9c3)\\nhost: {HOST_TARGET}\\nrelease: 1.99.1\\n'\n")).unwrap();
            fs::set_permissions(&rustc, fs::Permissions::from_mode(0o755)).unwrap();
            let cargo = bin.join("cargo");
            fs::write(&cargo, "#!/bin/sh\necho cargo 1.99.1\n").unwrap();
            fs::set_permissions(&cargo, fs::Permissions::from_mode(0o755)).unwrap();
            fs::write(lib.join(format!("lib{driver}.dylib")), "").unwrap();
        }
        let chosen = toolchain_with_driver(&home, driver).unwrap();
        assert_eq!(chosen.name().as_deref(), Some("1.99.1"));
        fs::remove_dir_all(home).unwrap();
    }

    #[test]
    fn a_floating_nightly_is_recorded_under_its_date() {
        let home = store::test_dir("nightly-date");
        let dir = home.join("toolchains").join(format!("nightly-{HOST_TARGET}"));
        fs::create_dir_all(dir.join("lib/rustlib")).unwrap();
        let tc = Toolchain { cargo: PathBuf::new(), rustc: dir.join("bin/rustc"), version: String::new(), source: Source::Nightly, dir: None, direct_rustc: None };
        assert_eq!(tc.pinned_name().as_deref(), Some("nightly"));
        fs::write(dir.join("lib/rustlib/multirust-channel-manifest.toml"), "manifest-version = \"2\"\ndate = \"2026-11-29\"\n").unwrap();
        assert_eq!(tc.pinned_name().as_deref(), Some("nightly-2026-11-29"));
        assert_eq!(tc.name().as_deref(), Some("nightly"));
        fs::remove_dir_all(home).unwrap();
    }

    #[test]
    fn a_build_llvm_got_by_accident_has_one_frontend_thread() {
        assert_eq!(frontend_threads(4, false, false), Some(4));
        assert_eq!(frontend_threads(4, false, true), Some(1));
        assert_eq!(frontend_threads(1, false, true), Some(1));
        assert_eq!(frontend_threads(6, true, true), Some(6));
        assert_eq!(frontend_threads(1, true, true), None);
        assert_eq!(frontend_threads(1, true, false), None);
        assert_eq!(frontend_threads(1, false, false), None);
        let warning = broken_warning("the Forge plugin is missing");
        assert!(warning.contains("forge doctor") && warning.contains("forge setup") && !warning.contains('\n'));
        let home_reason = missing_plugin_reason_with(None, true);
        assert!(home_reason.contains("the Forge plugin is missing") && home_reason.contains("FORGE_HOME") && home_reason.contains("FORGE_STORE"));
        assert_eq!(missing_plugin_reason_with(None, false), "the Forge plugin is missing");
        assert_eq!(missing_plugin_reason_with(Some(Path::new("/nowhere")), true), "the Forge plugin is missing");
    }

    #[test]
    fn parse_cargo_args_handles_plus_toolchain_edge_cases() {
        let p = parse("+nightly-2026-11-13 build");
        assert_eq!(p.toolchain.as_deref(), Some("nightly-2026-11-13"));
        assert_eq!(p.subcommand.as_deref(), Some("build"));

        let bare = parse("+ build");
        assert_eq!(bare.toolchain, None);
        assert_eq!(bare.subcommand.as_deref(), Some("+"));

        let after_sep = parse("-- +nightly build");
        assert_eq!(after_sep.toolchain, None);
        assert_eq!(after_sep.subcommand, None);
        assert_eq!(after_sep.cargo, vec!["--", "+nightly", "build"]);
    }

    #[test]
    fn stable_frontend_threads_are_for_the_units_forge_compiles() {
        // nightly, stable_bootstrap, RUSTC_BOOTSTRAP=-1
        assert_eq!(frontend_threads_scope(true, false, false), ThreadsScope::Every);
        // A stable rustc with the Forge backend: its units, which have
        // `RUSTC_BOOTSTRAP=1` for `-Zcodegen-backend` already.
        assert_eq!(frontend_threads_scope(false, true, false), ThreadsScope::Forge);
        // A stable rustc without it (`--llvm`, a check with no plugin, the
        // run after a broken installation): nothing sets `RUSTC_BOOTSTRAP=1`.
        assert_eq!(frontend_threads_scope(false, false, false), ThreadsScope::None);
        for nightly in [false, true] {
            for stable_bootstrap in [false, true] {
                assert_eq!(frontend_threads_scope(nightly, stable_bootstrap, true), ThreadsScope::None, "{nightly} {stable_bootstrap}");
            }
        }
    }

    #[cfg(unix)]
    #[test]
    fn a_rustc_without_the_parallel_frontend_keeps_one_thread() {
        use std::os::unix::fs::PermissionsExt;
        let dir = store::test_dir("threads-probe");
        let rustc = |name: &str, body: &str| {
            let path = dir.join(name);
            fs::write(&path, format!("#!/bin/sh\n{body}\n")).unwrap();
            fs::set_permissions(&path, fs::Permissions::from_mode(0o755)).unwrap();
            path
        };
        // What the probe runs: an empty library, `-Zthreads=2`, `RUSTC_BOOTSTRAP=1`.
        let quiet = rustc(
            "quiet",
            r#"[ "$RUSTC_BOOTSTRAP" = 1 ] && [ "$1" = -Zthreads=2 ] && [ "$(cat)" = "" ] && [ -z "${MAKEFLAGS:-}${MFLAGS:-}${CARGO_MAKEFLAGS:-}${RUSTC_LOG:-}" ] || { echo "unexpected: $RUSTC_BOOTSTRAP $*" >&2; exit 1; }"#,
        );
        let refuses = rustc("refuses", "echo 'error: the option `Z` is only accepted on the nightly compiler' >&2; exit 1");
        let warns = rustc("warns", "echo 'warning: -Zthreads has no effect: this rustc has no parallel frontend' >&2");
        let transient = rustc("transient", "echo 'warning: failed to connect to jobserver: bad file descriptor' >&2");
        let killed = rustc("killed", "kill -9 $$");
        let hangs = rustc("hangs", "exec sleep 30");
        let second = Duration::from_secs(10);
        assert_eq!(probe_parallel_frontend(&quiet, second), Some(true));
        assert_eq!(probe_parallel_frontend(&refuses, second), Some(false));
        assert_eq!(probe_parallel_frontend(&warns, second), Some(false));
        assert_eq!(probe_parallel_frontend(&transient, second), None);
        assert_eq!(probe_parallel_frontend(&killed, second), None);
        assert_eq!(probe_parallel_frontend(&dir.join("missing"), second), None);
        let started = Instant::now();
        assert_eq!(probe_parallel_frontend(&hangs, Duration::from_millis(200)), None);
        assert!(started.elapsed() < Duration::from_secs(10), "{:?}", started.elapsed());

        // The answer is kept; no answer is not, and is asked for again.
        let cache = dir.join("cache/rustc-threads-x");
        assert!(!remembered_answer(&cache, || None));
        assert!(!cache.exists());
        assert!(remembered_answer(&cache, || Some(true)));
        assert_eq!(fs::read_to_string(&cache).unwrap(), "1");
        assert!(remembered_answer(&cache, || panic!("asked again")));
        fs::write(&cache, "0").unwrap();
        assert!(!remembered_answer(&cache, || panic!("asked again")));
        // Anything else in the file: asked again.
        fs::write(&cache, "").unwrap();
        assert!(!remembered_answer(&cache, || Some(false)));
        assert_eq!(fs::read_to_string(&cache).unwrap(), "0");
        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn local_library_selection_skips_resolution_only_for_known_roots() {
        let dir = crate::store::test_dir("local-rlib");
        fs::create_dir_all(dir.join("src")).unwrap();
        fs::write(dir.join("Cargo.toml"), "[package]\nname='example'\nversion='1.0.0'\n").unwrap();
        let selection = |cmd: &str| local_rlib_selection(&cmd.split_whitespace().map(String::from).collect::<Vec<_>>(), &dir, read_manifest(&dir).as_ref(), |_, _, _| None);
        assert_eq!(selection("build --release -j4 --features=one,two"), Some(false));
        fs::write(dir.join("src/lib.rs"), "").unwrap();
        assert_eq!(selection("build -j 4 --manifest-path Cargo.toml --all-features"), Some(true));
        assert_eq!(selection("build --lib --bin test --offline"), Some(true));
        assert_eq!(selection("build -p example --bin test --target=x86_64-unknown-linux-gnu"), Some(false));
        assert_eq!(selection("b --bins --bin=other"), Some(false));
        assert_eq!(selection("build --tests --bench=perf --keep-going --timings"), Some(false));
        assert_eq!(selection("build --bins --config local.toml"), Some(false));
        assert_eq!(selection("build --config=local.toml --lib"), None);
        assert_eq!(selection("build --benches --lib"), Some(true));
        assert_eq!(selection("build --bench perf --example rlib"), None);
        assert_eq!(selection("build --all-targets --bins"), None);
        assert_eq!(selection("build --package=example"), None);
        assert_eq!(selection("build -pexample -Fone --bin test"), Some(false));
        for (flags, all, names, roots) in [
            ("build --workspace", true, vec![], RlibRoots::Library),
            ("build -p a --package=b", false, vec!["a", "b"], RlibRoots::Library),
            ("build -pa -Fone --package=b", false, vec!["a", "b"], RlibRoots::Library),
            ("build --config=mirror.toml --lib", false, vec![], RlibRoots::Library),
            ("build --bench perf --example foo", false, vec![], RlibRoots::Examples),
            ("build --lib --examples", false, vec![], RlibRoots::LibraryAndExamples),
            ("build --all-targets --bins", false, vec![], RlibRoots::LibraryAndExamples),
        ] {
            let args = flags.split_whitespace().map(String::from).collect::<Vec<_>>();
            assert_eq!(local_rlib_selection(&args, &dir, None, |w, p, r| Some(w == all && p == names && r == roots)), Some(true));
        }
        fs::write(dir.join("Cargo.toml"), "[package]\nautolib=false\n").unwrap();
        assert_eq!(selection("build"), Some(false));
        fs::write(dir.join("Cargo.toml"), "[package]\n[lib]\nproc-macro=true\n").unwrap();
        assert_eq!(selection("build"), None);
        fs::write(dir.join("Cargo.toml"), "[package]\n[workspace]\ndefault-members=['member']\n").unwrap();
        assert_eq!(selection("build"), None);
        fs::remove_dir_all(dir).unwrap();
    }

    /// `du` counts one inode once, and calls its blocks exclusive only when
    /// every link is inside the directory: a hard link kept elsewhere still
    /// holds the blocks, so deleting the directory frees nothing.
    #[cfg(unix)]
    #[test]
    fn du_counts_hard_links_once_and_only_exclusive_when_all_links_are_inside() {
        let dir = store::test_dir("du-hardlinks");
        let walk = |root: &Path| {
            let mut total = (0, 0, false);
            du_walk(root, 0, &mut HashMap::new(), &mut total);
            total
        };
        let allocated = |path: &Path| fs::symlink_metadata(path).unwrap().blocks() * 512;
        let write = |path: &Path, byte: u8| fs::write(path, vec![byte; 256 * 1024]).unwrap();

        // All links inside: one inode, counted once, all of it exclusive.
        let inside = dir.join("inside");
        fs::create_dir(&inside).unwrap();
        write(&inside.join("a"), 11);
        fs::hard_link(inside.join("a"), inside.join("b")).unwrap();
        let blocks = allocated(&inside.join("a"));
        let (total, exclusive, _) = walk(&inside);
        assert_eq!((total, exclusive), (blocks, blocks));

        // One link left outside: the blocks survive the directory, so shared.
        let outside = dir.join("outside");
        fs::create_dir(&outside).unwrap();
        write(&outside.join("a"), 12);
        let blocks = allocated(&outside.join("a"));
        fs::hard_link(outside.join("a"), dir.join("kept")).unwrap();
        let (total, exclusive, _) = walk(&outside);
        assert_eq!((total, exclusive), (blocks, 0));

        // Both links inside the same walk: exclusive again.
        fs::remove_file(dir.join("kept")).unwrap();
        fs::hard_link(outside.join("a"), outside.join("b")).unwrap();
        let (total, exclusive, _) = walk(&outside);
        assert_eq!((total, exclusive), (blocks, blocks));
        let _ = fs::remove_dir_all(&dir);
    }

    /// A link made while the walk runs raises `nlink` after the file's first
    /// link was seen. Its blocks still count as exclusive at most once, so the
    /// exclusive bytes never exceed the allocated ones.
    #[cfg(unix)]
    #[test]
    fn du_counts_exclusive_blocks_once_when_a_link_appears_mid_walk() {
        let dir = store::test_dir("du-link-mid-walk");
        let (first, second) = (dir.join("first"), dir.join("second"));
        fs::create_dir(&first).unwrap();
        fs::create_dir(&second).unwrap();
        fs::write(first.join("a"), vec![13u8; 256 * 1024]).unwrap();
        let blocks = fs::symlink_metadata(first.join("a")).unwrap().blocks() * 512;
        let (mut inodes, mut total) = (HashMap::new(), (0, 0, false));
        // One operand, walked in two parts, with a link made in between.
        du_walk(&first, 0, &mut inodes, &mut total);
        assert_eq!((total.0, total.1), (blocks, blocks));
        fs::hard_link(first.join("a"), second.join("a")).unwrap();
        du_walk(&second, 0, &mut inodes, &mut total);
        assert_eq!((total.0, total.1), (blocks, blocks));
        let _ = fs::remove_dir_all(&dir);
    }

    /// Operands share one inode map: the first one to reach a file owns it,
    /// and later ones neither count its blocks nor call them exclusive.
    #[cfg(unix)]
    #[test]
    fn du_counts_a_file_linked_into_two_operands_in_the_first_only() {
        let dir = store::test_dir("du-operands");
        let (a, b) = (dir.join("a"), dir.join("b"));
        fs::create_dir(&a).unwrap();
        fs::create_dir(&b).unwrap();
        fs::write(a.join("f"), vec![14u8; 256 * 1024]).unwrap();
        fs::hard_link(a.join("f"), b.join("f")).unwrap();
        let blocks = fs::symlink_metadata(a.join("f")).unwrap().blocks() * 512;
        let mut inodes = HashMap::new();
        let mut walk = |op: usize, root: &Path| {
            let mut total = (0, 0, false);
            du_walk(root, op, &mut inodes, &mut total);
            (total.0, total.1)
        };
        // `a` holds one of two links: allocated there, but not exclusive.
        assert_eq!(walk(0, &a), (blocks, 0));
        // `b` reports nothing, rather than exclusive bytes it never allocated.
        assert_eq!(walk(1, &b), (0, 0));
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn du_rejects_missing_directories_and_options() {
        let dir = std::env::temp_dir().join(format!("forge-du-{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        fs::write(dir.join("a"), b"bytes").unwrap();
        let arg = |p: &Path| p.display().to_string();
        assert_eq!(du_cmd(&[arg(&dir)]), 0);
        assert_eq!(du_cmd(&[arg(&dir.join("missing"))]), 1);
        assert_eq!(du_cmd(&[arg(&dir), arg(&dir.join("missing"))]), 1);
        assert_eq!(du_cmd(&[arg(&dir.join("a"))]), 1);
        assert_eq!(du_cmd(&["--bogus".into()]), 2);
        assert_eq!(du_cmd(&["--help".into()]), 0);
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn gc_limits_reject_invalid_numbers() {
        assert_eq!(parse_size("0"), Some(0));
        assert_eq!(parse_size("1.25M"), Some(1_250_000));
        assert_eq!(parse_size("18446744073709551615"), Some(u64::MAX));
        assert_eq!(parse_size("18446744073709551K"), Some(18_446_744_073_709_551_000));
        for invalid in ["-1", "-1e-999", "NaN", "inf", "1e99G", "18446744073709551616", "18446744073709552K"] {
            assert_eq!(parse_size(invalid), None, "{invalid}");
        }
        assert_eq!(parse_age("0"), Some(Duration::ZERO));
        assert_eq!(parse_age("0.5d"), Some(Duration::from_secs(43200)));
        assert_eq!(parse_age("7"), Some(Duration::from_secs(7 * 86400)));
        assert_eq!(parse_age("12h"), Some(Duration::from_secs(12 * 3600)));
        assert_eq!(parse_age("2w"), Some(Duration::from_secs(14 * 86400)));
        for invalid in ["-1", "-1e-999", "NaN", "inf", "1e99", "1dd", "1hd", "h", "-2h", "1e99w", "3m"] {
            assert_eq!(parse_age(invalid), None, "{invalid}");
        }
    }

    /// `--older-than=AGE` is `--older-than AGE`, as `--max-size=N` is
    /// `--max-size N`: the `=` spelling of the age was a usage error.
    #[test]
    fn gc_options_take_each_value_in_either_spelling() {
        let gc = |items: &[&str]| {
            gc_options(&items.iter().map(|s| s.to_string()).collect::<Vec<_>>()).map(|(o, _)| (o.older_than, o.max_bytes, o.all))
        };
        let days = |n: u64| Some(Duration::from_secs(n * 86400));
        assert_eq!(gc(&[]), Some((days(30), None, false)));
        for (spaced, joined, older_than) in [
            (&["--older-than", "7d"][..], "--older-than=7d", days(7)),
            (&["--older-than", "12h"], "--older-than=12h", Some(Duration::from_secs(12 * 3600))),
            (&["--older-than", "0"], "--older-than=0", Some(Duration::ZERO)),
        ] {
            assert_eq!(gc(spaced), Some((older_than, None, false)), "{spaced:?}");
            assert_eq!(gc(&[joined]), Some((older_than, None, false)), "{joined}");
        }
        assert_eq!(gc(&["--max-size=1K", "--older-than=2w", "--all"]), Some((days(14), Some(1000), true)));
        assert_eq!(gc(&["--older-than", "1d", "--max-size", "2M"]), Some((days(1), Some(2_000_000), false)));
        for bad in [
            &["--older-than="][..],
            &["--older-than=bogus"],
            &["--older-than=-1d"],
            &["--older-than"],
            &["--older-than", "bogus"],
            &["--max-size="],
            &["--max-size=lots"],
            &["--max-size"],
            &["--older-than-7d"],
            &["--all=yes"],
            &["7d"],
        ] {
            assert_eq!(gc(bad), None, "{bad:?}");
        }
    }

    fn parse(s: &str) -> CargoArgs {
        parse_cargo_args(&s.split_whitespace().map(str::to_string).collect::<Vec<_>>())
    }

    #[test]
    fn target_list_needs_cargo_only_when_resolution_is_ambiguous() {
        let root = std::env::temp_dir().join(format!("forge-config-list-{}", std::process::id()));
        let local = root.join("local");
        let parent = root.join("parent");
        fs::create_dir_all(&local).unwrap();
        fs::create_dir_all(&parent).unwrap();
        let read = |env| read_targets([local.clone(), parent.clone()].into_iter(), env).unwrap();

        let config = root.join("targets.toml");
        fs::write(&config, "build.target = ['one', 'two']").unwrap();
        #[cfg(windows)]
        fs::hard_link(&config, parent.join("config.toml")).unwrap();
        #[cfg(unix)]
        std::os::unix::fs::symlink(&config, parent.join("config.toml")).unwrap();
        assert_eq!(read(None).unwrap(), ["one", "two"]);
        assert!(read(Some(OsStr::new("three"))).is_none());

        fs::write(local.join("config"), "build.target = ['local']").unwrap();
        assert!(read(None).is_none());
        fs::write(&config, "include = ['other.toml']").unwrap();
        assert!(read(None).is_none());
        fs::write(&config, "build.target = 'scalar'").unwrap();
        assert!(read(None).is_none());
        fs::write(&config, "invalid = [").unwrap();
        assert!(read(None).is_none());
        fs::write(&config, "net.offline = true").unwrap();
        assert_eq!(read(None).unwrap(), ["local"]);
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn cargo_fingerprint_tracks_backend_contents_and_codegen_settings() {
        let key = |pairs: &[(&str, &str)]| compilation_config(ConfigScope::Target, pairs.iter().map(|(k, v)| (k.into(), v.into())), std::iter::empty());
        let base = [("__FORGE_BACKEND_ID", "forge:old"), ("FORGE_LTO", "auto")];
        assert_eq!(key(&base), key(&[base[1], base[0]]));
        assert_eq!(key(&base), "ce95a3b88e4b188056a04f4bbbea7238b633b0a5c89090479434e9a0dea4dbe9");
        for extra in [
            ("__FORGE_BACKEND_ID", "forge:new"),
            ("__FORGE_UNWIND", "1"),
            ("__FORGE_RELOCATE", "1"),
            ("__FORGE_NO_LLD", "1"),
            ("__FORGE_NO_LLD", "disable-rustc"),
            ("__FORGE_NO_LLVM_FALLBACK", "1"),
            ("FORGE_OPT", "0"),
            ("FORGE_LTO", "0"),
            ("FORGE_PGO_GEN", "/prof"),
            ("__FORGE_PGO_USE_ID", "0123456789abcdef"),
        ] {
            assert_ne!(key(&base), key(&[base[0], base[1], extra]), "{extra:?}");
        }
        assert_ne!(key(&base), key(&[("FORGE_LTO", "auto")]));
        for extra in [
            ("FORGE_HOME", "/elsewhere"), ("FORGE_STORE", "/store"),
            ("FORGE_VERBOSE", "1"), ("FORGE_NATIVE_CACHE", "0"), ("FORGE_HOST_MACROS", "1"), ("FORGE_NO_LLD", "1"), ("FORGE_HOST_LINKER", "keep"),
            ("FORGE_NO_LLVM_FALLBACK", "1"), ("FORGE_PGO_GEN_OUT", "/prof"),
            // A build unplugged half way goes on where it was.
            ("__FORGE_THREADS", "4"), ("__FORGE_LLVM_THREADS", "4"), ("__FORGE_ADAPTIVE_THREADS", "1"), ("__FORGE_SYSROOT", "/sysroot"),
            ("__FORGE_FRESH_PROFILE", "1"),
            ("FORGE_THREADS", "4"),
            ("FORGE_POWER", "eco"), ("FORGE_JOBS", "2"), ("FORGE_SCHEDULER", "0"), ("FORGE_SCHEDULER_MEM", "0"),
            ("FORGE_MAX_MEMORY", "4G"), ("FORGE_SINGLE_FLIGHT", "0"), ("FORGE_CODEGEN_THREADS", "2"),
            // Timings, and the file they go to: cargo must not compile
            // everything again because they are on (#1347).
            ("FORGE_TIME", "1"), ("__FORGE_TIME_LOG", "/tmp/forge-session-0/time.log"),
        ] {
            assert_eq!(key(&base), key(&[base[0], base[1], extra]), "{extra:?}");
        }
        // `--host-macros` reaches cargo as what the wrapper is told: on or
        // off, and again when host code goes back to LLVM.
        let host = |generation| key(&[base[0], base[1], ("__FORGE_HOST_MACROS", generation)]);
        assert_ne!(key(&base), host("1"));
        assert_ne!(host("1"), host("1-0123456789abcdef"));
    }

    #[test]
    fn host_linker_setting_only_reaches_the_wrapper_on_windows_msvc() {
        for host in ["x86_64-pc-windows-msvc", "aarch64-pc-windows-msvc"] {
            assert_eq!(resolve_keep_host_linker(host, None), (false, None));
            assert_eq!(resolve_keep_host_linker(host, Some("auto")), (false, None));
            assert_eq!(resolve_keep_host_linker(host, Some("keep")), (true, None));
            let (keep, warning) = resolve_keep_host_linker(host, Some("radlink"));
            assert!(!keep && warning.is_some_and(|w| w.contains("FORGE_HOST_LINKER value `radlink`")));
        }
        for host in ["x86_64-pc-windows-gnu", "x86_64-unknown-linux-gnu", "aarch64-apple-darwin"] {
            for raw in ["keep", "radlink"] {
                assert_eq!(resolve_keep_host_linker(host, Some(raw)), (false, None), "{host}");
            }
        }
    }

    #[test]
    fn linux_gnu_no_lld_env_scopes_to_linux_gnu_hosts_and_x86_64_rustc_1_90() {
        let v1_89 = "rustc 1.89.0\nrelease: 1.89.0\n";
        let v1_90 = "rustc 1.90.0\nrelease: 1.90.0\n";
        let v1_90_beta = "rustc 1.90.0-beta.1\nrelease: 1.90.0-beta.1\n";
        let v1_100 = "rustc 1.100.1\nrelease: 1.100.1\n";
        let v2_0 = "rustc 2.0.0\nrelease: 2.0.0\n";

        // Disabled -> None everywhere.
        for host in ["x86_64-unknown-linux-gnu", "aarch64-unknown-linux-gnu", "aarch64-apple-darwin"] {
            assert_eq!(linux_gnu_no_lld_env(host, v1_100, false), None, "{host}");
        }
        // Non-Linux-GNU hosts never set `__FORGE_NO_LLD` (keeps `compilation_config` untouched).
        for host in ["aarch64-apple-darwin", "x86_64-apple-darwin", "x86_64-pc-windows-msvc", "x86_64-unknown-linux-musl", "aarch64-unknown-linux-musl"] {
            assert_eq!(linux_gnu_no_lld_env(host, v1_100, true), None, "{host}");
        }
        // Linux GNU hosts: only x86_64 on Rust 1.90+ asks wrapper to also pass `-Clinker-features=-lld`.
        assert_eq!(linux_gnu_no_lld_env("aarch64-unknown-linux-gnu", v1_100, true), Some("1"));
        assert_eq!(linux_gnu_no_lld_env("x86_64-unknown-linux-gnu", v1_89, true), Some("1"));
        assert_eq!(linux_gnu_no_lld_env("x86_64-unknown-linux-gnu", "rustc unknown\n", true), Some("1"));
        for version in [v1_90, v1_90_beta, v1_100, v2_0] {
            assert_eq!(linux_gnu_no_lld_env("x86_64-unknown-linux-gnu", version, true), Some("disable-rustc"), "{version}");
        }
    }

    #[test]
    fn forge_linker_parsing_precedence_and_compilation_config_tracking() {
        use crate::wrapper::LinkerPreference;

        assert_eq!(LinkerPreference::parse("auto"), Some(LinkerPreference::Auto));
        assert_eq!(LinkerPreference::parse("WILD"), Some(LinkerPreference::Wild));
        assert_eq!(LinkerPreference::parse(" Mold "), Some(LinkerPreference::Mold));
        assert_eq!(LinkerPreference::parse("lld"), Some(LinkerPreference::Lld));
        assert_eq!(LinkerPreference::parse("SYSTEM"), Some(LinkerPreference::System));
        assert_eq!(LinkerPreference::parse("gold"), None);

        // Precedence: FORGE_LINKER > FORGE_NO_LLD=1 > [build] linker > FORGE_TURBO (auto) > default.
        let (pref, warn, src) = resolve_linker_setting(Some("wild"), true, Ok(Some("mold".into())), true);
        assert_eq!((pref, warn, src), (Some(LinkerPreference::Wild), None, LinkerSource::EnvForgeLinker));

        let (pref, warn, src) = resolve_linker_setting(None, true, Ok(Some("auto".into())), true);
        assert_eq!((pref, warn, src), (Some(LinkerPreference::System), None, LinkerSource::EnvForgeNoLld));

        let (pref, warn, src) = resolve_linker_setting(None, false, Ok(Some("mold".into())), true);
        assert_eq!((pref, warn, src), (Some(LinkerPreference::Mold), None, LinkerSource::Config));

        let (pref, warn, src) = resolve_linker_setting(None, false, Ok(None), true);
        assert_eq!((pref, warn, src), (Some(LinkerPreference::Auto), None, LinkerSource::Turbo));

        let (pref, warn, src) = resolve_linker_setting(None, false, Ok(None), false);
        assert_eq!((pref, warn, src), (None, None, LinkerSource::Default));

        // Invalid `FORGE_LINKER` warns and falls through to `FORGE_NO_LLD=1` / `[build] linker` / `FORGE_TURBO` / default.
        let (pref, warn, src) = resolve_linker_setting(Some("bogus"), true, Ok(Some("wild".into())), false);
        assert_eq!(pref, Some(LinkerPreference::System));
        assert_eq!(src, LinkerSource::EnvForgeNoLld);
        assert!(warn.as_deref().is_some_and(|w| w.contains("bogus") && w.contains("auto, wild, mold, lld, or system")));

        let (pref, warn, src) = resolve_linker_setting(Some("bogus"), false, Ok(Some("wild".into())), false);
        assert_eq!(pref, Some(LinkerPreference::Wild));
        assert_eq!(src, LinkerSource::Config);
        assert!(warn.as_deref().is_some_and(|w| w.contains("bogus")));

        let (pref, warn, src) = resolve_linker_setting(Some("bogus"), false, Ok(None), true);
        assert_eq!(pref, Some(LinkerPreference::Auto));
        assert_eq!(src, LinkerSource::Turbo);
        assert!(warn.as_deref().is_some_and(|w| w.contains("bogus")));

        let (pref, warn, src) = resolve_linker_setting(Some("bogus"), false, Ok(None), false);
        assert_eq!(pref, None);
        assert_eq!(src, LinkerSource::Default);
        assert!(warn.as_deref().is_some_and(|w| w.contains("bogus")));

        // `compilation_config` tracks `__FORGE_LINKER` on Target and Host scopes, ignores it on Check,
        // and ignores raw `FORGE_LINKER` (which is resolved by the front-end into `__FORGE_LINKER`).
        for scope in [ConfigScope::Target, ConfigScope::Host] {
            let base = compilation_config(scope, std::iter::empty(), std::iter::empty());
            let with_raw = compilation_config(scope, [(OsString::from("FORGE_LINKER"), OsString::from("wild"))].into_iter(), std::iter::empty());
            assert_eq!(base, with_raw, "{scope:?} ignores raw FORGE_LINKER");
            let with_wild = compilation_config(scope, [(OsString::from("__FORGE_LINKER"), OsString::from("wild\t/shim\tWild 0.4"))].into_iter(), std::iter::empty());
            let with_mold = compilation_config(scope, [(OsString::from("__FORGE_LINKER"), OsString::from("mold\t/shim\tmold 2.34"))].into_iter(), std::iter::empty());
            let with_lld = compilation_config(scope, [(OsString::from("__FORGE_LINKER"), OsString::from("lld"))].into_iter(), std::iter::empty());
            assert_ne!(base, with_wild, "{scope:?}");
            assert_ne!(with_wild, with_mold, "{scope:?}");
            assert_ne!(base, with_lld, "{scope:?}");
        }
        let check_base = compilation_config(ConfigScope::Check, std::iter::empty(), std::iter::empty());
        let check_linker = compilation_config(ConfigScope::Check, [(OsString::from("__FORGE_LINKER"), OsString::from("wild\t/shim\tWild 0.4"))].into_iter(), std::iter::empty());
        assert_eq!(check_base, check_linker);

        // `compilation_config` tracks `__FORGE_DEV_DYLIB` on Target scope only,
        // ignores raw `FORGE_DEV_DYLIB`, and leaves Host and Check scopes unchanged.
        let target_base = compilation_config(ConfigScope::Target, std::iter::empty(), std::iter::empty());
        let target_raw = compilation_config(ConfigScope::Target, [(OsString::from("FORGE_DEV_DYLIB"), OsString::from("1"))].into_iter(), std::iter::empty());
        let target_on = compilation_config(ConfigScope::Target, [(OsString::from("__FORGE_DEV_DYLIB"), OsString::from("1"))].into_iter(), std::iter::empty());
        assert_eq!(target_base, target_raw, "Target ignores raw FORGE_DEV_DYLIB");
        assert_ne!(target_base, target_on, "Target tracks __FORGE_DEV_DYLIB");
        for scope in [ConfigScope::Host, ConfigScope::Check] {
            let base = compilation_config(scope, std::iter::empty(), std::iter::empty());
            let with_dd = compilation_config(scope, [(OsString::from("__FORGE_DEV_DYLIB"), OsString::from("1"))].into_iter(), std::iter::empty());
            assert_eq!(base, with_dd, "{scope:?} ignores __FORGE_DEV_DYLIB");
        }
    }

    #[test]
    fn sanitize_linker_version_keeps_single_bounded_line() {
        assert_eq!(sanitize_linker_version("\n  Wild\tversion   0.4.0\r\nextra line\n"), Some("Wild version 0.4.0".into()));
        assert_eq!(sanitize_linker_version("   \n\t  "), None);
        let long = "a".repeat(200);
        assert_eq!(sanitize_linker_version(&long).unwrap().len(), 128);
    }

    #[cfg(unix)]
    #[test]
    fn resolve_build_linker_creates_atomic_shims_and_handles_hosts() {
        use std::os::unix::fs::PermissionsExt;

        let dir = store::test_dir("front-linker-shim");
        let home = dir.join("forge-home");
        let bin_dir = dir.join("bin");
        let empty_bin = dir.join("empty-bin");
        let sysroot = dir.join("sysroot");
        fs::create_dir_all(&bin_dir).unwrap();
        fs::create_dir_all(&empty_bin).unwrap();

        let make_script = |name: &str, out: &str| {
            let p = bin_dir.join(name);
            fs::write(&p, format!("#!/bin/sh\necho '{out}'\n")).unwrap();
            fs::set_permissions(&p, fs::Permissions::from_mode(0o755)).unwrap();
            fs::canonicalize(&p).unwrap()
        };
        let mold_bin = make_script("mold", "mold 2.34.1 (compatible with GNU ld)");
        let v1_90 = "rustc 1.90.0\nrelease: 1.90.0\n";
        let v1_89 = "rustc 1.89.0\nrelease: 1.89.0\n";

        // `auto` with only `mold` on PATH picks `mold` and sets `disable-rustc-lld` on x86_64 >= 1.90.
        let r = resolve_build_linker_with(
            "x86_64-unknown-linux-gnu",
            v1_90,
            Some(&sysroot),
            &home,
            Some(bin_dir.as_os_str()),
            Some("auto"),
            false,
            Ok(None),
            false,
            true,
        );
        assert_eq!(r.active_kind, "mold");
        assert_eq!(r.warning, None);
        assert_eq!(r.version.as_deref(), Some("mold 2.34.1 (compatible with GNU ld)"));
        assert_eq!(r.path.as_deref(), Some(mold_bin.as_path()));
        let parsed = crate::wrapper::ForgeLinker::parse_env(r.env_linker.as_deref().unwrap()).unwrap();
        match parsed {
            crate::wrapper::ForgeLinker::External { kind, shim_dir, version, disable_rustc_lld } => {
                assert_eq!(kind, crate::wrapper::ExternalLinkerKind::Mold);
                assert_eq!(version, "mold 2.34.1 (compatible with GNU ld)");
                assert!(disable_rustc_lld);
                assert_eq!(fs::read_link(shim_dir.join("ld")).unwrap(), mold_bin);
                // Re-running with an existing stale symlink replaces it atomically.
                let _ = fs::remove_file(shim_dir.join("ld"));
                std::os::unix::fs::symlink("/nonexistent/old-ld", shim_dir.join("ld")).unwrap();
                let updated = ensure_linker_shim(&home, kind, &mold_bin, &version).unwrap();
                assert_eq!(updated, shim_dir);
                assert_eq!(fs::read_link(shim_dir.join("ld")).unwrap(), mold_bin);
            }
            other => panic!("expected External mold, got {other:?}"),
        }

        // Adding `wild` to PATH makes `auto` prefer `wild` over `mold`; rustc < 1.90 omits disable-rustc-lld.
        let wild_bin = make_script("wild", "Wild version 0.4.0");
        let r_wild = resolve_build_linker_with(
            "x86_64-unknown-linux-gnu",
            v1_89,
            Some(&sysroot),
            &home,
            Some(bin_dir.as_os_str()),
            Some("auto"),
            false,
            Ok(None),
            false,
            true,
        );
        assert_eq!(r_wild.active_kind, "wild");
        assert_eq!(r_wild.path.as_deref(), Some(wild_bin.as_path()));
        let parsed = crate::wrapper::ForgeLinker::parse_env(r_wild.env_linker.as_deref().unwrap()).unwrap();
        assert!(matches!(
            parsed,
            crate::wrapper::ForgeLinker::External {
                kind: crate::wrapper::ExternalLinkerKind::Wild,
                disable_rustc_lld: false,
                ..
            }
        ));

        // `auto` with neither `wild` nor `mold` falls back silently to bundled `rust-lld`.
        let r_auto_fallback = resolve_build_linker_with(
            "x86_64-unknown-linux-gnu",
            v1_90,
            Some(&sysroot),
            &home,
            Some(empty_bin.as_os_str()),
            Some("auto"),
            false,
            Ok(None),
            false,
            true,
        );
        assert_eq!(r_auto_fallback.active_kind, "lld");
        assert_eq!(r_auto_fallback.env_linker, None);
        assert_eq!(r_auto_fallback.warning, None);

        // `FORGE_TURBO=true` enables `auto` on Linux GNU, while explicit `FORGE_LINKER`,
        // `FORGE_NO_LLD=1`, and `[build] linker` still take precedence.
        let r_turbo = resolve_build_linker_with(
            "x86_64-unknown-linux-gnu",
            v1_90,
            Some(&sysroot),
            &home,
            Some(bin_dir.as_os_str()),
            None,
            false,
            Ok(None),
            true,
            true,
        );
        assert_eq!(r_turbo.active_kind, "wild");
        assert_eq!(r_turbo.source, LinkerSource::Turbo);
        assert_eq!(r_turbo.warning, None);

        let r_turbo_cfg = resolve_build_linker_with(
            "x86_64-unknown-linux-gnu",
            v1_90,
            Some(&sysroot),
            &home,
            Some(bin_dir.as_os_str()),
            None,
            false,
            Ok(Some("lld".into())),
            true,
            true,
        );
        assert_eq!(r_turbo_cfg.active_kind, "lld");
        assert_eq!(r_turbo_cfg.source, LinkerSource::Config);
        assert_eq!(r_turbo_cfg.env_linker, None);

        let r_turbo_no_lld = resolve_build_linker_with(
            "x86_64-unknown-linux-gnu",
            v1_90,
            Some(&sysroot),
            &home,
            Some(bin_dir.as_os_str()),
            None,
            true,
            Ok(None),
            true,
            true,
        );
        assert_eq!(r_turbo_no_lld.active_kind, "system");
        assert_eq!(r_turbo_no_lld.source, LinkerSource::EnvForgeNoLld);

        // Explicit `wild` missing prints an actionable warning and falls back to `rust-lld`.
        let r_missing = resolve_build_linker_with(
            "x86_64-unknown-linux-gnu",
            v1_90,
            Some(&sysroot),
            &home,
            Some(empty_bin.as_os_str()),
            Some("wild"),
            false,
            Ok(None),
            false,
            true,
        );
        assert_eq!(r_missing.active_kind, "lld");
        assert_eq!(r_missing.env_linker, None);
        assert!(r_missing.warning.as_deref().is_some_and(|w| w.contains("FORGE_LINKER=wild") && w.contains("falling back to rust-lld")));

        // `system` sets `__FORGE_NO_LLD` identically to `FORGE_NO_LLD=1`.
        let r_sys = resolve_build_linker_with(
            "x86_64-unknown-linux-gnu",
            v1_90,
            Some(&sysroot),
            &home,
            Some(bin_dir.as_os_str()),
            Some("system"),
            false,
            Ok(None),
            false,
            true,
        );
        assert_eq!(r_sys.active_kind, "system");
        assert_eq!(r_sys.env_no_lld, Some("disable-rustc"));
        assert_eq!(r_sys.env_linker, None);

        // Windows MSVC: default and `auto` (including via `FORGE_TURBO`) stay on `link.exe`; explicit `lld` emits `__FORGE_LINKER=lld`.
        let r_win_auto = resolve_build_linker_with(
            "x86_64-pc-windows-msvc",
            v1_90,
            Some(&sysroot),
            &home,
            Some(bin_dir.as_os_str()),
            Some("auto"),
            false,
            Ok(None),
            false,
            true,
        );
        assert_eq!(r_win_auto.active_kind, "link.exe");
        assert_eq!(r_win_auto.env_linker, None);
        assert_eq!(r_win_auto.warning, None);

        let r_win_turbo = resolve_build_linker_with(
            "x86_64-pc-windows-msvc",
            v1_90,
            Some(&sysroot),
            &home,
            Some(bin_dir.as_os_str()),
            None,
            false,
            Ok(None),
            true,
            true,
        );
        assert_eq!(r_win_turbo.active_kind, "link.exe");
        assert_eq!(r_win_turbo.source, LinkerSource::Turbo);
        assert_eq!(r_win_turbo.env_linker, None);
        assert_eq!(r_win_turbo.warning, None);

        let r_win_lld = resolve_build_linker_with(
            "x86_64-pc-windows-msvc",
            v1_90,
            Some(&sysroot),
            &home,
            Some(bin_dir.as_os_str()),
            Some("lld"),
            false,
            Ok(None),
            false,
            true,
        );
        assert_eq!(r_win_lld.active_kind, "lld");
        assert_eq!(r_win_lld.env_linker.as_deref(), Some("lld"));
        assert_eq!(r_win_lld.warning, None);

        // Windows MSVC: `system`, however it is asked for, reaches the wrapper, which then keeps the
        // configured linker for build scripts and proc-macros. Explicit settings still win over the
        // `FORGE_NO_LLD=1` and config.toml spellings, and the default and `FORGE_TURBO` forward nothing.
        let windows = |env: Option<&str>, no_lld: bool, config: Option<&str>, turbo: bool| {
            let r = resolve_build_linker_with(
                "x86_64-pc-windows-msvc",
                v1_90,
                Some(&sysroot),
                &home,
                Some(bin_dir.as_os_str()),
                env,
                no_lld,
                Ok(config.map(str::to_owned)),
                turbo,
                true,
            );
            assert_eq!((r.env_no_lld, r.warning), (None, None));
            (r.env_linker, r.active_kind)
        };
        let system = (Some("system".to_string()), "link.exe");
        assert_eq!(crate::wrapper::ForgeLinker::parse_env("system"), Some(crate::wrapper::ForgeLinker::System { disable_rustc_lld: false }));
        for turbo in [false, true] {
            assert_eq!(windows(Some("system"), false, Some("lld"), turbo), system);
            assert_eq!(windows(None, true, None, turbo), system);
            assert_eq!(windows(None, false, Some("system"), turbo), system);
            assert_eq!(windows(None, false, None, turbo), (None, "link.exe"));
            assert_eq!(windows(Some("auto"), true, Some("system"), turbo), (None, "link.exe"));
            assert_eq!(windows(Some("lld"), true, Some("system"), turbo), (Some("lld".to_string()), "lld"));
        }

        // macOS: default/auto/lld/turbo stay silent on `ld-prime`; explicit `wild` warns.
        let r_mac_auto = resolve_build_linker_with(
            "aarch64-apple-darwin",
            v1_90,
            Some(&sysroot),
            &home,
            Some(bin_dir.as_os_str()),
            Some("auto"),
            false,
            Ok(None),
            false,
            true,
        );
        assert_eq!(r_mac_auto.active_kind, "ld-prime");
        assert_eq!(r_mac_auto.env_linker, None);
        assert_eq!(r_mac_auto.warning, None);

        let r_mac_turbo = resolve_build_linker_with(
            "aarch64-apple-darwin",
            v1_90,
            Some(&sysroot),
            &home,
            Some(bin_dir.as_os_str()),
            None,
            false,
            Ok(None),
            true,
            true,
        );
        assert_eq!(r_mac_turbo.active_kind, "ld-prime");
        assert_eq!(r_mac_turbo.source, LinkerSource::Turbo);
        assert_eq!(r_mac_turbo.env_linker, None);
        assert_eq!(r_mac_turbo.warning, None);

        let r_mac_wild = resolve_build_linker_with(
            "aarch64-apple-darwin",
            v1_90,
            Some(&sysroot),
            &home,
            Some(bin_dir.as_os_str()),
            Some("wild"),
            false,
            Ok(None),
            false,
            true,
        );
        assert_eq!(r_mac_wild.active_kind, "ld-prime");
        assert!(r_mac_wild.warning.as_deref().is_some_and(|w| w.contains("only supported on Linux GNU")));

        // Non-absolute PATH entries (`.` or relative paths) must be skipped so
        // untrusted checkouts cannot shadow `wild` or `mold`.
        let rel_path = std::env::join_paths([Path::new("."), Path::new("relative-bin"), Path::new("")]).unwrap();
        assert_eq!(find_executable_on_path(Some(rel_path.as_os_str()), "wild"), None);
        let mixed_path = std::env::join_paths([Path::new("."), bin_dir.as_path()]).unwrap();
        assert_eq!(find_executable_on_path(Some(mixed_path.as_os_str()), "wild"), Some(wild_bin.clone()));

        let _ = fs::remove_dir_all(&dir);
    }

    /// What the plugin appends to `FORGE_TIME`'s file reaches stderr a
    /// whole line at a time, and the last one even unended (#1347).
    #[test]
    fn time_lines_are_copied_whole() {
        let dir = crate::private_tmp::PrivateDir::new("time-lines-test").unwrap();
        let mut lines = TimeLines::create(&dir).unwrap();
        assert_eq!(lines.path, dir.path().join("time.log"));
        let append = |text: &str| {
            let mut f = fs::File::options().append(true).open(dir.path().join("time.log")).unwrap();
            f.write_all(text.as_bytes()).unwrap();
        };
        let mut out = Vec::new();
        lines.copy(&mut out, false);
        assert!(out.is_empty());
        append("[forge] cgu a: 1 fns\n[forge] cgu b");
        lines.copy(&mut out, false);
        assert_eq!(String::from_utf8_lossy(&out), "[forge] cgu a: 1 fns\n");
        append(": 2 fns\n[forge] phases");
        lines.copy(&mut out, false);
        assert_eq!(String::from_utf8_lossy(&out), "[forge] cgu a: 1 fns\n[forge] cgu b: 2 fns\n");
        lines.copy(&mut out, true);
        assert_eq!(String::from_utf8_lossy(&out), "[forge] cgu a: 1 fns\n[forge] cgu b: 2 fns\n[forge] phases\n");
        lines.copy(&mut out, true);
        assert_eq!(String::from_utf8_lossy(&out), "[forge] cgu a: 1 fns\n[forge] cgu b: 2 fns\n[forge] phases\n");
        // Never a file that is already there.
        assert!(TimeLines::create(&dir).is_none());
    }

    #[test]
    fn cargo_fingerprint_applies_overrides_and_removals_before_hashing() {
        let inherited = [
            ("FORGE_LTO", "auto"), ("__FORGE_UNWIND", "1"), ("__FORGE_HOST_MACROS", "1"),
            ("FORGE_VERBOSE", "1"), ("MACOSX_DEPLOYMENT_TARGET", "14.0"), ("PATH", "inherited"),
        ];
        let env = |pairs: &[(&str, &str)]| pairs.iter().map(|(k, v)| (OsString::from(k), OsString::from(v))).collect::<Vec<_>>();
        for scope in ConfigScope::ALL {
            let mut cmd = Command::new("cargo");
            cmd.env("FORGE_LTO", "0").env("MACOSX_DEPLOYMENT_TARGET", "15.0").env("PATH", "overridden")
                .env_remove("__FORGE_UNWIND").env_remove("__FORGE_HOST_MACROS");
            let expected = compilation_config(scope, env(&[("FORGE_LTO", "0"), ("MACOSX_DEPLOYMENT_TARGET", "15.0")]).into_iter(), std::iter::empty());
            assert_eq!(compilation_config(scope, env(&inherited).into_iter(), cmd.get_envs()), expected, "{scope:?}");
            cmd.env("MACOSX_DEPLOYMENT_TARGET", "16.0");
            assert_ne!(compilation_config(scope, env(&inherited).into_iter(), cmd.get_envs()), expected, "{scope:?}");
        }
    }

    #[test]
    fn cargo_fingerprint_of_host_code_and_metadata_ignores_the_settings_of_target_code() {
        let key = |scope, pairs: &[(&str, &str)]| compilation_config(scope, pairs.iter().map(|(k, v)| (k.into(), v.into())), std::iter::empty());
        let base = [("__FORGE_BACKEND_ID", "forge:old"), ("__FORGE_UNWIND", "1"), ("FORGE_LTO", "auto")];
        let with = |extra| [base[0], base[1], base[2], extra];
        // One id per scope: a unit depends on the one of its own.
        let ids: HashSet<String> = ConfigScope::ALL.iter().map(|&scope| key(scope, &base)).collect();
        assert_eq!(ids.len(), ConfigScope::ALL.len());

        // What the plugin is, and what it is told: target code only.
        let plugin = [
            ("__FORGE_BACKEND_ID", "forge:new"), ("__FORGE_EAGER_CRATES", "syn"), ("__FORGE_NO_LLVM_FALLBACK", "1"),
            ("FORGE_LTO", "0"), ("FORGE_LAZY_LIBS", "0"), ("FORGE_OPT", "0"),
        ];
        for extra in plugin {
            assert_ne!(key(ConfigScope::Target, &base), key(ConfigScope::Target, &with(extra)), "{extra:?}");
            assert_eq!(key(ConfigScope::Host, &base), key(ConfigScope::Host, &with(extra)), "{extra:?}");
            assert_eq!(key(ConfigScope::Check, &base), key(ConfigScope::Check, &with(extra)), "{extra:?}");
        }
        // What makes a unit host code, and what LLVM is told for it: not
        // the units that only write metadata.
        let host = [
            ("__FORGE_UNWIND", ""), ("__FORGE_CROSS", "1"), ("__FORGE_HOST_MACROS", "1"), ("__FORGE_HOST_MACROS", "1-0123456789abcdef"),
            ("__FORGE_NO_LLD", "1"), ("__FORGE_NO_LLD", "disable-rustc"), ("__FORGE_HOST_LINKER", "keep"),
        ];
        for extra in host {
            assert_ne!(key(ConfigScope::Target, &base), key(ConfigScope::Target, &with(extra)), "{extra:?}");
            assert_ne!(key(ConfigScope::Host, &base), key(ConfigScope::Host, &with(extra)), "{extra:?}");
            assert_eq!(key(ConfigScope::Check, &base), key(ConfigScope::Check, &with(extra)), "{extra:?}");
        }
        assert_ne!(key(ConfigScope::Host, &with(("__FORGE_HOST_MACROS", "1"))), key(ConfigScope::Host, &with(("__FORGE_HOST_MACROS", "1-0123456789abcdef"))));
        // What changes the paths rustc writes, and the platform it compiles
        // for: every unit.
        for extra in [("__FORGE_RELOCATE", "1"), ("MACOSX_DEPLOYMENT_TARGET", "15.0")] {
            for scope in ConfigScope::ALL {
                assert_ne!(key(scope, &base), key(scope, &with(extra)), "{scope:?} {extra:?}");
            }
        }
        // A check and a build of the same project: the same host code, the
        // same metadata, whatever the commands add for target code.
        let build = [("__FORGE_BACKEND_ID", "forge:old"), ("__FORGE_UNWIND", "1"), ("__FORGE_RELOCATE", "1"), ("FORGE_LTO", "auto"), ("FORGE_LAZY_LIBS", "0")];
        let check = [("__FORGE_UNWIND", "1"), ("__FORGE_RELOCATE", "1")];
        assert_eq!(key(ConfigScope::Host, &build), key(ConfigScope::Host, &check));
        assert_eq!(key(ConfigScope::Check, &build), key(ConfigScope::Check, &check));
        assert_ne!(key(ConfigScope::Target, &build), key(ConfigScope::Target, &check));
    }

    /// A build for this machine and a cross build, in one target directory:
    /// the units they both have keep their ids where no backend changes
    /// (`cross_moves`).
    #[test]
    fn native_and_cross_builds_share_the_ids_of_host_code_that_keeps_its_backend() {
        let key = |scope, pairs: &[(&str, &str)]| compilation_config(scope, pairs.iter().map(|(k, v)| (k.into(), v.into())), std::iter::empty());
        let with = |base: &[(&'static str, &'static str)], extra: &[(&'static str, &'static str)]| [base, extra].concat();
        let unwind = [("__FORGE_BACKEND_ID", "forge:x"), ("__FORGE_UNWIND", "1"), ("FORGE_LTO", "auto")];
        let abort = [("__FORGE_BACKEND_ID", "forge:x"), ("FORGE_LTO", "auto")];
        let on = [("__FORGE_HOST_MACROS", "1")];
        let cross = [("__FORGE_CROSS", "1")];
        // With the option, Forge compiles the proc-macros and their
        // libraries in both builds.
        assert_eq!(key(ConfigScope::Target, &with(&unwind, &on)), key(ConfigScope::Target, &with(&with(&unwind, &on), &cross)));
        // Without it, a cross build gives the libraries to LLVM.
        assert_ne!(key(ConfigScope::Target, &unwind), key(ConfigScope::Target, &with(&unwind, &cross)));
        // LLVM's host code of an unwinding cross build (its libraries and
        // build scripts) is target code in a build for this machine.
        for options in [&[][..], &on] {
            let base = with(&unwind, options);
            assert_ne!(key(ConfigScope::Host, &base), key(ConfigScope::Host, &with(&base, &cross)), "{options:?}");
            assert_eq!(key(ConfigScope::Check, &base), key(ConfigScope::Check, &with(&base, &cross)), "{options:?}");
        }
        // What both builds of a `panic = "abort"` build have is host code
        // in both.
        for options in [&[][..], &on] {
            let base = with(&abort, options);
            for scope in ConfigScope::ALL {
                assert_eq!(key(scope, &base), key(scope, &with(&base, &cross)), "{scope:?} {options:?}");
            }
        }
        // Whether the build unwinds still decides.
        assert_ne!(key(ConfigScope::Target, &with(&unwind, &on)), key(ConfigScope::Target, &with(&abort, &on)));
        assert_ne!(key(ConfigScope::Host, &unwind), key(ConfigScope::Host, &abort));
    }

    #[test]
    fn a_check_is_asked_about_the_build_of_the_same_selection() {
        let args = |s: &str| s.split_whitespace().map(str::to_string).collect::<Vec<_>>();
        assert_eq!(build_of_check(&args("check --release -p app --lib"), 0), args("build --release -p app --lib"));
        assert_eq!(build_of_check(&args("-Zunstable-options c --workspace"), 1), args("-Zunstable-options build --workspace"));
        assert_eq!(build_of_check(&args("clippy --all-targets -- -D warnings"), 0), args("build --all-targets"));
        // The options `build` does not take go: cargo would refuse the
        // command, and nothing would be known about the selection.
        assert_eq!(build_of_check(&args("clippy --release --no-deps"), 0), args("build --release"));
        assert_eq!(build_of_check(&args("clippy --fix --allow-dirty --allow-staged --allow-no-vcs --broken-code -p app"), 0), args("build -p app"));
        assert_eq!(build_of_check(&args("fix --edition --edition-idioms --release --allow-dirty"), 0), args("build --release"));
        assert_eq!(build_of_check(&args("doc --no-deps --document-private-items --open --workspace"), 0), args("build --workspace"));
        assert_eq!(build_of_check(&args("d --release -p app"), 0), args("build --release -p app"));
        // Not what comes before the subcommand, nor what looks like one of
        // them and is not.
        assert_eq!(build_of_check(&args("--open doc --open --edition=2021"), 1), args("--open build --edition=2021"));
        // The selections `local_rlib_selection` answers for a build.
        let roots = |s: &str| local_rlib_selection(&build_of_check(&args(s), 0), Path::new("/nonexistent"), None, |_, _, _| Some(true));
        assert_eq!(roots("check --bins"), Some(false));
        assert_eq!(roots("check --workspace"), Some(true));
        assert_eq!(roots("clippy -p app -- -D warnings"), Some(true));
        assert_eq!(roots("clippy --release --no-deps --workspace"), Some(true));
        assert_eq!(roots("fix --allow-dirty --bins"), Some(false));
        assert_eq!(roots("doc --no-deps --open -p app"), Some(true));
    }

    #[test]
    fn config_ids_of_the_command_follow_its_effective_settings() {
        let id = |cmd: &Command, scope: ConfigScope| {
            cmd.get_envs().find(|(k, _)| *k == scope.env()).and_then(|(_, v)| v).map(|v| v.to_string_lossy().into_owned())
        };
        let mut cmd = Command::new("cargo");
        cmd.env("__FORGE_BACKEND_ID", "forge:one").env("__FORGE_UNWIND", "1");
        set_config_ids(&mut cmd);
        let first: Vec<_> = ConfigScope::ALL.iter().map(|&scope| id(&cmd, scope).unwrap()).collect();
        // Set again for a build that goes on with whole libraries: only
        // target code depends on it.
        cmd.env("FORGE_LAZY_LIBS", "0");
        set_config_ids(&mut cmd);
        assert_ne!(id(&cmd, ConfigScope::Target).unwrap(), first[0]);
        assert_eq!(id(&cmd, ConfigScope::Host).unwrap(), first[1]);
        assert_eq!(id(&cmd, ConfigScope::Check).unwrap(), first[2]);
    }

    #[test]
    fn whole_libraries_are_only_asked_for_when_some_could_be_without_native_code() {
        let lazy = |cmd: &Command| cmd.get_envs().find(|(k, _)| *k == "FORGE_LAZY_LIBS").and_then(|(_, v)| v).map(|v| v.to_string_lossy().into_owned());
        // No whole-program mode (a dev build): nothing to turn off, and
        // the configuration stays the one of the other commands.
        let mut cmd = Command::new("cargo");
        cmd.env_remove("FORGE_LTO").env_remove("FORGE_LAZY_LIBS");
        keep_native_code(&mut cmd);
        assert_eq!(lazy(&cmd), None);
        cmd.env("FORGE_LTO", "1");
        keep_native_code(&mut cmd);
        assert_eq!(lazy(&cmd), None);
        // The automatic mode, or the profile's with lazy libraries.
        cmd.env("FORGE_LTO", "auto");
        keep_native_code(&mut cmd);
        assert_eq!(lazy(&cmd).as_deref(), Some("0"));
        let mut cmd = Command::new("cargo");
        cmd.env("FORGE_LTO", "1").env("FORGE_LAZY_LIBS", "1");
        keep_native_code(&mut cmd);
        assert_eq!(lazy(&cmd).as_deref(), Some("0"));
        assert_eq!(effective_env(&cmd, "FORGE_LTO").as_deref(), Some(OsStr::new("1")));
        cmd.env_remove("FORGE_LTO");
        assert_eq!(effective_env(&cmd, "FORGE_LTO"), None);
    }

    #[test]
    fn custom_profile_lto_keeps_the_profile_name_intact() {
        let manifest = toml_edit::Document::parse(r#"
            [profile.foo]
            inherits = "release"
            [profile.release-lto]
            inherits = "release"
            lto = "thin"
            codegen-units = 1
            strip = true
            panic = "abort"
            [profile.my-release]
            inherits = "release-lto"
        "#).unwrap();
        for (name, mode, panic) in [
            ("foo", "auto", None),
            ("release-lto", "1", Some("abort")),
            ("my-release", "1", Some("abort")),
        ] {
            let profile = profile_settings(Some(&manifest), name);
            assert!(profile.release);
            assert_eq!(profile.panic, panic);
            let plan = plan_forge_lto(profile.release, true, profile.lto, None);
            assert_eq!(plan.forge_lto, Some(Some(mode)));
            let var = format!("CARGO_PROFILE_{}_LTO", name.to_uppercase().replace('-', "_"));
            let mut cmd = Command::new("cargo");
            let parsed = parse(&format!("--offline run --profile {name} arg -- --flag"));
            let mut args = parsed.cargo.clone();
            plan.apply_cargo_lto(&mut cmd, &mut args, &parsed, &var);
            if name == "foo" {
                assert_eq!(effective_env(&cmd, &var).as_deref(), Some(OsStr::new("false")));
                assert_eq!(args, parsed.cargo);
            } else {
                assert_eq!(effective_env(&cmd, &var), None);
                let config = format!("--config=profile.'{name}'.lto=false");
                assert_eq!(args, ["--offline", "run", &config, "--profile", name, "arg", "--", "--flag"]);
            }
        }
    }

    #[test]
    fn cargo_lto_override_avoids_ambiguous_environment_keys() {
        for name in ["release-debug", "release_strip", "dev-codegen-units", "test-panic", "bench-lto", "prüfung-lto"] {
            let var = format!("CARGO_PROFILE_{}_LTO", name.to_uppercase().replace('-', "_"));
            for (mode, value) in [(None, "'off'"), (Some("local"), "false")] {
                let mut cmd = Command::new("cargo");
                cmd.env(&var, "off");
                let parsed = parse(&format!("build --profile {name}"));
                let mut args = parsed.cargo.clone();
                let plan = plan_forge_lto(true, true, Some("off"), mode);
                plan.apply_cargo_lto(&mut cmd, &mut args, &parsed, &var);
                assert_eq!(effective_env(&cmd, &var), None);
                assert_eq!(args, ["build", &format!("--config=profile.'{name}'.lto={value}"), "--profile", name]);
            }
        }
    }

    #[test]
    fn plan_forge_lto_handles_profile_lto_off_and_local_mode() {
        // Default release profile (no `lto` key): automatic whole-program mode.
        assert_eq!(
            plan_forge_lto(true, true, None, None),
            LtoPlan { forge_lto: Some(Some("auto")), force_cargo_lto_false: true, warn_lto_off: false }
        );
        // `lto = "off"` without FORGE_LTO: warns on release codegen and keeps `-C lto=off`.
        assert_eq!(
            plan_forge_lto(true, true, Some("off"), None),
            LtoPlan { forge_lto: None, force_cargo_lto_false: false, warn_lto_off: true }
        );
        // `lto = "off"` on dev or check: no warning, still keeps `-C lto=off`.
        assert_eq!(
            plan_forge_lto(false, true, Some("off"), None),
            LtoPlan { forge_lto: None, force_cargo_lto_false: false, warn_lto_off: false }
        );
        assert_eq!(
            plan_forge_lto(true, false, Some("off"), None),
            LtoPlan { forge_lto: None, force_cargo_lto_false: false, warn_lto_off: false }
        );
        // `FORGE_LTO=0` silences warning and preserves `-C lto=off`.
        assert_eq!(
            plan_forge_lto(true, true, Some("off"), Some("0")),
            LtoPlan { forge_lto: None, force_cargo_lto_false: false, warn_lto_off: false }
        );
        assert_eq!(
            plan_forge_lto(true, true, Some("off"), Some("")),
            LtoPlan { forge_lto: None, force_cargo_lto_false: false, warn_lto_off: false }
        );
        // `FORGE_LTO=1` and `FORGE_LTO=auto` override `lto = "off"` by forcing
        // Cargo's profile LTO to `false` so rustc drops `-C lto=off`.
        assert_eq!(
            plan_forge_lto(true, true, Some("off"), Some("1")),
            LtoPlan { forge_lto: None, force_cargo_lto_false: true, warn_lto_off: false }
        );
        assert_eq!(
            plan_forge_lto(true, true, Some("off"), Some("auto")),
            LtoPlan { forge_lto: None, force_cargo_lto_false: true, warn_lto_off: false }
        );
        // `FORGE_LTO=local` overrides `lto = "off"` (and any profile LTO) to
        // keep Forge's per-crate CGU merge while removing `FORGE_LTO` so
        // whole-program LTO stays off and store keys match `lto = false`.
        for profile_lto in [None, Some("off"), Some("false"), Some("thin"), Some("fat")] {
            assert_eq!(
                plan_forge_lto(true, true, profile_lto, Some("local")),
                LtoPlan { forge_lto: Some(None), force_cargo_lto_false: true, warn_lto_off: false },
                "profile_lto={profile_lto:?}"
            );
        }
    }

    #[test]
    fn workspace_metadata_matches_default_members_and_package_selectors() {
        use serde_json::json;
        let metadata = json!({
            "workspace_default_members": ["member#bin"],
            "packages": [
                {"name": "app", "id": "member#bin", "targets": [{"kind": ["bin"], "crate_types": ["bin"]}]},
                {"name": "lib", "id": "member#lib", "targets": [{"kind": ["lib"], "crate_types": ["lib"]}]},
                {"name": "demo", "id": "member#example", "targets": [{"kind": ["example"], "crate_types": ["rlib"]}]},
            ],
        });
        assert_eq!(metadata_publishes_rlib(&metadata, false, &[], RlibRoots::Library), Some(false));
        assert_eq!(metadata_publishes_rlib(&metadata, true, &[], RlibRoots::Library), Some(true));
        assert_eq!(metadata_publishes_rlib(&metadata, false, &["lib", "app", "lib"], RlibRoots::Library), Some(true));
        assert_eq!(metadata_publishes_rlib(&metadata, false, &["lib", "absent"], RlibRoots::Library), None);
        assert_eq!(metadata_publishes_rlib(&metadata, false, &["demo"], RlibRoots::Examples), None);
    }

    #[test]
    fn a_unit_llvm_compiled_within_the_build_is_said_once() {
        let log = "miss\tfoo\t0\t5\tstored\n\
                   llvm-retry\tcrc\t0\t0\tinline assembly\n\
                   miss\tcrc\t0\t9\tcompiled with LLVM: the Forge backend failed\n\
                   llvm-retry\tcrc\t0\t0\tinline assembly\n\
                   llvm-retry\tseen\t0\t0\tx\n\
                   fallback\tother\t0\t0\ty\n";
        let mut warned = vec!["seen".to_string()];
        assert_eq!(
            retry_warnings(log, &mut warned),
            ["forge: warning: the Forge backend cannot compile `crc` yet (inline assembly): using LLVM for that crate and continuing the build"]
        );
        assert_eq!(warned, ["seen", "crc"]);
        // The same build's next run of cargo, or a later line: said already.
        assert!(retry_warnings(log, &mut warned).is_empty());
    }

    #[test]
    fn fallbacks_say_what_failed_and_what_forge_does() {
        let plain = fallback_warning("crc", "inline assembly", false);
        assert_eq!(plain, "forge: warning: the Forge backend cannot compile `crc` yet (inline assembly): using LLVM for that crate and continuing the build");
        let reason = format!("{}could not be loaded by rustc (can't find crate for `mac`, compiling `app`)", crate::wrapper::HOST_REASON);
        assert_eq!(
            fallback_warning("mac", &reason, false),
            "forge: warning: the proc-macro `mac`, compiled by the Forge backend, could not be loaded by rustc (can't find crate for `mac`, compiling `app`): \
             using LLVM for it and for the host libraries it links, and continuing the build"
        );
        let crash = format!("{}panicked at a.rs:1:2: boom", crate::wrapper::RESTORED_REASON);
        assert_eq!(
            fallback_warning("crc", &crash, false),
            "forge: warning: rustc crashed on `crc` with an incremental session restored from the store (it panicked at a.rs:1:2: boom): \
             using LLVM for that crate in this build only, and continuing"
        );
        assert!(fallback_warning("mac", &reason, true).ends_with("in an earlier build: `mac` and the host libraries it links are compiled with LLVM"));
    }

    #[test]
    fn doc_tests_get_the_backend() {
        assert_eq!(doctest_flags(None, None, false, "/p/lib f.dylib"), Some(("-Zcodegen-backend=/p/lib f.dylib".into(), true)));
        // The user's flags stay, in either form; the encoded one wins, as in cargo.
        assert_eq!(doctest_flags(None, Some("--cfg docsrs  -Dwarnings"), true, "/p"), Some(("--cfg\x1fdocsrs\x1f-Dwarnings\x1f-Zcodegen-backend=/p".into(), true)));
        assert_eq!(doctest_flags(Some("--cfg\x1fa b"), Some("-Dwarnings"), false, "/p"), Some(("--cfg\x1fa b\x1f-Zcodegen-backend=/p".into(), true)));
        // A backend the user chose is not replaced.
        assert_eq!(doctest_flags(None, Some("-Zcodegen-backend=cranelift"), false, "/p"), Some(("-Zcodegen-backend=cranelift".into(), false)));
        // In each of rustc's spellings.
        for chosen in ["-Zcodegen_backend=cranelift", "-Z codegen-backend=cranelift", "-Z codegen_backend=cranelift"] {
            assert!(doctest_flags(None, Some(chosen), false, "/p").is_some_and(|(_, added)| !added), "{chosen}");
        }
        // Flags from a cargo config would be lost behind a variable.
        assert_eq!(doctest_flags(None, None, true, "/p"), None);
        // The backend rustdoc gets: the last one, in either form.
        assert_eq!(doctest_backend("--cfg\x1fdocsrs"), None);
        assert_eq!(doctest_backend("-Zcodegen-backend=/p\x1f-Zcodegen-backend=cranelift"), Some("cranelift"));
        assert_eq!(doctest_backend("-Z\x1fcodegen-backend=cranelift\x1f-Zcodegen-backend=/p"), Some("/p"));
        assert_eq!(doctest_backend("-Zcodegen-backend=/p\x1f-Zcodegen_backend=cranelift"), Some("cranelift"));
        assert_eq!(doctest_backend("-Zcodegen-backend=/p\x1f-Z\x1fcodegen_backend=cranelift"), Some("cranelift"));
    }

    #[test]
    fn doctest_backend_gate_uses_each_rustdoc_invocations_target_and_panic_strategy() {
        let backend_flag = "-Zcodegen-backend=/forge/plugin";
        let keeps_backend = |host, flags: &[&str]| {
            let mut args: Vec<OsString> = ["--test", "src/lib.rs"].into_iter()
                .chain(flags.iter().copied()).chain([backend_flag]).map(OsString::from).collect();
            gate_doctest_backend(&mut args, OsStr::new(backend_flag), host);
            assert_eq!(args[1], "src/lib.rs");
            args.iter().any(|arg| arg == backend_flag)
        };
        let msvc = crate::wrapper::WINDOWS_MSVC;
        let gnu = crate::wrapper::WINDOWS_GNU;
        // MSVC keeps the backend when it unwinds, like every other target.
        assert!(keeps_backend(gnu, &["--target", msvc]));
        assert!(keeps_backend(msvc, &[]));
        assert!(keeps_backend(gnu, &["--target=x86_64-pc-windows-msvc", "-Cpanic=abort"]));
        assert!(keeps_backend(msvc, &["-C", "panic=abort"]));
        assert!(keeps_backend(msvc, &["-Cpanic=abort", "--codegen=panic=unwind"]));
        // wasm32 defaults to panic = "abort" in rustc, so doc tests stay on
        // Forge unless `-C panic=unwind` is passed without exception handling.
        assert!(keeps_backend(gnu, &["--target=wasm32-unknown-unknown"]));
        assert!(keeps_backend(gnu, &["--target=wasm32-wasip1"]));
        assert!(keeps_backend(gnu, &["--target=wasm32-wasip1-threads"]));
        assert!(keeps_backend(gnu, &["--target=wasm32-wasip2"]));
        assert!(!keeps_backend(gnu, &["--target=wasm32-unknown-unknown", "-Cpanic=unwind"]));
        assert!(!keeps_backend(gnu, &["--target=wasm32-wasip1", "-C", "panic=unwind"]));
        assert!(keeps_backend(gnu, &["--target=wasm32-unknown-unknown", "-Cpanic=unwind", "-Ctarget-feature=+exception-handling"]));
        assert!(keeps_backend(gnu, &["--target=wasm32-wasip1", "-Cpanic=unwind", "-C", "target-cpu=bleeding-edge"]));
        assert!(!keeps_backend(gnu, &["--target=wasm32-wasip1", "-Cpanic=unwind", "-Ctarget-feature=+exception-handling", "-Ctarget-feature=-exception-handling"]));
        assert!(keeps_backend(gnu, &["--target=wasm32-wasip1", "-Cpanic=unwind", "-Cpanic=abort"]));
        assert!(keeps_backend(gnu, &["--target=wasm32-wasip1", "-Cpanic=unwind", "-Cpanic=immediate-abort"]));
        assert!(mentions_wasm_exception_handling("-Cpanic=unwind -Ctarget-feature=+simd128,+exception-handling"));
        assert!(mentions_wasm_exception_handling("rustflags = [\"-Ctarget-cpu=bleeding-edge\"]"));
        assert!(!mentions_wasm_exception_handling("-Cpanic=unwind -Ctarget-feature=-exception-handling"));
        assert!(keeps_backend(gnu, &["--target=wasm32-wasip1", "-Cpanic=abort"]));
        assert!(keeps_backend(gnu, &["--target=wasm32-wasip1", "-Cpanic=immediate-abort"]));
        assert!(keeps_backend(gnu, &["--target=wasm32-wasip1", "-Cpanic=abort", "-Cpanic=immediate-abort"]));
        assert!(!keeps_backend(gnu, &["--target=wasm32-wasip1", "-Cpanic=immediate-abort", "--codegen=panic=unwind"]));
        assert!(!keeps_backend(gnu, &["--target=wasm32-wasip1", "-Cpanic=abort", "--codegen=panic=unwind"]));
        // WebAssembly 1.0 (MVP) code goes to LLVM even with default panic = "abort".
        let wasm = |flags: &[&str]| keeps_backend(gnu, &[&["--target=wasm32-wasip1"], flags].concat());
        assert!(wasm(&["-Ctarget-cpu=generic", "-Ctarget-feature=+simd128"]));
        assert!(wasm(&["-C", "target-feature=-simd128"]));
        assert!(!wasm(&["-Ctarget-cpu=mvp"]));
        assert!(!wasm(&["-C", "target-cpu=mvp"]));
        assert!(!wasm(&["--codegen=target_cpu=mvp"]));
        assert!(wasm(&["-Ctarget-cpu=mvp", "-C", "target-cpu=generic"]));
        assert!(!wasm(&["-Ctarget-cpu=lime1"]));
        assert!(wasm(&["-Ctarget-cpu=lime1", "-Ctarget-feature=+bulk-memory,+reference-types"]));
        assert!(!wasm(&["-C", "target-cpu=native"]));
        for feature in ["bulk-memory", "bulk-memory-opt", "sign-ext", "nontrapping-fptoint", "mutable-globals", "multivalue"] {
            assert!(!wasm(&[&format!("-Ctarget-feature=-{feature}")]), "{feature}");
            assert!(!wasm(&["-C", &format!("target-feature=+simd128,-{feature}")]), "{feature}");
            assert!(wasm(&[&format!("-Ctarget-feature=-{feature}"), "--codegen", &format!("target_feature=+{feature}")]), "{feature}");
        }
        assert!(wasm(&["-Ctarget-feature=-bulk-memory,+bulk-memory"]));
        assert!(!wasm(&["-Ctarget-feature=+bulk-memory,-bulk-memory"]));
        // Another target's flags are not read as WebAssembly's.
        assert!(keeps_backend(msvc, &["-Ctarget-cpu=mvp", "-Ctarget-feature=-sign-ext"]));
    }

    #[test]
    fn wasm_panic_unwind_detection_matches_cargo_rustflags_precedence() {
        assert!(!flags_select_panic_unwind([""]));
        assert!(!flags_select_panic_unwind(["-C", "panic=abort"]));
        assert!(!flags_select_panic_unwind(["-Cpanic=immediate-abort"]));
        assert!(flags_select_panic_unwind(["-C", "panic=unwind"]));
        assert!(flags_select_panic_unwind(["-Cpanic=unwind"]));
        assert!(flags_select_panic_unwind(["--codegen", "panic=unwind"]));
        assert!(flags_select_panic_unwind(["--codegen=panic=unwind"]));
        assert!(!flags_select_panic_unwind(["-Cpanic=unwind", "-Cpanic=abort"]));
        assert!(!flags_select_panic_unwind(["-Cpanic=unwind", "-Cpanic=immediate-abort"]));
        assert!(flags_select_panic_unwind(["-Cpanic=abort", "-Cpanic=unwind"]));

        let dir = store::test_dir("wasm-panic-unwind");
        let cargo_home = dir.join("cargo-home");
        fs::create_dir_all(&cargo_home).unwrap();
        let proj = dir.join("proj");
        fs::create_dir_all(&proj).unwrap();
        let wasm = vec!["wasm32-unknown-unknown".to_string()];
        let native = vec!["aarch64-apple-darwin".to_string()];
        let check = |cwd: &Path, overrides: &[String], targets: &[String], vars: &[(&str, &str)]| {
            let home_str = cargo_home.to_string_lossy().into_owned();
            wasm_panic_unwind_with(cwd, overrides, targets, |name| {
                if name == "CARGO_HOME" {
                    return Some(home_str.clone());
                }
                vars.iter().find(|(k, _)| *k == name).map(|(_, v)| (*v).to_string())
            })
        };

        // Default builds (no rustflags) do not unwind on wasm32.
        assert!(!check(&proj, &[], &wasm, &[]));
        assert!(!check(&proj, &[], &native, &[("RUSTFLAGS", "-Cpanic=unwind")]));
        // Direct RUSTFLAGS / CARGO_ENCODED_RUSTFLAGS / CARGO_BUILD_RUSTFLAGS.
        assert!(check(&proj, &[], &wasm, &[("RUSTFLAGS", "-C panic=unwind")]));
        assert!(!check(&proj, &[], &wasm, &[("RUSTFLAGS", "-C panic=unwind -C panic=abort")]));
        assert!(check(&proj, &[], &wasm, &[("CARGO_ENCODED_RUSTFLAGS", "-C\x1fpanic=unwind")]));
        assert!(!check(&proj, &[], &wasm, &[("CARGO_ENCODED_RUSTFLAGS", ""), ("RUSTFLAGS", "-Cpanic=unwind")]));
        assert!(check(&proj, &[], &wasm, &[("CARGO_BUILD_RUSTFLAGS", "-Cpanic=unwind")]));
        // Target-specific env var applies only to its target.
        assert!(check(&proj, &[], &wasm, &[("CARGO_TARGET_WASM32_UNKNOWN_UNKNOWN_RUSTFLAGS", "-Cpanic=unwind")]));
        assert!(!check(&proj, &[], &wasm, &[("CARGO_TARGET_X86_64_UNKNOWN_LINUX_GNU_RUSTFLAGS", "-Cpanic=unwind")]));
        assert!(!check(&proj, &[], &wasm, &[
            ("CARGO_TARGET_WASM32_UNKNOWN_UNKNOWN_RUSTFLAGS", "-Ctarget-feature=+simd128"),
            ("CARGO_BUILD_RUSTFLAGS", "-Cpanic=unwind"),
        ]));
        // `--config` overrides.
        assert!(check(&proj, &["build.rustflags=[\"-C\", \"panic=unwind\"]".into()], &wasm, &[]));
        assert!(check(&proj, &["target.wasm32-unknown-unknown.rustflags=\"-C panic=unwind\"".into()], &wasm, &[]));
        assert!(!check(&proj, &["target.aarch64-apple-darwin.rustflags=[\"-Cpanic=unwind\"]".into()], &wasm, &[]));
        // `.cargo/config.toml` handling and precedence.
        fs::create_dir_all(proj.join(".cargo")).unwrap();
        fs::write(
            proj.join(".cargo/config.toml"),
            "[target.aarch64-apple-darwin]\nrustflags = [\"-Cpanic=unwind\"]\n",
        ).unwrap();
        assert!(!check(&proj, &[], &wasm, &[]));
        fs::write(
            proj.join(".cargo/config.toml"),
            "[target.wasm32-unknown-unknown]\nrustflags = [\"-C\", \"panic=unwind\"]\n",
        ).unwrap();
        assert!(check(&proj, &[], &wasm, &[]));
        // RUSTFLAGS overrides config.toml.
        assert!(!check(&proj, &[], &wasm, &[("RUSTFLAGS", "")]));
        // A later --config abort overrides config.toml unwind.
        assert!(!check(&proj, &["target.wasm32-unknown-unknown.rustflags=[\"-Cpanic=abort\"]".into()], &wasm, &[]));
        // Target cfg table matching wasm.
        fs::write(
            proj.join(".cargo/config.toml"),
            "[target.'cfg(target_arch = \"wasm32\")']\nrustflags = [\"-Cpanic=unwind\"]\n",
        ).unwrap();
        assert!(check(&proj, &[], &wasm, &[]));
        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn doc_tests_run_as_cargo_decides() {
        for runs in ["test", "t -p foo --release", "test --doc", "test --lib --doc", "test -- --bins --no-run", "+stable test --features=x"] {
            assert!(runs_doctests(&parse(runs)), "{runs}");
        }
        for skips in [
            "bench", "build", "test --no-run", "test --doc --no-run", "test --lib", "test --bins", "test --bin app", "test --bin=app",
            "test --tests", "test --test it", "test --examples", "test --example=x", "test --benches", "test --bench b", "test --all-targets",
        ] {
            assert!(!runs_doctests(&parse(skips)), "{skips}");
        }
    }

    #[test]
    fn host_macros_are_on_unless_turned_off() {
        let host_macros = |args: &str, env: Option<&str>| host_macros(&parse(args), env);
        // The default: on, and not asked for (no note where it cannot be).
        assert_eq!(host_macros("build", None), (true, false));
        assert_eq!(host_macros("build", Some("")), (true, false));
        assert_eq!(host_macros("build", Some("  ")), (true, false));
        for off in ["0", "false", "FALSE", "no", "No", "off", "OFF", " 0 "] {
            assert_eq!(host_macros("build", Some(off)), (false, true), "{off:?}");
        }
        // Any other value turns it on, as it did when it was opt-in.
        for on in ["1", "true", "yes", "on", "ON", "2"] {
            assert_eq!(host_macros("build", Some(on)), (true, true), "{on:?}");
        }
        // A flag wins over the variable, and the last flag over the first.
        assert_eq!(host_macros("build --no-host-macros", None), (false, true));
        assert_eq!(host_macros("build --no-host-macros", Some("1")), (false, true));
        assert_eq!(host_macros("build --host-macros", Some("0")), (true, true));
        assert_eq!(host_macros("build --no-host-macros --host-macros", Some("off")), (true, true));
        assert_eq!(host_macros("build --host-macros --no-host-macros", Some("on")), (false, true));
    }

    #[test]
    fn forge_flags_are_removed_and_the_rest_is_cargo_s() {
        let a = parse("build --release --llvm -p foo --features a,b");
        assert_eq!(a.cargo, ["build", "--release", "-p", "foo", "--features", "a,b"]);
        assert!(a.llvm && !a.unwind && a.host_macros.is_none() && a.profile == "release");
        let a = parse("build --host-macros --release -- --host-macros");
        assert_eq!(a.cargo, ["build", "--release", "--", "--host-macros"]);
        assert!(a.host_macros == Some(true) && !a.no_llvm_fallback);
        let a = parse("build --no-host-macros --release -- --host-macros");
        assert_eq!(a.cargo, ["build", "--release", "--", "--host-macros"]);
        assert_eq!(a.host_macros, Some(false));
        // The last one wins.
        assert_eq!(parse("build --no-host-macros --host-macros").host_macros, Some(true));
        assert_eq!(parse("build --host-macros -p foo --no-host-macros").host_macros, Some(false));
        assert_eq!(parse("test -p foo -- --no-host-macros").host_macros, None, "arguments after -- belong to the test binary");
        assert_eq!(a.subcommand.as_deref(), Some("build"));
        let a = parse("test --no-llvm-fallback -p foo -- --no-llvm-fallback");
        assert_eq!(a.cargo, ["test", "-p", "foo", "--", "--no-llvm-fallback"]);
        assert!(a.no_llvm_fallback);

        let a = parse("+stable -Z unstable-options --config x=1 test --profile=ci --target wasm32-wasip1 -q -- --llvm --nocapture");
        assert_eq!(a.toolchain.as_deref(), Some("stable"));
        assert_eq!(a.subcommand.as_deref(), Some("test"));
        assert_eq!(a.cargo.join(" "), "-Z unstable-options --config x=1 test --profile=ci --target wasm32-wasip1 -q -- --llvm --nocapture");
        assert!(!a.llvm, "arguments after -- belong to the test binary");
        assert_eq!((a.profile.as_str(), a.targets.as_slice(), a.quiet), ("ci", &["wasm32-wasip1".to_string()][..], true));

        let a = parse("run --profile bench-fast --target=aarch64-apple-darwin");
        assert_eq!((a.profile.as_str(), a.targets[0].as_str()), ("bench-fast", "aarch64-apple-darwin"));
        assert_eq!(a.cargo.join(" "), "run --profile bench-fast --target=aarch64-apple-darwin");
        assert_eq!(parse("--version").subcommand, None);
        assert_eq!(parse("install ripgrep").profile, "release");
        assert_eq!(parse("install ripgrep").project, None);
        let a = parse("install --path app --debug");
        assert_eq!((a.profile.as_str(), a.project.as_deref()), ("dev", Some(Path::new("app"))));
        assert_eq!(parse("install --path=app --profile fast").profile, "fast");
        for flag in ["--manifest-path sub/Cargo.toml", "-m sub/Cargo.toml", "-msub/Cargo.toml", "-m=sub/Cargo.toml"] {
            assert_eq!(parse(&format!("build {flag}")).project.as_deref(), Some(Path::new("sub")), "{flag}");
        }
        assert_eq!(parse("build --path x").project, None);
    }

    #[test]
    fn clustered_short_options_mean_what_they_mean_in_cargo() {
        // Cargo clusters short options: `-qr` is `-q -r`.
        for argv in ["build -qr", "build -rq", "-q build -r"] {
            let a = parse(argv);
            assert_eq!((a.profile.as_str(), a.quiet), ("release", true), "{argv}");
        }
        // The value of one that takes a value ends the cluster.
        for argv in ["build -qj4", "build -qj 4"] {
            let a = parse(argv);
            assert_eq!((a.jobs.as_deref(), a.quiet), (Some("4"), true), "{argv}");
        }
        // A cluster that starts with one that takes a value is its value.
        assert_eq!(parse("build -j4q").jobs.as_deref(), Some("4q"));
        // Cargo drops the `=` between a short option and its value.
        let a = parse("build -qj=4");
        assert_eq!((a.jobs.as_deref(), a.quiet), (Some("4"), true));
        let a = parse("build -qC=dir");
        assert_eq!(a.config_args.directory.as_deref(), Some(std::path::Path::new("dir")));
        let a = parse("build -qZ=unstable-options");
        assert_eq!(a.config_args.unstable, vec!["unstable-options".to_string()]);
        // Unknown short options are Cargo's.
        let a = parse("build -pfoo");
        assert_eq!((a.profile.as_str(), a.cargo.join(" ").as_str()), ("dev", "build -pfoo"));
    }

    #[test]
    fn every_command_has_a_kind_and_unknown_ones_pass_through() {
        assert_eq!(kind_of("build"), Kind::Codegen);
        assert_eq!(kind_of("r"), Kind::Codegen);
        assert_eq!(kind_of("test"), Kind::Tests);
        assert_eq!(kind_of("clippy"), Kind::Check);
        assert_eq!(kind_of("package"), Kind::Check);
        assert_eq!(kind_of("publish"), Kind::Check);
        for check in ["check", "c", "clippy", "doc", "d", "rustdoc", "fix"] {
            assert!(is_frontend_check(Some(check)), "{check}");
        }
        for not_check in ["package", "publish", "build", "b", "run", "r", "test", "t", "bench", "install"] {
            assert!(!is_frontend_check(Some(not_check)), "{not_check}");
        }
        assert!(!is_frontend_check(None));
        for plain in ["fmt", "metadata", "add", "tree", "update", "nextest", "clean", "new", "publish-something"] {
            assert_eq!(kind_of(plain), Kind::Plain, "{plain}");
        }
    }

    #[test]
    fn invalidate_plain_cargo_units_preserves_check_and_host_units_in_both_layouts() {
        let dir = store::test_dir("invalidate-fingerprints");
        let fp_hex = |n: u64| -> String {
            let mut s = String::with_capacity(16);
            for b in n.to_le_bytes() {
                use std::fmt::Write as _;
                let _ = write!(&mut s, "{b:02x}");
            }
            s
        };

        // 1. Fine-grained layout (`build/<pkg>/<hash>/{fingerprint,out}`).
        let fg = dir.join("fg/debug");
        let add_fg = |pkg: &str, hash: &str, stem: &str, fp_id: u64, json: &str, dep: &[u8], files: &[(&str, &[u8])]| -> (PathBuf, PathBuf) {
            let unit = fg.join("build").join(pkg).join(hash);
            let fp = unit.join("fingerprint");
            let out = unit.join("out");
            fs::create_dir_all(&fp).unwrap();
            fs::create_dir_all(&out).unwrap();
            let hash_file = fp.join(stem);
            let dep_file = fp.join(format!("dep-{stem}"));
            fs::write(&hash_file, fp_hex(fp_id)).unwrap();
            fs::write(fp.join(format!("{stem}.json")), json).unwrap();
            fs::write(&dep_file, dep).unwrap();
            for (name, content) in files {
                fs::write(out.join(name), content).unwrap();
            }
            (hash_file, dep_file)
        };
        let (bs, _) = add_fg(
            "app", "1111111111111111", "build-script-build-script-build", 10,
            r#"{"profile":100,"deps":[[1,"bhren",false,20],[2,"shared",false,90]]}"#,
            b"build.rs",
            &[("build_script_build", b"bin"), ("build_script_build.d", b"")],
        );
        // Renamed host-only build-dep (`bhren` -> `bh_real`) with a distinct host profile hash.
        let (bs_dep, _) = add_fg(
            "bh_real", "2222222222222222", "lib-bh_real", 20,
            r#"{"profile":150,"deps":[]}"#,
            b"lib.rs",
            &[("libbh_real-2222222222222222.rlib", b"rlib"), ("bh_real-2222222222222222.d", b"")],
        );
        let (pm, _) = add_fg(
            "pm", "3333333333333333", "lib-pm", 30,
            r#"{"profile":100,"deps":[[3,"pm_helper",false,40],[2,"shared",false,90]]}"#,
            b"lib.rs",
            &[
                ("libpm-3333333333333333.dylib", b"macho__rustc_proc_macro_decls_xyz"),
                ("pm-3333333333333333.abc.rcgu.o", b"obj"),
                ("pm-3333333333333333.d", b""),
            ],
        );
        let (pm_dep, pm_dep_dep) = add_fg(
            "pm_helper", "4444444444444444", "lib-pm_helper", 40,
            r#"{"profile":150,"deps":[]}"#,
            b"lib.rs",
            &[("libpm_helper-4444444444444444.rlib", b"rlib"), ("pm_helper-4444444444444444.d", b"")],
        );
        let (check_lib, _) = add_fg(
            "mylib", "5555555555555555", "lib-mylib", 50,
            r#"{"profile":200,"deps":[]}"#,
            b"lib.rs",
            &[("libmylib-5555555555555555.rmeta", b"meta"), ("mylib-5555555555555555.d", b"")],
        );
        let (target_lib_cargo, target_lib_dep) = add_fg(
            "mylib", "6666666666666666", "lib-mylib", 60,
            r#"{"profile":300,"deps":[]}"#,
            b"lib.rs",
            &[("libmylib-6666666666666666.rlib", b"rlib"), ("libmylib-6666666666666666.rmeta", b"meta"), ("mylib-6666666666666666.d", b"")],
        );
        let (shared_lib_cargo, shared_lib_dep) = add_fg(
            "shared", "9999999999999999", "lib-shared", 90,
            r#"{"profile":300,"deps":[]}"#,
            b"lib.rs",
            &[("libshared-9999999999999999.rlib", b"rlib"), ("shared-9999999999999999.d", b"")],
        );
        let (target_bin_cargo, target_bin_dep) = add_fg(
            "app", "7777777777777777", "bin-app", 70,
            r#"{"profile":300,"deps":[[5,"mylib",false,60],[7,"pm",false,30],[2,"shared",false,90]]}"#,
            b"main.rs",
            &[("app", b"bin"), ("app.d", b"")],
        );
        let (target_bin_forge, target_bin_forge_dep) = add_fg(
            "other", "8888888888888888", "bin-other", 80,
            r#"{"profile":300,"deps":[]}"#,
            b"main.rs\0__FORGE_CONFIG_ID\0deadbeef",
            &[("other", b"bin"), ("other.d", b"")],
        );

        invalidate_plain_cargo_units(&fg);
        assert!(bs.exists(), "build script must stay intact");
        assert!(bs_dep.exists(), "renamed build script dep must stay intact");
        assert!(pm.exists(), "proc-macro must stay intact");
        assert!(pm_dep.exists() && pm_dep_dep.exists(), "proc-macro dep hash+dep must stay intact");
        assert!(check_lib.exists(), "check-only .rmeta unit must stay intact");
        assert!(target_bin_forge.exists(), "forge-built unit must stay intact");
        assert!(!target_lib_cargo.exists() && !target_lib_dep.exists(), "plain-cargo target lib hash+dep must be invalidated");
        assert!(!shared_lib_cargo.exists() && !shared_lib_dep.exists(), "shared host+target lib hash+dep must be invalidated");
        assert!(!target_bin_cargo.exists() && !target_bin_dep.exists(), "plain-cargo target bin hash+dep must be invalidated");

        // Second clean pass writes `.forge-fp-scan`, and third pass hits it directly.
        #[cfg(any(unix, windows))]
        {
            std::thread::sleep(Duration::from_millis(25));
            assert_eq!(invalidate_plain_cargo_units(&fg), ScanOutcome::CleanWritten);
            assert!(fg.join(FP_SCAN_CACHE_FILE).is_file());
            assert_eq!(invalidate_plain_cargo_units(&fg), ScanOutcome::CacheHit);

            // Editing a single Forge-built unit hits the incremental cache path.
            fs::write(&target_bin_forge_dep, b"main.rs\0__FORGE_CONFIG_ID\0cafebabe").unwrap();
            std::thread::sleep(Duration::from_millis(25));
            assert_eq!(invalidate_plain_cargo_units(&fg), ScanOutcome::CacheHit);
            assert!(target_bin_forge.exists());

            // Switching to plain-cargo on that unit misses the cache and invalidates it.
            fs::write(&target_bin_forge_dep, b"main.rs").unwrap();
            std::thread::sleep(Duration::from_millis(25));
            assert_eq!(invalidate_plain_cargo_units(&fg), ScanOutcome::NeedsPostBuildRefresh);
            assert!(!target_bin_forge.exists() && !target_bin_forge_dep.exists());
        }


        // 2. Classic layout (`.fingerprint/<pkg>-<hash>/` + `deps/`).
        let cl = dir.join("cl/debug");
        let cl_deps = cl.join("deps");
        fs::create_dir_all(&cl_deps).unwrap();
        let add_cl = |pkg: &str, hash: &str, stem: &str, fp_id: u64, json: &str, dep: &[u8], d_targets: &[&str]| -> (PathBuf, PathBuf) {
            let fp = cl.join(".fingerprint").join(format!("{pkg}-{hash}"));
            fs::create_dir_all(&fp).unwrap();
            let hash_file = fp.join(stem);
            let dep_file = fp.join(format!("dep-{stem}"));
            fs::write(&hash_file, fp_hex(fp_id)).unwrap();
            fs::write(fp.join(format!("{stem}.json")), json).unwrap();
            fs::write(&dep_file, dep).unwrap();
            let mut d_text = String::new();
            for t in d_targets {
                let p = cl_deps.join(t);
                d_text.push_str(&format!("{}: src/lib.rs\n\n", p.display()));
            }
            fs::write(cl_deps.join(format!("{pkg}-{hash}.d")), d_text).unwrap();
            (hash_file, dep_file)
        };
        let cl_pm_dylib = cl_deps.join("libpm-aaaaaaaaaaaaaaaa.dylib");
        fs::write(&cl_pm_dylib, b"elf__rustc_proc_macro_decls_abc").unwrap();
        let (cl_pm, _) = add_cl(
            "pm", "aaaaaaaaaaaaaaaa", "lib-pm", 101,
            r#"{"profile":100,"deps":[]}"#,
            b"lib.rs",
            &["pm-aaaaaaaaaaaaaaaa.d", "libpm-aaaaaaaaaaaaaaaa.dylib"],
        );
        let (cl_check, _) = add_cl(
            "mylib", "bbbbbbbbbbbbbbbb", "lib-mylib", 102,
            r#"{"profile":200,"deps":[]}"#,
            b"lib.rs",
            &["mylib-bbbbbbbbbbbbbbbb.d", "libmylib-bbbbbbbbbbbbbbbb.rmeta"],
        );
        let (cl_bin, cl_bin_dep) = add_cl(
            "app", "cccccccccccccccc", "bin-app", 103,
            r#"{"profile":300,"deps":[]}"#,
            b"main.rs",
            &["app-cccccccccccccccc.d", "app-cccccccccccccccc"],
        );
        invalidate_plain_cargo_units(&cl);
        assert!(cl_pm.exists(), "classic proc-macro must stay intact");
        assert!(cl_check.exists(), "classic check-only .rmeta must stay intact");
        assert!(!cl_bin.exists() && !cl_bin_dep.exists(), "classic plain-cargo bin hash+dep must be invalidated");

        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn invalidate_plain_cargo_units_leaves_every_unit_forge_recorded_to_cargo() {
        // The units of a Forge build, each with the configuration id of its
        // scope: cargo compiles them again when that id changes. Nothing
        // here is plain cargo's.
        let dir = store::test_dir("invalidate-fingerprints-scopes");
        let profile = dir.join("debug");
        let add = |pkg: &str, hash: &str, stem: &str, scope: Option<ConfigScope>, files: &[(&str, &[u8])]| -> PathBuf {
            let unit = profile.join("build").join(pkg).join(hash);
            let (fp, out) = (unit.join("fingerprint"), unit.join("out"));
            fs::create_dir_all(&fp).unwrap();
            fs::create_dir_all(&out).unwrap();
            fs::write(fp.join(stem), "0100000000000000").unwrap();
            fs::write(fp.join(format!("{stem}.json")), r#"{"profile":100,"deps":[]}"#).unwrap();
            let mut dep = b"lib.rs".to_vec();
            if let Some(scope) = scope {
                dep.extend_from_slice(format!("\0{}\0deadbeef", scope.env()).as_bytes());
            }
            fs::write(fp.join(format!("dep-{stem}")), dep).unwrap();
            for (name, content) in files {
                fs::write(out.join(name), content).unwrap();
            }
            fp.join(stem)
        };
        let proc_macro: &[(&str, &[u8])] = &[("libpm-1.dylib", b"macho__rustc_proc_macro_decls_xyz"), ("pm-1.d", b"")];
        let units = [
            add("pm", "1111111111111111", "lib-pm", Some(ConfigScope::Host), proc_macro),
            add("app", "2222222222222222", "build-script-build-script-build", Some(ConfigScope::Host), &[("build_script_build", b"bin")]),
            add("helper", "3333333333333333", "lib-helper", Some(ConfigScope::Host), &[("libhelper-3.rlib", b"rlib")]),
            add("mylib", "4444444444444444", "lib-mylib", Some(ConfigScope::Check), &[("libmylib-4.rmeta", b"meta")]),
            add("mylib", "5555555555555555", "lib-mylib", Some(ConfigScope::Target), &[("libmylib-5.rlib", b"rlib")]),
            add("app", "6666666666666666", "bin-app", Some(ConfigScope::Target), &[("app", b"bin")]),
        ];
        invalidate_plain_cargo_units(&profile);
        for unit in &units {
            assert!(unit.exists(), "{}", unit.display());
        }
        // The same proc-macro from plain cargo is LLVM's, and stays: a Forge
        // build takes it as it is, whether or not it compiles host code
        // itself (`--host-macros`), so that `cargo check` (rust-analyzer)
        // does not compile it again after every build. A plain bin is
        // always Forge's to compile.
        let plain_pm = add("pm", "7777777777777777", "lib-pm", None, proc_macro);
        let plain_bin = add("app", "8888888888888888", "bin-app", None, &[("app", b"bin")]);
        invalidate_plain_cargo_units(&profile);
        assert!(plain_pm.exists() && !plain_bin.exists());
        for unit in &units {
            assert!(unit.exists(), "{}", unit.display());
        }
        fs::remove_dir_all(dir).unwrap();
    }

    /// The units of a profile large enough for the scan to run on several
    /// threads, in both layouts: what the scan keeps and invalidates, and
    /// when its cache answers, are those of a small one.
    #[test]
    fn a_large_profile_is_scanned_on_threads_with_the_same_answers() {
        #[derive(Clone, Copy, PartialEq, Debug)]
        enum Unit {
            Forge,
            Check,
            Plain,
        }
        let dir = store::test_dir("invalidate-fingerprints-large");
        let count = FP_SCAN_PER_THREAD * FP_SCAN_THREADS + 9;
        let kind = |i: usize| [Unit::Forge, Unit::Check, Unit::Plain][i % 3];
        let dep_of = |unit: Unit| -> &'static [u8] {
            if unit == Unit::Forge { b"lib.rs\0__FORGE_CONFIG_ID\0deadbeef" } else { b"lib.rs" }
        };
        let json_of = |unit: Unit| if unit == Unit::Check { r#"{"profile":200,"deps":[]}"# } else { r#"{"profile":300,"deps":[]}"# };
        // One unit: its hash file and its dep file.
        let add = |profile: &Path, classic: bool, i: usize, hash: &str, unit: Unit| -> (PathBuf, PathBuf) {
            let (pkg, stem) = (format!("p{i}"), format!("lib-p{i}"));
            let fp = if classic {
                profile.join(".fingerprint").join(format!("{pkg}-{hash}"))
            } else {
                profile.join("build").join(&pkg).join(hash).join("fingerprint")
            };
            fs::create_dir_all(&fp).unwrap();
            fs::write(fp.join(&stem), "0100000000000000").unwrap();
            fs::write(fp.join(format!("{stem}.json")), json_of(unit)).unwrap();
            fs::write(fp.join(format!("dep-{stem}")), dep_of(unit)).unwrap();
            let mut outputs = vec![format!("libp{i}-{hash}.rmeta")];
            if unit != Unit::Check {
                outputs.push(format!("libp{i}-{hash}.rlib"));
            }
            if classic {
                let deps = profile.join("deps");
                fs::create_dir_all(&deps).unwrap();
                let mut d = String::new();
                for name in &outputs {
                    d.push_str(&format!("{}: src/lib.rs\n\n", deps.join(name).display()));
                }
                fs::write(deps.join(format!("{pkg}-{hash}.d")), d).unwrap();
            } else {
                let out = fp.parent().unwrap().join("out");
                fs::create_dir_all(&out).unwrap();
                for name in &outputs {
                    fs::write(out.join(name), b"lib").unwrap();
                }
            }
            (fp.join(&stem), fp.join(format!("dep-{stem}")))
        };
        let kept = |units: &[(PathBuf, PathBuf, Unit)]| {
            for (i, (hash, dep, unit)) in units.iter().enumerate() {
                let plain = *unit == Unit::Plain;
                assert_eq!(!hash.exists() && !dep.exists(), plain, "unit {i}: {unit:?}");
            }
        };
        for classic in [false, true] {
            let profile = dir.join(if classic { "cl/debug" } else { "fg/debug" });
            let units: Vec<_> = (0..count)
                .map(|i| {
                    let (hash, dep) = add(&profile, classic, i, &format!("{:016x}", 0x1000 + i), kind(i));
                    (hash, dep, kind(i))
                })
                .collect();
            assert!(par_ranges(count, |r| r).len() > 1 || std::thread::available_parallelism().map_or(1, |n| n.get()) == 1);
            assert_eq!(invalidate_plain_cargo_units(&profile), ScanOutcome::NeedsPostBuildRefresh);
            kept(&units);

            #[cfg(any(unix, windows))]
            {
                let mut units = units;
                std::thread::sleep(Duration::from_millis(25));
                assert_eq!(invalidate_plain_cargo_units(&profile), ScanOutcome::CleanWritten);
                assert_eq!(invalidate_plain_cargo_units(&profile), ScanOutcome::CacheHit);

                // Forge compiles a unit at the end of the list again: the
                // cache answers, past the first thread's range.
                let last_forge = (0..count).rev().find(|&i| kind(i) == Unit::Forge).unwrap();
                fs::write(&units[last_forge].1, b"lib.rs\0__FORGE_CONFIG_ID\0cafebabe").unwrap();
                std::thread::sleep(Duration::from_millis(25));
                assert_eq!(invalidate_plain_cargo_units(&profile), ScanOutcome::CacheHit);
                kept(&units);

                // Plain cargo compiles it, writing its files in place (no
                // directory changes): the scan sees it and invalidates it.
                fs::write(&units[last_forge].1, b"lib.rs").unwrap();
                units[last_forge].2 = Unit::Plain;
                std::thread::sleep(Duration::from_millis(25));
                assert_eq!(invalidate_plain_cargo_units(&profile), ScanOutcome::NeedsPostBuildRefresh);
                kept(&units);
                std::thread::sleep(Duration::from_millis(25));
                assert_eq!(invalidate_plain_cargo_units(&profile), ScanOutcome::CleanWritten);

                // A new unit of a package plain cargo compiled (a new hash
                // directory), and a new package: the scan starts over and
                // finds both, and leaves the rest as it was.
                let (hash, dep) = add(&profile, classic, 1, "ffffffffffff0001", Unit::Plain);
                units.push((hash, dep, Unit::Plain));
                let (hash, dep) = add(&profile, classic, count, "ffffffffffff0002", Unit::Plain);
                units.push((hash, dep, Unit::Plain));
                std::thread::sleep(Duration::from_millis(25));
                assert_eq!(invalidate_plain_cargo_units(&profile), ScanOutcome::NeedsPostBuildRefresh);
                kept(&units);
                std::thread::sleep(Duration::from_millis(25));
                assert_eq!(invalidate_plain_cargo_units(&profile), ScanOutcome::CleanWritten);
                assert_eq!(invalidate_plain_cargo_units(&profile), ScanOutcome::CacheHit);
            }
        }
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn par_ranges_runs_every_index_once_in_order() {
        for len in [0, 1, FP_SCAN_PER_THREAD * 2 - 1, FP_SCAN_PER_THREAD * 2, FP_SCAN_PER_THREAD * FP_SCAN_THREADS * 3 + 7] {
            let parts = par_ranges(len, |range| range.collect::<Vec<_>>());
            assert!((1..=FP_SCAN_THREADS).contains(&parts.len()), "{len}");
            if len < FP_SCAN_PER_THREAD * 2 {
                assert_eq!(parts.len(), 1, "{len}");
            }
            assert_eq!(parts.concat(), (0..len).collect::<Vec<_>>(), "{len}");
        }
        let len = FP_SCAN_PER_THREAD * 4;
        let panicked = std::panic::catch_unwind(|| {
            par_ranges(len, |range| assert!(!range.contains(&(len - 1)), "the last range panics"))
        });
        assert!(panicked.is_err());
    }

    #[test]
    fn same_program_knows_hard_links_and_copies() {
        let dir = store::test_dir("same-program");
        let file = |name: &str, content: &[u8]| {
            let path = dir.join(name);
            fs::write(&path, content).unwrap();
            path
        };
        let program = file("program", b"program-one");
        let copy = file("copy", b"program-one");
        let same_len = file("same-len", b"program-two");
        let longer = file("longer", b"program-three");
        let link = dir.join("link");
        fs::hard_link(&program, &link).unwrap();
        assert!(same_program(&program, &program));
        assert!(same_program(&program, &link) && same_program(&link, &program));
        assert!(same_program(&program, &copy));
        assert!(!same_program(&program, &same_len));
        assert!(!same_program(&program, &longer));
        assert!(!same_program(&program, &dir.join("missing")));
        // Rewritten in place, a hard link is still the same file, and a
        // copy is no longer the same program.
        fs::write(&program, b"program-new").unwrap();
        assert!(same_program(&program, &link));
        assert!(!same_program(&program, &copy));
        // Replaced by another file, it is no longer the link's.
        fs::remove_file(&program).unwrap();
        fs::write(&program, b"program-old").unwrap();
        assert!(!same_program(&program, &link));
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn plugin_meta_key_tracks_identity_and_changes() {
        let dir = store::test_dir("plugin-meta-key");
        let plugin = dir.join("plugin.dll");
        fs::write(&plugin, b"fake-plugin-v1-rustc_driver-0123456789abcdef.dll").unwrap();
        let canon = plugin.canonicalize().unwrap();
        let id1 = store::FileIdentity::from_path(&canon).unwrap();
        let key1 = plugin_meta_key(&canon, &id1);
        assert_eq!(key1.len(), 64);

        // Same-length rewrite restoring mtime must still invalidate the plugin cache key.
        let old_mtime = fs::metadata(&canon).unwrap().modified().unwrap();
        std::thread::sleep(Duration::from_millis(25));
        let mut f = fs::File::options().write(true).truncate(true).open(&canon).unwrap();
        f.write_all(b"fake-plugin-v2-rustc_driver-fedcba9876543210.dll").unwrap();
        f.set_modified(old_mtime).unwrap();
        drop(f);
        let id2 = store::FileIdentity::from_path(&canon).unwrap();
        let key2 = plugin_meta_key(&canon, &id2);
        assert_ne!(key1, key2);

        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn build_dir_in_plain_config_files_is_read_as_cargo_reads_it() {
        let dir = store::test_dir("config-build-dir");
        let (near, far) = (dir.join("ws/sub/.cargo"), dir.join("ws/.cargo"));
        fs::create_dir_all(&near).unwrap();
        fs::create_dir_all(&far).unwrap();
        let read = |key: &str| read_config_string([near.clone(), far.clone()], key);
        let found = |value: &str, dir: &Path| Ok(Some((value.to_string(), dir.to_path_buf())));
        assert_eq!(read("build-dir"), Ok(None));
        fs::write(far.join("config.toml"), "[build]\nbuild-dir = \"far-build\"\ntarget-dir = \"far-target\"\n").unwrap();
        assert_eq!(read("build-dir"), found("far-build", &far));
        assert_eq!(read("target-dir"), found("far-target", &far));
        // The nearest file wins, in each of TOML's ways to write it.
        for text in [
            "[build]\nbuild-dir = \"near\"\n",
            "build.build-dir = \"near\"\n",
            "build = { build-dir = \"near\" }\n",
            "include = [\"other.toml\"]\n[build]\nbuild-dir = \"near\"\n",
        ] {
            fs::write(near.join("config.toml"), text).unwrap();
            assert_eq!(read("build-dir"), found("near", &near), "{text}");
            assert_eq!(read("target-dir"), if text.starts_with("include") { Err(()) } else { found("far-target", &far) }, "{text}");
        }
        // Only Cargo knows what an include sets, an unreadable file, or
        // a value that is not a string.
        for text in ["include = [\"other.toml\"]\n", "[build\n", "[build]\nbuild-dir = 4\n", "[build]\nbuild-dir = [\"a\"]\n"] {
            fs::write(near.join("config.toml"), text).unwrap();
            assert_eq!(read("build-dir"), Err(()), "{text}");
        }
        fs::write(near.join("config.toml"), "[build]\njobs = 4\n").unwrap();
        assert_eq!(read("build-dir"), found("far-build", &far));
        // The legacy `config` file is the one Cargo reads.
        fs::write(near.join("config"), "[build]\nbuild-dir = \"legacy\"\n").unwrap();
        assert_eq!(read("build-dir"), found("legacy", &near));

        // A path is relative to the directory of the `.cargo` directory,
        // not to the one forge runs in.
        let ws = dir.join("ws");
        assert_eq!(config_relative_dir("bd", &far, || None), Ok(ws.join("bd")));
        assert_eq!(config_relative_dir("../bd", &near, || None), Ok(ws.join("sub/../bd")));
        let abs = dir.join("abs");
        assert_eq!(config_relative_dir(abs.to_str().unwrap(), &near, || None), Ok(abs.clone()));
        let root = || Some(ws.join("root"));
        assert_eq!(config_relative_dir("{workspace-root}/bd", &near, root), Ok(ws.join("root").join("bd")));
        assert_eq!(config_relative_dir("{workspace-root}/bd", &near, || None), Err(()));
        for template in ["{cargo-cache-home}/bd", "{workspace-path-hash}", "{workspace-root}/{workspace-path-hash}"] {
            assert_eq!(config_relative_dir(template, &near, root), Err(()), "{template}");
        }
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn a_plugin_for_the_same_rustc_on_another_host_says_so() {
        let dir = store::test_dir("plugin-other-host");
        let plugin = dir.join(PLUGIN);
        fs::write(&plugin, "plugin").unwrap();
        let version = |host: &str| format!("rustc 1.102.0-nightly (8eb778d04 2026-11-12)\nhost: {host}\nrelease: 1.102.0-nightly\n");
        let marker = Marker { version: version("x86_64-apple-darwin"), toolchain: None };
        fs::write(version_marker(&plugin), marker.to_text()).unwrap();
        let tc = |host: &str| Toolchain { cargo: "/tc/bin/cargo".into(), rustc: "/tc/bin/rustc".into(), version: version(host), source: Source::Nightly, dir: None, direct_rustc: None };
        assert_eq!(plugin_mismatch(&plugin, &tc("x86_64-apple-darwin")), None);
        let why = plugin_mismatch(&plugin, &tc("aarch64-apple-darwin")).unwrap();
        assert!(why.ends_with("on x86_64-apple-darwin, not on aarch64-apple-darwin"), "{why}");
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn forge_backend_resolves_file_or_directory_layouts() {
        let dir = store::test_dir("backend-dir-resolve");
        let direct_dir = dir.join("direct");
        fs::create_dir_all(&direct_dir).unwrap();
        let direct_plugin = direct_dir.join(PLUGIN);
        fs::write(&direct_plugin, b"\0@rpath/librustc_driver-1111111111111111.dylib\0").unwrap();

        // 1. Direct plugin file path (existing behavior).
        assert_eq!(plugins_from_backend_path(&direct_plugin), vec![direct_plugin.clone()]);

        // 2. Directory directly containing the plugin file.
        let resolved_direct = plugins_from_backend_path(&direct_dir);
        assert_eq!(resolved_direct, vec![direct_plugin.clone()]);
        assert!(resolved_direct.iter().all(|p| p.is_file()));

        // 3. Root backend/ directory containing <toolchain>/<PLUGIN> subdirs.
        let root_backend = dir.join("backend");
        let stable_slot = root_backend.join("1.100.1");
        let nightly_slot = root_backend.join("nightly-2026-11-13");
        fs::create_dir_all(&stable_slot).unwrap();
        fs::create_dir_all(&nightly_slot).unwrap();
        let stable_plugin = stable_slot.join(PLUGIN);
        let nightly_plugin = nightly_slot.join(PLUGIN);
        fs::write(&stable_plugin, b"\0@rpath/librustc_driver-aaaaaaaaaaaaaaaa.dylib\0").unwrap();
        fs::write(&nightly_plugin, b"\0@rpath/librustc_driver-bbbbbbbbbbbbbbbb.dylib\0").unwrap();

        let from_root = plugins_from_backend_path(&root_backend);
        assert_eq!(from_root, vec![stable_plugin.clone(), nightly_plugin.clone()]);
        assert!(from_root.iter().all(|p| p.is_file()));

        // Create matching fake toolchain sysroots so select_plugin_for picks by active toolchain.
        let tc_root = dir.join("rustup/toolchains");
        let make_tc = |folder: &str, release: &str, driver_hex: &str| {
            let sysroot = tc_root.join(format!("{folder}-{HOST_TARGET}"));
            fs::create_dir_all(sysroot.join("bin")).unwrap();
            fs::create_dir_all(sysroot.join("lib")).unwrap();
            let lib_ext = if cfg!(target_os = "macos") { "dylib" } else if cfg!(windows) { "dll" } else { "so" };
            let lib_prefix = if cfg!(windows) { "" } else { "lib" };
            fs::write(sysroot.join("lib").join(format!("{lib_prefix}rustc_driver-{driver_hex}.{lib_ext}")), "").unwrap();
            Toolchain {
                cargo: sysroot.join("bin/cargo"),
                rustc: sysroot.join("bin/rustc"),
                version: format!("rustc {release}\nhost: {HOST_TARGET}\nrelease: {release}\n"),
                source: Source::Default,
                dir: None,
                direct_rustc: None,
            }
        };
        let stable_tc = make_tc("1.100.1", "1.100.1", "aaaaaaaaaaaaaaaa");
        let nightly_tc = make_tc("nightly-2026-11-13", "1.102.0-nightly", "bbbbbbbbbbbbbbbb");
        assert_eq!(select_plugin_for(&from_root, &stable_tc), Some(stable_plugin.clone()));
        assert_eq!(select_plugin_for(&from_root, &nightly_tc), Some(nightly_plugin.clone()));
        assert_eq!(select_plugin_for(&plugins_from_backend_path(&stable_slot), &stable_tc), Some(stable_plugin.clone()));

        // Without driver symbols, select_plugin_for still breaks ties by toolchain directory name.
        let untyped = dir.join("untyped-backend");
        let untyped_stable = untyped.join("1.100.1").join(PLUGIN);
        let untyped_nightly = untyped.join("nightly-2026-11-13").join(PLUGIN);
        fs::create_dir_all(untyped_stable.parent().unwrap()).unwrap();
        fs::create_dir_all(untyped_nightly.parent().unwrap()).unwrap();
        fs::write(&untyped_stable, "plain").unwrap();
        fs::write(&untyped_nightly, "plain").unwrap();
        let from_untyped = plugins_from_backend_path(&untyped);
        assert_eq!(select_plugin_for(&from_untyped, &stable_tc), Some(untyped_stable));
        assert_eq!(select_plugin_for(&from_untyped, &nightly_tc), Some(untyped_nightly));

        // 4. Empty or wrong directory returns no plugins and an actionable error.
        let empty_dir = dir.join("empty");
        fs::create_dir_all(empty_dir.join("other")).unwrap();
        fs::write(empty_dir.join("not-a-plugin.txt"), "nope").unwrap();
        assert!(plugins_from_backend_path(&empty_dir).is_empty());
        let dir_err = forge_backend_error(&empty_dir);
        assert!(dir_err.contains("FORGE_BACKEND:") && dir_err.contains(PLUGIN) && dir_err.contains(&format!("<toolchain>/{PLUGIN}")), "{dir_err}");
        assert!(dir_err.contains(&empty_dir.display().to_string()), "{dir_err}");
        assert_eq!(missing_plugin_reason_with(Some(&empty_dir), false), dir_err);
        assert_eq!(missing_plugin_reason_with(Some(&empty_dir), true), dir_err);

        // 5. Nonexistent path reports clear error.
        let missing = dir.join("does-not-exist");
        assert!(plugins_from_backend_path(&missing).is_empty());
        let missing_err = forge_backend_error(&missing);
        assert!(missing_err.contains("is not a file or backend directory"), "{missing_err}");

        // 6. Directory named PLUGIN is never returned as a plugin file.
        let bogus_dir = dir.join("bogus");
        fs::create_dir_all(bogus_dir.join(PLUGIN)).unwrap();
        assert!(plugins_from_backend_path(&bogus_dir).is_empty());

        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn build_std_adds_the_flag_and_a_target() {
        let tc = Toolchain {
            cargo: "/tc/bin/cargo".into(),
            rustc: "/tc/bin/rustc".into(),
            version: "host: aarch64-apple-darwin\nrelease: 1.102.0-nightly\n".into(),
            source: Source::Nightly,
            dir: None,
            direct_rustc: None,
        };
        // No rust-src in that toolchain.
        assert!(build_std_args(&parse("build --release"), &tc, &[], false).is_err());
        let dir = std::env::temp_dir().join(format!("forge-build-std-{}", std::process::id()));
        let lib = dir.join("lib/rustlib/src/rust/library/std");
        fs::create_dir_all(&lib).unwrap();
        fs::write(lib.join("Cargo.toml"), "").unwrap();
        let tc = Toolchain { cargo: dir.join("bin/cargo"), rustc: dir.join("bin/rustc"), ..tc };
        let args = |s: &str| {
            let parsed = parse(s);
            build_std_args(&parsed, &tc, &parsed.targets, false).map(|a| a.join(" "))
        };
        let configured = build_std_args(&parse("build --release"), &tc, &["aarch64-apple-ios-sim".into()], false).unwrap();
        assert!(!configured.iter().any(|a| a.starts_with("--target")));
        assert_eq!(args("build --release").unwrap(), "build --release -Zbuild-std=std,panic_unwind,panic_abort --target=aarch64-apple-darwin");
        assert_eq!(
            args("run --target aarch64-apple-darwin -- --flag x").unwrap(),
            "run --target aarch64-apple-darwin -Zbuild-std=std,panic_unwind,panic_abort -- --flag x"
        );
        assert_eq!(args("build -Zbuild-std=core --target x").unwrap(), "build -Zbuild-std=core --target x");
        let wasm = build_std_args(&parse("build --release"), &tc, &["wasm32-wasip1".into()], false).unwrap();
        assert_eq!(wasm.join(" "), "build --release -Zbuild-std=std,panic_abort");
        // A wasm32 build that unwinds (exception handling) needs it too.
        let unwinds = build_std_args(&parse("build --release"), &tc, &["wasm32-wasip1".into()], true).unwrap();
        assert_eq!(unwinds.join(" "), "build --release -Zbuild-std=std,panic_unwind,panic_abort");
        // No `-Zbuild-std` list fits wasm32 and a native target at once:
        // `panic_unwind` does not build for wasm32, the native one needs it.
        let mixed = build_std_args(&parse("build"), &tc, &["wasm32-unknown-unknown".into(), "aarch64-apple-darwin".into()], false);
        assert!(mixed.unwrap_err().contains("wasm32 and native"));
        let both = build_std_args(&parse("build"), &tc, &["wasm32-unknown-unknown".into(), "wasm32-wasip1".into()], false).unwrap();
        assert_eq!(both.join(" "), "build -Zbuild-std=std,panic_abort");
        assert!(args("test").is_err() && args("install --path .").is_err());
        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn workspace_rlib_shortcut_defers_ancestor_exclusions_to_cargo() {
        let dir = store::test_dir("workspace-excluded-rlib");
        let lib = dir.join("crates/lib");
        fs::create_dir_all(lib.join("src")).unwrap();
        fs::write(lib.join("Cargo.toml"), "[package]\nname = 'lib'\nversion = '0.1.0'\n").unwrap();
        fs::write(lib.join("src/lib.rs"), "").unwrap();
        fs::create_dir_all(dir.join("app/src")).unwrap();
        fs::write(dir.join("app/Cargo.toml"), "[package]\nname = 'app'\nversion = '0.1.0'\n").unwrap();
        fs::write(dir.join("app/src/main.rs"), "fn main() {}").unwrap();

        let manifest = dir.join("Cargo.toml");
        let members = "[workspace]\nresolver = '3'\nmembers = ['app', 'crates/*']\n";
        fs::write(&manifest, format!("{members}exclude = []\n")).unwrap();
        assert_eq!(fast_workspace_rlib_selection(&dir, true, &[]), Some(true));
        fs::write(&manifest, format!("{members}exclude = ['crates']\n")).unwrap();
        assert_eq!(fast_workspace_rlib_selection(&dir, true, &[]), None);
        let tc = Toolchain {
            cargo: env!("CARGO").into(),
            rustc: option_env!("RUSTC").unwrap_or("rustc").into(),
            version: String::new(),
            source: Source::Nightly,
            dir: None,
            direct_rustc: None,
        };
        assert_eq!(workspace_rlib_selection(&tc, &dir, &[], true, &[], RlibRoots::Library), Some(false));
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn fast_workspace_rlib_selection_handles_packages_and_bin_only_workspaces() {
        let dir = store::test_dir("workspace-fast-rlib");
        let lib = dir.join("crates/lib");
        fs::create_dir_all(lib.join("src")).unwrap();
        fs::write(lib.join("Cargo.toml"), "[package]\nname = 'lib'\nversion = '0.1.0'\n").unwrap();
        fs::write(lib.join("src/lib.rs"), "").unwrap();
        let app = dir.join("crates/app");
        fs::create_dir_all(app.join("src")).unwrap();
        fs::write(app.join("Cargo.toml"), "[package]\nname = 'app'\nversion = '0.1.0'\n").unwrap();
        fs::write(app.join("src/main.rs"), "fn main() {}").unwrap();
        fs::write(dir.join("Cargo.toml"), "[workspace]\nresolver = '2'\nmembers = ['crates/*']\n").unwrap();

        // `-p` selects member package names directly without spawning cargo metadata.
        assert_eq!(fast_workspace_rlib_selection(&dir, false, &["app"]), Some(false));
        assert_eq!(fast_workspace_rlib_selection(&dir, false, &["lib"]), Some(true));
        assert_eq!(fast_workspace_rlib_selection(&dir, false, &["app", "lib"]), Some(true));
        assert_eq!(fast_workspace_rlib_selection(&dir, false, &["app", "app"]), Some(false));
        assert_eq!(fast_workspace_rlib_selection(&dir, false, &["lib", "missing"]), None);
        assert_eq!(fast_workspace_rlib_selection(&dir, false, &["lib*"]), None);

        // Single-package invocation inside member directory.
        assert_eq!(fast_workspace_rlib_selection(&app, false, &["app"]), Some(false));
        assert_eq!(fast_workspace_rlib_selection(&lib, false, &["lib"]), Some(true));
        assert_eq!(fast_workspace_rlib_selection(&app, false, &["lib"]), None);

        // Binary-only workspace returns Some(false) cleanly instead of None.
        fs::remove_dir_all(&lib).unwrap();
        assert_eq!(fast_workspace_rlib_selection(&dir, true, &[]), Some(false));
        assert_eq!(fast_workspace_rlib_selection(&dir, false, &[]), Some(false));

        // Unlisted path dependency (implicit workspace member) defers to Cargo.
        let extra = dir.join("extra");
        fs::create_dir_all(extra.join("src")).unwrap();
        fs::write(extra.join("Cargo.toml"), "[package]\nname = 'extra'\nversion = '0.1.0'\n").unwrap();
        fs::write(extra.join("src/lib.rs"), "").unwrap();
        fs::write(
            app.join("Cargo.toml"),
            "[package]\nname = 'app'\nversion = '0.1.0'\n[dependencies]\nextra = { path = '../../extra' }\n",
        )
        .unwrap();
        assert_eq!(fast_workspace_rlib_selection(&dir, true, &[]), None);
        // `-p app` still resolves `app` directly since `app` is the only selected root.
        assert_eq!(fast_workspace_rlib_selection(&dir, false, &["app"]), Some(false));

        // Complex glob defers to Cargo.
        fs::write(dir.join("Cargo.toml"), "[workspace]\nresolver = '2'\nmembers = ['crates/*/sub']\n").unwrap();
        assert_eq!(fast_workspace_rlib_selection(&dir, true, &[]), None);

        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn workspace_root_and_cold_targets() {
        let dir = store::test_dir("workspace-root");
        let root = dir.join("ws");
        fs::create_dir_all(root.join("crates/a/src")).unwrap();
        fs::write(root.join("Cargo.toml"), "[workspace]\nmembers = [\"crates/a\"]\n").unwrap();
        fs::write(root.join("crates/a/Cargo.toml"), "[package]\nname = \"a\"\n").unwrap();
        let real = root.canonicalize().unwrap();
        for start in ["", "crates/a", "crates/a/src"] {
            assert_eq!(workspace_root(&root.join(start)), Some(real.clone()), "{start}");
        }
        let alone = dir.join("alone");
        fs::create_dir_all(&alone).unwrap();
        fs::write(alone.join("Cargo.toml"), "[package]\nname = \"b\"\n").unwrap();
        assert_eq!(workspace_root(&alone), Some(alone.canonicalize().unwrap()));

        let target = root.join("target");
        let triple = ["aarch64-apple-darwin".to_string()];
        let is_cold = |profile: &str, triples: &[String]| {
            profile_dirs(&target, profile, triples).is_some_and(|dirs| dirs_are_cold(&dirs))
        };
        assert!(is_cold("debug", &[]) && is_cold("release", &[]));
        fs::create_dir_all(target.join("debug")).unwrap();
        assert!(!is_cold("debug", &[]) && is_cold("release", &[]));
        fs::write(target.join("debug").join(SEEDED_MARKER), b"").unwrap();
        assert!(is_cold("debug", &[]));
        fs::remove_file(target.join("debug").join(SEEDED_MARKER)).unwrap();
        assert!(is_cold("debug", &triple));
        fs::create_dir_all(target.join("aarch64-apple-darwin/debug")).unwrap();
        assert!(!is_cold("debug", &triple));
        let args = |s: &str| s.split_whitespace().map(str::to_string).collect::<Vec<_>>();
        assert_eq!(target_dir_arg(&args("build --target-dir a")), Some("a".into()));
        assert_eq!(target_dir_arg(&args("run --target-dir=b -- --target-dir c")), Some("b".into()));
        assert_eq!(target_dir_arg(&args("build")), None);
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn cold_targets_follow_the_target_cargo_builds_for() {
        let dir = store::test_dir("cold-target-config");
        let ws = dir.join("ws");
        fs::create_dir_all(ws.join(".cargo")).unwrap();
        fs::write(ws.join("Cargo.toml"), "[workspace]\nmembers = []\n").unwrap();
        fs::write(ws.join(".cargo/config.toml"), "[build]\ntarget = \"aarch64-apple-darwin\"\n").unwrap();
        let target = ws.join("target");
        let parsed = parse(&format!(
            "-Z unstable-options -C {} build --target-dir {}",
            ws.display(),
            target.display()
        ));
        // Cargo writes the cross profile, not only the host one.
        let cross = target.join("aarch64-apple-darwin/debug");
        fs::create_dir_all(&cross).unwrap();
        assert!(!cold_target(&parsed, &ws, &ws));
        fs::write(cross.join(SEEDED_MARKER), b"").unwrap();
        assert!(cold_target(&parsed, &ws, &ws));
        assert_eq!(seeded_markers_to_clear(&parsed, &ws, &ws), vec![cross.join(SEEDED_MARKER)]);
        // Only Cargo can resolve these: leave the decision to it.
        fs::write(ws.join(".cargo/config.toml"), "include = [\"targets.toml\"]\n").unwrap();
        assert_eq!(configured_targets(&parsed), None);
        assert!(!cold_target(&parsed, &ws, &ws));
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn profile_dirs_are_named_like_cargo_names_them() {
        assert_eq!(profile_dir_name("dev"), Some("debug"));
        assert_eq!(profile_dir_name("test"), Some("debug"));
        assert_eq!(profile_dir_name("bench"), Some("release"));
        assert_eq!(profile_dir_name("release"), Some("release"));
        assert_eq!(profile_dir_name("fast-2_x"), Some("fast-2_x"));
        assert_eq!(profile_dir_name("prüfung"), Some("prüfung"));
        // Cargo refuses these names: none of them leaves the target directory.
        for name in ["", ".", "..", "../x", "a/b", "a\\b", "a.b", "/abs"] {
            assert_eq!(profile_dir_name(name), None, "{name:?}");
        }

        let dir = store::test_dir("cold-dir-name");
        let root = dir.join("ws");
        fs::create_dir_all(root.join("crates/a/src")).unwrap();
        fs::write(root.join("crates/a/Cargo.toml"), "[package]\nname = \"a\"\n").unwrap();
        // Cargo refuses `dir-name` in any profile ("not currently allowed"):
        // it moves no directory, out of the target directory least of all.
        fs::write(
            root.join("Cargo.toml"),
            "[workspace]\nmembers = [\"crates/a\"]\n\n[profile.dev]\ndir-name = \"../escape\"\n\n\
             [profile.test]\ndir-name = \"custom-test\"\n",
        )
        .unwrap();
        // An explicit --target-dir keeps the test independent of
        // CARGO_TARGET_DIR in the environment running it.
        let target = root.join("cargo-target");
        let parsed = parse("build --target-dir cargo-target");
        assert_eq!(target_profile_dirs(&parsed, &root, &root), Some(vec![target.join("debug")]));
        let test = parse("test --target-dir cargo-target");
        assert_eq!(target_profile_dirs(&test, &root, &root), Some(vec![target.join("debug")]));
        // The seeded marker is looked for, and cleared, in that directory.
        let marker = target.join("debug").join(SEEDED_MARKER);
        fs::create_dir_all(marker.parent().unwrap()).unwrap();
        fs::write(&marker, b"").unwrap();
        assert!(cold_target(&parsed, &root, &root));
        assert_eq!(seeded_markers_to_clear(&parsed, &root, &root), vec![marker.clone()]);
        fs::remove_file(&marker).unwrap();
        assert!(!cold_target(&parsed, &root, &root));
        // A custom profile writes under its own name; a name Cargo refuses
        // is left to Cargo.
        let fast = parse("build --target-dir cargo-target --profile fast");
        assert_eq!(target_profile_dirs(&fast, &root, &root), Some(vec![target.join("fast")]));
        for name in ["../escape", "a/b", ""] {
            let parsed = parse(&format!("build --target-dir cargo-target --profile={name}"));
            assert_eq!(target_profile_dirs(&parsed, &root, &root), None, "{name:?}");
            assert!(!cold_target(&parsed, &root, &root));
        }
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn panic_strategy_comes_from_the_profile() {
        let manifest = toml_edit::Document::parse("\
            [profile.release]\npanic = 'abort' # no unwinding\nlto = true\n\
            [profile.'ci']\ninherits = 'release'\nlto = false\n\
            [profile.ship]\ninherits = 'release'\n\
            [profile.dev]\npanic = 'unwind'\n\
            [profile.fast]\ninherits = 'dev'\npanic = 'abort'\nlto = 'off'\n").unwrap();
        for (name, panic, lto, release) in [
            ("release", Some("abort"), Some("true"), true),
            ("ci", Some("abort"), Some("false"), true),
            ("ship", Some("abort"), Some("true"), true),
            ("dev", Some("unwind"), None, false),
            ("fast", Some("abort"), Some("off"), false),
            ("bench", Some("abort"), Some("true"), true),
            ("test", Some("unwind"), None, false),
            ("unknown", None, None, false),
        ] {
            let profile = profile_settings(Some(&manifest), name);
            assert_eq!((profile.panic, profile.lto, profile.release), (panic, lto, release), "{name}");
        }
    }

    #[test]
    fn custom_profiles_follow_inheritance_to_the_builtin_root() {
        let mut text = String::from(r#"
            [profile.dev]
            lto = "off"
            [profile.release]
            lto = "thin"
            [profile.from-test]
            inherits = "test"
            [profile.from-bench]
            inherits = "bench"
            [profile.cycle]
            inherits = "cycle"
        "#);
        let mut parent = "from-bench".to_owned();
        for i in 0..10 {
            text.push_str(&format!("[profile.step-{i}]\ninherits = '{parent}'\n"));
            parent = format!("step-{i}");
        }
        let manifest = toml_edit::Document::parse(text).unwrap();
        for (name, release, lto) in [
            ("from-test", false, Some("off")),
            ("from-bench", true, Some("thin")),
            ("step-9", true, Some("thin")),
            ("cycle", false, None),
        ] {
            let profile = profile_settings(Some(&manifest), name);
            assert_eq!((profile.release, profile.lto), (release, lto), "{name}");
        }
    }

    #[test]
    fn profile_settings_parses_eager_package_overrides_and_specs() {
        let manifest = toml_edit::Document::parse(r#"
            [profile.release]
            lto = "thin"
            [profile.release.package.syn]
            opt-level = 3
            [profile.release.package."proc-macro2@1.0.86"]
            opt-level = "s"
            [profile.release.package."quote:1.0.35"]
            opt-level = 2
            [profile.release.package."registry+https://github.com/rust-lang/crates.io-index#serde@1.0"]
            opt-level = 3
            [profile.release.package."path+file:///tmp/ws/my-pkg#0.1.0"]
            opt-level = 1
            [profile.release.package."git+https://github.com/org/git-dep?rev=abc#0.2.0"]
            opt-level = 2
            [profile.release.package.zero_int]
            opt-level = 0
            [profile.release.package.zero_str]
            opt-level = "0"
            [profile.release.package.debug_only]
            debug = true

            [profile.child]
            inherits = "release"
            [profile.child.package.syn]
            opt-level = 0
            [profile.child.package.extra]
            opt-level = "z"

            [profile.all_opt]
            inherits = "release"
            [profile.all_opt.package."*"]
            opt-level = 3

            [profile.all_reset]
            inherits = "all_opt"
            [profile.all_reset.package."*"]
            opt-level = 0
        "#).unwrap();

        let rel = profile_settings(Some(&manifest), "release");
        assert!(!rel.eager_all);
        assert_eq!(rel.eager_crates, ["git-dep", "my-pkg", "proc-macro2", "quote", "serde", "syn"]);

        let child = profile_settings(Some(&manifest), "child");
        assert!(!child.eager_all);
        assert_eq!(child.eager_crates, ["extra", "git-dep", "my-pkg", "proc-macro2", "quote", "serde"]);

        let all_opt = profile_settings(Some(&manifest), "all_opt");
        assert!(all_opt.eager_all);

        let all_reset = profile_settings(Some(&manifest), "all_reset");
        assert!(!all_reset.eager_all);
    }

    #[test]
    fn profile_settings_know_whether_the_profile_is_optimized() {
        let manifest = toml_edit::Document::parse(
            "[profile.release]\npanic = \"abort\"\n[profile.fast]\ninherits = \"dev\"\nopt-level = \"s\"\n[profile.slow]\ninherits = \"fast\"\nopt-level = 0\n[profile.child]\ninherits = \"fast\"\n",
        )
        .unwrap();
        for (name, optimized) in [("release", None), ("dev", None), ("fast", Some(true)), ("slow", Some(false)), ("child", Some(true))] {
            assert_eq!(profile_settings(Some(&manifest), name).optimized, optimized, "{name}");
        }
    }

    #[test]
    fn pgo_tells_the_wrapper_about_host_code() {
        use crate::wrapper::{PGO_GEN_OUT_ENV, PGO_HOST_ENV};
        let env = |counters: Option<&str>, subcommand: &str, has_target: bool, optimized: bool| {
            let pgo = Pgo::new(counters.map(OsStr::new), None).unwrap();
            let mut cmd = Command::new("cargo");
            pgo.set_env(&mut cmd, Some(subcommand), has_target, optimized);
            let var = |name: &str| cmd.get_envs().find(|(k, _)| *k == name).and_then(|(_, v)| v?.to_str().map(str::to_owned));
            (var(PGO_HOST_ENV), var(PGO_GEN_OUT_ENV).is_some())
        };
        let host = |value: &str| Some(value.to_string());
        for off in [None, Some(""), Some(" ")] {
            assert_eq!(env(off, "build", true, true), (None, false));
        }
        assert_eq!(env(Some("/p"), "build", false, true), (host("no-opt"), true));
        assert_eq!(env(Some("/p"), "build", true, true), (host("no-target"), true));
        assert_eq!(env(Some("/p"), "build", false, false), (None, true));
        // Cargo runs the program: it writes its profile.
        for subcommand in ["run", "r", "test", "t", "bench"] {
            assert_eq!(env(Some("/p"), subcommand, false, true), (host("no-opt"), false), "{subcommand}");
        }
    }

    #[test]
    fn deferred_targets_match_backend_support() {
        for yes in [
            "aarch64-apple-darwin",
            "x86_64-apple-darwin",
            "aarch64-apple-ios",
            "x86_64-unknown-linux-gnu",
            "x86_64-unknown-linux-musl",
            "aarch64-unknown-linux-gnu",
            "aarch64-unknown-linux-musl",
            "x86_64-pc-windows-msvc",
            "x86_64-pc-windows-gnu",
            "x86_64-pc-windows-gnullvm",
            "x86_64-uwp-windows-msvc",
        ] {
            assert!(is_deferred_target(yes), "{yes}");
        }
        for no in [
            "x86_64-unknown-linux-gnux32",
            "aarch64_be-unknown-linux-gnu",
            "aarch64-unknown-linux-gnu_ilp32",
            "wasm32-unknown-unknown",
            "wasm32-wasip1",
            "i686-unknown-linux-gnu",
            "aarch64-pc-windows-msvc",
        ] {
            assert!(!is_deferred_target(no), "{no}");
        }
    }

    #[test]
    fn sizes() {
        assert_eq!(parse_size("500M"), Some(500_000_000));
        assert_eq!(parse_size("2g"), Some(2_000_000_000));
        assert_eq!(parse_size("1024"), Some(1024));
        assert_eq!(parse_size("x"), None);
    }

    #[test]
    fn cfg_expressions_are_evaluated() {
        let cfgs: Vec<String> = ["unix", "target_os=\"linux\"", "target_arch=\"x86_64\"", "target_feature=\"sse\"", "target_feature=\"sse2\"", "debug_assertions"].iter().map(|s| s.to_string()).collect();
        for yes in ["unix", " unix ", "target_os = \"linux\"", "target_os=\"linux\"", "target_feature = \"sse2\"", "all()", "all(unix, target_arch = \"x86_64\")", "any(windows, unix)", "not(windows)", "all(unix, not(any(windows, target_os = \"macos\")),)"] {
            assert_eq!(cfg_matches(yes, &cfgs), Some(true), "{yes}");
        }
        for no in ["windows", "target_os = \"macos\"", "target_os", "uni", "any()", "all(unix, windows)", "not(unix)", "target_feature = \"ss\""] {
            assert_eq!(cfg_matches(no, &cfgs), Some(false), "{no}");
        }
        for bad in ["", "unix)", "all(unix", "not(unix, windows)", "some(unix)", "target_os = linux", "unix windows", "all(unix windows)"] {
            assert_eq!(cfg_matches(bad, &cfgs), None, "{bad}");
        }
    }

    #[test]
    fn a_runner_is_the_triples_or_a_matching_cfgs() {
        let cwd = Path::new("where-cargo-runs");
        let words = |list: &[&str]| Some(list.iter().map(|s| s.to_string()).collect::<Vec<_>>());
        let unix = || vec!["unix".to_string(), "target_os=\"linux\"".to_string()];
        let never = || -> Vec<String> { panic!("no cfg is needed") };

        let config = toml_edit::Document::parse(r#"
            target.wasm32-wasip1.runner = "wasmtime  run --dir=."
            target.'cfg(windows)'.runner = "wine"
            target.'cfg(unix)'.linker = "cc"
            target.'cfg(unix)'.runner = ["env", "A=1 2"]
            target.x86_64-unknown-linux-gnu.linker = "cc"
            target.'cfg(not a cfg'.runner = "x"
        "#).unwrap();
        // The triple's own table wins, and rustc is not asked for its cfgs.
        assert_eq!(runner_in(&config, cwd, "wasm32-wasip1", never), words(&["wasmtime", "run", "--dir=."]));
        // A table without a runner leaves it to the cfg ones; an array keeps its words whole.
        assert_eq!(runner_in(&config, cwd, "x86_64-unknown-linux-gnu", unix), words(&["env", "A=1 2"]));
        assert_eq!(runner_in(&config, cwd, "x86_64-pc-windows-msvc", || vec!["windows".to_string()]), words(&["wine"]));
        assert_eq!(runner_in(&config, cwd, "thumbv7em-none-eabi", Vec::new), None);
        // Nothing to run with: no runner at all.
        let none = toml_edit::Document::parse(r#"
            target.'cfg(unix)'.linker = "cc"
            target.aarch64-apple-darwin.runner = ""
            target.'cfg(all())'.runner = []
            target.'cfg(any())'.runner = ["a", 1]
        "#).unwrap();
        assert_eq!(runner_in(&none, cwd, "aarch64-apple-darwin", never), None);
        assert_eq!(runner_in(&toml_edit::Document::new(), cwd, "aarch64-apple-darwin", never), None);
    }

    #[test]
    fn config_env_entries() {
        let parse = |text: &str| match Json::parse(text) {
            Some(Json::Obj(vars)) => vars,
            other => panic!("{other:?}"),
        };
        let vars = parse(r#"{"FORCED":{"force":true,"value":"forced"},"PLAIN":"yes","REL":{"relative":true,"value":"data/x"},"ODD":1,"NOVALUE":{"force":true}}"#);
        let root = Path::new("/work");
        assert_eq!(
            env_entries(&vars, Some(root)),
            [("FORCED".into(), "forced".into(), true), ("PLAIN".into(), "yes".into(), false), ("REL".into(), root.join("data/x").to_string_lossy().into_owned(), false)]
        );
        // Without a known root, a relative value stays as written.
        assert_eq!(env_entries(&vars, None)[2], ("REL".into(), "data/x".into(), false));
    }

    #[test]
    fn relative_runners_use_the_origin_of_the_program() {
        let cwd = std::env::current_dir().unwrap();
        let root = cwd.join("workspace #1");
        let file = root.join(".cargo/config.toml");
        let config = format!(
            "target.file.runner = [\n  'tools/run #1', # {}\n  'arg', # --config cli option\n]\ntarget.cli.runner = './local' # --config cli option\n",
            file.display()
        );
        let doc = toml_edit::Document::parse(config).unwrap();
        assert_eq!(runner_in(&doc, &cwd, "file", Vec::new).unwrap(), [root.join("tools/run #1").to_str().unwrap(), "arg"]);
        assert_eq!(runner_in(&doc, &cwd, "cli", Vec::new).unwrap(), [cwd.join("./local").to_str().unwrap()]);
    }

    #[test]
    fn package_variables_come_from_cargo_metadata() {
        let metadata = serde_json::json!({ "packages": [
            { "manifest_path": "/w/app/Cargo.toml", "authors": ["A <a@x>", "B"], "description": "An app", "homepage": null,
              "repository": "https://example.com/app", "license": "MIT", "license_file": null, "rust_version": "1.80", "readme": "README.md" },
            { "manifest_path": "/w/bare/Cargo.toml", "authors": [] },
        ] });
        let env = package_env_of(&metadata);
        let get = |manifest: &str, k: &str| env[Path::new(manifest)].iter().find(|(n, _)| n == k).map(|(_, v)| v.clone()).unwrap();
        assert_eq!(get("/w/app/Cargo.toml", "CARGO_PKG_AUTHORS"), "A <a@x>:B");
        assert_eq!(get("/w/app/Cargo.toml", "CARGO_PKG_RUST_VERSION"), "1.80");
        assert_eq!(get("/w/app/Cargo.toml", "CARGO_PKG_HOMEPAGE"), "");
        // Unset fields are there, empty, as cargo sets them.
        assert_eq!(get("/w/bare/Cargo.toml", "CARGO_PKG_DESCRIPTION"), "");
        assert_eq!(env[Path::new("/w/bare/Cargo.toml")].len(), 8);
    }

    /// A tool replaced by another of the same length and modification time
    /// (renamed over it, as when a toolchain directory is moved) is asked
    /// again, not answered from the first one's cache.
    #[cfg(unix)]
    #[test]
    fn a_replaced_tool_is_not_answered_from_the_cache() {
        use std::os::unix::fs::PermissionsExt;
        let dir = crate::store::test_dir("tool-version-cache");
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let script = |name: &str, hash: &str| {
            let path = dir.join(name);
            fs::write(&path, format!("#!/bin/sh\nprintf 'rustc 1.0.0 ({hash})\nhost: x\n'\n")).unwrap();
            fs::set_permissions(&path, fs::Permissions::from_mode(0o755)).unwrap();
            path
        };
        let (rustc, other) = (script("rustc", "aaaaaaaaa"), script("other", "bbbbbbbbb"));
        assert!(rustc_version(&rustc).unwrap().contains("aaaaaaaaa"));
        // Same path, length and modification time; another file.
        let time = fs::metadata(&rustc).unwrap().modified().unwrap();
        fs::rename(&other, &rustc).unwrap();
        fs::File::options().write(true).open(&rustc).unwrap().set_modified(time).unwrap();
        assert!(rustc_version(&rustc).unwrap().contains("bbbbbbbbb"));
        let _ = fs::remove_dir_all(dir);
    }

    #[cfg(unix)]
    #[test]
    fn tool_cache_isolates_proxies_shims_and_direct_binaries() {
        use std::os::unix::fs::{PermissionsExt, symlink};
        let dir = crate::store::test_dir("tool-cache-isolation");
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();

        // 1. Rustup proxy forms: symlink, hardlink, and byte-identical copy.
        let cargo_bin = dir.join("cargo-home/bin");
        fs::create_dir_all(&cargo_bin).unwrap();
        let fake_rustup = cargo_bin.join("rustup");
        fs::write(&fake_rustup, b"\x7fELFfake-rustup-binary-payload").unwrap();
        fs::set_permissions(&fake_rustup, fs::Permissions::from_mode(0o755)).unwrap();

        let sym_rustc = cargo_bin.join("rustc-sym");
        symlink(&fake_rustup, &sym_rustc).unwrap();
        assert!(is_rustup_proxy(&sym_rustc));
        assert!(tool_cache(&sym_rustc, "rustc").is_none());

        let hard_rustc = cargo_bin.join("rustc-hard");
        fs::hard_link(&fake_rustup, &hard_rustc).unwrap();
        assert!(is_rustup_proxy(&hard_rustc));
        assert!(tool_cache(&hard_rustc, "rustc").is_none());

        let copy_rustc = cargo_bin.join("rustc-copy");
        fs::copy(&fake_rustup, &copy_rustc).unwrap();
        assert!(is_rustup_proxy(&copy_rustc));
        assert!(tool_cache(&copy_rustc, "rustc").is_none());

        // 2. Version-manager shim directory (even with native binary bytes).
        let shim_dir = dir.join("mise/shims");
        fs::create_dir_all(&shim_dir).unwrap();
        let mise_shim = shim_dir.join("rustc");
        fs::write(&mise_shim, b"\x7fELFfake-mise-native-shim").unwrap();
        assert!(is_known_shim_path(&mise_shim));
        assert!(tool_cache(&mise_shim, "rustc").is_none());

        // 3. Direct native toolchain binary with sysroot driver IS cached,
        //    invalidates on driver hash change or replacement, and never
        //    collides with legacy v2 cache filenames.
        let tc_root = dir.join(format!("rustup/toolchains/1.100.1-{HOST_TARGET}"));
        let tc_bin = tc_root.join("bin");
        let tc_lib = tc_root.join("lib");
        fs::create_dir_all(&tc_bin).unwrap();
        fs::create_dir_all(&tc_lib).unwrap();
        let direct_rustc = tc_bin.join("rustc");
        fs::write(&direct_rustc, b"\x7fELFreal-rustc-binary-v1").unwrap();
        let driver1 = tc_lib.join("librustc_driver-1111111111111111.dylib");
        fs::write(&driver1, b"").unwrap();
        let cache1 = tool_cache(&direct_rustc, "rustc").expect("direct toolchain binary should be cached");

        let legacy_v2_cache = {
            let md = fs::metadata(&direct_rustc).unwrap();
            let mut h = Hasher::derive_key("forge store v2 tool version");
            h.field(direct_rustc.as_os_str().as_encoded_bytes());
            h.field(format!("{} {:?} {:?}", md.len(), md.modified().ok(), md.permissions()));
            use std::os::unix::fs::MetadataExt;
            h.field(format!("{} {} {}.{}", md.dev(), md.ino(), md.ctime(), md.ctime_nsec()));
            store::forge_home().join("cache").join(format!("rustc-{}", &h.hex()[..24]))
        };
        assert_ne!(cache1, legacy_v2_cache, "v3 tool cache key must ignore stale v2 entries");

        // Changing the sysroot driver hash changes the cache key even if the
        // binary itself is untouched.
        fs::remove_file(&driver1).unwrap();
        fs::write(tc_lib.join("librustc_driver-2222222222222222.dylib"), b"").unwrap();
        let cache2 = tool_cache(&direct_rustc, "rustc").unwrap();
        assert_ne!(cache1, cache2);

        // Replacing the binary while preserving length and mtime changes the
        // cache key via inode/ctime.
        let time = fs::metadata(&direct_rustc).unwrap().modified().unwrap();
        let replacement = tc_bin.join("rustc.new");
        fs::write(&replacement, b"\x7fELFreal-rustc-binary-v2").unwrap();
        fs::rename(&replacement, &direct_rustc).unwrap();
        fs::File::options().write(true).open(&direct_rustc).unwrap().set_modified(time).unwrap();
        let cache3 = tool_cache(&direct_rustc, "rustc").unwrap();
        assert_ne!(cache2, cache3);

        // 4. Constant-inode shim script reading rust-toolchain.toml in `dir`.
        let shim_script = dir.join("wrapper-rustc");
        fs::write(
            &shim_script,
            "#!/bin/sh\nch=$(cat rust-toolchain 2>/dev/null || echo default)\nprintf 'rustc %s\\nhost: x\\n' \"$ch\"\n",
        )
        .unwrap();
        fs::set_permissions(&shim_script, fs::Permissions::from_mode(0o755)).unwrap();
        let wt_a = dir.join("wt-a");
        let wt_b = dir.join("wt-b");
        fs::create_dir_all(&wt_a).unwrap();
        fs::create_dir_all(&wt_b).unwrap();
        fs::write(wt_a.join("rust-toolchain"), "1.99.1\n").unwrap();
        fs::write(wt_b.join("rust-toolchain"), "1.100.1\n").unwrap();
        let v_a = rustc_version_in(&shim_script, Some(&wt_a)).unwrap();
        let v_b = rustc_version_in(&shim_script, Some(&wt_b)).unwrap();
        assert!(v_a.contains("1.99.1"), "{v_a}");
        assert!(v_b.contains("1.100.1"), "{v_b}");
        fs::write(wt_a.join("rust-toolchain"), "1.100.1\n").unwrap();
        let v_a_bumped = rustc_version_in(&shim_script, Some(&wt_a)).unwrap();
        assert!(v_a_bumped.contains("1.100.1"), "{v_a_bumped}");

        // 5. threads_probe_cache and compute_rustc_id diverge cleanly across
        //    toolchain versions at the same shim path, and shims use the v3
        //    rustc_id domain isolated from legacy v2 entries.
        assert_ne!(
            threads_probe_cache(&shim_script, &v_a).unwrap(),
            threads_probe_cache(&shim_script, &v_b).unwrap()
        );
        let tc_a = Toolchain { cargo: PathBuf::new(), rustc: shim_script.clone(), version: v_a.clone(), source: Source::ForgeCargo, dir: None, direct_rustc: None };
        let tc_b = Toolchain { cargo: PathBuf::new(), rustc: shim_script.clone(), version: v_b.clone(), source: Source::ForgeCargo, dir: None, direct_rustc: None };
        assert_ne!(compute_rustc_id(&tc_a), compute_rustc_id(&tc_b));
        let mut legacy_id = Hasher::derive_key("forge store v2 rustc id");
        legacy_id.field(&tc_a.version);
        legacy_id.field(tc_a.rustc.as_os_str().as_encoded_bytes());
        assert_ne!(compute_rustc_id(&tc_a), legacy_id.hex());

        let tc_direct = Toolchain { cargo: PathBuf::new(), rustc: direct_rustc.clone(), version: v_b, source: Source::Project, dir: None, direct_rustc: None };
        let mut direct_v2 = Hasher::derive_key("forge store v2 rustc id");
        direct_v2.field(&tc_direct.version);
        direct_v2.field(tc_direct.rustc.as_os_str().as_encoded_bytes());
        assert_eq!(compute_rustc_id(&tc_direct), direct_v2.hex());

        // 6. unwrap_rustup_proxy resolves a rustup proxy via `rustup which`
        //    inside `dir`, and falls back to the proxy when `which` fails.
        let fake_proxy_dir = dir.join("fake-rustup-bin");
        fs::create_dir_all(&fake_proxy_dir).unwrap();
        let fake_rustup_cmd = fake_proxy_dir.join("rustup");
        let tc_bin_a = dir.join(format!("rustup/toolchains/1.99.1-{HOST_TARGET}/bin"));
        fs::create_dir_all(&tc_bin_a).unwrap();
        let real_a = tc_bin_a.join("rustc");
        fs::write(&real_a, b"\x7fELFreal-rustc-199").unwrap();
        fs::write(
            &fake_rustup_cmd,
            format!(
                "#!/bin/sh\nif [ \"$1\" = which ] && [ \"$2\" = rustc ]; then\n  ch=$(cat rust-toolchain 2>/dev/null || echo none)\n  case \"$ch\" in\n    1.99.1) printf '%s\\n' {a:?}; exit 0 ;;\n    1.100.1) printf '%s\\n' {b:?}; exit 0 ;;\n  esac\nfi\nexit 1\n",
                a = real_a,
                b = direct_rustc,
            ),
        )
        .unwrap();
        fs::set_permissions(&fake_rustup_cmd, fs::Permissions::from_mode(0o755)).unwrap();
        let proxy_rustc = fake_proxy_dir.join("rustc");
        symlink(&fake_rustup_cmd, &proxy_rustc).unwrap();
        assert!(is_rustup_proxy(&proxy_rustc));
        assert_eq!(unwrap_rustup_proxy(proxy_rustc.clone(), "rustc", Some(&wt_a)), direct_rustc);
        fs::write(wt_a.join("rust-toolchain"), "1.99.1\n").unwrap();
        assert_eq!(unwrap_rustup_proxy(proxy_rustc.clone(), "rustc", Some(&wt_a)), real_a);
        assert_eq!(unwrap_rustup_proxy(proxy_rustc.clone(), "rustc", Some(&dir)), proxy_rustc);

        // 7. unwrap_shim_rustc / unwrap_shim_cargo unwrap known shims and
        //    cwd-dependent wrappers to direct toolchain binaries when `-vV`
        //    matches, while preserving custom wrappers and mocked `-vV` shims.
        let real_rustc = option_env!("RUSTC")
            .map(PathBuf::from)
            .filter(|p| p.is_file())
            .or_else(|| resolve_tool(OsStr::new("rustc")))
            .expect("host rustc");
        let real_sysroot = rustc_sysroot_in(&real_rustc, None).expect("host sysroot");
        let real_direct_rustc = tool_in(&real_sysroot, "rustc");
        let real_direct_cargo = tool_in(&real_sysroot, "cargo");
        if direct_toolchain_binary(&real_direct_rustc).is_some() {
            let mise_dir = dir.join("unwrap-test/shims");
            fs::create_dir_all(&mise_dir).unwrap();
            let mise_rustc = mise_dir.join("rustc");
            fs::write(
                &mise_rustc,
                format!("#!/bin/sh\nexec {real:?} \"$@\"\n", real = real_direct_rustc),
            )
            .unwrap();
            fs::set_permissions(&mise_rustc, fs::Permissions::from_mode(0o755)).unwrap();
            assert_eq!(unwrap_shim_rustc(mise_rustc.clone(), Some(&wt_b)), real_direct_rustc);

            if direct_toolchain_binary(&real_direct_cargo).is_some() {
                let mise_cargo = mise_dir.join("cargo");
                fs::write(
                    &mise_cargo,
                    format!("#!/bin/sh\nexec {real:?} \"$@\"\n", real = real_direct_cargo),
                )
                .unwrap();
                fs::set_permissions(&mise_cargo, fs::Permissions::from_mode(0o755)).unwrap();
                assert_eq!(
                    unwrap_shim_cargo(mise_cargo, &real_direct_rustc, Some(&wt_b), false),
                    real_direct_cargo
                );
            }

            // A shim whose `-vV` does not match the sysroot's direct binary is NOT unwrapped.
            let mocked_shim = mise_dir.join("rustc-mocked");
            fs::write(
                &mocked_shim,
                format!(
                    "#!/bin/sh\nif [ \"$1\" = \"-vV\" ]; then printf 'rustc 1.99.1\\nhost: x\\n'; exit 0; fi\nexec {real:?} \"$@\"\n",
                    real = real_direct_rustc
                ),
            )
            .unwrap();
            fs::set_permissions(&mocked_shim, fs::Permissions::from_mode(0o755)).unwrap();
            assert_eq!(unwrap_shim_rustc(mocked_shim.clone(), Some(&wt_b)), mocked_shim);

            // A non-shim, cwd-independent wrapper script (like a logging or Nix wrapper) is preserved.
            let custom_dir = dir.join("custom-bin");
            fs::create_dir_all(&custom_dir).unwrap();
            let static_wrapper = custom_dir.join("rustc-static");
            fs::write(
                &static_wrapper,
                format!("#!/bin/sh\nexec {real:?} \"$@\"\n", real = real_direct_rustc),
            )
            .unwrap();
            fs::set_permissions(&static_wrapper, fs::Permissions::from_mode(0o755)).unwrap();
            assert_eq!(unwrap_shim_rustc(static_wrapper.clone(), Some(&wt_b)), static_wrapper);

            // A non-shim script that resolves a different sysroot depending on `cwd` IS unwrapped.
            let cwd_wrapper = custom_dir.join("rustc-cwd");
            fs::write(
                &cwd_wrapper,
                format!(
                    "#!/bin/sh\nif [ -f \"$PWD/rust-toolchain\" ]; then exec {real:?} \"$@\"; fi\nprintf '%s\\n' {other:?}\n",
                    real = real_direct_rustc,
                    other = dir.join("other-sysroot"),
                ),
            )
            .unwrap();
            fs::set_permissions(&cwd_wrapper, fs::Permissions::from_mode(0o755)).unwrap();
            assert_eq!(unwrap_shim_rustc(cwd_wrapper, Some(&wt_b)), real_direct_rustc);
        }

        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn cargo_config_mentions_from_follows_the_directory() {
        let dir = store::test_dir("config-mentions-from");
        let caller = dir.join("caller");
        let target = dir.join("other");
        fs::create_dir_all(&caller).unwrap();
        fs::create_dir_all(target.join(".cargo")).unwrap();
        fs::write(target.join(".cargo/config.toml"), "[build]\nrustdocflags = [\"--cfg\", \"docsrs\"]\n").unwrap();
        assert!(!cargo_config_mentions_from(&caller, &["rustdocflags"]));
        assert!(cargo_config_mentions_from(&target, &["rustdocflags"]));
        let parsed = parse("-Z unstable-options -C other build");
        assert_eq!(invocation_dir(&parsed), std::env::current_dir().unwrap().join("other"));
        let nested = caller.join("nested");
        fs::create_dir_all(&nested).unwrap();
        let up = format!("{}/nested/..", caller.display());
        assert_eq!(
            invocation_dir(&parse(&format!("-Z unstable-options -C {up} build"))),
            fs::canonicalize(&caller).unwrap()
        );
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn memory_note_says_once_why_rustc_waited_and_how_to_turn_it_off() {
        assert!(memory_notes("").is_empty());
        let invalid = "hit\tfoo\t1024\t10\tcloned\nmemwait\tbad\tx\t1\tlow\nmemwait\tshort\t1\t2\n";
        assert!(memory_notes(invalid).is_empty());
        let log = "memwait\ta\t3221225472\t1500\tlow\nmiss\tb\t0\t5\tstored\nmemwait\tc\t2147483648\t2500\tlow\n";
        assert_eq!(
            memory_notes(log),
            [
                "forge: note: memory ran low (2.0 GiB available), so fewer rustc ran at once: 2 waited 4.0 s for it in all. FORGE_SCHEDULER_MEM=0 turns the memory limit off"
            ]
        );
        // `FORGE_MAX_MEMORY=8G` reads back as 8 GiB.
        let budget = "memwait\td\t8589934592\t1300\tbudget\n";
        assert_eq!(
            memory_notes(budget),
            [
                "forge: note: 1 rustc waited 1.3 s in all to fit the scheduler's memory budget (8.0 GiB). FORGE_MAX_MEMORY sets it, FORGE_SCHEDULER_MEM=0 turns the limit off"
            ]
        );
        // Both: the note names both limits.
        let log = format!("{log}{budget}");
        assert_eq!(
            memory_notes(&log),
            [
                "forge: note: memory ran low (2.0 GiB available) and the scheduler's memory budget (8.0 GiB) was full, so fewer rustc ran at once: 3 waited 5.3 s in all. FORGE_MAX_MEMORY sets the budget, FORGE_SCHEDULER_MEM=0 turns the memory limit off"
            ]
        );
        // The store's summary does not count them.
        assert!(summarize(&log).is_some_and(|s| s.contains("1 compiled")), "{:?}", summarize(&log));
    }

    #[test]
    fn heavy_waits_are_totaled_by_limit_and_excluded_from_memory_pressure() {
        let heavy =
            "memwait\ta\t5\t1100\theavy\nmemwait\tb\t1\t1000\theavy\nmemwait\tc\t5\t2300\theavy\n";
        let notes = memory_notes(heavy);
        assert_eq!(
            notes,
            [
                "forge: note: 1 rustc waited 1.0 s in all because the scheduler limited heavy crates to 1 at a time. FORGE_SCHEDULER_MEM=0 turns the memory limit off",
                "forge: note: 2 rustc waited 3.4 s in all because the scheduler limited heavy crates to 5 at a time. FORGE_SCHEDULER_MEM=0 turns the memory limit off",
            ]
        );
        let budget = "memwait\td\t8589934592\t1300\tbudget\n";
        let low = "memwait\te\t2147483648\t2500\tlow\n";
        for pressure in [budget.to_owned(), format!("{low}{budget}")] {
            let mixed = memory_notes(&format!("{heavy}{pressure}"));
            assert_eq!(mixed[..1], memory_notes(&pressure));
            assert_eq!(mixed[1..], notes);
        }
        assert!(
            memory_notes("memwait\tf\t0\t1000\theavy\nmemwait\tg\t1\t1000\tunknown\n").is_empty()
        );
    }

    #[test]
    fn build_summary_is_silent_for_quiet_and_run() {
        assert!(show_build_summary(&parse("build")));
        for command in ["build --quiet", "-q build", "run", "r"] {
            assert!(!show_build_summary(&parse(command)), "{command}");
        }
    }

    #[test]
    fn exdev_note_parses_session_log_once_and_does_not_affect_summary() {
        assert_eq!(exdev_note(""), None);
        assert_eq!(exdev_note("hit\tfoo\t1024\t10\tcloned\n"), None);
        assert_eq!(exdev_note("exdev\t\n"), None);

        let log = "miss\ta\t0\t5\tstored\nexdev\t/mnt/ssd/forge-store\nexdev\t/mnt/ssd/forge-store\nhit\tb\t2048\t20\tcopy\n";
        let note = exdev_note(log).expect("expected exdev note");
        assert_eq!(
            note,
            "forge: note: store (/mnt/ssd/forge-store) and target are on different filesystems; reflinks disabled — move store with 'forge store config set --project <path>'"
        );
        let summary = summarize(log).expect("expected summary");
        assert!(summary.contains("1 unit from the store"), "{summary}");
        assert!(summary.contains("1 compiled (1 added to the store)"), "{summary}");
    }

    #[test]
    fn a_single_reused_native_object_is_singular() {
        let log = "hit\tfoo\t1024\t10\tclone\ncc-hit\tx.c\t0\t0\t\n";
        let summary = summarize(log).expect("expected summary");
        assert!(summary.contains("C/C++: 1 object reused, 0 compiled"), "{summary}");
        let log = "hit\tfoo\t1024\t10\tclone\ncc-hit\tx.c\t0\t0\t\ncc-hit\ty.c\t0\t0\t\ncc-miss\tz.c\t0\t0\t\n";
        let summary = summarize(log).expect("expected summary");
        assert!(summary.contains("C/C++: 2 objects reused, 1 compiled"), "{summary}");
    }

    #[test]
    fn detects_replaced_rustc_wrapper_from_env_and_cargo_config() {
        let dir = store::test_dir("rustc-wrapper-config");
        let parent = dir.join("parent");
        let child = parent.join("child");
        let cargo_home = dir.join("cargo-home");
        fs::create_dir_all(parent.join(".cargo")).unwrap();
        fs::create_dir_all(child.join(".cargo")).unwrap();
        fs::create_dir_all(&cargo_home).unwrap();
        let dirs = || vec![child.join(".cargo"), parent.join(".cargo"), cargo_home.clone()];

        // Nothing configured.
        assert_eq!(read_rustc_wrapper(dirs(), None, None), Ok(None));

        // CARGO_HOME config.toml.
        fs::write(cargo_home.join("config.toml"), "[build]\nrustc-wrapper = \"sccache\"\n").unwrap();
        let from_home = read_rustc_wrapper(dirs(), None, None).unwrap().unwrap();
        assert_eq!(from_home, ReplacedWrapper { source: "build.rustc-wrapper", value: "sccache".into() });
        let store_path = Path::new("/custom/forge-store");
        let native_path = Path::new("/custom/forge-home/native-cache");
        assert_eq!(
            wrapper_override_note(&from_home, false, store_path, Some(native_path)),
            "replacing build.rustc-wrapper=sccache for this build (first build populates /custom/forge-store and /custom/forge-home/native-cache)"
        );
        assert_eq!(
            wrapper_override_note(&from_home, false, store_path, None),
            "replacing build.rustc-wrapper=sccache for this build (first build populates /custom/forge-store)"
        );
        assert_eq!(
            wrapper_override_note(&from_home, true, store_path, Some(native_path)),
            "replacing build.rustc-wrapper=sccache for this build"
        );

        // Parent .cargo/config.toml overrides CARGO_HOME.
        fs::write(parent.join(".cargo/config.toml"), "[build]\nrustc-wrapper = \"/usr/local/bin/sccache\"\n").unwrap();
        assert_eq!(
            read_rustc_wrapper(dirs(), None, None),
            Ok(Some(ReplacedWrapper { source: "build.rustc-wrapper", value: "/usr/local/bin/sccache".into() }))
        );

        // Child empty string disables inherited build.rustc-wrapper.
        fs::write(child.join(".cargo/config.toml"), "[build]\nrustc-wrapper = \"\"\n").unwrap();
        assert_eq!(read_rustc_wrapper(dirs(), None, None), Ok(None));
        fs::remove_file(child.join(".cargo/config.toml")).unwrap();

        // CARGO_BUILD_RUSTC_WRAPPER overrides config files; empty disables.
        assert_eq!(
            read_rustc_wrapper(dirs(), None, Some(OsStr::new("sccache"))),
            Ok(Some(ReplacedWrapper { source: "CARGO_BUILD_RUSTC_WRAPPER", value: "sccache".into() }))
        );
        assert_eq!(read_rustc_wrapper(dirs(), None, Some(OsStr::new(""))), Ok(None));

        // RUSTC_WRAPPER beats everything; empty disables.
        assert_eq!(
            read_rustc_wrapper(dirs(), Some(OsStr::new("env-wrap")), Some(OsStr::new("sccache"))),
            Ok(Some(ReplacedWrapper { source: "RUSTC_WRAPPER", value: "env-wrap".into() }))
        );
        assert_eq!(read_rustc_wrapper(dirs(), Some(OsStr::new("")), Some(OsStr::new("sccache"))), Ok(None));

        // `include` defers to cargo config resolution.
        fs::write(child.join(".cargo/config.toml"), "include = [\"other.toml\"]\n").unwrap();
        assert_eq!(read_rustc_wrapper(dirs(), None, None), Err(()));

        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn eager_note_path_hashes_given_dir_not_process_cwd() {
        let mut cmd = Command::new("cargo");
        cmd.env("__FORGE_BACKEND_ID", "backend-1");
        let store = Path::new("/tmp/store");
        let cwd = std::env::current_dir().unwrap();
        let other = cwd.join("other-project");
        assert_ne!(eager_note_path(&cmd, store, &other), eager_note_path(&cmd, store, &cwd));
        assert_eq!(eager_note_path(&cmd, store, &other), eager_note_path(&cmd, store, &other));
    }

    #[test]
    fn fresh_profile_detection_fails_closed_on_existing_artifacts_and_covers_host_and_target() {
        let dir = store::test_dir("fresh-profile");
        let target = dir.join("target");
        let release = target.join("release");

        // Absent profile directory is fresh.
        assert!(profile_dir_is_fresh(&release));

        // Empty profile directory (or empty `.fingerprint`/`deps`/`build`) is fresh.
        fs::create_dir_all(release.join(".fingerprint")).unwrap();
        fs::create_dir_all(release.join("deps")).unwrap();
        fs::create_dir_all(release.join("build")).unwrap();
        assert!(profile_dir_is_fresh(&release));

        // Any entry in `.fingerprint/`, `deps/`, or `build/` marks it non-fresh.
        for sub in [".fingerprint", "deps", "build"] {
            let marker = release.join(sub).join("entry");
            fs::write(&marker, b"x").unwrap();
            assert!(!profile_dir_is_fresh(&release), "expected non-fresh with {sub}/entry");
            fs::remove_file(&marker).unwrap();
            assert!(profile_dir_is_fresh(&release));
        }

        // Non-directory profile path fails closed.
        let file_prof = target.join("not-a-dir");
        fs::write(&file_prof, b"x").unwrap();
        assert!(!profile_dir_is_fresh(&file_prof));

        // Symlinked profile directory or subdirectory fails closed on Unix.
        #[cfg(unix)]
        {
            let link_prof = target.join("link-release");
            std::os::unix::fs::symlink(&release, &link_prof).unwrap();
            assert!(!profile_dir_is_fresh(&link_prof));
        }

        // `all_profile_dirs` always includes the host profile dir even when `--target` is set.
        assert_eq!(
            all_profile_dirs(&target, "release", &[], "aarch64-apple-darwin").unwrap(),
            vec![target.join("release")]
        );
        assert_eq!(
            all_profile_dirs(&target, "release", &["x86_64-unknown-linux-gnu".to_string()], "aarch64-apple-darwin").unwrap(),
            vec![
                target.join("release"),
                target.join("x86_64-unknown-linux-gnu/release"),
            ]
        );
        assert_eq!(
            all_profile_dirs(&target, "custom", &["/specs/my-target.json".to_string()], "aarch64-apple-darwin").unwrap(),
            vec![
                target.join("custom"),
                target.join("my-target/custom"),
            ]
        );
        // `"host-tuple"` resolves to the host triple and fails closed when unavailable.
        assert_eq!(
            all_profile_dirs(&target, "release", &["host-tuple".to_string()], "aarch64-apple-darwin").unwrap(),
            vec![
                target.join("release"),
                target.join("aarch64-apple-darwin/release"),
            ]
        );
        assert_eq!(
            all_profile_dirs(&target, "release", &["host-tuple".to_string()], ""),
            None
        );

        // `read_targets` surfaces `"host-tuple"` from both `CARGO_BUILD_TARGET`
        // and `.cargo/config.toml` so `all_profile_dirs` resolves/fails closed on all paths.
        assert_eq!(
            read_targets(std::iter::empty(), Some(OsStr::new("host-tuple"))).unwrap(),
            Some(vec!["host-tuple".to_string()])
        );
        let cfg_dir = dir.join("host-tuple-cfg/.cargo");
        fs::create_dir_all(&cfg_dir).unwrap();
        fs::write(cfg_dir.join("config.toml"), "[build]\ntarget = \"host-tuple\"\n").unwrap();
        assert_eq!(
            read_targets(std::iter::once(cfg_dir), None).unwrap(),
            Some(vec!["host-tuple".to_string()])
        );

        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn expand_alias_preserves_trailing_args_after_double_dash() {
        let argv = |items: &[&str]| items.iter().map(|s| (*s).to_string()).collect::<Vec<_>>();
        let aliases: HashMap<&str, Vec<&str>> = HashMap::from([
            ("xt", vec!["run", "-q", "--"]),
            ("xt2", vec!["xt", "--llvm", "bar"]),
            ("rr", vec!["run", "--release"]),
            ("rq", vec!["rr", "-q"]),
            ("br", vec!["build", "--release"]),
        ]);
        let expand = |items: &[&str]| {
            expand_alias_with(&argv(items), |name| {
                aliases.get(name).map(|words| argv(words))
            })
        };

        // Flags after an alias ending in `--` belong to the target program, not Forge.
        let parsed = expand(&["xt", "--llvm", "--unwind", "--no-store", "--power", "eco", "foo"]).unwrap();
        assert_eq!(parsed.subcommand.as_deref(), Some("run"));
        assert!(parsed.quiet);
        assert!(!parsed.llvm);
        assert!(!parsed.unwind);
        assert!(!parsed.no_store);
        assert_eq!(parsed.power, None);
        assert_eq!(parsed.cargo, argv(&["run", "-q", "--", "--llvm", "--unwind", "--no-store", "--power", "eco", "foo"]));

        // Forge flags before the alias still apply, while identical flags after it stay past `--`.
        let parsed = expand(&["--llvm", "--power", "eco", "xt", "--llvm", "foo"]).unwrap();
        assert!(parsed.llvm);
        assert_eq!(parsed.power.as_deref(), Some("eco"));
        assert_eq!(parsed.cargo, argv(&["run", "-q", "--", "--llvm", "foo"]));

        // Toolchain and global cargo options before the alias are preserved verbatim.
        let parsed = expand(&[
            "+nightly", "-C", "sub", "--config", "alias.xt=\"run -q --\"", "--color", "always", "xt", "--llvm", "foo",
        ])
        .unwrap();
        assert_eq!(parsed.toolchain.as_deref(), Some("nightly"));
        assert_eq!(parsed.config_args.directory.as_deref(), Some(Path::new("sub")));
        assert_eq!(parsed.config_args.overrides, vec!["alias.xt=\"run -q --\""]);
        assert!(!parsed.llvm);
        assert_eq!(
            parsed.cargo,
            argv(&["-C", "sub", "--config", "alias.xt=\"run -q --\"", "--color", "always", "run", "-q", "--", "--llvm", "foo"])
        );

        // Chained alias passing `--llvm` into an `--`-terminated alias keeps it past `--`.
        let parsed = expand(&["xt2", "baz"]).unwrap();
        assert!(!parsed.llvm);
        assert_eq!(parsed.cargo, argv(&["run", "-q", "--", "--llvm", "bar", "baz"]));

        // Regular string/list aliases and alias-of-alias parse flags inside and around the alias.
        let parsed = expand(&["br"]).unwrap();
        assert_eq!(parsed.subcommand.as_deref(), Some("build"));
        assert_eq!(parsed.profile, "release");
        let parsed = expand(&["--llvm", "rq", "--offline"]).unwrap();
        assert_eq!(parsed.subcommand.as_deref(), Some("run"));
        assert_eq!(parsed.profile, "release");
        assert!(parsed.quiet);
        assert!(parsed.llvm);
        assert!(parsed.offline);
    }

    #[test]
    fn expand_alias_stops_on_cycles_and_rejects_empty_aliases() {
        let argv = |items: &[&str]| items.iter().map(|s| (*s).to_string()).collect::<Vec<_>>();

        // 2-cycle stops after querying each alias once.
        let mut calls = 0;
        let out = expand_alias_with(&argv(&["aa"]), |name| {
            calls += 1;
            match name {
                "aa" => Some(argv(&["bb"])),
                "bb" => Some(argv(&["aa"])),
                _ => None,
            }
        });
        assert!(out.is_none());
        assert_eq!(calls, 2);

        // Self-cycle stops after a single lookup.
        let mut calls = 0;
        let out = expand_alias_with(&argv(&["looped"]), |name| {
            calls += 1;
            (name == "looped").then(|| argv(&["looped"]))
        });
        assert!(out.is_none());
        assert_eq!(calls, 1);

        // Empty alias must not promote the next user argument into a build command.
        for next in ["run", "build"] {
            let mut calls = 0;
            let out = expand_alias_with(&argv(&["empty", next]), |name| {
                calls += 1;
                (name == "empty").then(Vec::new)
            });
            assert!(out.is_none(), "empty {next}");
            assert_eq!(calls, 1, "empty {next}");
        }
    }

    #[test]
    fn direct_external_subcommand_parses_third_party_invocations() {
        let argv = |items: &[&str]| items.iter().map(|s| (*s).to_string()).collect::<Vec<_>>();

        let a = argv(&["customprep", "run", "--check", "--llvm", "--", "--all-targets"]);
        assert_eq!(
            direct_external_subcommand(&a, &[]),
            Some(DirectExternal {
                subcommand: "customprep",
                toolchain: None,
                args: &a[0..],
                no_llvm_fallback: false,
                host_macros: None,
                explain_misses: false,
                globals: vec![],
                alias_globals: vec![],
                directory: None,
            })
        );

        let b = argv(&["+nightly-2026-11-13", "nextest", "run", "--no-capture"]);
        assert_eq!(
            direct_external_subcommand(&b, &[]),
            Some(DirectExternal {
                subcommand: "nextest",
                toolchain: Some("nightly-2026-11-13"),
                args: &b[1..],
                no_llvm_fallback: false,
                host_macros: None,
                explain_misses: false,
                globals: vec![],
                alias_globals: vec![],
                directory: None,
            })
        );

        let c = argv(&["-q", "expand", "--lib"]);
        assert_eq!(
            direct_external_subcommand(&c, &[]),
            Some(DirectExternal {
                subcommand: "expand",
                toolchain: None,
                args: &c[1..],
                no_llvm_fallback: false,
                host_macros: None,
                explain_misses: false,
                globals: vec!["-q"],
                alias_globals: vec![],
                directory: None,
            })
        );

        let d = argv(&["--no-llvm-fallback", "--no-host-macros", "--explain-misses", "ndk", "-t", "arm64-v8a", "build"]);
        assert_eq!(
            direct_external_subcommand(&d, &[]),
            Some(DirectExternal {
                subcommand: "ndk",
                toolchain: None,
                args: &d[3..],
                no_llvm_fallback: true,
                host_macros: Some(false),
                explain_misses: true,
                globals: vec![],
                alias_globals: vec![],
                directory: None,
            })
        );

        // Cargo built-ins (both compiling and plain) are never treated as third-party subcommands.
        for builtin in ["build", "check", "test", "clippy", "clean", "metadata", "tree", "add", "rm", "remove", "help"] {
            assert_eq!(direct_external_subcommand(&argv(&[builtin]), &[]), None, "{builtin}");
        }
        // Cargo's global options are kept for Cargo to check; `-C` also moves the subcommand.
        for (prefixed, globals, directory) in [
            (
                &["--offline", "nextest", "run"][..],
                &["--offline"][..],
                None,
            ),
            (
                &["--locked", "-vv", "nextest", "run"],
                &["--locked", "-vv"],
                None,
            ),
            (
                &["--config", "foo=1", "nextest", "run"],
                &["--config", "foo=1"],
                None,
            ),
            (
                &["--config=foo=1", "--color", "never", "nextest", "run"],
                &["--config=foo=1", "--color", "never"],
                None,
            ),
            (
                &["-Zunstable-options", "-C", "sub", "nextest", "run"],
                &["-Zunstable-options", "-C", "sub"],
                Some("sub"),
            ),
            (
                &["-Z", "unstable-options", "-Csub", "nextest", "run"],
                &["-Z", "unstable-options", "-Csub"],
                Some("sub"),
            ),
            (
                &["--no-llvm-fallback", "--frozen", "nextest", "run"],
                &["--frozen"],
                None,
            ),
        ] {
            let args = argv(prefixed);
            let ext = direct_external_subcommand(&args, &[]).unwrap_or_else(|| panic!("{prefixed:?}"));
            assert_eq!(
                (ext.subcommand, ext.args),
                ("nextest", &args[args.len() - 2..]),
                "{prefixed:?}"
            );
            assert_eq!(
                (&ext.globals[..], ext.directory),
                (globals, directory),
                "{prefixed:?}"
            );
        }
        // Anything else before the subcommand stays on Cargo's own parser.
        for prefixed in [
            &["--llvm", "nextest", "run"][..],
            &["--list", "nextest"],
            &["--bogus", "nextest"],
            &["--config"],
            &["+", "nextest"],
        ] {
            assert_eq!(direct_external_subcommand(&argv(prefixed), &[]), None, "{prefixed:?}");
        }
    }

    #[test]
    fn external_subcommand_keeps_alias_globals_separate() {
        let argv = |items: &[&str]| items.iter().map(|s| (*s).to_string()).collect::<Vec<_>>();
        for flag in ["-q", "--offline"] {
            let args = argv(&["--no-llvm-fallback", flag, "outer"]);
            let AliasExpansion::External(expanded) = expand_alias_outcome_with(&args, |name| match name {
                "outer" => Some(argv(&[flag, "middle"])),
                "middle" => Some(argv(&["inner"])),
                "inner" => Some(argv(&["--host-macros", flag, "probe"])),
                _ => None,
            }) else {
                panic!("expected an alias to probe");
            };
            let ext = direct_external_subcommand(&expanded.args, &expanded.alias_starts).unwrap();
            assert_eq!(ext.globals, [flag]);
            assert_eq!(ext.alias_globals, [vec![flag], vec![], vec![flag]]);
            // Without aliases all flags must still reach a single Cargo parser.
            let ext = direct_external_subcommand(&expanded.args, &[]).unwrap();
            assert_eq!(ext.globals, [flag, flag, flag]);
            assert!(ext.alias_globals.is_empty());
        }
    }

    #[test]
    fn external_subcommand_leaves_unstable_help_to_cargo() {
        let argv = |items: &[&str]| items.iter().map(|s| (*s).to_string()).collect::<Vec<_>>();
        for help in [&["-Zhelp"][..], &["-Z", "help"], &["-Z=help"]] {
            let args = argv(&[help, &["probe"]].concat());
            assert_eq!(direct_external_subcommand(&args, &[]), None, "{help:?}");
            let args = argv(&[&["probe"][..], help].concat());
            assert_eq!(direct_external_subcommand(&args, &[]).unwrap().args, args);
        }
    }

    #[test]
    fn find_external_subcommand_respects_cargo_search_order_and_rejects_paths() {
        let root = crate::store::test_dir("find-external-subcmd");
        let cargo_home_bin = root.join("cargo-home/bin");
        let tc_bin = root.join("tc/bin");
        let first_path_bin = root.join("first-path/bin");
        let last_path_bin = root.join("last-path/bin");
        for d in [&cargo_home_bin, &tc_bin, &first_path_bin, &last_path_bin] {
            fs::create_dir_all(d).unwrap();
        }
        let make_exec = |dir: &Path, name: &str| {
            let p = dir.join(format!("cargo-{name}{}", std::env::consts::EXE_SUFFIX));
            fs::write(&p, b"#!/bin/sh\nexit 0\n").unwrap();
            #[cfg(unix)]
            {
                use std::os::unix::fs::PermissionsExt;
                fs::set_permissions(&p, fs::Permissions::from_mode(0o755)).unwrap();
            }
            p
        };

        let in_last_path = make_exec(&last_path_bin, "demo");
        let path_without_home = std::env::join_paths([&last_path_bin]).unwrap();
        let fake_cargo = tc_bin.join(format!("cargo{}", std::env::consts::EXE_SUFFIX));

        // Found on PATH when absent from CARGO_HOME/bin and toolchain bin.
        let found = find_external_subcommand_in("demo", &cargo_home_bin, &fake_cargo, None, Some(&path_without_home)).unwrap();
        assert_eq!(found.canonicalize().unwrap(), in_last_path.canonicalize().unwrap());

        // When CARGO_HOME/bin is NOT on PATH, Cargo prepends CARGO_HOME/bin ahead of PATH.
        let in_home = make_exec(&cargo_home_bin, "demo");
        let found = find_external_subcommand_in("demo", &cargo_home_bin, &fake_cargo, None, Some(&path_without_home)).unwrap();
        assert_eq!(found.canonicalize().unwrap(), in_home.canonicalize().unwrap());

        // When CARGO_HOME/bin IS already on PATH, Cargo respects PATH order verbatim
        // (an earlier PATH entry beats CARGO_HOME/bin).
        let in_first_path = make_exec(&first_path_bin, "demo");
        let path_with_home_later = std::env::join_paths([&first_path_bin, &cargo_home_bin, &last_path_bin]).unwrap();
        let found = find_external_subcommand_in("demo", &cargo_home_bin, &fake_cargo, None, Some(&path_with_home_later)).unwrap();
        assert_eq!(found.canonicalize().unwrap(), in_first_path.canonicalize().unwrap());

        // Explicit +toolchain bin takes precedence (matching rustup prepending it to PATH).
        let in_tc = make_exec(&tc_bin, "demo");
        let found = find_external_subcommand_in("demo", &cargo_home_bin, &fake_cargo, Some(&tc_bin), Some(&path_with_home_later)).unwrap();
        assert_eq!(found.canonicalize().unwrap(), in_tc.canonicalize().unwrap());

        // Path-like or invalid subcommand names are rejected.
        for bad in ["", ".", "..", "a/b", r"a\b"] {
            assert_eq!(find_external_subcommand_in(bad, &cargo_home_bin, &fake_cargo, None, Some(&path_without_home)), None);
        }

        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn expand_alias_outcome_distinguishes_plain_aliases_from_non_aliases() {
        let argv = |items: &[&str]| items.iter().map(|s| (*s).to_string()).collect::<Vec<_>>();
        let aliases: HashMap<&str, Vec<&str>> = HashMap::from([
            ("meta", vec!["metadata", "--format-version=1"]),
            ("br", vec!["build", "--release"]),
            ("android", vec!["ndk", "-t", "arm64-v8a", "build"]),
            ("loop_a", vec!["loop_b"]),
            ("loop_b", vec!["loop_a"]),
        ]);
        let eval = |items: &[&str]| {
            expand_alias_outcome_with(&argv(items), |name| {
                aliases.get(name).map(|words| argv(words))
            })
        };

        assert!(matches!(eval(&["meta"]), AliasExpansion::Plain));
        assert!(matches!(eval(&["br"]), AliasExpansion::Build(_)));
        assert!(matches!(eval(&["loop_a"]), AliasExpansion::Plain));
        assert!(matches!(
            eval(&["android", "--release"]),
            AliasExpansion::External(ref expanded)
                if expanded.args == argv(&["ndk", "-t", "arm64-v8a", "build", "--release"])
        ));
        assert!(matches!(eval(&["customprep", "run"]), AliasExpansion::None));
    }

    #[test]
    fn plugin_tool_override_and_explicit_toolchain_rules() {
        let self_exe = std::env::current_exe().ok();
        let self_os = self_exe.as_ref().map(|p| p.as_os_str());
        let mock = OsStr::new("/usr/local/bin/cargo-miri");
        let sccache = OsStr::new("/usr/local/bin/sccache");
        let inh_sccache = encode_inherited_var(sccache);
        let inh_empty = encode_inherited_var(OsStr::new(""));

        // Compiler/doc vars (`treat_empty_as_override = false`):
        assert!(!var_changed_by_plugin_with(None, None, self_exe.as_deref(), false));
        assert!(!var_changed_by_plugin_with(Some(OsStr::new("")), None, self_exe.as_deref(), false));
        assert!(!var_changed_by_plugin_with(self_os, None, self_exe.as_deref(), false));
        assert!(!var_changed_by_plugin_with(Some(sccache), Some(&inh_sccache), self_exe.as_deref(), false));
        assert!(var_changed_by_plugin_with(Some(mock), None, self_exe.as_deref(), false));
        assert!(var_changed_by_plugin_with(Some(mock), Some(&inh_sccache), self_exe.as_deref(), false));
        assert!(var_changed_by_plugin_with(None, Some(&inh_sccache), self_exe.as_deref(), false));
        assert!(!var_changed_by_plugin_with(None, Some(&inh_empty), self_exe.as_deref(), false));

        // Wrapper vars (`treat_empty_as_override = true`):
        assert!(!var_changed_by_plugin_with(None, None, self_exe.as_deref(), true));
        assert!(!var_changed_by_plugin_with(Some(OsStr::new("")), Some(&inh_empty), self_exe.as_deref(), true));
        assert!(!var_changed_by_plugin_with(Some(sccache), Some(&inh_sccache), self_exe.as_deref(), true));
        assert!(var_changed_by_plugin_with(Some(OsStr::new("")), None, self_exe.as_deref(), true));
        assert!(var_changed_by_plugin_with(Some(OsStr::new("")), Some(&inh_sccache), self_exe.as_deref(), true));
        assert!(var_changed_by_plugin_with(None, Some(&inh_sccache), self_exe.as_deref(), true));
        assert!(!var_changed_by_plugin_with(None, Some(&inh_empty), self_exe.as_deref(), true));
        assert!(var_changed_by_plugin_with(Some(mock), None, self_exe.as_deref(), true));
        assert!(var_changed_by_plugin_with(Some(mock), Some(&inh_empty), self_exe.as_deref(), true));
        assert!(!var_changed_by_plugin_with(self_os, None, self_exe.as_deref(), true));

        // Explicit +toolchain propagation from `forge +<tc> <plugin>`.
        assert_eq!(plugin_explicit_toolchain_with(false, Some("1.98.1"), None, Some("1.98.1")), None);
        assert_eq!(
            plugin_explicit_toolchain_with(true, Some("1.98.1"), None, Some("1.98.1")),
            Some("1.98.1".to_string())
        );
        assert_eq!(
            plugin_explicit_toolchain_with(true, Some("1.98.1"), None, Some("nightly")),
            Some("nightly".to_string())
        );
        assert_eq!(plugin_explicit_toolchain_with(true, None, Some("stable"), Some("stable")), None);
        assert_eq!(
            plugin_explicit_toolchain_with(true, None, Some("stable"), Some("1.98.1")),
            Some("1.98.1".to_string())
        );
    }

    #[derive(Clone)]
    struct TestEnvOverride {
        cargo_home: PathBuf,
        forge_home: PathBuf,
    }

    thread_local! {
        static TEST_ENV: std::cell::RefCell<Option<TestEnvOverride>> = const { std::cell::RefCell::new(None) };
    }

    pub(super) fn test_env_var_os(name: &str) -> Option<OsString> {
        TEST_ENV.with(|cell| {
            let guard = cell.borrow();
            let Some(env) = guard.as_ref() else {
                return std::env::var_os(name);
            };
            match name {
                "CARGO_HOME" => Some(env.cargo_home.as_os_str().to_os_string()),
                "FORGE_HOME" => Some(env.forge_home.as_os_str().to_os_string()),
                "CARGO_TARGET_DIR"
                | "CARGO_BUILD_TARGET_DIR"
                | "CARGO_BUILD_BUILD_DIR"
                | "CARGO_BUILD_TARGET" => None,
                _ => std::env::var_os(name),
            }
        })
    }

    pub(super) fn test_env_forge_home() -> PathBuf {
        TEST_ENV.with(|cell| {
            cell.borrow()
                .as_ref()
                .map(|env| env.forge_home.clone())
                .unwrap_or_else(store::forge_home)
        })
    }

    pub(super) fn test_env_has_profile_dir_name() -> bool {
        TEST_ENV.with(|cell| {
            if cell.borrow().is_some() {
                return false;
            }
            std::env::vars_os().any(|(k, v)| {
                !v.is_empty()
                    && k.to_str()
                        .is_some_and(|s| s.starts_with("CARGO_PROFILE_") && s.ends_with("_DIR_NAME"))
            })
        })
    }

    pub(super) fn apply_test_env_to_command(cmd: &mut Command) {
        TEST_ENV.with(|cell| {
            let Some(env) = cell.borrow().clone() else {
                return;
            };
            for var in [
                "CARGO_TARGET_DIR",
                "CARGO_BUILD_TARGET_DIR",
                "CARGO_BUILD_BUILD_DIR",
                "CARGO_BUILD_TARGET",
            ] {
                cmd.env_remove(var);
            }
            for (k, _) in std::env::vars_os() {
                if k.to_str()
                    .is_some_and(|s| s.starts_with("CARGO_PROFILE_") && s.ends_with("_DIR_NAME"))
                {
                    cmd.env_remove(k);
                }
            }
            cmd.env("CARGO_HOME", &env.cargo_home);
            cmd.env("FORGE_HOME", &env.forge_home);
        });
    }

    /// Thread-local RAII guard isolating build-dir unit tests from host
    /// `CARGO_HOME`, `CARGO_TARGET_DIR`, `CARGO_BUILD_TARGET_DIR`,
    /// `CARGO_BUILD_BUILD_DIR`, `CARGO_BUILD_TARGET`, `CARGO_PROFILE_*_DIR_NAME`,
    /// and `FORGE_HOME` without mutating process-wide environment variables.
    struct TestEnvGuard {
        prev: Option<TestEnvOverride>,
    }

    impl TestEnvGuard {
        fn isolated(cargo_home: PathBuf, forge_home: PathBuf) -> Self {
            fs::create_dir_all(&cargo_home).unwrap();
            fs::create_dir_all(&forge_home).unwrap();
            let prev = TEST_ENV.with(|cell| {
                cell.borrow_mut().replace(TestEnvOverride { cargo_home, forge_home })
            });
            Self { prev }
        }
    }

    impl Drop for TestEnvGuard {
        fn drop(&mut self) {
            let prev = self.prev.take();
            TEST_ENV.with(|cell| {
                *cell.borrow_mut() = prev;
            });
        }
    }

    #[test]
    fn config_comments_do_not_trigger_build_dir_or_disable_cold_and_fresh_profile() {
        let dir = store::test_dir("config-comments-build-dir");
        let _env = TestEnvGuard::isolated(dir.join("cargo-home"), dir.join("forge-home"));
        let ws = dir.join("ws");
        fs::create_dir_all(ws.join(".cargo")).unwrap();
        fs::create_dir_all(ws.join("src")).unwrap();
        fs::write(ws.join("Cargo.toml"), "[package]\nname = \"demo\"\nversion = \"0.1.0\"\nedition = \"2021\"\n").unwrap();
        fs::write(ws.join("src/lib.rs"), "").unwrap();

        // Comments mentioning build-dir, target-dir, and dir-name must be ignored.
        fs::write(
            ws.join(".cargo/config.toml"),
            "[build]\n# note: build-dir is not set on this machine\n# target-dir = \"/unused\"\n# dir-name = \"unused\"\n",
        )
        .unwrap();
        let dirs = [ws.join(".cargo")];
        assert_eq!(read_build_dir_config(dirs.clone()), Ok(BuildDirConfig::default()));
        assert_eq!(config_sets_profile_dir_name(dirs.clone()), Ok(false));

        let parsed = parse("build");
        assert_eq!(target_profile_dirs(&parsed, &ws, &ws), Some(vec![ws.join("target/debug")]));
        assert!(cold_target(&parsed, &ws, &ws));
        let tc = Toolchain {
            cargo: env!("CARGO").into(),
            rustc: option_env!("RUSTC").unwrap_or("rustc").into(),
            version: format!("host: {HOST_TARGET}\nrelease: 1.100.1\n"),
            source: Source::Default,
            dir: None,
            direct_rustc: None,
        };
        assert!(fresh_profile_target(&parsed, &ws, &ws, &tc, false, false, Some(&[]), None));

        // Real `[profile.dev] dir-name` fails closed for `fresh_profile_target`.
        fs::write(ws.join(".cargo/config.toml"), "[profile.dev]\ndir-name = \"custom\"\n").unwrap();
        assert_eq!(config_sets_profile_dir_name(dirs.clone()), Ok(true));
        assert!(!fresh_profile_target(&parsed, &ws, &ws, &tc, false, false, Some(&[]), None));

        // Malformed TOML fails closed with a diagnostic reason.
        fs::write(ws.join(".cargo/config.toml"), "[build\n").unwrap();
        assert!(matches!(read_build_dir_config(dirs), Err(ConfigReadError::Invalid(_))));
        let err = resolve_build_dir_exact(&parsed, &ws, &ws, Some(&ws), None).unwrap_err();
        assert!(err.0.contains("cannot parse Cargo config"), "{err:?}");
        assert!(!fresh_profile_target(&parsed, &ws, &ws, &tc, false, false, Some(&[]), None));

        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn resolve_build_dir_handles_config_precedence_templates_and_metadata_cache() {
        let dir = store::test_dir("resolve-build-dir-templates");
        let _env = TestEnvGuard::isolated(dir.join("cargo-home"), dir.join("forge-home"));
        let ws = dir.join("ws");
        fs::create_dir_all(ws.join(".cargo")).unwrap();
        fs::create_dir_all(ws.join("src")).unwrap();
        fs::write(ws.join("Cargo.toml"), "[package]\nname = \"demo\"\nversion = \"0.1.0\"\nedition = \"2021\"\n").unwrap();
        fs::write(ws.join("src/lib.rs"), "pub fn f() -> u32 { 1 }\n").unwrap();

        let tc = Toolchain {
            cargo: env!("CARGO").into(),
            rustc: option_env!("RUSTC").unwrap_or("rustc").into(),
            version: format!("rustc 1.100.1\nhost: {HOST_TARGET}\nrelease: 1.100.1\n"),
            source: Source::Default,
            dir: None,
            direct_rustc: None,
        };
        let build_cmd = parse("build");

        // 1. Plain relative `build.build-dir` in `.cargo/config.toml` resolves in-process.
        fs::write(ws.join(".cargo/config.toml"), "[build]\nbuild-dir = \"custom-bd\"\n").unwrap();
        assert_eq!(
            resolve_build_dir_exact(&build_cmd, &ws, &ws, Some(&ws), None),
            Ok(ws.join("custom-bd"))
        );
        assert_eq!(target_profile_dirs(&build_cmd, &ws, &ws), Some(vec![ws.join("custom-bd/debug")]));
        assert!(cold_target(&build_cmd, &ws, &ws));
        assert!(fresh_profile_target(&build_cmd, &ws, &ws, &tc, false, false, Some(&[]), None));

        // 2. `build.build-dir` still wins over `--target-dir` for intermediate files.
        let with_td = parse("build --target-dir cli-td");
        assert_eq!(
            resolve_build_dir_exact(&with_td, &ws, &ws, Some(&ws), None),
            Ok(ws.join("custom-bd"))
        );

        // 3. Inline `--config build.build-dir=...` overrides config file `build.build-dir`.
        let cli_bd = parse("build --config build.build-dir=\"cli-bd\"");
        assert_eq!(
            resolve_build_dir_exact(&cli_bd, &ws, &ws, Some(&ws), None),
            Ok(ws.join("cli-bd"))
        );

        // 4. Unrelated `--config build.jobs=4` keeps cold & fresh-profile detection working.
        let cli_jobs = parse("build --config build.jobs=4");
        assert_eq!(
            target_profile_dirs_with(&cli_jobs, &ws, &ws, Some(&ws), None, Some(&[]), None),
            Ok(vec![ws.join("custom-bd/debug")])
        );
        assert!(fresh_profile_target(&cli_jobs, &ws, &ws, &tc, false, false, Some(&[]), None));

        // 5. `{workspace-root}` expands in-process without spawning Cargo.
        fs::write(ws.join(".cargo/config.toml"), "[build]\nbuild-dir = \"{workspace-root}/bd-root\"\n").unwrap();
        assert_eq!(
            resolve_build_dir_exact(&build_cmd, &ws, &ws, Some(&ws), None),
            Ok(ws.join("bd-root"))
        );

        // 6. `build.target-dir` resolves in-process, and `--target-dir` beats it when `build-dir` is unset.
        fs::write(ws.join(".cargo/config.toml"), "[build]\ntarget-dir = \"custom-td\"\n").unwrap();
        assert_eq!(
            resolve_build_dir_exact(&build_cmd, &ws, &ws, Some(&ws), None),
            Ok(ws.join("custom-td"))
        );
        assert_eq!(
            resolve_build_dir_exact(&with_td, &ws, &ws, Some(&ws), None),
            Ok(ws.join("cli-td"))
        );

        // 7. `{workspace-path-hash}` resolves via `cargo metadata` and caches the expanded path.
        let raw_hash_template = format!("{}/hash-bd/{{workspace-path-hash}}", dir.display());
        fs::write(
            ws.join(".cargo/config.toml"),
            format!("[build]\nbuild-dir = \"{}\"\n", raw_hash_template.replace('\\', "\\\\")),
        )
        .unwrap();
        let cache_dir = dir.join("cache");
        let place = ConfigPlace {
            cwd: ws.clone(),
            cargo_home: dir.join("empty-cargo-home"),
            start: Some(ws.clone()),
        };
        let source = BuildDirTemplateSource {
            kind: "config",
            base_dir: &ws.join(".cargo"),
            raw_value: &raw_hash_template,
        };
        let expanded = cached_cargo_build_dir_in(&cache_dir, &tc, &build_cmd, &place, &ws, Some(&ws), &source).unwrap();
        assert!(expanded.is_absolute(), "{expanded:?}");
        assert!(!expanded.to_string_lossy().contains('{'), "{expanded:?}");
        assert!(expanded.starts_with(dir.join("hash-bd")), "{expanded:?}");

        // Second lookup hits the on-disk cache without invoking Cargo (bogus binary path proves zero spawn).
        let bogus_tc = Toolchain {
            cargo: dir.join("does-not-exist-cargo"),
            rustc: tc.rustc.clone(),
            version: tc.version.clone(),
            source: tc.source,
            dir: tc.dir.clone(),
            direct_rustc: None,
        };
        let from_cache = cached_cargo_build_dir_in(&cache_dir, &bogus_tc, &build_cmd, &place, &ws, Some(&ws), &source).unwrap();
        assert_eq!(from_cache, expanded);

        // 8. Unknown template variable fails closed with a clear reason and does not poison the cache.
        let bogus_template = "{unknown-var}/bd";
        fs::write(ws.join(".cargo/config.toml"), format!("[build]\nbuild-dir = \"{bogus_template}\"\n")).unwrap();
        let bogus_source = BuildDirTemplateSource {
            kind: "config",
            base_dir: &ws.join(".cargo"),
            raw_value: bogus_template,
        };
        let bogus_cache = build_dir_cache_path(&cache_dir, &tc, &ws, &ws, &bogus_source, &place, &[]);
        assert!(cached_cargo_build_dir_in(&cache_dir, &tc, &build_cmd, &place, &ws, Some(&ws), &bogus_source).is_err());
        assert!(!bogus_cache.exists(), "failed template lookup must not write cache");
        let err = resolve_build_dir_exact(&build_cmd, &ws, &ws, Some(&ws), Some(&tc)).unwrap_err();
        assert!(err.0.contains("build.build-dir"), "{err:?}");

        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn build_dir_cache_separates_excluded_subcrate_from_outer_workspace() {
        let dir = store::test_dir("build-dir-excluded-subcrate");
        let _env = TestEnvGuard::isolated(dir.join("cargo-home"), dir.join("forge-home"));
        let ws = dir.join("ws");
        let member = ws.join("a");
        let excluded = ws.join("x");
        fs::create_dir_all(ws.join(".cargo")).unwrap();
        fs::create_dir_all(member.join("src")).unwrap();
        fs::create_dir_all(excluded.join("src")).unwrap();
        fs::write(ws.join("Cargo.toml"), "[workspace]\nmembers = [\"a\"]\nexclude = [\"x\"]\n").unwrap();
        fs::write(member.join("Cargo.toml"), "[package]\nname = \"a\"\nversion = \"0.1.0\"\nedition = \"2021\"\n").unwrap();
        fs::write(member.join("src/lib.rs"), "pub fn a() -> u32 { 1 }\n").unwrap();
        fs::write(excluded.join("Cargo.toml"), "[package]\nname = \"x\"\nversion = \"0.1.0\"\nedition = \"2021\"\n").unwrap();
        fs::write(excluded.join("src/lib.rs"), "pub fn x() -> u32 { 2 }\n").unwrap();

        let raw_hash_template = format!("{}/hash-bd/{{workspace-path-hash}}", dir.display());
        fs::write(
            ws.join(".cargo/config.toml"),
            format!("[build]\nbuild-dir = \"{}\"\n", raw_hash_template.replace('\\', "\\\\")),
        )
        .unwrap();

        // Both `ws` and excluded `ws/x` see the same `workspace_root(&...)` heuristic.
        let canonical_ws = fs::canonicalize(&ws).unwrap();
        assert_eq!(workspace_root(&ws), Some(canonical_ws.clone()));
        assert_eq!(workspace_root(&excluded), Some(canonical_ws.clone()));

        let tc = Toolchain {
            cargo: env!("CARGO").into(),
            rustc: option_env!("RUSTC").unwrap_or("rustc").into(),
            version: format!("rustc 1.100.1\nhost: {HOST_TARGET}\nrelease: 1.100.1\n"),
            source: Source::Default,
            dir: None,
            direct_rustc: None,
        };
        let build_cmd = parse("build");
        let cache_dir = dir.join("cache");
        let cargo_home = dir.join("cargo-home");
        let ws_place = ConfigPlace {
            cwd: ws.clone(),
            cargo_home: cargo_home.clone(),
            start: Some(ws.clone()),
        };
        let excluded_place = ConfigPlace {
            cwd: excluded.clone(),
            cargo_home,
            start: Some(excluded.clone()),
        };
        let source = BuildDirTemplateSource {
            kind: "config",
            base_dir: &ws.join(".cargo"),
            raw_value: &raw_hash_template,
        };

        // Cache keys must differ for `ws` vs excluded `ws/x` even with identical `ws_root`.
        let ws_cache = build_dir_cache_path(&cache_dir, &tc, &canonical_ws, &ws, &source, &ws_place, &[]);
        let excluded_cache = build_dir_cache_path(&cache_dir, &tc, &canonical_ws, &excluded, &source, &excluded_place, &[]);
        assert_ne!(ws_cache, excluded_cache);

        // `cargo metadata` resolves distinct `build_directory` paths and both stay cached independently.
        let ws_bd = cached_cargo_build_dir_in(&cache_dir, &tc, &build_cmd, &ws_place, &ws, Some(&canonical_ws), &source).unwrap();
        let excluded_bd = cached_cargo_build_dir_in(&cache_dir, &tc, &build_cmd, &excluded_place, &excluded, Some(&canonical_ws), &source).unwrap();
        assert_ne!(ws_bd, excluded_bd);
        assert!(ws_bd.starts_with(dir.join("hash-bd")), "{ws_bd:?}");
        assert!(excluded_bd.starts_with(dir.join("hash-bd")), "{excluded_bd:?}");
        assert!(!ws_bd.to_string_lossy().contains('{'), "{ws_bd:?}");
        assert!(!excluded_bd.to_string_lossy().contains('{'), "{excluded_bd:?}");

        let bogus_tc = Toolchain {
            cargo: dir.join("does-not-exist-cargo"),
            rustc: tc.rustc.clone(),
            version: tc.version.clone(),
            source: tc.source,
            dir: tc.dir.clone(),
            direct_rustc: None,
        };
        assert_eq!(
            cached_cargo_build_dir_in(&cache_dir, &bogus_tc, &build_cmd, &ws_place, &ws, Some(&canonical_ws), &source).unwrap(),
            ws_bd
        );
        assert_eq!(
            cached_cargo_build_dir_in(&cache_dir, &bogus_tc, &build_cmd, &excluded_place, &excluded, Some(&canonical_ws), &source).unwrap(),
            excluded_bd
        );

        // End-to-end `resolve_build_dir_exact` also resolves distinct paths under isolated `FORGE_HOME`.
        assert_eq!(resolve_build_dir_exact(&build_cmd, &ws, &ws, None, Some(&tc)), Ok(ws_bd));
        assert_eq!(resolve_build_dir_exact(&build_cmd, &excluded, &excluded, None, Some(&tc)), Ok(excluded_bd));

        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn invalidate_plain_cargo_units_catches_rustc_info_cache_disabled_and_killed_builds() {
        let dir = store::test_dir("invalidate-plain-cargo-soundness");
        let project = dir.join("proj");
        let target = dir.join("target");
        fs::create_dir_all(project.join("dep/src")).unwrap();
        fs::create_dir_all(project.join("stall_pm/src")).unwrap();
        fs::create_dir_all(project.join("app/src")).unwrap();
        fs::write(
            project.join("Cargo.toml"),
            "[workspace]\nmembers = [\"dep\", \"stall_pm\", \"app\"]\nresolver = \"2\"\n",
        )
        .unwrap();
        fs::write(
            project.join("dep/Cargo.toml"),
            "[package]\nname = \"dep\"\nversion = \"0.1.0\"\nedition = \"2021\"\n",
        )
        .unwrap();
        fs::write(project.join("dep/src/lib.rs"), "pub fn val() -> u32 { 1 }\n").unwrap();
        fs::write(
            project.join("stall_pm/Cargo.toml"),
            "[package]\nname = \"stall_pm\"\nversion = \"0.1.0\"\nedition = \"2021\"\n[lib]\nproc-macro = true\n",
        )
        .unwrap();
        fs::write(
            project.join("stall_pm/src/lib.rs"),
            concat!(
                "extern crate proc_macro;\n",
                "use proc_macro::TokenStream;\n",
                "use std::path::Path;\n",
                "use std::time::{Duration, Instant};\n",
                "#[proc_macro]\n",
                "pub fn gate(_: TokenStream) -> TokenStream {\n",
                "    if let Ok(ready) = std::env::var(\"FORGE_TEST_STALL_READY\") {\n",
                "        let _ = std::fs::write(&ready, b\"ready\");\n",
                "        let stop = std::env::var(\"FORGE_TEST_STALL_STOP\").unwrap_or_default();\n",
                "        let start = Instant::now();\n",
                "        while start.elapsed() < Duration::from_secs(30) {\n",
                "            if !stop.is_empty() && Path::new(&stop).exists() {\n",
                "                break;\n",
                "            }\n",
                "            std::thread::sleep(Duration::from_millis(25));\n",
                "        }\n",
                "        return \"compile_error!(\\\"stopped\\\");\".parse().unwrap();\n",
                "    }\n",
                "    TokenStream::new()\n",
                "}\n",
            ),
        )
        .unwrap();
        fs::write(
            project.join("app/Cargo.toml"),
            "[package]\nname = \"app\"\nversion = \"0.1.0\"\nedition = \"2021\"\n[dependencies]\ndep = { path = \"../dep\" }\nstall_pm = { path = \"../stall_pm\" }\n",
        )
        .unwrap();
        fs::write(
            project.join("app/src/main.rs"),
            "stall_pm::gate!();\nfn main() { println!(\"{}\", dep::val()); }\n",
        )
        .unwrap();

        let cargo = std::env::var_os("CARGO")
            .map(PathBuf::from)
            .or_else(|| option_env!("CARGO").map(PathBuf::from))
            .unwrap_or_else(|| PathBuf::from("cargo"));
        let rustc = std::env::var_os("RUSTC")
            .map(PathBuf::from)
            .unwrap_or_else(|| {
                let sibling = cargo.with_file_name(format!("rustc{}", std::env::consts::EXE_SUFFIX));
                if sibling.is_file() { sibling } else { PathBuf::from("rustc") }
            });

        // Build a minimal wrapper that invokes rustc and appends a Forge
        // configuration dependency to every emitted `.d` file in `--out-dir`.
        let wrapper_src = dir.join("forge_sim_wrapper.rs");
        fs::write(
            &wrapper_src,
            concat!(
                "use std::fs::{self, OpenOptions};\n",
                "use std::io::Write;\n",
                "use std::path::PathBuf;\n",
                "use std::process::Command;\n",
                "fn main() {\n",
                "    let args: Vec<std::ffi::OsString> = std::env::args_os().skip(1).collect();\n",
                "    let status = Command::new(&args[0]).args(&args[1..]).status().expect(\"run rustc\");\n",
                "    let code = status.code().unwrap_or(1);\n",
                "    if code == 0 {\n",
                "        let mut out_dir: Option<PathBuf> = None;\n",
                "        let mut iter = args[1..].iter();\n",
                "        while let Some(arg) = iter.next() {\n",
                "            if arg == \"--out-dir\" {\n",
                "                out_dir = iter.next().map(PathBuf::from);\n",
                "            }\n",
                "        }\n",
                "        if let Some(dir) = out_dir {\n",
                "            if let Ok(entries) = fs::read_dir(dir) {\n",
                "                for entry in entries.flatten() {\n",
                "                    let path = entry.path();\n",
                "                    if path.extension().and_then(|e| e.to_str()) == Some(\"d\") {\n",
                "                        if let Ok(mut f) = OpenOptions::new().append(true).open(&path) {\n",
                "                            let _ = writeln!(f, \"\\n# env-dep:__FORGE_CONFIG_ID=sim\");\n",
                "                        }\n",
                "                    }\n",
                "                }\n",
                "            }\n",
                "        }\n",
                "    }\n",
                "    std::process::exit(code);\n",
                "}\n",
            ),
        )
        .unwrap();
        let wrapper = dir.join(format!("forge-sim-wrapper{}", std::env::consts::EXE_SUFFIX));
        let compile_wrapper = Command::new(&rustc)
            .args(["--edition=2021"])
            .arg(&wrapper_src)
            .arg("-o")
            .arg(&wrapper)
            .output()
            .unwrap();
        assert!(
            compile_wrapper.status.success(),
            "wrapper compile failed: {}",
            String::from_utf8_lossy(&compile_wrapper.stderr)
        );

        let base_cmd = |args: &[&str], with_wrapper: bool| {
            let mut cmd = Command::new(&cargo);
            cmd.current_dir(&project)
                .args(args)
                .env("CARGO_TARGET_DIR", &target)
                .env("CARGO_TERM_COLOR", "never")
                .env("RUSTC", &rustc)
                .env_remove("CARGO_BUILD_BUILD_DIR")
                .env_remove("CARGO_BUILD_PIPELINING")
                .env_remove("CARGO_CACHE_RUSTC_INFO")
                .env_remove("RUSTC_WRAPPER")
                .env_remove("RUSTC_WORKSPACE_WRAPPER")
                .env_remove("CARGO_BUILD_RUSTC_WRAPPER")
                .env_remove("CARGO_BUILD_RUSTC_WORKSPACE_WRAPPER")
                .env_remove("RUSTFLAGS")
                .env_remove("CARGO_ENCODED_RUSTFLAGS")
                .env_remove("FORGE_TEST_STALL_READY")
                .env_remove("FORGE_TEST_STALL_STOP");
            if with_wrapper {
                cmd.env("RUSTC_WRAPPER", &wrapper).env("__FORGE_CONFIG_ID", "sim");
            } else {
                cmd.env_remove("__FORGE_CONFIG_ID");
            }
            cmd
        };

        let profile = target.join("debug");
        let info_path = target.join(".rustc_info.json");

        // 1. Initial Forge-marked build populates `target/debug` and `.rustc_info.json`.
        let out = base_cmd(&["build", "-p", "app", "--offline"], true).output().unwrap();
        assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
        assert!(info_path.is_file(), "expected Cargo to write .rustc_info.json");

        std::thread::sleep(Duration::from_millis(25));
        assert_eq!(invalidate_plain_cargo_units(&profile), ScanOutcome::CleanWritten);
        assert_eq!(invalidate_plain_cargo_units(&profile), ScanOutcome::CacheHit);

        // 2. Plain `cargo` with `CARGO_CACHE_RUSTC_INFO=0` rebuilds `dep` without
        //    touching `.rustc_info.json`. Forge's scan cache must still detect
        //    and invalidate `dep`.
        let info_bytes_before = fs::read(&info_path).unwrap();
        let info_id_before = store::FileIdentity::from_path(&info_path);
        std::thread::sleep(Duration::from_millis(25));
        fs::write(project.join("dep/src/lib.rs"), "pub fn val() -> u32 { 2 }\n").unwrap();
        let plain = base_cmd(&["build", "-p", "dep", "--offline"], false)
            .env("CARGO_CACHE_RUSTC_INFO", "0")
            .output()
            .unwrap();
        assert!(plain.status.success(), "{}", String::from_utf8_lossy(&plain.stderr));
        assert_eq!(fs::read(&info_path).unwrap(), info_bytes_before);
        assert_eq!(store::FileIdentity::from_path(&info_path), info_id_before);

        std::thread::sleep(Duration::from_millis(25));
        assert_eq!(
            invalidate_plain_cargo_units(&profile),
            ScanOutcome::NeedsPostBuildRefresh,
            "plain cargo build with CARGO_CACHE_RUSTC_INFO=0 must not hit scan cache"
        );
        let rebuild_after_nocache = base_cmd(&["build", "-p", "dep", "--offline"], true).output().unwrap();
        let stderr = String::from_utf8_lossy(&rebuild_after_nocache.stderr);
        assert!(rebuild_after_nocache.status.success(), "{stderr}");
        assert!(
            stderr.contains("Compiling dep"),
            "dep must rebuild after invalidating CARGO_CACHE_RUSTC_INFO=0 unit:\n{stderr}"
        );

        // Re-warm the scan cache after rebuilding cleanly.
        let out = base_cmd(&["build", "-p", "app", "--offline"], true).output().unwrap();
        assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
        std::thread::sleep(Duration::from_millis(25));
        assert_eq!(invalidate_plain_cargo_units(&profile), ScanOutcome::CleanWritten);
        assert_eq!(invalidate_plain_cargo_units(&profile), ScanOutcome::CacheHit);

        // 3. Plain `cargo` killed mid-run after `dep` finishes compiling (with
        //    pipelining off and `-j1`, `app`'s proc-macro only runs once `dep`
        //    has written its plain-Cargo fingerprint and rlib): Forge's scan
        //    cache must still detect and invalidate `dep`.
        std::thread::sleep(Duration::from_millis(25));
        fs::write(project.join("dep/src/lib.rs"), "pub fn val() -> u32 { 3 }\n").unwrap();
        let ready_file = dir.join("stall-ready");
        let stop_file = dir.join("stall-stop");
        let mut child = base_cmd(&["build", "-p", "app", "--offline", "-j1"], false)
            .env("CARGO_BUILD_PIPELINING", "false")
            .env("FORGE_TEST_STALL_READY", &ready_file)
            .env("FORGE_TEST_STALL_STOP", &stop_file)
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .spawn()
            .unwrap();
        let deadline = std::time::Instant::now() + Duration::from_secs(30);
        while !ready_file.exists() {
            if let Some(status) = child.try_wait().unwrap() {
                panic!("plain cargo exited before reaching app proc-macro stall: {status}");
            }
            assert!(std::time::Instant::now() < deadline, "timed out waiting for plain cargo stall");
            std::thread::sleep(Duration::from_millis(25));
        }
        let _ = child.kill();
        let _ = child.wait();
        let _ = fs::write(&stop_file, b"stop");
        std::thread::sleep(Duration::from_millis(60));

        assert_eq!(
            invalidate_plain_cargo_units(&profile),
            ScanOutcome::NeedsPostBuildRefresh,
            "mid-run killed plain cargo build must not hit scan cache"
        );
        let rebuild_after_kill = base_cmd(&["build", "-p", "dep", "--offline"], true).output().unwrap();
        let stderr = String::from_utf8_lossy(&rebuild_after_kill.stderr);
        assert!(rebuild_after_kill.status.success(), "{stderr}");
        assert!(
            stderr.contains("Compiling dep"),
            "dep must rebuild after invalidating mid-run killed plain cargo unit:\n{stderr}"
        );

        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn forge_trace_gating_and_summary_formatting() {
        fn os(s: &str) -> Option<&OsStr> {
            Some(OsStr::new(s))
        }
        assert!(!trace_enables(None, "front"));
        for off in ["", "0", "false", "wrapper", "front_extra", "none"] {
            assert!(!trace_enables(os(off), "front"), "{off:?}");
        }
        for on in ["front", "FRONT", "all", "ALL", "1", "wrapper,front", "wrapper, front ,other"] {
            assert!(trace_enables(os(on), "front"), "{on:?}");
        }

        // Disabled trace is zero-overhead (`None`) and formats nothing.
        let mut disabled = FrontTrace::from_var(os("wrapper"));
        assert!(disabled.0.is_none());
        disabled.enter(FrontSpan::ArgsAndAlias);
        assert!(disabled.format_summary().is_none());

        // Enabled trace prints every canonical span name and `total` with 2 decimal places.
        let mut enabled = FrontTrace::from_var(os("front"));
        assert!(enabled.0.is_some());
        enabled.enter(FrontSpan::ArgsAndAlias);
        enabled.enter(FrontSpan::StoreAndToolchain);
        enabled.enter(FrontSpan::PowerAndSession);
        enabled.enter(FrontSpan::ChooseBackend);
        enabled.enter(FrontSpan::ManifestAndProfile);
        enabled.enter(FrontSpan::FpInvalidate);
        enabled.enter(FrontSpan::ColdAndFrontend);
        enabled.enter(FrontSpan::SchedulerStart);
        enabled.enter(FrontSpan::CargoWait);
        enabled.enter(FrontSpan::PostCargo);
        let summary = enabled.format_summary().expect("enabled trace formats summary");
        enabled.disarm();
        assert!(summary.starts_with("forge: trace front (ms):\n"), "{summary}");
        for span in [
            "args_and_alias",
            "store_and_toolchain",
            "power_and_session",
            "choose_backend",
            "manifest_and_profile",
            "fp_invalidate",
            "cold_and_frontend",
            "scheduler_start",
            "cargo_wait",
            "post_cargo",
            "total",
        ] {
            let line = summary
                .lines()
                .find(|l| l.trim_start().starts_with(span))
                .unwrap_or_else(|| panic!("missing span `{span}` in:\n{summary}"));
            assert!(line.ends_with(" ms"), "{line}");
            let num = line.trim_end_matches(" ms").rsplit_once(' ').unwrap().1;
            let (_, frac) = num.split_once('.').unwrap_or_else(|| panic!("expected 2 decimals in `{line}`"));
            assert_eq!(frac.len(), 2, "{line}");
        }

        // Turning FORGE_TRACE or FORGE_FAST_NOOP on must never change Cargo's compilation_config id.
        let base = compilation_config(ConfigScope::Target, std::iter::empty(), std::iter::empty());
        let with_trace = compilation_config(
            ConfigScope::Target,
            [(OsString::from(FORGE_TRACE_ENV), OsString::from("front,wrapper"))].into_iter(),
            std::iter::empty(),
        );
        assert_eq!(base, with_trace);
        for mode in ["0", "1", "shadow"] {
            let with_noop = compilation_config(
                ConfigScope::Target,
                [(OsString::from(crate::noop_seal::FORGE_FAST_NOOP_ENV), OsString::from(mode))].into_iter(),
                std::iter::empty(),
            );
            assert_eq!(base, with_noop, "FORGE_FAST_NOOP={mode} must not change compilation_config");
        }
        for scope in [ConfigScope::Target, ConfigScope::Host, ConfigScope::Check] {
            let scope_base = compilation_config(scope, std::iter::empty(), std::iter::empty());
            for (var, val) in [
                (FORGE_TURBO_ENV, "true"),
                (FORGE_TURBO_ENV, "1"),
                (FORGE_TURBO_ENV, "0"),
                (FORGE_CGU_CACHE_ENV, "1"),
                (FORGE_CGU_CACHE_ENV, "verify"),
                (FORGE_CGU_CACHE_ENV, "0"),
            ] {
                let with_var = compilation_config(
                    scope,
                    [(OsString::from(var), OsString::from(val))].into_iter(),
                    std::iter::empty(),
                );
                assert_eq!(scope_base, with_var, "{scope:?}: {var}={val} must not change compilation_config");
            }
        }
    }

    #[test]
    fn forge_turbo_parsing_and_feature_resolution() {
        let os = |s: &'static str| Some(OsStr::new(s));
        for truthy in ["1", "true", "TRUE", " True ", "yes", "YES", "on", "ON"] {
            assert_eq!(parse_turbo_var(os(truthy)), (true, None), "truthy={truthy}");
        }
        for falsy in ["0", "false", "FALSE", "no", "NO", "off", "OFF", "", "   "] {
            assert_eq!(parse_turbo_var(os(falsy)), (false, None), "falsy={falsy}");
        }
        assert_eq!(parse_turbo_var(None), (false, None));
        let (on, warn) = parse_turbo_var(os("ludicrous"));
        assert!(!on);
        assert!(warn.as_deref().is_some_and(|w| w.contains("ludicrous") && w.contains("FORGE_TURBO")));

        // FORGE_CGU_CACHE resolution: explicit env always wins over FORGE_TURBO.
        assert_eq!(resolve_cgu_cache_setting(None, false), (CguCacheSetting::Off, SettingSource::Default));
        assert_eq!(resolve_cgu_cache_setting(None, true), (CguCacheSetting::On, SettingSource::Turbo));
        assert_eq!(resolve_cgu_cache_setting(os(""), true), (CguCacheSetting::On, SettingSource::Turbo));
        assert_eq!(resolve_cgu_cache_setting(os("0"), true), (CguCacheSetting::Off, SettingSource::ExplicitEnv));
        assert_eq!(resolve_cgu_cache_setting(os("false"), true), (CguCacheSetting::Off, SettingSource::ExplicitEnv));
        assert_eq!(resolve_cgu_cache_setting(os("verify"), true), (CguCacheSetting::Verify, SettingSource::ExplicitEnv));
        assert_eq!(resolve_cgu_cache_setting(os("1"), false), (CguCacheSetting::On, SettingSource::ExplicitEnv));

        // Combined TurboStatus reflects active flags and explicit overrides.
        let status_on = resolve_turbo_status(os("true"), None, None);
        assert!(status_on.enabled);
        assert_eq!(status_on.warning, None);
        assert_eq!(status_on.fast_noop, crate::noop_seal::Mode::Enforce);
        assert!(!status_on.fast_noop_explicit);
        assert_eq!(status_on.cgu_cache, CguCacheSetting::On);
        assert!(!status_on.cgu_cache_explicit);

        let status_overridden = resolve_turbo_status(os("1"), os("0"), os("verify"));
        assert!(status_overridden.enabled);
        assert_eq!(status_overridden.fast_noop, crate::noop_seal::Mode::Off);
        assert!(status_overridden.fast_noop_explicit);
        assert_eq!(status_overridden.cgu_cache, CguCacheSetting::Verify);
        assert!(status_overridden.cgu_cache_explicit);
    }

    #[test]
    fn lazy_time_log_only_enables_when_forge_time_or_config_needs_it() {
        let plain_cfg = vec![(PathBuf::from(".cargo/config.toml"), "[build]\njobs = 8\n".to_string())];
        assert!(!time_log_needed(false, &[], &plain_cfg));
        assert!(time_log_needed(true, &[], &plain_cfg));
        assert!(time_log_needed(false, &["env.FORGE_TIME=\"1\"".into()], &plain_cfg));
        assert!(time_log_needed(false, &["extra.toml".into()], &plain_cfg));
        assert!(time_log_needed(
            false,
            &[],
            &[(PathBuf::from(".cargo/config.toml"), "[env]\nFORGE_TIME = \"1\"\n".to_string())]
        ));
        assert!(time_log_needed(
            false,
            &[],
            &[(PathBuf::from(".cargo/config.toml"), "include = \"other.toml\"\n".to_string())]
        ));
    }

    #[test]
    fn rustflags_frontend_threads_parses_all_forms_and_last_wins() {
        let parse_tokens = |s: &str| rustflags_frontend_threads(s.split_whitespace());
        assert_eq!(parse_tokens("-C opt-level=1 -Zunstable-options"), None);
        assert_eq!(parse_tokens("-Zunstable-options --jobs-frontend=16"), Some(ExplicitFrontendThreads::Count(16)));
        assert_eq!(parse_tokens("-Zunstable-options --jobs-frontend 12"), Some(ExplicitFrontendThreads::Count(12)));
        assert_eq!(parse_tokens("-Zthreads=8"), Some(ExplicitFrontendThreads::Count(8)));
        assert_eq!(parse_tokens("-Z threads=6"), Some(ExplicitFrontendThreads::Count(6)));
        assert_eq!(parse_tokens("--jobs-frontend=1"), Some(ExplicitFrontendThreads::Count(1)));
        assert_eq!(parse_tokens("-Zthreads=0"), Some(ExplicitFrontendThreads::Passthrough));
        assert_eq!(parse_tokens("--jobs-frontend=0"), Some(ExplicitFrontendThreads::Passthrough));
        assert_eq!(parse_tokens("-Zthreads=4 --jobs-frontend=16"), Some(ExplicitFrontendThreads::Count(16)));
        assert_eq!(parse_tokens("--jobs-frontend=16 -Zthreads=2"), Some(ExplicitFrontendThreads::Count(2)));
    }

    #[test]
    fn explicit_rustflags_frontend_threads_respects_cargo_sources_and_precedence() {
        let dir = store::test_dir("explicit-frontend-threads");
        let proj = dir.join("proj");
        fs::create_dir_all(proj.join(".cargo")).unwrap();
        let host = "x86_64-pc-windows-msvc";
        let none_env = |_: &str| None;

        // 1. `.cargo/config.toml` `[profile.dev].rustflags` (#1459 Finding 3.1).
        let cfg_path = proj.join(".cargo/config.toml");
        let cfg_text = "[profile.dev]\nrustflags = [\"-Zunstable-options\", \"--jobs-frontend=16\"]\n".to_string();
        let texts = vec![(cfg_path.clone(), cfg_text)];
        assert_eq!(
            explicit_rustflags_frontend_threads_with(&proj, Some("build"), &[], &[], &texts, "dev", None, &[], host, none_env),
            Some(ExplicitFrontendThreads::Count(16))
        );
        // Unrelated profile does not inherit dev's profile-rustflags.
        assert_eq!(
            explicit_rustflags_frontend_threads_with(&proj, Some("build"), &[], &[], &texts, "release", None, &[], host, none_env),
            None
        );

        // 2. Target-specific config rustflags match host and cfg predicates, not unrelated targets.
        let target_cfg = vec![(
            cfg_path.clone(),
            "[target.x86_64-pc-windows-msvc]\nrustflags = [\"-Zunstable-options\", \"--jobs-frontend=16\"]\n\
             [target.aarch64-apple-darwin]\nrustflags = [\"-Zthreads=4\"]\n"
                .to_string(),
        )];
        assert_eq!(
            explicit_rustflags_frontend_threads_with(&proj, Some("build"), &[], &[], &target_cfg, "dev", None, &[], host, none_env),
            Some(ExplicitFrontendThreads::Count(16))
        );
        assert_eq!(
            explicit_rustflags_frontend_threads_with(
                &proj,
                Some("build"),
                &[],
                &[],
                &target_cfg,
                "dev",
                None,
                &[],
                "x86_64-unknown-linux-gnu",
                none_env,
            ),
            None
        );

        // 3. `CARGO_ENCODED_RUSTFLAGS` overrides `RUSTFLAGS` and config `build.rustflags`.
        let env = |name: &str| match name {
            "CARGO_ENCODED_RUSTFLAGS" => Some("-Zunstable-options\x1f--jobs-frontend=10".into()),
            "RUSTFLAGS" => Some("-Zthreads=3".into()),
            _ => None,
        };
        assert_eq!(
            explicit_rustflags_frontend_threads_with(&proj, Some("build"), &[], &[], &target_cfg, "dev", None, &[], host, env),
            Some(ExplicitFrontendThreads::Count(10))
        );

        // 4. `Cargo.toml` `[profile.dev].rustflags` (manifest profile-rustflags) overrides base RUSTFLAGS.
        let manifest_flags = vec!["-Zunstable-options".into(), "--jobs-frontend=14".into()];
        assert_eq!(
            explicit_rustflags_frontend_threads_with(
                &proj,
                Some("build"),
                &[],
                &[],
                &[],
                "dev",
                Some(&manifest_flags),
                &[],
                host,
                |n| (n == "RUSTFLAGS").then(|| "-Zthreads=2".into()),
            ),
            Some(ExplicitFrontendThreads::Count(14))
        );

        // 5. `forge rustc -- --jobs-frontend=12` overrides profile-rustflags.
        let rustc_args: Vec<String> = ["rustc", "--", "--jobs-frontend=12"].iter().map(|s| (*s).into()).collect();
        assert_eq!(
            explicit_rustflags_frontend_threads_with(
                &proj,
                Some("rustc"),
                &rustc_args,
                &[],
                &texts,
                "dev",
                None,
                &[],
                host,
                none_env,
            ),
            Some(ExplicitFrontendThreads::Count(12))
        );

        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn verbose_frontend_threads_label_reports_explicit_rustflags_without_changing_budget() {
        assert_eq!(verbose_frontend_threads_label(Some(2), None), "2");
        assert_eq!(verbose_frontend_threads_label(None, None), "1");
        assert_eq!(
            verbose_frontend_threads_label(Some(2), Some(ExplicitFrontendThreads::Count(16))),
            "16"
        );
        assert_eq!(
            verbose_frontend_threads_label(Some(2), Some(ExplicitFrontendThreads::Count(1))),
            "1"
        );
        assert_eq!(
            verbose_frontend_threads_label(Some(2), Some(ExplicitFrontendThreads::Passthrough)),
            "user"
        );
    }
}
