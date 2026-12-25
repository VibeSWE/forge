//! `forge test --fast`: every test in its own process, many at a time.
//!
//! ```text
//! forge test --fast [runner options] [cargo test options] [TESTNAME] [-- harness options]
//! ```
//!
//! 1. `forge test --no-run --message-format=json-render-diagnostics` builds
//!    the test binaries (with the Forge backend and the store, like any
//!    `forge test`) and names them on its standard output.
//! 2. `<binary> --list --format terse` lists the tests of each binary, and
//!    the same with `--ignored` tells which ones are ignored. A binary that
//!    does not answer like the standard harness (`harness = false`) is one
//!    test: itself.
//! 3. Each test runs alone, as `<binary> --exact <name> --nocapture`, in its
//!    own process group: a test that crashes, hangs or leaks a child takes
//!    nothing else with it. A pool of `-j` workers runs them.
//!
//! The binaries run as cargo runs them: with the target's `runner`, and
//! with the library directories of the build scripts in the dynamic
//! linker's path.
//!
//! Plain `forge test` is cargo's own runner, untouched. Doctests have no
//! binary to list, and are not run here.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::ffi::{OsStr, OsString};
use std::io::{IsTerminal, Read};
use std::path::{Path, PathBuf};
use std::process::{Command, ExitStatus, Stdio};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::mpsc::{self, RecvTimeoutError};
use std::sync::{Mutex, PoisonError};
use std::time::{Duration, Instant};

use crate::child;

/// The exit code when tests fail (cargo-nextest's): 101 is a build failure.
pub const FAILED_CODE: i32 = 100;

/// How long a test gets to end after the SIGTERM of a timeout.
const TIMEOUT_GRACE: Duration = Duration::from_millis(500);
/// How long the output of a test that ended may stay open (a child of the
/// test still writes) before that child is killed.
const LEAK_GRACE: Duration = Duration::from_millis(200);
/// How long a binary gets to list its tests.
const LIST_TIMEOUT: Duration = Duration::from_secs(if cfg!(test) { 2 } else { 60 });

/// The name of a binary run as one test.
const WHOLE: &str = "(the whole binary)";

const HELP: &str = "\
forge test --fast: every test in its own process, many at a time

usage: forge test --fast [runner options] [cargo test options] [TESTNAME] [-- harness options]
  -j, --test-threads <N>   tests running at once (default: the number of cores)
      --retries <N>        run a failing test up to N more times; one that then passes is FLAKY
      --timeout <SECS>     stop a test that runs longer, and count it as failed
      --minimal            show only errors and a private log path on failure
      --slow <SECS>        report a test still running after SECS (default 60)
      --fail-fast          start no more tests after the first failure (the default)
      --no-fail-fast       run every test
      --junit <PATH>       write a JUnit XML report
      --filter <SUBSTR>    only tests whose name contains SUBSTR (like TESTNAME; may repeat)
      --ignored            only the ignored tests
      --include-ignored    the ignored tests too
      --list               list the tests, do not run them
      --no-capture         run the tests one at a time, with their output as it comes
      --build-jobs <N>     cargo's -j
  cargo's options (-p, --workspace, --lib, --test, --release, --features, ...) and forge's
  (--llvm, --no-store, --power) choose what is built; `-- --skip X --exact` work as usual.

exit code: 0 when every test passed, 100 when one failed, cargo's when the build failed.
doctests are not run: use `forge test --doc`.";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Ignored {
    /// Ignored tests are not run.
    Skip,
    /// `--ignored`: nothing else is run.
    Only,
    /// `--include-ignored`.
    Include,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Options {
    pub jobs: Option<usize>,
    pub retries: u32,
    pub timeout: Option<Duration>,
    pub slow: Duration,
    pub fail_fast: bool,
    pub junit: Option<PathBuf>,
    /// A test runs when it matches one of these (or there are none)...
    pub filters: Vec<String>,
    /// ... and none of these.
    pub skips: Vec<String>,
    /// Filters are whole names.
    pub exact: bool,
    pub ignored: Ignored,
    pub list: bool,
    pub no_capture: bool,
    /// `forge <these>` compiles the tests.
    pub cargo: Vec<String>,
    /// What libtest gets after `--exact <name> --nocapture`.
    pub harness: Vec<String>,
    /// The arguments for a binary with its own harness.
    pub whole_args: Vec<String>,
    pub toolchain: Option<String>,
    pub no_run: bool,
    pub doc: bool,
    pub help: bool,
}

/// The options of cargo (and forge) whose value is the next argument.
const CARGO_VALUES: &[&str] = &[
    "-p", "--package", "--exclude", "--bin", "--example", "--test", "--bench", "-F", "--features", "--profile", "--target", "--target-dir", "-m", "--manifest-path", "--color", "--config",
    "-Z", "-C", "--lockfile-path", "--jobs", "--power", "--explain",
];

/// The options of the test harness whose value is the next argument.
const HARNESS_VALUES: &[&str] = &["--color", "--format", "--logfile", "-Z", "--shuffle-seed"];

fn seconds(flag: &str, text: &str) -> Result<Duration, String> {
    text.parse::<f64>().ok().and_then(|s| Duration::try_from_secs_f64(s).ok()).ok_or_else(|| format!("{flag}: `{text}` is not a valid duration in seconds"))
}

fn number<T: std::str::FromStr>(flag: &str, text: &str) -> Result<T, String> {
    text.parse().map_err(|_| format!("{flag}: `{text}` is not a number"))
}

/// Cargo lets short options cluster: `-qv` is `-q -v`, and the value of one
/// that takes a value ends the cluster (`-qp app` and `-qpapp` are
/// `-q -p app`). A cluster is expanded only when it starts with a flag this
/// parser reads (`-q`, `-v`, `-r`, `-h`): one that starts with an option that
/// takes a value (`-pfoo`) is already read as it is, and an unknown one is
/// Cargo's to reject.
fn expand_short_options(args: &[String]) -> Vec<String> {
    const FLAGS: &[char] = &['q', 'v', 'r', 'h'];
    const VALUES: &[char] = &['j', 'p', 'F', 'm', 'Z', 'C'];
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
        // Only a real cluster, and only one that starts with a flag.
        let mut known = chars.len() > 1 && FLAGS.contains(&chars[0]);
        let mut parts = Vec::new();
        for (k, &c) in chars.iter().enumerate() {
            if FLAGS.contains(&c) {
                parts.push(format!("-{c}"));
            } else if VALUES.contains(&c) {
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

/// Splits `forge <args>` (a `test --fast` command line) into what the
/// runner, cargo and the test binaries get.
pub fn parse(args: &[String]) -> Result<Options, String> {
    let mut o = Options {
        jobs: None,
        retries: 0,
        timeout: None,
        slow: Duration::from_secs(60),
        fail_fast: true,
        junit: None,
        filters: Vec::new(),
        skips: Vec::new(),
        exact: false,
        ignored: Ignored::Skip,
        list: false,
        no_capture: false,
        cargo: Vec::new(),
        harness: Vec::new(),
        whole_args: Vec::new(),
        toolchain: None,
        no_run: false,
        doc: false,
        help: false,
    };
    // Cargo clusters short options (`-qv`, `-qp app`): read them as the
    // separate arguments they stand for, up to `--`.
    let expanded = expand_short_options(args);
    let args = expanded.as_slice();
    let mut subcommand = false;
    let mut i = 0;
    while i < args.len() {
        let arg = args[i].as_str();
        i += 1;
        if arg == "--" {
            break;
        }
        let (flag, attached) = match arg.split_once('=') {
            Some((flag, value)) if flag.starts_with("--") => (flag, Some(value)),
            _ => (arg, None),
        };
        let first = i == 1;
        let mut value = || match attached {
            Some(value) => Ok(value.to_string()),
            None => {
                i += 1;
                args.get(i - 1).cloned().ok_or_else(|| format!("{flag} needs a value"))
            }
        };
        if attached.is_some()
            && matches!(flag, "--fast" | "--fail-fast" | "--no-fail-fast" | "--ignored" | "--include-ignored" | "--list" | "--no-capture" | "--nocapture" | "-h" | "--help")
        {
            return Err(format!("{flag} does not take a value"));
        }
        match flag {
            "--fast" => {}
            "-j" | "--test-threads" => o.jobs = Some(number(flag, &value()?)?),
            "--build-jobs" => o.cargo.extend(["--jobs".to_string(), value()?]),
            "--retries" => o.retries = number(flag, &value()?)?,
            "--timeout" => o.timeout = Some(seconds(flag, &value()?)?),
            "--slow" => o.slow = seconds(flag, &value()?)?,
            "--fail-fast" => o.fail_fast = true,
            "--no-fail-fast" => o.fail_fast = false,
            "--junit" => o.junit = Some(PathBuf::from(value()?)),
            "--filter" => o.filters.push(value()?),
            "--ignored" => o.ignored = Ignored::Only,
            "--include-ignored" => o.ignored = Ignored::Include,
            "--list" => o.list = true,
            "--no-capture" | "--nocapture" => o.no_capture = true,
            "-h" | "--help" => o.help = true,
            // The runner needs cargo's JSON.
            "--message-format" => drop(value()?),
            _ if arg.len() > 2 && arg.starts_with("-j") && arg[2..].bytes().all(|b| b.is_ascii_digit()) => o.jobs = Some(number("-j", &arg[2..])?),
            _ if first && arg.len() > 1 && arg.starts_with('+') => {
                o.toolchain = Some(arg[1..].to_string());
                o.cargo.push(arg.to_string());
            }
            _ if !arg.starts_with('-') && subcommand => o.filters.push(arg.to_string()),
            _ => {
                subcommand |= !arg.starts_with('-');
                o.no_run |= arg == "--no-run";
                o.doc |= arg == "--doc";
                o.cargo.push(arg.to_string());
                if attached.is_none() && CARGO_VALUES.contains(&arg) {
                    o.cargo.push(value()?);
                }
            }
        }
    }
    // A custom harness defines its own flags and which ones take values.
    // Keep everything after `--` in order before parsing it for libtest.
    o.whole_args.clone_from(&o.filters);
    match o.ignored {
        Ignored::Skip => {}
        Ignored::Only => o.whole_args.push("--ignored".into()),
        Ignored::Include => o.whole_args.push("--include-ignored".into()),
    }
    o.whole_args.extend_from_slice(&args[i..]);
    while i < args.len() {
        let arg = args[i].as_str();
        i += 1;
        let (flag, attached) = arg.split_once('=').map_or((arg, None), |(flag, value)| (flag, Some(value)));
        let mut value = || match attached {
            Some(value) => Ok(value.to_string()),
            None => {
                i += 1;
                args.get(i - 1).cloned().ok_or_else(|| format!("{flag} needs a value"))
            }
        };
        if attached.is_some() && matches!(flag, "--exact" | "--ignored" | "--include-ignored" | "--list" | "--nocapture" | "--no-capture" | "--show-output" | "-q" | "--quiet") {
            return Err(format!("{flag} does not take a value"));
        }
        match flag {
            "--exact" => o.exact = true,
            "--skip" => o.skips.push(value()?),
            "--ignored" => o.ignored = Ignored::Only,
            "--include-ignored" => o.ignored = Ignored::Include,
            "--list" => o.list = true,
            "--nocapture" | "--no-capture" => o.no_capture = true,
            "--test-threads" => o.jobs = Some(number(flag, &value()?)?),
            // Every test is alone in its process: nothing to show or hide.
            "--show-output" | "-q" | "--quiet" => {}
            _ if !arg.starts_with('-') => o.filters.push(arg.to_string()),
            _ => {
                o.harness.push(arg.to_string());
                if attached.is_none() && HARNESS_VALUES.contains(&arg) {
                    o.harness.push(value()?);
                }
            }
        }
    }
    if o.jobs == Some(0) {
        return Err("-j: at least one test must run at a time".into());
    }
    Ok(o)
}

/// Is this `forge test ... --fast ...`?
pub fn wanted(args: &[String]) -> bool {
    args.iter().take_while(|a| *a != "--").any(|a| a == "--fast") && matches!(crate::front::parse_cargo_args(args).subcommand.as_deref(), Some("test" | "t"))
}

// ---------------------------------------------------------------------
// The test binaries and their tests.

/// A test binary cargo built.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Binary {
    /// `package`, `package::test`, `package::bin/name`: what the user reads.
    pub id: String,
    /// The package manifest reported by cargo.
    pub manifest: PathBuf,
    pub exe: PathBuf,
    /// Cargo builds a procedural macro's own test harness for the host.
    pub proc_macro: bool,
    /// `harness = false` in Cargo.toml (`[[test]]`, `[[bench]]`, `[[bin]]`, ...).
    pub custom_harness: bool,
    /// Where cargo runs it: the package's directory.
    pub cwd: PathBuf,
    /// What cargo sets for it.
    pub env: Vec<(OsString, OsString)>,
    /// What runs it, when its target has a `runner`: a program and its
    /// first arguments.
    pub runner: Vec<String>,
}

impl Binary {
    /// The binary (through its runner), where and how cargo runs it.
    fn command(&self) -> Command {
        let mut cmd = match self.runner.split_first() {
            Some((program, args)) => {
                let mut cmd = Command::new(program);
                cmd.args(args).arg(&self.exe);
                cmd
            }
            None => Command::new(&self.exe),
        };
        cmd.current_dir(&self.cwd).envs(self.env.iter().map(|(k, v)| (k, v)));
        cmd
    }

    /// The target directory the binary is in: cargo marks it. None for a
    /// binary that is not where cargo builds.
    fn target_dir(&self) -> Option<PathBuf> {
        self.exe.ancestors().skip(1).find(|dir| dir.join("CACHEDIR.TAG").is_file()).map(Path::to_path_buf)
    }
}

/// `(name, version)` from a package id: `path+file:///work/app#0.1.0`,
/// `registry+https://...#serde@1.0.0`, or the older `app 0.1.0 (path+...)`.
fn package_of(id: &str) -> (String, String) {
    if let Some((url, fragment)) = id.rsplit_once('#') {
        if let Some((name, version)) = fragment.split_once('@') {
            return (name.to_string(), version.to_string());
        }
        let path = url.split('?').next().unwrap_or(url).trim_end_matches('/');
        return (path.rsplit('/').next().unwrap_or(path).to_string(), fragment.to_string());
    }
    let mut words = id.split(' ');
    (words.next().unwrap_or(id).to_string(), words.next().unwrap_or("").to_string())
}

/// Profile directory (`target[/<triple>]/<profile>`) for a `build-script-executed` `out_dir`.
fn profile_dir_of_out_dir(out_dir: &Path) -> Option<PathBuf> {
    if !out_dir.ends_with("out") {
        return None;
    }
    [2, 3]
        .into_iter()
        .filter_map(|n| out_dir.ancestors().nth(n))
        .find(|p| p.ends_with("build"))
        .and_then(Path::parent)
        .map(Path::to_path_buf)
}

/// Profile directory (`target[/<triple>]/<profile>`) for a compiled binary path.
fn profile_dir_of_exe(exe: &Path) -> Option<PathBuf> {
    let dir = exe.parent()?;
    let artifacts = if dir.ends_with("out") {
        [2, 3].into_iter().filter_map(|n| dir.ancestors().nth(n)).find(|p| p.ends_with("build"))
    } else {
        Some(dir).filter(|p| p.ends_with("deps") || p.ends_with("examples"))
    };
    artifacts.and_then(Path::parent).map(Path::to_path_buf)
}

fn target_has_custom_harness(doc: Option<&toml_edit::Document<String>>, kind: &str, name: &str) -> bool {
    let Some(doc) = doc else { return false };
    if matches!(kind, "lib" | "proc-macro") {
        return doc.get("lib").and_then(|t| t.get("harness")).and_then(|h| h.as_bool()) == Some(false);
    }
    if !matches!(kind, "bin" | "test" | "bench" | "example") {
        return false;
    }
    doc.get(kind)
        .and_then(|t| t.as_array_of_tables())
        .into_iter()
        .flatten()
        .any(|t| t.get("name").and_then(|n| n.as_str()) == Some(name) && t.get("harness").and_then(|h| h.as_bool()) == Some(false))
}

/// The test binaries named by cargo's JSON messages, sorted by id.
pub fn parse_artifacts(stdout: &str) -> Vec<Binary> {
    // What the build scripts set (`cargo::rustc-env=`), keyed by
    // `(package_id, profile_dir)` so host and target builds do not leak
    // across resolver-2 workspaces.
    let mut script_env = HashMap::new();
    // A package's binaries, which cargo names to its integration tests and
    // benchmarks when they run (`CARGO_BIN_EXE_<name>`), keyed the same way.
    // By name: cargo reports a binary again when forge runs it twice.
    let mut bin_exes: HashMap<(String, Option<PathBuf>), BTreeMap<OsString, OsString>> = HashMap::new();
    for line in stdout.lines().filter(|l| l.starts_with('{')) {
        let Ok(message) = serde_json::from_str::<serde_json::Value>(line) else { continue };
        if message["reason"] == "compiler-artifact"
            && message["profile"]["test"] == false
            && message["target"]["kind"].as_array().is_some_and(|kinds| kinds.iter().any(|k| k == "bin"))
            && let (Some(package_id), Some(name), Some(exe)) =
                (message["package_id"].as_str(), message["target"]["name"].as_str(), message["executable"].as_str())
        {
            // Cargo reports the copy in the profile directory itself.
            let exe = Path::new(exe);
            let profile_dir = profile_dir_of_exe(exe).or_else(|| exe.parent().map(Path::to_path_buf));
            bin_exes.entry((package_id.to_string(), profile_dir)).or_default().insert(format!("CARGO_BIN_EXE_{name}").into(), exe.into());
            continue;
        }
        if message["reason"] != "build-script-executed" {
            continue;
        }
        let Some(package_id) = message["package_id"].as_str() else { continue };
        let out_dir = message["out_dir"].as_str();
        let profile_dir = out_dir.map(Path::new).and_then(profile_dir_of_out_dir);
        let vars = script_env.entry((package_id.to_string(), profile_dir)).or_insert_with(Vec::new);
        // Cargo also sets the script's `OUT_DIR` when it runs the tests.
        if let Some(out_dir) = out_dir {
            vars.push((OsString::from("OUT_DIR"), OsString::from(out_dir)));
        }
        for pair in message["env"].as_array().into_iter().flatten() {
            if let (Some(key), Some(value)) = (pair[0].as_str(), pair[1].as_str()) {
                vars.push((OsString::from(key), OsString::from(value)));
            }
        }
    }
    let mut manifests: HashMap<PathBuf, Option<toml_edit::Document<String>>> = HashMap::new();
    let mut binaries: Vec<Binary> = Vec::new();
    for line in stdout.lines().filter(|l| l.starts_with('{')) {
        let Ok(message) = serde_json::from_str::<serde_json::Value>(line) else { continue };
        if message["reason"] != "compiler-artifact" || message["profile"]["test"] != true {
            continue;
        }
        // (A library that tests link has no executable.)
        let Some(exe) = message["executable"].as_str().map(PathBuf::from) else { continue };
        // The same binary again: forge ran cargo twice (a crate went back to LLVM).
        if binaries.iter().any(|b| b.exe == exe) {
            continue;
        }
        let package_id = message["package_id"].as_str().unwrap_or("");
        let (package, version) = package_of(package_id);
        let name = message["target"]["name"].as_str().unwrap_or("");
        let kind = message["target"]["kind"][0].as_str().unwrap_or("");
        let id = match kind {
            "test" => format!("{package}::{name}"),
            "bin" | "example" | "bench" => format!("{package}::{kind}/{name}"),
            _ => package.clone(),
        };
        let manifest = Path::new(message["manifest_path"].as_str().unwrap_or(""));
        let doc = if manifest.as_os_str().is_empty() {
            None
        } else {
            manifests
                .entry(manifest.to_path_buf())
                .or_insert_with(|| std::fs::read_to_string(manifest).ok().and_then(|s| toml_edit::Document::parse(s).ok()))
                .as_ref()
        };
        let custom_harness = target_has_custom_harness(doc, kind, name);
        let cwd = manifest.parent().filter(|dir| dir.is_dir()).map_or_else(|| PathBuf::from("."), Path::to_path_buf);
        // `1.2.3-rc.1+build`: cargo also sets its parts.
        let core = version.split('+').next().unwrap_or("");
        let (numbers, pre) = core.split_once('-').unwrap_or((core, ""));
        let mut parts = numbers.splitn(3, '.');
        let profile_dir = profile_dir_of_exe(&exe);
        // Cargo applies a build script's environment first, then sets its own
        // variables: a script cannot override them (`fill_env`).
        let mut env: Vec<(OsString, OsString)> = Vec::new();
        let vars = script_env
            .get(&(package_id.to_string(), profile_dir.clone()))
            .or_else(|| script_env.get(&(package_id.to_string(), None)));
        env.extend(vars.into_iter().flatten().cloned());
        if matches!(kind, "test" | "bench") {
            env.extend(bin_exes.get(&(package_id.to_string(), profile_dir)).into_iter().flatten().map(|(k, v)| (k.clone(), v.clone())));
        }
        env.extend([
            ("CARGO_MANIFEST_DIR".into(), cwd.clone().into_os_string()),
            ("CARGO_PKG_NAME".into(), package.into()),
            ("CARGO_PKG_VERSION_MAJOR".into(), parts.next().unwrap_or("").into()),
            ("CARGO_PKG_VERSION_MINOR".into(), parts.next().unwrap_or("").into()),
            ("CARGO_PKG_VERSION_PATCH".into(), parts.next().unwrap_or("").into()),
            ("CARGO_PKG_VERSION_PRE".into(), pre.into()),
            ("CARGO_PKG_VERSION".into(), version.into()),
        ]);
        if !manifest.as_os_str().is_empty() {
            env.push(("CARGO_MANIFEST_PATH".into(), manifest.as_os_str().to_owned()));
        }
        let proc_macro = kind == "proc-macro";
        binaries.push(Binary { id, manifest: manifest.to_path_buf(), exe, proc_macro, custom_harness, cwd, env, runner: Vec::new() });
    }
    binaries.sort_by(|a, b| (&a.id, &a.exe).cmp(&(&b.id, &b.exe)));
    binaries
}

/// The library directories the build scripts gave rustc (`cargo:
/// rustc-link-search`), from cargo's JSON messages, in their order.
pub fn parse_linked_paths(stdout: &str) -> Vec<PathBuf> {
    let mut paths: Vec<PathBuf> = Vec::new();
    for line in stdout.lines().filter(|l| l.starts_with('{')) {
        let Ok(message) = serde_json::from_str::<serde_json::Value>(line) else { continue };
        if message["reason"] != "build-script-executed" {
            continue;
        }
        for path in message["linked_paths"].as_array().into_iter().flatten().filter_map(|p| p.as_str()) {
            // `native=/dir`, or `/dir`.
            let path = match path.split_once('=') {
                Some(("native" | "crate" | "dependency" | "framework" | "all", path)) => path,
                _ => path,
            };
            if !paths.iter().any(|p| p == Path::new(path)) {
                paths.push(PathBuf::from(path));
            }
        }
    }
    paths
}

/// What Cargo calls a target: its triple, or the stem of a target
/// specification (`specs/board.json` is `board`) - the name of its
/// directory (`target/board`) and of its configuration tables
/// (`[target.board]`).
fn target_name(target: &str) -> &str {
    if target.ends_with(".json") {
        Path::new(target).file_stem().and_then(OsStr::to_str).unwrap_or(target)
    } else {
        target
    }
}

/// Cargo puts the profile directory directly below the target's name.
fn triple_of<'a>(binary: &Binary, targets: &'a [String], host: &'a str) -> &'a str {
    if binary.proc_macro || targets.is_empty() {
        return host;
    }
    let Some(dir) = binary.exe.parent() else { return host };
    let artifacts = if dir.ends_with("out") {
        // <profile>/build/<package>/<hash>/out/<test>
        dir.ancestors().nth(3).filter(|p| p.ends_with("build"))
    } else {
        Some(dir).filter(|p| p.ends_with("deps") || p.ends_with("examples"))
    };
    let triple = artifacts.and_then(Path::parent).and_then(Path::parent).and_then(Path::file_name);
    targets.iter().map(|target| target_name(target)).find(|name| triple == Some(OsStr::new(name))).unwrap_or(host)
}

/// Where the dynamic linker looks for libraries, as with cargo: what the
/// build scripts linked from the target directory (`linked`), the
/// binary's own directory, its profile's (`target/debug`, where `deps` is
/// in the layout that has one), then the toolchain's for `triple` (a
/// test may link `std` or the compiler dynamically). The inherited value of
/// the platform's search-path variable (`PATH`, `DYLD_FALLBACK_LIBRARY_PATH`
/// or `LD_LIBRARY_PATH`) is appended. On macOS without that variable, dyld's
/// usual `$HOME/lib`, `/usr/local/lib` and `/usr/lib` fallback is appended
/// instead.
fn library_path(binary: &Binary, target_dir: Option<&Path>, linked: &[PathBuf], sysroot: Option<&Path>, triple: &str) -> (&'static str, OsString) {
    let var = if cfg!(windows) {
        "PATH"
    } else if cfg!(target_os = "macos") {
        "DYLD_FALLBACK_LIBRARY_PATH"
    } else {
        "LD_LIBRARY_PATH"
    };
    let mut dirs: Vec<PathBuf> = Vec::new();
    // Like cargo, nothing from outside the target directory: a system
    // directory there would hide the libraries every other program finds.
    dirs.extend(target_dir.into_iter().flat_map(|target_dir| linked.iter().filter(move |dir| dir.starts_with(target_dir)).cloned()));
    dirs.extend(binary.exe.parent().map(Path::to_path_buf));
    // `<target>/debug`, or `<target>/<triple>/debug` in a build for a target.
    let below = target_dir.and_then(|target_dir| Some((target_dir, binary.exe.strip_prefix(target_dir).ok()?.components())));
    if let Some((target_dir, mut below)) = below
        && let Some(first) = below.next()
    {
        let mut root = target_dir.join(first);
        if first.as_os_str() == triple {
            root.extend(below.next());
        }
        if binary.exe.starts_with(root.join("examples")) {
            dirs.push(root.join("deps"));
        }
        dirs.push(root);
    }
    if let Some(sysroot) = sysroot {
        dirs.push(sysroot.join("lib/rustlib").join(triple).join("lib"));
        dirs.push(sysroot.join(if cfg!(windows) { "bin" } else { "lib" }));
    }
    match std::env::var_os(var) {
        Some(current) => dirs.extend(std::env::split_paths(&current)),
        // What dyld falls back to when the variable is not set.
        None if cfg!(target_os = "macos") => {
            dirs.extend(std::env::home_dir().map(|home| home.join("lib")));
            dirs.extend(["/usr/local/lib", "/usr/lib"].map(PathBuf::from));
        }
        None => {}
    }
    let mut seen = HashSet::new();
    dirs.retain(|dir| seen.insert(dir.clone()));
    (var, std::env::join_paths(dirs).unwrap_or_default())
}

/// `3 tests, 1 benchmark`, the last line of the standard harness's list.
fn parse_list_summary(line: &str) -> Option<(usize, usize)> {
    let count = |text: &str, word: &str| {
        let (number, name) = text.split_once(' ')?;
        (name == word || name.strip_suffix('s') == Some(word)).then(|| number.parse::<usize>().ok())?
    };
    let (tests, benchmarks) = line.split_once(", ")?;
    Some((count(tests, "test")?, count(benchmarks, "benchmark")?))
}

/// What `<binary> --list` prints, with `--format terse` or not: `name:
/// test` and `name: benchmark` lines, then, when not terse, how many there
/// are. `cargo test` runs each benchmark once as a test, so both are kept.
#[derive(Debug, PartialEq, Eq)]
pub struct Listed {
    pub tests: Vec<String>,
    /// The harness counted them: only the standard one does.
    pub counted: bool,
}

/// Reads the list of a harness; none when this is not one (a line is
/// something else, a count is wrong): the binary has its own harness,
/// which did whatever it does with arguments it does not know.
pub fn parse_list(output: &str) -> Option<Listed> {
    let mut tests = Vec::new();
    let mut benchmarks = 0;
    let mut summary = None;
    for line in output.lines().map(|line| line.trim_end_matches('\r')).filter(|line| !line.is_empty()) {
        if summary.is_some() {
            return None;
        } else if let Some(name) = line.strip_suffix(": test") {
            tests.push(name.to_string());
        } else if let Some(name) = line.strip_suffix(": benchmark") {
            tests.push(name.to_string());
            benchmarks += 1;
        } else {
            summary = Some(parse_list_summary(line)?);
        }
    }
    if summary.is_some_and(|counts| counts != (tests.len() - benchmarks, benchmarks)) {
        return None;
    }
    Some(Listed { tests, counted: summary.is_some() })
}

/// A test to run.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Case {
    /// The index of its binary.
    pub binary: usize,
    pub name: String,
    pub ignored: bool,
    /// Not a test of the standard harness, which could not list any: the
    /// binary itself, run once (`harness = false`).
    pub whole: bool,
}

enum Discovery {
    Tests(Vec<(String, bool)>),
    CustomHarness(String),
    Failed(String),
}

/// The tests of a binary, in the harness's order, each with whether it is
/// ignored. Distinguishes a custom harness (`harness = false`) from a real
/// discovery failure (spawn error, timeout, interrupt) so failures cannot be
/// hidden by filters and produce a false green.
fn list_tests(binary: &Binary) -> Discovery {
    enum ProbeErr {
        CustomHarness(String),
        Failed(String),
    }
    let list = |options: &[&str]| -> Result<Listed, ProbeErr> {
        let asked = format!("`--list{}`", options.iter().map(|o| format!(" {o}")).collect::<String>());
        let mut cmd = binary.command();
        cmd.arg("--list").args(options);
        // A runner that cannot start: the binary is run as one test, which
        // then fails with the reason instead of being left out. A missing
        // binary is a discovery failure.
        let group = start(cmd, Capture::Apart).map_err(|e| if binary.runner.is_empty() { ProbeErr::Failed(e) } else { ProbeErr::CustomHarness(e) })?;
        let ended = group.wait(Some(LIST_TIMEOUT), LIST_TIMEOUT, &mut |_| {});
        match ended.status {
            // The standard harness lists at once. Only targets declared with
            // `harness = false` fall back to running as one test when `--list`
            // times out; a standard test binary timing out stays a discovery failure.
            _ if ended.timed_out && binary.custom_harness => Err(ProbeErr::CustomHarness(format!("{asked} did not end in {}s", LIST_TIMEOUT.as_secs()))),
            _ if ended.timed_out => Err(ProbeErr::Failed(format!("{asked} did not end in {}s", LIST_TIMEOUT.as_secs()))),
            _ if ended.interrupted => Err(ProbeErr::Failed("interrupted".to_string())),
            Some(status) if status.success() => parse_list(&String::from_utf8_lossy(&ended.output))
                .ok_or_else(|| ProbeErr::CustomHarness(format!("{asked} did not print a list of tests"))),
            Some(status) => Err(ProbeErr::CustomHarness(format!(
                "{asked} ended with {}: {}",
                describe(status),
                String::from_utf8_lossy(&ended.errors).trim()
            ))),
            None => Err(ProbeErr::Failed(format!("{asked}: its exit status was lost"))),
        }
    };
    let all = match list(&["--format", "terse"]) {
        Ok(listed) => listed,
        Err(ProbeErr::CustomHarness(why)) => return Discovery::CustomHarness(why),
        Err(ProbeErr::Failed(why)) => return Discovery::Failed(why),
    };
    if all.tests.is_empty() && !all.counted {
        // Nothing printed, and a success: the standard harness of a
        // binary without tests, or any program that ignores `--list`.
        // Only the first one counts its tests when asked for the long list.
        match list(&[]) {
            Ok(long) if long.counted => return Discovery::Tests(Vec::new()),
            Ok(_) => return Discovery::CustomHarness("`--list` did not print a list of tests".to_string()),
            Err(ProbeErr::CustomHarness(why)) => return Discovery::CustomHarness(why),
            Err(ProbeErr::Failed(why)) => return Discovery::Failed(why),
        }
    }
    let ignored: HashSet<String> = match list(&["--format", "terse", "--ignored"]) {
        Ok(listed) => listed.tests.into_iter().collect(),
        Err(ProbeErr::CustomHarness(why)) => return Discovery::CustomHarness(why),
        Err(ProbeErr::Failed(why)) => return Discovery::Failed(why),
    };
    Discovery::Tests(all.tests.into_iter().map(|name| (ignored.contains(&name), name)).map(|(ignored, name)| (name, ignored)).collect())
}

/// Does the command line ask for this test?
fn selected(name: &str, ignored: bool, opts: &Options) -> bool {
    let matches = |pattern: &String| if opts.exact { name == pattern } else { name.contains(pattern.as_str()) };
    let mode = match opts.ignored {
        Ignored::Skip => !ignored,
        Ignored::Only => ignored,
        Ignored::Include => true,
    };
    mode && (opts.filters.is_empty() || opts.filters.iter().any(matches)) && !opts.skips.iter().any(matches)
}

/// Calls `work` on every item, `jobs` at a time. The results keep the
/// order of the items.
fn parallel<T: Sync, R: Send>(items: &[T], jobs: usize, work: impl Fn(&T) -> R + Sync) -> Vec<R> {
    let mut results: Vec<Option<R>> = items.iter().map(|_| None).collect();
    let next = AtomicUsize::new(0);
    std::thread::scope(|scope| {
        let workers: Vec<_> = (0..jobs.clamp(1, items.len().max(1)))
            .map(|_| {
                scope.spawn(|| {
                    let mut done = Vec::new();
                    loop {
                        let index = next.fetch_add(1, Ordering::Relaxed);
                        let Some(item) = items.get(index) else { break };
                        done.push((index, work(item)));
                    }
                    done
                })
            })
            .collect();
        for worker in workers {
            // A panic in `work` is this function's too: no result may be missing.
            for (index, result) in worker.join().unwrap_or_else(|panic| std::panic::resume_unwind(panic)) {
                results[index] = Some(result);
            }
        }
    });
    results.into_iter().flatten().collect()
}

// ---------------------------------------------------------------------
// Running one test.

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Outcome {
    Passed,
    /// With why: an exit code, a signal, or what kept it from starting.
    Failed(String),
    TimedOut,
}

/// One run of one test.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Attempt {
    pub outcome: Outcome,
    pub duration: Duration,
    /// What it wrote, standard output and error together.
    pub output: Vec<u8>,
}

fn describe(status: ExitStatus) -> String {
    if let Some(code) = status.code() {
        return format!("exit code {code}");
    }
    #[cfg(unix)]
    if let Some(signal) = std::os::unix::process::ExitStatusExt::signal(&status) {
        let name = match signal {
            libc::SIGABRT => " (SIGABRT)",
            libc::SIGBUS => " (SIGBUS)",
            libc::SIGILL => " (SIGILL)",
            libc::SIGKILL => " (SIGKILL)",
            libc::SIGSEGV => " (SIGSEGV)",
            libc::SIGTERM => " (SIGTERM)",
            libc::SIGTRAP => " (SIGTRAP)",
            _ => "",
        };
        return format!("signal {signal}{name}");
    }
    "an unknown status".to_string()
}

/// What becomes of the output of a command.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Capture {
    /// It goes where the runner's does.
    No,
    /// One pipe for both: the output reads as it would in a terminal.
    Together,
    /// Standard output and standard error, each on its own.
    Apart,
}

/// A command that runs, in its own process group.
struct Running {
    group: child::Group,
    start: Instant,
    /// What was read from each pipe (by index), once it ended.
    outputs: mpsc::Receiver<(usize, Vec<u8>)>,
    pipes: usize,
}

/// How a command ended.
struct Ended {
    /// None when it was lost, or when the command was stopped.
    status: Option<ExitStatus>,
    timed_out: bool,
    interrupted: bool,
    duration: Duration,
    /// Standard output, or everything with [`Capture::Together`].
    output: Vec<u8>,
    /// Standard error with [`Capture::Apart`].
    errors: Vec<u8>,
}

/// Starts `cmd`. An error says what kept it from starting.
fn start(mut cmd: Command, capture: Capture) -> Result<Running, String> {
    let start = Instant::now();
    cmd.stdin(Stdio::null());
    let mut readers = Vec::new();
    let pipes = || std::io::pipe().map_err(|e| format!("cannot create a pipe: {e}"));
    match capture {
        Capture::No => {}
        Capture::Together => {
            let (reader, writer) = pipes()?;
            cmd.stdout(writer.try_clone().map_err(|e| format!("cannot create a pipe: {e}"))?).stderr(writer);
            readers.push(reader);
        }
        Capture::Apart => {
            let ((out_reader, out), (err_reader, err)) = (pipes()?, pipes()?);
            cmd.stdout(out).stderr(err);
            readers.extend([out_reader, err_reader]);
        }
    }
    let spawned = child::Group::spawn(&mut cmd);
    // The command holds the pipes' other ends: the output would never end.
    drop(cmd);
    let group = spawned.map_err(|e| format!("cannot start: {e}"))?;
    let (sender, outputs) = mpsc::channel();
    let pipes = readers.len();
    for (index, mut reader) in readers.into_iter().enumerate() {
        let sender = sender.clone();
        std::thread::spawn(move || {
            let mut output = Vec::new();
            let _ = reader.read_to_end(&mut output);
            let _ = sender.send((index, output));
        });
    }
    Ok(Running { group, start, outputs, pipes })
}

impl Running {
    /// Waits for the command's end, or stops it at `timeout` and when the
    /// user interrupts. `slow` is called once if it still runs after
    /// `slow_after`. A timeout or interrupt stops the entire group.
    fn wait(mut self, timeout: Option<Duration>, slow_after: Duration, slow: &mut dyn FnMut(Duration)) -> Ended {
        let mut outputs: [Option<Vec<u8>>; 2] = [None, None];
        let mut missing = self.pipes;
        let mut slow_due = Some(slow_after);
        let mut pause = Duration::from_micros(100);
        let (mut timed_out, mut interrupted) = (false, false);
        // (The leader is not reaped here: its group can still be signalled.)
        while !self.group.leader_exited() {
            let elapsed = self.start.elapsed();
            interrupted = child::interrupted();
            timed_out = !interrupted && timeout.is_some_and(|limit| elapsed >= limit);
            if interrupted || timed_out {
                let _ = self.group.stop(TIMEOUT_GRACE);
                break;
            }
            if slow_due.is_some_and(|due| elapsed >= due) {
                slow_due = None;
                slow(elapsed);
            }
            let next = [timeout, slow_due].into_iter().flatten().map(|at| at.saturating_sub(elapsed)).min();
            let wait = next.map_or(Duration::from_millis(50), |next| next.min(Duration::from_millis(50)));
            if missing > 0 {
                // The output ends when the command does: no need to poll for it.
                match self.outputs.recv_timeout(wait) {
                    Ok((index, bytes)) => {
                        outputs[index] = Some(bytes);
                        missing -= 1;
                    }
                    Err(RecvTimeoutError::Timeout) => {}
                    Err(RecvTimeoutError::Disconnected) => missing = 0,
                }
            } else {
                std::thread::sleep(pause.min(wait));
                pause = (pause * 2).min(Duration::from_millis(5));
            }
        }
        let duration = self.start.elapsed();
        let mut receive = |missing: &mut usize, patience: Duration| {
            let deadline = Instant::now() + patience;
            while *missing > 0 {
                match self.outputs.recv_timeout(deadline.saturating_duration_since(Instant::now())) {
                    Ok((index, bytes)) => {
                        outputs[index] = Some(bytes);
                        *missing -= 1;
                    }
                    Err(_) => break,
                }
            }
        };
        // The command is over, its output may not be: something it started
        // still holds the pipe, and gets a moment to finish.
        receive(&mut missing, LEAK_GRACE);
        // The build runs separately. A test binary owns even quiet children
        // it leaked on success, unlike a watch step that can start a linker.
        let status = if timed_out || interrupted { None } else { self.group.stop(LEAK_GRACE).ok() };
        receive(&mut missing, Duration::from_secs(2));
        let [output, errors] = outputs.map(Option::unwrap_or_default);
        Ended { status, timed_out, interrupted, duration, output, errors }
    }

    fn attempt(self, timeout: Option<Duration>, slow_after: Duration, slow: &mut dyn FnMut(Duration)) -> Attempt {
        let ended = self.wait(timeout, slow_after, slow);
        let outcome = match ended.status {
            _ if ended.timed_out => Outcome::TimedOut,
            _ if ended.interrupted => Outcome::Failed("interrupted".to_string()),
            Some(status) if status.success() => Outcome::Passed,
            Some(status) => Outcome::Failed(describe(status)),
            None => Outcome::Failed("its exit status was lost".to_string()),
        };
        Attempt { outcome, duration: ended.duration, output: ended.output }
    }
}

/// The run of a command that [`start`] started, or could not.
fn finish(started: Result<Running, String>, timeout: Option<Duration>, slow_after: Duration, slow: &mut dyn FnMut(Duration)) -> Attempt {
    match started {
        Ok(running) => running.attempt(timeout, slow_after, slow),
        Err(why) => Attempt { outcome: Outcome::Failed(why), duration: Duration::ZERO, output: Vec::new() },
    }
}

/// Runs `cmd` to its end, or to `timeout`.
#[cfg(all(test, unix))]
fn run_once(cmd: Command, capture: bool, timeout: Option<Duration>, slow_after: Duration, slow: &mut dyn FnMut(Duration)) -> Attempt {
    finish(start(cmd, if capture { Capture::Together } else { Capture::No }), timeout, slow_after, slow)
}

// ---------------------------------------------------------------------
// Running them all.

/// What the workers report.
#[derive(Debug)]
pub enum Event {
    /// A test (by index) is still running after this long.
    Slow(usize, Duration),
    /// A run (the first is 1) of a test (by index) ended; `retrying`: it
    /// failed and runs again.
    Ran { case: usize, run: u32, attempt: Attempt, retrying: bool },
}

fn test_command(binary: &Binary, case: &Case, opts: &Options) -> Command {
    let mut cmd = binary.command();
    if case.whole {
        cmd.args(&opts.whole_args);
        return cmd;
    }
    cmd.args(["--exact", &case.name, "--nocapture"]);
    if case.ignored {
        cmd.arg("--ignored");
    }
    cmd.args(&opts.harness);
    cmd
}

/// Runs `cases`, `jobs` at a time. `report` sees every event as it
/// happens, on the calling thread. Returns the runs of each case: none for
/// a test that was not started (a failure with `--fail-fast`, an interrupt).
pub fn execute(binaries: &[Binary], cases: &[Case], opts: &Options, jobs: usize, report: &mut dyn FnMut(&Event)) -> Vec<Vec<Attempt>> {
    let next = AtomicUsize::new(0);
    // Whether the run is over (`--fail-fast`). A test or a retry is only
    // started with this lock held, and a failure only ends the run with it
    // held: once it did, no worker starts anything.
    let stopped = Mutex::new(false);
    let mut runs: Vec<Vec<Attempt>> = cases.iter().map(|_| Vec::new()).collect();
    let (events, inbox) = mpsc::channel();
    std::thread::scope(|scope| {
        for _ in 0..jobs.clamp(1, cases.len().max(1)) {
            let events = events.clone();
            let (next, stopped) = (&next, &stopped);
            scope.spawn(move || {
                let capture = if opts.no_capture { Capture::No } else { Capture::Together };
                let begin = |case: &Case| start(test_command(&binaries[case.binary], case, opts), capture);
                loop {
                    let (index, case, mut started) = {
                        let stopped = stopped.lock().unwrap_or_else(PoisonError::into_inner);
                        if *stopped || child::interrupted() {
                            return;
                        }
                        let index = next.fetch_add(1, Ordering::SeqCst);
                        let Some(case) = cases.get(index) else { return };
                        (index, case, begin(case))
                    };
                    for run in 0..=opts.retries {
                        let attempt = finish(started, opts.timeout, opts.slow, &mut |elapsed| drop(events.send(Event::Slow(index, elapsed))));
                        if child::interrupted() {
                            return;
                        }
                        let again = if attempt.outcome == Outcome::Passed {
                            None
                        } else {
                            let mut stopped = stopped.lock().unwrap_or_else(PoisonError::into_inner);
                            if run < opts.retries && !*stopped {
                                Some(begin(case))
                            } else {
                                *stopped |= opts.fail_fast;
                                None
                            }
                        };
                        let _ = events.send(Event::Ran { case: index, run: run + 1, attempt, retrying: again.is_some() });
                        match again {
                            Some(retry) => started = retry,
                            None => break,
                        }
                    }
                }
            });
        }
        drop(events);
        for event in inbox {
            report(&event);
            if let Event::Ran { case, attempt, .. } = event {
                runs[case].push(attempt);
            }
        }
    });
    runs
}

/// How a test ended, all runs considered.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Verdict {
    Passed,
    /// Passed after failing.
    Flaky,
    Failed,
    TimedOut,
    NotRun,
}

pub fn verdict(runs: &[Attempt]) -> Verdict {
    match runs.last().map(|last| &last.outcome) {
        None => Verdict::NotRun,
        Some(Outcome::Passed) if runs.len() > 1 => Verdict::Flaky,
        Some(Outcome::Passed) => Verdict::Passed,
        Some(Outcome::Failed(_)) => Verdict::Failed,
        Some(Outcome::TimedOut) => Verdict::TimedOut,
    }
}

// ---------------------------------------------------------------------
// What the user reads.

struct Printer {
    color: bool,
}

impl Printer {
    fn new() -> Printer {
        Printer { color: std::io::stderr().is_terminal() && std::env::var_os("NO_COLOR").is_none() }
    }

    /// `        PASS [   0.004s] app::tests adds`.
    fn line(&self, label: &str, color: &str, time: &str, what: &str) {
        eprintln!("{} {time}{what}", self.paint(&format!("{label:>12}"), color));
    }

    fn paint(&self, text: &str, color: &str) -> String {
        if self.color { format!("\x1b[{color}m{text}\x1b[0m") } else { text.to_string() }
    }
}

const GREEN: &str = "1;32";
const RED: &str = "1;31";
const YELLOW: &str = "1;33";

fn bracket(duration: Duration) -> String {
    format!("[{:>8.3}s] ", duration.as_secs_f64())
}

fn attempt_label(attempt: &Attempt) -> (&'static str, &'static str) {
    match attempt.outcome {
        Outcome::Passed => ("PASS", GREEN),
        Outcome::Failed(_) => ("FAIL", RED),
        Outcome::TimedOut => ("TIMEOUT", RED),
    }
}

/// `--- app::tests adds: exit code 101 ---`, what the test wrote, `---`.
fn failure_text(what: &str, attempt: &Attempt) -> String {
    let why = match &attempt.outcome {
        Outcome::Failed(why) => why.as_str(),
        Outcome::TimedOut => "timed out",
        Outcome::Passed => "passed",
    };
    let output = String::from_utf8_lossy(&attempt.output);
    // (The harness starts with an empty line.)
    let output = output.trim_start_matches(['\r', '\n']);
    let newline = if output.is_empty() || output.ends_with('\n') { "" } else { "\n" };
    format!("--- {what}: {why} ---\n{output}{newline}---")
}

/// The counts of a run.
#[derive(Debug, Default, PartialEq, Eq)]
pub struct Tally {
    pub passed: usize,
    pub flaky: usize,
    pub failed: usize,
    pub timed_out: usize,
    pub not_run: usize,
}

impl Tally {
    pub fn of(runs: &[Vec<Attempt>]) -> Tally {
        let mut tally = Tally::default();
        for runs in runs {
            match verdict(runs) {
                Verdict::Passed => tally.passed += 1,
                Verdict::Flaky => {
                    tally.passed += 1;
                    tally.flaky += 1;
                }
                Verdict::Failed => tally.failed += 1,
                Verdict::TimedOut => {
                    tally.failed += 1;
                    tally.timed_out += 1;
                }
                Verdict::NotRun => tally.not_run += 1,
            }
        }
        tally
    }

    /// `5 tests run: 4 passed (1 flaky), 1 failed (1 timed out), 2 not run, 3 skipped`.
    pub fn summary(&self, skipped: usize) -> String {
        let run = self.passed + self.failed;
        let mut text = format!("{run} test{} run: {} passed", if run == 1 { "" } else { "s" }, self.passed);
        if self.flaky > 0 {
            text += &format!(" ({} flaky)", self.flaky);
        }
        if self.failed > 0 {
            text += &format!(", {} failed", self.failed);
        }
        if self.timed_out > 0 {
            text += &format!(" ({} timed out)", self.timed_out);
        }
        if self.not_run > 0 {
            text += &format!(", {} not run", self.not_run);
        }
        if skipped > 0 {
            text += &format!(", {skipped} skipped");
        }
        text
    }
}

/// Text for an XML attribute or element: escaped, without the terminal's
/// escape sequences or the characters XML 1.0 has no way to write.
fn xml_text(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut chars = text.chars().peekable();
    while let Some(c) = chars.next() {
        match c {
            '\x1b' => {
                if chars.next_if_eq(&'[').is_some() {
                    for c in chars.by_ref() {
                        if ('@'..='~').contains(&c) {
                            break;
                        }
                    }
                }
            }
            '&' => out += "&amp;",
            '<' => out += "&lt;",
            '>' => out += "&gt;",
            '"' => out += "&quot;",
            '\t' | '\n' | '\r' => out.push(c),
            c if c < ' ' || matches!(c, '\u{fffe}' | '\u{ffff}') => {}
            c => out.push(c),
        }
    }
    out
}

/// The JUnit XML report: one suite per binary; `skipped` are the tests
/// (binary index, name) the command line left out.
pub fn junit(binaries: &[Binary], cases: &[Case], runs: &[Vec<Attempt>], skipped: &[(usize, String)], elapsed: Duration) -> String {
    let time = |d: Duration| format!("{:.3}", d.as_secs_f64());
    let failure = |tag: &str, attempt: &Attempt| {
        let (message, kind) = match &attempt.outcome {
            Outcome::Failed(why) => (why.as_str(), "failure"),
            Outcome::TimedOut => ("timed out", "timeout"),
            Outcome::Passed => ("passed", "passed"),
        };
        format!("            <{tag} message=\"{}\" type=\"{kind}\" time=\"{}\">{}</{tag}>\n", xml_text(message), time(attempt.duration), xml_text(&String::from_utf8_lossy(&attempt.output)))
    };
    let mut suites = String::new();
    let (mut tests, mut failures) = (0, 0);
    for (index, binary) in binaries.iter().enumerate() {
        let mut body = String::new();
        let (mut suite_tests, mut suite_failures, mut suite_skipped, mut suite_time) = (0, 0, 0, Duration::ZERO);
        for (case, runs) in cases.iter().zip(runs).filter(|(case, runs)| case.binary == index && !runs.is_empty()) {
            let (last, earlier) = runs.split_last().expect("not empty");
            suite_tests += 1;
            suite_time += runs.iter().map(|a| a.duration).sum::<Duration>();
            body += &format!("        <testcase name=\"{}\" classname=\"{}\" time=\"{}\"", xml_text(&case.name), xml_text(&binary.id), time(last.duration));
            if runs.len() == 1 && last.outcome == Outcome::Passed {
                body += "/>\n";
                continue;
            }
            body += ">\n";
            if last.outcome == Outcome::Passed {
                // Maven Surefire's names for runs that did not decide.
                earlier.iter().for_each(|attempt| body += &failure("flakyFailure", attempt));
            } else {
                suite_failures += 1;
                body += &failure("failure", last);
                earlier.iter().for_each(|attempt| body += &failure("rerunFailure", attempt));
            }
            body += "        </testcase>\n";
        }
        for (_, name) in skipped.iter().filter(|(binary, _)| *binary == index) {
            suite_tests += 1;
            suite_skipped += 1;
            body += &format!("        <testcase name=\"{}\" classname=\"{}\" time=\"0.000\">\n            <skipped/>\n        </testcase>\n", xml_text(name), xml_text(&binary.id));
        }
        if suite_tests == 0 {
            continue;
        }
        tests += suite_tests;
        failures += suite_failures;
        suites += &format!(
            "    <testsuite name=\"{}\" tests=\"{suite_tests}\" failures=\"{suite_failures}\" errors=\"0\" skipped=\"{suite_skipped}\" time=\"{}\">\n{body}    </testsuite>\n",
            xml_text(&binary.id),
            time(suite_time)
        );
    }
    format!("<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n<testsuites name=\"forge-test\" tests=\"{tests}\" failures=\"{failures}\" errors=\"0\" time=\"{}\">\n{suites}</testsuites>\n", time(elapsed))
}

/// Builds the test binaries. Cargo's JSON messages, or the exit code of a
/// build that failed.
fn compile(opts: &Options) -> Result<String, i32> {
    let run = || -> std::io::Result<(ExitStatus, String)> {
        let mut cmd = Command::new(std::env::current_exe()?);
        cmd.args(&opts.cargo).args(["--no-run", "--message-format=json-render-diagnostics"]).stdout(Stdio::piped());
        let mut child = cmd.spawn()?;
        let mut stdout = Vec::new();
        if let Some(mut pipe) = child.stdout.take() {
            pipe.read_to_end(&mut stdout)?;
        }
        Ok((child.wait()?, String::from_utf8_lossy(&stdout).into_owned()))
    };
    match run() {
        Ok((status, stdout)) if status.success() => Ok(stdout),
        Ok((status, _)) => Err(status.code().unwrap_or(101)),
        Err(e) => {
            eprintln!("forge test --fast: cannot build the tests: {e}");
            Err(101)
        }
    }
}

/// `forge <args>`, a `test --fast` command line. Returns the exit code.
pub fn run(args: &[String]) -> i32 {
    let opts = match parse(args) {
        Ok(opts) => opts,
        Err(e) => {
            eprintln!("forge test --fast: {e}");
            return 2;
        }
    };
    if opts.help {
        println!("{HELP}");
        return 0;
    }
    if opts.doc {
        eprintln!("forge test --fast: doctests have no test binary; run them with `forge test --doc`");
        return 2;
    }
    if opts.no_run {
        // Nothing to run: this is `forge test --no-run`.
        return crate::front::cargo(&opts.cargo);
    }
    let parsed = crate::front::parse_cargo_args(&opts.cargo);
    let cwd = crate::front::invocation_dir(&parsed);
    let start = Instant::now();
    let (built, toolchain) = std::thread::scope(|scope| {
        let toolchain = scope.spawn(|| crate::front::find_toolchain_in(opts.toolchain.as_deref(), &cwd).ok());
        (compile(&opts), toolchain.join().ok().flatten())
    });
    let (mut binaries, linked) = match built {
        Ok(stdout) => (parse_artifacts(&stdout), parse_linked_paths(&stdout)),
        Err(code) => return code,
    };
    // As cargo runs them: with the libraries of their target, and through
    // its runner.
    let targets = toolchain.as_ref().map_or_else(|| parsed.targets.clone(), |tc| crate::front::build_targets(&parsed, tc));
    let host = toolchain.as_ref().map_or("", |tc| tc.host());
    let mut runners: HashMap<&str, Vec<String>> = HashMap::new();
    // Cargo's `[env]`: like cargo, only what is not set already, unless forced.
    let config_env: Vec<(OsString, OsString)> = match crate::front::config_env(&parsed, toolchain.as_ref()) {
        Ok(vars) => vars.into_iter().filter(|(name, _, force)| *force || std::env::var_os(name).is_none()).map(|(name, value, _)| (name.into(), value.into())).collect(),
        Err(e) => {
            eprintln!("forge test --fast: cannot read cargo's [env], tests run without it: {e}");
            Vec::new()
        }
    };
    // `CARGO` and the package's metadata (`CARGO_PKG_AUTHORS`, ...), as cargo sets them.
    let mut package_env = HashMap::new();
    for binary in &mut binaries {
        // First: what cargo sets itself wins over the configuration.
        binary.env.splice(0..0, config_env.iter().cloned());
        if let Some(tc) = &toolchain {
            binary.env.push(("CARGO".into(), tc.cargo_path().as_os_str().to_owned()));
            // One metadata query covers every member of this binary's workspace.
            if !package_env.contains_key(&binary.manifest) {
                package_env.extend(crate::front::package_env(&parsed, tc, &binary.manifest));
            }
            let vars = package_env.entry(binary.manifest.clone()).or_default();
            binary.env.extend(vars.iter().map(|(k, v)| (k.into(), v.into())));
        }
        let triple = triple_of(binary, &targets, host);
        let (var, value) = library_path(binary, binary.target_dir().as_deref(), &linked, toolchain.as_ref().map(|tc| tc.sysroot()), triple);
        binary.env.push((var.into(), value));
        binary.runner = match runners.get(triple) {
            Some(runner) => runner.clone(),
            None => {
                let runner = match crate::front::target_runner(&parsed, toolchain.as_ref(), triple) {
                    Ok(runner) => runner.unwrap_or_default(),
                    Err(e) => {
                        eprintln!("forge test --fast: cannot read the runner of {triple}, its tests run without one: {e}");
                        Vec::new()
                    }
                };
                runners.entry(triple).or_insert(runner).clone()
            }
        };
    }
    let printer = Printer::new();
    let cores = std::thread::available_parallelism().map_or(1, usize::from);
    let jobs = if opts.no_capture { 1 } else { opts.jobs.unwrap_or(cores) };
    child::catch_interrupts();
    child::set_busy(true);

    let mut cases = Vec::new();
    let mut skipped = Vec::new();
    let mut discovery_failed = false;
    for (index, listed) in parallel(&binaries, opts.jobs.unwrap_or(cores), list_tests).into_iter().enumerate() {
        match listed {
            Discovery::Tests(tests) => {
                for (name, ignored) in tests {
                    if selected(&name, ignored, &opts) {
                        cases.push(Case { binary: index, name, ignored, whole: false });
                    } else {
                        skipped.push((index, name));
                    }
                }
            }
            // Its own harness (`harness = false`): one test, the binary.
            // Like `cargo test`, it runs whatever the filters: it gets them
            // as arguments and decides itself (see `test_command`).
            Discovery::CustomHarness(e) => {
                eprintln!("forge test --fast: {} is run as one test, it does not list its own: {e}", binaries[index].id);
                cases.push(Case { binary: index, name: WHOLE.to_string(), ignored: false, whole: true });
            }
            Discovery::Failed(e) => {
                if !child::interrupted() {
                    eprintln!("forge test --fast: failed to list tests in {}: {e}", binaries[index].id);
                }
                discovery_failed = true;
            }
        }
    }
    if child::interrupted() {
        return child::interrupted_code();
    }
    if discovery_failed {
        return 101;
    }
    let name = |case: &Case| format!("{} {}", binaries[case.binary].id, case.name);
    if opts.list {
        for case in &cases {
            println!("{}", name(case));
        }
        return 0;
    }
    let plural = |n: usize, word: &str| format!("{n} {word}{}", if n == 1 { "" } else { "s" });
    let ies = |n: usize| format!("{n} binar{}", if n == 1 { "y" } else { "ies" });
    let mut starting = format!("{} in {}", plural(cases.len(), "test"), ies(binaries.len()));
    if !skipped.is_empty() {
        starting += &format!(" ({} skipped)", skipped.len());
    }
    printer.line("Starting", GREEN, "", &format!("{starting}, {jobs} at a time"));

    let run_start = Instant::now();
    let mut slow = HashSet::new();
    let runs = execute(&binaries, &cases, &opts, jobs, &mut |event| match event {
        Event::Slow(case, elapsed) => {
            slow.insert(*case);
            printer.line("SLOW", YELLOW, &format!("[>{:>7.3}s] ", elapsed.as_secs_f64()), &name(&cases[*case]));
        }
        Event::Ran { case, run, attempt, retrying } => {
            let what = name(&cases[*case]);
            let (label, color) = attempt_label(attempt);
            let (label, color) = match &attempt.outcome {
                Outcome::Passed if *run > 1 => (format!("FLAKY {run}/{}", opts.retries as u64 + 1), YELLOW),
                Outcome::TimedOut if *retrying => (format!("TRY {run} TMT"), YELLOW),
                Outcome::Failed(_) if *retrying => (format!("TRY {run} FAIL"), YELLOW),
                _ => (label.to_string(), color),
            };
            printer.line(&label, color, &bracket(attempt.duration), &what);
            if attempt.outcome != Outcome::Passed && !opts.no_capture {
                eprintln!("{}", failure_text(&what, attempt));
            }
        }
    });
    child::set_busy(false);

    let tally = Tally::of(&runs);
    eprintln!("------------");
    let color = if tally.failed > 0 { RED } else { GREEN };
    let mut summary = tally.summary(skipped.len());
    if !slow.is_empty() {
        summary += &format!(", {} slow", slow.len());
    }
    printer.line("Summary", color, &bracket(run_start.elapsed()), &summary);
    for (case, runs) in cases.iter().zip(&runs) {
        match (verdict(runs), runs.last()) {
            (Verdict::Flaky, Some(last)) => printer.line(&format!("FLAKY {}/{}", runs.len(), opts.retries as u64 + 1), YELLOW, &bracket(last.duration), &name(case)),
            (Verdict::Failed | Verdict::TimedOut, Some(last)) => printer.line(attempt_label(last).0, RED, &bracket(last.duration), &name(case)),
            _ => {}
        }
    }
    if let Some(path) = &opts.junit {
        let report = junit(&binaries, &cases, &runs, &skipped, start.elapsed());
        let written = path.parent().filter(|dir| !dir.as_os_str().is_empty()).map_or(Ok(()), std::fs::create_dir_all).and_then(|()| std::fs::write(path, report));
        if let Err(e) = written {
            eprintln!("forge test --fast: cannot write {}: {e}", path.display());
            return 1;
        }
    }
    if child::interrupted() {
        child::interrupted_code()
    } else if tally.failed > 0 {
        FAILED_CODE
    } else {
        0
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::private_tmp::PrivateDir;

    fn args(list: &[&str]) -> Vec<String> {
        list.iter().map(|s| s.to_string()).collect()
    }

    fn options(list: &[&str]) -> Options {
        parse(&args(list)).unwrap()
    }

    #[test]
    fn the_command_line_is_split_three_ways() {
        let o = options(&["test", "--fast"]);
        assert_eq!(o.cargo, ["test"]);
        assert_eq!((o.jobs, o.retries, o.timeout, o.fail_fast, o.ignored, o.list, o.no_capture), (None, 0, None, true, Ignored::Skip, false, false));
        assert!(o.filters.is_empty() && o.harness.is_empty() && o.junit.is_none() && !o.no_run && !o.doc);

        let o = options(&[
            "+nightly", "--color", "always", "test", "--fast", "-j", "4", "--retries=2", "--timeout", "1.5", "--no-fail-fast", "--junit", "out/report.xml", "--filter", "parse", "--include-ignored",
            "-p", "app", "--release", "--features=a,b", "--llvm", "--build-jobs", "3", "adds", "--", "--skip", "slow", "--exact", "other", "--color", "never", "-Zunstable-options",
        ]);
        assert_eq!(o.toolchain.as_deref(), Some("nightly"));
        assert_eq!(o.cargo, ["+nightly", "--color", "always", "test", "-p", "app", "--release", "--features=a,b", "--llvm", "--jobs", "3"]);
        assert_eq!((o.jobs, o.retries, o.timeout, o.fail_fast, o.ignored), (Some(4), 2, Some(Duration::from_millis(1500)), false, Ignored::Include));
        assert_eq!(o.junit, Some(PathBuf::from("out/report.xml")));
        assert_eq!((o.filters, o.skips, o.exact), (args(&["parse", "adds", "other"]), args(&["slow"]), true));
        assert_eq!(o.harness, ["--color", "never", "-Zunstable-options"]);

        // A value that looks like a test name is not one.
        let o = options(&["test", "--fast", "-m", "../other project/Cargo.toml", "chosen_case"]);
        assert_eq!(o.cargo, ["test", "-m", "../other project/Cargo.toml"]);
        assert_eq!(o.filters, ["chosen_case"]);

        let o = options(&["t", "--fast", "--test", "it", "--package", "app", "-j8", "--list", "--no-capture", "--ignored", "--fail-fast", "--message-format", "json"]);
        assert_eq!(o.cargo, ["t", "--test", "it", "--package", "app"]);
        assert_eq!((o.jobs, o.list, o.no_capture, o.ignored, o.fail_fast), (Some(8), true, true, Ignored::Only, true));
        assert!(o.filters.is_empty());

        let o = options(&["test", "--fast", "--", "--test-threads=2", "--nocapture", "--ignored", "--show-output", "name"]);
        assert_eq!((o.jobs, o.no_capture, o.ignored, o.filters, o.harness.len()), (Some(2), true, Ignored::Only, args(&["name"]), 0));

        assert!(options(&["test", "--fast", "--no-run"]).no_run);
        assert!(options(&["test", "--fast", "--doc"]).doc);
        for bad in [&["test", "--fast", "-j"][..], &["test", "--fast", "-j", "many"], &["test", "--fast", "-j", "0"], &["test", "--fast", "--timeout", "-1"], &["test", "--fast", "--retries", "x"]] {
            assert!(parse(&args(bad)).is_err(), "{bad:?}");
        }
    }

    #[test]
    fn clustered_short_options_mean_what_they_mean_in_cargo() {
        // `cargo build -qp app` is `cargo build -q -p app` (checked against
        // Cargo: it reports the package spec error for both forms). This
        // parser used to pass `-qp` to Cargo but take `app` for a test name.
        // Table: argv after `test --fast` -> Cargo's argv, filters, test threads.
        type Case<'a> = (&'a [&'a str], &'a [&'a str], &'a [&'a str], Option<usize>);
        let table: &[Case] = &[
            (&["-qv"], &["test", "-q", "-v"], &[], None),
            (&["-qr"], &["test", "-q", "-r"], &[], None),
            (&["-qp", "app"], &["test", "-q", "-p", "app"], &[], None),
            (&["-qpapp"], &["test", "-q", "-p", "app"], &[], None),
            (&["-qF", "serde", "adds"], &["test", "-q", "-F", "serde"], &["adds"], None),
            (&["-qm", "../app/Cargo.toml"], &["test", "-q", "-m", "../app/Cargo.toml"], &[], None),
            // The value of one that takes a value ends the cluster, and -j is
            // this runner's (test threads), like a leading -j4.
            (&["-qj4"], &["test", "-q"], &[], Some(4)),
            (&["-qj", "4"], &["test", "-q"], &[], Some(4)),
            (&["-qj=4"], &["test", "-q"], &[], Some(4)),
            (&["-qp=app"], &["test", "-q", "-p", "app"], &[], None),
            (&["-qF=serde"], &["test", "-q", "-F", "serde"], &[], None),
            // A cluster that starts with one that takes a value is its value.
            (&["-papp"], &["test", "-papp"], &[], None),
            (&["-pqv"], &["test", "-pqv"], &[], None),
            // Unknown short options stay Cargo's to reject, as they are.
            (&["-qx"], &["test", "-qx"], &[], None),
        ];
        for (argv, cargo, filters, jobs) in table {
            let mut list = vec!["test", "--fast"];
            list.extend_from_slice(argv);
            let o = options(&list);
            let got_cargo: Vec<&str> = o.cargo.iter().map(String::as_str).collect();
            let got_filters: Vec<&str> = o.filters.iter().map(String::as_str).collect();
            assert_eq!((got_cargo.as_slice(), got_filters.as_slice(), o.jobs), (*cargo, *filters, *jobs), "{argv:?}");
        }
        // A cluster that ends in an option taking a value needs one.
        for bad in [&["-qj"][..], &["-qF"]] {
            let mut list = vec!["test", "--fast"];
            list.extend_from_slice(bad);
            assert!(parse(&args(&list)).is_err(), "{bad:?}");
        }
        // `--` ends the expansion: what follows is the harness's, as written.
        assert_eq!(expand_short_options(&args(&["-qv", "--", "-qv"])), ["-q", "-v", "--", "-qv"]);
        assert_eq!(expand_short_options(&args(&["-q", "-", "-pfoo"])), ["-q", "-", "-pfoo"]);
    }

    #[test]
    fn out_of_range_durations_are_command_line_errors() {
        for flag in ["--timeout", "--slow"] {
            assert!(parse(&args(&["test", "--fast", flag, "1e30"])).is_err());
        }
    }

    #[test]
    fn boolean_options_reject_attached_values() {
        for option in [
            "--fast=false", "--fail-fast=false", "--no-fail-fast=false", "--ignored=false", "--include-ignored=false", "--list=false", "--no-capture=false", "--nocapture=false", "--help=false",
        ] {
            assert!(parse(&args(&["test", "--fast", option])).is_err(), "{option}");
        }
        // After `--` the same options are still parsed here, for the harness.
        for option in ["--exact=false", "--ignored=false", "--include-ignored=false", "--list=false", "--nocapture=false", "--show-output=false", "-q=false"] {
            assert!(parse(&args(&["test", "--fast", "--", option])).is_err(), "{option}");
        }
        // Options that take a value still accept one after `=`.
        let o = options(&["test", "--fast", "--retries=2", "--filter=adds", "--", "--skip=slow", "--test-threads=3"]);
        assert_eq!((o.retries, o.jobs), (2, Some(3)));
        assert_eq!((o.filters, o.skips), (args(&["adds"]), args(&["slow"])));
    }

    #[test]
    fn only_forge_test_fast_is_taken() {
        assert!(wanted(&args(&["test", "--fast"])));
        assert!(wanted(&args(&["+nightly", "--color", "always", "t", "-p", "app", "--fast", "--", "x"])));
        assert!(!wanted(&args(&["test"])));
        assert!(!wanted(&args(&["test", "--", "--fast"])));
        assert!(!wanted(&args(&["build", "--fast"])));
        assert!(!wanted(&args(&["--fast"])));
    }

    #[test]
    fn package_ids_are_read() {
        let pair = |name: &str, version: &str| (name.to_string(), version.to_string());
        assert_eq!(package_of("path+file:///work/app#0.1.0"), pair("app", "0.1.0"));
        assert_eq!(package_of("path+file:///work/dir#app@0.2.0"), pair("app", "0.2.0"));
        assert_eq!(package_of("registry+https://github.com/rust-lang/crates.io-index#serde@1.0.219"), pair("serde", "1.0.219"));
        assert_eq!(package_of("git+https://github.com/a/tool?branch=main#1.2.3"), pair("tool", "1.2.3"));
        assert_eq!(package_of("app 0.1.0 (path+file:///work/app)"), pair("app", "0.1.0"));
    }

    #[test]
    fn test_binaries_come_from_cargo_messages() {
        let dir = PrivateDir::new("runner-artifacts").unwrap();
        let root = dir.path().to_str().unwrap().replace('\\', "/");
        let artifact = |kind: &str, name: &str, test: bool, exe: Option<&str>| {
            let exe = exe.map_or("null".to_string(), |exe| format!("\"/t/debug/deps/{exe}\""));
            format!(
                r#"{{"reason":"compiler-artifact","package_id":"path+file://{root}#app@0.3.0","manifest_path":"{root}/Cargo.toml","target":{{"kind":["{kind}"],"crate_types":["bin"],"name":"{name}","src_path":"x.rs","edition":"2021","doc":true,"doctest":false,"test":true}},"profile":{{"opt_level":"0","debuginfo":2,"debug_assertions":true,"overflow_checks":true,"test":{test}}},"features":[],"filenames":["x"],"executable":{exe},"fresh":false}}"#
            )
        };
        let stdout = [
            "warning: not json".to_string(),
            r#"{"reason":"compiler-message","message":{"rendered":"x"}}"#.to_string(),
            r#"{"reason":"build-script-executed","package_id":"x"}"#.to_string(),
            artifact("lib", "app", false, None),
            artifact("test", "it", true, Some("it-1")),
            artifact("lib", "app", true, Some("app-1")),
            // Built for the integration tests, not a test itself.
            artifact("bin", "app", false, Some("app")),
            artifact("bin", "my-app", false, Some("my-app")),
            artifact("bin", "app", true, Some("app-2")),
            artifact("example", "demo", true, Some("demo-1")),
            artifact("bench", "speed", true, Some("speed-1")),
            artifact("proc-macro", "derive", true, Some("derive-1")),
            // forge ran cargo again.
            artifact("test", "it", true, Some("it-1")),
            artifact("bin", "my-app", false, Some("my-app")),
            // Build scripts: this package's (after its tests: order does not matter), and another's.
            format!(r#"{{"reason":"build-script-executed","package_id":"path+file://{root}#app@0.3.0","linked_libs":[],"linked_paths":[],"cfgs":[],"env":[["FROM_SCRIPT","yes"],["EMPTY",""],["CARGO_PKG_NAME","from-script"],["CARGO_MANIFEST_DIR","from-script"]],"out_dir":"/t/out"}}"#),
            r#"{"reason":"build-script-executed","package_id":"path+file:///other#dep@1.0.0","env":[["OTHER","no"]]}"#.to_string(),
            "{not json either".to_string(),
            r#"{"reason":"build-finished","success":true}"#.to_string(),
        ]
        .join("\n");
        let binaries = parse_artifacts(&stdout);
        assert!(binaries.iter().all(|b| b.proc_macro == b.exe.ends_with("derive-1")));
        let ids: Vec<(&str, &str)> = binaries.iter().map(|b| (b.id.as_str(), b.exe.file_name().unwrap().to_str().unwrap())).collect();
        assert_eq!(ids, [("app", "app-1"), ("app", "derive-1"), ("app::bench/speed", "speed-1"), ("app::bin/app", "app-2"), ("app::example/demo", "demo-1"), ("app::it", "it-1")]);
        let it = binaries.last().unwrap();
        assert_eq!(it.cwd, Path::new(&root));
        // The last value of a variable is the one the test runs with.
        let env = |name: &str| it.env.iter().rev().find(|(k, _)| k == name).map(|(_, v)| v.to_str().unwrap().to_string());
        assert_eq!((env("CARGO_PKG_NAME").as_deref(), env("CARGO_PKG_VERSION").as_deref(), env("CARGO_MANIFEST_DIR")), (Some("app"), Some("0.3.0"), Some(root.clone())));
        let parts = ["CARGO_PKG_VERSION_MAJOR", "CARGO_PKG_VERSION_MINOR", "CARGO_PKG_VERSION_PATCH", "CARGO_PKG_VERSION_PRE"].map(|k| env(k).unwrap());
        assert_eq!(parts, ["0", "3", "0", ""]);
        assert_eq!(env("CARGO_MANIFEST_PATH"), Some(format!("{root}/Cargo.toml")));
        // A build script's `rustc-env`, for its own package only.
        assert_eq!((env("FROM_SCRIPT").as_deref(), env("EMPTY").as_deref(), env("OTHER")), (Some("yes"), Some(""), None));
        // And, as cargo does, where that script wrote its files.
        assert_eq!(env("OUT_DIR").as_deref(), Some("/t/out"));
        // But not over the variables cargo sets itself: they come after it.
        assert_eq!((env("CARGO_PKG_NAME").as_deref(), env("CARGO_MANIFEST_DIR")), (Some("app"), Some(root.clone())));
        // The package's binaries, for its integration tests and benchmarks only, as with cargo.
        let bin_exe = |id: &str| {
            let binary = binaries.iter().find(|b| b.id == id).unwrap();
            binary.env.iter().find(|(k, _)| k == "CARGO_BIN_EXE_app").map(|(_, v)| v.to_str().unwrap().to_string())
        };
        let ids = ["app::it", "app::bench/speed", "app", "app::bin/app", "app::example/demo"];
        let built = Some("/t/debug/deps/app".to_string());
        assert_eq!(ids.map(bin_exe), [built.clone(), built, None, None, None]);
        // Named as cargo names it, hyphen included, once though cargo ran twice.
        let my_app: Vec<&OsString> = it.env.iter().filter(|(k, _)| k == "CARGO_BIN_EXE_my-app").map(|(_, v)| v).collect();
        assert_eq!(my_app, ["/t/debug/deps/my-app"]);
        let uplifted = stdout.replace(r#""test":false},"features":[],"filenames":["x"],"executable":"/t/debug/deps/app""#, r#""test":false},"features":[],"filenames":["x"],"executable":"/t/debug/app""#);
        assert_ne!(uplifted, stdout);
        let it = parse_artifacts(&uplifted).into_iter().find(|b| b.id == "app::it").unwrap();
        assert!(it.env.iter().any(|(k, v)| k == "CARGO_BIN_EXE_app" && v == "/t/debug/app"));

        // Host vs target builds of the same package_id do not leak envs across profile dirs.
        let cross = [
            format!(r#"{{"reason":"build-script-executed","package_id":"path+file://{root}#app@0.3.0","env":[["HOST_ONLY","1"]],"out_dir":"/t/debug/build/app/h1/out"}}"#),
            format!(r#"{{"reason":"build-script-executed","package_id":"path+file://{root}#app@0.3.0","env":[["TARGET_ONLY","1"]],"out_dir":"/t/aarch64-unknown-linux-gnu/debug/build/app/t1/out"}}"#),
            format!(r#"{{"reason":"compiler-artifact","package_id":"path+file://{root}#app@0.3.0","manifest_path":"{root}/Cargo.toml","target":{{"kind":["test"],"crate_types":["bin"],"name":"it","src_path":"x.rs","edition":"2021","doc":true,"doctest":false,"test":true}},"profile":{{"opt_level":"0","debuginfo":2,"debug_assertions":true,"overflow_checks":true,"test":true}},"features":[],"filenames":["x"],"executable":"/t/aarch64-unknown-linux-gnu/debug/deps/it-1","fresh":false}}"#),
        ].join("\n");
        let cross_bins = parse_artifacts(&cross);
        let cross_env = |name: &str| cross_bins[0].env.iter().find(|(k, _)| k == name).map(|(_, v)| v.to_str().unwrap().to_string());
        assert_eq!((cross_env("TARGET_ONLY").as_deref(), cross_env("HOST_ONLY")), (Some("1"), None));
        assert_eq!(cross_env("OUT_DIR").as_deref(), Some("/t/aarch64-unknown-linux-gnu/debug/build/app/t1/out"));
        // A binary of the host build is not the one the target's tests run.
        let host_bin = format!(r#"{{"reason":"compiler-artifact","package_id":"path+file://{root}#app@0.3.0","target":{{"kind":["bin"],"name":"app"}},"profile":{{"test":false}},"executable":"/t/debug/app"}}"#);
        assert!(parse_artifacts(&format!("{host_bin}\n{cross}"))[0].env.iter().all(|(k, _)| k != "CARGO_BIN_EXE_app"));
        assert!(parse_artifacts("").is_empty());
    }

    #[test]
    fn lists_are_read() {
        let listed = |tests: &[&str], counted: bool| Some(Listed { tests: args(tests), counted });
        let terse = "tests::adds: test\ntests::with space: test\nbenches::fast: benchmark\nmod::test: test\n";
        // Benchmarks are run too: `cargo test` runs each once as a test.
        assert_eq!(parse_list(terse), listed(&["tests::adds", "tests::with space", "benches::fast", "mod::test"], false));
        assert_eq!(parse_list(&format!("{terse}\n3 tests, 1 benchmark\n")), listed(&["tests::adds", "tests::with space", "benches::fast", "mod::test"], true));
        assert_eq!(parse_list("a: test\r\n\r\n1 test, 0 benchmarks\r\n"), listed(&["a"], true));
        assert_eq!(parse_list("0 tests, 0 benchmarks\n"), listed(&[], true));
        assert_eq!(parse_list("b: benchmark\n\n0 tests, 1 benchmark\n"), listed(&["b"], true));
        assert_eq!(parse_list("b: benchmark\n\n1 test, 0 benchmarks\n"), None);
        assert_eq!(parse_list(""), listed(&[], false));
        // Not a list: what a program that knows nothing of `--list` prints.
        for other in ["custom harness ran\n", "a: test\nall good\n", "a: test\n\n2 tests, 0 benchmarks\n", "a: test\n\n1 test, 0 benchmarks\nmore\n", "1 test\n", "one test, 0 benchmarks\n", "1 tests passed, 0 benchmarks\n"] {
            assert_eq!(parse_list(other), None, "{other:?}");
        }
    }

    #[test]
    fn linked_paths_come_from_build_scripts() {
        let stdout = [
            r#"{"reason":"build-script-executed","package_id":"a","linked_libs":["z"],"linked_paths":["native=/t/debug/build/a-1/out","/t/debug/build/a-1/out/lib","framework=/Library/Frameworks"],"cfgs":[],"env":[],"out_dir":"/t/debug/build/a-1/out"}"#,
            r#"{"reason":"build-script-executed","package_id":"b","linked_libs":[],"linked_paths":["dependency=/t/debug/build/a-1/out","all=/usr/local/lib","odd=/kept/as/it/is"],"cfgs":[],"env":[],"out_dir":"/t/debug/build/b-1/out"}"#,
            r#"{"reason":"compiler-artifact","linked_paths":["/not/a/build/script"]}"#,
            r#"{"reason":"build-script-executed","package_id":"c"}"#,
        ]
        .join("\n");
        let paths: Vec<PathBuf> = ["/t/debug/build/a-1/out", "/t/debug/build/a-1/out/lib", "/Library/Frameworks", "/usr/local/lib", "odd=/kept/as/it/is"].iter().map(PathBuf::from).collect();
        assert_eq!(parse_linked_paths(&stdout), paths);
        assert!(parse_linked_paths("").is_empty());
    }

    #[test]
    fn tests_are_selected_like_the_harness_does() {
        let chosen = |list: &[&str], name: &str, ignored: bool| selected(name, ignored, &options(list));
        assert!(chosen(&["test", "--fast"], "a::b", false) && !chosen(&["test", "--fast"], "a::b", true));
        assert!(chosen(&["test", "--fast", "--ignored"], "a::b", true) && !chosen(&["test", "--fast", "--ignored"], "a::b", false));
        assert!(chosen(&["test", "--fast", "--include-ignored"], "a::b", true) && chosen(&["test", "--fast", "--include-ignored"], "a::b", false));
        // Any filter, no skip.
        let filtered = ["test", "--fast", "--filter", "parse", "lex", "--", "--skip", "slow"];
        assert!(chosen(&filtered, "parse::number", false) && chosen(&filtered, "a::lexer", false));
        assert!(!chosen(&filtered, "emit::code", false) && !chosen(&filtered, "parse::slow_path", false));
        let exact = ["test", "--fast", "a::b", "--", "--exact"];
        assert!(chosen(&exact, "a::b", false) && !chosen(&exact, "a::bc", false));
    }

    fn binary_at(exe: &str) -> Binary {
        Binary { id: "app".into(), manifest: PathBuf::new(), exe: PathBuf::from(exe), proc_macro: false, custom_harness: false, cwd: PathBuf::from("."), env: Vec::new(), runner: Vec::new() }
    }

    #[test]
    fn the_library_path_is_cargos() {
        let paths = |list: &[&str]| list.iter().map(PathBuf::from).collect::<Vec<_>>();
        let target = Some(Path::new("/t"));
        let dirs = |exe: &str, target_dir: Option<&Path>, linked: &[&str], sysroot: Option<&Path>, triple: &str| {
            std::env::split_paths(&library_path(&binary_at(exe), target_dir, &paths(linked), sysroot, triple).1).collect::<Vec<_>>()
        };
        let (var, _) = library_path(&binary_at("/t/debug/deps/app-1"), target, &[], None, "host");
        assert_eq!(var, if cfg!(windows) { "PATH" } else if cfg!(target_os = "macos") { "DYLD_FALLBACK_LIBRARY_PATH" } else { "LD_LIBRARY_PATH" });

        // What the build scripts linked in the target directory, the
        // binary's directory, the profile's, the toolchain's.
        let linked = ["/t/debug/build/z-1/out", "/usr/local/lib/not", "/t/debug/build/z-1/out", "/elsewhere/t/debug"];
        let found = dirs("/t/debug/deps/app-1", target, &linked, Some(Path::new("/rust")), "host-triple");
        assert_eq!(found[..4], paths(&["/t/debug/build/z-1/out", "/t/debug/deps", "/t/debug", "/rust/lib/rustlib/host-triple/lib"]));
        assert_eq!(found[4], Path::new("/rust").join(if cfg!(windows) { "bin" } else { "lib" }));
        assert!(!found.contains(&PathBuf::from("/elsewhere/t/debug")) && !found.contains(&PathBuf::from("/usr/local/lib/not")));
        // An example is next to `deps`.
        assert_eq!(dirs("/t/debug/examples/demo", target, &[], None, "host")[..3], paths(&["/t/debug/examples", "/t/debug/deps", "/t/debug"]));
        // Cargo's other layout: every unit in a directory of its own.
        assert_eq!(dirs("/t/debug/build/app/1a2b/out/app-1a2b", target, &["/t/debug/build/z/3c4d/out/lib"], None, "host")[..3], paths(&["/t/debug/build/z/3c4d/out/lib", "/t/debug/build/app/1a2b/out", "/t/debug"]));
        // A build for another target: its directory is one deeper, and
        // what the host's build scripts made is in the same target directory.
        let cross = dirs("/t/wasm32-wasip1/debug/deps/app-1.wasm", target, &["/t/debug/build/z-1/out", "/t/wasm32-wasip1/debug/build/y-1/out", "/opt/lib"], Some(Path::new("/rust")), "wasm32-wasip1");
        assert_eq!(cross[..5], paths(&["/t/debug/build/z-1/out", "/t/wasm32-wasip1/debug/build/y-1/out", "/t/wasm32-wasip1/debug/deps", "/t/wasm32-wasip1/debug", "/rust/lib/rustlib/wasm32-wasip1/lib"]));
        // A target specification is named by its stem: its profile directory
        // is below that name, and so is its rustlib.
        let spec = dirs("/t/board/debug/deps/app-1", target, &[], Some(Path::new("/rust")), "board");
        assert_eq!(spec[..3], paths(&["/t/board/debug/deps", "/t/board/debug", "/rust/lib/rustlib/board/lib"]));
        // Not in a target directory: the binary's own directory.
        assert_eq!(dirs("/t/app", None, &["/t/lib"], None, "host")[0], PathBuf::from("/t"));
        assert!(!dirs("/t/app", None, &["/t/lib"], None, "host").contains(&PathBuf::from("/t/lib")));
    }

    #[test]
    fn the_target_directory_is_the_one_cargo_marked() {
        let dir = PrivateDir::new("runner-target").unwrap();
        let exe = dir.path().join("target/debug/deps/app-1");
        std::fs::create_dir_all(exe.parent().unwrap()).unwrap();
        assert_eq!(binary_at(exe.to_str().unwrap()).target_dir(), None);
        std::fs::write(dir.path().join("target/CACHEDIR.TAG"), "Signature: 8a477f597d28d172789f06886806bc55\n").unwrap();
        assert_eq!(binary_at(exe.to_str().unwrap()).target_dir(), Some(dir.path().join("target")));
    }

    #[test]
    fn a_binary_is_of_the_target_in_its_path() {
        let targets = args(&["wasm32-wasip1", "x86_64-unknown-linux-musl"]);
        assert_eq!(triple_of(&binary_at("/t/wasm32-wasip1/debug/deps/app-1.wasm"), &targets, "host"), "wasm32-wasip1");
        assert_eq!(triple_of(&binary_at("/t/x86_64-unknown-linux-musl/release/deps/app-1"), &targets, "host"), "x86_64-unknown-linux-musl");
        assert_eq!(triple_of(&binary_at("/wasm32-wasip1/t/x86_64-unknown-linux-musl/debug/deps/app-1"), &targets, "host"), "x86_64-unknown-linux-musl");
        assert_eq!(triple_of(&binary_at("/t/x86_64-unknown-linux-musl/wasm32-wasip1/examples/app-1"), &targets, "host"), "x86_64-unknown-linux-musl");
        assert_eq!(triple_of(&binary_at("/wasm32-wasip1/t/x86_64-unknown-linux-musl/debug/build/probe/abcd/out/probe-abcd"), &targets, "host"), "x86_64-unknown-linux-musl");
        let proc_macro = Binary { proc_macro: true, ..binary_at("/t/wasm32-wasip1/debug/deps/macros-1") };
        assert_eq!(triple_of(&proc_macro, &targets, "host"), "host");
        assert_eq!(triple_of(&binary_at("/t/debug/deps/app-1"), &targets, "host"), "host");
        assert_eq!(triple_of(&binary_at("/t/debug/deps/app-1"), &[], "host"), "host");
        // A target specification is named by its file stem, as Cargo names
        // it for the directory and the configuration tables.
        let specs = args(&["specs/board.json", "/abs/path/wasm32-wasip1.json"]);
        assert_eq!(triple_of(&binary_at("/t/board/debug/deps/app-1"), &specs, "host"), "board");
        assert_eq!(triple_of(&binary_at("/t/wasm32-wasip1/debug/build/probe/abcd/out/probe-abcd"), &specs, "host"), "wasm32-wasip1");
        assert_eq!(triple_of(&binary_at("/t/boardish/debug/deps/app-1"), &specs, "host"), "host");
    }

    #[cfg(unix)]
    #[test]
    fn a_binary_runs_through_its_runner() {
        let dir = PrivateDir::new("runner-runner").unwrap();
        let mut binary = binary_at("/no/such/dir/deps/app-1");
        binary.cwd = dir.path().to_path_buf();
        binary.env.push(("SAID".into(), "hello".into()));
        // The runner gets the binary, then what the binary would get.
        binary.runner = args(&["sh", "-c", "echo \"$SAID $*\"; test \"$2\" != --list", "runner"]);
        let whole = Case { binary: 0, name: WHOLE.into(), ignored: false, whole: true };
        let named = Case { binary: 0, name: "tests::adds".into(), ignored: true, whole: false };
        let cmd = test_command(&binary, &named, &options(&["test", "--fast"]));
        assert_eq!(cmd.get_program(), "sh");
        assert_eq!(cmd.get_args().skip(3).collect::<Vec<_>>(), ["/no/such/dir/deps/app-1", "--exact", "tests::adds", "--nocapture", "--ignored"]);
        let opts = options(&["test", "--fast"]);
        let runs = execute(std::slice::from_ref(&binary), &[whole, named], &opts, 1, &mut |_| {});
        assert_eq!(runs.iter().map(|r| verdict(r)).collect::<Vec<_>>(), [Verdict::Passed, Verdict::Passed]);
        assert_eq!((text(&runs[0][0]).trim(), text(&runs[1][0]).trim()), ("hello /no/such/dir/deps/app-1", "hello /no/such/dir/deps/app-1 --exact tests::adds --nocapture --ignored"));
        // Listing goes through it too: this runner fails it.
        let Discovery::CustomHarness(why) = list_tests(&binary) else { panic!("expected custom harness") };
        assert!(why.starts_with("`--list --format terse` ended with exit code 1"), "{why}");
    }

    #[test]
    fn work_is_shared_and_stays_in_order() {
        let items: Vec<usize> = (0..100).collect();
        assert_eq!(parallel(&items, 8, |n| n * 2), items.iter().map(|n| n * 2).collect::<Vec<_>>());
        assert_eq!(parallel(&items[..3], 0, |n| n + 1), [1, 2, 3]);
        assert!(parallel(&[] as &[usize], 4, |n| *n).is_empty());
    }

    fn attempt(outcome: Outcome, millis: u64, output: &str) -> Attempt {
        Attempt { outcome, duration: Duration::from_millis(millis), output: output.as_bytes().to_vec() }
    }

    fn failed() -> Outcome {
        Outcome::Failed("exit code 101".into())
    }

    #[test]
    fn runs_are_counted() {
        let runs = vec![
            vec![attempt(Outcome::Passed, 1, "")],
            vec![attempt(failed(), 1, ""), attempt(Outcome::Passed, 1, "")],
            vec![attempt(failed(), 1, ""), attempt(failed(), 1, "")],
            vec![attempt(Outcome::TimedOut, 1, "")],
            vec![],
        ];
        assert_eq!(runs.iter().map(|r| verdict(r)).collect::<Vec<_>>(), [Verdict::Passed, Verdict::Flaky, Verdict::Failed, Verdict::TimedOut, Verdict::NotRun]);
        let tally = Tally::of(&runs);
        assert_eq!(tally, Tally { passed: 2, flaky: 1, failed: 2, timed_out: 1, not_run: 1 });
        assert_eq!(tally.summary(3), "4 tests run: 2 passed (1 flaky), 2 failed (1 timed out), 1 not run, 3 skipped");
        assert_eq!(Tally::of(&runs[..1]).summary(0), "1 test run: 1 passed");
    }

    #[test]
    fn failures_are_shown_with_their_output() {
        assert_eq!(failure_text("app adds", &attempt(failed(), 1, "\nleft: 1\nright: 2")), "--- app adds: exit code 101 ---\nleft: 1\nright: 2\n---");
        assert_eq!(failure_text("app hangs", &attempt(Outcome::TimedOut, 1, "")), "--- app hangs: timed out ---\n---");
        assert_eq!(bracket(Duration::from_millis(4)), "[   0.004s] ");
    }

    #[test]
    fn xml_text_is_escaped_and_clean() {
        assert_eq!(xml_text("a < b && \"c\" > d"), "a &lt; b &amp;&amp; &quot;c&quot; &gt; d");
        assert_eq!(xml_text("\x1b[1;31merror\x1b[0m: bad\x07 byte\0\r\n\ttab é ✓"), "error: bad byte\r\n\ttab é ✓");
        assert_eq!(xml_text("lone \x1b escape, open \x1b[12"), "lone  escape, open ");
    }

    #[test]
    fn the_junit_report_has_every_test() {
        let binary = |id: &str| Binary { id: id.to_string(), ..binary_at(id) };
        let binaries = [binary("app"), binary("app::it"), binary("app::empty")];
        let case = |binary: usize, name: &str| Case { binary, name: name.to_string(), ignored: false, whole: false };
        let cases = [case(0, "tests::adds"), case(0, "tests::<T>::generic"), case(1, "fails"), case(1, "flaky"), case(1, "hangs"), case(1, "never_started")];
        let runs = vec![
            vec![attempt(Outcome::Passed, 4, "ok")],
            vec![attempt(Outcome::Passed, 1500, "")],
            vec![attempt(failed(), 10, "first <panic>"), attempt(failed(), 20, "second \x1b[31mpanic\x1b[0m & more")],
            vec![attempt(Outcome::Failed("signal 11 (SIGSEGV)".into()), 5, "crash"), attempt(Outcome::Passed, 6, "fine")],
            vec![attempt(Outcome::TimedOut, 2000, "waiting")],
            vec![],
        ];
        let skipped = vec![(1, "ignored_one".to_string())];
        let xml = junit(&binaries, &cases, &runs, &skipped, Duration::from_millis(3210));
        let expected = r#"<?xml version="1.0" encoding="UTF-8"?>
<testsuites name="forge-test" tests="6" failures="2" errors="0" time="3.210">
    <testsuite name="app" tests="2" failures="0" errors="0" skipped="0" time="1.504">
        <testcase name="tests::adds" classname="app" time="0.004"/>
        <testcase name="tests::&lt;T&gt;::generic" classname="app" time="1.500"/>
    </testsuite>
    <testsuite name="app::it" tests="4" failures="2" errors="0" skipped="1" time="2.041">
        <testcase name="fails" classname="app::it" time="0.020">
            <failure message="exit code 101" type="failure" time="0.020">second panic &amp; more</failure>
            <rerunFailure message="exit code 101" type="failure" time="0.010">first &lt;panic&gt;</rerunFailure>
        </testcase>
        <testcase name="flaky" classname="app::it" time="0.006">
            <flakyFailure message="signal 11 (SIGSEGV)" type="failure" time="0.005">crash</flakyFailure>
        </testcase>
        <testcase name="hangs" classname="app::it" time="2.000">
            <failure message="timed out" type="timeout" time="2.000">waiting</failure>
        </testcase>
        <testcase name="ignored_one" classname="app::it" time="0.000">
            <skipped/>
        </testcase>
    </testsuite>
</testsuites>
"#;
        assert_eq!(xml, expected);
    }

    // -----------------------------------------------------------------
    // The runner on a real test binary: this one. The helpers below are
    // tests it lists and runs; they do nothing unless the runner asks.

    const HELPER: &str = "FORGE_RUNNER_HELPER";

    fn helper(name: &str) -> bool {
        std::env::var(HELPER).is_ok_and(|asked| asked == name)
    }

    #[test]
    fn helper_passes() {
        if helper("passes") {
            println!("helper output on stdout");
        }
    }

    #[test]
    #[ignore = "a helper of the runner's own tests"]
    fn helper_fails() {
        if helper("fails") {
            println!("helper output on stdout");
            eprintln!("helper output on stderr");
            panic!("the helper failed as asked");
        }
    }

    #[test]
    #[ignore = "a helper of the runner's own tests"]
    fn helper_hangs() {
        if helper("hangs") {
            println!("about to hang");
            std::thread::sleep(Duration::from_secs(600));
        }
    }

    /// Fails the first time: leaves a marker for the second.
    #[test]
    #[ignore = "a helper of the runner's own tests"]
    fn helper_flaky() {
        if helper("flaky") {
            let marker = PathBuf::from(std::env::var_os("FORGE_RUNNER_MARKER").unwrap());
            if !marker.exists() {
                std::fs::write(&marker, "").unwrap();
                panic!("first run");
            }
        }
    }

    /// Fails like `helper_fails`, but late.
    #[test]
    #[ignore = "a helper of the runner's own tests"]
    fn helper_fails_late() {
        if helper("fails") {
            std::thread::sleep(Duration::from_millis(1500));
            panic!("the helper failed late as asked");
        }
    }

    /// Passes only if another one runs at the same time.
    #[test]
    #[ignore = "a helper of the runner's own tests"]
    fn helper_meets_another() {
        if helper("meets") {
            let dir = PathBuf::from(std::env::var_os("FORGE_RUNNER_MARKER").unwrap());
            std::fs::write(dir.join(std::process::id().to_string()), "").unwrap();
            let deadline = Instant::now() + Duration::from_secs(30);
            while std::fs::read_dir(&dir).unwrap().count() < 2 {
                assert!(Instant::now() < deadline, "nobody else came");
                std::thread::sleep(Duration::from_millis(5));
            }
        }
    }

    /// This test binary, asked to behave as `helper`.
    fn this_binary(helper: &str, marker: &Path) -> Binary {
        let exe = std::env::current_exe().unwrap();
        let env = vec![(OsString::from(HELPER), OsString::from(helper)), ("FORGE_RUNNER_MARKER".into(), marker.into())];
        Binary { id: "forge-tool".into(), manifest: PathBuf::new(), exe, proc_macro: false, custom_harness: false, cwd: std::env::current_dir().unwrap(), env, runner: Vec::new() }
    }

    fn case(name: &str) -> Case {
        Case { binary: 0, name: format!("test_runner::tests::{name}"), ignored: name != "helper_passes", whole: false }
    }

    /// Runs `cases` of this binary, and returns the runs and the events' labels.
    fn execute_helpers(helper: &str, marker: &Path, cases: &[Case], flags: &[&str], jobs: usize) -> (Vec<Vec<Attempt>>, Vec<String>) {
        let mut list = vec!["test", "--fast"];
        list.extend(flags);
        let opts = options(&list);
        let mut events = Vec::new();
        let runs = execute(&[this_binary(helper, marker)], cases, &opts, jobs, &mut |event| {
            events.push(match event {
                Event::Slow(case, _) => format!("slow {case}"),
                Event::Ran { case, attempt, retrying, .. } => format!("{} {case}{}", attempt_label(attempt).0, if *retrying { " retrying" } else { "" }),
            })
        });
        (runs, events)
    }

    fn text(attempt: &Attempt) -> String {
        String::from_utf8_lossy(&attempt.output).into_owned()
    }

    #[test]
    fn the_tests_of_a_binary_are_listed() {
        let Discovery::Tests(tests) = list_tests(&this_binary("", Path::new(""))) else { panic!("expected test list") };
        let find = |name: &str| tests.iter().find(|(n, _)| n == &format!("test_runner::tests::{name}")).map(|(_, ignored)| *ignored);
        assert_eq!((find("helper_passes"), find("helper_fails"), find("the_tests_of_a_binary_are_listed"), find("no_such_test")), (Some(false), Some(true), Some(false), None));
        assert!(tests.len() > 20, "{}", tests.len());
        // Missing binary is a discovery failure, not a custom harness.
        let mut not_one = this_binary("", Path::new(""));
        not_one.exe = PathBuf::from("/no/such/binary");
        let Discovery::Failed(why) = list_tests(&not_one) else { panic!("expected discovery failure") };
        assert!(why.starts_with("cannot start"), "{why}");
    }

    /// A program that is not the standard harness: `list_tests` on it.
    #[cfg(unix)]
    fn list_of(script: &str) -> Result<Vec<(String, bool)>, String> {
        let mut binary = binary_at("/no/such/dir/deps/custom-1");
        binary.runner = args(&["sh", "-c", script, "runner"]);
        match list_tests(&binary) {
            Discovery::Tests(t) => Ok(t),
            Discovery::CustomHarness(why) | Discovery::Failed(why) => Err(why),
        }
    }

    /// A `harness = false` binary that runs its suite instead of listing,
    /// for longer than discovery waits, is run as one test; a standard
    /// test binary that hangs on `--list` still fails discovery.
    #[cfg(unix)]
    #[test]
    fn a_slow_program_that_ignores_list_is_run_as_one_test() {
        let dir = PrivateDir::new("custom-harness-manifest").unwrap();
        let root = dir.path().to_str().unwrap().replace('\\', "/");
        std::fs::write(
            dir.path().join("Cargo.toml"),
            "[package]\nname = \"app\"\nversion = \"0.1.0\"\n[[test]]\nname = \"custom\"\nharness = false\n[[test]]\nname = \"it\"\n",
        )
        .unwrap();
        let art = |name: &str| {
            format!(
                r#"{{"reason":"compiler-artifact","package_id":"path+file://{root}#app@0.1.0","manifest_path":"{root}/Cargo.toml","target":{{"kind":["test"],"crate_types":["bin"],"name":"{name}"}},"profile":{{"test":true}},"executable":"/t/debug/deps/{name}-1"}}"#
            )
        };
        let parsed = parse_artifacts(&format!("{}\n{}", art("custom"), art("it")));
        assert_eq!(parsed.iter().map(|b| (b.id.as_str(), b.custom_harness)).collect::<Vec<_>>(), [("app::custom", true), ("app::it", false)]);

        let mut custom = binary_at("/no/such/dir/deps/custom-1");
        custom.custom_harness = true;
        custom.runner = args(&["sh", "-c", "sleep 30", "runner"]);
        let start = Instant::now();
        let Discovery::CustomHarness(why) = list_tests(&custom) else { panic!("expected a custom harness") };
        assert!(why.contains("did not end in"), "{why}");
        assert!(start.elapsed() < Duration::from_secs(20), "{:?}", start.elapsed());

        let mut std_test = binary_at("/no/such/dir/deps/std-1");
        std_test.runner = args(&["sh", "-c", "sleep 30", "runner"]);
        let Discovery::Failed(why) = list_tests(&std_test) else { panic!("expected discovery timeout failure") };
        assert!(why.contains("did not end in"), "{why}");
    }

    /// A harness of its own that succeeds whatever it is asked has no
    /// tests to list: it is not a binary without tests.
    #[cfg(unix)]
    #[test]
    fn a_program_that_ignores_list_is_not_a_harness() {
        let not_a_list = Err("`--list` did not print a list of tests".to_string());
        // It says something else, on its standard output or not at all.
        assert_eq!(list_of("echo custom harness ran"), Err("`--list --format terse` did not print a list of tests".to_string()));
        assert_eq!(list_of("exit 0"), not_a_list);
        assert_eq!(list_of("echo all good >&2"), not_a_list);
        // Lines that look like tests, and a count that is wrong.
        assert_eq!(list_of("case \"$*\" in *terse*) ;; *) echo 'a: test'; echo; echo '3 tests, 0 benchmarks';; esac"), not_a_list);
        assert_eq!(list_of("echo boom >&2; exit 2"), Err("`--list --format terse` ended with exit code 2: boom".to_string()));

        // The standard harness of a binary without tests: nothing when
        // terse, a count otherwise.
        assert_eq!(list_of("case \"$*\" in *terse*) ;; *) echo; echo '0 tests, 0 benchmarks';; esac"), Ok(Vec::new()));
        // A harness of its own that lists like the standard one.
        let lists = "case \"$*\" in *--ignored*) echo 'b: test';; *) echo 'a: test'; echo 'b: test';; esac";
        assert_eq!(list_of(lists), Ok(vec![("a".to_string(), false), ("b".to_string(), true)]));
    }

    /// Listing is run like a test: a program that never answers does not
    /// hold the runner, nor does what it started.
    #[cfg(unix)]
    #[test]
    fn a_list_that_hangs_is_stopped() {
        let dir = PrivateDir::new("runner-list").unwrap();
        let pid_file = dir.path().join("pid");
        let mut cmd = Command::new("sh");
        cmd.args(["-c", &format!("sleep 600 & echo $! > '{}'; echo 'a: test'; wait", pid_file.display())]);
        let start_time = Instant::now();
        let ended = start(cmd, Capture::Apart).unwrap().wait(Some(Duration::from_millis(300)), Duration::from_secs(60), &mut |_| {});
        assert!(ended.timed_out && !ended.interrupted && ended.status.is_none());
        assert_eq!((String::from_utf8_lossy(&ended.output).trim(), ended.errors.len()), ("a: test", 0));
        assert!(ended.duration >= Duration::from_millis(300) && start_time.elapsed() < Duration::from_secs(30), "{:?}", start_time.elapsed());
        let child: i32 = fs_pid(&pid_file);
        assert!((0..1000).any(|_| {
            std::thread::sleep(Duration::from_millis(2));
            (unsafe { libc::kill(child, 0) }) != 0 || std::fs::read_to_string(format!("/proc/{child}/stat")).is_ok_and(|stat| stat.contains(") Z "))
        }));

        // Both outputs, each on its own.
        let mut cmd = Command::new("sh");
        cmd.args(["-c", "echo out; echo err >&2; exit 4"]);
        let ended = start(cmd, Capture::Apart).unwrap().wait(None, Duration::from_secs(60), &mut |_| {});
        assert_eq!((ended.status.and_then(|s| s.code()), ended.output.as_slice(), ended.errors.as_slice()), (Some(4), &b"out\n"[..], &b"err\n"[..]));
    }

    #[cfg(any(unix, windows))]
    fn fs_pid<T: std::str::FromStr>(file: &Path) -> T {
        let deadline = Instant::now() + Duration::from_secs(10);
        loop {
            if let Some(pid) = std::fs::read_to_string(file).ok().and_then(|s| s.trim().parse().ok()) {
                return pid;
            }
            assert!(Instant::now() < deadline, "no pid in {}", file.display());
            std::thread::sleep(Duration::from_millis(5));
        }
    }

    #[test]
    fn a_test_passes_or_fails_with_its_output() {
        let cases = [case("helper_passes"), case("helper_fails")];
        let (runs, events) = execute_helpers("passes", Path::new(""), &cases, &["--no-fail-fast"], 2);
        assert_eq!(runs.iter().map(|r| verdict(r)).collect::<Vec<_>>(), [Verdict::Passed, Verdict::Passed]);
        assert!(text(&runs[0][0]).contains("helper output on stdout") && text(&runs[0][0]).contains("1 passed"));
        assert_eq!(events.len(), 2);

        let (runs, events) = execute_helpers("fails", Path::new(""), &cases, &["--no-fail-fast"], 2);
        assert_eq!(runs.iter().map(|r| verdict(r)).collect::<Vec<_>>(), [Verdict::Passed, Verdict::Failed]);
        assert_eq!(runs[1][0].outcome, Outcome::Failed("exit code 101".into()));
        // Both streams, in the order they were written.
        let output = text(&runs[1][0]);
        let at = |needle: &str| output.find(needle).unwrap_or_else(|| panic!("no `{needle}` in {output}"));
        assert!(at("helper output on stdout") < at("helper output on stderr") && at("helper output on stderr") < at("the helper failed as asked"));
        assert!(events.contains(&"FAIL 1".to_string()), "{events:?}");
    }

    #[test]
    fn a_test_that_hangs_is_stopped() {
        let start = Instant::now();
        let (runs, events) = execute_helpers("hangs", Path::new(""), &[case("helper_hangs")], &["--timeout", "0.5", "--slow", "0.1"], 1);
        assert_eq!(verdict(&runs[0]), Verdict::TimedOut);
        assert!(runs[0][0].duration >= Duration::from_millis(500) && start.elapsed() < Duration::from_secs(60), "{:?}", start.elapsed());
        assert!(text(&runs[0][0]).contains("about to hang"));
        assert_eq!(events, ["slow 0", "TIMEOUT 0"]);
    }

    #[cfg(windows)]
    #[test]
    #[ignore = "a helper of the runner's own tests"]
    fn helper_starts_ping() {
        if helper("wait") || helper("leave") || helper("quiet") || helper("spawning") {
            let mut cmd = Command::new("ping.exe");
            cmd.args(["-n", "60", "127.0.0.1"]);
            if !helper("wait") {
                cmd.stdin(Stdio::null()).stdout(Stdio::null()).stderr(Stdio::null());
            }
            let mut ping = cmd.spawn().unwrap();
            let marker = std::env::var_os("FORGE_RUNNER_MARKER").unwrap();
            if helper("spawning") {
                // Keep racing job termination with process creation, without
                // accumulating children if the runner fails to stop us.
                let deadline = Instant::now() + Duration::from_secs(30);
                let mut child = Command::new("cmd.exe");
                child.args(["/d", "/c", "exit 0"]);
                child.status().unwrap();
                std::fs::write(marker, ping.id().to_string()).unwrap();
                while Instant::now() < deadline {
                    child.status().unwrap();
                }
            } else {
                std::fs::write(marker, ping.id().to_string()).unwrap();
            }
            if helper("leave") {
                drop(ping);
            } else {
                ping.wait().unwrap();
            }
        }
    }

    #[cfg(windows)]
    fn check_descendant(mode: &str, capture: Capture, finish: impl FnOnce(Running), survives: bool) {
        use std::os::windows::io::{AsRawHandle, FromRawHandle, OwnedHandle, RawHandle};

        #[link(name = "kernel32")]
        unsafe extern "system" {
            fn OpenProcess(access: u32, inherit: i32, pid: u32) -> RawHandle;
            fn WaitForSingleObject(handle: RawHandle, milliseconds: u32) -> u32;
            fn TerminateProcess(process: RawHandle, code: u32) -> i32;
        }

        const SYNCHRONIZE: u32 = 0x0010_0000;
        const PROCESS_TERMINATE: u32 = 1;
        const WAIT_TIMEOUT: u32 = 258;
        const WAIT_OBJECT_0: u32 = 0;

        let dir = PrivateDir::new("runner-tree").unwrap();
        let marker = dir.path().join("pid");
        let cmd = test_command(&this_binary(mode, &marker), &case("helper_starts_ping"), &options(&["test", "--fast"]));
        let running = start(cmd, capture).unwrap();
        // Wait for the child to exist before triggering the timeout.
        // Hold a handle across the attempt so PID reuse cannot fool us.
        let pid = fs_pid(&marker);
        // SAFETY: OpenProcess takes only integer arguments.
        let raw = unsafe { OpenProcess(SYNCHRONIZE | PROCESS_TERMINATE, 0, pid) };
        assert!(!raw.is_null(), "cannot open ping {pid}: {}", std::io::Error::last_os_error());
        // SAFETY: OpenProcess returned a new handle owned by this test.
        let ping = unsafe { OwnedHandle::from_raw_handle(raw) };
        // SAFETY: the handle is live and has SYNCHRONIZE access.
        assert_eq!(unsafe { WaitForSingleObject(ping.as_raw_handle(), 0) }, WAIT_TIMEOUT);
        finish(running);
        // SAFETY: the same live handle has wait and terminate access.
        let state = unsafe { WaitForSingleObject(ping.as_raw_handle(), if survives { 200 } else { 0 }) };
        if state == WAIT_TIMEOUT {
            // SAFETY: clean up our own child, including on regression.
            unsafe {
                TerminateProcess(ping.as_raw_handle(), 1);
                assert_eq!(WaitForSingleObject(ping.as_raw_handle(), 5000), WAIT_OBJECT_0);
            }
        }
        assert_eq!(state, if survives { WAIT_TIMEOUT } else { WAIT_OBJECT_0 }, "ping {pid} after {mode}");
    }

    #[cfg(windows)]
    fn time_out(running: Running) {
        let attempt = running.attempt(Some(Duration::ZERO), Duration::from_secs(60), &mut |_| {});
        assert_eq!(attempt.outcome, Outcome::TimedOut);
    }

    #[cfg(windows)]
    #[test]
    fn completed_watch_step_preserves_background_servers() {
        let finish = |mut running: Running| {
            let deadline = Instant::now() + Duration::from_secs(10);
            while !running.group.leader_exited() {
                assert!(Instant::now() < deadline);
                std::thread::sleep(Duration::from_millis(5));
            }
            assert!(running.group.finish_step(Duration::ZERO).unwrap().success());
        };
        check_descendant("leave", Capture::Together, finish, true);
    }

    #[cfg(windows)]
    #[test]
    fn a_test_and_its_descendants_stop_together() {
        check_descendant("wait", Capture::Together, time_out, false);
        let finish = |running: Running| {
            let attempt = running.attempt(Some(Duration::from_secs(10)), Duration::from_secs(60), &mut |_| {});
            assert_eq!(attempt.outcome, Outcome::Passed);
        };
        check_descendant("leave", Capture::Together, finish, false);
    }

    #[cfg(windows)]
    #[test]
    fn timeout_waits_for_a_descendant_without_pipes() {
        // No reader thread or pipe EOF can delay the handle check.
        check_descendant("quiet", Capture::No, time_out, false);
    }

    #[cfg(windows)]
    #[test]
    fn timeout_is_bounded_while_a_test_spawns_children() {
        let (done, result) = mpsc::channel();
        let worker = std::thread::spawn(move || {
            check_descendant("spawning", Capture::Together, time_out, false);
            done.send(()).unwrap();
        });
        assert_ne!(result.recv_timeout(Duration::from_secs(15)), Err(RecvTimeoutError::Timeout), "job termination hung");
        worker.join().unwrap();
    }

    #[test]
    fn a_flaky_test_is_run_again() {
        let dir = PrivateDir::new("runner-flaky").unwrap();
        let marker = dir.path().join("marker");
        let (runs, events) = execute_helpers("flaky", &marker, &[case("helper_flaky")], &["--retries", "3"], 1);
        assert_eq!((verdict(&runs[0]), runs[0].len()), (Verdict::Flaky, 2));
        assert!(text(&runs[0][0]).contains("first run"));
        assert_eq!(events, ["FAIL 0 retrying", "PASS 0"]);

        // Without retries left, it fails.
        let (runs, events) = execute_helpers("fails", &marker, &[case("helper_fails")], &["--retries", "2"], 1);
        assert_eq!((verdict(&runs[0]), runs[0].len()), (Verdict::Failed, 3));
        assert_eq!(events, ["FAIL 0 retrying", "FAIL 0 retrying", "FAIL 0"]);
    }

    #[test]
    fn tests_run_at_the_same_time() {
        let dir = PrivateDir::new("runner-parallel").unwrap();
        let cases = [case("helper_meets_another"), case("helper_meets_another")];
        let (runs, _) = execute_helpers("meets", dir.path(), &cases, &[], 2);
        assert_eq!(runs.iter().map(|r| verdict(r)).collect::<Vec<_>>(), [Verdict::Passed, Verdict::Passed], "{}", text(&runs[0][0]));
    }

    #[test]
    fn the_first_failure_stops_the_run() {
        let cases = [case("helper_fails"), case("helper_passes"), case("helper_passes")];
        let (runs, events) = execute_helpers("fails", Path::new(""), &cases, &[], 1);
        assert_eq!(runs.iter().map(|r| verdict(r)).collect::<Vec<_>>(), [Verdict::Failed, Verdict::NotRun, Verdict::NotRun]);
        assert_eq!(events, ["FAIL 0"]);
        let (runs, _) = execute_helpers("fails", Path::new(""), &cases, &["--no-fail-fast"], 1);
        assert_eq!(runs.iter().map(|r| verdict(r)).collect::<Vec<_>>(), [Verdict::Failed, Verdict::Passed, Verdict::Passed]);
    }

    /// Once a failure ended the run, nothing starts: not a test, and not
    /// the retry of a test that was running then.
    #[test]
    fn nothing_starts_after_the_failure_that_ends_the_run() {
        // The first test has failed twice, for good, long before the
        // second fails for the first time.
        let cases = [case("helper_fails"), case("helper_fails_late"), case("helper_passes"), case("helper_passes")];
        let (runs, events) = execute_helpers("fails", Path::new(""), &cases, &["--retries", "1"], 2);
        assert_eq!(runs.iter().map(Vec::len).collect::<Vec<_>>(), [2, 1, 0, 0], "{events:?}");
        assert_eq!(events, ["FAIL 0 retrying", "FAIL 0", "FAIL 1"]);
        assert!(text(&runs[1][0]).contains("the helper failed late as asked"));

        // Without `--fail-fast`, the retry is run, and so is the rest.
        let (runs, _) = execute_helpers("fails", Path::new(""), &cases, &["--retries", "1", "--no-fail-fast"], 2);
        assert_eq!(runs.iter().map(Vec::len).collect::<Vec<_>>(), [2, 2, 1, 1]);
    }

    #[test]
    fn a_binary_with_its_own_harness_is_one_test() {
        let whole = Case { binary: 0, name: WHOLE.into(), ignored: false, whole: true };
        let own = Binary { id: "app::custom".into(), ..binary_at("sh") };
        let cmd = test_command(&own, &whole, &options(&["test", "--fast"]));
        assert_eq!(cmd.get_args().count(), 0);
        // It gets the filters and modes `cargo test` would give it.
        let cmd = test_command(&own, &whole, &options(&["test", "--fast", "--filter", "parse", "--ignored", "--", "--case", "broken", "--skip", "slow", "--exact"]));
        assert_eq!(cmd.get_args().collect::<Vec<_>>(), ["parse", "--ignored", "--case", "broken", "--skip", "slow", "--exact"]);
        let cmd = test_command(&own, &case("helper_fails"), &options(&["test", "--fast", "--", "--color", "never"]));
        assert_eq!(cmd.get_args().collect::<Vec<_>>(), ["--exact", "test_runner::tests::helper_fails", "--nocapture", "--ignored", "--color", "never"]);
    }

    /// A child of the test that outlives it does not hold the runner.
    #[cfg(unix)]
    #[test]
    fn a_leaked_child_is_killed() {
        let mut cmd = Command::new("sh");
        cmd.args(["-c", "echo started; sleep 60 & exit 0"]);
        let start = Instant::now();
        let attempt = run_once(cmd, true, None, Duration::from_secs(60), &mut |_| {});
        assert_eq!((attempt.outcome, String::from_utf8_lossy(&attempt.output).trim()), (Outcome::Passed, "started"));
        assert!(start.elapsed() < Duration::from_secs(30), "{:?}", start.elapsed());

        // One that keeps its output to itself is stopped too.
        let dir = PrivateDir::new("runner-leak").unwrap();
        let pid_file = dir.path().join("pid");
        let mut quiet = Command::new("sh");
        quiet.args(["-c", &format!("sleep 600 > /dev/null 2>&1 & echo $! > '{}'", pid_file.display())]);
        assert_eq!(run_once(quiet, true, None, Duration::from_secs(60), &mut |_| {}).outcome, Outcome::Passed);
        let left = fs_pid(&pid_file);
        assert!((0..1000).any(|_| {
            std::thread::sleep(Duration::from_millis(2));
            (unsafe { libc::kill(left, 0) }) != 0 || std::fs::read_to_string(format!("/proc/{left}/stat")).is_ok_and(|stat| stat.contains(") Z "))
        }));

        let attempt = run_once(Command::new("/no/such/program"), true, None, Duration::from_secs(60), &mut |_| {});
        assert!(matches!(attempt.outcome, Outcome::Failed(why) if why.starts_with("cannot start")));
        // Killed, not crashed: macOS reports a crashing process with a dialog.
        let mut killed = Command::new("sh");
        killed.args(["-c", "kill -KILL $$"]);
        assert_eq!(run_once(killed, true, None, Duration::from_secs(60), &mut |_| {}).outcome, Outcome::Failed("signal 9 (SIGKILL)".into()));
        use std::os::unix::process::ExitStatusExt;
        assert_eq!(describe(ExitStatus::from_raw(libc::SIGSEGV)), "signal 11 (SIGSEGV)");
    }
}
