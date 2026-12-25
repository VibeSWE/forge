//! `--explain-misses`: a build that compiles what another checkout already
//! stored says which input of the key differed. Key records are opt-in:
//! a build without the option writes none.
//!
//! Compiles with LLVM, or with the plugin `FORGE_BACKEND` names.
#![cfg(unix)]

use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

const FILES: &[(&str, &str)] = &[
    ("Cargo.toml", "[workspace]\nmembers = [\"base\", \"app\"]\nresolver = \"2\"\n"),
    ("base/Cargo.toml", "[package]\nname = \"base\"\nversion = \"0.1.0\"\nedition = \"2021\"\n[features]\nextra = []\n"),
    ("base/src/lib.rs", "pub fn value() -> u32 { if cfg!(feature = \"extra\") { 2 } else { 1 } }\n"),
    ("app/Cargo.toml", "[package]\nname = \"app\"\nversion = \"0.1.0\"\nedition = \"2021\"\n[dependencies]\nbase = { path = \"../base\" }\n"),
    ("app/src/lib.rs", "pub fn twice() -> u32 { base::value() * 2 }\n"),
];

/// The line that ends an explanation in which a unit had nothing to be
/// compared with.
const HINT: &str = "hint: key records are kept only for the units a build with --explain-misses (or FORGE_EXPLAIN_MISSES=1) stores or takes from the store: build once with it where the other units were stored";

struct Sandbox(PathBuf);

impl Sandbox {
    fn new(name: &str) -> Sandbox {
        let dir = std::env::temp_dir().join(format!("forge-explain-{name}-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        Sandbox(dir)
    }

    fn checkout(&self, name: &str) -> PathBuf {
        let root = self.0.join(name);
        for (file, text) in FILES {
            let path = root.join(file);
            fs::create_dir_all(path.parent().unwrap()).unwrap();
            fs::write(path, text).unwrap();
        }
        root
    }

    /// `forge` in `cwd`: its stderr, after checking that it succeeded.
    fn forge(&self, cwd: &Path, args: &[&str], env: &[(&str, &str)]) -> String {
        let mut cmd = Command::new(env!("CARGO_BIN_EXE_forge"));
        for (name, _) in std::env::vars_os() {
            let name = name.to_string_lossy().into_owned();
            let ours = ["CARGO", "RUST", "FORGE_", "__FORGE_", "SOURCE_DATE_EPOCH"].iter().any(|p| name.starts_with(p));
            if ours && !matches!(name.as_str(), "CARGO_HOME" | "RUSTUP_HOME" | "RUSTUP_TOOLCHAIN") {
                cmd.env_remove(name);
            }
        }
        // Cargo compiles nothing incrementally when `CI` is set, and then no
        // `FORGE_STORE_INCREMENTAL=1` session is stored (as in
        // `relocatable_workspace.rs`).
        cmd.env_remove("CI");
        // Rustflags of the user's Cargo config would be in every build but
        // those that set `RUSTFLAGS`, and then explain a miss too.
        cmd.env("RUSTFLAGS", "");
        cmd.args(args).current_dir(cwd);
        match std::env::var_os("FORGE_BACKEND") {
            Some(plugin) => drop(cmd.env("FORGE_BACKEND", plugin)),
            None => drop(cmd.arg("--llvm")),
        }
        cmd.env("FORGE_CARGO", std::env::var_os("CARGO").unwrap_or_else(|| env!("CARGO").into()));
        cmd.env("FORGE_HOME", self.0.join("home")).env("FORGE_STORE", self.0.join("store")).env("FORGE_NATIVE_CACHE", "0").env("CARGO_NET_OFFLINE", "true");
        let out = cmd.envs(env.iter().copied()).output().unwrap();
        let stderr = String::from_utf8_lossy(&out.stderr).into_owned();
        assert!(out.status.success(), "{stderr}");
        stderr
    }

    /// A clean build of `checkout`: the explanation's lines (without
    /// `forge: `), and the build's summary line.
    fn build(&self, checkout: &Path, args: &[&str], env: &[(&str, &str)]) -> (Vec<String>, String) {
        let _ = fs::remove_dir_all(checkout.join("target"));
        let stderr = self.forge(checkout, &[&["build"], args].concat(), env);
        let summary = stderr.lines().find(|l| l.contains("from the store")).unwrap_or_else(|| panic!("{stderr}")).to_owned();
        let why = stderr.lines().skip_while(|l| !l.contains("--explain-misses")).skip(1).map(|l| l.trim_start_matches("forge:").trim().to_owned()).collect();
        (why, summary)
    }

    /// `forge store explain ARGS`.
    fn explain(&self, args: &[&str]) -> Output {
        self.store(&[&["explain"], args].concat())
    }

    /// `forge store ARGS`.
    fn store(&self, args: &[&str]) -> Output {
        Command::new(env!("CARGO_BIN_EXE_forge"))
            .args([&["store"], args].concat())
            .env("FORGE_HOME", self.0.join("home"))
            .env("FORGE_STORE", self.0.join("store"))
            .output()
            .unwrap()
    }

    /// The files under every directory of the store named `name`
    /// (`keys`: key records, `incr`: incremental sessions), at any depth.
    fn store_files(&self, name: &str) -> Vec<PathBuf> {
        fn walk(dir: &Path, inside: bool, name: &str, out: &mut Vec<PathBuf>) {
            for entry in fs::read_dir(dir).into_iter().flatten().flatten() {
                let path = entry.path();
                if path.is_dir() {
                    walk(&path, inside || entry.file_name() == name, name, out);
                } else if inside {
                    out.push(path);
                }
            }
        }
        let mut out = Vec::new();
        walk(&self.0.join("store"), false, name, &mut out);
        out
    }
}

impl Drop for Sandbox {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

#[test]
fn misses_are_explained_by_the_input_that_differs() {
    let s = Sandbox::new("inputs");
    let (a, b) = (s.checkout("a"), s.checkout("b"));
    let (why, summary) = s.build(&a, &["--explain-misses"], &[]);
    assert!(summary.contains("0 units from the store, 2 compiled"), "{summary}");
    assert_eq!(why, ["2  nothing stored to compare with: app 0.1.0, base 0.1.0", HINT]);

    // Asking changes no key: another checkout takes everything from the
    // store, with the option and with the variable, and so explains nothing.
    for env in [&[][..], &[("FORGE_EXPLAIN_MISSES", "1")]] {
        let (why, summary) = s.build(&b, &[], env);
        assert!(summary.contains("2 units from the store") && summary.contains(" 0 compiled"), "{summary}");
        assert!(why.is_empty(), "{why:?}");
    }

    // One flag in RUSTFLAGS: every unit has it. (Without single-flight too:
    // the unit is then compiled outside of its lock.)
    let (why, _) = s.build(&b, &["--explain-misses"], &[("RUSTFLAGS", "--cfg forge_explain"), ("FORGE_SINGLE_FLIGHT", "0")]);
    assert_eq!(why, ["2  cfg: added forge_explain"]);

    // One feature: the crate that has it, and the one above it, whose
    // dependency is now another.
    let (why, _) = s.build(&b, &["--explain-misses", "--features", "base/extra"], &[]);
    assert_eq!(why, ["1  only dependencies differ: base changed", "1  features: added feature=\"extra\""]);

    // One environment variable rustc's output depends on; its value is
    // never shown.
    let (why, _) = s.build(&b, &[], &[("FORGE_EXPLAIN_MISSES", "1"), ("SOURCE_DATE_EPOCH", "1700000000")]);
    assert_eq!(why, ["2  env: added SOURCE_DATE_EPOCH"]);
    assert!(!why.concat().contains("1700000000"));

    // One source file edited: the key is the same, the sources are not.
    // The store lookup before the single-flight lock found the key, and the
    // compile under the lock says so.
    fs::write(b.join("base/src/lib.rs"), "pub fn value() -> u32 { 3 }\n").unwrap();
    let (why, _) = s.build(&b, &["--explain-misses"], &[]);
    assert_eq!(why, ["1  only dependencies differ: base changed", "1  sources or env!() values: src/lib.rs changed"]);

    // After the fact: the stored variants of a package, and how they differ.
    let out = s.explain(&["base"]);
    let report = String::from_utf8(out.stdout).unwrap();
    assert!(out.status.success() && report.starts_with("base 0.1.0 `base` (lib, src/lib.rs): 4 stored variants\n  newest,"), "{report}");
    // The newest (the edited source) has none of the differences.
    for what in ["env: removed SOURCE_DATE_EPOCH", "features: removed feature=\"extra\"", "cfg: removed forge_explain"] {
        assert!(report.contains(what), "{what}: {report}");
    }
    for help in ["-h", "--help"] {
        let out = s.explain(&[help]);
        assert!(out.status.success() && String::from_utf8_lossy(&out.stdout).starts_with("usage: forge store explain"), "{out:?}");
    }
    assert_eq!(s.explain(&[]).status.code(), Some(2));
    // No package, or an empty version: the usage, not a report on nothing.
    for spec in ["", "base@", "@0.1.0", "@"] {
        let out = s.explain(&[spec]);
        assert_eq!(out.status.code(), Some(2), "{spec:?}: {out:?}");
        assert!(out.stdout.is_empty() && String::from_utf8_lossy(&out.stderr).starts_with("usage: forge store explain"), "{spec:?}: {out:?}");
    }
}

/// The path of rustc is in the key when its installation is not one of
/// rustup's, so the same toolchain under another path misses. The explanation
/// says that the path or launcher changed, not that rustc did, and never that
/// the compilers are the same. It shows no path. (The two aliases are links to
/// the toolchain of the tests.)
#[test]
fn another_path_to_rustc_is_told_apart_from_another_rustc_version() {
    let s = Sandbox::new("rustc-path");
    let checkout = s.checkout("a");
    let cargo = PathBuf::from(std::env::var_os("CARGO").unwrap_or_else(|| env!("CARGO").into()));
    let sysroot = cargo.parent().and_then(Path::parent).unwrap();
    let tools = |name: &str| {
        let bin = s.0.join(name).join("bin");
        (bin.join("cargo").to_str().unwrap().to_owned(), bin.join("rustc").to_str().unwrap().to_owned())
    };
    for alias in ["alias-one", "alias-two"] {
        std::os::unix::fs::symlink(sysroot, s.0.join(alias)).unwrap();
    }
    let build = |name: &str| {
        let (cargo, rustc) = tools(name);
        s.build(&checkout, &["--explain-misses"], &[("FORGE_CARGO", &cargo), ("FORGE_RUSTC", &rustc)])
    };
    let path_only = ["2  toolchain: rustc path or launcher changed (`rustc -vV` output is the same)"];

    let (_, summary) = build("alias-one");
    assert!(summary.contains("0 units from the store, 2 compiled"), "{summary}");
    let (why, summary) = build("alias-two");
    assert!(summary.contains("0 units from the store, 2 compiled"), "{summary}");
    assert_eq!(why, path_only);
    let report = String::from_utf8(s.explain(&["base"]).stdout).unwrap();
    assert!(report.contains("the newest differs in toolchain: rustc path or launcher changed (`rustc -vV` output is the same)\n"), "{report}");
    assert!(!report.contains("alias-"), "{report}");
    // Each path still finds its own units.
    let (why, summary) = build("alias-one");
    assert!(summary.contains("2 units from the store") && summary.contains(" 0 compiled"), "{summary}");
    assert!(why.is_empty(), "{why:?}");

    // A script that starts the same rustc is another launcher. One that
    // prints another `-vV` is another rustc, whatever its path.
    let real = sysroot.join("bin/rustc");
    for (name, filter) in [("script", ""), ("other-version", "[ \"$1\" = -vV ] && { REAL -vV | sed 's/^commit-date: .*/commit-date: 1999-01-01/'; exit; }\n")] {
        let bin = s.0.join(name).join("bin");
        fs::create_dir_all(&bin).unwrap();
        std::os::unix::fs::symlink(&cargo, bin.join("cargo")).unwrap();
        let script = format!("#!/bin/sh\n{filter}exec REAL \"$@\"\n").replace("REAL", &format!("'{}'", real.display()));
        fs::write(bin.join("rustc"), script).unwrap();
        fs::set_permissions(bin.join("rustc"), std::os::unix::fs::PermissionsExt::from_mode(0o755)).unwrap();
    }
    assert_eq!(build("script").0, path_only);
    assert_eq!(build("other-version").0, ["2  toolchain: rustc changed"]);

    // Records of an older Forge do not say what `rustc -vV` printed: all
    // that is known is that rustc is another one.
    for record in s.store_files("keys") {
        let text = fs::read_to_string(&record).unwrap();
        let old: String = text
            .lines()
            .map(|line| match line.strip_prefix("item\ttoolchain\trustc\t") {
                Some(rest) => format!("item\ttoolchain\trustc\t{}\t\n", rest.split('\t').next().unwrap()),
                None => format!("{line}\n"),
            })
            .collect();
        fs::write(&record, old).unwrap();
    }
    std::os::unix::fs::symlink(sysroot, s.0.join("alias-three")).unwrap();
    let (why, _) = build("alias-three");
    assert_eq!(why, ["2  toolchain: rustc changed"]);
}

/// Without the option nothing is recorded, and `forge store explain` says
/// how to get records. A first build with it records what it takes from
/// the store, so the next miss has something to be compared with.
#[test]
fn key_records_are_opt_in_and_reused_units_get_one() {
    let s = Sandbox::new("opt-in");
    let (a, b) = (s.checkout("a"), s.checkout("b"));
    let (why, summary) = s.build(&a, &[], &[]);
    assert!(summary.contains("0 units from the store, 2 compiled (2 added to the store)"), "{summary}");
    assert!(why.is_empty(), "{why:?}");
    assert!(s.store_files("keys").is_empty(), "{:?}", s.store_files("keys"));
    let out = s.explain(&["base"]);
    assert!(out.status.success(), "{out:?}");
    let report = String::from_utf8(out.stdout).unwrap();
    assert_eq!(
        report,
        "no stored unit of base has a key record\nhint: key records are kept only for the units a build with --explain-misses (or FORGE_EXPLAIN_MISSES=1) stores or takes from the store: build with it, then run `forge store explain` again\n"
    );
    assert!(String::from_utf8(s.explain(&["base@0.1.0"]).stdout).unwrap().starts_with("no stored unit of base 0.1.0 has a key record\nhint: "));

    // Taken from the store with the option: nothing to explain, and both
    // units now have a record.
    let (why, summary) = s.build(&b, &["--explain-misses"], &[]);
    assert!(summary.contains("2 units from the store") && summary.contains(" 0 compiled"), "{summary}");
    assert!(why.is_empty(), "{why:?}");
    assert_eq!(s.store_files("keys").len(), 2);
    let report = String::from_utf8(s.explain(&["base"]).stdout).unwrap();
    assert!(report.starts_with("base 0.1.0 `base` (lib, src/lib.rs): 1 stored variant\n  newest,"), "{report}");
    // Once is enough: a unit that has its record is not recorded again.
    let records = s.store_files("keys");
    let stamps = |files: &[PathBuf]| files.iter().map(|f| fs::metadata(f).unwrap().modified().unwrap()).collect::<Vec<_>>();
    let before = stamps(&records);
    s.build(&b, &["--explain-misses"], &[]);
    assert_eq!(stamps(&records), before);

    // A miss is now compared with what the first checkout stored, with the
    // portable incremental sessions of `FORGE_STORE_INCREMENTAL=1` stored
    // alongside.
    let (why, _) = s.build(&a, &["--explain-misses"], &[("RUSTFLAGS", "--cfg forge_explain"), ("FORGE_STORE_INCREMENTAL", "1")]);
    assert_eq!(why, ["2  cfg: added forge_explain"]);
    assert_eq!(s.store_files("keys").len(), 4);
    assert!(!s.store_files("incr").is_empty(), "no incremental session was stored");

    // `gc --all` takes the records with the units.
    let out = s.store(&["gc", "--all"]);
    assert!(out.status.success(), "{out:?}");
    assert!(s.store_files("keys").is_empty(), "{:?}", s.store_files("keys"));
}

/// A record in a shared store is anyone's text: `forge store explain`
/// shows its control characters escaped, never as escape sequences.
#[test]
fn store_explain_escapes_control_characters_from_records() {
    let s = Sandbox::new("control");
    let a = s.checkout("a");
    s.build(&a, &["--explain-misses"], &[]);
    let record = s.store_files("keys").into_iter().find(|path| fs::read_to_string(path).unwrap().contains("unit\tbase\t")).unwrap();
    let text = fs::read_to_string(&record).unwrap();
    // Escape sequences in the version and the source (CSI, OSC, C1 CSI,
    // DEL) of both variants, and an OSC 8 link in an item of the newest.
    let older: String = text
        .lines()
        .map(|line| match line.strip_prefix("unit\t") {
            Some(unit) => {
                let mut f: Vec<String> = unit.split('\t').map(str::to_owned).collect();
                f[1] += "\x1b[2J\x1b]0;owned\x07";
                f[4] += "\u{9b}31m\x7f";
                format!("unit\t{}\n", f.join("\t"))
            }
            None => format!("{line}\n"),
        })
        .collect();
    assert_ne!(older, text);
    let newest = older.replace("end\n", "item\tcfg\tx\x1b]8;;https://evil.example\x07click\x1b]8;;\x07\t0123456789abcdef\t\nend\n");
    let older_path = record.with_file_name("f".repeat(64));
    fs::write(&older_path, older).unwrap();
    fs::File::options().write(true).open(&older_path).unwrap().set_modified(std::time::SystemTime::UNIX_EPOCH).unwrap();
    fs::write(&record, newest).unwrap();

    let out = s.explain(&["base"]);
    assert!(out.status.success(), "{out:?}");
    let report = String::from_utf8(out.stdout).unwrap();
    assert!(!report.chars().any(|c| c.is_control() && c != '\n'), "{report:?}");
    assert!(report.starts_with("base 0.1.0\\u{1b}[2J\\u{1b}]0;owned\\u{7} `base` (lib, src/lib.rs\\u{9b}31m\\u{7f}): 2 stored variants\n"), "{report}");
    assert!(report.contains("the newest differs in cfg: added x\\u{1b}]8;;https://evil.example\\u{7}click\\u{1b}]8;;\\u{7}\n"), "{report}");
    assert_eq!(report.lines().count(), 3, "{report}");
}

/// Build-script compiler feature probes compiled into `OUT_DIR` (or a
/// subdirectory of `OUT_DIR`, like `proc-macro2`, `anyhow`, and `thiserror`)
/// run before Cargo writes the build script's finished transcript. They must
/// still be stored and reused across fresh target directories without
/// weakening watched-directory tracking for the package's own crate.
#[test]
fn build_script_probes_in_out_dir_are_stored_and_reused() {
    let s = Sandbox::new("build-script-probe");
    let root = s.0.join("probe-crate");
    fs::create_dir_all(root.join("src/probe")).unwrap();
    fs::create_dir_all(root.join("watched")).unwrap();
    fs::write(
        root.join("Cargo.toml"),
        "[package]\nname = \"probe-pkg\"\nversion = \"0.1.0\"\nedition = \"2021\"\n",
    )
    .unwrap();
    fs::write(root.join("src/lib.rs"), "pub fn value() -> u32 { 42 }\n").unwrap();
    fs::write(root.join("src/probe/sub.rs"), "pub fn probe_sub() -> u32 { 1 }\n").unwrap();
    fs::write(root.join("src/probe/root.rs"), "pub fn probe_root() -> u32 { 2 }\n").unwrap();
    fs::write(root.join("watched/item.txt"), "v1\n").unwrap();
    fs::write(
        root.join("build.rs"),
        r#"use std::env;
use std::fs;
use std::path::Path;
use std::process::Command;

fn run_probe(source: &str, out_dir: &Path, cfg: &str) {
    let rustc = env::var_os("RUSTC").unwrap();
    let wrapper = env::var_os("RUSTC_WRAPPER").filter(|w| !w.is_empty());
    let mut cmd = match wrapper {
        Some(w) => {
            let mut c = Command::new(w);
            c.arg(rustc);
            c
        }
        None => Command::new(rustc),
    };
    let status = cmd
        .arg(format!("--cfg={cfg}"))
        .arg("--edition=2021")
        .arg("--crate-name=probe_pkg")
        .arg("--crate-type=lib")
        .arg("--cap-lints=allow")
        .arg("--emit=dep-info,metadata")
        .arg("--out-dir")
        .arg(out_dir)
        .arg(source)
        .status()
        .unwrap();
    assert!(status.success(), "probe {source} failed");
}

fn main() {
    println!("cargo:rerun-if-changed=src/probe/sub.rs");
    println!("cargo:rerun-if-changed=src/probe/root.rs");
    println!("cargo:rerun-if-changed=watched");
    println!("cargo:rerun-if-env-changed=PROBE_ROOT");
    let out = env::var_os("OUT_DIR").unwrap();
    let out_path = Path::new(&out);
    let sub = out_path.join("probe");
    fs::create_dir_all(&sub).unwrap();
    run_probe("src/probe/sub.rs", &sub, "probe_sub");
    fs::remove_dir_all(&sub).unwrap();
    if env::var_os("PROBE_ROOT").is_some() {
        run_probe("src/probe/root.rs", out_path, "probe_root");
    }
}
"#,
    )
    .unwrap();

    let t1 = s.0.join("t1");
    let t2 = s.0.join("t2");
    let t3 = s.0.join("t3");
    let t4 = s.0.join("t4");
    let t5 = s.0.join("t5");

    // 1. Cold build: build script + 2 probes + lib = 4 units, all stored.
    let stderr1 = s.forge(
        &root,
        &["build", "--explain-misses"],
        &[("CARGO_TARGET_DIR", t1.to_str().unwrap()), ("PROBE_ROOT", "1")],
    );
    assert!(stderr1.contains("0 units from the store, 4 compiled (4 added to the store)"), "{stderr1}");
    assert!(!stderr1.contains("untracked build input"), "{stderr1}");

    // 2. Fresh target dir: every unit (including both probes) hits the store.
    let stderr2 = s.forge(
        &root,
        &["build", "--explain-misses"],
        &[("CARGO_TARGET_DIR", t2.to_str().unwrap()), ("PROBE_ROOT", "1")],
    );
    assert!(stderr2.contains("4 units from the store") && stderr2.contains(" 0 compiled"), "{stderr2}");
    assert!(!stderr2.contains("--explain-misses"), "{stderr2}");

    // 3. Editing a probe source invalidates that probe cleanly (no stale hit).
    fs::write(root.join("src/probe/sub.rs"), "pub fn probe_sub() -> u32 { 99 }\n").unwrap();
    let stderr3 = s.forge(
        &root,
        &["build", "--explain-misses"],
        &[("CARGO_TARGET_DIR", t3.to_str().unwrap()), ("PROBE_ROOT", "1")],
    );
    assert!(stderr3.contains("3 units from the store") && stderr3.contains(" 1 compiled (1 added to the store)"), "{stderr3}");
    assert!(stderr3.contains("probe/sub.rs changed"), "{stderr3}");

    // Forge stores nothing that depends on a watched file which changed less
    // than 20 ms before rustc started: a later edit could leave the same
    // timestamp. A fast machine gets there sooner, so wait after each edit.
    let edit_watched = |text: &str| {
        fs::write(root.join("watched/item.txt"), text).unwrap();
        std::thread::sleep(std::time::Duration::from_millis(50));
    };

    // 4. Editing a watched directory still invalidates the main library crate.
    edit_watched("v2\n");
    let stderr4 = s.forge(
        &root,
        &["build", "--explain-misses"],
        &[("CARGO_TARGET_DIR", t4.to_str().unwrap()), ("PROBE_ROOT", "1")],
    );
    assert!(stderr4.contains("3 units from the store") && stderr4.contains(" 1 compiled (1 added to the store)"), "{stderr4}");
    assert!(stderr4.contains("OUT_DIR changed"), "{stderr4}");

    // 5. Rerunning build.rs in the same target dir (while the previous run's
    // transcript still exists on disk) still hits the store for the probe.
    let stderr5_init = s.forge(&root, &["build", "--explain-misses"], &[("CARGO_TARGET_DIR", t5.to_str().unwrap())]);
    assert!(stderr5_init.contains("2 units from the store") && stderr5_init.contains(" 1 compiled"), "{stderr5_init}");
    edit_watched("v3\n");
    let stderr5 = s.forge(&root, &["build", "--explain-misses"], &[("CARGO_TARGET_DIR", t5.to_str().unwrap())]);
    assert!(stderr5.contains("1 unit from the store") && stderr5.contains(" 1 compiled"), "{stderr5}");
    assert!(!stderr5.contains("untracked build input"), "{stderr5}");
}
