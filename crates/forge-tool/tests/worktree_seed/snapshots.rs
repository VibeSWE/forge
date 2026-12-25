//! Exercise the real Cargo / rustc path, with no registry or network.
//! Each scenario runs with LLVM, and with the plugin `FORGE_BACKEND` names.
//! `FORGE_TOOLCHAIN` is the toolchain of that plugin when it is not the one
//! that runs the tests (`1.99.1`, say). Then a missing plugin is an error.
use super::{Fixture, common, git, write};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::LazyLock;

/// The toolchain `FORGE_TOOLCHAIN` names, and its rustc. `None` for the one
/// that runs the tests: CI names that one everywhere else.
static OTHER: LazyLock<Option<(String, PathBuf)>> = LazyLock::new(|| {
    let name = std::env::var("FORGE_TOOLCHAIN").ok().filter(|name| !name.is_empty())?;
    let out = Command::new("rustup")
        .args(["which", "rustc", "--toolchain", &name])
        .output()
        .unwrap();
    assert!(out.status.success(), "no rustc of {name}");
    let rustc = PathBuf::from(String::from_utf8(out.stdout).unwrap().trim());
    let own = Path::new(env!("CARGO")).with_file_name("rustc");
    (rustc.canonicalize().unwrap() != own.canonicalize().unwrap_or(own)).then_some((name, rustc))
});

fn rustc() -> PathBuf {
    if let Some((_, rustc)) = &*OTHER {
        return rustc.clone();
    }
    let compiler = Path::new(env!("CARGO")).with_file_name("rustc");
    if compiler.is_file() {
        compiler
    } else {
        "rustc".into()
    }
}

/// The cargo of [`rustc`]'s toolchain. A build with another one would test
/// another layout of the target directory ([`per_unit_dirs`]).
fn cargo() -> PathBuf {
    match &*OTHER {
        Some((_, rustc)) => rustc.with_file_name("cargo"),
        None => env!("CARGO").into(),
    }
}

/// What [`rustc`] says of itself.
static VERSION: LazyLock<String> = LazyLock::new(|| {
    let out = Command::new(rustc()).arg("-vV").output().unwrap();
    assert!(out.status.success(), "{out:?}");
    String::from_utf8(out.stdout).unwrap()
});

fn nightly() -> bool {
    VERSION.contains("nightly") || VERSION.contains("dev")
}

/// Cargo gives each unit a directory of its own since 1.100. Only there can
/// the libraries of an executable leave their native code to its link, which
/// LLVM cannot make: rustc runs again instead. With the one `deps` of 1.99,
/// LLVM takes over a link as it does a library.
fn per_unit_dirs() -> bool {
    let minor = VERSION
        .strip_prefix("rustc 1.")
        .and_then(|v| v.split('.').next())
        .and_then(|v| v.parse::<u32>().ok());
    minor.unwrap_or_else(|| panic!("no rustc version in {:?}", *VERSION)) >= 100
}

/// The sessions of what LLVM compiles are portable on a nightly only.
fn llvm_sessions() -> bool {
    let portable = nightly();
    if !portable {
        eprintln!("skipped: on a stable rustc, LLVM's sessions are not portable");
    }
    portable
}

/// Run `scenario` with LLVM.
fn with_llvm(scenario: impl FnOnce(Option<&Path>)) {
    if llvm_sessions() {
        scenario(None);
    }
}

/// Run `scenario` with the Forge backend. CI names the plugin.
fn with_forge(scenario: impl FnOnce(Option<&Path>)) {
    let Some(plugin) = std::env::var_os("FORGE_BACKEND").map(PathBuf::from) else {
        assert_eq!(*OTHER, None, "no FORGE_BACKEND for FORGE_TOOLCHAIN");
        eprintln!("skipped: FORGE_BACKEND names no plugin");
        return;
    };
    assert!(plugin.is_file(), "FORGE_BACKEND: {}", plugin.display());
    scenario(Some(&plugin));
}

const FLAGS: &str = "-Zquery-dep-graph --cfg=proof -Ccodegen-units=16";

fn build(f: &Fixture, tree: &str, plugin: Option<&Path>) -> Command {
    let mut cmd = default_build(f, tree);
    match plugin {
        // A unit that went to LLVM would prove nothing about Forge.
        Some(plugin) => cmd.arg("--no-llvm-fallback").env("FORGE_BACKEND", plugin),
        None => cmd.arg("--llvm").env_remove("FORGE_BACKEND"),
    };
    cmd
}

fn default_build(f: &Fixture, tree: &str) -> Command {
    forge(f, tree, "build")
}

fn forge(f: &Fixture, tree: &str, verb: &str) -> Command {
    let mut cmd = f.command(env!("CARGO_BIN_EXE_forge"), tree);
    cmd.env("FORGE_CARGO", cargo());
    if !nightly() {
        // `FLAGS` are unstable, and cargo asks rustc about the target with
        // them, too. A stable toolchain may be the one that runs the tests:
        // scripts/ci/forge.sh takes the one `FORGE_BACKEND` was built for.
        cmd.env("RUSTC_BOOTSTRAP", "1");
    }
    cmd.args([verb, "--offline", "-j1"])
        .env("FORGE_VERBOSE", "1")
        .env("FORGE_NATIVE_CACHE", "0")
        .env("FORGE_STORE_INCREMENTAL", "1")
        .env("RUSTFLAGS", FLAGS);
    cmd
}

fn run(cmd: &mut Command) -> String {
    let out = cmd.output().unwrap();
    let log = String::from_utf8_lossy(&out.stderr).into_owned();
    assert!(out.status.success(), "{log}");
    log
}

fn fail(cmd: &mut Command) -> String {
    let out = cmd.output().unwrap();
    let log = String::from_utf8_lossy(&out.stderr).into_owned();
    assert!(!out.status.success(), "{log}");
    log
}

fn pack(log: &str, name: &str, fate: &str) -> bool {
    log.lines()
        .any(|line| line.contains(&format!("incr-pack {name} ")) && line.ends_with(fate))
}

fn restored(log: &str) -> bool {
    pack(log, "member", " restored")
}

fn edit(f: &Fixture, tree: &str, value: u32, proof: bool) {
    // A cold compile cannot satisfy this rustc assertion. A restore event
    // alone would only prove extraction, not reuse of an unchanged CGU.
    let assertion = if proof {
        r#"#![rustc_partition_reused(module="member-stable", cfg="proof")]"#
    } else {
        ""
    };
    write(
        f.dir.join(tree).join("member/src/lib.rs"),
        &format!(
            r#"
#![feature(rustc_attrs)]
#![allow(internal_features)]
{assertion}
pub mod stable {{
    #[inline(never)]
    pub fn identity(v: i32) -> i32 {{ v }}
}}
pub fn v() -> i32 {{ stable::identity({value}) }}
"#
        ),
    );
}

fn check(f: &Fixture, tree: &str, expected: i32) {
    let out = f
        .command(f.dir.join(tree).join("target/debug/app"), tree)
        .output()
        .unwrap();
    assert!(out.status.success());
    assert!(String::from_utf8_lossy(&out.stdout).starts_with(&format!("{expected} ")));
}

#[test]
fn divergent_first_builds_reuse_one_snapshot_with_private_writers_llvm() {
    with_llvm(|plugin| divergent_first_builds("divergent-llvm", plugin));
}

#[test]
fn divergent_first_builds_reuse_one_snapshot_with_private_writers_forge() {
    with_forge(|plugin| divergent_first_builds("divergent-forge", plugin));
}

fn divergent_first_builds(name: &str, plugin: Option<&Path>) {
    let f = Fixture::new(name);
    git(
        &f.dir.join("main"),
        &["worktree", "add", "-q", "-b", "three", "../three"],
    );
    edit(&f, "main", 1, false);
    let log = run(&mut build(&f, "main", plugin));
    assert!(pack(&log, "member", " stored"), "{log}");
    for (tree, value) in [("two", 2), ("three", 3)] {
        edit(&f, tree, value, true);
        let (ok, line) = f.seed(tree, &[]);
        assert!(ok && !line.contains(", 0 snapshot"), "{line}\n{log}");
        assert!(!f.dir.join(tree).join("target/debug/incremental").exists());
    }
    // An error in the crate is reported once and keeps the snapshot for the
    // build that fixes it.
    let source = f.dir.join("two/member/src/lib.rs");
    let good = fs::read_to_string(&source).unwrap();
    fs::write(&source, format!("{good}pub fn bad() -> i32 {{ \"no\" }}\n")).unwrap();
    let log = fail(&mut build(&f, "two", plugin));
    assert!(restored(&log), "{log}");
    assert_eq!(log.matches("error[E0308]").count(), 1, "{log}");
    fs::write(&source, good).unwrap();
    std::thread::scope(|scope| {
        for (tree, expected) in [("two", 42), ("three", 43)] {
            let f = &f;
            scope.spawn(move || {
                let log = run(&mut build(f, tree, plugin));
                assert!(restored(&log) && log.contains("miss member "), "{log}");
                check(f, tree, expected);
            });
        }
    });
    edit(&f, "two", 4, false);
    run(&mut build(&f, "two", plugin));
    check(&f, "two", 44);
    check(&f, "three", 43);
    check(&f, "main", 41);

    // The assertion is live with this backend: the same sources fail it
    // without a session.
    fs::remove_dir_all(f.dir.join("three/target")).unwrap();
    let log = fail(build(&f, "three", plugin).env("FORGE_HOME", f.dir.join("cold-home")));
    assert!(!restored(&log) && log.contains("member-stable"), "{log}");
}

#[test]
fn the_next_edit_starts_from_the_session_of_the_restored_build_llvm() {
    with_llvm(|plugin| next_edit("next-llvm", plugin));
}

#[test]
fn the_next_edit_starts_from_the_session_of_the_restored_build_forge() {
    with_forge(|plugin| next_edit("next-forge", plugin));
}

/// The build that restores a session leaves its own, here and in the store.
/// rustc 1.99 keeps the restored one next to it. Only the new one has the
/// module `added`, so rustc says which of them an edit started from.
fn next_edit(name: &str, plugin: Option<&Path>) {
    for lazy in [false, true] {
        let f = Fixture::new(&format!("{name}-{lazy}"));
        git(
            &f.dir.join("main"),
            &["worktree", "add", "-q", "-b", "three", "../three"],
        );
        // Each on its line: a function that moves is another one to rustc.
        let source = |tree: &str, value: i32, added: bool, reused: &[&str]| {
            let reused: String = reused
                .iter()
                .map(|module| {
                    format!("#![rustc_partition_reused(module=\"member-{module}\", cfg=\"proof\")] ")
                })
                .collect();
            let (module, call) = if added {
                (
                    "pub mod added { #[inline(never)] pub fn zero() -> i32 { 0 } }\n",
                    " + added::zero()",
                )
            } else {
                ("", "")
            };
            write(
                f.dir.join(tree).join("member/src/lib.rs"),
                &format!(
                    "#![feature(rustc_attrs)]\n#![allow(internal_features)]\n{reused}\n\
                     pub mod stable {{ #[inline(never)] pub fn identity(v: i32) -> i32 {{ v }} }}\n{module}\
                     pub fn v() -> i32 {{ stable::identity({value}){call} }}\n"
                ),
            );
        };
        let seed = |tree: &str, args: &[&str]| {
            let (ok, line) = f.seed(tree, args);
            assert!(ok && !line.contains(", 0 snapshot"), "{line}");
        };
        source("main", 1, false, &[]);
        let log = run(&mut build(&f, "main", plugin));
        assert!(pack(&log, "member", " stored"), "{log}");

        if lazy {
            // The first build hits the store, the first edit restores.
            source("two", 1, false, &[]);
            seed("two", &[]);
            let log = run(&mut build(&f, "two", plugin));
            assert!(log.contains("hit member ") && !restored(&log), "{log}");
        }
        source("two", 2, true, &["stable"]);
        if !lazy {
            seed("two", &[]);
        }
        let log = run(&mut build(&f, "two", plugin));
        assert!(restored(&log) && log.contains("miss member "), "{log}");
        // An edit after a hit is a warm one. Its session stays here.
        assert_eq!(pack(&log, "member", " stored"), !lazy, "{log}");
        check(&f, "two", 42);

        source("two", 3, true, &["stable", "added"]);
        let log = run(&mut build(&f, "two", plugin));
        assert!(!restored(&log) && log.contains("miss member "), "{log}");
        check(&f, "two", 43);
        if lazy {
            continue;
        }

        // The store has the new session too: it seeds another checkout.
        source("three", 4, true, &["stable", "added"]);
        seed("three", &["../two"]);
        let log = run(&mut build(&f, "three", plugin));
        assert!(restored(&log), "{log}");
        check(&f, "three", 44);
        // The session of `main` does not do for these modules.
        source("three", 5, true, &["stable", "added"]);
        seed("three", &["--force"]);
        let log = fail(&mut build(&f, "three", plugin));
        assert!(
            restored(&log)
                && log.contains("CGU-reuse for `member-added` is")
                && !log.contains("CGU-reuse for `member-stable` is"),
            "{log}"
        );
    }
}

/// `forge cache doctor --apply` with a budget of zero in `tree`: how many
/// finalized sessions there were, all of which it must remove.
#[cfg(any(target_os = "linux", target_os = "macos"))]
fn evict(f: &Fixture, tree: &str) -> usize {
    let sessions = || {
        let list = |dir: &Path| fs::read_dir(dir).unwrap().map(|e| e.unwrap().path()).filter(|p| p.is_dir()).collect::<Vec<_>>();
        list(&f.dir.join(tree).join("target/debug/incremental"))
            .iter()
            .flat_map(|krate| list(krate))
            .count()
    };
    let before = sessions();
    let out = f
        .command(env!("CARGO_BIN_EXE_forge"), tree)
        .args(["cache", "doctor", "--max-size=0", "--apply"])
        .env("FORGE_CARGO", env!("CARGO"))
        .output()
        .unwrap();
    let report = [out.stdout, out.stderr].concat();
    let report = String::from_utf8_lossy(&report);
    assert!(out.status.success(), "{report}");
    assert_eq!(sessions(), 0, "{report}");
    before
}

#[cfg(any(target_os = "linux", target_os = "macos"))]
#[test]
fn the_doctor_evicts_restored_sessions_and_no_snapshot_llvm() {
    with_llvm(|plugin| evicted_sessions("doctor-llvm", plugin));
}

#[cfg(any(target_os = "linux", target_os = "macos"))]
#[test]
fn the_doctor_evicts_restored_sessions_and_no_snapshot_forge() {
    with_forge(|plugin| evicted_sessions("doctor-forge", plugin));
}

/// The doctor frees local sessions. A snapshot is in the store: it still
/// seeds a worktree when the checkout it is from has no session left. What a
/// build made of it is as removable as any other session.
#[cfg(any(target_os = "linux", target_os = "macos"))]
fn evicted_sessions(name: &str, plugin: Option<&Path>) {
    let f = Fixture::new(name);
    edit(&f, "main", 1, false);
    let log = run(&mut build(&f, "main", plugin));
    assert!(pack(&log, "member", " stored"), "{log}");
    // `app` and `member`.
    assert_eq!(evict(&f, "main"), 2, "{log}");

    edit(&f, "two", 2, true);
    let (ok, line) = f.seed("two", &[]);
    assert!(ok && !line.contains(", 0 snapshot"), "{line}");
    let log = run(&mut build(&f, "two", plugin));
    assert!(restored(&log), "{log}");
    check(&f, "two", 42);
    assert_eq!(evict(&f, "two"), 2, "{log}");

    // Neither checkout needs what was removed.
    for (tree, value) in [("main", 3), ("two", 4)] {
        edit(&f, tree, value, false);
        run(&mut build(&f, tree, plugin));
        check(&f, tree, 40 + value as i32);
    }
}

/// Make the existing workspace dependency-free. The only possible reason
/// for a successful seed is then a portable session.
fn dependency_free(f: &Fixture, members: &str) {
    for tree in ["main", "two"] {
        write(
            f.dir.join(tree).join("Cargo.toml"),
            &format!("[workspace]\nmembers = [{members}]\nresolver = \"2\"\n"),
        );
    }
}

#[test]
fn an_edit_restores_its_crate_and_not_its_dependents_llvm() {
    with_llvm(|plugin| edited_crate_and_dependents("scope-llvm", plugin));
}

#[test]
fn an_edit_restores_its_crate_and_not_its_dependents_forge() {
    with_forge(|plugin| edited_crate_and_dependents("scope-forge", plugin));
}

fn edited_crate_and_dependents(name: &str, plugin: Option<&Path>) {
    let f = Fixture::new(name);
    dependency_free(&f, "\"member\", \"mid\"");
    for tree in ["main", "two"] {
        let mid = f.dir.join(tree).join("mid");
        write(
            mid.join("Cargo.toml"),
            "[package]\nname = \"mid\"\nversion = \"0.1.0\"\nedition = \"2021\"\n[dependencies]\nmember = { path = \"../member\" }\n",
        );
        write(mid.join("src/lib.rs"), "pub fn m() -> i32 { member::v() }");
    }
    let log = run(&mut build(&f, "main", plugin));
    for name in ["member", "mid"] {
        assert!(pack(&log, name, " stored"), "{name}: {log}");
    }
    let seed = || {
        let (ok, line) = f.seed("two", &["--force"]);
        assert!(ok && line.contains("2 snapshot"), "{line}\n{log}");
    };
    // The key of `mid` has the contents of `member`.
    let member = f.dir.join("two/member/src/lib.rs");
    let original = fs::read_to_string(&member).unwrap();
    fs::write(&member, "pub fn v() -> i32 { 2 }").unwrap();
    seed();
    let log = run(&mut build(&f, "two", plugin));
    assert!(restored(&log) && log.contains("miss mid "), "{log}");
    assert!(!pack(&log, "mid", " restored"), "{log}");

    // With `member` as it was, `mid` starts from its own snapshot.
    fs::write(&member, original).unwrap();
    write(
        f.dir.join("two/mid/src/lib.rs"),
        "pub fn m() -> i32 { member::v() + 1 }",
    );
    seed();
    let log = run(&mut build(&f, "two", plugin));
    assert!(
        log.contains("hit member ") && pack(&log, "mid", " restored"),
        "{log}"
    );
}

/// The compiler in front of the real one, for one crate. It notes what
/// generates the code of each rustc it runs: `llvm`, `forge`, or `forge+llvm`
/// (the plugin told to use LLVM). The files next to it change what it does.
struct Front<'a> {
    f: &'a Fixture,
    plugin: Option<&'a Path>,
    /// Leave out `--no-llvm-fallback`: what `forge build` does by itself.
    fallback: bool,
    /// The crate.
    name: &'a str,
    /// LLVM cannot take over within the unit: it would link libraries that
    /// left their native code to the link (or the unit is host code).
    /// rustc runs again without the session instead.
    again: bool,
    /// Build the release profile, with the flags cargo gives it.
    release: bool,
    /// LLVM compiles the crate in a build with the plugin.
    llvm: bool,
    /// More arguments for `forge build`.
    args: &'a [&'a str],
}

impl<'a> Front<'a> {
    fn new(f: &'a Fixture, plugin: Option<&'a Path>, fallback: bool) -> Self {
        Self::of("member", f, plugin, fallback)
    }

    fn of(name: &'a str, f: &'a Fixture, plugin: Option<&'a Path>, fallback: bool) -> Self {
        let script = r#"#!/bin/sh
case " $* " in *" --crate-name NAME "*) ;; *) exec RUSTC "$@" ;; esac
case " $* " in *codegen-backend=*) by=forge ;; *) by=llvm ;; esac
[ "${__FORGE_LLVM_CODEGEN:-0}" = 1 ] && by=forge+llvm
echo $by >> DIR/calls
# The plugin fails by itself: a panic, or something it does not support.
if [ $by = forge ] && [ -e DIR/panic ]; then export FORGE_TEST_PANIC=NAME; fi
if [ $by = forge ] && [ -e DIR/unsupported ]; then
    echo '{"$message_type":"diagnostic","message":"forge failed to compile member: unsupported","code":null,"level":"error","spans":[],"children":[],"rendered":"error: unsupported"}' >&2
    exit 1
fi
# One rustc dies once it has announced the metadata: the plugin panics, or
# rustc is done and is killed.
if [ -e DIR/panic-once ]; then rm DIR/panic-once; export FORGE_TEST_PANIC=NAME; fi
if [ -e DIR/abort-once ]; then rm DIR/abort-once; RUSTC "$@"; kill -ABRT $$; fi
# What LLVM compiles instead has other metadata.
if [ $by = forge+llvm ] && [ -e DIR/diverge ]; then exec RUSTC "$@" -Cmetadata=other; fi
[ -e DIR/poison ] || exec RUSTC "$@"
# The store only proves that a pack is what was stored. This session is bad
# from the start: the real rustc panics when it loads the query cache.
RUSTC "$@" || exit
for arg; do case $arg in incremental=*) dir=${arg#incremental=} ;; esac; done
[ -n "$dir" ] || exit 0
# The position of the footer, before the 13 bytes that end the file.
find "$dir" -name query-cache.bin | while read -r file; do
    size=$(wc -c < "$file")
    printf '\377\377\377\377\377\377\377\377' | dd of="$file" bs=1 seek=$((size - 21)) conv=notrunc 2>/dev/null
done
"#;
        let dir = f.dir.join("bin");
        common::write_executable(
            &dir.join("rustc"),
            &script
                .replace("RUSTC", &format!("{:?}", rustc()))
                .replace("DIR", &dir.display().to_string())
                .replace("NAME", name),
        );
        Front {
            f,
            plugin,
            fallback,
            name,
            again: false,
            release: false,
            llvm: false,
            args: &[],
        }
    }

    fn set(&self, what: &str, on: bool) {
        let file = self.f.dir.join("bin").join(what);
        if on {
            fs::write(file, "").unwrap();
        } else {
            fs::remove_file(file).unwrap();
        }
    }

    fn build(&self, tree: &str) -> Command {
        let _ = fs::remove_file(self.f.dir.join("bin/calls"));
        let mut cmd = if self.fallback {
            default_build(self.f, tree)
        } else {
            build(self.f, tree, self.plugin)
        };
        if let Some(plugin) = self.plugin {
            cmd.env("FORGE_BACKEND", plugin);
        }
        if self.release {
            cmd.arg("--release").env_remove("RUSTFLAGS");
        }
        cmd.args(self.args)
            .env("FORGE_RUSTC", self.f.dir.join("bin/rustc"));
        cmd
    }

    /// What generated the code of the crate in the last build, run by run.
    fn calls(&self) -> Vec<String> {
        let text = fs::read_to_string(self.f.dir.join("bin/calls")).unwrap_or_default();
        text.lines().map(str::to_owned).collect()
    }

    fn restored(&self, log: &str) -> bool {
        pack(log, self.name, " restored")
    }

    /// The store of a build of `main` whose session of the crate is bad.
    fn poisoned_main(&self) {
        self.set("poison", true);
        let log = run(&mut self.build("main"));
        assert!(pack(&log, self.name, " stored"), "{log}");
        self.set("poison", false);
    }

    fn seed(&self, tree: &str) {
        let (ok, line) = self.f.seed(tree, &[]);
        assert!(ok && !line.contains(", 0 snapshot"), "{line}");
    }

    /// `tree` gets the session of `main` for its next edit: from its
    /// reference, or, `lazy`, from the pointer that a hit leaves.
    fn stage(&self, tree: &str, lazy: bool) {
        self.seed(tree);
        if lazy {
            let log = run(&mut self.build(tree));
            assert!(log.contains(&format!("hit {} ", self.name)), "{log}");
            assert!(!self.restored(&log), "{log}");
        }
    }

    fn value(&self, tree: &str, value: i32) {
        let source = self.f.dir.join(tree).join("member/src/lib.rs");
        write(source, &format!("pub fn v() -> i32 {{ {value} }}"));
    }

    /// The build that meets the bad session. The crash is said, by rustc or
    /// by Forge, and nothing is remembered of it.
    fn crashes(&self, tree: &str) {
        let mut cmd = self.build(tree);
        let log = if self.fallback {
            run(&mut cmd)
        } else {
            fail(&mut cmd)
        };
        assert!(self.restored(&log), "{log}");
        assert!(log.contains("MemDecoder exhausted"), "{log}");
        let said = format!(
            "rustc crashed on `{}` with an incremental session restored",
            self.name
        );
        assert_eq!(log.matches(&said).count(), 1, "{log}");
        assert!(!log.contains("the Forge backend panicked"), "{log}");
        let (again, llvm) = (self.fallback && self.again, self.fallback && !self.again);
        assert_eq!(log.contains("using LLVM"), llvm, "{log}");
        assert_eq!(
            log.contains("rustc was run again without that session"),
            again,
            "{log}"
        );
        // The report of rustc once, if the build failed on it, and nothing
        // run again but what Forge says.
        let shown = log.matches("the compiler unexpectedly panicked").count();
        assert_eq!(shown, usize::from(!self.fallback), "{log}");
        let expected: &[&str] = match (self.plugin, self.fallback) {
            (_, true) if self.llvm => &["llvm", "llvm"],
            (None, _) => &["llvm"],
            _ if self.llvm => &["llvm"],
            (_, false) => &["forge"],
            (_, true) if again => &["forge", "forge"],
            (_, true) => &["forge", "forge+llvm"],
        };
        assert_eq!(self.calls(), expected, "{log}");
        assert_eq!(llvm_only(self.f), [""; 0], "{log}");
        // rustc's report file is only of use to who sees the crash.
        assert!(!self.fallback || self.reports(tree) == 0, "{log}");
    }

    /// The same crash where rustc could load a proc-macro of Forge's. It is
    /// run again before that one is blamed, and that run had no session.
    fn confirmed(&self, log: &str) {
        assert!(
            self.restored(log) && log.contains("nothing is blamed"),
            "{log}"
        );
        assert!(!log.contains("forge: warning"), "{log}");
        assert_eq!(self.calls(), ["forge", "forge"], "{log}");
        assert_eq!(llvm_only(self.f), [""; 0], "{log}");
    }

    fn reports(&self, tree: &str) -> usize {
        fs::read_dir(self.f.dir.join(tree))
            .unwrap()
            .filter(|e| {
                let name = e.as_ref().unwrap().file_name();
                name.to_string_lossy().starts_with("rustc-ice-")
            })
            .count()
    }

    /// rustc dies once it has announced its metadata, on a good session and
    /// with a warning before that. The build goes on in the same cargo run,
    /// which hears of the crate, of its warning and of its own end once, and
    /// of no error.
    fn dies_late(&self, tree: &str, how: &str, expected: &[&str]) -> String {
        self.set(how, true);
        let known = llvm_only(self.f);
        let out = self
            .build(tree)
            .arg("--message-format=json")
            .output()
            .unwrap();
        let log = String::from_utf8_lossy(&out.stderr).into_owned();
        let json = String::from_utf8_lossy(&out.stdout).into_owned();
        assert!(out.status.success(), "{how}: {log}\n{json}");
        assert!(self.restored(&log), "{how}: {log}");
        assert_eq!(self.calls(), expected, "{how}: {log}");
        assert!(!self.f.dir.join("bin").join(how).exists());
        let said = format!("rustc crashed on `{}` with an", self.name);
        assert_eq!(log.matches(&said).count(), 1, "{how}: {log}");
        for shown in [
            "could not compile",
            "unexpectedly panicked",
            "new cargo run",
        ] {
            assert!(!log.contains(shown), "{how}: {log}");
        }
        let count = |all: &[&str]| {
            json.lines()
                .filter(|line| all.iter().all(|what| line.contains(what)))
                .count()
        };
        let target = format!("\"name\":\"{}\"", self.name);
        for (what, times) in [
            ([r#""reason":"compiler-artifact""#, target.as_str()], 1),
            ([r#""reason":"compiler-message""#, "unused variable"], 1),
            ([r#""reason":"build-finished""#, r#""success":true"#], 1),
            ([r#""reason":"build-finished""#, r#""success":false"#], 0),
            ([r#""reason":"compiler-message""#, r#""level":"error"#], 0),
        ] {
            assert_eq!(count(&what), times, "{how}: {what:?}\n{json}");
        }
        assert_eq!(llvm_only(self.f), known, "{how}: {log}");
        assert_eq!(self.reports(tree), 0, "{how}: {log}");
        log
    }

    /// The backend asked for compiles the crate, at once and without the
    /// store's session.
    fn compiled(&self, tree: &str) {
        let log = run(&mut self.build(tree));
        assert!(
            log.contains(&format!("miss {} ", self.name)) && !self.restored(&log),
            "{log}"
        );
        assert!(
            !log.contains("forge: warning") && !log.contains("rustc crashed"),
            "{log}"
        );
        assert_eq!(
            self.calls(),
            [if self.plugin.is_some() {
                "forge"
            } else {
                "llvm"
            }],
            "{log}"
        );
        assert_eq!(llvm_only(self.f), [""; 0], "{log}");
    }

    fn compiles(&self, tree: &str, expected: i32) {
        self.compiled(tree);
        check(self.f, tree, expected);
    }
}

/// What the store remembers as LLVM's: `<crate>: <reason>`.
fn llvm_only(f: &Fixture) -> Vec<String> {
    let dir = f.dir.join("forge-home/store/v2/llvm-only");
    fs::read_dir(dir)
        .into_iter()
        .flatten()
        .map(|entry| entry.unwrap())
        .filter(|entry| entry.file_name().len() == 64)
        .map(|entry| fs::read_to_string(entry.path()).unwrap())
        .collect()
}

#[test]
fn a_snapshot_that_crashes_rustc_is_used_once_llvm() {
    with_llvm(|plugin| crashing_snapshot("crash-llvm", plugin, false));
}

#[test]
fn a_snapshot_that_crashes_rustc_is_used_once_forge() {
    with_forge(|plugin| crashing_snapshot("crash-forge", plugin, false));
}

#[test]
fn a_snapshot_that_crashes_rustc_is_used_once_forge_or_llvm() {
    with_forge(|plugin| crashing_snapshot("crash-default", plugin, true));
}

fn crashing_snapshot(name: &str, plugin: Option<&Path>, fallback: bool) {
    let f = Fixture::new(name);
    git(
        &f.dir.join("main"),
        &["worktree", "add", "-q", "-b", "three", "../three"],
    );
    let front = Front::new(&f, plugin, fallback);
    front.poisoned_main();
    front.value("two", 2);
    front.seed("two");
    front.crashes("two");
    if fallback {
        check(&f, "two", 42);
        front.value("two", 3);
        front.compiles("two", 43);
    } else {
        assert!(f.dir.join("two/target/debug/.forge-seeded").is_file());
        front.compiles("two", 42);
    }
    // `main` still names the snapshot, so another worktree meets it, once.
    front.value("three", 4);
    front.seed("three");
    front.crashes("three");
    front.value("three", 5);
    front.compiles("three", 45);
}

#[test]
fn a_session_restored_after_a_hit_that_crashes_rustc_is_used_once_llvm() {
    with_llvm(|plugin| crashing_lazy_session("crash-lazy-llvm", plugin, false));
}

#[test]
fn a_session_restored_after_a_hit_that_crashes_rustc_is_used_once_forge() {
    with_forge(|plugin| crashing_lazy_session("crash-lazy-forge", plugin, false));
}

#[test]
fn a_session_restored_after_a_hit_that_crashes_rustc_is_used_once_forge_or_llvm() {
    with_forge(|plugin| crashing_lazy_session("crash-lazy-default", plugin, true));
}

/// rustc compiled the crate, and a warning quotes what it would say of its own
/// crash. The session and the only run count, where LLVM could take over
/// (`member`) and where rustc would run again (`top`).
#[test]
fn a_warning_that_quotes_a_crash_is_none() {
    const QUOTE: &str =
        "#[deprecated(note = \"internal compiler error\")]\nfn old() {}\npub fn quote() { old() }\n";
    with_forge(|plugin| {
        for (top, lazy) in [(false, false), (false, true), (true, false), (true, true)] {
            let f = Fixture::new(&format!("quote-{top}-{lazy}"));
            let linked = top.then(|| Linked::new(&f, plugin, true, false));
            let member = (!top).then(|| Front::new(&f, plugin, true));
            let front = linked.as_ref().map_or_else(|| member.as_ref().unwrap(), |l| &l.front);
            let edit = |value: i32, more: &str| match &linked {
                Some(linked) => linked.source("two", value, more),
                None => write(
                    f.dir.join("two/member/src/lib.rs"),
                    &format!("pub fn v() -> i32 {{ {value} }}\n{more}"),
                ),
            };
            let verify = |value: i32| match &linked {
                Some(linked) => linked.check("two", value),
                None => check(&f, "two", 40 + value),
            };
            let log = run(&mut front.build("main"));
            assert!(pack(&log, front.name, " stored"), "{log}");
            front.stage("two", lazy);
            edit(2, QUOTE);
            let log = run(&mut front.build("two"));
            assert!(front.restored(&log), "{log}");
            assert_eq!(log.matches("internal compiler error").count(), 1, "{log}");
            assert_eq!(front.calls(), ["forge"], "{log}");
            assert!(!log.contains("rustc crashed"), "{log}");
            assert_eq!(pack(&log, front.name, " stored"), !lazy, "{log}");
            verify(2);
            let profile = if top { "release" } else { "debug" };
            let sessions = fs::read_dir(f.dir.join("two/target").join(profile).join("incremental"))
                .unwrap()
                .map(|e| e.unwrap())
                .filter(|e| e.file_name().to_string_lossy().starts_with(&format!("{}-", front.name)))
                .flat_map(|e| fs::read_dir(e.path()).unwrap())
                .filter(|e| e.as_ref().unwrap().path().is_dir())
                .count();
            assert!(sessions >= 1, "{log}");
            edit(3, "");
            front.compiled("two");
            verify(3);
        }
    });
}

/// A check takes neither a seeded snapshot nor what a hit left for the next
/// edit: both are still there for the build after it.
#[test]
fn a_check_restores_no_session() {
    with_forge(|plugin| {
        for lazy in [false, true] {
            let f = Fixture::new(&format!("check-{lazy}"));
            let front = Front::new(&f, plugin, true);
            front.poisoned_main();
            front.stage("two", lazy);
            for value in [2, 3] {
                front.value("two", value);
                let log = run(forge(&f, "two", "check")
                    .env("FORGE_BACKEND", plugin.unwrap())
                    .env("FORGE_RUSTC", f.dir.join("bin/rustc")));
                assert!(log.contains("miss member "), "{log}");
                assert!(!restored(&log) && !log.contains("rustc crashed"), "{log}");
            }
            front.crashes("two");
            check(&f, "two", 43);
        }
    });
}

/// The first build of the seeded worktree hits the store, and its first edit
/// loads the session.
fn crashing_lazy_session(name: &str, plugin: Option<&Path>, fallback: bool) {
    let f = Fixture::new(name);
    let front = Front::new(&f, plugin, fallback);
    front.poisoned_main();
    front.seed("two");
    let log = run(&mut front.build("two"));
    assert!(log.contains("hit member ") && !restored(&log), "{log}");
    front.value("two", 2);
    front.crashes("two");
    front.value("two", 3);
    front.compiles("two", 43);
}

/// The crash comes once rustc has announced the metadata, which cargo would
/// start the dependents with. Cargo hears of it only from a rustc that
/// compiled the crate, so it does not matter that LLVM's is another one.
#[test]
fn a_crash_after_the_metadata_takes_one_cargo_run() {
    with_forge(|plugin| {
        for (how, lazy) in [
            ("panic-once", false),
            ("panic-once", true),
            ("abort-once", false),
            ("abort-once", true),
        ] {
            let f = Fixture::new(&format!("late-{how}-{lazy}"));
            let front = Front::new(&f, plugin, true);
            run(&mut front.build("main"));
            front.stage("two", lazy);
            front.set("diverge", true);
            write(
                f.dir.join("two/member/src/lib.rs"),
                "pub fn v() -> i32 { let unused = 1; 2 }",
            );
            let log = front.dies_late("two", how, &["forge", "forge+llvm"]);
            assert!(log.contains("in this build only"), "{log}");
            check(&f, "two", 42);
            front.set("diverge", false);
            // Cargo has nothing to do, and Forge compiles the next edit.
            run(&mut front.build("two"));
            assert_eq!(front.calls(), [""; 0]);
            front.value("two", 3);
            front.compiles("two", 43);
        }
    });
}

/// LLVM compiles `member` because of what an earlier build found. Its bad
/// session, or its late crash, does not fail a build that allows LLVM.
#[test]
fn a_session_of_an_llvm_only_crate_that_crashes_rustc_is_used_once() {
    if !llvm_sessions() {
        return;
    }
    with_forge(|plugin| {
        for (how, lazy) in [
            ("poison", false),
            ("poison", true),
            ("abort-once", false),
            ("abort-once", true),
        ] {
            let f = Fixture::new(&format!("marked-{how}-{lazy}"));
            let front = Front::new(&f, plugin, true);
            front.set("unsupported", true);
            run(&mut front.build("main"));
            assert_eq!(front.calls(), ["forge", "forge+llvm"]);
            let known = llvm_only(&f);
            assert_eq!(known.len(), 1);
            // LLVM's own session goes to the store.
            fs::remove_dir_all(f.dir.join("main/target")).unwrap();
            if how == "poison" {
                front.poisoned_main();
            } else {
                run(&mut front.build("main"));
            }
            assert_eq!(front.calls(), ["llvm"]);
            front.stage("two", lazy);
            write(
                f.dir.join("two/member/src/lib.rs"),
                "pub fn v() -> i32 { let unused = 1; 2 }",
            );
            let again = &["llvm", "llvm"];
            let log = if how == "poison" {
                let log = run(&mut front.build("two"));
                assert!(restored(&log), "{log}");
                assert!(log.contains("MemDecoder exhausted"), "{log}");
                assert!(!log.contains("could not compile"), "{log}");
                assert_eq!(log.matches("unused variable").count(), 1, "{log}");
                assert_eq!(front.calls(), again, "{log}");
                log
            } else {
                front.dies_late("two", how, again)
            };
            let note = "rustc was run again without that session";
            assert_eq!(log.matches(note).count(), 1, "{log}");
            assert_eq!(llvm_only(&f), known, "{log}");
            check(&f, "two", 42);
            front.value("two", 3);
            let log = run(&mut front.build("two"));
            assert!(!restored(&log), "{log}");
            assert_eq!(front.calls(), ["llvm"], "{log}");
            check(&f, "two", 43);
        }
    });
}

/// With `--llvm` or `--no-llvm-fallback`, the sources can go back to what the
/// store has after the crash. That is a hit like any other: it brings the
/// session back for the next edit, which meets it once more.
#[test]
fn a_hit_after_the_crash_brings_the_session_back_llvm() {
    with_llvm(|plugin| hit_after_the_crash("hit-again-llvm", plugin));
}

#[test]
fn a_hit_after_the_crash_brings_the_session_back_forge() {
    with_forge(|plugin| hit_after_the_crash("hit-again-forge", plugin));
}

fn hit_after_the_crash(name: &str, plugin: Option<&Path>) {
    let f = Fixture::new(name);
    let front = Front::new(&f, plugin, false);
    front.poisoned_main();
    front.value("two", 2);
    front.seed("two");
    front.crashes("two");
    front.value("two", 1);
    let log = run(&mut front.build("two"));
    assert!(log.contains("hit member "), "{log}");
    front.value("two", 3);
    front.crashes("two");
    front.compiles("two", 43);
}

/// `top`, an executable or a C library that links `member`, in a release
/// profile with sessions. Forge leaves the native code of `member` to that
/// link, so LLVM cannot take the unit over within the call.
struct Linked<'a> {
    front: Front<'a>,
    cdylib: bool,
}

impl<'a> Linked<'a> {
    fn new(f: &'a Fixture, plugin: Option<&'a Path>, fallback: bool, cdylib: bool) -> Self {
        let lib = if cdylib {
            "[lib]\ncrate-type = [\"cdylib\"]\n"
        } else {
            ""
        };
        for tree in ["main", "two"] {
            let root = f.dir.join(tree);
            write(
                root.join("Cargo.toml"),
                &format!(
                    "[package]\nname = \"top\"\nversion = \"0.1.0\"\nedition = \"2021\"\n{lib}[workspace]\nmembers = [\"member\"]\n\
                     [dependencies]\nmember = {{ path = \"member\" }}\n[profile.release]\nincremental = true\n"
                ),
            );
            write(
                root.join("member/src/lib.rs"),
                "pub fn v(n: i32) -> i32 { n + 40 }",
            );
            fs::remove_file(root.join("src/main.rs")).unwrap();
        }
        let mut front = Front::of("top", f, plugin, fallback);
        front.again = per_unit_dirs();
        front.release = true;
        let linked = Linked { front, cdylib };
        for tree in ["main", "two"] {
            linked.edit(tree, 1);
        }
        linked
    }

    fn root(&self, tree: &str) -> PathBuf {
        self.front.f.dir.join(tree)
    }

    /// `value` is what the executable prints, and is in the library's data.
    fn source(&self, tree: &str, value: i32, more: &str) {
        let (file, code) = if self.cdylib {
            (
                "src/lib.rs",
                format!(
                    "#[no_mangle] pub static MARK: [u8; 13] = *b\"mark-{value:08}\";\n\
                     #[no_mangle] pub extern \"C\" fn top() -> i32 {{ member::v({value}) }}"
                ),
            )
        } else {
            (
                "src/main.rs",
                format!("fn main() {{ println!(\"{{}}\", member::v({value})); }}"),
            )
        };
        write(self.root(tree).join(file), &format!("{code}\n{more}"));
    }

    fn edit(&self, tree: &str, value: i32) {
        self.source(tree, value, "");
    }

    /// The artifact comes from these sources and no others.
    fn check(&self, tree: &str, value: i32) {
        let dir = self.root(tree).join("target/release");
        if self.cdylib {
            let name = format!("libtop{}", std::env::consts::DLL_SUFFIX);
            let bytes = fs::read(dir.join(name)).unwrap();
            let marks: Vec<&[u8]> = bytes
                .windows(13)
                .filter(|w| w.starts_with(b"mark-0"))
                .collect();
            let expected = format!("mark-{value:08}");
            assert!(
                !marks.is_empty() && marks.iter().all(|m| *m == expected.as_bytes()),
                "{expected}: {marks:?}"
            );
        } else {
            let out = Command::new(dir.join("top")).output().unwrap();
            assert_eq!(
                String::from_utf8_lossy(&out.stdout),
                format!("{}\n", value + 40)
            );
        }
    }
}

/// Each kind of linked crate, its session restored on the first build of the
/// seeded worktree or, `lazy`, on the first edit after a hit.
fn linked(name: &str, plugin: Option<&Path>, fallback: bool, scenario: impl Fn(&Linked<'_>)) {
    for (kind, cdylib) in [("bin", false), ("cdylib", true)] {
        for (when, lazy) in [("seeded", false), ("lazy", true)] {
            eprintln!("{kind} {when}");
            let f = Fixture::new(&format!("{name}-{kind}-{when}"));
            let top = Linked::new(&f, plugin, fallback, cdylib);
            top.front.poisoned_main();
            if !lazy {
                top.edit("two", 2);
            }
            top.front.seed("two");
            if lazy {
                let log = run(&mut top.front.build("two"));
                assert!(
                    log.contains("hit top ") && !top.front.restored(&log),
                    "{log}"
                );
                top.edit("two", 2);
            }
            scenario(&top);
        }
    }
}

#[test]
fn a_release_link_whose_session_crashes_rustc_llvm() {
    with_llvm(|plugin| crashing_link("crash-link-llvm", plugin, false));
}

#[test]
fn a_release_link_whose_session_crashes_rustc_forge() {
    with_forge(|plugin| crashing_link("crash-link-forge", plugin, false));
}

#[test]
fn a_release_link_whose_session_crashes_rustc_forge_or_llvm() {
    with_forge(|plugin| crashing_link("crash-link-default", plugin, true));
}

fn crashing_link(name: &str, plugin: Option<&Path>, fallback: bool) {
    linked(name, plugin, fallback, |top| {
        top.front.crashes("two");
        if !fallback {
            // Failed once, as the note says.
            top.front.compiled("two");
        }
        top.check("two", 2);
        // The rustc that ran without the session left a good one.
        top.edit("two", 3);
        top.front.compiled("two");
        top.check("two", 3);
    });
}

/// The reference to the bad session cannot be removed. That does not fail a
/// build that goes on without it, and one that fails says so.
#[test]
fn a_reference_that_cannot_be_removed() {
    use std::os::unix::fs::PermissionsExt;
    with_forge(|plugin| {
        for fallback in [true, false] {
            let f = Fixture::new(&format!("kept-{fallback}"));
            let top = Linked::new(&f, plugin, fallback, false);
            top.front.poisoned_main();
            top.edit("two", 2);
            top.front.seed("two");
            let dir = f.dir.join("two/target/release/.forge-snapshots");
            let mode = |mode| fs::set_permissions(&dir, fs::Permissions::from_mode(mode)).unwrap();
            mode(0o555);
            if fs::write(dir.join("probe"), "").is_ok() {
                eprintln!("skipped: this user writes to read-only directories");
                return;
            }
            let kept = "could not be removed from this target directory";
            if fallback {
                top.front.crashes("two");
            } else {
                for _ in 0..2 {
                    let log = fail(&mut top.front.build("two"));
                    assert!(top.front.restored(&log) && log.contains(kept), "{log}");
                    assert!(!log.contains("the next build compiles it"), "{log}");
                }
            }
            mode(0o755);
            if !fallback {
                top.front.crashes("two");
                top.front.compiled("two");
            }
            top.check("two", 2);
            // The build that succeeded ends what the seed brought.
            top.edit("two", 3);
            top.front.compiled("two");
            top.check("two", 3);
        }
    });
}

/// The rustc that runs without the session says whose failure it is. Where
/// LLVM takes over, a panic of the backend tells at the next compile.
#[test]
fn a_release_link_without_its_session_fails_by_itself() {
    with_forge(|plugin| {
        linked("blame-link", plugin, true, |top| {
            let front = &top.front;
            // An error of the crate behind the crash: said once.
            top.source("two", 2, "pub fn bad() -> i32 { \"no\" }");
            let log = fail(&mut front.build("two"));
            assert!(front.restored(&log), "{log}");
            let (said, second) = if front.again {
                ("rustc was run again without that session", "forge")
            } else {
                ("the next build compiles it without that session", "forge+llvm")
            };
            assert!(log.contains(said), "{log}");
            assert_eq!(log.matches("error[E0308]").count(), 1, "{log}");
            assert!(!log.contains("the compiler unexpectedly panicked"), "{log}");
            assert_eq!(front.calls(), ["forge", second], "{log}");
            assert_eq!(llvm_only(front.f), [""; 0], "{log}");
            top.edit("two", 3);
            front.compiled("two");
            top.check("two", 3);
        });
        linked("panic-link", plugin, true, |top| {
            // The backend panics without the session too: that counts.
            let front = &top.front;
            front.set("panic", true);
            let mut log = run(&mut front.build("two"));
            assert!(front.restored(&log), "{log}");
            let mut value = 2;
            if front.again {
                // The front-end runs cargo again with LLVM.
                assert_eq!(front.calls(), ["forge", "forge", "llvm"], "{log}");
            } else {
                assert_eq!(front.calls(), ["forge", "forge+llvm"], "{log}");
                assert_eq!(llvm_only(front.f), [""; 0], "{log}");
                top.check("two", value);
                value = 3;
                top.edit("two", value);
                log = run(&mut front.build("two"));
                assert!(!front.restored(&log), "{log}");
                assert_eq!(front.calls(), ["forge", "forge+llvm"], "{log}");
            }
            assert!(log.contains("the Forge backend panicked on `top`"), "{log}");
            let known = llvm_only(front.f);
            assert!(
                known.len() == 1
                    && known[0].starts_with("top: the backend panicked at ")
                    && known[0].contains("FORGE_TEST_PANIC"),
                "{known:?}"
            );
            top.check("two", value);
        });
    });
}

/// `member` uses the proc-macro `mac` of the workspace.
#[cfg(any(target_os = "macos", target_env = "gnu"))]
fn with_macro(name: &str) -> Fixture {
    let f = Fixture::new(name);
    for tree in ["main", "two"] {
        let root = f.dir.join(tree);
        write(
            root.join("mac/Cargo.toml"),
            "[package]\nname = \"mac\"\nversion = \"0.1.0\"\nedition = \"2021\"\n[lib]\nproc-macro = true\n",
        );
        write(
            root.join("mac/src/lib.rs"),
            "#[proc_macro]\npub fn id(t: proc_macro::TokenStream) -> proc_macro::TokenStream { t }",
        );
        write(
            root.join("member/Cargo.toml"),
            "[package]\nname = \"member\"\nversion = \"0.1.0\"\nedition = \"2021\"\n[dependencies]\nmac = { path = \"../mac\" }\n",
        );
        write(
            root.join("member/src/lib.rs"),
            "pub fn v() -> i32 { mac::id!(1) }",
        );
    }
    f
}

/// The bad session crashes rustc before macro expansion is over. With a
/// proc-macro of Forge's to load, rustc is run again before that one is
/// blamed, as Forge says. The second run must not get the session too.
#[cfg(any(target_os = "macos", target_env = "gnu"))]
#[test]
fn a_restored_session_that_crashes_rustc_does_not_blame_a_proc_macro() {
    with_forge(|plugin| {
        for lazy in [false, true] {
            let f = with_macro(&format!("crash-macro-{lazy}"));
            let front = Front::new(&f, plugin, true);
            front.poisoned_main();
            front.seed("two");
            if lazy {
                let log = run(&mut front.build("two"));
                assert!(log.contains("hit member ") && !restored(&log), "{log}");
            }
            write(
                f.dir.join("two/member/src/lib.rs"),
                "pub fn v() -> i32 { mac::id!(2) }",
            );
            let log = run(&mut front.build("two"));
            front.confirmed(&log);
            check(&f, "two", 42);
        }
    });
}

/// The session is the proc-macro's own. LLVM does not take host code over
/// within the call either.
#[cfg(any(target_os = "macos", target_env = "gnu"))]
#[test]
fn a_proc_macro_whose_session_crashes_rustc_is_compiled_again() {
    with_forge(|plugin| {
        for lazy in [false, true] {
            let f = with_macro(&format!("crash-own-macro-{lazy}"));
            let mut front = Front::of("mac", &f, plugin, true);
            front.again = true;
            front.poisoned_main();
            front.seed("two");
            if lazy {
                let log = run(&mut front.build("two"));
                assert!(log.contains("hit mac ") && !front.restored(&log), "{log}");
            }
            for (value, crashes) in [(2, true), (3, false)] {
                write(
                    f.dir.join("two/mac/src/lib.rs"),
                    &format!(
                        "#[proc_macro]\npub fn id(_: proc_macro::TokenStream) -> proc_macro::TokenStream {{ \"{value}\".parse().unwrap() }}"
                    ),
                );
                if crashes && lazy && !per_unit_dirs() {
                    // The one `deps` holds the proc-macro of the hit.
                    front.confirmed(&run(&mut front.build("two")));
                } else if crashes {
                    front.crashes("two");
                } else {
                    front.compiled("two");
                }
                check(&f, "two", 40 + value);
            }
        }
    });
}

/// `--no-host-macros`: the proc-macro is LLVM's in a build with the plugin.
#[cfg(any(target_os = "macos", target_env = "gnu"))]
#[test]
fn a_proc_macro_of_llvm_whose_session_crashes_rustc_is_compiled_again() {
    if !llvm_sessions() {
        return;
    }
    with_forge(|plugin| {
        for (fallback, lazy) in [(true, false), (true, true), (false, false), (false, true)] {
            let f = with_macro(&format!("crash-llvm-macro-{fallback}-{lazy}"));
            let mut front = Front::of("mac", &f, plugin, fallback);
            front.again = true;
            front.llvm = true;
            front.args = &["--no-host-macros"];
            front.poisoned_main();
            front.stage("two", lazy);
            write(
                f.dir.join("two/mac/src/lib.rs"),
                "#[proc_macro]\npub fn id(_: proc_macro::TokenStream) -> proc_macro::TokenStream { \"2\".parse().unwrap() }",
            );
            front.crashes("two");
            if !fallback {
                let log = run(&mut front.build("two"));
                assert!(!front.restored(&log), "{log}");
                assert_eq!(front.calls(), ["llvm"], "{log}");
            }
            check(&f, "two", 42);
        }
    });
}

/// In a `panic = "abort"` build, a library of the proc-macro is host code,
/// which has no inline fallback. It crashes once its metadata is out.
#[cfg(any(target_os = "macos", target_env = "gnu"))]
#[test]
fn a_host_library_that_crashes_after_its_metadata_is_compiled_again() {
    with_forge(|plugin| {
        for (how, lazy) in [
            ("panic-once", false),
            ("panic-once", true),
            ("abort-once", false),
            ("abort-once", true),
        ] {
            let f = with_macro(&format!("late-host-{how}-{lazy}"));
            for tree in ["main", "two"] {
                let root = f.dir.join(tree);
                write(
                    root.join("help/Cargo.toml"),
                    "[package]\nname = \"help\"\nversion = \"0.1.0\"\nedition = \"2021\"\n",
                );
                write(root.join("help/src/lib.rs"), "pub fn n() -> i32 { 1 }");
                write(
                    root.join("mac/Cargo.toml"),
                    "[package]\nname = \"mac\"\nversion = \"0.1.0\"\nedition = \"2021\"\n[lib]\nproc-macro = true\n[dependencies]\nhelp = { path = \"../help\" }\n",
                );
                write(
                    root.join("mac/src/lib.rs"),
                    "#[proc_macro]\npub fn id(_: proc_macro::TokenStream) -> proc_macro::TokenStream { help::n().to_string().parse().unwrap() }",
                );
                let manifest = root.join("Cargo.toml");
                let text = fs::read_to_string(&manifest).unwrap();
                fs::write(manifest, text + "[profile.dev]\npanic = \"abort\"\n").unwrap();
            }
            let front = Front::of("help", &f, plugin, true);
            run(&mut front.build("main"));
            front.stage("two", lazy);
            write(
                f.dir.join("two/help/src/lib.rs"),
                "pub fn n() -> i32 { let unused = 1; 2 }",
            );
            let log = front.dies_late("two", how, &["forge", "forge"]);
            assert!(
                log.contains("rustc was run again without that session"),
                "{log}"
            );
            check(&f, "two", 42);
        }
    });
}

/// With a good snapshot, what fails is the source or the backend.
#[test]
fn a_restored_snapshot_does_not_hide_whose_failure_it_is() {
    with_forge(|plugin| {
        let f = Fixture::new("blame");
        git(
            &f.dir.join("main"),
            &["worktree", "add", "-q", "-b", "three", "../three"],
        );
        let front = Front::new(&f, plugin, true);
        let log = run(&mut front.build("main"));
        assert!(pack(&log, "member", " stored"), "{log}");

        // An error of the crate: said once, and the snapshot stays.
        write(
            f.dir.join("two/member/src/lib.rs"),
            "pub fn v() -> i32 { \"no\" }",
        );
        front.seed("two");
        for _ in 0..2 {
            let log = fail(&mut front.build("two"));
            assert!(restored(&log) && !log.contains("rustc crashed"), "{log}");
            assert_eq!(log.matches("error[E0308]").count(), 1, "{log}");
            assert_eq!(front.calls(), ["forge"], "{log}");
            assert_eq!(llvm_only(&f), [""; 0], "{log}");
        }

        // The plugin panics. On a restored session that proves nothing yet;
        // on the next compile, without one, it does.
        front.set("panic", true);
        front.value("two", 2);
        let log = run(&mut front.build("two"));
        assert!(
            restored(&log)
                && log.contains("rustc crashed on `member`")
                && log.contains("FORGE_TEST_PANIC"),
            "{log}"
        );
        assert_eq!(front.calls(), ["forge", "forge+llvm"], "{log}");
        assert_eq!(llvm_only(&f), [""; 0], "{log}");
        front.value("two", 3);
        let log = run(&mut front.build("two"));
        assert!(
            !restored(&log) && log.contains("the Forge backend panicked on `member`"),
            "{log}"
        );
        assert_eq!(front.calls(), ["forge", "forge+llvm"], "{log}");
        let known = llvm_only(&f);
        assert!(
            known.len() == 1 && known[0].starts_with("member: the backend panicked at "),
            "{known:?}"
        );
        front.value("two", 4);
        run(&mut front.build("two"));
        assert_eq!(front.calls(), ["llvm"]);
        check(&f, "two", 44);
        front.set("panic", false);

        // What the backend says it does not support is no crash: remembered
        // at once, restored session or not.
        fs::remove_dir_all(f.dir.join("forge-home/store/v2/llvm-only")).unwrap();
        front.set("unsupported", true);
        front.value("three", 5);
        front.seed("three");
        let log = run(&mut front.build("three"));
        assert!(
            restored(&log) && log.contains("the Forge backend cannot compile `member` yet"),
            "{log}"
        );
        assert_eq!(front.calls(), ["forge", "forge+llvm"], "{log}");
        assert_eq!(
            llvm_only(&f),
            ["member: forge failed to compile member: unsupported\n"],
            "{log}"
        );
        check(&f, "three", 45);
    });
}

#[test]
fn snapshot_only_seed_falls_back_on_changed_inputs_or_damage_llvm() {
    with_llvm(|plugin| changed_inputs_or_damage("snapshot-only-llvm", plugin));
}

#[test]
fn snapshot_only_seed_falls_back_on_changed_inputs_or_damage_forge() {
    with_forge(|plugin| changed_inputs_or_damage("snapshot-only-forge", plugin));
}

fn changed_inputs_or_damage(name: &str, plugin: Option<&Path>) {
    let f = Fixture::new(name);
    dependency_free(&f, "\"member\"");
    for tree in ["main", "two"] {
        let root = f.dir.join(tree);
        write(
            root.join("member/Cargo.toml"),
            "[package]\nname = \"member\"\nversion = \"1.0.0\"\nedition = \"2021\"\n[features]\nextra = []\n",
        );
        write(
            root.join("member/src/lib.rs"),
            "pub const INPUT: &str = env!(\"SNAPSHOT_INPUT\");",
        );
    }
    let compile = |tree: &str| {
        let mut cmd = build(&f, tree, plugin);
        cmd.env("SNAPSHOT_INPUT", "same");
        cmd
    };
    let log = run(&mut compile("main"));
    let hints = |tree: &str| f.dir.join(tree).join("target/debug/.forge-snapshots");
    let hint = fs::read_dir(hints("main"))
        .unwrap()
        .next()
        .unwrap()
        .unwrap()
        .file_name();
    let pack = fs::read_dir(f.dir.join("forge-home/store/v2/incr-packs"))
        .unwrap()
        .flat_map(|shard| fs::read_dir(shard.unwrap().path()).unwrap())
        .next()
        .unwrap()
        .unwrap()
        .path();
    let seed = || {
        let (ok, line) = f.seed("two", &["--force"]);
        assert!(ok && line.contains("1 snapshot"), "{line}\n{log}");
    };
    let cold = |cmd: &mut Command| {
        let log = run(cmd);
        assert!(log.contains("miss member ") && !restored(&log), "{log}");
    };
    let edit = |n: usize| {
        write(
            f.dir.join("two/member/src/lib.rs"),
            &format!(
                "pub const INPUT: &str = env!(\"SNAPSHOT_INPUT\");\npub const N: usize = {n};"
            ),
        )
    };
    edit(1);
    seed();
    cold(compile("two").env("SNAPSHOT_INPUT", "other"));
    seed();
    cold(compile("two").args(["--features", "extra"]));
    seed();
    cold(compile("two").env("RUSTFLAGS", format!("{FLAGS} --cfg=other")));
    seed();
    cold(compile("two").env("CARGO_PROFILE_DEV_OPT_LEVEL", "1"));
    seed();
    cold(compile("two").env("FORGE_STORE_INCREMENTAL", "0"));

    seed();
    edit(2);
    fs::write(hints("two").join(&hint), "../not-a-key\n").unwrap();
    cold(&mut compile("two"));
    seed();
    edit(3);
    let mut bytes = fs::read(&pack).unwrap();
    let middle = bytes.len() / 2;
    bytes[middle] ^= 0x80;
    fs::write(&pack, bytes).unwrap();
    cold(&mut compile("two"));
    seed();
    fs::remove_file(pack).unwrap();
    edit(4);
    cold(&mut compile("two"));

    // A symlink to otherwise valid metadata must never be followed. A
    // failed force seed must leave the existing target intact.
    let original = hints("main").join(&hint);
    let saved = f.dir.join("saved");
    fs::rename(&original, &saved).unwrap();
    std::os::unix::fs::symlink(&saved, &original).unwrap();
    let sentinel = f.dir.join("two/target/sentinel");
    fs::write(&sentinel, "keep").unwrap();
    let (ok, line) = f.seed("two", &["--force"]);
    assert!(!ok && line.contains("no dependency or snapshot"), "{line}");
    assert_eq!(fs::read_to_string(sentinel).unwrap(), "keep");
}
