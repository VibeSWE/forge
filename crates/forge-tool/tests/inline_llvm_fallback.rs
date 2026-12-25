//! A crate the Forge backend cannot compile is compiled with LLVM within
//! the same cargo run: the wrapper runs that rustc again with the plugin's
//! LLVM switch (`__FORGE_LLVM_CODEGEN`), and cargo sees one slower unit
//! rather than a failed build the front-end has to run it again for.
//!
//! Needs the plugin of this tree, named by `FORGE_BACKEND`: one without
//! the switch fails the retry, and the build then takes a second cargo
//! run, as before.
#![cfg(unix)]

mod common;

use std::fs;
use std::os::unix::fs::MetadataExt;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

const FORGE: &str = env!("CARGO_BIN_EXE_forge");

fn backend() -> Option<PathBuf> {
    std::env::var_os("FORGE_BACKEND").map(PathBuf::from).filter(|p| p.is_file())
}

fn toolchain_rustc() -> PathBuf {
    if let Some(rustc) = option_env!("RUSTC") {
        let p = PathBuf::from(rustc);
        if p.is_file() {
            return p;
        }
    }
    let sibling = Path::new(env!("CARGO")).parent().unwrap().join("rustc");
    if sibling.is_file() { sibling } else { PathBuf::from("rustc") }
}

/// `app` (an executable) -> `mid` -> `dep`, libraries of the workspace;
/// `dep` has a warning. A rustc in front of the toolchain's notes, for
/// each crate it compiles, which backend compiles it.
struct Sandbox(PathBuf);

impl Sandbox {
    fn new(name: &str, dep_extra: &str) -> Sandbox {
        let dir = std::env::temp_dir().join(format!("forge-inline-fallback-{}-{name}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let package = |path: &str, deps: &str, file: &str, text: &str| {
            let root = dir.join(path);
            fs::create_dir_all(root.join("src")).unwrap();
            let name = Path::new(path).file_name().unwrap().to_str().unwrap();
            fs::write(root.join("Cargo.toml"), format!("[package]\nname = \"{name}\"\nversion = \"0.1.0\"\nedition = \"2021\"\n\n[dependencies]\n{deps}")).unwrap();
            fs::write(root.join("src").join(file), text).unwrap();
        };
        package(
            "ws/dep",
            "",
            "lib.rs",
            &format!(
                "pub fn twice(x: u32) -> u32 {{ x * 2 }}\n\
                 pub fn show<T: core::fmt::Debug>(x: &T) -> String {{ format!(\"{{x:?}}\") }}\n\
                 pub fn warned() {{ let unused = 1; }}\n{dep_extra}\n"
            ),
        );
        package("ws/mid", "dep = { path = \"../dep\" }\n", "lib.rs", "pub fn four(x: u32) -> u32 { dep::twice(dep::twice(x)) + dep::show(&[1u8]).len() as u32 }\n");
        package(
            "ws/app",
            "mid = { path = \"../mid\" }\ndep = { path = \"../dep\" }\n",
            "main.rs",
            "fn main() { println!(\"{} {}\", mid::four(10), dep::show(&\"x\")); }\n",
        );
        fs::write(
            dir.join("ws/Cargo.toml"),
            "[workspace]\nmembers = [\"app\", \"mid\", \"dep\"]\nresolver = \"2\"\n\n[profile.dev]\npanic = \"abort\"\n\n[profile.release]\npanic = \"abort\"\n",
        )
        .unwrap();
        let calls = dir.join("calls");
        // With `INLINE_FALLBACK_SYNC` (a directory): the retry of `dep` waits until `mid`,
        // compiled against the metadata of its first attempt, is done, and
        // leaves a hard link to that metadata (`dep.rmeta.before`) and its
        // path (`dep.rmeta.path`).
        common::write_executable(
            &dir.join("bin/rustc"),
            &format!(
                "#!/bin/sh\n\
                 crate=$(printf '%s\\n' \"$@\" | grep -A1 -x -- --crate-name | tail -1)\n\
                 case \" $* \" in *codegen-backend=*) be=forge ;; *) be=llvm ;; esac\n\
                 [ \"${{__FORGE_LLVM_CODEGEN:-0}}\" = 1 ] && be=forge+llvm\n\
                 [ -n \"$crate\" ] && echo \"$crate $be\" >> {calls:?}\n\
                 if [ -n \"${{INLINE_FALLBACK_SYNC:-}}\" ] && [ \"$crate $be\" = 'mid forge' ]; then\n\
                 \x20   {rustc:?} \"$@\"; code=$?; : > \"$INLINE_FALLBACK_SYNC/mid-done\"; exit $code\n\
                 fi\n\
                 if [ -n \"${{INLINE_FALLBACK_SYNC:-}}\" ] && [ \"$crate $be\" = 'dep forge+llvm' ]; then\n\
                 \x20   i=0; while [ ! -e \"$INLINE_FALLBACK_SYNC/mid-done\" ] && [ $i -lt 600 ]; do sleep 0.1; i=$((i + 1)); done\n\
                 \x20   out=$(printf '%s\\n' \"$@\" | grep -A1 -x -- --out-dir | tail -1)\n\
                 \x20   for f in \"$out\"/libdep-*.rmeta; do ln \"$f\" \"$INLINE_FALLBACK_SYNC/dep.rmeta.before\" && printf '%s' \"$f\" > \"$INLINE_FALLBACK_SYNC/dep.rmeta.path\"; done\n\
                 fi\n\
                 exec {rustc:?} \"$@\"\n",
                rustc = toolchain_rustc(),
            ),
        );
        Sandbox(dir)
    }

    fn forge(&self, args: &[&str], plugin: &Path, env: &[(&str, &str)]) -> Output {
        let _ = fs::remove_file(self.0.join("calls"));
        let mut cmd = Command::new(FORGE);
        for (name, _) in std::env::vars_os() {
            let name = name.to_string_lossy().into_owned();
            let ours = ["CARGO", "RUST", "FORGE_", "__FORGE_"].iter().any(|p| name.starts_with(p));
            if ours && !matches!(name.as_str(), "CARGO_HOME" | "RUSTUP_HOME") {
                cmd.env_remove(name);
            }
        }
        cmd.env_remove("CI")
            .args(args)
            .arg("--offline")
            .current_dir(self.0.join("ws"))
            .env("FORGE_BACKEND", plugin)
            .env("FORGE_CARGO", env!("CARGO"))
            .env("FORGE_RUSTC", self.0.join("bin/rustc"))
            .env("FORGE_HOME", self.0.join("home"))
            .env("FORGE_NATIVE_CACHE", "0")
            .env("CARGO_NET_OFFLINE", "true")
            .envs(env.iter().copied())
            .output()
            .unwrap()
    }

    /// How each rustc that compiled `krate` did it: `forge`, `llvm`, or
    /// `forge+llvm` (the plugin's LLVM switch).
    fn calls(&self, krate: &str) -> Vec<String> {
        let text = fs::read_to_string(self.0.join("calls")).unwrap_or_default();
        text.lines().filter_map(|l| l.strip_prefix(krate)?.strip_prefix(' ').map(str::to_owned)).collect()
    }
}

impl Drop for Sandbox {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn count(text: &str, what: &str) -> usize {
    text.lines().filter(|l| l.contains(what)).count()
}

#[test]
fn a_crate_the_backend_cannot_compile_takes_one_cargo_run() {
    let Some(plugin) = backend() else { return };
    let sb = Sandbox::new("panic", "");
    for (profile, dir) in [("dev", "debug"), ("release", "release")] {
        let out = sb.forge(&["build", "--profile", profile], &plugin, &[("FORGE_TEST_PANIC", "dep")]);
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(out.status.success(), "{profile}:\n{stderr}");
        // One cargo run, in which nothing failed: the rustc of `dep` ran
        // again with LLVM within it. (Running cargo again would have
        // compiled `dep` with LLVM alone, and `mid` again.)
        assert_eq!(count(&stderr, "Finished `"), 1, "{profile}:\n{stderr}");
        assert_eq!(count(&stderr, "could not compile"), 0, "{profile}:\n{stderr}");
        assert_eq!(sb.calls("dep"), ["forge", "forge+llvm"], "{profile}:\n{stderr}");
        // `mid` was compiled against the metadata of the attempt that
        // failed, and links with what LLVM compiled.
        assert_eq!(sb.calls("mid"), ["forge"], "{profile}");
        let run = Command::new(sb.0.join("ws/target").join(dir).join("app")).output().unwrap();
        assert_eq!(String::from_utf8_lossy(&run.stdout), "43 \"x\"\n", "{profile}");
        // What cargo shows: the warning once, the failure not at all, and
        // Forge's line.
        assert_eq!(count(&stderr, "unused variable: `unused`"), 1, "{profile}:\n{stderr}");
        let rustc_said = stderr.lines().filter(|l| !l.starts_with("forge: ")).collect::<Vec<_>>().join("\n");
        assert!(!rustc_said.contains("panicked") && !rustc_said.contains("error"), "{profile}:\n{stderr}");
        let warnings: Vec<&str> = stderr.lines().filter(|l| l.starts_with("forge: warning: ")).collect();
        assert_eq!(warnings.len(), 1, "{profile}:\n{stderr}");
        assert!(
            warnings[0].starts_with("forge: warning: the Forge backend panicked on `dep` (")
                && warnings[0].ends_with("FORGE_TEST_PANIC: asked to panic in this crate): using LLVM for that crate and continuing the build"),
            "{profile}: {}",
            warnings[0]
        );
        // Nor does it keep rustc's report of the panic.
        let reports = fs::read_dir(sb.0.join("ws"))
            .unwrap()
            .chain(fs::read_dir(sb.0.join("ws/dep")).unwrap())
            .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
            .filter(|name| name.starts_with("rustc-ice-"))
            .collect::<Vec<_>>();
        assert!(reports.is_empty(), "{profile}: {reports:?}");
    }
    // Recorded: the next build gives `dep` to LLVM without trying Forge.
    let out = sb.forge(&["clean"], &plugin, &[]);
    assert!(out.status.success());
    let out = sb.forge(&["build"], &plugin, &[("FORGE_TEST_PANIC", "dep")]);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(out.status.success(), "{stderr}");
    assert_eq!(sb.calls("dep"), ["llvm"], "{stderr}");
    assert!(stderr.contains("in an earlier build: `dep` is compiled with LLVM"), "{stderr}");
}

#[test]
fn an_error_of_the_crate_is_not_retried() {
    let Some(plugin) = backend() else { return };
    let sb = Sandbox::new("error", "pub fn bad() -> u32 { \"no\" }");
    let out = sb.forge(&["build"], &plugin, &[]);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(!out.status.success(), "{stderr}");
    assert_eq!(sb.calls("dep"), ["forge"], "{stderr}");
    assert_eq!(count(&stderr, "error[E0308]: mismatched types"), 1, "{stderr}");
    assert!(!stderr.contains("forge: warning:"), "{stderr}");
}

#[test]
fn no_llvm_fallback_fails_without_retrying() {
    let Some(plugin) = backend() else { return };
    let sb = Sandbox::new("strict", "");
    let out = sb.forge(&["build", "--no-llvm-fallback"], &plugin, &[("FORGE_TEST_PANIC", "dep")]);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(!out.status.success(), "{stderr}");
    assert_eq!(sb.calls("dep"), ["forge"], "{stderr}");
    assert!(stderr.contains("forge: error: the Forge backend panicked on `dep`") && stderr.contains("--no-llvm-fallback forbids that"), "{stderr}");
    assert!(!stderr.contains("using LLVM"), "{stderr}");
}

#[test]
fn a_build_forge_compiles_runs_each_rustc_once() {
    let Some(plugin) = backend() else { return };
    let sb = Sandbox::new("happy", "");
    let out = sb.forge(&["build"], &plugin, &[]);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(out.status.success(), "{stderr}");
    for krate in ["dep", "mid", "app"] {
        assert_eq!(sb.calls(krate), ["forge"], "{krate}:\n{stderr}");
    }
    assert!(!stderr.contains("forge: warning:"), "{stderr}");
    assert_eq!(count(&stderr, "unused variable: `unused`"), 1, "{stderr}");
}

/// Cargo starts `mid` on the metadata of `dep`'s first attempt, and `mid`
/// is done before the retry of `dep` is. The retry must leave that
/// metadata as it is: a new `.rmeta`, even with the same bytes, is newer
/// than `mid`, and the next build would compile `mid` and `app` again (on
/// Windows, replacing a file another rustc has mapped fails).
#[test]
fn a_retry_leaves_the_metadata_cargo_used_and_the_next_build_does_nothing() {
    let Some(plugin) = backend() else { return };
    let sb = Sandbox::new("metadata", "");
    let sync = sb.0.join("sync");
    fs::create_dir_all(&sync).unwrap();
    let sync_env = sync.to_str().unwrap();
    let env = [("FORGE_TEST_PANIC", "dep"), ("FORGE_SCHEDULER", "0"), ("INLINE_FALLBACK_SYNC", sync_env)];
    let out = sb.forge(&["build"], &plugin, &env);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(out.status.success(), "{stderr}");
    assert_eq!(count(&stderr, "Finished `"), 1, "{stderr}");
    assert_eq!(sb.calls("dep"), ["forge", "forge+llvm"], "{stderr}");
    assert_eq!(sb.calls("mid"), ["forge"], "{stderr}");
    assert!(sync.join("mid-done").exists(), "{stderr}");
    // The file cargo announced, and `mid` read: not replaced, not written.
    // `--out-dir` can be relative to the directory rustc runs in, the workspace.
    let rmeta = sb.0.join("ws").join(fs::read_to_string(sync.join("dep.rmeta.path")).expect("the retry of `dep` ran"));
    let (before, after) = (fs::metadata(sync.join("dep.rmeta.before")).unwrap(), fs::metadata(&rmeta).unwrap());
    assert_eq!((after.ino(), after.modified().unwrap(), after.len()), (before.ino(), before.modified().unwrap(), before.len()), "{}", rmeta.display());
    assert_eq!(after.nlink(), 2, "{}", rmeta.display());
    // Nothing left of where the retry wrote its own.
    let dir = rmeta.parent().unwrap();
    let left: Vec<_> = fs::read_dir(dir).unwrap().map(|e| e.unwrap().file_name().to_string_lossy().into_owned()).filter(|n| n.contains("llvm-retry")).collect();
    assert!(left.is_empty(), "{left:?}");
    // The next build compiles nothing: cargo finds every unit fresh.
    let out = sb.forge(&["build"], &plugin, &env);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(out.status.success(), "{stderr}");
    assert_eq!(count(&stderr, "Compiling "), 0, "{stderr}");
    for krate in ["dep", "mid", "app"] {
        assert!(sb.calls(krate).is_empty(), "{krate}:\n{stderr}");
    }
    let run = Command::new(sb.0.join("ws/target/debug/app")).output().unwrap();
    assert_eq!(String::from_utf8_lossy(&run.stdout), "43 \"x\"\n");
}
