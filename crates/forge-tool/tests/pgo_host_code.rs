//! Native PGO (`FORGE_PGO_GEN`, `FORGE_PGO_USE`) is for the program, not
//! for what the build runs to make it (#1574): proc-macros and build scripts
//! write no `.fprof` file, whatever libraries they link, and are the same
//! units of the store as without PGO.
//!
//! Needs the plugin of this tree, named by `FORGE_BACKEND`.
#![cfg(unix)]

use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

use forge::ir::pgo::PgoProfile;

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

/// `app` (an executable with a build script) uses `mac` (a proc-macro).
/// Both, and the build script, link the library `helper`.
struct Sandbox(PathBuf);

impl Sandbox {
    fn new(name: &str) -> Sandbox {
        let dir = std::env::temp_dir().join(format!("forge-pgo-host-{}-{name}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let package = |name: &str, extra: &str, file: &str, text: &str| {
            let root = dir.join("ws").join(name);
            fs::create_dir_all(root.join("src")).unwrap();
            fs::write(root.join("Cargo.toml"), format!("[package]\nname = \"{name}\"\nversion = \"0.1.0\"\nedition = \"2021\"\n\n{extra}")).unwrap();
            fs::write(root.join("src").join(file), text).unwrap();
        };
        package(
            "helper",
            "",
            "lib.rs",
            "#[inline(never)]\npub fn helper_sum(n: u32) -> u32 {\n    (0..n).fold(0, |t, i| if i % 3 == 0 { t + i } else { t ^ i })\n}\n",
        );
        package(
            "mac",
            "[lib]\nproc-macro = true\n\n[dependencies]\nhelper = { path = \"../helper\" }\n",
            "lib.rs",
            "use proc_macro::TokenStream;\n#[proc_macro]\npub fn from_macro(_: TokenStream) -> TokenStream {\n    format!(\"{}u32\", helper::helper_sum(9)).parse().unwrap()\n}\n",
        );
        package(
            "app",
            "[dependencies]\nmac = { path = \"../mac\" }\nhelper = { path = \"../helper\" }\n\n[build-dependencies]\nhelper = { path = \"../helper\" }\n",
            "main.rs",
            "fn main() {\n    let n: u32 = env!(\"FROM_SCRIPT\").parse().unwrap();\n    let args = std::env::args().count() as u32;\n    println!(\"{}\", mac::from_macro!() + helper::helper_sum(n + args));\n}\n",
        );
        fs::write(
            dir.join("ws/app/build.rs"),
            "fn main() {\n    println!(\"cargo:rerun-if-changed=build.rs\");\n    println!(\"cargo:rustc-env=FROM_SCRIPT={}\", helper::helper_sum(7));\n}\n",
        )
        .unwrap();
        fs::write(dir.join("ws/Cargo.toml"), "[workspace]\nmembers = [\"app\", \"helper\", \"mac\"]\nresolver = \"2\"\n").unwrap();
        Sandbox(dir)
    }

    fn path(&self, name: &str) -> String {
        self.0.join(name).to_str().unwrap().to_owned()
    }

    fn forge(&self, args: &[&str], env: &[(&str, &str)]) -> Output {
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
            .env("FORGE_BACKEND", backend().unwrap())
            .env("FORGE_CARGO", env!("CARGO"))
            .env("FORGE_RUSTC", toolchain_rustc())
            .env("FORGE_HOME", self.0.join("home"))
            .env("FORGE_NATIVE_CACHE", "0")
            .env("CARGO_NET_OFFLINE", "true")
            .envs(env.iter().copied())
            .output()
            .unwrap()
    }

    /// Runs `forge`, which must succeed, and returns its stderr.
    fn ok(&self, args: &[&str], env: &[(&str, &str)]) -> String {
        let out = self.forge(args, env);
        let stderr = String::from_utf8_lossy(&out.stderr).into_owned();
        assert!(out.status.success(), "{args:?} {env:?}\n{stderr}");
        stderr
    }

    fn run_app(&self, profile: &str, env: &[(&str, &str)]) {
        let status = Command::new(self.0.join("ws/target").join(profile).join("app")).envs(env.iter().copied()).status().unwrap();
        assert!(status.success());
    }
}

impl Drop for Sandbox {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

/// The `.fprof` files in `dir`, which may not exist.
fn fprof_files(dir: &str) -> Vec<String> {
    let Ok(entries) = fs::read_dir(dir) else { return Vec::new() };
    entries.map(|e| e.unwrap().file_name().into_string().unwrap()).filter(|n| n.ends_with(".fprof")).collect()
}

fn functions(dir: &str) -> Vec<String> {
    PgoProfile::load(Path::new(dir)).unwrap().iter().map(|f| f.name.clone()).collect()
}

#[test]
fn only_the_program_writes_profiles() {
    if backend().is_none() {
        return;
    }
    /// Name, arguments of `forge`, directory of the program, environment.
    type Case = (&'static str, &'static [&'static str], &'static str, &'static [(&'static str, &'static str)]);
    let cases: &[Case] = &[
        ("release", &["build", "--release"], "release", &[]),
        // Every library has its native code, which the proc-macro links.
        ("release-no-lto", &["build", "--release"], "release", &[("FORGE_LTO", "0")]),
        // One `helper` for the program, the proc-macro and the build script:
        // it has counters.
        ("dev", &["build"], "debug", &[]),
        ("same-opt", &["build", "--release"], "release", &[("FORGE_LTO", "0"), ("CARGO_PROFILE_RELEASE_BUILD_OVERRIDE_OPT_LEVEL", "3")]),
        // LLVM links the proc-macro.
        ("no-host-macros", &["build", "--release"], "release", &[("FORGE_HOST_MACROS", "0")]),
        ("abort", &["build", "--release"], "release", &[("CARGO_PROFILE_RELEASE_PANIC", "abort")]),
    ];
    std::thread::scope(|s| {
        for &(name, args, profile, env) in cases {
            s.spawn(move || {
                let sandbox = Sandbox::new(name);
                let dir = sandbox.path("prof");
                let mut env = env.to_vec();
                env.push(("FORGE_PGO_GEN", &dir));
                sandbox.ok(args, &env);
                assert_eq!(fprof_files(&dir), [""; 0], "{name}: the build wrote profiles");
                sandbox.run_app(profile, &[]);
                assert!(!fprof_files(&dir).is_empty(), "{name}: the program wrote no profile");
                let names = functions(&dir);
                assert!(names.iter().any(|f| f.contains("helper_sum")), "{name}: {names:?}");
            });
        }
    });
}

/// Cargo runs the program as well as the build scripts: only the program's
/// profile is written.
#[test]
fn forge_run_writes_the_profile_of_the_program_only() {
    if backend().is_none() {
        return;
    }
    let sandbox = Sandbox::new("run");
    let (dir, again) = (sandbox.path("prof"), sandbox.path("again"));
    sandbox.ok(&["run", "--release"], &[("FORGE_PGO_GEN", &dir), ("FORGE_LTO", "0")]);
    sandbox.run_app("release", &[("FORGE_PGO_GEN_OUT", &again)]);
    let sorted = |dir: &str| {
        let mut names = functions(dir);
        names.sort();
        names
    };
    assert!(!fprof_files(&dir).is_empty());
    assert_eq!(fprof_files(&dir).len(), fprof_files(&again).len());
    assert_eq!(sorted(&dir), sorted(&again));
}

/// The proc-macro, the build script and their `helper` come from the store,
/// where a build without PGO put them. The program's units do not.
#[test]
fn host_code_is_the_same_with_and_without_pgo() {
    if backend().is_none() {
        return;
    }
    let sandbox = Sandbox::new("store");
    let dir = sandbox.path("prof");
    sandbox.ok(&["build", "--release"], &[]);
    let compiled = |env: &[(&str, &str)]| {
        fs::remove_dir_all(sandbox.0.join("ws/target")).unwrap();
        let mut env = env.to_vec();
        env.push(("FORGE_VERBOSE", "1"));
        let stderr = sandbox.ok(&["build", "--release"], &env);
        let mut names: Vec<String> =
            stderr.lines().filter_map(|l| l.trim().strip_prefix("forge:   miss ")).map(|l| l.split(' ').next().unwrap().to_owned()).collect();
        names.sort();
        (names, stderr)
    };
    let (names, stderr) = compiled(&[("FORGE_PGO_GEN", &dir)]);
    assert_eq!(names, ["app", "helper"], "{stderr}");
    sandbox.run_app("release", &[]);
    let (names, stderr) = compiled(&[("FORGE_PGO_USE", &dir)]);
    assert_eq!(names, ["app", "helper"], "{stderr}");
    // Where the counters go at run time does not change the program.
    let (names, stderr) = compiled(&[("FORGE_PGO_GEN", &dir), ("FORGE_PGO_GEN_OUT", &sandbox.path("elsewhere"))]);
    assert!(names.is_empty(), "{names:?}\n{stderr}");
}

/// A new profile at the same path compiles the program again, also when
/// the no-op seal is on.
#[test]
fn a_new_profile_at_the_same_path_is_used() {
    if backend().is_none() {
        return;
    }
    let sandbox = Sandbox::new("retrain");
    let dir = sandbox.path("prof");
    sandbox.ok(&["build", "--release"], &[("FORGE_PGO_GEN", &dir)]);
    let trained = sandbox.path("trained");
    fs::copy(sandbox.0.join("ws/target/release/app"), &trained).unwrap();
    let train = || assert!(Command::new(&trained).status().unwrap().success());
    train();
    // From the directory `forge` runs in.
    let use_env = [("FORGE_PGO_USE", "../prof"), ("FORGE_FAST_NOOP", "1")];
    let build = || sandbox.ok(&["build", "--release"], &use_env);
    let first = build();
    assert!(first.contains("Compiling app") && !first.contains("LLVM"), "{first}");
    for _ in 0..3 {
        let fresh = build();
        assert!(!fresh.contains("Compiling"), "{fresh}");
    }
    train();
    let second = build();
    assert!(second.contains("Compiling app") && !second.contains("from the store, 0 compiled"), "{second}");
}

/// Settings the plugin would refuse in every crate stop the build at once.
/// LLVM compiles nothing in its place, then or in the next build.
#[test]
fn unusable_settings_stop_the_build() {
    if backend().is_none() {
        return;
    }
    let sandbox = Sandbox::new("unusable");
    let (missing, dir) = (sandbox.path("missing"), sandbox.path("prof"));
    for (env, why) in [
        (&[("FORGE_PGO_USE", missing.as_str())][..], "cannot read PGO profile"),
        (&[("FORGE_PGO_GEN", dir.as_str()), ("FORGE_PGO_USE", dir.as_str())], "cannot be set at the same time"),
        (&[("FORGE_PGO_GEN", "app.fprof")], "takes a directory"),
        (&[("FORGE_PGO_GEN", "Cargo.toml")], "takes a directory"),
    ] {
        let out = sandbox.forge(&["build", "--release"], env);
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert_eq!(out.status.code(), Some(101), "{stderr}");
        assert!(stderr.contains("forge: error: ") && stderr.contains(why) && !stderr.contains("Compiling"), "{stderr}");
    }
    let stderr = sandbox.ok(&["build", "--release"], &[]);
    assert!(stderr.contains("Compiling app") && !stderr.contains("LLVM"), "{stderr}");
}
