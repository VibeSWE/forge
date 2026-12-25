//! The edit loop in one `./target`: `forge check`, `forge build` and
//! `forge test --no-run` share cargo's units (dependencies' metadata, build
//! scripts, proc-macros and their libraries), and going from one command to
//! another must not compile any of them again.
//! - `build` -> `check` -> `test --no-run` -> ... performs 0 rebuilds once
//!   each command has run.
//! - Editing one workspace crate recompiles that crate only.
//! - What a unit does depend on still compiles it again: `--llvm`,
//!   `--unwind`, `--no-host-macros`, the plugin's settings, plain `cargo`.
//! - A build for this machine and a cross build (`--target`) share the
//!   host code cargo compiles for both, as plain cargo's do.
#![cfg(unix)]

use std::collections::BTreeSet;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

const FORGE: &str = env!("CARGO_BIN_EXE_forge");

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

/// Forge compiles proc-macros and their libraries by default on this host
/// (`--no-host-macros` turns it off).
const HOST_MACROS: bool = cfg!(all(
    any(target_os = "macos", all(target_os = "linux", target_env = "gnu")),
    any(target_arch = "aarch64", target_arch = "x86_64")
));

fn find_matching_backend() -> Option<PathBuf> {
    if let Some(p) = std::env::var_os("FORGE_BACKEND") {
        let p = PathBuf::from(p);
        if p.is_file() {
            return Some(p);
        }
    }
    let home = std::env::var_os("HOME")?;
    let plugin_name = if cfg!(target_os = "macos") { "librustc_codegen_forge.dylib" } else { "librustc_codegen_forge.so" };
    let candidate = PathBuf::from(home).join(".forge/backend").join(plugin_name);
    if !candidate.is_file() {
        return None;
    }
    let recorded = fs::read_to_string(candidate.with_extension("rustc-version")).ok()?;
    let out = Command::new(toolchain_rustc()).arg("-vV").output().ok()?;
    if !out.status.success() {
        return None;
    }
    let current = String::from_utf8_lossy(&out.stdout);
    fn field<'a>(s: &'a str, name: &str) -> Option<&'a str> {
        s.lines().find_map(|l| l.strip_prefix(name)).map(str::trim)
    }
    let same = |name| field(&recorded, name).is_some() && field(&recorded, name) == field(&current, name);
    (same("commit-hash: ") && same("host: ")).then_some(candidate)
}

/// A workspace with one member, `leaf` (a library, a binary, a unit test and
/// a build script), and its dependencies outside the workspace, as registry
/// crates are:
/// - `dep_b` -> `dep_a`: libraries of the target only;
/// - `pm` (a proc-macro) -> `pm_helper`: host code;
/// - `build_helper`: a library of the build script only;
/// - `shared`: a library of both the build script and the target.
struct Sandbox(PathBuf);

/// The packages outside the workspace.
const DEPENDENCIES: [&str; 6] = ["dep_a", "dep_b", "pm_helper", "pm", "build_helper", "shared"];

impl Sandbox {
    fn new(name: &str, profile: &str) -> Sandbox {
        let dir = std::env::temp_dir().join(format!("forge-edit-loop-{}-{name}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let package = |path: &str, manifest: &str, files: &[(&str, &str)]| {
            let root = dir.join(path);
            fs::create_dir_all(root.join("src")).unwrap();
            let name = Path::new(path).file_name().unwrap().to_str().unwrap();
            fs::write(root.join("Cargo.toml"), format!("[package]\nname = \"{name}\"\nversion = \"0.1.0\"\nedition = \"2021\"\n{manifest}")).unwrap();
            for (file, text) in files {
                fs::write(root.join(file), text).unwrap();
            }
        };
        package("deps/dep_a", "", &[("src/lib.rs", "#[inline(never)]\npub fn a(n: u64) -> u64 { n.wrapping_mul(3) }\n")]);
        package(
            "deps/dep_b",
            "[dependencies]\ndep_a = { path = \"../dep_a\" }\n",
            &[("src/lib.rs", "#[inline(never)]\npub fn b(n: u64) -> u64 { dep_a::a(n).wrapping_add(1) }\n")],
        );
        package("deps/pm_helper", "", &[("src/lib.rs", "pub fn literal() -> &'static str { \"42u64\" }\n")]);
        package(
            "deps/pm",
            "[lib]\nproc-macro = true\n[dependencies]\npm_helper = { path = \"../pm_helper\" }\n",
            &[(
                "src/lib.rs",
                "extern crate proc_macro;\nuse proc_macro::TokenStream;\n#[proc_macro]\npub fn answer(_: TokenStream) -> TokenStream { pm_helper::literal().parse().unwrap() }\n",
            )],
        );
        package("deps/build_helper", "", &[("src/lib.rs", "pub fn greeting() -> &'static str { \"hello\" }\n")]);
        package("deps/shared", "", &[("src/lib.rs", "#[inline(never)]\npub fn val(n: u64) -> u64 { n.wrapping_add(7) }\n")]);
        let runs = dir.join("build_script_runs.log");
        package(
            "proj/leaf",
            "[dependencies]\npm = { path = \"../../deps/pm\" }\ndep_b = { path = \"../../deps/dep_b\" }\nshared = { path = \"../../deps/shared\" }\n\
             [build-dependencies]\nbuild_helper = { path = \"../../deps/build_helper\" }\nshared = { path = \"../../deps/shared\" }\n",
            &[
                (
                    "build.rs",
                    &format!(
                        "use std::io::Write;\nfn main() {{\n    let mut f = std::fs::OpenOptions::new().create(true).append(true).open({runs:?}).unwrap();\n    writeln!(f, \"run\").unwrap();\n    println!(\"cargo:rustc-env=GREETING={{}}-{{}}\", build_helper::greeting(), shared::val(1));\n    println!(\"cargo:rerun-if-changed=build.rs\");\n}}\n"
                    ),
                ),
                (
                    "src/lib.rs",
                    "pub fn run() -> String { format!(\"{} {}\", env!(\"GREETING\"), dep_b::b(shared::val(pm::answer!()))) }\n\
                     #[cfg(test)]\nmod tests {\n    #[test]\n    fn runs() { assert_eq!(super::run(), \"hello-8 148\"); }\n}\n",
                ),
                ("src/main.rs", "fn main() { println!(\"{}\", leaf::run()); }\n"),
            ],
        );
        fs::write(dir.join("proj/Cargo.toml"), format!("[workspace]\nmembers = [\"leaf\"]\nresolver = \"2\"\n{profile}")).unwrap();
        Sandbox(dir)
    }

    fn clean_env(cmd: &mut Command) {
        for (name, _) in std::env::vars_os() {
            let name = name.to_string_lossy().into_owned();
            let ours = ["CARGO", "RUST", "FORGE_", "__FORGE_"].iter().any(|p| name.starts_with(p));
            if ours && !matches!(name.as_str(), "CARGO_HOME" | "RUSTUP_HOME") {
                cmd.env_remove(name);
            }
        }
        cmd.env_remove("CI");
    }

    fn cargo(&self, args: &[&str]) -> Output {
        let mut cmd = Command::new(env!("CARGO"));
        Self::clean_env(&mut cmd);
        cmd.env("RUSTC", toolchain_rustc()).args(args).arg("--offline").current_dir(self.0.join("proj")).env("CARGO_NET_OFFLINE", "true").output().unwrap()
    }

    /// `forge <args>` in the workspace: with the plugin, or with `--llvm`.
    fn forge(&self, args: &[&str], backend: Option<&Path>, extra_env: &[(&str, &str)]) -> Output {
        let mut cmd = Command::new(FORGE);
        Self::clean_env(&mut cmd);
        cmd.args(args).arg("--offline").current_dir(self.0.join("proj"));
        match backend {
            Some(plugin) => {
                cmd.env("FORGE_BACKEND", plugin);
            }
            None => {
                cmd.arg("--llvm");
            }
        }
        cmd.env("FORGE_CARGO", env!("CARGO"))
            .env("FORGE_RUSTC", toolchain_rustc())
            .env("FORGE_HOME", self.0.join("home"))
            .env("FORGE_NATIVE_CACHE", "0")
            .env("CARGO_NET_OFFLINE", "true")
            .envs(extra_env.iter().copied())
            .output()
            .unwrap()
    }

    fn build_script_runs(&self) -> usize {
        fs::read_to_string(self.0.join("build_script_runs.log")).map(|s| s.lines().count()).unwrap_or(0)
    }

    /// Changes one line of the workspace crate's library.
    fn edit_leaf(&self, round: usize) {
        // Later than what the last build wrote, whatever the clock's grain.
        std::thread::sleep(std::time::Duration::from_millis(50));
        let path = self.0.join("proj/leaf/src/lib.rs");
        let text = fs::read_to_string(&path).unwrap();
        fs::write(&path, format!("{text}pub fn edit_{round}() -> usize {{ {round} }}\n")).unwrap();
    }
}

impl Drop for Sandbox {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

/// The command succeeded: the packages cargo ran the compiler for (one
/// `Compiling` or `Checking` line for each package with a unit that was not
/// up to date).
#[track_caller]
fn recompiled(what: &str, out: &Output) -> BTreeSet<String> {
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(out.status.success(), "{what} failed:\n{stderr}");
    stderr
        .lines()
        .filter_map(|line| {
            let line = line.trim_start();
            let rest = line.strip_prefix("Compiling ").or_else(|| line.strip_prefix("Checking "))?;
            Some(rest.split(' ').next()?.to_owned())
        })
        .collect()
}

/// The command succeeded and compiled nothing: cargo ran no compiler, so
/// the wrapper took nothing from the store either.
#[track_caller]
fn assert_nothing_recompiled(what: &str, out: &Output) {
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert_eq!(recompiled(what, out), BTreeSet::new(), "{what} compiled again:\n{stderr}");
    assert!(!stderr.contains("from the store"), "{what} ran the wrapper:\n{stderr}");
}

fn set(names: &[&str]) -> BTreeSet<String> {
    names.iter().map(|n| n.to_string()).collect()
}

fn dependencies_in(recompiled: &BTreeSet<String>) -> Vec<&str> {
    DEPENDENCIES.iter().copied().filter(|d| recompiled.contains(*d)).collect()
}

const COMMANDS: [&[&str]; 3] = [&["build"], &["check"], &["test", "--no-run"]];

/// `build` -> `check` -> `test --no-run`, then every switch between them:
/// nothing is compiled again, and the build script does not run again.
fn switching_commands_recompiles_nothing(sb: &Sandbox, backend: Option<&Path>, extra: &[&str]) {
    fn with<'a>(args: &[&'a str], extra: &[&'a str]) -> Vec<&'a str> {
        args.iter().chain(extra).copied().collect()
    }
    for args in COMMANDS {
        recompiled(&args.join(" "), &sb.forge(&with(args, extra), backend, &[]));
    }
    let runs = sb.build_script_runs();
    for round in 0..2 {
        for args in [&["check"][..], &["test", "--no-run"], &["check"], &["build"], &["test", "--no-run"], &["build"], &["check"]] {
            let args = with(args, extra);
            let out = sb.forge(&args, backend, &[]);
            assert_nothing_recompiled(&format!("round {round}: forge {}", args.join(" ")), &out);
        }
    }
    assert_eq!(sb.build_script_runs(), runs, "the build script ran again on a switch between commands");
}

#[test]
fn check_build_and_test_share_their_units_with_llvm() {
    let sb = Sandbox::new("switch-llvm", "");
    switching_commands_recompiles_nothing(&sb, None, &[]);
}

#[test]
fn check_build_and_test_share_their_units_with_forge() {
    let Some(plugin) = find_matching_backend() else { return };
    let sb = Sandbox::new("switch-forge", "");
    switching_commands_recompiles_nothing(&sb, Some(&plugin), &[]);
    // The program is Forge's, and the test passes.
    let run = Command::new(sb.0.join("proj/target/debug/leaf")).output().unwrap();
    assert_eq!(String::from_utf8_lossy(&run.stdout).trim(), "hello-8 148");
    let test = sb.forge(&["test"], Some(&plugin), &[]);
    assert!(test.status.success(), "{}", String::from_utf8_lossy(&test.stderr));
}

#[test]
fn check_build_and_test_share_their_units_in_a_panic_abort_profile() {
    let Some(plugin) = find_matching_backend() else { return };
    // The host code of this build unwinds, and is LLVM's.
    let sb = Sandbox::new("switch-abort", "[profile.dev]\npanic = \"abort\"\n");
    for args in [&["build"][..], &["check"]] {
        recompiled(&args.join(" "), &sb.forge(args, Some(&plugin), &[]));
    }
    let runs = sb.build_script_runs();
    for round in 0..2 {
        for args in [&["check"][..], &["build"]] {
            let out = sb.forge(args, Some(&plugin), &[]);
            assert_nothing_recompiled(&format!("round {round}: forge {}", args.join(" ")), &out);
        }
    }
    assert_eq!(sb.build_script_runs(), runs);
}

#[test]
fn check_and_build_share_their_units_in_a_release_profile() {
    let Some(plugin) = find_matching_backend() else { return };
    // The build publishes the workspace crate's rlib, and keeps the native
    // code of every library for it: the check of the same selection has the
    // same settings, and the same host code.
    // `doc` too, with an option `build` does not take.
    let sb = Sandbox::new("switch-release", "");
    for args in [&["build", "--release"][..], &["check", "--release"], &["doc", "--release", "--no-deps"]] {
        recompiled(&args.join(" "), &sb.forge(args, Some(&plugin), &[]));
    }
    let runs = sb.build_script_runs();
    for round in 0..2 {
        for args in [&["check", "--release"][..], &["build", "--release"], &["doc", "--release", "--no-deps"], &["build", "--release"]] {
            let out = sb.forge(args, Some(&plugin), &[]);
            assert_nothing_recompiled(&format!("round {round}: forge {}", args.join(" ")), &out);
        }
    }
    assert_eq!(sb.build_script_runs(), runs);
    let run = Command::new(sb.0.join("proj/target/release/leaf")).output().unwrap();
    assert_eq!(String::from_utf8_lossy(&run.stdout).trim(), "hello-8 148");
}

/// Cargo must see the selected profile's LTO override without mistaking
/// part of its name for a setting on the parent profile (#1679).
#[test]
fn custom_release_profiles_build_and_run() {
    let Some(plugin) = find_matching_backend() else { return };
    let sb = Sandbox::new("custom-release", r#"
        [profile.foo]
        inherits = "release"

        [profile.release-lto]
        inherits = "release"
        lto = "thin"
        codegen-units = 1
        strip = true
        panic = "abort"
    "#);
    for profile in ["foo", "release-lto"] {
        let build = sb.forge(&["build", "--profile", profile, "-v"], Some(&plugin), &[]);
        recompiled(profile, &build);
        let stderr = String::from_utf8_lossy(&build.stderr);
        assert!(!stderr.contains("-C lto=thin") && !stderr.contains("-C linker-plugin-lto"), "{stderr}");
        let run = sb.forge(&["run", "--profile", profile], Some(&plugin), &[]);
        recompiled(profile, &run);
        assert_eq!(String::from_utf8_lossy(&run.stdout).trim(), "hello-8 148");
    }
}

/// One line of the workspace crate changes between two runs of a command:
/// that crate is compiled again, and no dependency is.
fn editing_the_workspace_crate_recompiles_no_dependency(sb: &Sandbox, backend: Option<&Path>) {
    for args in COMMANDS {
        recompiled(&args.join(" "), &sb.forge(args, backend, &[]));
    }
    let runs = sb.build_script_runs();
    let mut round = 0;
    // The same command again, then the other commands on the same edit,
    // then a new edit under another command.
    for args in [&["check"][..], &["check"], &["test", "--no-run"], &["test", "--no-run"], &["build"], &["check"], &["build"], &["test", "--no-run"]] {
        sb.edit_leaf(round);
        round += 1;
        let what = format!("forge {} after edit {round}", args.join(" "));
        let out = sb.forge(args, backend, &[]);
        assert_eq!(recompiled(&what, &out), set(&["leaf"]), "{what}:\n{}", String::from_utf8_lossy(&out.stderr));
        // The others catch up with the edit, and compile nothing else.
        for other in COMMANDS {
            let what = format!("forge {} after forge {} (edit {round})", other.join(" "), args.join(" "));
            let out = sb.forge(other, backend, &[]);
            let again = recompiled(&what, &out);
            assert!(dependencies_in(&again).is_empty(), "{what} compiled dependencies again:\n{}", String::from_utf8_lossy(&out.stderr));
        }
        for other in COMMANDS {
            assert_nothing_recompiled(&format!("forge {} (edit {round}, settled)", other.join(" ")), &sb.forge(other, backend, &[]));
        }
    }
    assert_eq!(sb.build_script_runs(), runs, "the build script ran again after an edit of the library");
}

#[test]
fn editing_one_crate_recompiles_no_dependency_with_llvm() {
    let sb = Sandbox::new("edit-llvm", "");
    editing_the_workspace_crate_recompiles_no_dependency(&sb, None);
}

#[test]
fn editing_one_crate_recompiles_no_dependency_with_forge() {
    let Some(plugin) = find_matching_backend() else { return };
    let sb = Sandbox::new("edit-forge", "");
    editing_the_workspace_crate_recompiles_no_dependency(&sb, Some(&plugin));
}

#[test]
fn plain_cargo_build_then_forge_build_recompiles_target_code_with_forge() {
    let Some(plugin) = find_matching_backend() else { return };
    for no_host_macros in [false, true] {
        let sb = Sandbox::new(if no_host_macros { "cargo-then-forge-no-host" } else { "cargo-then-forge" }, "");
        let bin = sb.0.join("proj/target/debug/leaf");
        recompiled("cargo build", &sb.cargo(&["build"]));
        let llvm = fs::read(&bin).unwrap();

        // Target code is Forge's to compile again. Host code cargo
        // compiled is LLVM's, and stays, whether or not Forge compiles host
        // code (the default where it can): what a proc-macro expands to does
        // not depend on who compiled it, and compiling it again would only
        // have the next `cargo check` (rust-analyzer) compile it again too.
        let args: &[&str] = if no_host_macros { &["build", "--no-host-macros"] } else { &["build"] };
        let out = sb.forge(args, Some(&plugin), &[]);
        let again = recompiled("forge build after cargo build", &out);
        let stderr = String::from_utf8_lossy(&out.stderr);
        for target in ["dep_a", "dep_b", "shared", "leaf"] {
            assert!(again.contains(target), "{args:?}: `{target}` kept cargo's LLVM code:\n{stderr}");
        }
        for host in ["pm", "pm_helper", "build_helper"] {
            assert!(!again.contains(host), "{args:?}: `{host}` is host code, and was compiled again:\n{stderr}");
        }
        assert!(fs::read(&bin).unwrap() != llvm, "the program is still LLVM's");
        let run = Command::new(&bin).output().unwrap();
        assert_eq!(String::from_utf8_lossy(&run.stdout).trim(), "hello-8 148");
        // From there, the edit loop compiles nothing again either.
        let forge_args: &[&str] = if no_host_macros { &["--no-host-macros"] } else { &[] };
        switching_commands_recompiles_nothing(&sb, Some(&plugin), forge_args);
    }
}

#[test]
fn llvm_and_forge_builds_recompile_the_code_and_keep_the_metadata() {
    let Some(plugin) = find_matching_backend() else { return };
    let sb = Sandbox::new("llvm-toggle", "");
    recompiled("forge build", &sb.forge(&["build"], Some(&plugin), &[]));
    recompiled("forge check", &sb.forge(&["check"], Some(&plugin), &[]));
    let bin = sb.0.join("proj/target/debug/leaf");

    for round in 0..2 {
        // `--llvm`: every unit that generates code.
        let out = sb.forge(&["build"], None, &[]);
        let again = recompiled("forge build --llvm", &out);
        for unit in ["dep_a", "dep_b", "shared", "leaf"] {
            assert!(again.contains(unit), "round {round}: `{unit}` kept Forge's code under --llvm:\n{}", String::from_utf8_lossy(&out.stderr));
        }
        let llvm = fs::read(&bin).unwrap();
        assert_nothing_recompiled("forge build --llvm, again", &sb.forge(&["build"], None, &[]));
        // The metadata of the dependencies is nobody's code: a check under
        // the other backend keeps it.
        let out = sb.forge(&["check"], None, &[]);
        let checked = recompiled("forge check --llvm", &out);
        for unit in ["dep_a", "dep_b"] {
            assert!(!checked.contains(unit), "round {round}: `{unit}` was checked again under --llvm:\n{}", String::from_utf8_lossy(&out.stderr));
        }

        // And back.
        let out = sb.forge(&["build"], Some(&plugin), &[]);
        let again = recompiled("forge build", &out);
        for unit in ["dep_a", "dep_b", "shared", "leaf"] {
            assert!(again.contains(unit), "round {round}: `{unit}` kept LLVM's code:\n{}", String::from_utf8_lossy(&out.stderr));
        }
        assert!(fs::read(&bin).unwrap() != llvm, "round {round}: the program is still LLVM's");
        assert_nothing_recompiled("forge build, again", &sb.forge(&["build"], Some(&plugin), &[]));
        let out = sb.forge(&["check"], Some(&plugin), &[]);
        let checked = recompiled("forge check", &out);
        for unit in ["dep_a", "dep_b"] {
            assert!(!checked.contains(unit), "round {round}: `{unit}` was checked again:\n{}", String::from_utf8_lossy(&out.stderr));
        }
    }
}

#[test]
fn unwind_recompiles_the_code_of_a_panic_abort_build_and_keeps_the_metadata() {
    let Some(plugin) = find_matching_backend() else { return };
    let sb = Sandbox::new("unwind-toggle", "[profile.dev]\npanic = \"abort\"\n");
    recompiled("forge build", &sb.forge(&["build"], Some(&plugin), &[]));
    recompiled("forge check", &sb.forge(&["check"], Some(&plugin), &[]));

    for (round, args) in [&["build", "--unwind"][..], &["build"], &["build", "--unwind"]].into_iter().enumerate() {
        let what = format!("round {round}: forge {}", args.join(" "));
        let out = sb.forge(args, Some(&plugin), &[]);
        let again = recompiled(&what, &out);
        // Target code, and the host code the option gives to Forge or
        // takes from it.
        for unit in ["dep_a", "dep_b", "shared", "leaf", "pm_helper", "build_helper"] {
            assert!(again.contains(unit), "{what}: `{unit}` was not compiled again:\n{}", String::from_utf8_lossy(&out.stderr));
        }
        assert_nothing_recompiled(&format!("{what}, again"), &sb.forge(args, Some(&plugin), &[]));
        let check: Vec<&str> = ["check"].into_iter().chain(args[1..].iter().copied()).collect();
        let out = sb.forge(&check, Some(&plugin), &[]);
        let checked = recompiled(&format!("{what}, then check"), &out);
        for unit in ["dep_a", "dep_b"] {
            assert!(!checked.contains(unit), "{what}: `{unit}` was checked again:\n{}", String::from_utf8_lossy(&out.stderr));
        }
    }
}

#[test]
fn settings_of_the_plugin_leave_host_code_and_metadata_alone() {
    let Some(plugin) = find_matching_backend() else { return };
    // With `--no-host-macros`, host code is LLVM's in a `panic = "abort"`
    // build: the proc-macro, the build script and their libraries. (By
    // default the proc-macro and the libraries are Forge's, and its
    // settings are theirs too.)
    let sb = Sandbox::new("plugin-settings", "[profile.dev]\npanic = \"abort\"\n");
    recompiled("forge build", &sb.forge(&["build", "--no-host-macros"], Some(&plugin), &[]));
    recompiled("forge check", &sb.forge(&["check", "--no-host-macros"], Some(&plugin), &[]));
    let runs = sb.build_script_runs();

    // A setting only the plugin reads (it changes nothing in this profile).
    for (round, env) in [&[("FORGE_LAZY_LIBS", "0")][..], &[], &[("FORGE_LAZY_LIBS", "0")]].into_iter().enumerate() {
        let out = sb.forge(&["build", "--no-host-macros"], Some(&plugin), env);
        let again = recompiled("forge build", &out);
        let stderr = String::from_utf8_lossy(&out.stderr);
        for target in ["dep_a", "dep_b", "shared", "leaf"] {
            assert!(again.contains(target), "round {round}: `{target}` was not compiled again:\n{stderr}");
        }
        for host in ["pm", "pm_helper", "build_helper"] {
            assert!(!again.contains(host), "round {round}: `{host}` is host code, and was compiled again:\n{stderr}");
        }
        assert_nothing_recompiled("forge check", &sb.forge(&["check", "--no-host-macros"], Some(&plugin), env));
    }
    assert_eq!(sb.build_script_runs(), runs, "the build script ran again");
}

/// Proc-macros are Forge's by default on these hosts (`--no-host-macros`
/// and `FORGE_HOST_MACROS=0` turn that off, `--host-macros` wins over the
/// variable): each change of the option compiles the proc-macro again, and
/// nothing else of what `check` shares with `build`.
#[test]
fn host_macros_recompiles_the_proc_macro_and_keeps_the_metadata() {
    if !HOST_MACROS {
        // Not a host Forge compiles proc-macros for.
        return;
    }
    let Some(plugin) = find_matching_backend() else { return };
    let sb = Sandbox::new("host-macros-toggle", "");
    recompiled("forge build", &sb.forge(&["build"], Some(&plugin), &[]));
    recompiled("forge check", &sb.forge(&["check"], Some(&plugin), &[]));

    type Round<'a> = (&'a [&'a str], &'a [(&'a str, &'a str)]);
    let off = [("FORGE_HOST_MACROS", "0")];
    let rounds: [Round; 4] = [
        (&["build", "--no-host-macros"], &[]),
        (&["build"], &[]),
        (&["build"], &off),
        (&["build", "--host-macros"], &off),
    ];
    for (round, (args, env)) in rounds.into_iter().enumerate() {
        let what = format!("round {round}: {env:?} forge {}", args.join(" "));
        let out = sb.forge(args, Some(&plugin), env);
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(!stderr.contains("--host-macros needs"), "{what}:\n{stderr}");
        let again = recompiled(&what, &out);
        assert!(again.contains("pm"), "{what}: the proc-macro was not compiled again:\n{stderr}");
        assert_nothing_recompiled(&format!("{what}, again"), &sb.forge(args, Some(&plugin), env));
        // The check of the same build: the metadata of the dependencies
        // never depended on the option.
        let check: Vec<&str> = ["check"].into_iter().chain(args[1..].iter().copied()).collect();
        let out = sb.forge(&check, Some(&plugin), env);
        let checked = recompiled(&format!("{what}, then check"), &out);
        for unit in ["dep_a", "dep_b"] {
            assert!(!checked.contains(unit), "{what}: `{unit}` was checked again:\n{}", String::from_utf8_lossy(&out.stderr));
        }
        assert_nothing_recompiled(&format!("{what}, then check again"), &sb.forge(&check, Some(&plugin), env));
        assert_nothing_recompiled(&format!("{what}, after the check"), &sb.forge(args, Some(&plugin), env));
    }
}

#[test]
fn rustdocflags_of_a_cargo_config_do_not_set_test_apart_from_build() {
    let Some(plugin) = find_matching_backend() else { return };
    // Doc tests are then LLVM's, and link whole libraries: a command that
    // runs none, in a profile whose libraries are whole anyway, keeps the
    // configuration of `build`.
    let sb = Sandbox::new("rustdocflags", "");
    fs::create_dir_all(sb.0.join("proj/.cargo")).unwrap();
    fs::write(sb.0.join("proj/.cargo/config.toml"), "[build]\nrustdocflags = [\"--cfg\", \"docsrs\"]\n").unwrap();
    switching_commands_recompiles_nothing(&sb, Some(&plugin), &[]);
    // With the doc tests too.
    let out = sb.forge(&["test"], Some(&plugin), &[]);
    assert!(dependencies_in(&recompiled("forge test", &out)).is_empty(), "{}", String::from_utf8_lossy(&out.stderr));
    assert_nothing_recompiled("forge build after forge test", &sb.forge(&["build"], Some(&plugin), &[]));
}

/// A target of another architecture whose standard library this toolchain
/// has, for a cross build from this host: `None` without one.
fn installed_cross_target() -> Option<&'static str> {
    let target = match (std::env::consts::OS, std::env::consts::ARCH) {
        ("macos", "aarch64") => "x86_64-apple-darwin",
        ("macos", "x86_64") => "aarch64-apple-darwin",
        ("linux", "x86_64") => "aarch64-unknown-linux-gnu",
        ("linux", "aarch64") => "x86_64-unknown-linux-gnu",
        _ => return None,
    };
    let out = Command::new(toolchain_rustc()).args(["--print", "sysroot"]).output().ok()?;
    let sysroot = PathBuf::from(String::from_utf8_lossy(&out.stdout).trim());
    sysroot.join("lib/rustlib").join(target).join("lib").is_dir().then_some(target)
}

/// A build for this machine and a cross build in one target directory
/// compile what plain cargo's do: the units they share (the proc-macro,
/// the build script and their libraries, which cargo compiles for this
/// machine in both) stay up to date, and a switch compiles nothing once
/// each has run. An edit of the proc-macro's library compiles it, the
/// proc-macro and its user again, once. (Only libraries for the other
/// machine: no linking for it.)
#[test]
fn native_and_cross_builds_share_host_code_as_plain_cargo_does() {
    let Some(plugin) = find_matching_backend() else { return };
    let Some(cross) = installed_cross_target() else { return };
    // Cargo shares the units of the host code between the two builds of a
    // release profile; in a dev profile, a cross build has host code of
    // its own (with debuginfo, unlike the build-override default of a
    // build for this machine), and the switch compiles it once.
    let profiles = [
        ("cross-release", "", "release"),
        ("cross-release-abort", "[profile.release]\npanic = \"abort\"\n", "release"),
        ("cross-dev", "", "dev"),
    ];
    for (name, manifest, profile) in profiles {
        let sb = Sandbox::new(name, manifest);
        let plain_dir = sb.0.join("plain");
        let plain_dir = plain_dir.to_str().unwrap();
        let native = ["build", "--lib", "--profile", profile];
        let other = ["build", "--lib", "--profile", profile, "--target", cross];
        let forge = |args: &[&str]| sb.forge(args, Some(&plugin), &[]);
        let plain = |args: &[&str]| sb.cargo(&[args, &["--target-dir", plain_dir]].concat());
        // Each command as plain cargo compiles it, then as forge does.
        let step = |what: &str, args: &[&str]| {
            let expected = recompiled(&format!("{name}: cargo {what}"), &plain(args));
            let out = forge(args);
            assert_eq!(recompiled(&format!("{name}: forge {what}"), &out), expected, "{name}: forge {what}:\n{}", String::from_utf8_lossy(&out.stderr));
        };
        recompiled(&format!("{name}: cargo build"), &plain(&native));
        recompiled(&format!("{name}: forge build"), &forge(&native));
        step("build --target", &other);
        for round in 0..2 {
            for args in [&native[..], &other] {
                assert_nothing_recompiled(&format!("{name}, round {round}: forge {}", args.join(" ")), &forge(args));
            }
        }

        std::thread::sleep(std::time::Duration::from_millis(50));
        fs::write(sb.0.join("deps/pm_helper/src/lib.rs"), "pub fn literal() -> &'static str { \"43u64\" }\n").unwrap();
        step("build after the edit", &native);
        step("build --target after the edit", &other);
        for args in [&native[..], &other] {
            assert_nothing_recompiled(&format!("{name}, after the edit: forge {}", args.join(" ")), &forge(args));
        }
        // The program has the proc-macro's new code.
        recompiled(&format!("{name}: forge build of the program"), &forge(&["build", "--profile", profile]));
        let dir = if profile == "dev" { "debug" } else { profile };
        let run = Command::new(sb.0.join("proj/target").join(dir).join("leaf")).output().unwrap();
        assert_eq!(String::from_utf8_lossy(&run.stdout).trim(), "hello-8 151", "{name}");
    }
}
