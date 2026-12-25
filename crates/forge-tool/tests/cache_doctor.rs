//! Exercise rustc's real output links and working-to-finalized rename.
//! Set FORGE_BACKEND to the plugin built from the same tree for build tests,
//! and FORGE_TOOLCHAIN to the toolchain it was built with when that is not
//! the default one (`1.99.1`, say).
#![cfg(any(target_os = "linux", target_os = "macos"))]

use std::collections::BTreeMap;
use std::fs;
use std::os::unix::fs::{DirBuilderExt, MetadataExt, PermissionsExt, symlink};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

/// What makes Forge or Cargo act as in CI (`CI_VARS` in `power.rs`). There
/// Forge keeps no incremental session of a cold build, and the doctor has
/// nothing to verify.
const CI_VARS: &[&str] = &[
    "CI",
    "GITHUB_ACTIONS",
    "GITLAB_CI",
    "BUILDKITE",
    "CIRCLECI",
    "JENKINS_URL",
    "TF_BUILD",
    "TRAVIS",
    "BITBUCKET_BUILD_NUMBER",
];

/// The directory, and whether to keep objects on Linux as rustc does on macOS
/// ([`Fixture::keep_objects`]).
struct Fixture(PathBuf, bool);

impl Drop for Fixture {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

impl Fixture {
    fn new(tag: &str) -> Self {
        let dir = std::env::temp_dir()
            .canonicalize()
            .unwrap()
            .join(format!("forge-cache-doctor-{tag}-{}", std::process::id()));
        fs::DirBuilder::new().mode(0o700).create(&dir).unwrap();
        let fixture = Self(dir, false);
        fs::create_dir_all(fixture.0.join("demo/src")).unwrap();
        fs::write(
            fixture.0.join("Cargo.toml"),
            "[workspace]\nresolver='2'\nmembers=['demo']\n",
        )
        .unwrap();
        fs::write(
            fixture.0.join("demo/Cargo.toml"),
            "[package]\nname='demo'\nversion='0.1.0'\nedition='2024'\n",
        )
        .unwrap();
        fs::write(
            fixture.0.join("demo/src/lib.rs"),
            "pub fn answer() -> u32 { 42 }",
        )
        .unwrap();
        fixture
    }

    /// With `split-debuginfo=unpacked`, the default of the dev profile on
    /// macOS, rustc keeps a unit's objects next to its outputs, and those in
    /// the session are hard links to them. On Linux only this flag does that.
    fn keep_objects(&mut self) {
        let manifest = self.0.join("Cargo.toml");
        let text = fs::read_to_string(&manifest).unwrap();
        fs::write(
            manifest,
            text + "[profile.dev]\nsplit-debuginfo='unpacked'\n",
        )
        .unwrap();
        self.1 = cfg!(target_os = "linux");
    }

    fn command(&self) -> Command {
        let mut cmd = Command::new(env!("CARGO_BIN_EXE_forge"));
        for (name, _) in std::env::vars_os() {
            let key = name.to_string_lossy();
            if key.starts_with("CARGO_")
                || key.starts_with("FORGE_")
                || key.starts_with("__FORGE_")
                || key.starts_with("RUSTC")
                || key.ends_with("RUSTFLAGS")
                || CI_VARS.contains(&&*key)
            {
                cmd.env_remove(name);
            }
        }
        cmd.current_dir(&self.0)
            .env("CARGO_HOME", self.0.join("cargo"))
            .env("FORGE_HOME", self.0.join("home"))
            .env("CARGO_NET_OFFLINE", "true")
            .env("CARGO_BUILD_JOBS", "1")
            .env("FORGE_SCHEDULER", "0");
        if self.1 {
            cmd.env("RUSTFLAGS", "-Zsplit-dwarf-kind=single")
                .env("RUSTC_BOOTSTRAP", "1");
        }
        cmd
    }

    fn run(&self, args: &[&str], plugin: &Path) -> String {
        let (ok, stdout) = self.try_run(args, plugin);
        assert!(ok, "forge {args:?} failed");
        stdout
    }

    fn try_run(&self, args: &[&str], plugin: &Path) -> (bool, String) {
        let out = self
            .command()
            .args(toolchain().filter(|_| args[0] != "cache"))
            .args(args)
            .env("FORGE_BACKEND", plugin)
            .output()
            .unwrap();
        // The harness shows this only when the test fails.
        eprintln!(
            "$ forge {}\n{}{}",
            args.join(" "),
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
        (out.status.success(), String::from_utf8(out.stdout).unwrap())
    }

    /// Previews a budget of zero, and expects `verified` removable sessions
    /// among the `total` on disk.
    fn expect_sessions(&self, verified: usize, total: usize, plugin: &Path) {
        let report = self.run(&["cache", "doctor", "--max-size=0"], plugin);
        let found = sessions(&self.0);
        assert!(
            report.contains(&format!("{verified} verified inactive sessions"))
                && found.len() == total,
            "expected {verified} verified of {total} sessions, found {:#?}\n{report}",
            found.keys().collect::<Vec<_>>()
        );
    }

    /// `forge cache doctor` with `args` in `dir`, without a plugin.
    fn doctor(&self, dir: &str, args: &[&str]) -> (bool, String) {
        let out = self
            .command()
            .current_dir(self.0.join(dir))
            .args(["cache", "doctor"])
            .args(args)
            .output()
            .unwrap();
        let text = [out.stdout, out.stderr].concat();
        (out.status.success(), String::from_utf8(text).unwrap())
    }

    /// Another package, with one file in its incremental directory.
    fn package(&self, dir: &str, manifest: &str) -> PathBuf {
        let root = self.0.join(dir);
        let name = root.file_name().unwrap().to_str().unwrap();
        fs::create_dir_all(root.join("src")).unwrap();
        fs::write(root.join("src/lib.rs"), "").unwrap();
        fs::write(
            root.join("Cargo.toml"),
            format!("[package]\nname='{name}'\nversion='0.1.0'\nedition='2024'\n{manifest}"),
        )
        .unwrap();
        let incr = root.join("target/debug/incremental");
        fs::create_dir_all(&incr).unwrap();
        fs::write(incr.join("unverified"), "preserve me").unwrap();
        root
    }
}

fn toolchain() -> Option<String> {
    let name = std::env::var("FORGE_TOOLCHAIN").ok()?;
    (!name.is_empty()).then(|| format!("+{name}"))
}

/// The plugin to build with. Without one, the tests of real builds do nothing.
fn plugin() -> Option<PathBuf> {
    let Some(plugin) = std::env::var_os("FORGE_BACKEND").filter(|p| !p.is_empty()) else {
        eprintln!("requires a matching FORGE_BACKEND");
        return None;
    };
    let plugin = PathBuf::from(plugin);
    assert!(plugin.is_file(), "FORGE_BACKEND: no plugin at {plugin:?}");
    Some(plugin)
}

/// rustc 1.99 links the previous session's files into the next one and keeps
/// both. Since 1.100 it reads the previous session in place, then removes it.
fn keeps_previous_session() -> bool {
    let out = Command::new("rustc")
        .args(toolchain())
        .arg("--version")
        .output()
        .unwrap();
    let text = String::from_utf8(out.stdout).unwrap();
    let minor = text
        .strip_prefix("rustc 1.")
        .and_then(|v| v.split('.').next())
        .and_then(|v| v.parse::<u32>().ok());
    minor.unwrap_or_else(|| panic!("no rustc version in {text:?}")) < 100
}

type Files = BTreeMap<PathBuf, Vec<u8>>;

/// Each session, finalized or not, of the debug profile, with its files.
fn sessions(root: &Path) -> BTreeMap<PathBuf, Files> {
    let list = |dir: &Path| {
        fs::read_dir(dir)
            .into_iter()
            .flatten()
            .map(|e| e.unwrap().path())
            .collect::<Vec<_>>()
    };
    list(&root.join("target/debug/incremental"))
        .iter()
        .flat_map(|krate| list(krate))
        .filter(|p| p.is_dir())
        .map(|session| {
            let files = list(&session)
                .into_iter()
                .map(|p| (p.clone(), fs::read(p).unwrap()))
                .collect();
            (session, files)
        })
        .collect()
}

#[test]
fn explicit_roots_store_links_and_cargo_plugin() {
    let f = Fixture::new("paths");
    let store = f.0.join("store");
    fs::create_dir(&store).unwrap();
    fs::write(store.join("blob"), [1; 17]).unwrap();
    let alias = f.0.join("alias");
    symlink(&store, &alias).unwrap();
    let out = f
        .command()
        .env("FORGE_STORE", &alias)
        .args(["cache", "doctor", "--max-size=5G"])
        .output()
        .unwrap();
    assert!(out.status.success());
    assert!(
        String::from_utf8(out.stdout)
            .unwrap()
            .contains("17 B logical")
    );
    let bad = f
        .command()
        .args(["cache", "doctor", "--workspace", "demo"])
        .output()
        .unwrap();
    assert!(!bad.status.success());
    let plugin = f.0.join("cargo-cache");
    fs::write(&plugin, "#!/bin/sh\necho forwarded-\"$1-$2\"\n").unwrap();
    fs::set_permissions(plugin, fs::Permissions::from_mode(0o755)).unwrap();
    let mut paths = vec![f.0.clone()];
    paths.extend(std::env::split_paths(&std::env::var_os("PATH").unwrap()));
    let out = f
        .command()
        .env("PATH", std::env::join_paths(paths).unwrap())
        .args(["cache", "list"])
        .output()
        .unwrap();
    assert!(
        String::from_utf8_lossy(&out.stdout).contains("forwarded-cache-list"),
        "{out:?}"
    );
}

#[test]
fn the_workspace_is_the_one_cargo_builds() {
    let f = Fixture::new("workspace");
    fs::write(
        f.0.join("Cargo.toml"),
        "[workspace]\nresolver='2'\nmembers=['demo']\nexclude=['excluded']\n",
    )
    .unwrap();
    let excluded = f.package("excluded", "");
    let forgotten = f.package("forgotten", "");
    let elsewhere = f.package("excluded/elsewhere", "workspace='../../demo'\n");
    fs::create_dir_all(f.0.join("target/debug/incremental")).unwrap();
    let parent = f.0.join("target/debug/incremental/unverified");
    fs::write(&parent, "parent").unwrap();
    let measured = |root: &Path| format!("workspace incremental {}: ", root.display());

    // Cargo builds an excluded package in its own target directory.
    for (dir, args) in [
        ("excluded", &[][..]),
        ("excluded/src", &[]),
        (".", &["--workspace", "excluded"]),
        (".", &["--workspace=excluded"]),
    ] {
        let (ok, text) = f.doctor(dir, args);
        assert!(
            ok && text.contains(&measured(&excluded)),
            "{dir} {args:?}: {text}"
        );
        assert!(!text.contains(&measured(&f.0)), "{dir} {args:?}: {text}");
    }
    for dir in [".", "demo", "demo/src"] {
        let (ok, text) = f.doctor(dir, &[]);
        assert!(ok && text.contains(&measured(&f.0)), "{dir}: {text}");
    }
    let absolute = format!("--workspace={}", excluded.display());
    let (ok, text) = f.doctor(".", &["--workspace=.", &absolute]);
    assert!(
        ok && text.contains(&measured(&f.0)) && text.contains(&measured(&excluded)),
        "{text}"
    );

    // A member is not a root. Neither Cargo nor the doctor accepts a package
    // that a manifest forgot, or one whose workspace is not a workspace.
    for args in [&["--workspace", "demo"][..], &["--workspace=demo"]] {
        let (ok, text) = f.doctor(".", args);
        assert!(!ok && text.contains("is not a workspace root"), "{text}");
        assert!(
            text.contains(&format!("its workspace is {}\n", f.0.display())),
            "{text}"
        );
    }
    for dir in ["forgotten", "excluded/elsewhere"] {
        let (ok, text) = f.doctor(dir, &["--max-size=0", "--apply"]);
        assert!(
            !ok && text.contains("cannot determine the Cargo workspace"),
            "{dir}: {text}"
        );
        assert!(!text.contains("workspace incremental"), "{dir}: {text}");
    }
    let (ok, text) = f.doctor("excluded", &["--max-size=0", "--apply"]);
    assert!(!ok && text.contains("budget unmet"), "{text}");
    assert_eq!(fs::read_to_string(parent).unwrap(), "parent");
    for root in [excluded, forgotten, elsewhere] {
        let data = root.join("target/debug/incremental/unverified");
        assert_eq!(fs::read_to_string(data).unwrap(), "preserve me");
    }
}

/// rustup downloads a missing toolchain unless told not to. Versions before
/// 1.28 cannot be told: they download whenever their server answers. They do
/// so too for an installed toolchain that lacks a target of the project's.
#[test]
fn a_missing_toolchain_is_refused_and_not_installed() {
    let f = Fixture::new("toolchain");
    let bin = f.0.join("bin");
    let log = f.0.join("rustup.log");
    let toolchain = f.0.join("rustup/toolchains/1.60.0");
    let script = |path: PathBuf, text: &str| {
        fs::create_dir_all(path.parent().unwrap()).unwrap();
        fs::write(&path, format!("#!/bin/sh\n{text}")).unwrap();
        fs::set_permissions(path, fs::Permissions::from_mode(0o755)).unwrap();
    };
    script(
        bin.join("rustup"),
        r#"echo "auto-install=$RUSTUP_AUTO_INSTALL server=$RUSTUP_DIST_SERVER" >> "$RUSTUP_LOG"
case "$RUSTUP_VERSION $RUSTUP_AUTO_INSTALL $RUSTUP_DIST_SERVER" in
  "1.29 0 "* | "1.27 "?" file:///dev/null/"*) echo "error: not installed" >&2; exit 1 ;;
esac
echo installed >> "$RUSTUP_LOG"
"#,
    );
    for proxy in ["rustc", "cargo"] {
        symlink("rustup", bin.join(proxy)).unwrap();
    }
    fs::write(
        f.0.join("rust-toolchain.toml"),
        "[toolchain]\nchannel='1.60.0'\ntargets=['wasm32-unknown-unknown']\n",
    )
    .unwrap();
    let doctor = |version: &str, name: &str| {
        let _ = fs::remove_file(&log);
        let out = f
            .command()
            .args(["cache", "doctor"])
            .env("RUSTUP_TOOLCHAIN", name)
            .env("RUSTUP_HOME", f.0.join("rustup"))
            .env("RUSTUP_LOG", &log)
            .env("RUSTUP_VERSION", version)
            .env("RUSTUP_AUTO_INSTALL", "1")
            .env("RUSTUP_DIST_SERVER", "https://static.rust-lang.org")
            .env("PATH", format!("{}:/usr/bin:/bin", bin.display()))
            .output()
            .unwrap();
        let calls = fs::read_to_string(&log).unwrap();
        assert!(!calls.is_empty(), "rustup was not asked");
        for call in calls.lines() {
            assert_eq!(call, "auto-install=0 server=file:///dev/null/no-installs");
        }
        let text = String::from_utf8([out.stdout, out.stderr].concat()).unwrap();
        (out.status.success(), text)
    };
    for version in ["1.27", "1.29"] {
        for name in ["", "1.60.0"] {
            let (ok, text) = doctor(version, name);
            assert!(!ok && text.contains("must be installed first"), "{text}");
        }
    }

    // Installed, without the target.
    script(
        toolchain.join("bin/rustc"),
        "echo 'rustc 1.60.0'\necho 'host: any'\n",
    );
    script(
        toolchain.join("bin/cargo"),
        &format!(
            "case $1 in -vV) echo 'cargo 1.60.0' ;; *) echo '{}' ;; esac\n",
            f.0.join("Cargo.toml").display()
        ),
    );
    let (ok, text) = doctor("1.27", "");
    let measured = format!("workspace incremental {}: ", f.0.display());
    assert!(ok && text.contains(&measured), "{text}");
    // Another one is asked for, and it is missing.
    let (ok, text) = doctor("1.27", "1.61.0");
    assert!(!ok && text.contains("must be installed first"), "{text}");
}

/// FORGE_CARGO and FORGE_RUSTC win over the project's toolchain, installed or
/// not. One that does not work is an error, as in a build.
#[test]
fn a_broken_tool_from_the_environment_is_not_replaced() {
    let f = Fixture::new("named-tools");
    let script = |path: &str, text: &str| {
        let path = f.0.join(path);
        fs::create_dir_all(path.parent().unwrap()).unwrap();
        fs::write(&path, format!("#!/bin/sh\n{text}")).unwrap();
        fs::set_permissions(path, fs::Permissions::from_mode(0o755)).unwrap();
    };
    // Each cargo says in the log which one ran.
    for dir in ["rustup/toolchains/1.60.0/bin", "own"] {
        script(
            &format!("{dir}/rustc"),
            "echo 'rustc 1.60.0'\necho 'host: any'\n",
        );
        let root = f.0.join("Cargo.toml");
        script(
            &format!("{dir}/cargo"),
            &format!(
                "case $1 in -vV) echo 'cargo 1.60.0' ;; *) echo {dir} >> \"$LOG\"; echo '{}' ;; esac\n",
                root.display()
            ),
        );
    }
    script("broken/cargo", "exit 1\n");
    script("broken/rustc", "exit 1\n");
    script("no-rustc/cargo", "echo 'cargo 1.60.0'\n");
    // rustup before 1.28 fails when it cannot download what the file lists.
    script("bin/rustup", "echo 'error: no server' >&2; exit 1\n");
    for proxy in ["rustc", "cargo"] {
        symlink("rustup", f.0.join("bin").join(proxy)).unwrap();
    }
    fs::create_dir(f.0.join("lone")).unwrap();
    symlink("../bin/rustup", f.0.join("lone/cargo")).unwrap();
    fs::write(
        f.0.join("rust-toolchain.toml"),
        "[toolchain]\nchannel='1.60.0'\ntargets=['wasm32-unknown-unknown']\n",
    )
    .unwrap();
    let log = f.0.join("cargo.log");
    let doctor = |tools: &[(&str, &str)]| {
        let _ = fs::remove_file(&log);
        let out = f
            .command()
            .args(["cache", "doctor"])
            .env_remove("RUSTUP_TOOLCHAIN")
            .env("RUSTUP_HOME", f.0.join("rustup"))
            .env("LOG", &log)
            .env("PATH", format!("{}:/usr/bin:/bin", f.0.join("bin").display()))
            .envs(tools.iter().map(|(name, tool)| {
                let bare = tool.is_empty() || !tool.contains('/');
                (name, if bare { tool.into() } else { f.0.join(tool) })
            }))
            .output()
            .unwrap();
        let text = String::from_utf8([out.stdout, out.stderr].concat()).unwrap();
        let ran = fs::read_to_string(&log).unwrap_or_default();
        (out.status.success(), text, ran)
    };
    let measured = format!("workspace incremental {}: ", f.0.display());
    for tools in [
        &[("FORGE_CARGO", "missing/cargo")][..],
        &[("FORGE_CARGO", "broken/cargo")],
        &[("FORGE_CARGO", "no-rustc/cargo")],
        // A proxy, without the rustc that belongs to it.
        &[("FORGE_CARGO", "lone/cargo")],
        &[("FORGE_CARGO", "no-such-cargo")],
        &[("FORGE_CARGO", "")],
        &[("FORGE_RUSTC", "missing/rustc")],
        &[("FORGE_RUSTC", "broken/rustc")],
        &[("FORGE_CARGO", "own/cargo"), ("FORGE_RUSTC", "broken/rustc")],
        &[("FORGE_CARGO", "broken/cargo"), ("FORGE_RUSTC", "own/rustc")],
        &[("FORGE_CARGO", "bin/cargo"), ("FORGE_RUSTC", "broken/rustc")],
        &[("FORGE_CARGO", "broken/cargo"), ("FORGE_RUSTC", "bin/rustc")],
        // Not a proxy: there is no rustup.
        &[("FORGE_CARGO", "missing/rustup")],
    ] {
        let (ok, text, ran) = doctor(tools);
        assert!(!ok && !text.contains(&measured), "{tools:?}: {text}");
        assert!(
            text.contains("FORGE_CARGO / FORGE_RUSTC do not point to a working toolchain"),
            "{tools:?}: {text}"
        );
        // Installing the project's toolchain would not help.
        assert!(!text.contains("must be installed first"), "{tools:?}: {text}");
        assert_eq!(ran, "", "{tools:?}");
    }
    for (tools, cargo) in [
        (&[("FORGE_CARGO", "own/cargo")][..], "own\n"),
        (&[("FORGE_RUSTC", "own/rustc")], "own\n"),
        // rustup's proxies stand for the toolchain that the project names.
        (&[], "rustup/toolchains/1.60.0/bin\n"),
        (&[("FORGE_CARGO", "bin/cargo")], "rustup/toolchains/1.60.0/bin\n"),
        (&[("FORGE_RUSTC", "bin/rustc")], "rustup/toolchains/1.60.0/bin\n"),
        (&[("FORGE_CARGO", "cargo")], "rustup/toolchains/1.60.0/bin\n"),
    ] {
        let (ok, text, ran) = doctor(tools);
        assert!(ok && text.contains(&measured), "{tools:?}: {text}");
        assert_eq!(ran, cargo, "{tools:?}");
    }
}

#[test]
fn unmet_budget_fails_only_on_apply_and_preserves_unverified_files() {
    let f = Fixture::new("protected");
    let incr = f.0.join("target/debug/incremental");
    fs::create_dir_all(&incr).unwrap();
    let data = incr.join("unverified");
    fs::write(&data, b"preserve me").unwrap();
    let preview = ["cache", "doctor", "--workspace-max-size=0"];
    let result = f.command().args(preview).output().unwrap();
    assert!(result.status.success());
    assert!(String::from_utf8_lossy(&result.stdout).contains("budget unmet"));
    let result = f.command().args(preview).arg("--apply").output().unwrap();
    assert!(!result.status.success());
    assert!(String::from_utf8_lossy(&result.stderr).contains("budget unmet"));
    let result = f
        .command()
        .env("CARGO_TARGET_DIR", f.0.join("outside"))
        .args(preview)
        .arg("--apply")
        .output()
        .unwrap();
    assert!(!result.status.success());
    assert!(String::from_utf8_lossy(&result.stderr).contains("external"));
    assert_eq!(fs::read(data).unwrap(), b"preserve me");
}

/// The names of the objects in the sessions, and their hard links.
fn object_links(root: &Path) -> Vec<(PathBuf, u64)> {
    sessions(root)
        .into_values()
        .flat_map(BTreeMap::into_keys)
        .filter(|path| path.extension().is_some_and(|e| e == "o"))
        .map(|path| (path.clone(), fs::metadata(path).unwrap().nlink()))
        .collect()
}

#[test]
fn real_library_outputs_survive_cold_warm_and_check_cleanup() {
    let Some(plugin) = plugin() else { return };
    library_outputs_survive_cleanup(&Fixture::new("real"), &plugin, cfg!(target_os = "macos"));
}

#[test]
fn real_objects_kept_for_debuggers_survive_cleanup() {
    let Some(plugin) = plugin() else { return };
    let mut f = Fixture::new("objects");
    f.keep_objects();
    library_outputs_survive_cleanup(&f, &plugin, true);
}

/// `kept`: does rustc keep the objects that the sessions link?
fn library_outputs_survive_cleanup(f: &Fixture, plugin: &Path, kept: bool) {
    fs::write(
        f.0.join("demo/src/main.rs"),
        "fn main(){println!(\"{}\",demo::answer());}",
    )
    .unwrap();
    f.run(&["build"], plugin);
    let objects = object_links(&f.0);
    assert!(
        objects.len() >= 2 && objects.iter().all(|(_, n)| *n == 1 + u64::from(kept)),
        "{objects:?}"
    );
    f.expect_sessions(2, 2, plugin);
    fs::write(
        f.0.join("demo/src/lib.rs"),
        "pub fn answer() -> u32 { 123 }",
    )
    .unwrap();
    f.run(&["build"], plugin);
    // The executable's object is reused. With rustc 1.99 its two sessions
    // share that file, so neither is proven to be the only owner. Neither is
    // the library's previous session, whose files rustc linked and unlinked.
    let keeps_previous = keeps_previous_session();
    let (verified, protected) = if keeps_previous { (1, 3) } else { (2, 0) };
    f.expect_sessions(verified, verified + protected, plugin);
    f.run(&["check", "--lib"], plugin);
    let verified = verified + 1;
    f.expect_sessions(verified, verified + protected, plugin);
    fn links(root: &Path, outputs: &mut Vec<(PathBuf, Vec<u8>)>) {
        for entry in fs::read_dir(root).unwrap() {
            let entry = entry.unwrap();
            let path = entry.path();
            let md = entry.metadata().unwrap();
            if md.is_dir() && entry.file_name() != "incremental" {
                links(&path, outputs);
            } else if md.is_file()
                && md.nlink() >= 2
                && path.extension().is_some_and(|e| e == "rmeta" || e == "o")
            {
                outputs.push((path.clone(), fs::read(path).unwrap()));
            }
        }
    }
    let mut outputs = Vec::new();
    links(&f.0.join("target/debug"), &mut outputs);
    let count = |extension: &str| {
        outputs
            .iter()
            .filter(|(path, _)| path.extension().unwrap() == extension)
            .count()
    };
    assert!(count("rmeta") >= 2);
    assert_eq!(count("o") >= 2, kept);
    let before = sessions(&f.0);
    let apply = ["cache", "doctor", "--max-size=0", "--apply"];
    if keeps_previous {
        let out = f.command().args(apply).output().unwrap();
        assert!(!out.status.success());
        assert!(String::from_utf8_lossy(&out.stderr).contains("budget unmet"));
    } else {
        f.run(&apply, plugin);
    }
    for (path, bytes) in outputs {
        assert_eq!(fs::read(path).unwrap(), bytes);
    }
    f.expect_sessions(0, protected, plugin);
    for (session, files) in sessions(&f.0) {
        assert_eq!(files, before[&session], "{session:?}");
    }
    fs::write(
        f.0.join("demo/src/lib.rs"),
        "pub fn answer() -> u32 { 4567 }",
    )
    .unwrap();
    f.run(&["build"], plugin);
    let out = Command::new(f.0.join("target/debug/demo"))
        .output()
        .unwrap();
    assert_eq!(out.stdout, b"4567\n");
    // Without a previous session, every toolchain can meet the budget.
    fs::remove_dir_all(f.0.join("target")).unwrap();
    fs::write(f.0.join("demo/src/lib.rs"), "pub fn answer() -> u32 { 89 }").unwrap();
    // The build creates the artifact lock and must not void the receipt of
    // the check before it.
    f.run(&["check", "--lib"], plugin);
    f.expect_sessions(1, 1, plugin);
    f.run(&["build"], plugin);
    f.expect_sessions(3, 3, plugin);
    f.run(&apply, plugin);
    assert!(sessions(&f.0).is_empty());
}

/// Cargo before the `build/<package>/<hash>/out` layout has the script's file
/// at `build/demo-<hash>/out/out`, where the newer one has directories.
#[test]
fn real_kept_objects_are_found_beside_a_build_script_output_named_out() {
    let Some(plugin) = plugin() else { return };
    let mut f = Fixture::new("script");
    f.keep_objects();
    fs::write(
        f.0.join("demo/build.rs"),
        "fn main() {
            let dir = std::env::var_os(\"OUT_DIR\").unwrap();
            std::fs::write(std::path::Path::new(&dir).join(\"out\"), \"generated\").unwrap();
        }",
    )
    .unwrap();
    fs::write(
        f.0.join("demo/src/lib.rs"),
        "pub fn text() -> &'static str { include_str!(concat!(env!(\"OUT_DIR\"), \"/out\")) }",
    )
    .unwrap();
    f.run(&["build"], &plugin);
    assert!(object_links(&f.0).iter().any(|(_, links)| *links > 1));
    f.expect_sessions(2, 2, &plugin);
    f.run(&["cache", "doctor", "--max-size=0", "--apply"], &plugin);
    assert!(sessions(&f.0).is_empty());
    fn generated(dir: &Path) -> usize {
        fs::read_dir(dir)
            .unwrap()
            .map(|entry| entry.unwrap())
            .map(|entry| match entry.file_type().unwrap() {
                t if t.is_dir() => generated(&entry.path()),
                _ if entry.file_name() != "out" => 0,
                _ => usize::from(fs::read(entry.path()).unwrap() == b"generated"),
            })
            .sum()
    }
    assert_eq!(generated(&f.0.join("target/debug/build")), 1);
}

#[test]
fn real_applies_keep_other_workspaces_and_unfinished_sessions() {
    let Some(plugin) = plugin() else { return };
    let f = Fixture::new("apply");
    fs::write(
        f.0.join("Cargo.toml"),
        "[workspace]\nresolver='2'\nmembers=['demo']\nexclude=['excluded']\n",
    )
    .unwrap();
    f.package("excluded", "");
    let apply = ["--max-size=0", "--apply"];
    f.run(&["build"], &plugin);
    f.expect_sessions(1, 1, &plugin);
    let before = sessions(&f.0);
    let (ok, text) = f.doctor("excluded", &apply);
    assert!(!ok && text.contains("budget unmet"), "{text}");
    assert_eq!(sessions(&f.0), before, "{text}");

    // Whichever runs last finds the budget met.
    let doctors: Vec<_> = (0..4)
        .map(|_| {
            f.command()
                .args(["cache", "doctor"])
                .args(apply)
                .stdout(Stdio::piped())
                .stderr(Stdio::piped())
                .spawn()
                .unwrap()
        })
        .collect();
    for doctor in doctors {
        let out = doctor.wait_with_output().unwrap();
        assert!(out.status.success(), "{out:?}");
    }
    assert!(sessions(&f.0).is_empty());

    // rustc leaves its `-working` directory behind when a compile fails. The
    // session of the next one is verified, and does not depend on it.
    let lib = f.0.join("demo/src/lib.rs");
    fs::remove_dir_all(f.0.join("target")).unwrap();
    fs::write(&lib, "pub fn answer() -> u32 { \"no\" }").unwrap();
    assert!(!f.try_run(&["check"], &plugin).0);
    f.expect_sessions(0, 1, &plugin);
    let failed = sessions(&f.0);
    let working = failed.keys().next().unwrap();
    assert!(working.to_str().unwrap().ends_with("-working"));
    fs::write(&lib, "pub fn answer() -> u32 { 7 }").unwrap();
    f.run(&["check"], &plugin);
    f.expect_sessions(1, 2, &plugin);
    let (ok, text) = f.doctor(".", &apply);
    assert!(!ok && text.contains("budget unmet"), "{text}");
    assert_eq!(sessions(&f.0), failed, "{text}");
}
