//! Two checkouts of one workspace share the crates that did not change, and
//! nothing that knows where it was compiled.
//!
//! Compiles with LLVM, or with the plugin `FORGE_BACKEND` names.

use std::collections::BTreeSet;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

#[cfg(target_os = "macos")]
mod common;

const FILES: &[(&str, &str)] = &[
    ("Cargo.toml", "[workspace]\nmembers = [\"crates/*\"]\nresolver = \"2\"\n"),
    ("crates/base/Cargo.toml", "[package]\nname = \"base\"\nversion = \"0.1.0\"\nedition = \"2021\"\n"),
    ("crates/base/src/lib.rs", "pub mod part;\npub fn source() -> &'static str { file!() }\npub fn old_code() { let unused = 1; }\n"),
    ("crates/base/src/part.rs", "pub fn part() -> &'static str { \"part one\" }\n"),
    // A build script, and generated code.
    ("crates/generated/Cargo.toml", "[package]\nname = \"generated\"\nversion = \"0.1.0\"\nedition = \"2021\"\n"),
    ("crates/generated/build.rs", "fn main() { std::fs::write(format!(\"{}/gen.rs\", std::env::var(\"OUT_DIR\").unwrap()), \"pub fn number() -> u32 { 42 }\").unwrap(); println!(\"cargo:rerun-if-changed=build.rs\"); }\n"),
    ("crates/generated/src/lib.rs", "include!(concat!(env!(\"OUT_DIR\"), \"/gen.rs\"));\n"),
    ("crates/tool/Cargo.toml", "[package]\nname = \"tool\"\nversion = \"0.1.0\"\nedition = \"2021\"\n[dependencies]\nbase = { path = \"../base\" }\ngenerated = { path = \"../generated\" }\n"),
    ("crates/tool/src/main.rs", "fn main() { println!(\"{} {} {}\", base::source(), base::part::part(), generated::number()); }\n"),
    // Reads its own path, two crates below the executable.
    ("crates/place/Cargo.toml", "[package]\nname = \"place\"\nversion = \"0.1.0\"\nedition = \"2021\"\n"),
    ("crates/place/src/lib.rs", "#[inline(never)] pub fn place() -> String { env!(\"CARGO_MANIFEST_DIR\").to_string() }\n"),
    ("crates/middle/Cargo.toml", "[package]\nname = \"middle\"\nversion = \"0.1.0\"\nedition = \"2021\"\n[dependencies]\nplace = { path = \"../place\" }\n"),
    ("crates/middle/src/lib.rs", "#[inline(never)] pub fn place() -> String { place::place() }\n"),
    // Reads its own path, and keeps only its length.
    ("crates/length/Cargo.toml", "[package]\nname = \"length\"\nversion = \"0.1.0\"\nedition = \"2021\"\n"),
    ("crates/length/src/lib.rs", "pub const LENGTH: usize = env!(\"CARGO_MANIFEST_DIR\").len();\n"),
    // A proc-macro that reads a file of the crate it is used in.
    ("crates/reader/Cargo.toml", "[package]\nname = \"reader\"\nversion = \"0.1.0\"\nedition = \"2021\"\n[lib]\nproc-macro = true\n"),
    ("crates/reader/src/lib.rs", "#[proc_macro]\npub fn note(_: proc_macro::TokenStream) -> proc_macro::TokenStream {\n    let dir = std::env::var(\"CARGO_MANIFEST_DIR\").unwrap();\n    format!(\"{:?}\", std::fs::read_to_string(format!(\"{dir}/note.txt\")).unwrap().trim()).parse().unwrap()\n}\n"),
    ("crates/locate/Cargo.toml", "[package]\nname = \"locate\"\nversion = \"0.1.0\"\nedition = \"2021\"\n[dependencies]\nmiddle = { path = \"../middle\" }\nlength = { path = \"../length\" }\nreader = { path = \"../reader\" }\n"),
    ("crates/locate/note.txt", "note A\n"),
    ("crates/locate/src/main.rs", "fn main() { println!(\"{} {} {}\", middle::place(), length::LENGTH, reader::note!()); }\n"),
];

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

struct Sandbox(PathBuf);

impl Sandbox {
    fn new(name: &str) -> Sandbox {
        // Not canonical: `/var` is a symbolic link on macOS.
        let dir = std::env::temp_dir().join(format!("forge-relocate-{}-{name}", std::process::id()));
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

    #[cfg(target_os = "macos")]
    fn proc_macro_checkout(&self, name: &str, more: &str) -> PathBuf {
        let root = self.0.join(name);
        let mac = format!("#[proc_macro]\npub fn seven(_: proc_macro::TokenStream) -> proc_macro::TokenStream {{ \"7\".parse().unwrap() }}\n{more}");
        for (file, text) in [
            ("Cargo.toml", "[workspace]\nmembers = [\"app\", \"dep\", \"mac\"]\nresolver = \"2\"\n"),
            ("mac/Cargo.toml", "[package]\nname = \"mac\"\nversion = \"0.1.0\"\nedition = \"2021\"\n[lib]\nproc-macro = true\n"),
            ("mac/src/lib.rs", &mac),
            ("dep/Cargo.toml", "[package]\nname = \"dep\"\nversion = \"0.1.0\"\nedition = \"2021\"\n[dependencies]\nmac = { path = \"../mac\" }\n"),
            ("dep/src/lib.rs", "pub fn number() -> u32 { mac::seven!() }\n"),
            ("app/Cargo.toml", "[package]\nname = \"app\"\nversion = \"0.1.0\"\nedition = \"2021\"\n[dependencies]\ndep = { path = \"../dep\" }\n"),
            ("app/src/main.rs", "fn main() { println!(\"{}\", dep::number()); }\n"),
        ] {
            let path = root.join(file);
            fs::create_dir_all(path.parent().unwrap()).unwrap();
            fs::write(path, text).unwrap();
        }
        root
    }

    fn forge(&self, cwd: &Path, args: &[&str], env: &[(&str, &str)]) -> Output {
        let mut cmd = Command::new(env!("CARGO_BIN_EXE_forge"));
        let backend = std::env::var_os("FORGE_BACKEND");
        for (name, _) in std::env::vars_os() {
            let name = name.to_string_lossy().into_owned();
            let ours = ["CARGO", "RUST", "FORGE_", "__FORGE_"].iter().any(|p| name.starts_with(p));
            if ours && !matches!(name.as_str(), "CARGO_HOME" | "RUSTUP_HOME") {
                cmd.env_remove(name);
            }
        }
        for name in CI_VARS {
            cmd.env_remove(name);
        }
        cmd.args(args).current_dir(cwd);
        match backend {
            Some(plugin) => {
                cmd.env("FORGE_BACKEND", plugin);
                #[cfg(windows)]
                cmd.env("FORGE_EXPERIMENTAL_WINDOWS", "1");
            }
            None => drop(cmd.arg("--llvm")),
        }
        cmd.env("FORGE_CARGO", std::env::var_os("CARGO").unwrap_or_else(|| env!("CARGO").into()));
        cmd.env("FORGE_HOME", self.0.join("home")).env("FORGE_VERBOSE", "1").env("FORGE_NATIVE_CACHE", "0").env("CARGO_NET_OFFLINE", "true");
        cmd.envs(env.iter().copied()).output().unwrap()
    }

    #[cfg(unix)]
    fn forge_cmd(&self, cwd: &Path, args: &[&str], env: &[(&str, &str)]) -> Output {
        let mut cmd = Command::new(env!("CARGO_BIN_EXE_forge"));
        for (name, _) in std::env::vars_os() {
            let name = name.to_string_lossy().into_owned();
            let ours = ["CARGO", "RUST", "FORGE_", "__FORGE_"].iter().any(|p| name.starts_with(p));
            if ours && !matches!(name.as_str(), "CARGO_HOME" | "RUSTUP_HOME") {
                cmd.env_remove(name);
            }
        }
        for name in CI_VARS {
            cmd.env_remove(name);
        }
        cmd.args(args).current_dir(cwd);
        cmd.env("FORGE_HOME", self.0.join("home")).env("FORGE_NATIVE_CACHE", "0");
        cmd.envs(env.iter().copied()).output().unwrap()
    }

    /// The build's units: the ones from the store, and what was compiled,
    /// each with what became of it.
    fn build(&self, cwd: &Path, args: &[&str], env: &[(&str, &str)]) -> (BTreeSet<String>, Vec<(String, String)>) {
        let out = self.forge(cwd, args, env);
        let log = String::from_utf8_lossy(&out.stderr);
        assert!(out.status.success(), "{log}");
        let (mut hits, mut misses) = (BTreeSet::new(), Vec::new());
        for line in log.lines().filter_map(|l| l.strip_prefix("forge:   ")) {
            let f: Vec<&str> = line.splitn(5, ' ').collect();
            match f[0] {
                "hit" => drop(hits.insert(f[1].to_string())),
                "miss" => misses.push((f[1].to_string(), f[4].to_string())),
                _ => {}
            }
        }
        misses.sort();
        (hits, misses)
    }
}

impl Drop for Sandbox {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn set(names: &[&str]) -> BTreeSet<String> {
    names.iter().map(|n| n.to_string()).collect()
}

fn names(misses: &[(String, String)]) -> BTreeSet<String> {
    misses.iter().map(|(n, _)| n.clone()).collect()
}

fn plain_canonical(path: &Path) -> PathBuf {
    let canon = path.canonicalize().unwrap();
    #[cfg(windows)]
    if let Some(rest) = canon.to_str().and_then(|s| s.strip_prefix(r"\\?\"))
        && !rest.starts_with(r"UNC\")
    {
        return PathBuf::from(rest);
    }
    canon
}

/// Spelling Cargo receives from `current_dir(path)`: Unix `chdir` resolves
/// symlinks (such as macOS `/var` -> `/private/var`), whereas Windows keeps
/// junctions and 8.3 short `%TEMP%` names (such as `RUNNER~1`) unexpanded.
fn cwd_spelling(path: &Path) -> PathBuf {
    #[cfg(unix)]
    {
        path.canonicalize().unwrap()
    }
    #[cfg(windows)]
    {
        path.to_path_buf()
    }
}

fn norm_slashes(s: &str) -> String {
    s.replace('\\', "/")
}

fn run(program: &Path) -> String {
    let mut name = program.as_os_str().to_os_string();
    name.push(std::env::consts::EXE_SUFFIX);
    let out = Command::new(name).output().unwrap();
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
    String::from_utf8(out.stdout).unwrap().trim().to_string()
}

#[test]
fn a_second_checkout_reuses_unchanged_crates_and_never_another_s_path() {
    let sandbox = Sandbox::new("release");
    let (a, b) = (sandbox.checkout("first"), sandbox.checkout("second-checkout"));
    fs::write(b.join("crates/locate/note.txt"), "note B\n").unwrap();

    let (hits, misses) = sandbox.build(&a, &["build", "--release"], &[]);
    assert_eq!(hits, set(&[]));
    let fate = |name: &str| misses.iter().find(|(n, _)| n == name).unwrap_or_else(|| panic!("{name}: {misses:?}")).1.as_str();
    let msvc = cfg!(target_env = "msvc");
    // On MSVC, regular release binaries embed their PDB path inside target_dir,
    // and default `link.exe` also embeds target_dir in proc-macro `.dll.exp`
    // (`lld-link` / `rust-lld` does not).
    let reader_shared = if msvc {
        let f = fate("reader");
        assert!(matches!(f, "stored" | "output embeds the target directory"), "reader: {f}");
        f == "stored"
    } else {
        true
    };
    let mut shared = vec!["base", "generated", "build_script_build"];
    if !msvc {
        shared.push("tool");
    }
    if reader_shared {
        shared.push("reader");
    }
    for &name in &shared {
        assert_eq!(fate(name), "stored", "{name}");
    }
    assert_eq!(fate("place"), "stored for this checkout only");
    assert_ne!(fate("length"), "stored");
    if msvc {
        assert_eq!(fate("tool"), "output embeds the target directory");
        assert_eq!(fate("locate"), "output embeds the target directory");
    } else {
        assert_eq!(fate("locate"), "stored for this checkout only");
    }

    // Rebuilding checkout A into a fresh target directory reuses its
    // checkout-scoped units too.
    let fresh_a = sandbox.0.join("fresh-a-target");
    let (hits_a, misses_a) = sandbox.build(&a, &["build", "--release"], &[("CARGO_TARGET_DIR", fresh_a.to_str().unwrap())]);
    if msvc {
        let mut expected_hits = vec!["base", "generated", "build_script_build", "place", "middle", "length"];
        let mut expected_misses = vec!["tool", "locate"];
        if reader_shared {
            expected_hits.push("reader");
        } else {
            expected_misses.push("reader");
        }
        assert_eq!(hits_a, set(&expected_hits), "{hits_a:?} {misses_a:?}");
        assert_eq!(names(&misses_a), set(&expected_misses), "{misses_a:?}");
        assert!(misses_a.iter().all(|(_, why)| why == "output embeds the target directory"), "{misses_a:?}");
    } else {
        assert!(hits_a.is_superset(&set(&["place", "middle", "length", "locate"])), "{hits_a:?} {misses_a:?}");
        assert!(misses_a.is_empty(), "{misses_a:?}");
    }

    // From another directory, through a path that is not canonical.
    let manifest = b.join("Cargo.toml");
    let build_b = ["build", "--release", "--manifest-path", manifest.to_str().unwrap()];
    let (hits, misses) = sandbox.build(&sandbox.0, &build_b, &[]);
    if msvc {
        assert_eq!(hits, set(&shared), "{hits:?} {misses:?}");
        let mut expected_misses = vec!["place", "middle", "length", "tool", "locate"];
        if !reader_shared {
            expected_misses.push("reader");
        }
        assert_eq!(names(&misses), set(&expected_misses), "{misses:?}");
    } else {
        assert!(hits.is_superset(&set(&shared)), "{hits:?} {misses:?}");
        assert_eq!(names(&misses), set(&["place", "middle", "length", "locate"]), "{misses:?}");
    }

    let (tool_a, tool_b) = (norm_slashes(&run(&a.join("target/release/tool"))), norm_slashes(&run(&b.join("target/release/tool"))));
    assert_eq!(tool_a, "crates/base/src/lib.rs part one 42");
    assert_eq!(tool_a, tool_b);
    let a_cwd = cwd_spelling(&a);
    assert_eq!(
        run(&a.join("target/release/locate")),
        format!("{} {} note A", a_cwd.join("crates").join("place").display(), a_cwd.join("crates").join("length").as_os_str().len())
    );
    // Cargo was given this spelling of B, and env! says what cargo says.
    assert_eq!(
        run(&b.join("target/release/locate")),
        format!("{} {} note B", b.join("crates").join("place").display(), b.join("crates").join("length").as_os_str().len())
    );

    // Cargo believes what came from the store: nothing to do, until a file
    // of this checkout changes.
    assert_eq!(sandbox.build(&sandbox.0, &build_b, &[]), (set(&[]), vec![]));
    fs::write(b.join("crates/base/src/part.rs"), "pub fn part() -> &'static str { \"part two\" }\n").unwrap();
    let (hits, misses) = sandbox.build(&sandbox.0, &build_b, &[]);
    assert_eq!((hits, names(&misses)), (set(&[]), set(&["base", "tool"])));
    assert_eq!(norm_slashes(&run(&b.join("target/release/tool"))), "crates/base/src/lib.rs part two 42");
    // The other checkout is as it was, and takes that edit from the store.
    assert_eq!(sandbox.build(&a, &["build", "--release"], &[]), (set(&[]), vec![]));
    assert_eq!(norm_slashes(&run(&a.join("target/release/tool"))), "crates/base/src/lib.rs part one 42");
    fs::write(a.join("crates/base/src/part.rs"), "pub fn part() -> &'static str { \"part two\" }\n").unwrap();
    let (hits, misses) = sandbox.build(&a, &["build", "--release"], &[]);
    if msvc {
        assert_eq!(hits, set(&["base"]), "{hits:?} {misses:?}");
        assert_eq!(misses, vec![("tool".into(), "output embeds the target directory".into())]);
    } else {
        assert_eq!((hits, misses), (set(&["base", "tool"]), vec![]));
    }
    assert_eq!(norm_slashes(&run(&a.join("target/release/tool"))), "crates/base/src/lib.rs part two 42");

    // Off: crates are tied to their checkout, as they were.
    let c = sandbox.checkout("third");
    let (hits, _) = sandbox.build(&c, &["build", "--release"], &[("FORGE_RELOCATE_WORKSPACE", "0")]);
    assert_eq!(hits, set(&[]));
}

/// The macro, not build.rs, embeds the directory listing. Neither the
/// transcript, OUT_DIR nor rustc's list of source files changes between builds.
#[test]
#[cfg(unix)]
fn warm_store_tracks_added_renamed_and_removed_migrations() {
    // `store::settled` uses Unix ctime, which backdating mtime cannot
    // change. Wait past the latest deadline, including coarse filesystems.
    fn settle(paths: impl IntoIterator<Item = PathBuf>) {
        use std::os::unix::fs::MetadataExt;
        use std::time::{Duration, SystemTime, UNIX_EPOCH};

        let deadline = paths.into_iter().map(|path| {
            let md = fs::metadata(path).unwrap();
            let changed = UNIX_EPOCH + Duration::new(md.ctime() as u64, md.ctime_nsec() as u32);
            let margin = if md.ctime_nsec() == 0 { Duration::from_secs(2) } else { Duration::from_millis(20) };
            changed + margin
        }).max().unwrap();
        if let Ok(remaining) = deadline.duration_since(SystemTime::now()) {
            std::thread::sleep(remaining + Duration::from_millis(1));
        }
    }

    let sandbox = Sandbox::new("directory-watch");
    let root = sandbox.checkout("checkout").canonicalize().unwrap();
    let package = root.join("crates/generated");
    let migrations = root.join("migrations");
    fs::create_dir(&migrations).unwrap();
    fs::create_dir(package.join("schema")).unwrap();
    fs::write(migrations.join("0042_base.sql"), "select 42;").unwrap();
    fs::write(package.join("Cargo.toml"), r#"[package]
name = "generated"
version = "0.1.0"
edition = "2021"
[dependencies]
reader = { path = "../reader" }
"#).unwrap();
    fs::write(package.join("build.rs"), r#"
fn main() {
    use std::io::Write;
    let mut log = std::fs::OpenOptions::new().create(true).append(true).open("runs.log").unwrap();
    writeln!(log, "run").unwrap();
    println!("cargo:rerun-if-changed=schema");
    println!("cargo::rerun-if-changed=../../migrations");
}
"#).unwrap();
    fs::write(root.join("crates/reader/src/lib.rs"), r#"
#[proc_macro]
pub fn migrations(_: proc_macro::TokenStream) -> proc_macro::TokenStream {
    let package = std::env::var("CARGO_MANIFEST_DIR").unwrap();
    let mut names: Vec<_> = std::fs::read_dir(format!("{package}/../../migrations")).unwrap()
        .map(|entry| entry.unwrap().file_name().into_string().unwrap()).collect();
    names.sort();
    format!("{:?}", names.join(",")).parse().unwrap()
}
"#).unwrap();
    fs::write(package.join("src/lib.rs"), "pub const MIGRATIONS: &str = reader::migrations!();\n").unwrap();
    fs::write(root.join("crates/tool/src/main.rs"), "fn main() { println!(\"{}\", generated::MIGRATIONS); }\n").unwrap();

    let build = |runs: usize, expected: &str, reuse: bool| {
        if !reuse {
            let files = fs::read_dir(&migrations).unwrap().map(|entry| entry.unwrap().path());
            settle([package.join("schema"), migrations.clone()].into_iter().chain(files));
        }
        let (hits, misses) = sandbox.build(&root, &["build", "--release", "-p", "tool"], &[]);
        let log = package.join("runs.log");
        assert_eq!(fs::read_to_string(&log).unwrap().lines().count(), runs);
        assert_eq!(run(&root.join("target/release/tool")), expected);
        assert_eq!(hits.contains("generated"), reuse, "{hits:?} {misses:?}");
        if !reuse {
            assert!(misses.iter().any(|(name, fate)| name == "generated" && fate.starts_with("stored")), "{misses:?}");
            // The next directory mutation must also be newer than Cargo's
            // preceding build-script run, even on a whole-second clock.
            settle([log]);
        }
    };
    build(1, "0042_base.sql", false);
    let added = migrations.join("0043_events.sql");
    fs::write(&added, "select 43;").unwrap();
    build(2, "0042_base.sql,0043_events.sql", false);
    let renamed = migrations.join("0043_renamed.sql");
    fs::rename(added, &renamed).unwrap();
    build(3, "0042_base.sql,0043_renamed.sql", false);
    fs::remove_file(renamed).unwrap();
    // Back to the original membership: the first library is safe to reuse.
    build(4, "0042_base.sql", true);
}

#[test]
fn the_first_dev_build_of_a_checkout_uses_the_store_and_the_next_ones_are_incremental() {
    let sandbox = Sandbox::new("dev");
    // Escaped in dep-info.
    let (a, b) = (sandbox.checkout("first"), sandbox.checkout("with space/second"));
    let args = ["build", "-p", "tool"];
    let (hits, misses) = sandbox.build(&a, &args, &[]);
    assert_eq!(hits, set(&[]));
    assert!(misses.iter().any(|m| m == &("base".into(), "stored".into())), "{misses:?}");
    let (hits, misses) = sandbox.build(&b, &args, &[]);
    assert!(hits.is_superset(&set(&["base"])), "{hits:?} {misses:?}");
    assert!(!names(&misses).contains("base"));
    assert_eq!(norm_slashes(&run(&b.join("target/debug/tool"))), "crates/base/src/lib.rs part one 42");
    // Same units for cargo: nothing is compiled again.
    assert_eq!(sandbox.build(&b, &args, &[]), (set(&[]), vec![]));
    fs::write(b.join("crates/base/src/part.rs"), "pub fn part() -> &'static str { \"part two\" }\n").unwrap();
    let (hits, misses) = sandbox.build(&b, &args, &[]);
    assert_eq!((hits, names(&misses)), (set(&[]), set(&["base", "tool"])));
    assert!(misses.iter().all(|(_, why)| why == "incremental"), "{misses:?}");
    assert_eq!(norm_slashes(&run(&b.join("target/debug/tool"))), "crates/base/src/lib.rs part two 42");

    // The user's choice, and the option.
    for (name, env) in [("chosen", ("CARGO_INCREMENTAL", "1")), ("off", ("FORGE_RELOCATE_WORKSPACE", "0"))] {
        let (hits, misses) = sandbox.build(&sandbox.checkout(name), &["build", "-p", "base"], &[env]);
        assert_eq!((hits, misses), (set(&[]), vec![("base".into(), "incremental".into())]), "{name}");
    }
}

#[test]
#[cfg(unix)]
fn cold_dev_builds_keep_incremental_for_checkout_only_units_while_shareable_crates_hit_store() {
    let sandbox = Sandbox::new("dev-cold-incremental");
    let (a, b) = (sandbox.checkout("first"), sandbox.checkout("second"));

    // Cold dev build in checkout A: `locate` loads the manifest-reading
    // proc-macro (`reader`), so it deliberately keeps `-C incremental` to warm
    // `target/debug/incremental/` instead of writing a checkout-only store entry,
    // while shareable workspace crates still populate the store.
    let (hits, misses) = sandbox.build(&a, &["build"], &[]);
    assert_eq!(hits, set(&[]));
    assert!(misses.iter().any(|m| m == &("locate".into(), "incremental".into())), "{misses:?}");
    for name in ["base", "generated", "build_script_build", "tool", "middle"] {
        assert!(misses.iter().any(|m| m == &(name.into(), "stored".into())), "{name}: {misses:?}");
    }
    let incr_a = a.join("target/debug/incremental");
    assert!(fs::read_dir(&incr_a).ok().and_then(|mut rd| rd.next()).is_some(), "expected warmed incremental dir at {}", incr_a.display());

    // After `rm -rf target` in the same checkout A, shareable crates (and
    // checkout-scoped units that do not load manifest-reading macros) still hit
    // the store, while `locate` keeps `-C incremental` and re-warms it.
    fs::remove_dir_all(a.join("target")).unwrap();
    let (hits_clean, misses_clean) = sandbox.build(&a, &["build"], &[]);
    assert!(hits_clean.is_superset(&set(&["base", "generated", "build_script_build", "tool", "place", "middle", "length"])), "{hits_clean:?} {misses_clean:?}");
    assert!(misses_clean.iter().any(|m| m == &("locate".into(), "incremental".into())), "{misses_clean:?}");
    assert!(fs::read_dir(&incr_a).ok().and_then(|mut rd| rd.next()).is_some(), "expected warmed incremental dir after clean rebuild at {}", incr_a.display());

    // Second checkout B: shareable crates hit the store across checkouts, while
    // `locate` keeps `-C incremental` and warms B's incremental dir.
    let (hits_b, misses_b) = sandbox.build(&b, &["build"], &[]);
    assert!(hits_b.is_superset(&set(&["base", "generated", "build_script_build", "tool"])), "{hits_b:?} {misses_b:?}");
    assert!(misses_b.iter().any(|m| m == &("locate".into(), "incremental".into())), "{misses_b:?}");
    let incr_b = b.join("target/debug/incremental");
    assert!(fs::read_dir(&incr_b).ok().and_then(|mut rd| rd.next()).is_some(), "expected warmed incremental dir at {}", incr_b.display());

    // Units with flags blocking workspace relocation also keep `-C incremental`
    // on cold dev builds.
    let c = sandbox.checkout("reloc-blocked");
    let (hits_c, misses_c) = sandbox.build(&c, &["build", "-p", "base"], &[("RUSTFLAGS", "--remap-path-prefix=/nonexistent=/mapped")]);
    assert_eq!((hits_c, misses_c), (set(&[]), vec![("base".into(), "incremental".into())]));
    let incr_c = c.join("target/debug/incremental");
    assert!(fs::read_dir(&incr_c).ok().and_then(|mut rd| rd.next()).is_some(), "expected warmed incremental dir at {}", incr_c.display());
}

/// Makes the workspace say where its generated source is.
fn name_generated_source(root: &Path) {
    fs::write(root.join("crates/generated/build.rs"), "fn main() { std::fs::write(format!(\"{}/gen.rs\", std::env::var(\"OUT_DIR\").unwrap()), \"pub fn number() -> u32 { 42 }\\npub fn source() -> &'static str { file!() }\").unwrap(); println!(\"cargo:rerun-if-changed=build.rs\"); }\n").unwrap();
    fs::write(root.join("crates/tool/src/main.rs"), "fn main() { println!(\"{} {}\", generated::source(), base::part::part()); }\n").unwrap();
}

#[test]
fn a_generated_source_has_one_name_wherever_the_target_directory_is() {
    let sandbox = Sandbox::new("generated");
    let checkouts = [("inside", None), ("outside", Some("elsewhere")), ("with space", None), ("spaced out", Some("some where"))].map(|(name, target)| {
        let root = sandbox.checkout(name);
        name_generated_source(&root);
        let target = target.map_or_else(|| root.join("target"), |t| sandbox.0.join(t));
        (root, target)
    });
    // Whichever is first: what it stores is what the others would compile.
    for first in 0..checkouts.len() {
        let home = sandbox.0.join(format!("home-{first}"));
        let order = checkouts.iter().cycle().skip(first).take(checkouts.len());
        for (i, (root, target)) in order.enumerate() {
            let _ = fs::remove_dir_all(target);
            let env = [("FORGE_HOME", home.to_str().unwrap()), ("CARGO_TARGET_DIR", target.to_str().unwrap())];
            for package in [&["build", "--release", "-p", "generated"][..], &["build", "--release"]] {
                let (hits, misses) = sandbox.build(root, package, &env);
                if i == 0 {
                    assert!(misses.iter().all(|(n, why)| n != "generated" || why == "stored"), "{misses:?}");
                } else {
                    assert!(!names(&misses).contains("generated"), "{}: {hits:?} {misses:?}", root.display());
                }
                // The generated source is where cargo looks for it.
                assert_eq!(sandbox.build(root, package, &env), (set(&[]), vec![]), "{}", root.display());
            }
            assert_eq!(norm_slashes(&run(&target.join("release/tool"))), "/forge-out-dir/generated/gen.rs part one", "{}", root.display());
        }
    }
}

#[test]
fn non_workspace_build_script_dependency_is_shared_across_spaces() {
    let sandbox = Sandbox::new("ext-generated-space");
    let ext = sandbox.0.join("ext_gen");
    fs::create_dir_all(ext.join("src")).unwrap();
    fs::write(ext.join("Cargo.toml"), "[package]\nname = \"ext_gen\"\nversion = \"0.1.0\"\nedition = \"2021\"\n").unwrap();
    fs::write(
        ext.join("build.rs"),
        "fn main() { std::fs::write(format!(\"{}/gen.rs\", std::env::var(\"OUT_DIR\").unwrap()), \"pub fn source() -> &'static str { file!() }\").unwrap(); println!(\"cargo:rerun-if-changed=build.rs\"); }\n",
    )
    .unwrap();
    fs::write(ext.join("src/lib.rs"), "include!(concat!(env!(\"OUT_DIR\"), \"/gen.rs\"));\n").unwrap();

    let make_app = |name: &str| {
        let root = sandbox.0.join(name);
        fs::create_dir_all(root.join("src")).unwrap();
        fs::write(
            root.join("Cargo.toml"),
            format!(
                "[package]\nname = \"app\"\nversion = \"0.1.0\"\nedition = \"2021\"\n[dependencies]\next_gen = {{ path = {:?} }}\n[workspace]\n",
                ext.to_str().unwrap()
            ),
        )
        .unwrap();
        fs::write(root.join("src/main.rs"), "fn main() { println!(\"{}\", ext_gen::source()); }\n").unwrap();
        root
    };
    let a = make_app("plain");
    let b = make_app("with space/app");

    let (hits_a, misses_a) = sandbox.build(&a, &["build", "--release"], &[]);
    assert_eq!(hits_a, set(&[]));
    assert!(misses_a.iter().any(|(n, why)| n == "ext_gen" && why == "stored"), "{misses_a:?}");

    let (hits_b, misses_b) = sandbox.build(&b, &["build", "--release"], &[]);
    assert!(hits_b.contains("ext_gen"), "{hits_b:?} {misses_b:?}");
    assert_eq!(sandbox.build(&b, &["build", "--release"], &[]), (set(&[]), vec![]));
    assert_eq!(norm_slashes(&run(&b.join("target/release/app"))), "/forge-out-dir/ext_gen/gen.rs");
}

#[test]
fn the_option_takes_effect_in_a_target_directory_that_exists() {
    let sandbox = Sandbox::new("toggle");
    let root = sandbox.checkout("ws");
    name_generated_source(&root);
    // Both packages are primary: the option decides how their paths are written.
    let args = ["build", "--release", "-p", "tool", "-p", "generated"];
    let off = [("FORGE_RELOCATE_WORKSPACE", "0")];
    let tool = root.join("target/release/tool");
    let shared = "/forge-out-dir/generated/gen.rs part one";
    for round in 0..2 {
        let (hits, misses) = sandbox.build(&root, &args, &[]);
        assert!(hits.contains("generated") == (round > 0) && names(&misses).contains("generated") == (round == 0), "{hits:?} {misses:?}");
        assert_eq!(norm_slashes(&run(&tool)), shared);
        assert_eq!(sandbox.build(&root, &args, &[]), (set(&[]), vec![]));

        let (hits, misses) = sandbox.build(&root, &args, &off);
        assert!(names(&misses).contains("generated"), "{hits:?} {misses:?}");
        assert!(norm_slashes(&run(&tool)).starts_with(&norm_slashes(cwd_spelling(&root).to_str().unwrap())), "{}", run(&tool));
        assert_eq!(sandbox.build(&root, &args, &off), (set(&[]), vec![]));
    }
    // Any other value is the default.
    sandbox.build(&root, &args, &[]);
    assert_eq!(sandbox.build(&root, &args, &[("FORGE_RELOCATE_WORKSPACE", "1")]), (set(&[]), vec![]));
}

#[test]
fn the_first_dev_build_keeps_the_user_s_incremental_directory() {
    let sandbox = Sandbox::new("user-incremental");
    let dir = sandbox.0.join("incremental dir");
    let dir = dir.to_str().unwrap();
    let encoded = format!("-C\x1fincremental={dir}");
    let one = sandbox.0.join("one");
    let plain = format!("-Cincremental={}", one.display());
    for (i, (env, dir)) in [(("CARGO_ENCODED_RUSTFLAGS", encoded.as_str()), Path::new(dir)), (("RUSTFLAGS", plain.as_str()), &one)].into_iter().enumerate() {
        let root = sandbox.checkout(&format!("ws-{i}"));
        let (hits, misses) = sandbox.build(&root, &["build", "-p", "base"], &[env]);
        assert_eq!((hits, misses), (set(&[]), vec![("base".into(), "incremental".into())]));
        assert!(fs::read_dir(dir).unwrap().next().is_some());
    }
}

/// A unit in the store: its manifest, crate, mark, and the blobs it names.
#[cfg(unix)]
struct StoredUnit {
    path: PathBuf,
    crate_name: String,
    final_link: bool,
    blobs: BTreeSet<String>,
}

#[cfg(unix)]
fn stored_units(store: &Path) -> Vec<StoredUnit> {
    let mut units = Vec::new();
    for shard in fs::read_dir(store.join("v2/units")).unwrap().flatten() {
        for k1 in fs::read_dir(shard.path()).unwrap().flatten() {
            for k2 in fs::read_dir(k1.path()).unwrap().flatten() {
                let text = fs::read_to_string(k2.path()).unwrap();
                let blobs = text
                    .lines()
                    .filter(|l| ["out\t", "dep\t", "stderr\t", "stdout\t"].iter().any(|kind| l.starts_with(kind)))
                    .filter_map(|l| l.split('\t').nth(1))
                    .filter(|id| id.len() == 64 && id.bytes().all(|b| b.is_ascii_hexdigit()))
                    .map(str::to_owned)
                    .collect();
                units.push(StoredUnit {
                    path: k2.path(),
                    crate_name: text.lines().find_map(|l| l.strip_prefix("crate\t")).unwrap().to_owned(),
                    final_link: text.lines().any(|l| l == "final-link"),
                    blobs,
                });
            }
        }
    }
    units.sort_by(|a, b| a.path.cmp(&b.path));
    units
}

/// Bytes of the files under `dir`, at any depth.
#[cfg(unix)]
fn bytes_under(dir: &Path) -> u64 {
    let Ok(entries) = fs::read_dir(dir) else { return 0 };
    entries.flatten().map(|e| if e.file_type().unwrap().is_dir() { bytes_under(&e.path()) } else { e.metadata().unwrap().len() }).sum()
}

/// Bytes of the whole-program objects `--max-size` counts
/// (`v2/lto/<key>/<file>` of the kinds `Store::lto_objects` names), and not
/// the hints next to them.
#[cfg(unix)]
fn lto_object_bytes(store: &Path) -> u64 {
    const KINDS: [&str; 7] = ["o", "bodies", "codegen", "early", "pruned", "library", "linked-drop"];
    let Ok(dirs) = fs::read_dir(store.join("v2/lto")) else { return 0 };
    dirs.flatten()
        .filter(|dir| dir.file_type().unwrap().is_dir())
        .flat_map(|dir| fs::read_dir(dir.path()).unwrap().flatten())
        .filter(|e| e.file_type().unwrap().is_file())
        .filter(|e| e.path().extension().is_some_and(|ext| KINDS.iter().any(|k| ext == *k)))
        .map(|e| e.metadata().unwrap().len())
        .sum()
}

/// What `--max-size` counts for these units: their manifests and the blobs
/// they name, each once.
#[cfg(unix)]
fn footprint(store: &Path, units: &[&StoredUnit]) -> u64 {
    let blobs: BTreeSet<&String> = units.iter().flat_map(|u| &u.blobs).collect();
    units.iter().map(|u| fs::metadata(&u.path).unwrap().len()).sum::<u64>()
        + blobs.iter().map(|id| fs::metadata(store.join("v2/blobs").join(&id[..2]).join(id)).unwrap().len()).sum::<u64>()
}

#[cfg(unix)]
fn set_mtime(path: &Path, seconds_ago: u64) {
    let at = std::time::SystemTime::now() - std::time::Duration::from_secs(seconds_ago);
    fs::File::options().write(true).open(path).unwrap().set_modified(at).unwrap();
}

#[test]
#[cfg(unix)]
fn max_size_evicts_programs_and_test_harnesses_before_the_libraries_checkouts_share() {
    let sandbox = Sandbox::new("gc-final-links");
    let (a, b) = (sandbox.checkout("first"), sandbox.checkout("second"));
    let store = sandbox.0.join("home/store");
    let tests = ["build", "--release", "--tests", "-p", "base"];
    sandbox.build(&a, &["build", "--release"], &[]);
    let (_, misses) = sandbox.build(&a, &tests, &[]);
    assert_eq!(misses, [("base".into(), "stored".into())]);

    // Programs and test harnesses are stored, marked, and another checkout
    // takes them from the store.
    let units = stored_units(&store);
    let marked = |final_link: bool| units.iter().filter(|u| u.final_link == final_link).map(|u| u.crate_name.clone()).collect::<BTreeSet<_>>();
    assert_eq!(marked(true), set(&["base", "locate", "tool"]));
    assert!(marked(false).is_superset(&set(&["base", "generated", "build_script_build", "reader", "place", "middle"])), "{:?}", marked(false));
    assert!(!marked(false).contains("tool") && !marked(false).contains("locate"));
    let (hits, _) = sandbox.build(&b, &["build", "--release"], &[]);
    assert!(hits.is_superset(&set(&["base", "generated", "build_script_build", "tool", "reader"])), "{hits:?}");
    assert_eq!(sandbox.build(&b, &tests, &[]), (set(&["base"]), vec![]));

    // Every final link used more recently than every library.
    let units = stored_units(&store);
    let (finals, libraries): (Vec<&StoredUnit>, Vec<&StoredUnit>) = units.iter().partition(|u| u.final_link);
    for (i, unit) in finals.iter().enumerate() {
        set_mtime(&unit.path, 60 - i as u64);
    }
    for (i, unit) in libraries.iter().enumerate() {
        set_mtime(&unit.path, 3600 + i as u64);
    }
    let objects = lto_object_bytes(&store);
    let (total, kept) = (footprint(&store, &units.iter().collect::<Vec<_>>()) + objects, footprint(&store, &libraries) + objects);
    let gc = |max: u64| {
        let out = sandbox.forge_cmd(&a, &["store", "gc", "--max-size", &max.to_string()], &[]);
        assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
        let alive = |units: &[&StoredUnit]| units.iter().filter(|u| u.path.exists()).count();
        (alive(&finals), alive(&libraries))
    };

    // One byte over: the least recently used final link goes.
    assert_eq!(gc(total - 1), (finals.len() - 1, libraries.len()));
    assert!(!finals[0].path.exists());
    // Down to the libraries: every final link goes, and no library.
    assert_eq!(gc(kept), (0, libraries.len()));
    let on_disk = ["units", "blobs", "incr"].iter().map(|dir| bytes_under(&store.join("v2").join(dir))).sum::<u64>();
    assert_eq!(on_disk + lto_object_bytes(&store), kept);

    // A fresh build takes the libraries from the store, links its programs
    // again, and stores them, marked, again.
    let fresh = sandbox.0.join("fresh-target");
    let (hits, misses) = sandbox.build(&b, &["build", "--release"], &[("CARGO_TARGET_DIR", fresh.to_str().unwrap())]);
    assert!(hits.is_superset(&set(&["base", "generated", "build_script_build", "reader", "place", "middle"])), "{hits:?} {misses:?}");
    assert_eq!(names(&misses), set(&["locate", "tool"]), "{misses:?}");
    assert!(misses.iter().any(|m| m == &("tool".into(), "stored".into())), "{misses:?}");
    assert_eq!(run(&fresh.join("release/tool")), "crates/base/src/lib.rs part one 42");
    let relinked = stored_units(&store).into_iter().filter(|u| u.final_link).map(|u| u.crate_name).collect::<BTreeSet<_>>();
    assert_eq!(relinked, set(&["locate", "tool"]));
}

/// The DWARF the backend emits (Forge's, with `FORGE_BACKEND`): the
/// compilation directory and the line tables' files, in a checkout with one
/// spelling and in one reached through a symbolic link.
#[test]
#[cfg(target_os = "macos")]
fn debug_info_names_the_workspace_not_the_checkout() {
    let sandbox = Sandbox::new("dwarf");
    let root = sandbox.checkout("ws").canonicalize().unwrap();
    // Keep the fixture in one source file: incremental CGUs can otherwise
    // put part.rs rather than lib.rs in the first archive member.
    fs::write(root.join("crates/base/src/lib.rs"), "pub mod part { pub fn part() -> &'static str { \"part one\" } }\npub fn source() -> &'static str { file!() }\n").unwrap();
    let link = root.parent().unwrap().join("link");
    std::os::unix::fs::symlink(&root, &link).unwrap();
    let dwarfdump = dwarfdump_bin();
    for (i, spelled) in [&root, &link].into_iter().enumerate() {
        // Its own store: both are compiled.
        let home = sandbox.0.join(format!("home-{i}"));
        let manifest = spelled.join("Cargo.toml");
        let args = ["build", "-p", "tool", "--manifest-path", manifest.to_str().unwrap()];
        let _ = fs::remove_dir_all(root.join("target"));
        let (_, misses) = sandbox.build(&sandbox.0, &args, &[("FORGE_HOME", home.to_str().unwrap())]);
        for (name, source) in [("base", "crates/base/src/lib.rs"), ("generated", "/forge-out-dir/generated/gen.rs")] {
            assert!(misses.iter().any(|m| m == &(name.into(), "stored".into())), "{misses:?}");
            // Apple's own `dwarfdump` refuses `.rlib` archives on macOS 15
            // and up. Extract one of the archive's object files and dump
            // that instead (every unit shares a compilation directory, so
            // either member answers the test).
            let rlib = sandbox.0.join("inspected.rlib");
            fs::copy(find_rlib(&root.join("target/debug"), name).unwrap(), &rlib).unwrap();
            let inspected = extract_first_object(&rlib);
            let dump = |section: &str| {
                let out = Command::new(&dwarfdump).arg(section).arg(&inspected).output().unwrap();
                assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
                String::from_utf8_lossy(&out.stdout).into_owned()
            };
            let (info, lines) = (dump("--debug-info"), dump("--debug-line"));
            let dirs: BTreeSet<&str> = info.lines().filter_map(|l| l.trim().strip_prefix("DW_AT_comp_dir")).collect();
            assert_eq!(dirs, BTreeSet::from(["\t(\".\")"]), "{info}");
            if std::env::var_os("FORGE_BACKEND").is_some() {
                assert!(info.contains("forge (rustc_codegen_forge)"), "not Forge's: {info}");
            }
            assert!(table_files(&lines).iter().any(|f| f == source), "{source}: {lines}");
            for path in [&root, &link] {
                let path = path.to_str().unwrap();
                assert!(!info.contains(path) && !lines.contains(path), "{path}: {info}{lines}");
            }
            assert!(!info.contains("/forge-workspace") && !lines.contains("/forge-workspace"), "{info}{lines}");
        }
    }
}

/// A proc-macro of the workspace has debug info in a dev build, and its debug
/// map (the `N_OSO` stabs) names the objects it was linked from. Named with
/// the target directory, they kept the proc-macro out of the store, and each
/// build after a clean compiled the crates that depend on it again.
#[test]
#[cfg(target_os = "macos")]
fn a_proc_macro_with_debug_info_is_stored_and_so_are_its_dependents() {
    let sandbox = Sandbox::new("debug-proc-macro");
    let stored = |names: &[&str]| names.iter().map(|n| (n.to_string(), "stored".to_string())).collect::<Vec<_>>();
    let all = ["app", "dep", "mac"];
    let a = sandbox.proc_macro_checkout("first", "");
    assert_eq!(sandbox.build(&a, &["build"], &[]), (set(&[]), stored(&all)));
    // It still has a debug map, from the workspace root.
    let dylib = fs::read(find_dylib(&a.join("target/debug"), "mac").unwrap()).unwrap();
    assert!(contains_bytes(&dylib, b"\0target/debug/"));
    for root in [&a, &a.canonicalize().unwrap()] {
        assert!(!contains_bytes(&dylib, root.to_str().unwrap().as_bytes()), "{}", root.display());
    }
    // After a clean, and in another checkout: nothing to compile.
    fs::remove_dir_all(a.join("target")).unwrap();
    assert_eq!(sandbox.build(&a, &["build"], &[]), (set(&all), vec![]));
    let b = sandbox.proc_macro_checkout("second", "");
    assert_eq!(sandbox.build(&b, &["build"], &[]), (set(&all), vec![]));
    assert_eq!(run(&b.join("target/debug/app")), "7");
    // Another directory in the workspace gives the objects other names: it
    // does not get the proc-macro that names those of `target`.
    let (hits, misses) = sandbox.build(&b, &["build"], &[("CARGO_TARGET_DIR", "target-alt")]);
    assert!(!hits.contains("mac") && misses.contains(&("mac".into(), "stored".into())), "{hits:?} {misses:?}");
    // Target directories outside of the workspace share one.
    let real = sandbox.0.canonicalize().unwrap();
    let (one, two) = (real.join("one"), real.join("two"));
    let (_, misses) = sandbox.build(&a, &["build"], &[("CARGO_TARGET_DIR", one.to_str().unwrap())]);
    assert!(misses.contains(&("mac".into(), "stored".into())), "{misses:?}");
    assert_eq!(sandbox.build(&b, &["build"], &[("CARGO_TARGET_DIR", two.to_str().unwrap())]), (set(&all), vec![]));
    assert_eq!(run(&two.join("debug/app")), "7");

    // One whose code names the target directory is still refused.
    let target = real.join("third/target");
    let c = sandbox.proc_macro_checkout("third", &format!("#[proc_macro]\npub fn at(_: proc_macro::TokenStream) -> proc_macro::TokenStream {{ {:?}.parse().unwrap() }}\n", target.to_str().unwrap()));
    for _ in 0..2 {
        let (hits, misses) = sandbox.build(&c, &["build"], &[]);
        assert!(!hits.contains("mac") && misses.contains(&("mac".into(), "output embeds the target directory".into())), "{hits:?} {misses:?}");
        fs::remove_dir_all(c.join("target")).unwrap();
    }
}

#[cfg(target_os = "macos")]
#[test]
fn macos_c_drivers_share_proc_macros_across_checkouts() {
    let libdir = Command::new("rustc").args(["--print", "target-libdir"]).output().unwrap();
    assert!(libdir.status.success());
    let libdir = PathBuf::from(String::from_utf8(libdir.stdout).unwrap().trim());
    let lld = libdir.parent().unwrap().join("bin/gcc-ld/ld64.lld");
    for (name, extra) in [("clang", format!("\x1f-Clink-arg=-fuse-ld={}", lld.display())), ("clang-21", String::new())] {
        let sandbox = Sandbox::new(name);
        let a = sandbox.proc_macro_checkout("first", "");
        let b = sandbox.proc_macro_checkout("second-checkout", "");
        let driver = sandbox.0.join(name);
        common::write_executable(&driver, "#!/bin/sh\nprintf '%s\\n' \"$@\" >> link-args\nexec /usr/bin/clang \"$@\"\n");
        let flags = format!("-Clinker={}{extra}", driver.display());
        let env = [("CARGO_ENCODED_RUSTFLAGS", flags.as_str())];
        for (profile, dir) in [("dev", "debug"), ("release", "release")] {
            let args = ["build", "--profile", profile];
            sandbox.build(&a, &args, &env);
            assert_eq!(sandbox.build(&b, &args, &env), (set(&["mac", "dep", "app"]), vec![]), "{name} {profile}");
            assert_eq!(run(&b.join("target").join(dir).join("app")), "7");
        }
        let args = fs::read_to_string(a.join("link-args")).unwrap();
        assert!(args.lines().any(|arg| arg.starts_with("-Wl,-install_name,@rpath/libmac-")), "{name}");
        assert!(args.lines().any(|arg| arg == "-Wl,-S"), "{name}");
        assert!(args.lines().any(|arg| arg == "-Wl,-oso_prefix,."), "{name}");
    }
}

#[cfg(target_os = "macos")]
#[test]
fn macos_direct_linkers_handle_build_scripts_and_proc_macros() {
    for linker in ["rust-lld", "ld"] {
        let sandbox = Sandbox::new(linker);
        let ws = sandbox.proc_macro_checkout("direct", "");
        fs::write(ws.join("app/build.rs"), "fn main() {}\n").unwrap();
        sandbox.build(&ws, &["build", "--release"], &[("RUSTFLAGS", &format!("-Clinker={linker}"))]);
        assert_eq!(run(&ws.join("target/release/app")), "7");
    }
}

#[cfg(target_os = "macos")]
#[test]
#[ignore = "requires FORGE_BACKEND, Zig, cargo-zigbuild and both Darwin targets runnable"]
fn macos_zig_drivers_link_both_architectures() {
    assert!(std::env::var_os("FORGE_BACKEND").is_some());
    for arch in ["aarch64", "x86_64"] {
        let target = format!("{arch}-apple-darwin");
        for command in ["zigbuild", "build"] {
            let sandbox = Sandbox::new(&format!("{command}-{arch}"));
            let ws = sandbox.proc_macro_checkout("zig", "");
            let wrapper = sandbox.0.join("zig-cc");
            let key = format!("CARGO_TARGET_{}_LINKER", target.to_uppercase().replace('-', "_"));
            let mut env = Vec::new();
            if command == "build" {
                common::write_executable(&wrapper, &format!("#!/bin/sh\nexec zig cc -target {arch}-macos \"$@\"\n"));
                env.push((key.as_str(), wrapper.to_str().unwrap()));
            }
            for (profile, dir) in [("dev", "debug"), ("release", "release")] {
                sandbox.build(&ws, &[command, "--target", &target, "--profile", profile], &env);
                assert_eq!(run(&ws.join("target").join(&target).join(dir).join("app")), "7");
            }
        }
    }
}

/// `llvm-dwarfdump` from the rustup `llvm-tools` component, when present.
/// Apple's `/usr/bin/dwarfdump` no longer reads `.rlib` archives on macOS
/// 15+, so prefer the rustup-shipped one that goes with the rest of the
/// Rust toolchain. Falls back to the system name on PATH.
#[cfg(target_os = "macos")]
fn dwarfdump_bin() -> PathBuf {
    let sysroot = Command::new("rustc").arg("--print").arg("sysroot").output().ok()
        .filter(|o| o.status.success())
        .and_then(|o| String::from_utf8(o.stdout).ok())
        .map(|s| PathBuf::from(s.trim().to_owned()));
    if let Some(sr) = sysroot {
        let rustlib = sr.join("lib/rustlib");
        if let Ok(entries) = fs::read_dir(&rustlib) {
            for entry in entries.flatten() {
                let candidate = entry.path().join("bin").join("llvm-dwarfdump");
                if candidate.is_file() {
                    return candidate;
                }
            }
        }
    }
    PathBuf::from("dwarfdump")
}

/// The first object file in a `.rlib` ar-archive, written next to it.
#[cfg(target_os = "macos")]
fn extract_first_object(rlib: &Path) -> PathBuf {
    let bytes = fs::read(rlib).unwrap();
    assert!(bytes.starts_with(b"!<arch>\n"), "not an archive: {}", rlib.display());
    let mut i = 8;
    while i + 60 <= bytes.len() {
        let header = &bytes[i..i + 60];
        let name = std::str::from_utf8(&header[0..16]).unwrap().trim_end();
        let size: usize = std::str::from_utf8(&header[48..58]).unwrap().trim_end().parse().unwrap();
        i += 60;
        let (data_start, data_end) = (i, i + size);
        // GNU-style short name, or BSD-style long name "#1/<len>" where
        // the real name is at the start of the data.
        if name.ends_with(".o") {
            let out = rlib.with_extension("o");
            fs::write(&out, &bytes[data_start..data_end]).unwrap();
            return out;
        }
        if let Some(rest) = name.strip_prefix("#1/") {
            let nlen: usize = rest.trim().parse().unwrap();
            let full = std::str::from_utf8(&bytes[data_start..data_start + nlen]).unwrap().trim_end_matches('\0');
            if full.ends_with(".o") {
                let out = rlib.with_extension("o");
                fs::write(&out, &bytes[data_start + nlen..data_end]).unwrap();
                return out;
            }
        }
        i = data_end + (data_end & 1);
    }
    panic!("no object file in {}", rlib.display());
}

/// The library of `name` below `dir`, in any of cargo's layouts.
#[cfg(target_os = "macos")]
fn find_rlib(dir: &Path, name: &str) -> Option<PathBuf> {
    fs::read_dir(dir).unwrap().flatten().map(|e| e.path()).find_map(|path| {
        if path.is_dir() {
            if path.file_name().and_then(|n| n.to_str()).is_some_and(|n| n.starts_with('.')) {
                return None;
            }
            return find_rlib(&path, name);
        }
        let stem = path.file_stem()?.to_str()?.split('-').next()?;
        (path.extension()? == "rlib" && stem == format!("lib{name}")).then_some(path)
    })
}

/// The hashed `.rlib` (`lib<name>-<hash>.rlib`) below `dir`, skipping
/// dot-directories (`.forge-ids`, `.fingerprint`) and uplifted `lib<name>.rlib`.
fn find_hashed_rlib(dir: &Path, name: &str) -> Option<PathBuf> {
    let prefix = format!("lib{name}-");
    fs::read_dir(dir).unwrap().flatten().map(|e| e.path()).find_map(|path| {
        if path.is_dir() {
            if path.file_name().and_then(|n| n.to_str()).is_some_and(|n| n.starts_with('.')) {
                return None;
            }
            return find_hashed_rlib(&path, name);
        }
        let stem = path.file_stem()?.to_str()?;
        (path.extension()? == "rlib" && stem.starts_with(&prefix)).then_some(path)
    })
}

#[cfg(unix)]
fn find_dylib(dir: &Path, name: &str) -> Option<PathBuf> {
    fs::read_dir(dir).unwrap().flatten().map(|e| e.path()).find_map(|path| {
        if path.is_dir() {
            return find_dylib(&path, name);
        }
        let ext = path.extension()?.to_str()?;
        if !matches!(ext, "so" | "dylib" | "dll") {
            return None;
        }
        let stem = path.file_stem()?.to_str()?.split('-').next()?;
        if stem != format!("lib{name}") {
            return None;
        }
        let sidecar = path
            .parent()?
            .join(".forge-ids")
            .join(format!("{}.manifest-reader", path.file_name()?.to_string_lossy()));
        sidecar.is_file().then_some(path)
    })
}

#[cfg(unix)]
fn set_tree_mtime(root: &Path, mtime: std::time::SystemTime) {
    for entry in fs::read_dir(root).unwrap().flatten() {
        let path = entry.path();
        if path.is_dir() {
            set_tree_mtime(&path, mtime);
        } else if let Ok(f) = fs::File::options().write(true).open(&path) {
            let _ = f.set_modified(mtime);
        }
    }
}

/// Regression test for 3rd/4th worktree freshness under hardlink restore:
/// only `.rlib`s are hardlinked (`0444`), while `.rmeta` and binaries are
/// freshly copied (`0644`/`0755`), so Cargo's first no-op rebuild in `wt3` and
/// `wt4` sees 0 stale units even when source mtimes predate the shared blob.
#[test]
#[cfg(unix)]
fn fourth_worktree_hardlink_noop_rebuild_is_fresh() {
    use std::os::unix::fs::{MetadataExt, PermissionsExt};
    use std::time::{Duration, SystemTime};

    const MINI: &[(&str, &str)] = &[
        ("Cargo.toml", "[workspace]\nmembers = [\"crates/*\"]\nresolver = \"2\"\n"),
        ("crates/mylib/Cargo.toml", "[package]\nname = \"mylib\"\nversion = \"0.1.0\"\nedition = \"2021\"\n"),
        ("crates/mylib/src/lib.rs", "pub fn answer() -> u32 { 42 }\n"),
        ("crates/app/Cargo.toml", "[package]\nname = \"app\"\nversion = \"0.1.0\"\nedition = \"2021\"\n[dependencies]\nmylib = { path = \"../mylib\" }\n"),
        ("crates/app/src/main.rs", "fn main() { println!(\"{}\", mylib::answer()); }\n"),
    ];

    let sandbox = Sandbox::new("wt4-hardlink-fresh");
    let old = SystemTime::now() - Duration::from_secs(30);
    let make_wt = |name: &str| {
        let root = sandbox.0.join(name);
        for (file, text) in MINI {
            let path = root.join(file);
            fs::create_dir_all(path.parent().unwrap()).unwrap();
            fs::write(path, text).unwrap();
        }
        set_tree_mtime(&root, old);
        root
    };
    let wt1 = make_wt("wt1");
    let wt2 = make_wt("wt2");
    let wt3 = make_wt("wt3");
    let wt4 = make_wt("wt4");

    let env = [("FORGE_STORE_LINK_MODE", "hardlink")];
    let (hits1, misses1) = sandbox.build(&wt1, &["build"], &env);
    assert!(hits1.is_empty());
    assert!(names(&misses1).is_superset(&set(&["mylib", "app"])), "{misses1:?}");

    std::thread::sleep(Duration::from_millis(50));
    let (hits2, misses2) = sandbox.build(&wt2, &["build"], &env);
    assert!(hits2.is_superset(&set(&["mylib", "app"])), "{hits2:?} {misses2:?}");
    assert!(misses2.is_empty(), "{misses2:?}");
    let rlib2 = find_hashed_rlib(&wt2.join("target/debug"), "mylib").unwrap();
    let rlib2_md = fs::symlink_metadata(&rlib2).unwrap();
    assert_eq!(rlib2_md.permissions().mode() & 0o777, 0o444);
    assert!(rlib2_md.nlink() >= 2, "wt2 rlib should be hardlinked");
    let bin2_md = fs::symlink_metadata(wt2.join("target/debug/app")).unwrap();
    assert_eq!(bin2_md.permissions().mode() & 0o777, 0o755, "binaries must be writable 0755, never hardlinked read-only");
    let mut seen_bin_inos = BTreeSet::from([bin2_md.ino()]);

    // Advance wall clock past wt2 so wt3/wt4 `.rmeta` and binaries are strictly
    // newer than the shared `.rlib` blob's mtime.
    std::thread::sleep(Duration::from_millis(1100));

    for (idx, wt) in [(3u64, &wt3), (4u64, &wt4)] {
        let (hits, misses) = sandbox.build(wt, &["build"], &env);
        assert!(hits.is_superset(&set(&["mylib", "app"])), "wt{idx}: {hits:?} {misses:?}");
        assert!(misses.is_empty(), "wt{idx}: {misses:?}");

        let rlib = find_hashed_rlib(&wt.join("target/debug"), "mylib").unwrap();
        let rlib_md = fs::symlink_metadata(&rlib).unwrap();
        assert_eq!(rlib_md.ino(), rlib2_md.ino(), "wt{idx} rlib should share inode with wt2");
        assert!(rlib_md.nlink() >= idx, "wt{idx} nlink={}", rlib_md.nlink());
        assert_eq!(rlib_md.permissions().mode() & 0o777, 0o444);

        let bin = wt.join("target/debug/app");
        let bin_md = fs::symlink_metadata(&bin).unwrap();
        assert!(seen_bin_inos.insert(bin_md.ino()), "wt{idx} binary must have its own inode, never shared via store hardlink");
        assert_eq!(bin_md.permissions().mode() & 0o777, 0o755);

        // First no-op rebuild must be 100% fresh (0 units compiled or restored).
        assert_eq!(sandbox.build(wt, &["build"], &env), (set(&[]), vec![]), "wt{idx} triggered spurious rebuild");
        assert_eq!(run(&bin), "42");
    }
}

/// A `crate-type = ["dylib"]` crate that re-exports a manifest-reading
/// proc-macro has no `CARGO_MANIFEST_` bytes of its own, yet Forge must mark
/// its `.manifest-reader` sidecar as `1` so downstream crates stay
/// checkout-scoped and reflect `Cargo.toml` changes.
#[test]
#[cfg(unix)]
fn rust_dylib_reexporting_manifest_reader_is_tracked_and_invalidates() {
    const WORKSPACE: &[(&str, &str)] = &[
        ("Cargo.toml", "[workspace]\nmembers = [\"crates/*\"]\nresolver = \"2\"\n"),
        ("crates/reader/Cargo.toml", "[package]\nname = \"reader\"\nversion = \"0.1.0\"\nedition = \"2021\"\n[lib]\nproc-macro = true\n"),
        (
            "crates/reader/src/lib.rs",
            "#[proc_macro]\npub fn manifest_ver(_: proc_macro::TokenStream) -> proc_macro::TokenStream {\n    let dir = std::env::var(\"CARGO_MANIFEST_DIR\").unwrap();\n    let text = std::fs::read_to_string(format!(\"{dir}/Cargo.toml\")).unwrap();\n    let line = text.lines().find(|l| l.starts_with(\"version\")).unwrap_or(\"unknown\").trim();\n    format!(\"{line:?}\").parse().unwrap()\n}\n",
        ),
        (
            "crates/reexport_dylib/Cargo.toml",
            "[package]\nname = \"reexport_dylib\"\nversion = \"0.1.0\"\nedition = \"2021\"\n[lib]\ncrate-type = [\"dylib\"]\n[dependencies]\nreader = { path = \"../reader\" }\n",
        ),
        ("crates/reexport_dylib/src/lib.rs", "pub use reader::manifest_ver;\n"),
        (
            "crates/consumer/Cargo.toml",
            "[package]\nname = \"consumer\"\nversion = \"0.1.0\"\nedition = \"2021\"\n[dependencies]\nreexport_dylib = { path = \"../reexport_dylib\" }\n",
        ),
        ("crates/consumer/src/lib.rs", "pub fn ver() -> &'static str { reexport_dylib::manifest_ver!() }\n"),
        (
            "crates/app/Cargo.toml",
            "[package]\nname = \"app\"\nversion = \"0.1.0\"\nedition = \"2021\"\n[dependencies]\nconsumer = { path = \"../consumer\" }\n",
        ),
        ("crates/app/src/main.rs", "fn main() { println!(\"{}\", consumer::ver()); }\n"),
    ];

    let sandbox = Sandbox::new("dylib-reexport-mr");
    let make_co = |name: &str, consumer_ver: &str| {
        let root = sandbox.0.join(name);
        for (file, text) in WORKSPACE {
            let path = root.join(file);
            fs::create_dir_all(path.parent().unwrap()).unwrap();
            let content = if *file == "crates/consumer/Cargo.toml" {
                text.replace("0.1.0", consumer_ver)
            } else {
                (*text).to_string()
            };
            fs::write(path, content).unwrap();
        }
        root
    };
    let a = make_co("co-a", "0.1.0");
    let b = make_co("co-b", "0.2.0");

    let env = [("RUSTFLAGS", "-C prefer-dynamic")];
    let run_app = |cwd: &Path| {
        let out = sandbox.forge(cwd, &["run", "--release", "-p", "app"], &env);
        assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
        String::from_utf8(out.stdout).unwrap().trim().to_string()
    };

    let (hits_a, misses_a) = sandbox.build(&a, &["build", "--release"], &env);
    assert!(hits_a.is_empty());
    let fate_a = |name: &str| misses_a.iter().find(|(n, _)| n == name).unwrap_or_else(|| panic!("{name}: {misses_a:?}")).1.as_str();
    assert_eq!(fate_a("reader"), "stored");
    assert_eq!(fate_a("consumer"), "stored for this checkout only");

    // Verify `reexport_dylib`'s own `.manifest-reader` sidecar recorded `2\t1\t...`.
    let dylib_a = find_dylib(&a.join("target/release"), "reexport_dylib").unwrap();
    let sidecar = dylib_a
        .parent()
        .unwrap()
        .join(".forge-ids")
        .join(format!("{}.manifest-reader", dylib_a.file_name().unwrap().to_string_lossy()));
    let sidecar_text = fs::read_to_string(&sidecar).unwrap();
    assert!(sidecar_text.starts_with("2\t1\t"), "expected 2\\t1 sidecar for reexport_dylib, got {sidecar_text:?}");
    assert_eq!(run_app(&a), "version = \"0.1.0\"");

    // Second checkout B has a different `Cargo.toml` version: `consumer` must
    // NOT reuse checkout A's cached `.rlib`.
    let (_hits_b, misses_b) = sandbox.build(&b, &["build", "--release"], &env);
    assert!(names(&misses_b).contains("consumer"), "consumer must not be shared across checkouts: {misses_b:?}");
    assert_eq!(run_app(&b), "version = \"0.2.0\"");

    // Editing `Cargo.toml` in checkout B invalidates `consumer` and outputs the new version.
    let b_manifest = b.join("crates/consumer/Cargo.toml");
    let updated = fs::read_to_string(&b_manifest).unwrap().replace("0.2.0", "0.3.0");
    fs::write(&b_manifest, updated).unwrap();
    assert_eq!(run_app(&b), "version = \"0.3.0\"");
}

fn finalized_sessions_under(incr_root: &Path) -> Vec<(String, String, PathBuf)> {
    let mut found = Vec::new();
    let Ok(crates) = fs::read_dir(incr_root) else {
        return found;
    };
    for crate_entry in crates.flatten() {
        if !crate_entry.file_type().is_ok_and(|t| t.is_dir()) {
            continue;
        }
        let crate_dir = crate_entry.file_name().to_string_lossy().into_owned();
        if crate_dir.starts_with('.') {
            continue;
        }
        if let Ok(sessions) = fs::read_dir(crate_entry.path()) {
            for s in sessions.flatten() {
                let name = s.file_name().to_string_lossy().into_owned();
                if s.file_type().is_ok_and(|t| t.is_dir())
                    && name.starts_with("s-")
                    && !name.ends_with(".lock")
                    && !name.ends_with("-working")
                {
                    found.push((crate_dir.clone(), name, s.path()));
                }
            }
        }
    }
    found.sort();
    found
}

fn collect_store_records(store_root: &Path, kind: &str) -> Vec<String> {
    let mut out = Vec::new();
    let dir = store_root.join("v2").join(kind);
    let Ok(shards) = fs::read_dir(dir) else {
        return out;
    };
    for shard in shards.flatten() {
        let Ok(k1s) = fs::read_dir(shard.path()) else { continue };
        for k1 in k1s.flatten() {
            let Ok(k2s) = fs::read_dir(k1.path()) else { continue };
            for k2 in k2s.flatten() {
                if let Ok(text) = fs::read_to_string(k2.path()) {
                    out.push(text);
                }
            }
        }
    }
    out
}

#[cfg(unix)]
fn collect_store_manifests(store_root: &Path) -> Vec<String> {
    collect_store_records(store_root, "units")
}

fn collect_store_incr_records(store_root: &Path) -> Vec<String> {
    collect_store_records(store_root, "incr")
}

fn collect_store_incr_packs(store_root: &Path) -> Vec<PathBuf> {
    let mut out = Vec::new();
    let packs = store_root.join("v2/incr-packs");
    let Ok(shards) = fs::read_dir(packs) else {
        return out;
    };
    for shard in shards.flatten() {
        if let Ok(entries) = fs::read_dir(shard.path()) {
            for entry in entries.flatten() {
                if entry.file_type().is_ok_and(|t| t.is_file()) {
                    out.push(entry.path());
                }
            }
        }
    }
    out.sort();
    out
}

fn pending_ptrs_under(incr_root: &Path) -> Vec<String> {
    let mut out = Vec::new();
    let Ok(rd) = fs::read_dir(incr_root.join(".forge-pending")) else {
        return out;
    };
    for entry in rd.flatten() {
        if entry.file_type().is_ok_and(|t| t.is_file()) {
            let name = entry.file_name().to_string_lossy().into_owned();
            if name.ends_with(".ptr") {
                out.push(name);
            }
        }
    }
    out.sort();
    out
}

#[cfg(unix)]
fn count_store_blobs(store_root: &Path) -> usize {
    let mut count = 0;
    let blobs = store_root.join("v2/blobs");
    let Ok(shards) = fs::read_dir(blobs) else {
        return 0;
    };
    for shard in shards.flatten() {
        if let Ok(entries) = fs::read_dir(shard.path()) {
            count += entries.flatten().filter(|e| e.file_type().is_ok_and(|t| t.is_file())).count();
        }
    }
    count
}

fn contains_bytes(hay: &[u8], needle: &[u8]) -> bool {
    !needle.is_empty() && hay.windows(needle.len()).any(|w| w == needle)
}

const MULTI_MOD_WORKSPACE: &[(&str, &str)] = &[
    ("Cargo.toml", "[workspace]\nmembers = [\"crates/*\"]\nresolver = \"2\"\n"),
    ("crates/big/Cargo.toml", "[package]\nname = \"big\"\nversion = \"0.1.0\"\nedition = \"2021\"\n"),
    ("crates/big/src/lib.rs", "pub mod a;\npub mod b;\npub fn origin() -> &'static str { file!() }\n"),
    ("crates/big/src/a.rs", "#[inline(never)] pub fn fa(x: u32) -> u32 { x + 1 }\n"),
    ("crates/big/src/b.rs", "#[inline(never)] pub fn fb(x: u32) -> u32 { x * 3 + 7 }\n"),
    ("crates/app/Cargo.toml", "[package]\nname = \"app\"\nversion = \"0.1.0\"\nedition = \"2021\"\n[dependencies]\nbig = { path = \"../big\" }\n"),
    ("crates/app/src/main.rs", "fn main() { println!(\"{} {} {}\", big::origin(), big::a::fa(10), big::b::fb(10)); }\n"),
];

fn write_multi_mod(root: &Path) {
    for (file, text) in MULTI_MOD_WORKSPACE {
        let path = root.join(file);
        fs::create_dir_all(path.parent().unwrap()).unwrap();
        fs::write(path, text).unwrap();
    }
}

#[cfg(unix)]
fn run_portable_incremental_e2e(label: &str, forge_cargo: Option<&str>, check_rustc_log_cgu_reuse: bool) {
    let sandbox = Sandbox::new(&format!("portable-incr-{label}"));
    let wt1 = sandbox.0.join("wt1");
    let wt2 = sandbox.0.join("wt2");
    write_multi_mod(&wt1);
    write_multi_mod(&wt2);

    let mut base_env: Vec<(&str, &str)> = vec![("FORGE_STORE_INCREMENTAL", "1")];
    if let Some(cargo) = forge_cargo {
        base_env.push(("FORGE_CARGO", cargo));
    }

    // 1. Cold dev build in wt1 populates `v2/units/` + separate `v2/incr/` records
    //    AND installs finalized sessions into wt1/target/debug/incremental/.
    let (hits1, misses1) = sandbox.build(&wt1, &["build"], &base_env);
    assert!(hits1.is_empty(), "{label}: {hits1:?}");
    for name in ["big", "app"] {
        assert!(misses1.iter().any(|m| m == &(name.into(), "stored".into())), "{label}: {name}: {misses1:?}");
    }
    let wt1_sessions = finalized_sessions_under(&wt1.join("target/debug/incremental"));
    assert!(
        wt1_sessions.iter().any(|(c, _, _)| c.starts_with("big-")),
        "{label}: expected warmed incremental session in wt1, got {wt1_sessions:?}"
    );
    let store_root = sandbox.0.join("home/store");
    let manifests = collect_store_manifests(&store_root);
    assert!(
        manifests.iter().all(|t| !t.contains("incr-dir\t") && !t.contains("incr\t")),
        "{label}: v2/units/ manifests must remain free of incremental lines"
    );
    let incr_records = collect_store_incr_records(&store_root);
    let mut incr_packs = Vec::new();
    for text in &incr_records {
        assert!(
            text.starts_with("forge-incr\t2\n"),
            "{label}: expected forge-incr v2 record, got:\n{text}"
        );
        for line in text.lines() {
            if let Some(rest) = line.strip_prefix("pack\t") {
                let parts: Vec<&str> = rest.split('\t').collect();
                assert_eq!(parts.len(), 4, "{label}: malformed pack line: {line}");
                let sha = parts[0].to_string();
                let compressed: u64 = parts[1].parse().unwrap();
                let raw: u64 = parts[2].parse().unwrap();
                let count: u32 = parts[3].parse().unwrap();
                assert!(compressed > 0 && raw > 0 && count > 0, "{label}: {line}");
                assert!(
                    compressed < raw,
                    "{label}: expected solid zstd pack to compress session ({compressed} vs {raw})"
                );
                incr_packs.push(sha);
            }
        }
    }
    assert!(!incr_packs.is_empty(), "{label}: expected solid-zstd packs in v2/incr/");
    let pack_files = collect_store_incr_packs(&store_root);
    assert!(!pack_files.is_empty(), "{label}: expected .zst files in v2/incr-packs/");

    // 2. Verify ZERO wt1 checkout path leaks inside any stored solid-zstd pack
    //    and that packs live in `v2/incr-packs/` (not `v2/blobs/`).
    let wt1_spelled = wt1.to_str().unwrap().as_bytes();
    let wt1_real_buf = wt1.canonicalize().unwrap();
    let wt1_real = wt1_real_buf.to_str().unwrap().as_bytes();
    for sha in &incr_packs {
        let pack_path = store_root.join("v2/incr-packs").join(&sha[..2]).join(format!("{sha}.zst"));
        assert!(pack_path.is_file(), "{label}: missing pack {}", pack_path.display());
        assert!(
            !store_root.join("v2/blobs").join(&sha[..2]).join(sha).exists(),
            "{label}: incremental pack must stay isolated from v2/blobs/"
        );
        let compressed = fs::read(&pack_path).unwrap();
        let data = zstd::stream::decode_all(compressed.as_slice()).unwrap();
        assert!(data.starts_with(b"FINCR002"), "{label}: bad pack magic in {sha}");
        assert!(!contains_bytes(&data, wt1_spelled), "{label}: wt1 path leaked into incremental pack {sha}");
        assert!(!contains_bytes(&data, wt1_real), "{label}: canonical wt1 path leaked into incremental pack {sha}");
    }

    // 3. Cold dev build in wt2 hits store and uses LAZY restore:
    //    writes ONLY tiny `.forge-pending/*.ptr` pointers and copies ZERO
    //    incremental blobs during `wt2-checkout`.
    let (hits2, misses2) = sandbox.build(&wt2, &["build"], &base_env);
    assert!(hits2.is_superset(&set(&["big", "app"])), "{label}: {hits2:?} {misses2:?}");
    assert!(misses2.is_empty(), "{label}: {misses2:?}");
    assert_eq!(run(&wt2.join("target/debug/app")), "crates/big/src/lib.rs 11 37");

    let wt2_incr = wt2.join("target/debug/incremental");
    assert!(
        finalized_sessions_under(&wt2_incr).is_empty(),
        "{label}: wt2-checkout must be lazy and NOT eagerly materialize incremental sessions"
    );
    let wt2_ptrs = pending_ptrs_under(&wt2_incr);
    assert!(
        wt2_ptrs.iter().any(|p| p.starts_with("big")),
        "{label}: expected lazy pending pointer for `big` in wt2, got {wt2_ptrs:?}"
    );
    let (big_crate_dir, wt1_big_session, _) = wt1_sessions
        .iter()
        .find(|(c, _, _)| c.starts_with("big-"))
        .cloned()
        .unwrap();

    // 4. Edit ONLY crates/big/src/a.rs in wt2 and rebuild: must lazily materialize
    //    `big`'s cached session right before invoking rustc and reuse unchanged CGUs!
    fs::write(
        wt2.join("crates/big/src/a.rs"),
        "#[inline(never)] pub fn fa(x: u32) -> u32 { x + 99 }\n",
    )
    .unwrap();
    let mut edit_env = base_env.clone();
    if check_rustc_log_cgu_reuse {
        edit_env.push(("RUSTC_LOG", "rustc_codegen_ssa::base=info"));
    }
    let out = sandbox.forge(&wt2, &["build"], &edit_env);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(out.status.success(), "{label}: {stderr}");
    assert!(
        !stderr.contains("could not create session directory lock file"),
        "{label}: rustc could not lock restored session:\n{stderr}"
    );
    assert!(
        !stderr.contains("completely ignoring cache"),
        "{label}: rustc discarded restored incremental cache:\n{stderr}"
    );
    if check_rustc_log_cgu_reuse {
        assert!(
            stderr.contains("codegen_instance(fa)"),
            "{label}: expected edited fa to be codegen'd:\n{stderr}"
        );
        assert!(
            !stderr.contains("codegen_instance(fb)"),
            "{label}: expected unchanged fb CGU to be REUSED from lazily materialized incremental session:\n{stderr}"
        );
    }
    let wt2_ptrs_after = pending_ptrs_under(&wt2_incr);
    assert!(
        !wt2_ptrs_after.iter().any(|p| p.starts_with("big")),
        "{label}: big's pending pointer must be consumed on first warm edit: {wt2_ptrs_after:?}"
    );
    let wt2_after = finalized_sessions_under(&wt2_incr);
    let (_, big_new_session, _) = wt2_after
        .iter()
        .find(|(c, _, _)| c == &big_crate_dir)
        .cloned()
        .unwrap_or_else(|| panic!("{label}: missing updated big session after edit: {wt2_after:?}"));
    assert_ne!(wt1_big_session, big_new_session, "{label}: expected materialized session to be replaced after incremental edit");
    assert_eq!(run(&wt2.join("target/debug/app")), "crates/big/src/lib.rs 109 37");

    // 5. Verify ZERO wt1 checkout path leaks into edited wt2 rlib or binary!
    let big_rlib = find_hashed_rlib(&wt2.join("target/debug"), "big").unwrap();
    for artifact in [big_rlib, wt2.join("target/debug/app")] {
        let data = fs::read(&artifact).unwrap();
        assert!(!contains_bytes(&data, wt1_spelled), "{label}: wt1 path leaked into {}", artifact.display());
        assert!(!contains_bytes(&data, wt1_real), "{label}: canonical wt1 path leaked into {}", artifact.display());
    }

    // 6. `forge store verify` passes and `forge store gc --max-size 0` leaves 0 orphan blobs or v2/incr records.
    let verify = sandbox.forge_cmd(&wt2, &["store", "verify"], &base_env);
    assert!(
        verify.status.success(),
        "{label}: verify failed: {}{}",
        String::from_utf8_lossy(&verify.stdout),
        String::from_utf8_lossy(&verify.stderr)
    );
    let gc = sandbox.forge_cmd(&wt2, &["store", "gc", "--max-size", "0"], &base_env);
    assert!(
        gc.status.success(),
        "{label}: gc failed: {}{}",
        String::from_utf8_lossy(&gc.stdout),
        String::from_utf8_lossy(&gc.stderr)
    );
    assert_eq!(count_store_blobs(&store_root), 0, "{label}: expected 0 orphan blobs after gc --max-size 0");
    assert!(collect_store_manifests(&store_root).is_empty(), "{label}: expected 0 manifests after gc --max-size 0");
    assert!(collect_store_incr_records(&store_root).is_empty(), "{label}: expected 0 v2/incr records after gc --max-size 0");
    assert!(collect_store_incr_packs(&store_root).is_empty(), "{label}: expected 0 v2/incr-packs files after gc --max-size 0");
}

#[test]
#[cfg(unix)]
fn automatic_chunks_repair_and_restore_across_checkouts() {
    use std::collections::BTreeMap;
    use std::os::unix::fs::PermissionsExt;
    if !portable_sessions_available() || std::env::var_os("FORGE_BACKEND").is_some() {
        return;
    }
    let sandbox = Sandbox::new("repair-incremental");
    let store = sandbox.0.join("home/store");
    let edit = |root: &Path, revision: u8| {
        fs::write(
            root.join("crates/big/src/a.rs"),
            format!("#[inline(never)] pub fn fa(x: u32) -> u32 {{ x + {revision} }}\n"),
        )
        .unwrap();
    };
    // Keep one large object stable across revisions. Its blocks are all
    // different, so only blocks already in the store favor sharing.
    let mut state = 0x9e37_79b9_7f4a_7c15_u64;
    let data: Vec<u8> = std::iter::repeat_with(|| {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state.to_le_bytes()
    })
    .take(1 << 20)
    .flatten()
    .collect();
    let checkout = |name: &str, revision| {
        let root = sandbox.0.join(name);
        write_multi_mod(&root);
        fs::write(root.join("crates/big/src/data.bin"), &data).unwrap();
        fs::write(
            root.join("crates/big/src/b.rs"),
            "#[used]\npub static DATA: [u8; 8 << 20] = *include_bytes!(\"data.bin\");\n",
        )
        .unwrap();
        edit(&root, revision);
        root
    };
    let build = |root: &Path| {
        let out = sandbox.forge(root, &["build", "-p", "big"], &[]);
        let log = String::from_utf8_lossy(&out.stderr).into_owned();
        assert!(out.status.success(), "{log}");
        assert!(!log.contains("completely ignoring cache"), "{log}");
        log
    };
    let block_ids = |record: &str| -> BTreeSet<String> {
        record
            .lines()
            .filter_map(|line| line.strip_prefix("chunk\t"))
            .map(str::to_owned)
            .collect()
    };
    let block_path = |id: &str| {
        store
            .join("v2/incr-packs")
            .join(&id[..2])
            .join(format!("{id}.chunk"))
    };
    // The block where the data ends and other content begins can differ
    // between builds. So a revision need not have every block of the earlier
    // ones. Follow each revision's own list.
    let mut revisions: Vec<BTreeSet<String>> = Vec::new();
    // Damaged blocks and their original frames.
    let mut damaged = BTreeMap::new();
    for revision in 1..=3 {
        let root = checkout(&format!("cold-{revision}"), revision);
        let log = build(&root);
        assert_eq!(pack_fates(&log), [("big".into(), "stored".into())], "{log}");
        let records = collect_store_incr_records(&store);
        assert_eq!(records.len(), usize::from(revision), "{log}");
        assert!(
            records.iter().all(|r| r.starts_with("forge-incr\t3\n")),
            "{log}"
        );
        let added = records
            .iter()
            .map(|r| block_ids(r))
            .find(|ids| !revisions.contains(ids))
            .unwrap();
        revisions.push(added);
        if revision == 2 {
            // Only copies of the data have blocks this large once compressed.
            for id in revisions[0].intersection(&revisions[1]) {
                let frame = fs::read(block_path(id)).unwrap();
                if frame.len() > 1 << 20 {
                    fs::write(block_path(id), []).unwrap();
                    damaged.insert(id.clone(), frame);
                }
            }
            assert!(damaged.len() >= 6, "{:?}", damaged.keys());
        }
    }
    // The third revision repaired exactly the damaged blocks it contains.
    let mut repaired = Vec::new();
    for (id, frame) in &damaged {
        let block = block_path(id);
        let now = fs::read(&block).unwrap();
        if revisions[2].contains(id) {
            assert!(now == *frame, "{id} is not repaired");
            repaired.push(block);
        } else {
            assert!(now.is_empty(), "{id} changed");
            // Nothing could repair it. The first revision still needs it.
            fs::write(&block, frame).unwrap();
        }
    }
    assert!(repaired.len() >= 6, "{repaired:?}");

    // Both the original record and a later revision must still warm a
    // different checkout on the first edit, without running store verify.
    for revision in [1, 3] {
        let root = checkout(&format!("hit-{revision}"), revision);
        let log = build(&root);
        assert!(log.contains("forge:   hit big "), "{log}");
        let incr = root.join("target/debug/incremental");
        assert_eq!(pending_ptrs_under(&incr).len(), 1, "{log}");
        edit(&root, revision + 10);
        let log = build(&root);
        assert_eq!(
            pack_fates(&log),
            [("big".into(), "restored".into())],
            "{log}"
        );
        assert!(pending_ptrs_under(&incr).is_empty());
        assert_eq!(finalized_sessions_under(&incr).len(), 1);
    }

    // A block nobody may read stays as it is. New revisions use solid packs
    // and still warm another checkout. Take a block with nothing but the
    // data, since one at its edge can be absent from a later revision.
    let blocked = repaired
        .iter()
        .find(|block| {
            let raw = zstd::stream::decode_all(fs::read(block).unwrap().as_slice()).unwrap();
            data.windows(16)
                .position(|w| w == &raw[..16])
                .is_some_and(|at| data[at..].starts_with(&raw))
        })
        .unwrap();
    fs::set_permissions(blocked, fs::Permissions::from_mode(0o000)).unwrap();
    if fs::read(blocked).is_ok() {
        return; // root
    }
    let known = collect_store_incr_records(&store).len();
    for revision in [21, 22] {
        let log = build(&checkout(&format!("cold-{revision}"), revision));
        assert_eq!(pack_fates(&log), [("big".into(), "stored".into())], "{log}");
    }
    let records = collect_store_incr_records(&store);
    assert_eq!(records.len(), known + 2);
    assert_eq!(
        records
            .iter()
            .filter(|r| r.starts_with("forge-incr\t2\n"))
            .count(),
        2
    );
    assert_eq!(blocked.metadata().unwrap().permissions().mode() & 0o777, 0);
    let root = checkout("hit-22", 22);
    build(&root);
    edit(&root, 32);
    let log = build(&root);
    assert_eq!(
        pack_fates(&log),
        [("big".into(), "restored".into())],
        "{log}"
    );
}

#[test]
#[cfg(unix)]
fn portable_incremental_warm_first_edit_across_worktrees() {
    let default_rustc_vv = Command::new("rustc").arg("-vV").output().ok().map(|o| String::from_utf8_lossy(&o.stdout).into_owned()).unwrap_or_default();
    let is_nightly = default_rustc_vv.contains("nightly") || default_rustc_vv.contains("dev");
    let use_llvm_only = std::env::var_os("FORGE_BACKEND").is_none();
    if is_nightly || !use_llvm_only {
        run_portable_incremental_e2e("default", None, is_nightly && use_llvm_only);
    }
}

/// A `--no-llvm-fallback` build whose units the wrapper refuses (RUSTFLAGS
/// select another backend) leaves a seeded target directory as it was: its
/// `.forge-seeded` marker stays, and nothing is restored from the store, so
/// no lazy `.forge-pending` incremental pointer is staged. The same build
/// without the option stages one there.
#[test]
#[cfg(unix)]
fn no_llvm_fallback_refused_build_stages_no_pending_incremental() {
    let rustc_vv = Command::new("rustc").arg("-vV").output().ok().map(|o| String::from_utf8_lossy(&o.stdout).into_owned()).unwrap_or_default();
    // `-Zcodegen-backend` and the portable sessions' `-Zremap-cwd-prefix`.
    if !(rustc_vv.contains("nightly") || rustc_vv.contains("dev")) {
        return;
    }
    let sandbox = Sandbox::new("strict-pending");
    let (wt1, wt2) = (sandbox.0.join("wt1"), sandbox.0.join("wt2"));
    write_multi_mod(&wt1);
    write_multi_mod(&wt2);
    // A plugin rustc never loads: the flags of every unit select LLVM.
    let plugin = sandbox.0.join("backend/plugin");
    fs::create_dir_all(plugin.parent().unwrap()).unwrap();
    fs::write(&plugin, "never loaded").unwrap();
    let cargo = std::env::var("CARGO").unwrap_or_else(|_| env!("CARGO").into());
    let env = [
        ("FORGE_BACKEND", plugin.to_str().unwrap()),
        ("FORGE_ALLOW_UNTRUSTED_BACKEND", "1"),
        ("FORGE_CARGO", cargo.as_str()),
        ("FORGE_STORE_INCREMENTAL", "1"),
        ("RUSTFLAGS", "-Zcodegen-backend=llvm"),
        ("FORGE_VERBOSE", "1"),
        ("FORGE_NATIVE_CACHE", "0"),
        ("CARGO_NET_OFFLINE", "true"),
    ];
    let build = |cwd: &Path, strict: bool| {
        let args: &[&str] = if strict { &["build", "--no-llvm-fallback"] } else { &["build"] };
        let out = sandbox.forge_cmd(cwd, args, &env);
        (out.status.code(), String::from_utf8_lossy(&out.stderr).into_owned())
    };

    // wt1 fills the store, with the portable incremental sessions.
    let (code, log) = build(&wt1, false);
    assert_eq!(code, Some(0), "{log}");
    assert!(!collect_store_incr_records(&sandbox.0.join("home/store")).is_empty(), "{log}");

    // wt2, seeded (`forge worktree seed`) and so cold.
    let profile = wt2.join("target/debug");
    fs::create_dir_all(&profile).unwrap();
    fs::write(profile.join(".forge-seeded"), "").unwrap();
    let (code, log) = build(&wt2, true);
    assert_eq!(code, Some(101), "{log}");
    let error = "forge: error: `big` would be compiled with the codegen backend its flags select (-Zcodegen-backend=llvm), \
                 and --no-llvm-fallback forbids that";
    assert!(log.contains(error) && !log.contains("forge:   hit "), "{log}");
    assert!(profile.join(".forge-seeded").is_file());
    assert!(pending_ptrs_under(&profile.join("incremental")).is_empty(), "{log}");

    // Without the option: a store hit that stages the pointer, and the marker goes.
    let (code, log) = build(&wt2, false);
    assert_eq!(code, Some(0), "{log}");
    assert!(log.contains("forge:   hit big "), "{log}");
    let pointers = pending_ptrs_under(&profile.join("incremental"));
    assert!(pointers.iter().any(|p| p.starts_with("big")), "{pointers:?}\n{log}");
    assert!(!profile.join(".forge-seeded").exists());
}

#[test]
#[cfg(unix)]
fn stable_llvm_with_store_incremental_never_enables_rustc_bootstrap() {
    let stable_cargo = Command::new("rustup")
        .args(["which", "--toolchain", "1.100.1", "cargo"])
        .output()
        .ok()
        .filter(|o| o.status.success())
        .and_then(|o| String::from_utf8(o.stdout).ok())
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty());
    let Some(cargo) = stable_cargo else {
        return;
    };
    let sandbox = Sandbox::new("stable-llvm-no-bootstrap");
    let ws = sandbox.0.join("ws");
    fs::create_dir_all(ws.join("src")).unwrap();
    fs::write(ws.join("Cargo.toml"), "[package]\nname = \"unstable_check\"\nversion = \"0.1.0\"\nedition = \"2021\"\n").unwrap();
    fs::write(ws.join("src/lib.rs"), "#![feature(specialization)]\npub trait Foo { fn f(&self) -> i32; }\nimpl<T> Foo for T { default fn f(&self) -> i32 { 1 } }\n").unwrap();

    let out = sandbox.forge(
        &ws,
        &["build", "--llvm"],
        &[("FORGE_CARGO", &cargo), ("FORGE_STORE_INCREMENTAL", "1")],
    );
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        !out.status.success(),
        "stable --llvm with FORGE_STORE_INCREMENTAL=1 must NEVER enable RUSTC_BOOTSTRAP=1:\n{stderr}"
    );
    assert!(
        stderr.contains("E0554") || stderr.contains("may not be used on the stable release channel"),
        "expected stable feature error E0554, got:\n{stderr}"
    );
}

#[test]
#[cfg(unix)]
fn forge_store_incremental_default_local_and_explicit_modes_interoperate() {
    let plugin = std::env::var_os("FORGE_BACKEND").is_some();
    let rustc_vv = Command::new("rustc")
        .arg("-vV")
        .output()
        .ok()
        .map(|o| String::from_utf8_lossy(&o.stdout).into_owned())
        .unwrap_or_default();
    let can_remap_cwd = plugin || rustc_vv.contains("nightly") || rustc_vv.contains("dev");

    let sandbox = Sandbox::new("store-incr-modes");
    let wt1 = sandbox.0.join("wt1");
    let wt2 = sandbox.0.join("wt2");
    let wt3 = sandbox.0.join("wt3");
    let wt4 = sandbox.0.join("wt4");
    let wt5 = sandbox.0.join("wt5");
    let wt_off = sandbox.0.join("wt-off");
    let wt_ci = sandbox.0.join("wt-ci");
    let wt_zero = sandbox.0.join("wt-zero");
    for wt in [&wt1, &wt2, &wt3, &wt4, &wt5, &wt_off, &wt_ci, &wt_zero] {
        write_multi_mod(wt);
    }

    // 1. Default outside CI (FORGE_STORE_INCREMENTAL unset, CI env cleared):
    //    bounded solid-zstd incremental packs are ON by default for eligible
    //    workspace crates (nightly or Forge plugin; stable `--llvm` stays off).
    let (hits1, misses1) = sandbox.build(&wt1, &["build"], &[]);
    assert!(hits1.is_empty());
    assert!(misses1.iter().any(|m| m == &("big".into(), "stored".into())), "{misses1:?}");
    let wt1_incr = wt1.join("target/debug/incremental");
    assert_eq!(session_object_files(&wt1_incr, "big").is_empty(), !can_remap_cwd);
    let store_root = sandbox.0.join("home/store");
    assert!(collect_store_manifests(&store_root).iter().all(|t| !t.contains("incr-dir\t")));
    assert_eq!(!collect_store_incr_records(&store_root).is_empty(), can_remap_cwd);
    assert_eq!(!collect_store_incr_packs(&store_root).is_empty(), can_remap_cwd);

    // 2. Second checkout with default settings hits the store and lazily stages
    //    `.forge-pending/` pointers with ZERO pack decompression on hit.
    let (hits2, misses2) = sandbox.build(&wt2, &["build"], &[]);
    assert!(hits2.is_superset(&set(&["big", "app"])), "{hits2:?} {misses2:?}");
    assert!(misses2.is_empty(), "{misses2:?}");
    assert!(finalized_sessions_under(&wt2.join("target/debug/incremental")).is_empty());
    assert_eq!(
        pending_ptrs_under(&wt2.join("target/debug/incremental")).iter().any(|p| p.starts_with("big")),
        can_remap_cwd
    );

    // 3. Edit 1 on wt2 with default settings materializes the cached zstd pack
    //    and advances the incremental session cleanly.
    if can_remap_cwd {
        fs::write(
            wt2.join("crates/big/src/a.rs"),
            "#[inline(never)] pub fn fa(x: u32) -> u32 { x + 99 }\n",
        )
        .unwrap();
        let out = sandbox.forge(&wt2, &["build"], &[]);
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(out.status.success(), "{stderr}");
        assert!(
            !stderr.contains("could not create session directory lock file")
                && !stderr.contains("completely ignoring cache"),
            "wt2 Edit 1 failed to reuse restored incremental pack:\n{stderr}"
        );
        assert!(
            stderr.lines().any(|l| l.starts_with("forge:   miss big ") && l.ends_with(" incremental")),
            "expected incremental Edit 1 for `big`:\n{stderr}"
        );
        assert!(!finalized_sessions_under(&wt2.join("target/debug/incremental")).is_empty());
        assert_eq!(run(&wt2.join("target/debug/app")), "crates/big/src/lib.rs 109 37");
    }

    // 4. Explicit opt-out (=0) still gets store hits from a default-populated
    //    store without staging any pending pointers or local sessions.
    let (hits5, misses5) = sandbox.build(&wt5, &["build"], &[("FORGE_STORE_INCREMENTAL", "0")]);
    assert!(hits5.is_superset(&set(&["big", "app"])), "{hits5:?} {misses5:?}");
    assert!(misses5.is_empty(), "{misses5:?}");
    assert!(finalized_sessions_under(&wt5.join("target/debug/incremental")).is_empty());
    assert!(pending_ptrs_under(&wt5.join("target/debug/incremental")).is_empty());

    // 5. Explicit opt-out (=0) leaves no local session or store pack on a cold miss.
    let home_off = sandbox.0.join("home-off");
    let (_, misses_off) = sandbox.build(
        &wt_off,
        &["build"],
        &[("FORGE_HOME", home_off.to_str().unwrap()), ("FORGE_STORE_INCREMENTAL", "0")],
    );
    assert!(misses_off.iter().any(|m| m == &("big".into(), "stored".into())), "{misses_off:?}");
    assert!(finalized_sessions_under(&wt_off.join("target/debug/incremental")).is_empty());
    assert!(collect_store_incr_records(&home_off.join("store")).is_empty());
    assert!(collect_store_incr_packs(&home_off.join("store")).is_empty());

    // 6. In CI (GITHUB_ACTIONS=true, without CI so Cargo still passes -C incremental),
    //    default warming and pack caching stay OFF on a cold miss.
    let home_ci = sandbox.0.join("home-ci");
    let (_, misses_ci) = sandbox.build(
        &wt_ci,
        &["build"],
        &[("FORGE_HOME", home_ci.to_str().unwrap()), ("GITHUB_ACTIONS", "true")],
    );
    assert!(misses_ci.iter().any(|m| m == &("big".into(), "stored".into())), "{misses_ci:?}");
    assert!(finalized_sessions_under(&wt_ci.join("target/debug/incremental")).is_empty());
    assert!(collect_store_incr_records(&home_ci.join("store")).is_empty());
    assert!(collect_store_incr_packs(&home_ci.join("store")).is_empty());

    // 7. Explicit FORGE_STORE_INCREMENTAL=1 overrides CI default-off and caches packs.
    let home2 = sandbox.0.join("home2");
    let h2 = home2.to_str().unwrap();
    let (hits3, misses3) = sandbox.build(
        &wt3,
        &["build"],
        &[("FORGE_HOME", h2), ("GITHUB_ACTIONS", "true"), ("FORGE_STORE_INCREMENTAL", "1")],
    );
    assert!(hits3.is_empty());
    assert!(misses3.iter().any(|m| m == &("big".into(), "stored".into())));
    assert_eq!(!finalized_sessions_under(&wt3.join("target/debug/incremental")).is_empty(), can_remap_cwd);
    assert_eq!(!collect_store_incr_records(&home2.join("store")).is_empty(), can_remap_cwd);
    assert_eq!(!collect_store_incr_packs(&home2.join("store")).is_empty(), can_remap_cwd);

    // Another CI checkout without opt-in gets store hits and writes no pending pointers.
    let (hits4, misses4) = sandbox.build(&wt4, &["build"], &[("FORGE_HOME", h2), ("GITHUB_ACTIONS", "true")]);
    assert!(hits4.is_superset(&set(&["big", "app"])), "{hits4:?} {misses4:?}");
    assert!(misses4.is_empty(), "{misses4:?}");
    assert!(finalized_sessions_under(&wt4.join("target/debug/incremental")).is_empty());
    assert!(pending_ptrs_under(&wt4.join("target/debug/incremental")).is_empty());

    // 8. `FORGE_STORE_INCR_MAX_SIZE=0` disables pack caching even outside CI and with `=1`.
    let home_zero = sandbox.0.join("home-zero");
    let (_, misses_zero) = sandbox.build(
        &wt_zero,
        &["build"],
        &[
            ("FORGE_HOME", home_zero.to_str().unwrap()),
            ("FORGE_STORE_INCR_MAX_SIZE", "0"),
            ("FORGE_STORE_INCREMENTAL", "1"),
        ],
    );
    assert!(misses_zero.iter().any(|m| m == &("big".into(), "stored".into())), "{misses_zero:?}");
    assert!(collect_store_incr_records(&home_zero.join("store")).is_empty());
    assert!(collect_store_incr_packs(&home_zero.join("store")).is_empty());
}

/// Non-workspace dependencies (path deps outside the workspace and registry
/// deps) MUST NEVER enter `v2/incr/` or `v2/incr-packs/`.
#[test]
#[cfg(unix)]
fn non_workspace_dependencies_never_enter_incr_packs() {
    let plugin = std::env::var_os("FORGE_BACKEND").is_some();
    let rustc_vv = Command::new("rustc")
        .arg("-vV")
        .output()
        .ok()
        .map(|o| String::from_utf8_lossy(&o.stdout).into_owned())
        .unwrap_or_default();
    if !plugin && !(rustc_vv.contains("nightly") || rustc_vv.contains("dev")) {
        return;
    }
    let sandbox = Sandbox::new("ws-only-incr");
    let ext = sandbox.0.join("ext_dep");
    fs::create_dir_all(ext.join("src")).unwrap();
    fs::write(
        ext.join("Cargo.toml"),
        "[package]\nname = \"ext_dep\"\nversion = \"0.1.0\"\nedition = \"2021\"\n",
    )
    .unwrap();
    fs::write(ext.join("src/lib.rs"), "pub fn ext_val() -> u32 { 7 }\n").unwrap();

    let ws = sandbox.0.join("ws");
    fs::create_dir_all(ws.join("src")).unwrap();
    fs::write(
        ws.join("Cargo.toml"),
        format!(
            "[package]\nname = \"ws_app\"\nversion = \"0.1.0\"\nedition = \"2021\"\n[dependencies]\next_dep = {{ path = \"{}\" }}\n",
            ext.display()
        ),
    )
    .unwrap();
    fs::write(ws.join("src/main.rs"), "fn main() { println!(\"{}\", ext_dep::ext_val()); }\n").unwrap();

    let (_, misses) = sandbox.build(&ws, &["build"], &[]);
    assert!(misses.iter().any(|(c, why)| c == "ws_app" && why == "stored"), "{misses:?}");
    assert!(misses.iter().any(|(c, why)| c == "ext_dep" && why == "stored"), "{misses:?}");

    let store_root = sandbox.0.join("home/store");
    let incr_records = collect_store_incr_records(&store_root);
    assert!(!incr_records.is_empty(), "expected workspace crate ws_app in v2/incr/");
    assert!(
        incr_records.iter().any(|r| r.contains("crate-dir\tws_app-")),
        "expected ws_app record in v2/incr/, got {incr_records:?}"
    );
    assert!(
        incr_records.iter().all(|r| !r.contains("ext_dep")),
        "non-workspace dep ext_dep must NEVER enter v2/incr/: {incr_records:?}"
    );
    assert_eq!(collect_store_incr_packs(&store_root).len(), 1);
}

#[test]
#[cfg(unix)]
fn store_hit_never_clobbers_existing_local_incremental_session() {
    let sandbox = Sandbox::new("no-clobber-incr");
    let wt1 = sandbox.0.join("wt1");
    let wt2 = sandbox.0.join("wt2");
    write_multi_mod(&wt1);
    write_multi_mod(&wt2);

    let on = [("FORGE_STORE_INCREMENTAL", "1")];
    let (_, misses1) = sandbox.build(&wt1, &["build"], &on);
    assert!(misses1.iter().any(|m| m == &("big".into(), "stored".into())));
    let wt1_sessions = finalized_sessions_under(&wt1.join("target/debug/incremental"));
    let (big_crate_dir, wt1_session_dir, _) = wt1_sessions
        .iter()
        .find(|(c, _, _)| c.starts_with("big-"))
        .cloned()
        .unwrap();

    // Seed wt2/target/debug with a pre-existing local finalized session + `.forge-seeded`
    // so the cold store hit runs while an active local incremental session already exists.
    let local_session = wt2
        .join("target/debug/incremental")
        .join(&big_crate_dir)
        .join("s-existing-1-0000");
    fs::create_dir_all(&local_session).unwrap();
    fs::write(local_session.join("sentinel.bin"), b"keep-local-session").unwrap();
    fs::write(wt2.join("target/debug/.forge-seeded"), b"").unwrap();

    let (hits2, misses2) = sandbox.build(&wt2, &["build"], &on);
    assert!(hits2.is_superset(&set(&["big", "app"])), "{hits2:?} {misses2:?}");
    assert!(misses2.is_empty(), "{misses2:?}");
    assert_eq!(fs::read(local_session.join("sentinel.bin")).unwrap(), b"keep-local-session");
    assert!(
        !wt2.join("target/debug/incremental").join(&big_crate_dir).join(&wt1_session_dir).exists(),
        "store hit must not clobber or add alongside an existing finalized local session"
    );
    assert!(
        !pending_ptrs_under(&wt2.join("target/debug/incremental")).iter().any(|p| p.starts_with("big")),
        "store hit must not stage a pending pointer when a local finalized session already exists"
    );
}

/// The `.o` object files of the finalized sessions of the crates named
/// `<name>-<hash>` under `incr_root`, by device and inode.
#[cfg(unix)]
fn session_object_files(incr_root: &Path, name: &str) -> BTreeSet<(u64, u64)> {
    use std::os::unix::fs::MetadataExt;
    let prefix = format!("{name}-");
    let mut files = BTreeSet::new();
    for (_, _, session) in finalized_sessions_under(incr_root).into_iter().filter(|(c, _, _)| c.starts_with(&prefix)) {
        for entry in fs::read_dir(&session).unwrap().flatten() {
            let path = entry.path();
            if path.extension().is_some_and(|ext| ext == "o") {
                let md = entry.metadata().unwrap();
                if md.is_file() {
                    files.insert((md.dev(), md.ino()));
                }
            }
        }
    }
    files
}

/// What became of each crate's incremental pack, in the order it happened.
fn pack_fates(log: &str) -> Vec<(String, String)> {
    log.lines()
        .filter_map(|l| l.strip_prefix("forge:   incr-pack "))
        .map(|l| {
            let f: Vec<&str> = l.splitn(4, ' ').collect();
            (f[0].to_string(), f[3].to_string())
        })
        .collect()
}

/// Whether units may take part: `-Zremap-cwd-prefix` needs a nightly rustc,
/// or the plugin's.
fn portable_sessions_available() -> bool {
    std::env::var_os("FORGE_BACKEND").is_some()
        || Command::new("rustc").arg("-vV").output().is_ok_and(|o| {
            let vv = String::from_utf8_lossy(&o.stdout).into_owned();
            vv.contains("nightly") || vv.contains("dev")
        })
}

/// Every stored pack, uncompressed.
fn unpacked_incr_packs(store_root: &Path) -> Vec<Vec<u8>> {
    collect_store_incr_packs(store_root)
        .iter()
        .map(|p| zstd::stream::decode_all(fs::read(p).unwrap().as_slice()).unwrap())
        .collect()
}

/// No stored pack names `dir`, as spelled or canonical, with either slash,
/// in UTF-8 or UTF-16.
fn assert_no_pack_names(store_root: &Path, dir: &Path) {
    let real = plain_canonical(dir);
    for data in unpacked_incr_packs(store_root) {
        for path in [dir, &real] {
            let path = path.to_str().unwrap();
            for spelling in [path.to_string(), norm_slashes(path), path.replace('\\', r"\\")] {
                let wide: Vec<u8> = spelling.encode_utf16().flat_map(u16::to_le_bytes).collect();
                assert!(!contains_bytes(&data, spelling.as_bytes()), "a pack names {spelling}");
                assert!(!contains_bytes(&data, &wide), "a pack names {spelling} in UTF-16");
            }
        }
    }
}

/// #1546: with `CARGO_TARGET_DIR` outside the workspace, a cold build stores
/// its sessions, and the first edit in another checkout with another target
/// directory starts from them. Nothing stored names either directory. Runs on
/// Windows too, where LLVM's objects have no path without debug info.
#[test]
fn outside_target_dirs_share_incremental_packs_between_checkouts() {
    if !portable_sessions_available() {
        return;
    }
    let sandbox = Sandbox::new("outside-target-packs");
    let outside = plain_canonical(&sandbox.0);
    let (wt1, wt2) = (outside.join("wt1"), outside.join("wt2"));
    // The second as `%TEMP%` spells it: a short name (`RUNNER~1`) on Windows CI.
    let (target1, target2) = (outside.join("ext1"), sandbox.0.join("ext2"));
    let store_root = sandbox.0.join("home/store");
    for wt in [&wt1, &wt2] {
        write_multi_mod(wt);
        let manifest = wt.join("Cargo.toml");
        let text = fs::read_to_string(&manifest).unwrap();
        fs::write(&manifest, format!("{text}[profile.dev]\ndebug = false\n")).unwrap();
    }
    let build = |cwd: &Path, target: &Path, extra: &[(&str, &str)]| {
        let mut env = vec![("FORGE_STORE_INCREMENTAL", "1"), ("CARGO_TARGET_DIR", target.to_str().unwrap())];
        env.extend_from_slice(extra);
        let out = sandbox.forge(cwd, &["build", "-p", "big"], &env);
        let log = String::from_utf8_lossy(&out.stderr).into_owned();
        assert!(out.status.success(), "{log}");
        assert!(!log.contains("completely ignoring cache"), "{log}");
        log
    };

    let log = build(&wt1, &target1, &[]);
    assert_eq!(pack_fates(&log), [("big".into(), "stored".into())], "{log}");
    assert!(log.contains("forge: incremental packs: 1 stored ("), "{log}");
    assert_eq!(collect_store_incr_packs(&store_root).len(), 1);
    assert_eq!(collect_store_incr_records(&store_root).len(), 1);
    for dir in [&wt1, &target1] {
        assert_no_pack_names(&store_root, dir);
    }

    // The other checkout takes the unit, and a pointer to its session.
    let log = build(&wt2, &target2, &[]);
    assert!(log.contains("forge:   hit big "), "{log}");
    let incr2 = target2.join("debug/incremental");
    assert!(finalized_sessions_under(&incr2).is_empty());
    assert_eq!(pending_ptrs_under(&incr2).len(), 1, "{log}");

    // Its first edit starts from the session the first checkout stored.
    fs::write(wt2.join("crates/big/src/a.rs"), "#[inline(never)] pub fn fa(x: u32) -> u32 { x + 99 }\n").unwrap();
    let log = build(&wt2, &target2, &[("FORGE_TIME", "1")]);
    assert_eq!(pack_fates(&log), [("big".into(), "restored".into())], "{log}");
    assert!(log.lines().any(|l| l.starts_with("forge:   miss big ") && l.ends_with(" incremental")), "{log}");
    assert!(pending_ptrs_under(&incr2).is_empty());
    assert_eq!(finalized_sessions_under(&incr2).len(), 1);
    // A cold build that stores its session from a directory spelled that way
    // names neither spelling.
    let (home, target3) = (outside.join("other-home"), sandbox.0.join("ext3"));
    let all = build(&wt2, &target3, &[("FORGE_TIME", "1"), ("FORGE_HOME", home.to_str().unwrap())]);
    assert_eq!(pack_fates(&all), [("big".into(), "stored".into())], "{all}");
    for dir in [&wt2, &target3] {
        assert_no_pack_names(&home.join("store"), dir);
    }
    if std::env::var_os("FORGE_BACKEND").is_some() {
        // Forge's code does not depend on where it is written: only the
        // edited module is compiled, of the three a build from nothing has.
        let compiled = |log: &str| -> BTreeSet<String> {
            log.lines().filter_map(|l| l.strip_prefix("[forge] cgu ")).filter_map(|l| Some(l.split_once(':')?.0.to_string())).collect()
        };
        assert_eq!(compiled(&log).len(), 1, "{log}");
        assert!(compiled(&all).len() > 1, "{all}");
    }
    let log = build(&wt2, &target2, &[]);
    assert!(!log.contains("forge:   miss "), "{log}");
}

/// The session of a crate that names its checkout or the target directory
/// outside of it is never stored, even when the crate itself is, and the log
/// says why.
#[test]
#[cfg(unix)]
fn outside_target_dirs_never_store_a_session_that_names_them() {
    if !portable_sessions_available() {
        return;
    }
    let sandbox = Sandbox::new("outside-target-leaks");
    let outside = sandbox.0.canonicalize().unwrap();
    let (ws, target) = (outside.join("ws"), outside.join("ext"));
    let store_root = sandbox.0.join("home/store");
    write_multi_mod(&ws);
    for (name, text) in [
        ("place", "#[inline(never)] pub fn place() -> String { env!(\"CARGO_MANIFEST_DIR\").to_string() }\n"),
        ("place_length", "pub const LENGTH: usize = env!(\"CARGO_MANIFEST_DIR\").len();\n"),
        ("mark", "#[inline(never)] pub fn mark() -> String { env!(\"MARK\").to_string() }\n"),
        ("mark_length", "pub const LENGTH: usize = env!(\"MARK\").len();\n"),
        ("generated", "include!(concat!(env!(\"OUT_DIR\"), \"/gen.rs\"));\n"),
    ] {
        let dir = ws.join("crates").join(name);
        fs::create_dir_all(dir.join("src")).unwrap();
        fs::write(dir.join("Cargo.toml"), format!("[package]\nname = \"{name}\"\nversion = \"0.1.0\"\nedition = \"2021\"\n")).unwrap();
        fs::write(dir.join("src/lib.rs"), text).unwrap();
    }
    fs::write(ws.join("crates/generated/build.rs"), FILES.iter().find(|(f, _)| *f == "crates/generated/build.rs").unwrap().1).unwrap();

    let mark = target.join("mark");
    let env = [("FORGE_STORE_INCREMENTAL", "1"), ("CARGO_TARGET_DIR", target.to_str().unwrap()), ("MARK", mark.to_str().unwrap())];
    let out = sandbox.forge(&ws, &["build"], &env);
    let log = String::from_utf8_lossy(&out.stderr);
    assert!(out.status.success(), "{log}");
    let fates = pack_fates(&log);
    let fate = |name: &str| fates.iter().find(|(n, _)| n == name).unwrap_or_else(|| panic!("{name}: {log}")).1.as_str();
    let unit = |name: &str, why: &str| {
        let miss = format!("forge:   miss {name} ");
        assert!(log.lines().any(|l| l.starts_with(&miss) && l.ends_with(&format!(" {why}"))), "{name}: {log}");
    };
    assert_eq!(fate("big"), "stored");
    let names_checkout = format!("skipped: the session names {}", ws.display());
    let names_target = "skipped: the crate is not stored (output embeds the target directory)";
    for name in ["place", "place_length"] {
        unit(name, "stored for this checkout only");
        assert_eq!(fate(name), names_checkout, "{name}: {log}");
    }
    for name in ["mark", "mark_length"] {
        unit(name, "output embeds the target directory");
        assert_eq!(fate(name), names_target, "{name}: {log}");
    }
    unit("generated", "stored");
    let out_dir = "the crate has a build script, and its OUT_DIR is in the target directory";
    assert_eq!(fate("generated"), format!("skipped: {out_dir}"));
    // The end of the build says it once for each reason.
    for line in [
        format!("forge:      2  the session names {}: ", ws.display()),
        "forge:      2  the crate is not stored (output embeds the target directory): ".into(),
        format!("forge:      1  {out_dir}: generated"),
    ] {
        assert!(log.contains(&line), "{line}\n{log}");
    }
    assert!(!collect_store_incr_packs(&store_root).is_empty());
    for dir in [&ws, &target] {
        assert_no_pack_names(&store_root, dir);
    }

    // Each crate still has its own session to start the next edit from.
    let sessions = finalized_sessions_under(&target.join("debug/incremental"));
    for name in ["place_length", "generated"] {
        assert!(sessions.iter().any(|(c, _, _)| c.starts_with(&format!("{name}-"))), "{name}: {sessions:?}");
    }

    // `forge timings` says it without `FORGE_VERBOSE`, a plain build does not.
    // The cargo of this test: the default toolchain may be a stable one.
    let cargo = std::env::var("CARGO").unwrap_or_else(|_| env!("CARGO").into());
    let backend = std::env::var("FORGE_BACKEND").ok();
    for (subcommand, says) in [("timings", true), ("build", false)] {
        let (home, target) = (outside.join(format!("{subcommand}-home")), outside.join(format!("{subcommand}-ext")));
        let mut env = env.to_vec();
        env.extend([("FORGE_HOME", home.to_str().unwrap()), ("CARGO_TARGET_DIR", target.to_str().unwrap()), ("CARGO_NET_OFFLINE", "true")]);
        env.push(("FORGE_CARGO", &cargo));
        let mut args = vec![subcommand];
        match &backend {
            Some(plugin) => env.push(("FORGE_BACKEND", plugin)),
            None => args.push("--llvm"),
        }
        let out = sandbox.forge_cmd(&ws, &args, &env);
        let log = String::from_utf8_lossy(&out.stderr);
        assert!(out.status.success(), "{log}");
        assert_eq!(log.contains("forge: incremental packs: "), says, "{subcommand}: {log}");
        assert_eq!(log.contains(&format!("forge:      1  {out_dir}: generated")), says, "{subcommand}: {log}");
    }
}

/// #1346: `FORGE_STORE_INCREMENTAL=1` with `CARGO_TARGET_DIR` outside the
/// workspace. A cold miss warms the checkout's own incremental directory and
/// subsequent edits reuse that session: rustc links unchanged CGU `.o` files
/// from the previous session into the new one. The cold session goes to the
/// store, and serves the same target directory once it is emptied.
/// Explicitly disabling the option leaves no session.
#[test]
#[cfg(unix)]
fn store_incremental_with_an_outside_target_dir_warms_the_first_edit() {
    let use_llvm_only = std::env::var_os("FORGE_BACKEND").is_none();
    if !portable_sessions_available() {
        return;
    }
    let sandbox = Sandbox::new("outside-target-incr");
    let (wt1, wt2) = (sandbox.0.join("wt1"), sandbox.0.join("wt2"));
    write_multi_mod(&wt1);
    write_multi_mod(&wt2);
    // Canonical: Apple's linker names the archives of a program by their
    // real path, and `-oso_prefix` takes the target directory as spelled.
    let outside = sandbox.0.canonicalize().unwrap();
    let (target1, target2) = (outside.join("target1"), outside.join("target2"));
    let (incr1, incr2) = (target1.join("debug/incremental"), target2.join("debug/incremental"));
    let store_root = sandbox.0.join("home/store");
    let on = |target: &Path| [("FORGE_STORE_INCREMENTAL", "1".to_string()), ("CARGO_TARGET_DIR", target.to_str().unwrap().to_string())];
    let build = |cwd: &Path, env: &[(&str, String)]| {
        let env: Vec<(&str, &str)> = env.iter().map(|(k, v)| (*k, v.as_str())).collect();
        sandbox.build(cwd, &["build"], &env)
    };
    let no_fresh_dirs = |incr: &Path| {
        fs::read_dir(incr).into_iter().flatten().flatten().all(|e| !e.file_name().to_string_lossy().starts_with(".forge-fresh-"))
    };

    // 1. The cold build stores the units and warms target1's sessions.
    let (hits, misses) = build(&wt1, &on(&target1));
    assert!(hits.is_empty(), "{hits:?}");
    for name in ["big", "app"] {
        assert!(misses.iter().any(|m| m == &(name.into(), "stored".into())), "{name}: {misses:?}");
    }
    let cold = session_object_files(&incr1, "big");
    assert!(!cold.is_empty(), "expected `.o` files in session for `big` in {}", incr1.display());
    let stored = collect_store_incr_packs(&store_root);
    assert!(!stored.is_empty());
    for dir in [&wt1, &target1] {
        assert_no_pack_names(&store_root, dir);
    }
    assert!(pending_ptrs_under(&incr1).is_empty());
    assert!(no_fresh_dirs(&incr1));

    // 2. Another checkout, with its own target directory, hits the units
    //    and gets pointers to their sessions.
    let (hits, misses) = build(&wt2, &on(&target2));
    assert!(hits.is_superset(&set(&["big", "app"])), "{hits:?} {misses:?}");
    assert!(misses.is_empty(), "{misses:?}");
    assert_eq!(run(&target2.join("debug/app")), "crates/big/src/lib.rs 11 37");
    assert!(finalized_sessions_under(&incr2).is_empty());
    assert!(pending_ptrs_under(&incr2).iter().any(|p| p.starts_with("big-")));

    // 3. Edit #1 in wt1 is incremental, from the cold session.
    fs::write(wt1.join("crates/big/src/a.rs"), "#[inline(never)] pub fn fa(x: u32) -> u32 { x + 99 }\n").unwrap();
    let (hits, misses) = build(&wt1, &on(&target1));
    assert!(hits.is_empty(), "{hits:?}");
    assert_eq!(names(&misses), set(&["app", "big"]), "{misses:?}");
    assert!(misses.iter().all(|(_, why)| why == "incremental"), "{misses:?}");
    let warm1 = session_object_files(&incr1, "big");
    assert!(!warm1.is_empty());
    // The plugin's objects are its own; LLVM's object of `b` is the one the
    // cold build wrote.
    if use_llvm_only {
        assert!(!cold.is_disjoint(&warm1), "rustc did not reuse a cold `.o` object of `big` on Edit #1");
    }
    assert_eq!(run(&target1.join("debug/app")), "crates/big/src/lib.rs 109 37");
    assert_eq!(collect_store_incr_packs(&store_root), stored);
    assert!(no_fresh_dirs(&incr1));

    // 4. Edit #2 in wt1 keeps reusing unchanged CGU `.o` objects across edits.
    fs::write(wt1.join("crates/big/src/a.rs"), "#[inline(never)] pub fn fa(x: u32) -> u32 { x + 123 }\n").unwrap();
    let (hits, misses) = build(&wt1, &on(&target1));
    assert!(hits.is_empty(), "{hits:?}");
    assert_eq!(names(&misses), set(&["app", "big"]), "{misses:?}");
    assert!(misses.iter().all(|(_, why)| why == "incremental"), "{misses:?}");
    let warm2 = session_object_files(&incr1, "big");
    assert!(!warm2.is_empty());
    if use_llvm_only {
        assert!(!warm1.is_disjoint(&warm2), "rustc did not reuse a warm `.o` object of `big` on Edit #2");
        assert!(!cold.is_disjoint(&warm2), "cold unchanged `.o` object of `big` was not reused through Edit #2");
    }
    assert_eq!(run(&target1.join("debug/app")), "crates/big/src/lib.rs 133 37");
    assert_eq!(collect_store_incr_packs(&store_root), stored);
    assert!(no_fresh_dirs(&incr1));

    // 5. And the next build has nothing to do.
    let (hits, misses) = build(&wt1, &on(&target1));
    assert!(hits.is_empty() && misses.is_empty(), "{hits:?} {misses:?}");

    // 6. Emptied, target1 gets the units back, and an edit starts from the
    //    stored session: LLVM's unchanged objects are used as they are.
    fs::remove_dir_all(&target1).unwrap();
    fs::write(wt1.join("crates/big/src/a.rs"), fs::read(wt2.join("crates/big/src/a.rs")).unwrap()).unwrap();
    let (hits, misses) = build(&wt1, &on(&target1));
    assert!(hits.is_superset(&set(&["big", "app"])) && misses.is_empty(), "{hits:?} {misses:?}");
    assert!(finalized_sessions_under(&incr1).is_empty());
    fs::write(wt1.join("crates/big/src/a.rs"), "#[inline(never)] pub fn fa(x: u32) -> u32 { x + 99 }\n").unwrap();
    let env = [("FORGE_STORE_INCREMENTAL", "1"), ("CARGO_TARGET_DIR", target1.to_str().unwrap()), ("RUSTC_LOG", "rustc_codegen_ssa::base=info")];
    let out = sandbox.forge(&wt1, &["build"], if use_llvm_only { &env } else { &env[..2] });
    let log = String::from_utf8_lossy(&out.stderr);
    assert!(out.status.success(), "{log}");
    assert!(pack_fates(&log).contains(&("big".into(), "restored".into())), "{log}");
    assert!(!log.contains("completely ignoring cache"), "{log}");
    if use_llvm_only {
        assert!(log.contains("codegen_instance(fa)") && !log.contains("codegen_instance(fb)"), "{log}");
    }
    assert_eq!(run(&target1.join("debug/app")), "crates/big/src/lib.rs 109 37");

    // Explicit opt-out also disables local warming.
    let wt3 = sandbox.0.join("wt3");
    write_multi_mod(&wt3);
    let target3 = outside.join("target3");
    let home3 = sandbox.0.join("home3");
    let off = [("FORGE_STORE_INCREMENTAL", "0".to_string()), ("FORGE_HOME", home3.to_str().unwrap().to_string()), ("CARGO_TARGET_DIR", target3.to_str().unwrap().to_string())];
    let (hits, misses) = build(&wt3, &off);
    assert!(hits.is_empty(), "{hits:?}");
    assert!(misses.iter().any(|m| m == &("big".into(), "stored".into())), "{misses:?}");
    assert!(finalized_sessions_under(&target3.join("debug/incremental")).is_empty());
    assert!(collect_store_incr_records(&home3.join("store")).is_empty());
}

#[test]
#[cfg(unix)]
fn cargo_config_comments_do_not_disable_cold_detection_or_incr_packs() {
    let default_rustc_vv = Command::new("rustc").arg("-vV").output().ok().map(|o| String::from_utf8_lossy(&o.stdout).into_owned()).unwrap_or_default();
    let is_nightly = default_rustc_vv.contains("nightly") || default_rustc_vv.contains("dev");
    let use_llvm_only = std::env::var_os("FORGE_BACKEND").is_none();
    let expect_packs = is_nightly || !use_llvm_only;

    for (label, in_cargo_home) in [("cargo-home-comment", true), ("workspace-comment", false)] {
        let sandbox = Sandbox::new(label);
        let cargo_home = sandbox.0.join("cargo-home");
        fs::create_dir_all(&cargo_home).unwrap();
        let wt1 = sandbox.0.join("wt1");
        let wt2 = sandbox.0.join("wt2");
        write_multi_mod(&wt1);
        write_multi_mod(&wt2);

        let comment_cfg = "[build]\n# note: build-dir is not set on this machine\n# target-dir = \"/unused\"\n# dir-name = \"unused\"\n";
        if in_cargo_home {
            fs::write(cargo_home.join("config.toml"), comment_cfg).unwrap();
        } else {
            for wt in [&wt1, &wt2] {
                fs::create_dir_all(wt.join(".cargo")).unwrap();
                fs::write(wt.join(".cargo/config.toml"), comment_cfg).unwrap();
            }
        }

        let env = [
            ("CARGO_HOME", cargo_home.to_str().unwrap()),
            ("FORGE_STORE_INCREMENTAL", "1"),
        ];
        let out = sandbox.forge(&wt1, &["build"], &env);
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(out.status.success(), "{label}:\n{stderr}");
        assert!(!stderr.contains("incremental packs off:"), "{label}:\n{stderr}");
        assert!(stderr.lines().any(|l| l.starts_with("forge:   miss big ") && l.ends_with(" stored")), "{label}:\n{stderr}");
        assert!(stderr.lines().any(|l| l.starts_with("forge:   miss app ") && l.ends_with(" stored")), "{label}:\n{stderr}");

        let store_root = sandbox.0.join("home/store");
        if expect_packs {
            let packs = collect_store_incr_packs(&store_root);
            assert!(!packs.is_empty(), "{label}: expected v2/incr-packs files with comment-only config");
            let (hits2, misses2) = sandbox.build(&wt2, &["build"], &env);
            assert!(hits2.is_superset(&set(&["big", "app"])), "{label}: {hits2:?} {misses2:?}");
            assert!(misses2.is_empty(), "{label}: {misses2:?}");
            assert!(
                !pending_ptrs_under(&wt2.join("target/debug/incremental")).is_empty(),
                "{label}: expected lazy pending incremental pointers in wt2"
            );
        }
    }
}

#[test]
#[cfg(unix)]
fn build_dir_in_cargo_config_and_env_resolves_for_cold_detection_and_incr_packs() {
    let default_rustc_vv = Command::new("rustc").arg("-vV").output().ok().map(|o| String::from_utf8_lossy(&o.stdout).into_owned()).unwrap_or_default();
    let is_nightly = default_rustc_vv.contains("nightly") || default_rustc_vv.contains("dev");
    let use_llvm_only = std::env::var_os("FORGE_BACKEND").is_none();
    let expect_packs = is_nightly || !use_llvm_only;

    // 1. In-workspace `build.build-dir = "custom-bd"` and `"{workspace-root}/bd/{workspace-path-hash}"`
    //    both resolve cleanly, store compiled units, and write `v2/incr-packs/`.
    for (label, cfg_in_home, build_dir_val) in [
        ("bd-ws-literal", false, "custom-bd"),
        ("bd-ws-hash", true, "{workspace-root}/bd/{workspace-path-hash}"),
    ] {
        let sandbox = Sandbox::new(label);
        let cargo_home = sandbox.0.join("cargo-home");
        fs::create_dir_all(&cargo_home).unwrap();
        let ws = sandbox.0.join("ws");
        write_multi_mod(&ws);
        let cfg_text = format!("[build]\nbuild-dir = \"{build_dir_val}\"\n");
        if cfg_in_home {
            fs::write(cargo_home.join("config.toml"), &cfg_text).unwrap();
        } else {
            fs::create_dir_all(ws.join(".cargo")).unwrap();
            fs::write(ws.join(".cargo/config.toml"), &cfg_text).unwrap();
        }
        let env = [
            ("CARGO_HOME", cargo_home.to_str().unwrap()),
            ("FORGE_STORE_INCREMENTAL", "1"),
        ];
        let (hits1, misses1) = sandbox.build(&ws, &["build"], &env);
        assert!(hits1.is_empty(), "{label}: {hits1:?}");
        for name in ["big", "app"] {
            assert!(misses1.iter().any(|m| m == &(name.into(), "stored".into())), "{label}: {name}: {misses1:?}");
        }
        let store_root = sandbox.0.join("home/store");
        if expect_packs {
            assert!(
                !collect_store_incr_packs(&store_root).is_empty(),
                "{label}: expected .zst packs in v2/incr-packs/"
            );
            assert!(
                !collect_store_incr_records(&store_root).is_empty(),
                "{label}: expected v2/incr/ records"
            );
        }
        if build_dir_val.contains("{workspace-path-hash}") {
            let cache_entries: Vec<_> = fs::read_dir(sandbox.0.join("home/cache"))
                .unwrap()
                .flatten()
                .filter(|e| e.file_name().to_string_lossy().starts_with("build-dir-v1-"))
                .collect();
            assert!(!cache_entries.is_empty(), "{label}: expected cached build-dir metadata entry");
        }
        // Edit build is warm/incremental (not cold).
        fs::write(ws.join("crates/big/src/a.rs"), "#[inline(never)] pub fn fa(x: u32) -> u32 { x + 42 }\n").unwrap();
        let (hits2, misses2) = sandbox.build(&ws, &["build"], &env);
        assert!(hits2.is_empty(), "{label}: {hits2:?}");
        assert!(misses2.iter().all(|(_, why)| why == "incremental"), "{label}: {misses2:?}");
    }

    // 2. Machine-wide external `build.build-dir = "<outside>/{workspace-path-hash}"` in
    //    `$CARGO_HOME/config.toml` resolves via cargo metadata, treats cold builds as cold,
    //    stores compiled units and packs across worktrees, and warms the local incremental session.
    {
        let sandbox = Sandbox::new("bd-external-hash");
        let outside = plain_canonical(&sandbox.0);
        let cargo_home = outside.join("cargo-home");
        fs::create_dir_all(&cargo_home).unwrap();
        fs::write(
            cargo_home.join("config.toml"),
            format!("[build]\nbuild-dir = \"{}/ext-bd/{{workspace-path-hash}}\"\n", outside.display()),
        )
        .unwrap();
        let wt1 = outside.join("wt1");
        let wt2 = outside.join("wt2");
        write_multi_mod(&wt1);
        write_multi_mod(&wt2);
        let env = [
            ("CARGO_HOME", cargo_home.to_str().unwrap()),
            ("FORGE_STORE_INCREMENTAL", "1"),
        ];
        let (hits1, misses1) = sandbox.build(&wt1, &["build"], &env);
        assert!(hits1.is_empty(), "{hits1:?}");
        for name in ["big", "app"] {
            assert!(misses1.iter().any(|m| m == &(name.into(), "stored".into())), "{name}: {misses1:?}");
        }
        if expect_packs {
            assert!(!collect_store_incr_packs(&sandbox.0.join("home/store")).is_empty());
        }
        // Second worktree gets full store hits from `v2/units/`.
        let (hits2, misses2) = sandbox.build(&wt2, &["build"], &env);
        assert!(hits2.is_superset(&set(&["big", "app"])), "{hits2:?} {misses2:?}");
        assert!(misses2.is_empty(), "{misses2:?}");
        // Edit in wt1 stays incremental using the warmed session under ext-bd/<hash>/debug/incremental.
        fs::write(wt1.join("crates/big/src/a.rs"), "#[inline(never)] pub fn fa(x: u32) -> u32 { x + 77 }\n").unwrap();
        let (hits3, misses3) = sandbox.build(&wt1, &["build"], &env);
        assert!(hits3.is_empty(), "{hits3:?}");
        assert!(misses3.iter().all(|(_, why)| why == "incremental"), "{misses3:?}");
    }

    // 3. `CARGO_BUILD_BUILD_DIR` env var with `{workspace-root}` resolves cleanly and writes packs.
    {
        let sandbox = Sandbox::new("bd-env");
        let cargo_home = sandbox.0.join("cargo-home");
        fs::create_dir_all(&cargo_home).unwrap();
        let ws = sandbox.0.join("ws");
        write_multi_mod(&ws);
        let env = [
            ("CARGO_HOME", cargo_home.to_str().unwrap()),
            ("CARGO_BUILD_BUILD_DIR", "{workspace-root}/env-bd"),
            ("FORGE_STORE_INCREMENTAL", "1"),
        ];
        let (hits, misses) = sandbox.build(&ws, &["build"], &env);
        assert!(hits.is_empty(), "{hits:?}");
        for name in ["big", "app"] {
            assert!(misses.iter().any(|m| m == &(name.into(), "stored".into())), "{name}: {misses:?}");
        }
        if expect_packs {
            assert!(!collect_store_incr_packs(&sandbox.0.join("home/store")).is_empty());
        }
    }
}

#[test]
#[cfg(unix)]
fn target_dir_config_and_env_resolve_for_cold_detection_and_incr_packs() {
    let default_rustc_vv = Command::new("rustc").arg("-vV").output().ok().map(|o| String::from_utf8_lossy(&o.stdout).into_owned()).unwrap_or_default();
    let is_nightly = default_rustc_vv.contains("nightly") || default_rustc_vv.contains("dev");
    let use_llvm_only = std::env::var_os("FORGE_BACKEND").is_none();
    let expect_packs = is_nightly || !use_llvm_only;

    // 1. `.cargo/config.toml` `build.target-dir` inside workspace.
    {
        let sandbox = Sandbox::new("td-config");
        let cargo_home = sandbox.0.join("cargo-home");
        fs::create_dir_all(&cargo_home).unwrap();
        let wt1 = sandbox.0.join("wt1");
        let wt2 = sandbox.0.join("wt2");
        write_multi_mod(&wt1);
        write_multi_mod(&wt2);
        for wt in [&wt1, &wt2] {
            fs::create_dir_all(wt.join(".cargo")).unwrap();
            fs::write(wt.join(".cargo/config.toml"), "[build]\ntarget-dir = \"custom-td\"\n").unwrap();
        }
        let env = [
            ("CARGO_HOME", cargo_home.to_str().unwrap()),
            ("FORGE_STORE_INCREMENTAL", "1"),
        ];
        let (hits1, misses1) = sandbox.build(&wt1, &["build"], &env);
        assert!(hits1.is_empty(), "{hits1:?}");
        for name in ["big", "app"] {
            assert!(misses1.iter().any(|m| m == &(name.into(), "stored".into())), "{name}: {misses1:?}");
        }
        if expect_packs {
            assert!(!collect_store_incr_packs(&sandbox.0.join("home/store")).is_empty());
            let (hits2, misses2) = sandbox.build(&wt2, &["build"], &env);
            assert!(hits2.is_superset(&set(&["big", "app"])), "{hits2:?} {misses2:?}");
            assert!(misses2.is_empty(), "{misses2:?}");
            assert!(!pending_ptrs_under(&wt2.join("custom-td/debug/incremental")).is_empty());
        }
    }

    // 2. `CARGO_TARGET_DIR` inside or outside the workspace writes `v2/incr-packs/`,
    //    stores compiled units and warms the local incremental session.
    {
        let sandbox = Sandbox::new("td-env");
        let outside = plain_canonical(&sandbox.0);
        let cargo_home = outside.join("cargo-home");
        fs::create_dir_all(&cargo_home).unwrap();
        let ws_in = outside.join("ws-in");
        let ws_out = outside.join("ws-out");
        write_multi_mod(&ws_in);
        write_multi_mod(&ws_out);

        let inside_td = ws_in.join("env-td");
        let env_in = [
            ("CARGO_HOME", cargo_home.to_str().unwrap()),
            ("CARGO_TARGET_DIR", inside_td.to_str().unwrap()),
            ("FORGE_STORE_INCREMENTAL", "1"),
        ];
        let (hits_in, misses_in) = sandbox.build(&ws_in, &["build"], &env_in);
        assert!(hits_in.is_empty(), "{hits_in:?}");
        for name in ["big", "app"] {
            assert!(misses_in.iter().any(|m| m == &(name.into(), "stored".into())), "{name}: {misses_in:?}");
        }
        if expect_packs {
            assert!(!collect_store_incr_packs(&sandbox.0.join("home/store")).is_empty());
        }

        let ext_td = outside.join("ext-td");
        let home_out = outside.join("home-out");
        let env_out = [
            ("CARGO_HOME", cargo_home.to_str().unwrap()),
            ("FORGE_HOME", home_out.to_str().unwrap()),
            ("CARGO_TARGET_DIR", ext_td.to_str().unwrap()),
            ("FORGE_STORE_INCREMENTAL", "1"),
        ];
        let (hits_out, misses_out) = sandbox.build(&ws_out, &["build"], &env_out);
        assert!(hits_out.is_empty(), "{hits_out:?}");
        for name in ["big", "app"] {
            assert!(misses_out.iter().any(|m| m == &(name.into(), "stored".into())), "{name}: {misses_out:?}");
        }
        if expect_packs {
            assert!(
                finalized_sessions_under(&ext_td.join("debug/incremental"))
                    .iter()
                    .any(|(c, _, _)| c.starts_with("big-")),
                "expected warmed local incremental session under external CARGO_TARGET_DIR"
            );
            assert!(!collect_store_incr_packs(&home_out.join("store")).is_empty());
        }
    }
}

#[test]
#[cfg(unix)]
fn unresolved_build_dir_emits_concise_note_and_respects_quiet() {
    let sandbox = Sandbox::new("unresolved-bd-note");
    let cargo_home = sandbox.0.join("cargo-home");
    fs::create_dir_all(&cargo_home).unwrap();
    fs::write(cargo_home.join("config.toml"), "[build]\nbuild-dir = \"{unknown-var}/bd\"\n").unwrap();
    let ws = sandbox.0.join("ws");
    write_multi_mod(&ws);
    let env = [("CARGO_HOME", cargo_home.to_str().unwrap())];

    let out = sandbox.forge(&ws, &["build"], &env);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(!out.status.success(), "expected cargo to reject unknown template var:\n{stderr}");
    let notes: Vec<_> = stderr.lines().filter(|l| l.starts_with("forge: incremental packs off:")).collect();
    assert_eq!(notes.len(), 1, "expected exactly one concise note:\n{stderr}");
    assert!(notes[0].contains("config.toml"), "{notes:?}");

    let quiet = sandbox.forge(&ws, &["build", "-q"], &env);
    let quiet_err = String::from_utf8_lossy(&quiet.stderr);
    assert!(!quiet_err.contains("forge: incremental packs off:"), "quiet build should suppress note:\n{quiet_err}");
}

#[test]
#[cfg(unix)]
fn untracked_build_script_still_warms_the_first_edit() {
    let plugin = std::env::var_os("FORGE_BACKEND").is_some();
    if !plugin && !Command::new("rustc").arg("-vV").output().is_ok_and(|o| String::from_utf8_lossy(&o.stdout).contains("nightly")) {
        return;
    }
    let sandbox = Sandbox::new("untracked-incr");
    let ws = sandbox.0.join("ws");
    write_multi_mod(&ws);
    // Watching the workspace includes the target directory, so the store
    // cannot safely fingerprint this crate.
    fs::write(ws.join("crates/big/build.rs"), "fn main() { println!(\"cargo:rerun-if-changed=../..\"); }\n").unwrap();
    let env: &[(&str, &str)] = if plugin { &[] } else { &[("FORGE_STORE_INCREMENTAL", "1")] };
    let (_, misses) = sandbox.build(&ws, &["build"], env);
    assert!(misses.contains(&("big".into(), "untracked build input".into())), "{misses:?}");
    let incr = ws.join("target/debug/incremental");
    let cold_sessions = finalized_sessions_under(&incr);
    let (big_crate_dir, cold_big_session, _) = cold_sessions
        .iter()
        .find(|(c, _, _)| c.starts_with("big-"))
        .cloned()
        .unwrap_or_else(|| panic!("expected cold finalized session for `big`: {cold_sessions:?}"));
    let cold = session_object_files(&incr, "big");
    assert!(!cold.is_empty());
    fs::write(ws.join("crates/big/src/a.rs"), "#[inline(never)] pub fn fa(x: u32) -> u32 { x + 99 }\n").unwrap();
    let warm = sandbox.forge(&ws, &["build"], env);
    let stderr = String::from_utf8_lossy(&warm.stderr);
    assert!(warm.status.success(), "{stderr}");
    assert!(!stderr.contains("could not create session directory lock file"), "{stderr}");
    assert!(!stderr.contains("completely ignoring cache"), "{stderr}");
    assert!(
        stderr.lines().any(|l| l.starts_with("forge:   miss big ") && l.ends_with(" incremental")),
        "expected incremental warm edit for `big`:\n{stderr}"
    );
    let warm_sessions = finalized_sessions_under(&incr);
    let (_, warm_big_session, _) = warm_sessions
        .iter()
        .find(|(c, _, _)| c == &big_crate_dir)
        .cloned()
        .unwrap_or_else(|| panic!("missing updated `big` session after warm edit: {warm_sessions:?}"));
    assert_ne!(cold_big_session, warm_big_session, "expected warm edit to advance the cold local session");
    if !plugin {
        assert!(!cold.is_disjoint(&session_object_files(&incr, "big")), "unchanged object not reused");
    }
    assert_eq!(run(&ws.join("target/debug/app")), "crates/big/src/lib.rs 109 37");
}

/// Regression test: warm incremental compile errors in a file included via
/// `include!(concat!(env!("CARGO_MANIFEST_DIR"), "/src/included.rs"))` must
/// report a valid relative (`./src/included.rs`) or real path and never leak
/// `/forge-workspace/` in either rendered stderr or `--message-format=json`
/// (`--error-format=json`) `spans[].file_name`, for both external and internal
/// target directories and for primary packages with `build.rs`.
#[test]
fn warm_incremental_error_unmaps_included_workspace_path() {
    let rustc_vv = Command::new("rustc").arg("-vV").output().ok().map(|o| String::from_utf8_lossy(&o.stdout).into_owned()).unwrap_or_default();
    let is_nightly = rustc_vv.contains("nightly") || rustc_vv.contains("dev");
    let use_llvm_only = std::env::var_os("FORGE_BACKEND").is_none();
    if !is_nightly && use_llvm_only {
        return;
    }

    let sandbox = Sandbox::new("warm-incr-diag-unmap");
    let outside = plain_canonical(&sandbox.0);

    for (label, external_target, with_build_script) in [
        ("external-plain", true, false),
        ("internal-plain", false, false),
        ("external-build-rs", true, true),
        ("internal-build-rs", false, true),
    ] {
        let ws = sandbox.0.join(format!("ws-{label}"));
        fs::create_dir_all(ws.join("src")).unwrap();
        fs::write(
            ws.join("Cargo.toml"),
            "[package]\nname = \"incl_diag\"\nversion = \"0.1.0\"\nedition = \"2021\"\n",
        )
        .unwrap();
        fs::write(
            ws.join("src/lib.rs"),
            "include!(concat!(env!(\"CARGO_MANIFEST_DIR\"), \"/src/included.rs\"));\n",
        )
        .unwrap();
        let included = ws.join("src/included.rs");
        fs::write(&included, "pub fn answer() -> u32 { 42 }\n").unwrap();
        if with_build_script {
            fs::write(
                ws.join("build.rs"),
                "fn main() { println!(\"cargo:rerun-if-changed=build.rs\"); }\n",
            )
            .unwrap();
        }

        let target = outside.join(format!("target-{label}"));
        let home = sandbox.0.join(format!("home-{label}"));
        let mut env = vec![("FORGE_STORE_INCREMENTAL", "1"), ("FORGE_HOME", home.to_str().unwrap())];
        if external_target {
            env.push(("CARGO_TARGET_DIR", target.to_str().unwrap()));
        }

        // Cold build succeeds.
        let cold = sandbox.forge(&ws, &["build"], &env);
        assert!(cold.status.success(), "{label} cold build failed:\n{}", String::from_utf8_lossy(&cold.stderr));
        let incr_dir = if external_target {
            target.join("debug/incremental")
        } else {
            ws.join("target/debug/incremental")
        };
        if with_build_script {
            let incl_sessions: Vec<_> = finalized_sessions_under(&incr_dir)
                .into_iter()
                .filter(|(c, _, _)| c.starts_with("incl_diag-"))
                .collect();
            assert!(
                !incl_sessions.is_empty(),
                "{label}: expected a checkout-local session on a cold miss: {}", String::from_utf8_lossy(&cold.stderr)
            );
        }

        // Introduce a compile error in the included file so the next build is a
        // warm incremental edit.
        fs::write(&included, "pub fn answer() -> u32 { \"not-a-u32\" }\n").unwrap();
        let expected_buf = cwd_spelling(&included);
        let expected_path = expected_buf.to_str().unwrap();
        let expected_norm = norm_slashes(expected_path);
        let expected_rel = "./src/included.rs";

        // 1. Rendered stderr must show a valid relative or real path and never `/forge-workspace`.
        let human = sandbox.forge(&ws, &["build"], &env);
        assert!(!human.status.success(), "{label}: expected warm compile error");
        let human_stderr = String::from_utf8_lossy(&human.stderr);
        let human_norm = norm_slashes(&human_stderr);
        assert!(
            human_norm.contains(expected_rel) || human_norm.contains(&expected_norm),
            "{label}: expected `{expected_rel}` or `{expected_path}` in rendered stderr:\n{human_stderr}"
        );
        assert!(
            !human_stderr.contains("/forge-workspace"),
            "{label}: `/forge-workspace` leaked in rendered stderr:\n{human_stderr}"
        );

        // 2. JSON diagnostics (`--message-format=json` -> rustc `--error-format=json`)
        //    must report a valid relative or real path in `spans[].file_name` and never `/forge-workspace`.
        let json_out = sandbox.forge(&ws, &["build", "--message-format=json"], &env);
        assert!(!json_out.status.success(), "{label}: expected warm JSON compile error");
        let json_stdout = String::from_utf8_lossy(&json_out.stdout);
        let json_stderr = String::from_utf8_lossy(&json_out.stderr);
        assert!(
            !json_stdout.contains("/forge-workspace"),
            "{label}: `/forge-workspace` leaked in JSON stdout:\n{json_stdout}"
        );
        assert!(
            !json_stderr.contains("/forge-workspace"),
            "{label}: `/forge-workspace` leaked in JSON stderr:\n{json_stderr}"
        );
        let mut saw_included_span = false;
        for line in json_stdout.lines() {
            let Ok(val) = serde_json::from_str::<serde_json::Value>(line) else {
                continue;
            };
            if val.get("reason").and_then(|v| v.as_str()) != Some("compiler-message") {
                continue;
            }
            if let Some(spans) = val.pointer("/message/spans").and_then(|v| v.as_array()) {
                for span in spans {
                    if let Some(file_name) = span.get("file_name").and_then(|v| v.as_str()) {
                        assert!(
                            !file_name.contains("/forge-workspace"),
                            "{label}: `/forge-workspace` leaked in span file_name: {file_name}"
                        );
                        let file_norm = norm_slashes(file_name);
                        if file_norm.ends_with("src/included.rs") {
                            assert!(
                                file_norm == expected_rel || file_norm == expected_norm,
                                "{label}: unexpected span file_name `{file_name}`"
                            );
                            saw_included_span = true;
                        }
                    }
                }
            }
        }
        assert!(
            saw_included_span,
            "{label}: expected JSON span naming `{expected_rel}` or `{expected_path}`, got:\n{json_stdout}"
        );

        // 3. Fix the included file and verify a successful warm edit does not
        //    leave `/forge-workspace` in the emitted `.d` dep-info file, and
        //    for `build.rs` packages retains the cold `.` workspace mapping.
        fs::write(&included, "pub fn answer() -> &'static str { file!() }\n").unwrap();
        let ok = sandbox.forge(&ws, &["build"], &env);
        assert!(ok.status.success(), "{label} warm fix failed:\n{}", String::from_utf8_lossy(&ok.stderr));
        let profile_dir = if external_target {
            target.join("debug")
        } else {
            ws.join("target/debug")
        };
        if with_build_script {
            let rlib = find_hashed_rlib(&profile_dir, "incl_diag").unwrap();
            let data = fs::read(&rlib).unwrap();
            assert!(
                contains_bytes(&data, b"./src/included.rs")
                    || contains_bytes(&data, br".\src/included.rs")
                    || contains_bytes(&data, br".\src\included.rs"),
                "{label}: warm edit with build.rs lost the cold `.` workspace mapping"
            );
            let ws_real = plain_canonical(&ws);
            assert!(
                !contains_bytes(&data, ws.to_str().unwrap().as_bytes())
                    && !contains_bytes(&data, ws_real.to_str().unwrap().as_bytes()),
                "{label}: warm edit with build.rs leaked checkout path into rlib"
            );
        }
        let mut dep_files = Vec::new();
        let mut stack = vec![profile_dir.clone()];
        while let Some(dir) = stack.pop() {
            for entry in fs::read_dir(&dir).into_iter().flatten().flatten() {
                let path = entry.path();
                if path.is_dir() {
                    stack.push(path);
                } else if path.extension().is_some_and(|ext| ext == "d")
                    && path.file_name().is_some_and(|n| n.to_string_lossy().contains("incl_diag"))
                {
                    dep_files.push(path);
                }
            }
        }
        assert!(!dep_files.is_empty(), "{label}: expected dep-info file for incl_diag under {}", profile_dir.display());
        let mut saw_included_dep = false;
        for path in &dep_files {
            let text = fs::read_to_string(path).unwrap();
            assert!(
                !text.contains("/forge-workspace"),
                "{label}: `/forge-workspace` leaked into dep-info {}:\n{text}",
                path.display()
            );
            if norm_slashes(&text).contains(&expected_norm) {
                saw_included_dep = true;
            }
        }
        assert!(
            saw_included_dep,
            "{label}: expected real path `{expected_path}` in dep-info files {dep_files:?}"
        );
    }
}

#[test]
#[cfg(target_os = "macos")]
fn debug_info_with_store_incremental_has_no_checkout_path_leak() {
    let sandbox = Sandbox::new("dwarf-incr");
    let root = sandbox.checkout("ws").canonicalize().unwrap();
    let dwarfdump = dwarfdump_bin();
    let (_, misses) = sandbox.build(&root, &["build", "-p", "base"], &[("FORGE_STORE_INCREMENTAL", "1")]);
    assert!(misses.iter().any(|m| m == &("base".into(), "stored".into())), "{misses:?}");
    let rlib = sandbox.0.join("inspected.rlib");
    fs::copy(find_rlib(&root.join("target/debug"), "base").unwrap(), &rlib).unwrap();
    let inspected = extract_first_object(&rlib);
    let dump = |section: &str| {
        let out = Command::new(&dwarfdump).arg(section).arg(&inspected).output().unwrap();
        assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
        String::from_utf8_lossy(&out.stdout).into_owned()
    };
    let (info, lines) = (dump("--debug-info"), dump("--debug-line"));
    let dirs: BTreeSet<&str> = info.lines().filter_map(|l| l.trim().strip_prefix("DW_AT_comp_dir")).collect();
    assert_eq!(dirs, BTreeSet::from(["\t(\".\")"]), "{info}");
    let root_str = root.to_str().unwrap();
    assert!(!info.contains(root_str) && !lines.contains(root_str), "{root_str}: {info}{lines}");
    assert!(!info.contains("/forge-workspace") && !lines.contains("/forge-workspace"), "{info}{lines}");
}

/// End-to-end verification of zero-config debug paths across worktrees and warm
/// incremental edits:
/// (a) Stored `.rlib` and `.rmeta` artifacts contain zero real-worktree path
///     leaks across `wt1` -> `wt2` and never emit `/forge-workspace`.
/// (b) On macOS, both cold store-hit binaries and warm incremental edits have
///     valid `N_OSO` debug map paths (`nm -pa`), pass `dsymutil` cleanly, and
///     resolve absolute-path breakpoints + `source list` in `lldb` from `wt2`
///     with zero `.lldbinit` and zero `source-map`.
#[test]
#[cfg(unix)]
fn zero_config_debug_paths_across_worktrees_and_warm_edits() {
    let sandbox = Sandbox::new("zero-config-debug");
    let wt1 = sandbox.0.join("wt1");
    let wt2 = sandbox.0.join("wt2");
    let write_debug_ws = |root: &Path| {
        let files = [
            ("Cargo.toml", "[workspace]\nmembers = [\"crates/*\"]\nresolver = \"2\"\n"),
            ("crates/base/Cargo.toml", "[package]\nname = \"base\"\nversion = \"0.1.0\"\nedition = \"2021\"\n"),
            (
                "crates/base/src/lib.rs",
                "#[inline(never)]\npub fn compute(x: i32) -> i32 {\n    let doubled = x * 2; // COLD_BASE_LINE\n    doubled + 1\n}\n",
            ),
            (
                "crates/tool/Cargo.toml",
                "[package]\nname = \"tool\"\nversion = \"0.1.0\"\nedition = \"2021\"\n[dependencies]\nbase = { path = \"../base\" }\n",
            ),
            (
                "crates/tool/src/main.rs",
                "fn main() {\n    let val = base::compute(21); // COLD_MAIN_LINE\n    println!(\"{val}\");\n}\n",
            ),
        ];
        for (rel, body) in files {
            let p = root.join(rel);
            fs::create_dir_all(p.parent().unwrap()).unwrap();
            fs::write(p, body).unwrap();
        }
    };
    write_debug_ws(&wt1);
    write_debug_ws(&wt2);
    let wt1_real = wt1.canonicalize().unwrap();
    let wt2_real = wt2.canonicalize().unwrap();

    // 1. Cold build in wt1 populates the store.
    let (hits1, misses1) = sandbox.build(&wt1, &["build"], &[]);
    assert!(hits1.is_empty(), "{hits1:?}");
    for name in ["base", "tool"] {
        assert!(misses1.iter().any(|m| m == &(name.into(), "stored".into())), "{name}: {misses1:?}");
    }

    // 2. Store hit in wt2.
    let (hits2, misses2) = sandbox.build(&wt2, &["build"], &[]);
    assert!(hits2.is_superset(&set(&["base", "tool"])), "{hits2:?} {misses2:?}");
    assert!(misses2.is_empty(), "{misses2:?}");
    assert_eq!(run(&wt2.join("target/debug/tool")), "43");

    // (a) Verify zero real-worktree path leaks and zero `/forge-workspace` in
    //     both `.rlib` and `.rmeta` artifacts of `base` in `wt2` (layout-agnostic
    //     across both Cargo `deps/` and per-unit `build/<crate>/<hash>/out/`).
    let debug_dir = wt2.join("target/debug");
    let mut checked_rlib = false;
    let mut checked_rmeta = false;
    let mut stack = vec![debug_dir.clone()];
    while let Some(dir) = stack.pop() {
        for entry in fs::read_dir(&dir).unwrap().flatten() {
            let path = entry.path();
            if path.is_dir() {
                if !path.file_name().and_then(|n| n.to_str()).is_some_and(|n| n.starts_with('.')) {
                    stack.push(path);
                }
                continue;
            }
            let name = path.file_name().unwrap().to_string_lossy();
            if !name.starts_with("libbase-") {
                continue;
            }
            let ext = path.extension().and_then(|e| e.to_str());
            if !matches!(ext, Some("rlib" | "rmeta")) {
                continue;
            }
            if ext == Some("rlib") {
                checked_rlib = true;
            } else {
                checked_rmeta = true;
            }
            let data = fs::read(&path).unwrap();
            for forbidden in [
                wt1.to_str().unwrap(),
                wt1_real.to_str().unwrap(),
                wt2.to_str().unwrap(),
                wt2_real.to_str().unwrap(),
                "/forge-workspace",
            ] {
                assert!(
                    !contains_bytes(&data, forbidden.as_bytes()),
                    "forbidden path `{forbidden}` leaked into {}",
                    path.display()
                );
            }
        }
    }
    assert!(checked_rlib, "expected libbase-*.rlib under {}", debug_dir.display());
    assert!(checked_rmeta, "expected libbase-*.rmeta under {}", debug_dir.display());

    // (b) macOS N_OSO, dsymutil, and zero-config lldb breakpoint verification.
    #[cfg(target_os = "macos")]
    {
        let oso_entries = |bin: &Path| -> Vec<String> {
            let out = Command::new("nm").args(["-pa"]).arg(bin).output().unwrap();
            assert!(out.status.success(), "nm failed: {}", String::from_utf8_lossy(&out.stderr));
            String::from_utf8_lossy(&out.stdout)
                .lines()
                .filter(|l| l.contains(" OSO "))
                .filter_map(|l| l.split_whitespace().last())
                .filter(|p| !p.contains("/.rustup/") && !p.contains("/lib/rustlib/"))
                .map(ToOwned::to_owned)
                .collect()
        };

        let check_dsymutil = |cwd: &Path, bin: &Path, dsym_out: &Path| {
            let _ = fs::remove_dir_all(dsym_out);
            let out = Command::new("dsymutil")
                .arg(bin)
                .arg("-o")
                .arg(dsym_out)
                .current_dir(cwd)
                .output()
                .unwrap();
            let stderr = String::from_utf8_lossy(&out.stderr);
            assert!(out.status.success(), "dsymutil failed: {stderr}");
            assert!(
                !stderr.contains("unable to open object file") && !stderr.contains("warning:"),
                "dsymutil emitted warnings for {}:\n{stderr}",
                bin.display()
            );
        };

        let check_lldb = |cwd: &Path, bin: &Path, base_file: &Path, main_file: &Path, expected_base_marker: &str| {
            let out = Command::new("lldb")
                .args([
                    "-b",
                    "--no-lldbinit",
                    "-o",
                    &format!("breakpoint set --file {} --line 3", base_file.display()),
                    "-o",
                    &format!("breakpoint set --file {} --line 2", main_file.display()),
                    "-o",
                    "process launch",
                    "-o",
                    "continue",
                    "-o",
                    "source list",
                    "-o",
                    "continue",
                ])
                .arg(bin)
                .current_dir(cwd)
                .output()
                .unwrap();
            let stdout = String::from_utf8_lossy(&out.stdout);
            let stderr = String::from_utf8_lossy(&out.stderr);
            assert!(out.status.success(), "lldb failed:\nstdout:\n{stdout}\nstderr:\n{stderr}");
            assert!(
                !stdout.contains("no locations (pending)"),
                "lldb left breakpoint unresolved (zero source-map):\n{stdout}\n{stderr}"
            );
            assert!(
                stdout.contains(expected_base_marker),
                "lldb `source list` did not show `{expected_base_marker}`:\n{stdout}\n{stderr}"
            );
        };

        // Cold store-hit binary in wt2: N_OSO entries must start with `target/debug/`.
        let wt2_bin = wt2_real.join("target/debug/tool");
        let cold_osos = oso_entries(&wt2_bin);
        assert!(!cold_osos.is_empty(), "expected workspace N_OSO entries in {}", wt2_bin.display());
        for entry in &cold_osos {
            assert!(
                entry.starts_with("target/debug/"),
                "cold store-hit N_OSO must be relative to workspace root (`target/debug/...`), got: {entry}"
            );
            let obj_path = entry.split('(').next().unwrap();
            assert!(
                wt2_real.join(obj_path).exists(),
                "N_OSO object `{obj_path}` does not exist under {}",
                wt2_real.display()
            );
        }
        check_dsymutil(&wt2_real, Path::new("target/debug/tool"), &sandbox.0.join("cold.dSYM"));
        check_lldb(
            &wt2_real,
            Path::new("target/debug/tool"),
            &wt2_real.join("crates/base/src/lib.rs"),
            &wt2_real.join("crates/tool/src/main.rs"),
            "COLD_BASE_LINE",
        );

        // Custom in-workspace CARGO_TARGET_DIR (`target-alt`) must not collide
        // with `target/`'s N_OSO prefix and must resolve cleanly in dsymutil.
        let alt_target = wt2_real.join("target-alt");
        let (alt_hits, alt_misses) = sandbox.build(
            &wt2_real,
            &["build"],
            &[("CARGO_TARGET_DIR", alt_target.to_str().unwrap())],
        );
        assert!(alt_hits.contains("base"), "library rlib should still hit: {alt_hits:?} {alt_misses:?}");
        assert!(alt_misses.iter().any(|m| m.0 == "tool"), "binary should relink for target-alt N_OSO: {alt_misses:?}");
        let alt_osos = oso_entries(&alt_target.join("debug/tool"));
        assert!(!alt_osos.is_empty());
        for entry in &alt_osos {
            assert!(
                entry.starts_with("target-alt/debug/"),
                "expected `target-alt/debug/...` N_OSO, got: {entry}"
            );
        }
        check_dsymutil(&wt2_real, Path::new("target-alt/debug/tool"), &sandbox.0.join("alt.dSYM"));

        // Warm local incremental edit in wt2: omit `-oso_prefix` so N_OSO holds
        // valid absolute paths debuggable from any CWD, and lldb resolves
        // breakpoints cleanly with zero source-map.
        fs::write(
            wt2_real.join("crates/base/src/lib.rs"),
            "#[inline(never)]\npub fn compute(x: i32) -> i32 {\n    let doubled = x * 3; // WARM_BASE_LINE\n    doubled + 1\n}\n",
        )
        .unwrap();
        fs::write(
            wt2_real.join("crates/tool/src/main.rs"),
            "fn main() {\n    let val = base::compute(21); // WARM_MAIN_LINE\n    println!(\"{val}\");\n}\n",
        )
        .unwrap();
        let (warm_hits, warm_misses) = sandbox.build(&wt2_real, &["build"], &[]);
        assert!(warm_hits.is_empty(), "{warm_hits:?}");
        assert_eq!(names(&warm_misses), set(&["base", "tool"]), "{warm_misses:?}");
        assert!(warm_misses.iter().all(|(_, why)| why == "incremental"), "{warm_misses:?}");
        assert_eq!(run(&wt2_bin), "64");

        let warm_osos = oso_entries(&wt2_bin);
        assert!(!warm_osos.is_empty(), "expected workspace N_OSO entries on warm link");
        let expected_abs_prefix = format!("{}/target/debug/", wt2_real.display());
        for entry in &warm_osos {
            assert!(
                entry.starts_with(&expected_abs_prefix),
                "warm incremental N_OSO should keep valid absolute path under `{expected_abs_prefix}`, got: {entry}"
            );
            let obj_path = entry.split('(').next().unwrap();
            assert!(Path::new(obj_path).exists(), "warm N_OSO object `{obj_path}` does not exist");
        }
        // Absolute N_OSO works in dsymutil even from outside wt2!
        check_dsymutil(&sandbox.0, &wt2_bin, &sandbox.0.join("warm.dSYM"));
        check_lldb(
            &wt2_real,
            Path::new("target/debug/tool"),
            &wt2_real.join("crates/base/src/lib.rs"),
            &wt2_real.join("crates/tool/src/main.rs"),
            "WARM_BASE_LINE",
        );
    }
}

/// The files of dumped line tables, as their whole paths.
#[cfg(target_os = "macos")]
fn table_files(dump: &str) -> Vec<String> {
    let quoted = |l: &str| l.split('"').nth(1).unwrap_or_default().to_owned();
    let (mut dirs, mut files, mut name) = (Vec::new(), Vec::new(), String::new());
    for line in dump.lines().map(str::trim) {
        if line.starts_with("debug_line[") {
            // Before DWARF 5, directory 0 is the compilation directory (`.`).
            dirs = vec![(0, String::new())];
        } else if let Some(rest) = line.strip_prefix("include_directories[") {
            let index: usize = rest.split(']').next().unwrap().trim().parse().unwrap();
            dirs.retain(|(i, _)| *i != index);
            dirs.push((index, quoted(line)));
        } else if line.starts_with("name:") {
            name = quoted(line);
        } else if let Some(index) = line.strip_prefix("dir_index:") {
            let index: usize = index.trim().parse().unwrap();
            let dir = dirs.iter().find(|(i, _)| *i == index).map_or("", |(_, d)| d);
            let joined = if dir.is_empty() || dir == "." {
                name.clone()
            } else {
                Path::new(dir).join(&name).to_str().unwrap().to_owned()
            };
            files.push(joined.strip_prefix("./").unwrap_or(&joined).to_owned());
        }
    }
    files
}
