//! Caching around impure proc-macros, without configuration. Needs the
//! plugin of this tree, named by `FORGE_BACKEND` (a release build: a debug
//! plugin verifies its IR and keeps no backend records); skipped without it.
//!
//! 1. A crate that runs an impure macro (one that writes files) is compiled
//!    by every build, and the macro runs every time. When it expands to the
//!    same code, the backend takes the optimized object from a
//!    self-contained local record instead of optimizing again; when it
//!    expands differently, or the record is damaged or gone, the crate is
//!    compiled from scratch and the program sees the new code.
//! 2. A crate that can see such a macro (an unused dependency on it, direct
//!    or through a library that re-exports it) but in which rustc loads no
//!    host dylib is stored whole (the dylib guard), and taken from the store
//!    by the next build. Once it uses the macro, or anything of the library
//!    that re-exports it, it is compiled again every time.
#![cfg(unix)]

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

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

fn backend() -> Option<PathBuf> {
    std::env::var_os("FORGE_BACKEND").map(PathBuf::from).filter(|p| p.is_file())
}

const WRITER_MAC: &str = r#"extern crate proc_macro;
use proc_macro::TokenStream;
use std::path::PathBuf;

/// Adds a line to a file each time it runs (crates that use it may compile
/// at the same time), and expands to `TEST_MACRO_VALUE`.
#[proc_macro]
pub fn emit(_input: TokenStream) -> TokenStream {
    use std::io::Write;
    let counter = PathBuf::from(std::env::var("TEST_COUNTER_FILE").expect("TEST_COUNTER_FILE"));
    if let Some(dir) = counter.parent() {
        std::fs::create_dir_all(dir).expect("create the counter's directory");
    }
    let mut file = std::fs::OpenOptions::new().create(true).append(true).open(&counter).expect("open the counter");
    file.write_all(b"run\n").expect("count the run");
    let value: u64 = std::env::var("TEST_MACRO_VALUE").ok().and_then(|v| v.parse().ok()).unwrap_or(7);
    format!("pub const VALUE: u64 = {value};").parse().unwrap()
}
"#;

/// `#[inline(never)]` keeps each function in its own crate's code: rustc
/// compiles a small function where it is called, which leaves nothing for
/// the backend of the crate that defines it.
const QUIET: &str = "#[inline(never)]\npub fn quiet() -> u64 {\n    42\n}\n";

fn package(name: &str, deps: &str, extra: &str) -> String {
    format!("[package]\nname = \"{name}\"\nversion = \"0.1.0\"\nedition = \"2021\"\n{extra}\n[dependencies]\n{deps}")
}

struct Sandbox {
    dir: PathBuf,
    plugin: PathBuf,
}

impl Sandbox {
    fn new(name: &str, plugin: PathBuf) -> Sandbox {
        let dir = std::env::temp_dir().join(format!("forge-zero-config-{name}-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let ws = dir.join("ws");
        let files: &[(&str, String)] = &[
            ("Cargo.toml", "[workspace]\nmembers = [\"writer_mac\", \"app\", \"show\", \"quiet\", \"wrapper_lib\", \"quiet2\"]\nresolver = \"2\"\n".into()),
            ("writer_mac/Cargo.toml", package("writer_mac", "", "[lib]\nproc-macro = true\n")),
            ("writer_mac/src/lib.rs", WRITER_MAC.into()),
            ("app/Cargo.toml", package("app", "writer_mac = { path = \"../writer_mac\" }\n", "")),
            (
                "app/src/lib.rs",
                "writer_mac::emit!();\npub fn mix(xs: &[u64]) -> u64 {\n    xs.iter().fold(VALUE, |acc, x| acc.rotate_left(5) ^ x.wrapping_mul(0x9e37_79b9_7f4a_7c15))\n}\n".into(),
            ),
            ("show/Cargo.toml", package("show", "app = { path = \"../app\" }\n", "")),
            ("show/src/main.rs", "fn main() {\n    println!(\"{} {}\", app::VALUE, app::mix(&[1, 2, 3]));\n}\n".into()),
            ("quiet/Cargo.toml", package("quiet", "writer_mac = { path = \"../writer_mac\" }\n", "")),
            ("quiet/src/lib.rs", QUIET.into()),
            ("wrapper_lib/Cargo.toml", package("wrapper_lib", "writer_mac = { path = \"../writer_mac\" }\n", "")),
            ("wrapper_lib/src/lib.rs", "pub use writer_mac::emit;\n#[inline(never)]\npub fn runtime() -> u64 {\n    3\n}\n".into()),
            ("quiet2/Cargo.toml", package("quiet2", "wrapper_lib = { path = \"../wrapper_lib\" }\n", "")),
            ("quiet2/src/lib.rs", "#[inline(never)]\npub fn quiet2() -> u64 {\n    5\n}\n".into()),
        ];
        for (file, text) in files {
            let path = ws.join(file);
            fs::create_dir_all(path.parent().unwrap()).unwrap();
            fs::write(path, text).unwrap();
        }
        Sandbox { dir, plugin }
    }

    fn ws(&self) -> PathBuf {
        self.dir.join("ws")
    }

    fn runs(&self) -> u64 {
        fs::read_to_string(self.dir.join("counter.txt")).map_or(0, |s| s.lines().count() as u64)
    }

    /// `forge build --release` into the fresh target directory `target`,
    /// with the macro expanding to `value`: its stderr, after checking that
    /// it succeeded. `FORGE_VERBOSE` lists every unit (`forge:   hit app`).
    fn build(&self, target: &str, value: u64, extra: &[&str]) -> String {
        let mut cmd = Command::new(env!("CARGO_BIN_EXE_forge"));
        for (name, _) in std::env::vars_os() {
            let name = name.to_string_lossy().into_owned();
            let ours = ["CARGO", "RUST", "FORGE_", "__FORGE_"].iter().any(|p| name.starts_with(p));
            if ours && !matches!(name.as_str(), "CARGO_HOME" | "RUSTUP_HOME") {
                cmd.env_remove(name);
            }
        }
        cmd.env_remove("CI");
        cmd.args(["build", "--release", "--offline"]).args(extra).current_dir(self.ws());
        cmd.env("FORGE_BACKEND", &self.plugin)
            .env("FORGE_CARGO", env!("CARGO"))
            .env("FORGE_RUSTC", toolchain_rustc())
            .env("FORGE_HOME", self.dir.join("home"))
            .env("FORGE_STORE", self.dir.join("store"))
            .env("CARGO_TARGET_DIR", self.dir.join(target))
            .env("FORGE_SCHEDULER", "0")
            .env("FORGE_NATIVE_CACHE", "0")
            .env("FORGE_VERBOSE", "1")
            .env("CARGO_NET_OFFLINE", "true")
            .env("CARGO_INCREMENTAL", "0")
            .env("TEST_COUNTER_FILE", self.dir.join("counter.txt"))
            .env("TEST_MACRO_VALUE", value.to_string());
        let out = cmd.output().unwrap();
        let stderr = String::from_utf8_lossy(&out.stderr).into_owned();
        assert!(out.status.success(), "{stderr}");
        stderr
    }

    /// What the program built into `target` prints.
    fn show(&self, target: &str) -> String {
        let out = Command::new(self.dir.join(target).join("release/show")).output().unwrap();
        assert!(out.status.success());
        String::from_utf8_lossy(&out.stdout).trim().to_owned()
    }

    /// The backend's self-contained local records.
    fn local_records(&self) -> Vec<PathBuf> {
        let dir = self.dir.join("store/v2/lto/libraries");
        let mut records: Vec<PathBuf> = fs::read_dir(dir)
            .into_iter()
            .flatten()
            .flatten()
            .map(|e| e.path())
            .filter(|p| p.extension().is_some_and(|e| e == "local"))
            .collect();
        records.sort();
        records
    }
}

impl Drop for Sandbox {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.dir);
    }
}

/// `FORGE_VERBOSE` lines of `krate` of kind `kind` (`hit`, `miss`,
/// `backend-reuse`).
fn unit_lines<'a>(stderr: &'a str, kind: &str, krate: &str) -> Vec<&'a str> {
    let prefix = format!("forge:   {kind} {krate} ");
    stderr.lines().filter(|l| l.starts_with(&prefix)).collect()
}

fn reused(stderr: &str, krate: &str) -> bool {
    !unit_lines(stderr, "backend-reuse", krate).is_empty()
}

/// What `mix(&[1, 2, 3])` returns with `VALUE = value`.
fn expected(value: u64) -> String {
    let mix = [1u64, 2, 3].iter().fold(value, |acc, x| acc.rotate_left(5) ^ x.wrapping_mul(0x9e37_79b9_7f4a_7c15));
    format!("{value} {mix}")
}

#[test]
fn impure_macro_crate_reuses_backend_code_from_a_local_record() {
    let Some(plugin) = backend() else {
        eprintln!("skipped: FORGE_BACKEND is not set");
        return;
    };
    let s = Sandbox::new("backend-reuse", plugin);

    // Cold: the macro runs, `app` is not stored, and the backend keeps a
    // local record of its optimized code.
    let cold = s.build("t1", 7, &[]);
    assert_eq!(s.runs(), 1);
    assert_eq!(s.show("t1"), expected(7));
    assert!(!unit_lines(&cold, "miss", "app").is_empty() && !reused(&cold, "app"), "{cold}");
    assert!(unit_lines(&cold, "miss", "app")[0].contains("loads impure proc-macro"), "{cold}");
    assert!(!s.local_records().is_empty(), "no local record: {cold}");

    // A new target directory, and no stored unit for `app`: the macro runs
    // again, and the optimizer does not.
    let warm = s.build("t2", 7, &[]);
    assert_eq!(s.runs(), 2, "the impure macro did not run again: {warm}");
    assert!(unit_lines(&warm, "hit", "app").is_empty(), "{warm}");
    assert!(reused(&warm, "app"), "no backend reuse: {warm}");
    assert!(warm.contains("compiled unit") && warm.contains("reused optimized code"), "{warm}");
    assert_eq!(s.show("t2"), expected(7));

    // The macro expands to other code: other IR, compiled from scratch.
    let changed = s.build("t3", 9, &[]);
    assert_eq!(s.runs(), 3);
    assert!(!reused(&changed, "app"), "reused the old expansion: {changed}");
    assert_eq!(s.show("t3"), expected(9));
    let again = s.build("t4", 9, &[]);
    assert_eq!(s.runs(), 4);
    assert!(reused(&again, "app"), "{again}");
    assert_eq!(s.show("t4"), expected(9));

    // Damaged, cut short or gone: compiled again, with the right code, and
    // the record written anew.
    type Damage = fn(&Path);
    let damages: [(&str, Damage); 3] = [
        ("flipped", |p| {
            let mut bytes = fs::read(p).unwrap();
            let at = bytes.len() / 2;
            bytes[at] ^= 0xff;
            fs::write(p, bytes).unwrap();
        }),
        ("truncated", |p| {
            let bytes = fs::read(p).unwrap();
            fs::write(p, &bytes[..bytes.len() / 2]).unwrap();
        }),
        ("removed", |p| fs::remove_file(p).unwrap()),
    ];
    for (i, (what, damage)) in damages.iter().enumerate() {
        for record in s.local_records() {
            damage(&record);
        }
        let target = format!("damaged{i}");
        let runs = s.runs();
        let rebuilt = s.build(&target, 9, &[]);
        assert_eq!(s.runs(), runs + 1);
        assert!(!reused(&rebuilt, "app"), "{what} record reused: {rebuilt}");
        assert!(!rebuilt.contains("panicked"), "{rebuilt}");
        assert_eq!(s.show(&target), expected(9), "{what}");
        let healed = s.build(&format!("healed{i}"), 9, &[]);
        assert!(reused(&healed, "app"), "{what} record not written again: {healed}");
    }
}

#[test]
fn crate_that_loads_no_dylib_is_stored_whole_under_the_guard() {
    let Some(plugin) = backend() else {
        eprintln!("skipped: FORGE_BACKEND is not set");
        return;
    };
    let s = Sandbox::new("guard", plugin);

    // `quiet` has an unused dependency on the impure macro, `quiet2` one on
    // a library that re-exports it: rustc loads no dylib for either, and
    // both are stored. `app` runs the macro; `wrapper_lib` loads it.
    let first = s.build("t1", 7, &[]);
    for krate in ["quiet", "quiet2"] {
        let miss = unit_lines(&first, "miss", krate);
        assert!(miss.len() == 1 && miss[0].ends_with(" stored"), "{krate} not stored: {first}");
    }
    for krate in ["app", "wrapper_lib"] {
        let miss = unit_lines(&first, "miss", krate);
        assert!(miss.len() == 1 && miss[0].ends_with("loads impure proc-macro (rustc loaded a host dylib)"), "{krate}: {first}");
    }
    assert_eq!(s.runs(), 1);

    // A new target directory: both come from the store, rustc never runs
    // for them. `app` still runs its macro.
    let second = s.build("t2", 7, &[]);
    for krate in ["quiet", "quiet2"] {
        assert_eq!(unit_lines(&second, "hit", krate).len(), 1, "{krate} not taken from the store: {second}");
        assert!(unit_lines(&second, "miss", krate).is_empty(), "{second}");
    }
    assert!(unit_lines(&second, "hit", "app").is_empty(), "{second}");
    assert_eq!(s.runs(), 2);

    // Now `quiet` uses the macro and `quiet2` a function of the library
    // that re-exports it: rustc loads the dylib, the guard says so, and
    // neither is stored. The backend still reuses their code next time.
    fs::write(s.ws().join("quiet/src/lib.rs"), "writer_mac::emit!();\n#[inline(never)]\npub fn quiet() -> u64 {\n    VALUE + 1\n}\n").unwrap();
    fs::write(s.ws().join("quiet2/src/lib.rs"), "#[inline(never)]\npub fn quiet2() -> u64 {\n    wrapper_lib::runtime() + 2\n}\n").unwrap();
    let using = s.build("t3", 7, &[]);
    for krate in ["quiet", "quiet2"] {
        let miss = unit_lines(&using, "miss", krate);
        assert!(miss.len() == 1 && miss[0].ends_with("loads impure proc-macro (rustc loaded a host dylib)"), "{krate}: {using}");
        assert!(!reused(&using, krate), "{krate}: reused the code of its old source: {using}");
    }
    assert_eq!(s.runs(), 4, "app and quiet both run the macro: {using}");
    let next = s.build("t4", 7, &[]);
    for krate in ["quiet", "quiet2"] {
        assert!(unit_lines(&next, "hit", krate).is_empty(), "{krate} taken from the store: {next}");
        assert!(reused(&next, krate), "{krate}: no backend reuse: {next}");
    }
    assert_eq!(s.runs(), 6);

    // Back to not using it: taken from the store again (the earlier entry).
    fs::write(s.ws().join("quiet/src/lib.rs"), QUIET).unwrap();
    let back = s.build("t5", 7, &[]);
    assert_eq!(unit_lines(&back, "hit", "quiet").len(), 1, "{back}");

    // LLVM gives no such proof: the unit is not stored.
    let llvm = s.build("t6", 7, &["--llvm"]);
    let miss = unit_lines(&llvm, "miss", "quiet");
    assert!(miss.len() == 1 && miss[0].ends_with("loads impure proc-macro"), "{llvm}");
}
