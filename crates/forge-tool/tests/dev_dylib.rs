//! End-to-end integration tests for `FORGE_DEV_DYLIB=1` (Track 2B).
//!
//! Runs real `forge build` / `forge test` invocations on native Linux GNU and
//! macOS hosts, comparing static vs `FORGE_DEV_DYLIB=1` execution across:
//! 1. Singleton address identity (`OnceLock` static pointer equality across exe,
//!    workspace lib, and transitive third-party dep).
//! 2. `TypeId` equality across the dylib/exe boundary.
//! 3. `thread_local!` state in a third-party dependency.
//! 4. Unwinding a panic thrown in a dependency callback and caught in the exe.
//! 5. Deny-listed crate (`linkme`) automatic fallback to a static link with a
//!    diagnostic note.
//! 6. Editing a workspace library and rebuilding multiple binaries and test
//!    harnesses reuses the cached `libforge_devdeps-*.{so,dylib}` without
//!    rebuilding it, while keeping `[patch]`/local path deps outside the dylib.
//! 7. Default-off guarantee: zero `.forge-graph` sidecars and zero dev dylibs
//!    when `FORGE_DEV_DYLIB` is unset.

#![cfg(any(target_os = "linux", target_os = "macos"))]

use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, SystemTime};

const FORGE: &str = env!("CARGO_BIN_EXE_forge");

static NEXT_ID: AtomicUsize = AtomicUsize::new(0);

fn toolchain_rustc() -> PathBuf {
    if let Some(rustc) = option_env!("RUSTC") {
        let p = PathBuf::from(rustc);
        if p.is_file() {
            return p;
        }
    }
    let exe = "rustc";
    let sibling = Path::new(env!("CARGO")).parent().unwrap().join(exe);
    if sibling.is_file() { sibling } else { PathBuf::from(exe) }
}

fn find_matching_backend() -> Option<PathBuf> {
    if let Some(p) = std::env::var_os("FORGE_BACKEND") {
        let p = PathBuf::from(p);
        if p.is_file() {
            return Some(p);
        }
    }
    let home = std::env::var_os("HOME")?;
    let plugin_name = if cfg!(target_os = "macos") {
        "librustc_codegen_forge.dylib"
    } else {
        "librustc_codegen_forge.so"
    };
    let out = Command::new(toolchain_rustc()).arg("-vV").output().ok()?;
    if !out.status.success() {
        return None;
    }
    let current = String::from_utf8_lossy(&out.stdout);
    fn field<'a>(s: &'a str, name: &str) -> Option<&'a str> {
        s.lines().find_map(|l| l.strip_prefix(name)).map(str::trim)
    }
    let matches_rustc = |candidate: &Path| -> bool {
        if !candidate.is_file() {
            return false;
        }
        let Ok(recorded) = fs::read_to_string(candidate.with_extension("rustc-version")) else {
            return false;
        };
        let same = |name| field(&recorded, name).is_some() && field(&recorded, name) == field(&current, name);
        same("commit-hash: ") && same("host: ")
    };
    let backend_dir = PathBuf::from(home).join(".forge/backend");
    let direct = backend_dir.join(plugin_name);
    if matches_rustc(&direct) {
        return Some(direct);
    }
    for entry in fs::read_dir(&backend_dir).ok()?.flatten() {
        let candidate = entry.path().join(plugin_name);
        if matches_rustc(&candidate) {
            return Some(candidate);
        }
    }
    None
}

fn rustc_is_nightly() -> bool {
    Command::new(toolchain_rustc())
        .arg("-vV")
        .output()
        .ok()
        .is_some_and(|o| String::from_utf8_lossy(&o.stdout).contains("-nightly"))
}

fn temp_dir(tag: &str) -> PathBuf {
    let id = NEXT_ID.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!("forge-dev-dylib-e2e-{}-{}-{tag}", std::process::id(), id));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    dir
}

struct Guard(PathBuf);
impl Drop for Guard {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn dylib_ext() -> &'static str {
    if cfg!(target_os = "macos") { "dylib" } else { "so" }
}

fn binary_linked_libraries(bin: &Path) -> String {
    let out = if cfg!(target_os = "macos") {
        Command::new("otool").arg("-L").arg(bin).output().expect("otool -L")
    } else {
        Command::new("ldd").arg(bin).output().expect("ldd")
    };
    assert!(
        out.status.success(),
        "inspecting dynamic libraries of {} failed: {}",
        bin.display(),
        String::from_utf8_lossy(&out.stderr)
    );
    String::from_utf8_lossy(&out.stdout).into_owned()
}

fn find_dev_dylibs(deps_dir: &Path) -> Vec<PathBuf> {
    let ext = dylib_ext();
    let Ok(rd) = fs::read_dir(deps_dir) else {
        return Vec::new();
    };
    let mut found: Vec<PathBuf> = rd
        .flatten()
        .map(|e| e.path())
        .filter(|p| {
            p.is_file()
                && p.file_name()
                    .and_then(|n| n.to_str())
                    .is_some_and(|n| n.starts_with("libforge_devdeps-") && n.ends_with(&format!(".{ext}")))
        })
        .collect();
    found.sort();
    found
}

fn find_graph_files(profile_dir: &Path) -> Vec<PathBuf> {
    fn walk(dir: &Path, out: &mut Vec<PathBuf>) {
        let Ok(rd) = fs::read_dir(dir) else { return };
        for entry in rd.flatten() {
            let p = entry.path();
            if p.is_dir() {
                walk(&p, out);
            } else if p.file_name().and_then(|n| n.to_str()).is_some_and(|n| n.ends_with(".forge-graph")) {
                out.push(p);
            }
        }
    }
    let mut found = Vec::new();
    walk(profile_dir, &mut found);
    found.sort();
    found
}

fn find_test_binaries(profile_dir: &Path) -> Vec<PathBuf> {
    fn walk(dir: &Path, out: &mut Vec<PathBuf>) {
        let Ok(rd) = fs::read_dir(dir) else { return };
        for entry in rd.flatten() {
            let p = entry.path();
            if p.is_dir() {
                let name = p.file_name().and_then(|n| n.to_str()).unwrap_or("");
                if name != "incremental" && name != ".forge-ids" && name != "fingerprint" {
                    walk(&p, out);
                }
            } else if p.is_file()
                && p.extension().is_none()
                && p.file_name()
                    .and_then(|n| n.to_str())
                    .is_some_and(|n| n.starts_with("t1-") || n.starts_with("t2-"))
            {
                out.push(p);
            }
        }
    }
    let mut found = Vec::new();
    walk(profile_dir, &mut found);
    found.sort();
    found
}

fn run_forge(
    ws: &Path,
    forge_home: &Path,
    cargo_home: &Path,
    backend: Option<&Path>,
    dev_dylib: Option<&str>,
    args: &[&str],
) -> Output {
    let mut cmd = Command::new(FORGE);
    cmd.current_dir(ws)
        .args(args)
        .env("FORGE_HOME", forge_home)
        .env("FORGE_STORE", forge_home.join("store"))
        .env("CARGO_HOME", cargo_home)
        .env("FORGE_SCHEDULER", "0")
        .env_remove("FORGE_DEV_DYLIB")
        .env_remove("__FORGE_DEV_DYLIB")
        .env_remove("FORGE_BACKEND")
        .env_remove("CARGO_TARGET_DIR")
        .env_remove("RUSTFLAGS")
        .env_remove("CARGO_ENCODED_RUSTFLAGS")
        .env_remove("RUSTC_BOOTSTRAP");
    if let Some(b) = backend {
        cmd.env("FORGE_BACKEND", b);
    } else {
        cmd.arg("--llvm");
    }
    if let Some(val) = dev_dylib {
        cmd.env("FORGE_DEV_DYLIB", val);
    }
    let out = cmd.output().expect("spawn forge");
    assert!(
        out.status.success(),
        "forge {:?} failed (status={:?})\nstdout:\n{}\nstderr:\n{}",
        args,
        out.status.code(),
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    out
}

fn write_crate(dir: &Path, cargo_toml: &str, lib_rs: &str) {
    fs::create_dir_all(dir.join("src")).unwrap();
    fs::write(dir.join("Cargo.toml"), cargo_toml).unwrap();
    fs::write(dir.join("src/lib.rs"), lib_rs).unwrap();
}

#[test]
fn dev_dylib_end_to_end_semantics_cache_reuse_and_default_off() {
    let backend = find_matching_backend();
    if backend.is_none() && !rustc_is_nightly() {
        eprintln!("skipping e2e dev_dylib test: neither matching Forge backend nor nightly rustc available");
        return;
    }

    let root = Guard(temp_dir("semantics"));
    let dir = &root.0;
    let forge_home = dir.join("forge-home");
    let cargo_home = dir.join("cargo-home");
    let reg = cargo_home.join("registry/src/test-registry");
    let patch_dir = dir.join("local-patch-dep");
    let ws = dir.join("ws");

    // Third-party crate `dep_a`: holds OnceLock singleton, TypeId marker, thread_local!, and panic helper.
    let dep_a = reg.join("dep_a-0.1.0");
    write_crate(
        &dep_a,
        r#"[package]
name = "dep_a"
version = "0.1.0"
edition = "2021"
"#,
        r#"use std::any::TypeId;
use std::cell::Cell;
use std::sync::OnceLock;

pub static SINGLETON: OnceLock<u64> = OnceLock::new();

pub struct Marker;

pub fn singleton_ptr() -> usize {
    let _ = SINGLETON.get_or_init(|| 1337);
    (&SINGLETON as *const OnceLock<u64>) as usize
}

pub fn marker_type_id() -> TypeId {
    TypeId::of::<Marker>()
}

thread_local! {
    static COUNTER: Cell<u32> = const { Cell::new(10) };
}

pub fn bump_tls() -> u32 {
    COUNTER.with(|c| {
        let next = c.get() + 1;
        c.set(next);
        next
    })
}

pub fn invoke_and_panic(msg: &'static str) -> ! {
    panic!("{msg}");
}
"#,
    );

    // Third-party crate `dep_b` -> depends on `dep_a`.
    let dep_b = reg.join("dep_b-0.1.0");
    write_crate(
        &dep_b,
        &format!(
            r#"[package]
name = "dep_b"
version = "0.1.0"
edition = "2021"

[dependencies]
dep_a = {{ path = {:?} }}
"#,
            dep_a
        ),
        r#"pub fn singleton_ptr_via_b() -> usize {
    dep_a::singleton_ptr()
}

pub fn run_callback_panic() -> ! {
    dep_a::invoke_and_panic("boom-across-dylib")
}
"#,
    );

    // Local non-registry path dependency outside the workspace (simulates a `[patch]` path dep):
    // must NOT be classified as third-party.
    write_crate(
        &patch_dir,
        r#"[package]
name = "local_patch"
version = "0.1.0"
edition = "2021"
"#,
        r#"pub fn tag() -> &'static str {
    "local-patch-v1"
}
"#,
    );

    // Workspace with `ws_lib` + `app` (2 bins + 2 integration tests).
    fs::create_dir_all(ws.join("ws_lib/src")).unwrap();
    fs::create_dir_all(ws.join("app/src/bin")).unwrap();
    fs::create_dir_all(ws.join("app/tests")).unwrap();
    fs::write(
        ws.join("Cargo.toml"),
        r#"[workspace]
members = ["ws_lib", "app"]
resolver = "2"
"#,
    )
    .unwrap();
    fs::write(
        ws.join("ws_lib/Cargo.toml"),
        format!(
            r#"[package]
name = "ws_lib"
version = "0.1.0"
edition = "2021"

[dependencies]
dep_a = {{ path = {:?} }}
dep_b = {{ path = {:?} }}
local_patch = {{ path = {:?} }}
"#,
            dep_a, dep_b, patch_dir
        ),
    )
    .unwrap();
    let ws_lib_src = |ver: u32| {
        format!(
            r#"use std::any::TypeId;

pub fn version() -> u32 {{
    {ver}
}}

pub fn check_all() -> String {{
    let p_a = dep_a::singleton_ptr();
    let p_b = dep_b::singleton_ptr_via_b();
    let p_direct = (&dep_a::SINGLETON as *const std::sync::OnceLock<u64>) as usize;
    let singleton_same = p_a == p_b && p_a == p_direct;
    let singleton_val = *dep_a::SINGLETON.get().unwrap();
    let tid_same = dep_a::marker_type_id() == TypeId::of::<dep_a::Marker>();
    let tls_main_1 = dep_a::bump_tls();
    let tls_main_2 = dep_a::bump_tls();
    let tls_other_thread = std::thread::spawn(|| dep_a::bump_tls()).join().unwrap();
    let caught = std::panic::catch_unwind(|| dep_b::run_callback_panic());
    let panic_msg = caught
        .err()
        .and_then(|p| p.downcast_ref::<String>().cloned().or_else(|| p.downcast_ref::<&str>().map(|s| (*s).to_string())))
        .unwrap_or_default();
    format!(
        "v={{}} singleton={{singleton_same}}:{{singleton_val}} tid={{tid_same}} tls={{tls_main_1}},{{tls_main_2}},{{tls_other_thread}} panic={{panic_msg}} patch={{}}",
        version(),
        local_patch::tag(),
    )
}}
"#
        )
    };
    fs::write(ws.join("ws_lib/src/lib.rs"), ws_lib_src(1)).unwrap();

    fs::write(
        ws.join("app/Cargo.toml"),
        format!(
            r#"[package]
name = "app"
version = "0.1.0"
edition = "2021"

[dependencies]
ws_lib = {{ path = "../ws_lib" }}
dep_a = {{ path = {:?} }}
"#,
            dep_a
        ),
    )
    .unwrap();
    fs::write(
        ws.join("app/src/bin/bin_one.rs"),
        r#"fn main() {
    let direct_ptr = (&dep_a::SINGLETON as *const std::sync::OnceLock<u64>) as usize;
    let summary = ws_lib::check_all();
    assert_eq!(direct_ptr, dep_a::singleton_ptr());
    assert_eq!(dep_a::marker_type_id(), std::any::TypeId::of::<dep_a::Marker>());
    println!("bin_one:{summary}");
}
"#,
    )
    .unwrap();
    fs::write(
        ws.join("app/src/bin/bin_two.rs"),
        r#"fn main() {
    println!("bin_two:{}", ws_lib::check_all());
}
"#,
    )
    .unwrap();
    fs::write(
        ws.join("app/tests/t1.rs"),
        r#"#[test]
fn integration_one() {
    let summary = ws_lib::check_all();
    assert!(summary.contains("singleton=true:1337"), "{summary}");
    assert!(summary.contains("tid=true"), "{summary}");
    assert!(summary.contains("tls=11,12,11"), "{summary}");
    assert!(summary.contains("panic=boom-across-dylib"), "{summary}");
    assert!(summary.contains("patch=local-patch-v1"), "{summary}");
}
"#,
    )
    .unwrap();
    // `t2` must use symbols of the third-party deps too: with only
    // `ws_lib::version()`, GNU ld's `--as-needed` drops the `DT_NEEDED` entry
    // for `libforge_devdeps` on Linux.
    fs::write(
        ws.join("app/tests/t2.rs"),
        r#"#[test]
fn integration_two() {
    assert_eq!(ws_lib::version(), 2);
    let direct_ptr = (&dep_a::SINGLETON as *const std::sync::OnceLock<u64>) as usize;
    assert_eq!(direct_ptr, dep_a::singleton_ptr());
    let summary = ws_lib::check_all();
    assert!(summary.contains("singleton=true:1337"), "{summary}");
}
"#,
    )
    .unwrap();

    let profile_dir = ws.join("target/debug");
    let deps_dir = profile_dir.join("deps");

    // 1. Default OFF: build statically without `FORGE_DEV_DYLIB`.
    run_forge(&ws, &forge_home, &cargo_home, backend.as_deref(), None, &["build", "--bins"]);
    assert!(find_dev_dylibs(&deps_dir).is_empty(), "default OFF must not build any dev dylib");
    assert!(find_graph_files(&profile_dir).is_empty(), "default OFF must not write .forge-graph files");

    let bin_one = ws.join("target/debug/bin_one");
    let bin_two = ws.join("target/debug/bin_two");
    assert!(!binary_linked_libraries(&bin_one).contains("libforge_devdeps-"));
    let static_out_1 = Command::new(&bin_one).output().expect("run static bin_one");
    assert!(static_out_1.status.success());
    let static_stdout_1 = String::from_utf8_lossy(&static_out_1.stdout).into_owned();
    assert!(static_stdout_1.contains("v=1 singleton=true:1337 tid=true tls=11,12,11 panic=boom-across-dylib patch=local-patch-v1"), "{static_stdout_1}");

    // 2. Enable `FORGE_DEV_DYLIB=1`: Cargo reruns target units (rlibs hit store & write `.forge-graph`),
    //    builds ONE cached `libforge_devdeps-<hash>.{dylib,so}`, and links both binaries against it.
    let out2 = run_forge(&ws, &forge_home, &cargo_home, backend.as_deref(), Some("1"), &["build", "--bins"]);
    let dylibs = find_dev_dylibs(&deps_dir);
    assert_eq!(
        dylibs.len(),
        1,
        "expected exactly 1 cached dev dylib, found {dylibs:?}\ngraphs: {:?}\nstderr:\n{}",
        find_graph_files(&profile_dir),
        String::from_utf8_lossy(&out2.stderr)
    );
    let dylib_path = dylibs[0].clone();
    let dylib_name = dylib_path.file_name().unwrap().to_string_lossy().into_owned();
    let dylib_md_before = fs::metadata(&dylib_path).unwrap();
    let dylib_mtime_before: SystemTime = dylib_md_before.modified().unwrap();
    #[cfg(unix)]
    let dylib_ino_before = std::os::unix::fs::MetadataExt::ino(&dylib_md_before);

    // Verify `local_patch` was NOT classified as third-party in its `.forge-graph`.
    let patch_graphs: Vec<_> = find_graph_files(&profile_dir)
        .into_iter()
        .filter(|p| p.file_name().unwrap().to_string_lossy().contains("liblocal_patch-"))
        .collect();
    assert!(!patch_graphs.is_empty(), "expected .forge-graph for local_patch");
    for g in &patch_graphs {
        let text = fs::read_to_string(g).unwrap();
        assert!(text.contains("third_party\t0\n"), "local_patch must not be third_party: {text}");
    }

    // Verify BOTH binaries actually link `libforge_devdeps-*` and produce identical output to static!
    for bin in [&bin_one, &bin_two] {
        let libs = binary_linked_libraries(bin);
        assert!(
            libs.contains(&dylib_name),
            "expected {} to dynamically link {dylib_name}, got:\n{libs}",
            bin.display()
        );
    }
    let dylib_out_1 = Command::new(&bin_one).output().expect("run dylib bin_one");
    assert!(
        dylib_out_1.status.success(),
        "dylib bin_one failed: {}",
        String::from_utf8_lossy(&dylib_out_1.stderr)
    );
    let dylib_stdout_1 = String::from_utf8_lossy(&dylib_out_1.stdout).into_owned();
    assert_eq!(dylib_stdout_1, static_stdout_1, "static vs dev-dylib output must be identical");

    // 3. Edit workspace lib (`ws_lib` version 1 -> 2), rebuild BOTH binaries AND run BOTH integration tests!
    //    Verify the cached `libforge_devdeps-*` is reused without rebuilding (same path, inode, mtime)!
    std::thread::sleep(Duration::from_millis(50));
    fs::write(ws.join("ws_lib/src/lib.rs"), ws_lib_src(2)).unwrap();

    run_forge(&ws, &forge_home, &cargo_home, backend.as_deref(), Some("1"), &["build", "--bins"]);
    run_forge(&ws, &forge_home, &cargo_home, backend.as_deref(), Some("1"), &["test", "--tests"]);

    let dylibs_after = find_dev_dylibs(&deps_dir);
    assert_eq!(dylibs_after, vec![dylib_path.clone()], "must reuse the exact same dev dylib");
    let dylib_md_after = fs::metadata(&dylib_path).unwrap();
    assert_eq!(dylib_md_after.modified().unwrap(), dylib_mtime_before, "dev dylib mtime changed (was rebuilt!)");
    #[cfg(unix)]
    assert_eq!(
        std::os::unix::fs::MetadataExt::ino(&dylib_md_after),
        dylib_ino_before,
        "dev dylib inode changed (was rebuilt!)"
    );

    // Verify rebuilt binaries actually picked up the edited workspace crate (`v=2`) and still link the dylib!
    let out_b1 = Command::new(&bin_one).output().expect("run rebuilt bin_one");
    assert!(out_b1.status.success());
    assert!(String::from_utf8_lossy(&out_b1.stdout).contains("v=2 singleton=true:1337"));
    let out_b2 = Command::new(&bin_two).output().expect("run rebuilt bin_two");
    assert!(out_b2.status.success());
    assert!(String::from_utf8_lossy(&out_b2.stdout).contains("v=2 singleton=true:1337"));

    // Verify integration test binaries also dynamically link the cached dev dylib.
    let test_bins = find_test_binaries(&profile_dir);
    assert!(test_bins.len() >= 2, "expected t1 and t2 test binaries under {}, found {test_bins:?}", profile_dir.display());
    for tb in &test_bins {
        let libs = binary_linked_libraries(tb);
        assert!(
            libs.contains(&dylib_name),
            "expected test binary {} to link {dylib_name}, got:\n{libs}",
            tb.display()
        );
    }
}

#[test]
fn dev_dylib_denylisted_linkme_falls_back_to_static_with_note() {
    let backend = find_matching_backend();
    if backend.is_none() && !rustc_is_nightly() {
        eprintln!("skipping e2e linkme fallback test: neither matching Forge backend nor nightly rustc available");
        return;
    }

    let root = Guard(temp_dir("linkme-fallback"));
    let dir = &root.0;
    let forge_home = dir.join("forge-home");
    let cargo_home = dir.join("cargo-home");
    let reg = cargo_home.join("registry/src/test-registry");
    let ws = dir.join("ws");

    // Third-party crate named `linkme` (in the preflight deny-list).
    let linkme_dir = reg.join("linkme-0.3.0");
    write_crate(
        &linkme_dir,
        r#"[package]
name = "linkme"
version = "0.3.0"
edition = "2021"
"#,
        r#"pub fn slice_len() -> usize {
    42
}
"#,
    );

    fs::create_dir_all(ws.join("src")).unwrap();
    fs::write(
        ws.join("Cargo.toml"),
        format!(
            r#"[package]
name = "uses_linkme"
version = "0.1.0"
edition = "2021"

[dependencies]
linkme = {{ path = {:?} }}
"#,
            linkme_dir
        ),
    )
    .unwrap();
    fs::write(
        ws.join("src/main.rs"),
        r#"fn main() {
    println!("len={}", linkme::slice_len());
}
"#,
    )
    .unwrap();

    let out = run_forge(&ws, &forge_home, &cargo_home, backend.as_deref(), Some("1"), &["build"]);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        stderr.contains("dev-dylib skipped") && stderr.contains("linkme"),
        "expected concise deny-list skip note on stderr, got:\n{stderr}"
    );
    let deps_dir = ws.join("target/debug/deps");
    assert!(
        find_dev_dylibs(&deps_dir).is_empty(),
        "deny-listed link must not emit a dev dylib"
    );
    let bin = ws.join("target/debug/uses_linkme");
    assert!(!binary_linked_libraries(&bin).contains("libforge_devdeps-"));
    let run = Command::new(&bin).output().expect("run uses_linkme");
    assert!(run.status.success());
    assert_eq!(String::from_utf8_lossy(&run.stdout).trim(), "len=42");
}
