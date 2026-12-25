//! End-to-end integration tests for Phase 2: Direct No-Op Seal (`FORGE_FAST_NOOP`).
//!
//! Tests run real `cargo` and `forge` binaries against real temporary projects
//! to verify:
//! - Golden stderr parity with JSON injection active (warnings, errors, `-q`, colors)
//! - Two-phase lifecycle: build -> 1st no-op (pending) -> 2nd no-op (active) -> 3rd no-op (hit)
//! - `FORGE_TRACE=front` reports `noop_seal_hit` with `cargo_wait` absent on hits
//! - Every soundness corner case misses the seal and falls back to Cargo:
//!   - Plain `cargo build` with `CARGO_CACHE_RUSTC_INFO=0`
//!   - Interrupted/truncated fingerprint or output
//!   - Editing `.rs` source (including mtime-preserving overwrite on Unix)
//!   - Adding `src/bin/extra.rs` or `tests/new_test.rs` (target auto-discovery)
//!   - Deleting an output binary in `target/debug/`
//!   - Editing `Cargo.toml`, adding `.cargo/config.toml`, adding `rust-toolchain.toml`
//!   - Changing `RUSTFLAGS` or any custom environment variable
//!   - Editing a `build.rs` `rerun-if-changed` file or directory entry
//!   - Units with compiler warnings (refused to seal; warnings still replayed)
//!   - `FORGE_FAST_NOOP=shadow` (0 disagreements on clean runs; logs `FALSE_FRESH`
//!     and surfaces in `forge doctor` when a seal is artificially poisoned)
//!   - `cargo clean` invalidates the seal

use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;

const FORGE: &str = env!("CARGO_BIN_EXE_forge");
static NEXT_ID: AtomicUsize = AtomicUsize::new(0);

fn toolchain_rustc() -> PathBuf {
    if let Some(rustc) = option_env!("RUSTC") {
        let p = PathBuf::from(rustc);
        if p.is_file() {
            return p;
        }
    }
    let exe = if cfg!(windows) { "rustc.exe" } else { "rustc" };
    let sibling = Path::new(env!("CARGO")).parent().unwrap().join(exe);
    if sibling.is_file() { sibling } else { PathBuf::from(exe) }
}

/// Sleep briefly on filesystems with coarse timestamp ticks (Linux ext4/Windows NTFS)
/// so files written right before a build are strictly settled before `run_started`.
fn wait_for_fs_settle() {
    if !cfg!(target_os = "macos") {
        std::thread::sleep(Duration::from_millis(40));
    } else {
        std::thread::sleep(Duration::from_millis(5));
    }
}

struct Sandbox {
    root: PathBuf,
}

impl Sandbox {
    fn new(name: &str) -> Self {
        let id = NEXT_ID.fetch_add(1, Ordering::Relaxed);
        let root = std::env::temp_dir().join(format!(
            "forge-noop-seal-{}-{}-{name}",
            std::process::id(),
            id
        ));
        let _ = fs::remove_dir_all(&root);
        let proj = root.join("proj");
        fs::create_dir_all(proj.join("src")).unwrap();
        fs::create_dir_all(root.join("home")).unwrap();
        fs::create_dir_all(root.join("cargo_home")).unwrap();
        fs::write(
            proj.join("Cargo.toml"),
            "[package]\nname = \"demo\"\nversion = \"0.1.0\"\nedition = \"2021\"\n",
        )
        .unwrap();
        fs::write(
            proj.join("src/main.rs"),
            "fn main() { println!(\"v1\"); }\n",
        )
        .unwrap();
        Self { root }
    }

    fn proj(&self) -> PathBuf {
        self.root.join("proj")
    }

    fn home(&self) -> PathBuf {
        self.root.join("home")
    }

    fn cargo_home(&self) -> PathBuf {
        self.root.join("cargo_home")
    }

    fn bin_path(&self, name: &str) -> PathBuf {
        let file = if cfg!(windows) { format!("{name}.exe") } else { name.to_string() };
        self.proj().join("target/debug").join(file)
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
        cmd.env_remove("NO_COLOR");
        cmd.env_remove("CLICOLOR");
        cmd.env_remove("CLICOLOR_FORCE");
        cmd.env_remove("TERM");
    }

    fn forge_cmd(&self, args: &[&str], extra_env: &[(&str, &str)]) -> Command {
        let mut cmd = Command::new(FORGE);
        Self::clean_env(&mut cmd);
        cmd.args(args)
            .current_dir(self.proj())
            .env("FORGE_CARGO", env!("CARGO"))
            .env("FORGE_RUSTC", toolchain_rustc())
            .env("FORGE_HOME", self.home())
            .env("CARGO_HOME", self.cargo_home())
            .env("FORGE_NATIVE_CACHE", "0")
            .env("CARGO_NET_OFFLINE", "true")
            .envs(extra_env.iter().copied());
        cmd
    }

    fn forge_raw(&self, args: &[&str], extra_env: &[(&str, &str)]) -> Output {
        self.forge_cmd(args, extra_env).output().unwrap()
    }

    fn forge(&self, args: &[&str], extra_env: &[(&str, &str)]) -> Output {
        let mut full = args.to_vec();
        full.push("--llvm");
        full.push("--offline");
        self.forge_raw(&full, extra_env)
    }

    fn cargo(&self, args: &[&str], extra_env: &[(&str, &str)]) -> Output {
        let mut cmd = Command::new(env!("CARGO"));
        Self::clean_env(&mut cmd);
        cmd.args(args)
            .arg("--offline")
            .current_dir(self.proj())
            .env("RUSTC", toolchain_rustc())
            .env("CARGO_HOME", self.cargo_home())
            .env("CARGO_NET_OFFLINE", "true")
            .envs(extra_env.iter().copied())
            .output()
            .unwrap()
    }

    fn run_bin(&self, name: &str) -> String {
        let out = Command::new(self.bin_path(name)).output().unwrap();
        assert!(
            out.status.success(),
            "binary `{name}` failed: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        String::from_utf8_lossy(&out.stdout).trim().to_string()
    }

    /// Drive a build from a dirty/cold state through the full 2-phase seal
    /// lifecycle: build -> 1st no-op (pending) -> 2nd no-op (active) -> 3rd no-op (hit).
    fn warm_to_active_seal(&self, args: &[&str], extra_env: &[(&str, &str)]) -> Output {
        let mut env_on = extra_env.to_vec();
        env_on.push(("FORGE_FAST_NOOP", "1"));
        env_on.push(("FORGE_TRACE", "front,noop"));

        // 0. Initial build (compiles)
        let b0 = self.forge(args, &env_on);
        assert!(b0.status.success(), "initial build failed: {}", String::from_utf8_lossy(&b0.stderr));
        assert!(!is_noop_hit(&b0), "initial build must not hit seal");
        wait_for_fs_settle();

        self.warm_clean_to_active_seal(args, extra_env)
    }

    /// Starting from an already-up-to-date build with no seal for `args`,
    /// verify the exact 2-phase lifecycle: 1st no-op (pending) -> 2nd no-op
    /// (promotes active) -> 3rd no-op (fast-path hit!).
    fn warm_clean_to_active_seal(&self, args: &[&str], extra_env: &[(&str, &str)]) -> Output {
        let mut env_on = extra_env.to_vec();
        env_on.push(("FORGE_FAST_NOOP", "1"));
        env_on.push(("FORGE_TRACE", "front,noop"));

        // 1. 1st clean no-op -> writes pending seal
        let b1 = self.forge(args, &env_on);
        assert!(b1.status.success(), "1st noop failed: {}", String::from_utf8_lossy(&b1.stderr));
        assert!(!is_noop_hit(&b1), "1st noop writes pending seal, must not hit yet");
        assert!(b1.stdout.is_empty(), "must never leak Cargo JSON to stdout: {}", String::from_utf8_lossy(&b1.stdout));
        wait_for_fs_settle();

        // 2. 2nd clean no-op -> verifies I_pre == I_post and promotes to active
        let b2 = self.forge(args, &env_on);
        assert!(b2.status.success(), "2nd noop failed: {}", String::from_utf8_lossy(&b2.stderr));
        assert!(!is_noop_hit(&b2), "2nd noop promotes pending -> active, must not hit yet");
        assert!(b2.stdout.is_empty(), "must never leak Cargo JSON to stdout: {}", String::from_utf8_lossy(&b2.stdout));
        wait_for_fs_settle();

        // 3. 3rd clean no-op -> hits active seal!
        let b3 = self.forge(args, &env_on);
        assert!(b3.status.success(), "3rd noop failed: {}", String::from_utf8_lossy(&b3.stderr));
        assert!(
            is_noop_hit(&b3),
            "expected noop_seal_hit on 3rd no-op;\n--- b1 stderr ---\n{}\n--- b2 stderr ---\n{}\n--- b3 stderr ---\n{}",
            String::from_utf8_lossy(&b1.stderr),
            String::from_utf8_lossy(&b2.stderr),
            String::from_utf8_lossy(&b3.stderr),
        );
        assert!(
            !String::from_utf8_lossy(&b3.stderr).contains("cargo_wait"),
            "fast-path hit must not spawn Cargo (cargo_wait should be absent):\n{}",
            String::from_utf8_lossy(&b3.stderr)
        );
        assert!(b3.stdout.is_empty(), "hit must produce empty stdout");
        b3
    }
}

impl Drop for Sandbox {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.root);
    }
}

fn is_noop_hit(out: &Output) -> bool {
    let err = String::from_utf8_lossy(&out.stderr);
    err.contains("noop_seal_hit")
}

fn normalize_timing(stderr: &str) -> String {
    let mut out = String::new();
    for line in stderr.lines() {
        if let Some((prefix, _)) = line.split_once("target(s) in ") {
            out.push_str(prefix);
            out.push_str("target(s) in X.XXs\n");
        } else {
            out.push_str(line);
            out.push('\n');
        }
    }
    out
}

#[test]
fn golden_stderr_parity_with_json_injection() {
    let sb = Sandbox::new("golden-stderr");

    // 1. Warnings parity (FORGE_FAST_NOOP=0 vs shadow vs 1, colors off)
    fs::write(
        sb.proj().join("src/main.rs"),
        "fn main() { let unused_var = 42; println!(\"hi\"); }\n",
    )
    .unwrap();
    let baseline_build = sb.forge(&["build", "--color=never"], &[("FORGE_FAST_NOOP", "0")]);
    assert!(baseline_build.status.success());
    let baseline_noop = sb.forge(&["build", "--color=never"], &[("FORGE_FAST_NOOP", "0")]);
    assert!(baseline_noop.status.success());
    let shadow_noop = sb.forge(&["build", "--color=never"], &[("FORGE_FAST_NOOP", "shadow")]);
    assert!(shadow_noop.status.success());
    assert!(shadow_noop.stdout.is_empty(), "JSON leaked to stdout: {:?}", String::from_utf8_lossy(&shadow_noop.stdout));
    assert_eq!(
        normalize_timing(&String::from_utf8_lossy(&baseline_noop.stderr)),
        normalize_timing(&String::from_utf8_lossy(&shadow_noop.stderr)),
        "stderr mismatch with warnings"
    );

    // 2. Compile error parity
    fs::write(sb.proj().join("src/main.rs"), "fn main() { let x: u32 = \"bad\"; }\n").unwrap();
    let err_off = sb.forge(&["check", "--color=never"], &[("FORGE_FAST_NOOP", "0")]);
    let err_on = sb.forge(&["check", "--color=never"], &[("FORGE_FAST_NOOP", "1")]);
    assert_eq!(err_off.status.code(), err_on.status.code());
    assert!(!err_on.status.success());
    assert!(err_on.stdout.is_empty(), "JSON leaked on error");
    assert_eq!(
        normalize_timing(&String::from_utf8_lossy(&err_off.stderr)),
        normalize_timing(&String::from_utf8_lossy(&err_on.stderr)),
        "stderr mismatch on compile error"
    );

    // 3. Quiet mode (`-q`) parity on fast-path hit
    fs::write(sb.proj().join("src/main.rs"), "fn main() {}\n").unwrap();
    let _hit = sb.warm_to_active_seal(&["build", "-q"], &[]);
    let quiet_hit = sb.forge(&["build", "-q"], &[("FORGE_FAST_NOOP", "1")]);
    assert!(quiet_hit.status.success());
    assert!(
        quiet_hit.stderr.is_empty(),
        "expected empty stderr on `-q` hit, got: {:?}",
        String::from_utf8_lossy(&quiet_hit.stderr)
    );
}

#[test]
fn lifecycle_fast_path_hit_and_finished_format() {
    let sb = Sandbox::new("lifecycle-hit");

    // Dev build lifecycle + Finished format
    let hit = sb.warm_to_active_seal(&["build", "--color=never"], &[]);
    let err = String::from_utf8_lossy(&hit.stderr);
    assert!(
        err.contains("    Finished `dev` profile [unoptimized + debuginfo] target(s) in "),
        "unexpected dev Finished line:\n{err}"
    );
    assert!(
        err.contains("forge: compiling with LLVM: --llvm"),
        "expected replayed Forge note:\n{err}"
    );

    // Colored Finished line (build is already up to date, new key because of --color=always)
    let hit_color = sb.warm_clean_to_active_seal(&["build", "--color=always"], &[]);
    let err_color = String::from_utf8_lossy(&hit_color.stderr);
    assert!(
        err_color.contains("\x1b[1m\x1b[92m    Finished\x1b[0m `dev` profile [unoptimized + debuginfo] target(s) in "),
        "unexpected colored Finished line:\n{err_color:?}"
    );

    // `forge check` fast-path hit
    let check_hit = sb.warm_to_active_seal(&["check", "--color=never"], &[]);
    let check_err = String::from_utf8_lossy(&check_hit.stderr);
    assert!(
        check_err.contains("    Finished `dev` profile [unoptimized + debuginfo] target(s) in "),
        "unexpected check Finished line:\n{check_err}"
    );

    // Release build Finished format
    let rel_hit = sb.warm_to_active_seal(&["build", "--release", "--color=never"], &[]);
    let rel_err = String::from_utf8_lossy(&rel_hit.stderr);
    assert!(
        rel_err.contains("    Finished `release` profile [optimized] target(s) in "),
        "unexpected release Finished line:\n{rel_err}"
    );

    // Toggling FORGE_FAST_NOOP between 0, shadow, and 1 must NEVER trigger a recompile
    let toggle_off = sb.forge(&["build", "--color=never"], &[("FORGE_FAST_NOOP", "0")]);
    assert!(toggle_off.status.success());
    assert!(
        !String::from_utf8_lossy(&toggle_off.stderr).contains("Compiling"),
        "toggling FORGE_FAST_NOOP=0 caused recompile:\n{}",
        String::from_utf8_lossy(&toggle_off.stderr)
    );
}

#[test]
fn plain_cargo_with_disabled_rustc_info_cache_invalidates_seal() {
    let sb = Sandbox::new("plain-cargo-1504");
    sb.warm_to_active_seal(&["build"], &[]);

    // Plain `cargo build` with CARGO_CACHE_RUSTC_INFO=0 modifies outputs and
    // fingerprints (defeats #1504's `.rustc_info.json` blind spot!).
    wait_for_fs_settle();
    let plain = sb.cargo(&["build"], &[("CARGO_CACHE_RUSTC_INFO", "0")]);
    assert!(plain.status.success(), "plain cargo failed: {}", String::from_utf8_lossy(&plain.stderr));

    let after = sb.forge(&["build"], &[("FORGE_FAST_NOOP", "1"), ("FORGE_TRACE", "front")]);
    assert!(after.status.success());
    assert!(
        !is_noop_hit(&after),
        "seal MUST miss after plain cargo build with CARGO_CACHE_RUSTC_INFO=0:\n{}",
        String::from_utf8_lossy(&after.stderr)
    );
}

#[test]
fn truncated_fingerprint_invalidates_seal() {
    let sb = Sandbox::new("truncated-fp");
    sb.warm_to_active_seal(&["build"], &[]);

    // Simulate a plain `cargo` killed mid-run that truncated a unit's hash file
    // in place (Cargo's "Truncate instead of delete").
    let mut truncated = 0usize;
    let mut stack = vec![sb.proj().join("target/debug")];
    while let Some(dir) = stack.pop() {
        let Ok(rd) = fs::read_dir(&dir) else { continue };
        for entry in rd.flatten() {
            let p = entry.path();
            if p.is_dir() {
                stack.push(p);
            } else if p.file_name().and_then(|n| n.to_str()) == Some("bin-demo") {
                fs::write(&p, b"").unwrap();
                truncated += 1;
            }
        }
    }
    assert!(truncated > 0, "expected to find at least one bin-demo fingerprint hash file");

    let after = sb.forge(&["build"], &[("FORGE_FAST_NOOP", "1"), ("FORGE_TRACE", "front")]);
    assert!(after.status.success());
    assert!(
        !is_noop_hit(&after),
        "seal MUST miss after truncated fingerprint:\n{}",
        String::from_utf8_lossy(&after.stderr)
    );
}

#[test]
fn source_edit_and_mtime_preserving_overwrite_invalidate_seal() {
    let sb = Sandbox::new("source-edit");
    sb.warm_to_active_seal(&["build"], &[]);
    assert_eq!(sb.run_bin("demo"), "v1");

    // 1. Standard edit
    let main_rs = sb.proj().join("src/main.rs");
    fs::write(&main_rs, "fn main() { println!(\"v2\"); }\n").unwrap();
    let after = sb.forge(&["build"], &[("FORGE_FAST_NOOP", "1"), ("FORGE_TRACE", "front")]);
    assert!(after.status.success());
    assert!(!is_noop_hit(&after), "seal MUST miss after editing src/main.rs");
    assert_eq!(sb.run_bin("demo"), "v2");

    // 2. Re-warm to active seal, then overwrite src/main.rs preserving exact
    //    length AND exact mtime (on Unix `ctime` still advances!).
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        wait_for_fs_settle();
        sb.warm_clean_to_active_seal(&["build"], &[]);
        let orig_md = fs::metadata(&main_rs).unwrap();
        let orig_atime = libc::timespec {
            tv_sec: orig_md.atime() as libc::time_t,
            tv_nsec: orig_md.atime_nsec() as libc::c_long,
        };
        let orig_mtime = libc::timespec {
            tv_sec: orig_md.mtime() as libc::time_t,
            tv_nsec: orig_md.mtime_nsec() as libc::c_long,
        };
        // Same byte length ("v2" -> "v3")
        fs::write(&main_rs, "fn main() { println!(\"v3\"); }\n").unwrap();
        let cpath = std::ffi::CString::new(main_rs.to_str().unwrap()).unwrap();
        let times = [orig_atime, orig_mtime];
        let rc = unsafe { libc::utimensat(libc::AT_FDCWD, cpath.as_ptr(), times.as_ptr(), 0) };
        assert_eq!(rc, 0, "utimensat failed");
        let after_md = fs::metadata(&main_rs).unwrap();
        assert_eq!(after_md.len(), orig_md.len());
        assert_eq!((after_md.mtime(), after_md.mtime_nsec()), (orig_md.mtime(), orig_md.mtime_nsec()));

        let after_mtime = sb.forge(&["build"], &[("FORGE_FAST_NOOP", "1"), ("FORGE_TRACE", "front")]);
        assert!(after_mtime.status.success());
        assert!(
            !is_noop_hit(&after_mtime),
            "seal MUST miss on mtime-preserving overwrite (ctime changed):\n{}",
            String::from_utf8_lossy(&after_mtime.stderr)
        );
    }
}

#[test]
fn target_autodiscovery_new_bin_and_test_invalidate_seal() {
    let sb = Sandbox::new("autodiscovery");
    sb.warm_to_active_seal(&["build"], &[]);

    // Adding `src/bin/extra.rs` must invalidate the seal via dir identity / Absent sentinel!
    fs::create_dir_all(sb.proj().join("src/bin")).unwrap();
    fs::write(sb.proj().join("src/bin/extra.rs"), "fn main() { println!(\"extra\"); }\n").unwrap();

    let after = sb.forge(&["build"], &[("FORGE_FAST_NOOP", "1"), ("FORGE_TRACE", "front")]);
    assert!(after.status.success());
    assert!(!is_noop_hit(&after), "seal MUST miss when src/bin/extra.rs is added");
    assert_eq!(sb.run_bin("extra"), "extra");

    // Re-warm with `--all-targets` and add `tests/new_test.rs`
    sb.warm_to_active_seal(&["build", "--all-targets"], &[]);
    fs::create_dir_all(sb.proj().join("tests")).unwrap();
    fs::write(sb.proj().join("tests/new_test.rs"), "#[test] fn ok() {}\n").unwrap();

    let after_test = sb.forge(&["build", "--all-targets"], &[("FORGE_FAST_NOOP", "1"), ("FORGE_TRACE", "front")]);
    assert!(after_test.status.success());
    assert!(!is_noop_hit(&after_test), "seal MUST miss when tests/new_test.rs is added");
}

#[test]
fn deleting_output_binary_invalidates_seal() {
    let sb = Sandbox::new("delete-output");
    sb.warm_to_active_seal(&["build"], &[]);
    assert!(sb.bin_path("demo").is_file());

    fs::remove_file(sb.bin_path("demo")).unwrap();
    let after = sb.forge(&["build"], &[("FORGE_FAST_NOOP", "1"), ("FORGE_TRACE", "front")]);
    assert!(after.status.success());
    assert!(!is_noop_hit(&after), "seal MUST miss after output binary is deleted");
    assert!(sb.bin_path("demo").is_file(), "output binary must be recreated");
}

#[test]
fn manifest_cargo_config_and_toolchain_changes_invalidate_seal() {
    let sb = Sandbox::new("config-changes");

    // 1. Editing Cargo.toml
    sb.warm_to_active_seal(&["build"], &[]);
    fs::write(
        sb.proj().join("Cargo.toml"),
        "[package]\nname = \"demo\"\nversion = \"0.1.1\"\nedition = \"2021\"\n",
    )
    .unwrap();
    let after_toml = sb.forge(&["build"], &[("FORGE_FAST_NOOP", "1"), ("FORGE_TRACE", "front")]);
    assert!(after_toml.status.success());
    assert!(!is_noop_hit(&after_toml), "seal MUST miss after editing Cargo.toml");

    // 2. Adding .cargo/config.toml
    wait_for_fs_settle();
    sb.warm_clean_to_active_seal(&["build"], &[]);
    fs::create_dir_all(sb.proj().join(".cargo")).unwrap();
    fs::write(sb.proj().join(".cargo/config.toml"), "[build]\njobs = 2\n").unwrap();
    let after_cfg = sb.forge(&["build"], &[("FORGE_FAST_NOOP", "1"), ("FORGE_TRACE", "front")]);
    assert!(after_cfg.status.success());
    assert!(!is_noop_hit(&after_cfg), "seal MUST miss after adding .cargo/config.toml");

    // 3. Adding rust-toolchain.toml (Absent sentinel -> Present)
    // Note: `after_cfg` was already a clean no-op that wrote a pending seal for the new config,
    // so promote pending -> active -> hit by running two more no-ops or cleaning `.forge-noop`.
    let _ = fs::remove_dir_all(sb.proj().join("target/debug/.forge-noop"));
    wait_for_fs_settle();
    sb.warm_clean_to_active_seal(&["build"], &[]);
    fs::write(sb.proj().join("rust-toolchain.toml"), "[toolchain]\n").unwrap();
    let after_tc = sb.forge(&["build"], &[("FORGE_FAST_NOOP", "1"), ("FORGE_TRACE", "front")]);
    assert!(!is_noop_hit(&after_tc), "seal MUST miss after adding rust-toolchain.toml");
}

#[test]
fn env_var_changes_invalidate_seal() {
    let sb = Sandbox::new("env-changes");
    sb.warm_to_active_seal(&["build"], &[]);

    // Changing RUSTFLAGS
    let after_rf = sb.forge(
        &["build"],
        &[("FORGE_FAST_NOOP", "1"), ("FORGE_TRACE", "front"), ("RUSTFLAGS", "-C debug-assertions=on")],
    );
    assert!(after_rf.status.success());
    assert!(!is_noop_hit(&after_rf), "seal MUST miss when RUSTFLAGS changes");

    // Changing any custom env var
    let after_custom = sb.forge(
        &["build"],
        &[("FORGE_FAST_NOOP", "1"), ("FORGE_TRACE", "front"), ("MY_CUSTOM_FLAG", "yes")],
    );
    assert!(after_custom.status.success());
    assert!(!is_noop_hit(&after_custom), "seal MUST miss when custom env var is added");
}

#[test]
fn build_script_rerun_if_changed_invalidates_seal() {
    let sb = Sandbox::new("build-script");
    fs::create_dir_all(sb.proj().join("data")).unwrap();
    fs::write(sb.proj().join("data/val.txt"), "alpha").unwrap();
    fs::write(
        sb.proj().join("build.rs"),
        r#"
fn main() {
    println!("cargo::rerun-if-changed=build.rs");
    println!("cargo::rerun-if-changed=data");
    let v = std::fs::read_to_string("data/val.txt").unwrap();
    let out = std::env::var("OUT_DIR").unwrap();
    std::fs::write(format!("{out}/gen.txt"), v).unwrap();
}
"#,
    )
    .unwrap();
    fs::write(
        sb.proj().join("src/main.rs"),
        r#"fn main() { println!("{}", include_str!(concat!(env!("OUT_DIR"), "/gen.txt"))); }"#,
    )
    .unwrap();

    sb.warm_to_active_seal(&["build"], &[]);
    assert_eq!(sb.run_bin("demo"), "alpha");

    // Edit file inside `rerun-if-changed=data` directory
    fs::write(sb.proj().join("data/val.txt"), "beta").unwrap();
    let after = sb.forge(&["build"], &[("FORGE_FAST_NOOP", "1"), ("FORGE_TRACE", "front")]);
    assert!(after.status.success());
    assert!(!is_noop_hit(&after), "seal MUST miss when rerun-if-changed file is edited");
    assert_eq!(sb.run_bin("demo"), "beta");
}

#[test]
fn unit_with_compiler_warnings_refuses_to_seal_and_replays_warnings() {
    let sb = Sandbox::new("warnings-no-seal");
    fs::write(
        sb.proj().join("src/main.rs"),
        "fn main() { let never_used = 123; println!(\"ok\"); }\n",
    )
    .unwrap();

    let env = [("FORGE_FAST_NOOP", "1"), ("FORGE_TRACE", "front")];
    for attempt in 0..4 {
        let out = sb.forge(&["build", "--color=never"], &env);
        assert!(out.status.success());
        let err = String::from_utf8_lossy(&out.stderr);
        assert!(
            !is_noop_hit(&out),
            "attempt {attempt}: unit with compiler warnings must NEVER seal:\n{err}"
        );
        assert!(
            err.contains("unused variable: `never_used`"),
            "attempt {attempt}: warning must still be displayed on repeat build:\n{err}"
        );
        wait_for_fs_settle();
    }
}

#[test]
fn shadow_mode_clean_zero_disagreements_and_poisoned_seal_logs_and_doctor_surfaces() {
    let sb = Sandbox::new("shadow-mode");
    let shadow_env = [("FORGE_FAST_NOOP", "shadow")];

    // Warm through cold -> pending -> active -> active-shadow in shadow mode
    for _ in 0..4 {
        let out = sb.forge(&["build"], &shadow_env);
        assert!(out.status.success(), "shadow build failed: {}", String::from_utf8_lossy(&out.stderr));
        assert!(out.stdout.is_empty(), "shadow build leaked JSON to stdout");
        wait_for_fs_settle();
    }

    let shadow_log = sb.home().join("noop-shadow.log");
    assert!(
        !shadow_log.exists(),
        "clean shadow runs must produce 0 disagreements; got: {:?}",
        fs::read_to_string(&shadow_log)
    );

    // Poison the active seal by stripping its watched entries and re-signing
    // the BLAKE3 checksum so verification passes on the poisoned seal while
    // Cargo actually has to recompile a modified `src/main.rs`!
    let seal_dir = sb.proj().join("target/debug/.forge-noop");
    let seal_file = fs::read_dir(&seal_dir)
        .unwrap()
        .flatten()
        .map(|e| e.path())
        .find(|p| p.extension().and_then(|e| e.to_str()) == Some("seal"))
        .expect("expected active seal file in .forge-noop/");
    let raw = fs::read(&seal_file).unwrap();
    let poisoned = poison_seal_clear_entries(&raw);
    fs::write(&seal_file, poisoned).unwrap();

    // Edit src/main.rs so Cargo MUST recompile (`fresh: false`) while our
    // artificially poisoned seal (with 0 entries) falsely believes it is fresh!
    fs::write(sb.proj().join("src/main.rs"), "fn main() { println!(\"poisoned\"); }\n").unwrap();
    let out = sb.forge(&["build"], &shadow_env);
    assert!(out.status.success());

    let log_text = fs::read_to_string(&shadow_log)
        .expect("shadow mode MUST log FALSE_FRESH disagreement for poisoned seal");
    assert!(log_text.contains("FALSE_FRESH"), "expected FALSE_FRESH in shadow log:\n{log_text}");

    // `forge doctor` must surface the shadow disagreement log!
    let doc = sb.forge_raw(&["doctor"], &[]);
    let doc_out = String::from_utf8_lossy(&doc.stdout);
    assert!(
        doc_out.contains("noop-seal") && doc_out.contains("shadow disagreement"),
        "expected forge doctor to display noop-seal shadow disagreement:\nstdout:\n{doc_out}\nstderr:\n{}",
        String::from_utf8_lossy(&doc.stderr)
    );
}

#[test]
fn legacy_build_script_without_rerun_tracks_package_files() {
    let sb = Sandbox::new("legacy-build-script");
    fs::write(sb.proj().join("build.rs"), "fn main() {}\n").unwrap();
    fs::write(sb.proj().join("extra.dat"), "one").unwrap();

    sb.warm_to_active_seal(&["build"], &[]);

    // Editing a file in the package root must invalidate the seal for a legacy build script!
    fs::write(sb.proj().join("extra.dat"), "two").unwrap();
    let after = sb.forge(&["build"], &[("FORGE_FAST_NOOP", "1"), ("FORGE_TRACE", "front")]);
    assert!(after.status.success());
    assert!(
        !is_noop_hit(&after),
        "seal MUST miss when a package file changes under a legacy build script"
    );
}

#[test]
fn held_cargo_lock_falls_back_to_cargo() {
    use std::io::{BufRead, BufReader};
    use std::process::Stdio;
    use std::sync::mpsc;

    let sb = Sandbox::new("held-lock");
    sb.warm_to_active_seal(&["build"], &[]);

    // Hold Cargo's build-dir lock in the test thread, spawn `forge`, wait
    // deterministically until Cargo reports blocking on the lock (proving fast
    // path saw the busy lock and fell back to Cargo), then release the lock.
    let lock_path = [".cargo-build-lock", ".cargo-lock"]
        .into_iter()
        .map(|n| sb.proj().join("target/debug").join(n))
        .find(|p| p.is_file())
        .expect("expected Cargo lock file in target/debug");
    let lock_file = fs::File::options().read(true).write(true).open(&lock_path).unwrap();
    lock_file.lock().unwrap();

    let mut cmd = sb.forge_cmd(
        &["build", "--llvm", "--offline"],
        &[("FORGE_FAST_NOOP", "1"), ("FORGE_TRACE", "front")],
    );
    cmd.stdout(Stdio::piped()).stderr(Stdio::piped());
    let mut child = cmd.spawn().unwrap();
    let child_stderr = child.stderr.take().unwrap();

    let (tx, rx) = mpsc::channel::<()>();
    let reader = std::thread::spawn(move || {
        let mut out = String::new();
        let mut signaled = false;
        let mut buf = BufReader::new(child_stderr);
        let mut line = String::new();
        while buf.read_line(&mut line).unwrap_or(0) > 0 {
            if !signaled && line.contains("Blocking waiting for file lock") {
                let _ = tx.send(());
                signaled = true;
            }
            out.push_str(&line);
            line.clear();
        }
        if !signaled {
            let _ = tx.send(());
        }
        out
    });

    // Wait until Cargo prints its lock-wait message (or exits/timeout).
    let _ = rx.recv_timeout(Duration::from_secs(5));
    let _ = lock_file.unlock();
    drop(lock_file);

    let status = child.wait().unwrap();
    let stderr = reader.join().unwrap();
    assert!(status.success(), "forge failed after lock release:\n{stderr}");
    assert!(
        !stderr.contains("noop_seal_hit"),
        "held Cargo lock MUST cause fast path to fall back to Cargo:\n{stderr}"
    );
}

#[test]
fn ancestor_cargo_home_config_hits_seal() {
    // F1: When CARGO_HOME is an ancestor `.cargo/` directory of the project
    // (the standard `$HOME/.cargo` layout), duplicate config directory visits
    // must NOT trigger the `include` cycle guard.
    let sb = Sandbox::new("ancestor-cargo-home");
    let ancestor_cargo_home = sb.root.join(".cargo");
    fs::create_dir_all(&ancestor_cargo_home).unwrap();
    fs::write(ancestor_cargo_home.join("config.toml"), "[build]\njobs = 2\n").unwrap();
    let ch = ancestor_cargo_home.to_string_lossy().into_owned();

    let hit = sb.warm_to_active_seal(&["build"], &[("CARGO_HOME", ch.as_str())]);
    assert!(is_noop_hit(&hit));
}

#[test]
fn creating_ancestor_workspace_cargo_toml_invalidates_seal() {
    // B2: Creating a parent `Cargo.toml` with `[workspace] members = []`
    // changes Cargo's workspace discovery and MUST invalidate the seal.
    let sb = Sandbox::new("ancestor-cargo-toml");
    sb.warm_to_active_seal(&["build"], &[]);

    fs::write(sb.root.join("Cargo.toml"), "[workspace]\nmembers = []\n").unwrap();
    let after = sb.forge(&["build"], &[("FORGE_FAST_NOOP", "1"), ("FORGE_TRACE", "front")]);
    assert!(
        !is_noop_hit(&after),
        "seal MUST miss after creating parent workspace Cargo.toml:\n{}",
        String::from_utf8_lossy(&after.stderr)
    );
}

#[test]
fn deleting_backing_binary_invalidates_seal() {
    // B4: Deleting the backing binary in `deps/<bin>-*` (classic layout) or
    // `build/demo/<hash>/out/<bin>` (Cargo 1.100 fine-grained layout) MUST
    // invalidate the seal even when the uplifted `target/debug/demo` stays intact.
    let sb = Sandbox::new("delete-backing-bin");
    sb.warm_to_active_seal(&["build"], &[]);

    let bin_name = if cfg!(windows) { "demo.exe" } else { "demo" };
    let mut removed = Vec::new();
    // Fine-grained backing binary: `target/debug/build/demo/<hash>/out/demo[.exe]`
    if let Ok(hashes) = fs::read_dir(sb.proj().join("target/debug/build/demo")) {
        for h in hashes.flatten() {
            let p = h.path().join("out").join(bin_name);
            if p.is_file() {
                fs::remove_file(&p).unwrap();
                removed.push(p);
            }
        }
    }
    // Classic backing binary: `target/debug/deps/demo-<hash>[.exe]`
    if let Ok(deps) = fs::read_dir(sb.proj().join("target/debug/deps")) {
        for e in deps.flatten() {
            let name = e.file_name().to_string_lossy().into_owned();
            let is_demo_bin = if cfg!(windows) {
                name.starts_with("demo-") && name.ends_with(".exe")
            } else {
                name.starts_with("demo-") && !name.contains('.')
            };
            if is_demo_bin && e.path().is_file() {
                fs::remove_file(e.path()).unwrap();
                removed.push(e.path());
            }
        }
    }
    assert!(!removed.is_empty(), "expected at least one backing binary to delete");
    assert!(sb.bin_path("demo").is_file(), "uplifted binary should still exist");

    let after = sb.forge(&["build"], &[("FORGE_FAST_NOOP", "1"), ("FORGE_TRACE", "front")]);
    assert!(after.status.success());
    assert!(
        !is_noop_hit(&after),
        "seal MUST miss after deleting backing binary {removed:?}:\n{}",
        String::from_utf8_lossy(&after.stderr)
    );
}

#[test]
fn editing_dev_dependency_path_manifest_invalidates_seal() {
    // B1: Unbuilt path dependencies (such as `[dev-dependencies]`) must have
    // their `Cargo.toml` tracked so editing them invalidates the seal.
    let sb = Sandbox::new("dev-dep-manifest");
    let helper = sb.proj().join("helper");
    fs::create_dir_all(helper.join("src")).unwrap();
    fs::write(
        helper.join("Cargo.toml"),
        "[package]\nname = \"helper\"\nversion = \"0.1.0\"\nedition = \"2021\"\n",
    )
    .unwrap();
    fs::write(helper.join("src/lib.rs"), "pub fn help() -> u32 { 1 }\n").unwrap();
    fs::write(
        sb.proj().join("Cargo.toml"),
        "[package]\nname = \"demo\"\nversion = \"0.1.0\"\nedition = \"2021\"\n\n[dev-dependencies]\nhelper = { path = \"helper\" }\n",
    )
    .unwrap();

    sb.warm_to_active_seal(&["build"], &[]);

    fs::write(
        helper.join("Cargo.toml"),
        "[package]\nname = \"helper\"\nversion = \"0.2.0\"\nedition = \"2021\"\n",
    )
    .unwrap();
    let after = sb.forge(&["build"], &[("FORGE_FAST_NOOP", "1"), ("FORGE_TRACE", "front")]);
    assert!(after.status.success());
    assert!(
        !is_noop_hit(&after),
        "seal MUST miss after editing [dev-dependencies] path crate Cargo.toml:\n{}",
        String::from_utf8_lossy(&after.stderr)
    );
}

#[test]
fn cargo_manifest_warning_refuses_to_seal_and_replays_warning() {
    // P1: Cargo's own stderr warnings (e.g. unused manifest key) must never be
    // swallowed by a seal hit.
    let sb = Sandbox::new("cargo-manifest-warning");
    fs::write(
        sb.proj().join("Cargo.toml"),
        "[package]\nname = \"demo\"\nversion = \"0.1.0\"\nedition = \"2021\"\nbogus_unused_key = 1\n",
    )
    .unwrap();

    let env = [("FORGE_FAST_NOOP", "1"), ("FORGE_TRACE", "front")];
    for attempt in 0..4 {
        let out = sb.forge(&["build", "--color=never"], &env);
        assert!(out.status.success());
        let err = String::from_utf8_lossy(&out.stderr);
        assert!(
            !is_noop_hit(&out),
            "attempt {attempt}: Cargo manifest warning must refuse to seal:\n{err}"
        );
        assert!(
            err.contains("unused manifest key") && err.contains("bogus_unused_key"),
            "attempt {attempt}: Cargo warning must still be printed:\n{err}"
        );
        wait_for_fs_settle();
    }
}

#[test]
fn fast_path_hit_stderr_matches_plain_cargo_and_honors_term_env() {
    let sb = Sandbox::new("golden-hit-vs-cargo");
    let plain_sb = Sandbox::new("golden-plain-cargo");
    // Warm plain cargo once so its subsequent runs are pure no-ops.
    assert!(plain_sb.cargo(&["build", "--color=never"], &[]).status.success());

    // 1. Plain color=never parity against plain `cargo build --color=never`.
    let _hit = sb.warm_to_active_seal(&["build", "--color=never"], &[]);
    let forge_hit = sb.forge(&["build", "--color=never"], &[("FORGE_FAST_NOOP", "1")]);
    assert!(forge_hit.status.success());
    let plain_cargo = plain_sb.cargo(&["build", "--color=never"], &[]);
    assert!(plain_cargo.status.success());
    let forge_lines: String = String::from_utf8_lossy(&forge_hit.stderr)
        .lines()
        .filter(|l| !l.starts_with("forge: "))
        .map(|l| format!("{l}\n"))
        .collect();
    assert_eq!(
        normalize_timing(&forge_lines),
        normalize_timing(&String::from_utf8_lossy(&plain_cargo.stderr)),
        "fast-path hit Finished line must match plain cargo (--color=never)"
    );

    // 2. Color=always parity against plain `cargo build --color=always`.
    let _ = sb.warm_clean_to_active_seal(&["build", "--color=always"], &[]);
    let forge_color = sb.forge(&["build", "--color=always"], &[("FORGE_FAST_NOOP", "1")]);
    let plain_color = plain_sb.cargo(&["build", "--color=always"], &[]);
    let forge_color_lines: String = String::from_utf8_lossy(&forge_color.stderr)
        .lines()
        .filter(|l| !l.starts_with("forge: "))
        .map(|l| format!("{l}\n"))
        .collect();
    assert_eq!(
        normalize_timing(&forge_color_lines),
        normalize_timing(&String::from_utf8_lossy(&plain_color.stderr)),
        "fast-path hit Finished line must match plain cargo (--color=always)"
    );

    // 3. CARGO_TERM_QUIET=true suppresses Finished on seal hit.
    let _ = sb.warm_clean_to_active_seal(&["build"], &[("CARGO_TERM_QUIET", "true")]);
    let quiet_env_hit = sb.forge(
        &["build"],
        &[("FORGE_FAST_NOOP", "1"), ("CARGO_TERM_QUIET", "true")],
    );
    assert!(quiet_env_hit.status.success());
    assert!(
        !String::from_utf8_lossy(&quiet_env_hit.stderr).contains("Finished"),
        "CARGO_TERM_QUIET=true must suppress Finished on hit:\n{}",
        String::from_utf8_lossy(&quiet_env_hit.stderr)
    );

    // 4. CARGO_TERM_VERBOSE=true is ineligible and falls back to Cargo.
    let verbose_out = sb.forge(
        &["build"],
        &[
            ("FORGE_FAST_NOOP", "1"),
            ("FORGE_TRACE", "front"),
            ("CARGO_TERM_VERBOSE", "true"),
        ],
    );
    assert!(verbose_out.status.success());
    assert!(!is_noop_hit(&verbose_out), "CARGO_TERM_VERBOSE=true must bypass seal");
}

#[test]
fn vendored_directory_source_refuses_to_seal() {
    // Non-path dependencies whose manifests live outside `$CARGO_HOME` (such as
    // a local `vendor/` directory configured via `[source.crates-io]`) must
    // refuse to seal so edits inside `vendor/` cannot bypass Cargo's checksum checks.
    let sb = Sandbox::new("vendored-source");
    let vendor_dep = sb.proj().join("vendor/mydep");
    fs::create_dir_all(vendor_dep.join("src")).unwrap();
    fs::create_dir_all(sb.proj().join(".cargo")).unwrap();
    fs::write(
        vendor_dep.join("Cargo.toml"),
        "[package]\nname = \"mydep\"\nversion = \"0.1.0\"\nedition = \"2021\"\n",
    )
    .unwrap();
    fs::write(vendor_dep.join("src/lib.rs"), "pub fn val() -> u32 { 7 }\n").unwrap();
    fs::write(
        vendor_dep.join(".cargo-checksum.json"),
        "{\"files\":{},\"package\":null}\n",
    )
    .unwrap();
    fs::write(
        sb.proj().join(".cargo/config.toml"),
        "[source.crates-io]\nreplace-with = \"vendored-sources\"\n\n[source.vendored-sources]\ndirectory = \"vendor\"\n",
    )
    .unwrap();
    fs::write(
        sb.proj().join("Cargo.toml"),
        "[package]\nname = \"demo\"\nversion = \"0.1.0\"\nedition = \"2021\"\n\n[dependencies]\nmydep = \"0.1.0\"\n",
    )
    .unwrap();
    fs::write(
        sb.proj().join("src/main.rs"),
        "fn main() { println!(\"{}\", mydep::val()); }\n",
    )
    .unwrap();

    let env = [("FORGE_FAST_NOOP", "1"), ("FORGE_TRACE", "front,noop")];
    for attempt in 0..4 {
        let out = sb.forge(&["build"], &env);
        assert!(
            out.status.success(),
            "attempt {attempt} failed:\n{}",
            String::from_utf8_lossy(&out.stderr)
        );
        assert!(
            !is_noop_hit(&out),
            "attempt {attempt}: vendored dependency outside CARGO_HOME must refuse to seal:\n{}",
            String::from_utf8_lossy(&out.stderr)
        );
        if attempt >= 1 {
            assert!(
                String::from_utf8_lossy(&out.stderr).contains("vendored or non-CARGO_HOME external package"),
                "attempt {attempt}: expected vendored skip reason:\n{}",
                String::from_utf8_lossy(&out.stderr)
            );
        }
        wait_for_fs_settle();
    }
    assert_eq!(sb.run_bin("demo"), "7");
}

#[test]
fn cargo_clean_invalidates_seal() {
    let sb = Sandbox::new("cargo-clean");
    sb.warm_to_active_seal(&["build"], &[]);

    let clean = sb.cargo(&["clean"], &[]);
    assert!(clean.status.success());

    let after = sb.forge(&["build"], &[("FORGE_FAST_NOOP", "1"), ("FORGE_TRACE", "front")]);
    assert!(after.status.success());
    assert!(!is_noop_hit(&after), "seal MUST miss after cargo clean");
    assert_eq!(sb.run_bin("demo"), "v1");
}

/// Test helper: take a valid encoded `FNOOPSL1` seal, replace its `entries`
/// vector with 0 entries (while keeping header/key/locks intact) and recompute
/// the trailing 32-byte BLAKE3 checksum. This simulates a hypothetical missing
/// input in `S` to test `FORGE_FAST_NOOP=shadow` disagreement detection.
fn poison_seal_clear_entries(bytes: &[u8]) -> Vec<u8> {
    assert!(bytes.len() > 44 && &bytes[..8] == b"FNOOPSL1");
    let payload = &bytes[..bytes.len() - 32];
    let mut pos = 8; // magic
    pos += 4; // version
    pos += 1; // flags
    pos += 8; // created_unix_secs
    pos += 32; // key
    pos += 32; // env_digest
    pos += 64; // forge_exe_id

    let skip_bytes = |pos: &mut usize| {
        let len = u32::from_le_bytes(payload[*pos..*pos + 4].try_into().unwrap()) as usize;
        *pos += 4 + len;
    };
    let take_u32 = |pos: &mut usize| -> u32 {
        let v = u32::from_le_bytes(payload[*pos..*pos + 4].try_into().unwrap());
        *pos += 4;
        v
    };

    skip_bytes(&mut pos); // cwd
    skip_bytes(&mut pos); // seal_path
    skip_bytes(&mut pos); // profile_name
    skip_bytes(&mut pos); // profile_desc

    let argv_len = take_u32(&mut pos);
    for _ in 0..argv_len {
        skip_bytes(&mut pos);
    }
    let lock_len = take_u32(&mut pos);
    for _ in 0..lock_len {
        skip_bytes(&mut pos);
    }
    let notes_len = take_u32(&mut pos);
    for _ in 0..notes_len {
        skip_bytes(&mut pos);
    }
    let extra_env_len = take_u32(&mut pos);
    for _ in 0..extra_env_len {
        skip_bytes(&mut pos);
        let has_val = payload[pos];
        pos += 1;
        if has_val == 1 {
            skip_bytes(&mut pos);
        }
    }

    // Truncate right before `entry_len`, write `entry_len = 0`, and re-sign.
    let mut out = payload[..pos].to_vec();
    out.extend_from_slice(&0u32.to_le_bytes());
    let sum = blake3::hash(&out);
    out.extend_from_slice(sum.as_bytes());
    out
}

/// Set up a multi-crate workspace (library `corelib` with `build.rs` + binary `app`)
/// inside `sb.proj()` for multi-crate shadow, turbo, and strace completeness tests.
fn write_multi_crate_workspace(sb: &Sandbox, seed: &str) {
    let proj = sb.proj();
    let _ = fs::remove_dir_all(proj.join("src"));
    let corelib = proj.join("crates/corelib");
    let app = proj.join("crates/app");
    fs::create_dir_all(corelib.join("src")).unwrap();
    fs::create_dir_all(corelib.join("data")).unwrap();
    fs::create_dir_all(app.join("src")).unwrap();

    fs::write(
        proj.join("Cargo.toml"),
        "[workspace]\nresolver = \"2\"\nmembers = [\"crates/corelib\", \"crates/app\"]\n",
    )
    .unwrap();
    fs::write(
        corelib.join("Cargo.toml"),
        "[package]\nname = \"corelib\"\nversion = \"0.1.0\"\nedition = \"2021\"\n",
    )
    .unwrap();
    fs::write(corelib.join("data/seed.txt"), seed).unwrap();
    fs::write(
        corelib.join("build.rs"),
        r#"
fn main() {
    println!("cargo::rerun-if-changed=build.rs");
    println!("cargo::rerun-if-changed=data/seed.txt");
    println!("cargo::rerun-if-changed=data");
    let v = std::fs::read_to_string("data/seed.txt").unwrap();
    let out = std::env::var("OUT_DIR").unwrap();
    std::fs::write(format!("{out}/seed.txt"), v).unwrap();
}
"#,
    )
    .unwrap();
    fs::write(
        corelib.join("src/lib.rs"),
        r#"pub fn seed() -> &'static str { include_str!(concat!(env!("OUT_DIR"), "/seed.txt")) }"#,
    )
    .unwrap();
    fs::write(
        app.join("Cargo.toml"),
        "[package]\nname = \"app\"\nversion = \"0.1.0\"\nedition = \"2021\"\n\n[dependencies]\ncorelib = { path = \"../corelib\" }\n",
    )
    .unwrap();
    fs::write(
        app.join("src/main.rs"),
        "fn main() { println!(\"app:{}\", corelib::seed()); }\n",
    )
    .unwrap();
}

#[test]
fn forge_turbo_enables_fast_noop_cgu_cache_and_respects_overrides() {
    let sb = Sandbox::new("turbo-mode");

    // 1. `FORGE_TURBO=true` enables fast no-op seal lifecycle (cold -> pending -> active -> hit).
    for val in ["true", "1", "TRUE"] {
        let env = [("FORGE_TURBO", val), ("FORGE_TRACE", "front,noop")];
        let mut hit = None;
        for _ in 0..4 {
            let out = sb.forge(&["build"], &env);
            assert!(out.status.success(), "FORGE_TURBO={val} build failed:\n{}", String::from_utf8_lossy(&out.stderr));
            if is_noop_hit(&out) {
                hit = Some(out);
                break;
            }
            wait_for_fs_settle();
        }
        let hit = hit.unwrap_or_else(|| panic!("expected noop_seal_hit under FORGE_TURBO={val}"));
        assert!(
            !String::from_utf8_lossy(&hit.stderr).contains("cargo_wait"),
            "FORGE_TURBO={val} hit must not spawn Cargo"
        );
    }

    // 2. Explicit `FORGE_FAST_NOOP=0` always wins over `FORGE_TURBO=true`.
    let override_off = sb.forge(
        &["build"],
        &[("FORGE_TURBO", "true"), ("FORGE_FAST_NOOP", "0"), ("FORGE_TRACE", "front")],
    );
    assert!(override_off.status.success());
    assert!(
        !is_noop_hit(&override_off),
        "FORGE_FAST_NOOP=0 must override FORGE_TURBO=true:\n{}",
        String::from_utf8_lossy(&override_off.stderr)
    );

    // 3. `FORGE_TURBO=0` and `FORGE_TURBO=false` keep fast no-op OFF and never trigger recompile.
    for off_val in ["0", "false"] {
        let out = sb.forge(
            &["build", "--color=never"],
            &[("FORGE_TURBO", off_val), ("FORGE_TRACE", "front")],
        );
        assert!(out.status.success());
        let err = String::from_utf8_lossy(&out.stderr);
        assert!(!is_noop_hit(&out), "FORGE_TURBO={off_val} must not hit seal:\n{err}");
        assert!(
            !err.contains("Compiling"),
            "toggling FORGE_TURBO={off_val} must not trigger recompile:\n{err}"
        );
    }

    // 4. Editing source after a `FORGE_TURBO=true` seal must invalidate the seal cleanly.
    fs::write(sb.proj().join("src/main.rs"), "fn main() { println!(\"turbo-v2\"); }\n").unwrap();
    let after_edit = sb.forge(&["build"], &[("FORGE_TURBO", "true"), ("FORGE_TRACE", "front")]);
    assert!(after_edit.status.success());
    assert!(!is_noop_hit(&after_edit), "source edit must invalidate FORGE_TURBO seal");
    assert_eq!(sb.run_bin("demo"), "turbo-v2");

    // 5. `forge doctor` surfaces active `FORGE_TURBO` state and explicit overrides cleanly.
    let doc_on = sb.forge_raw(&["doctor"], &[("FORGE_TURBO", "true")]);
    let doc_on_out = String::from_utf8_lossy(&doc_on.stdout);
    assert!(
        doc_on_out.contains("pass  turbo      on (FORGE_FAST_NOOP=1, FORGE_CGU_CACHE=1, FORGE_LINKER=auto)"),
        "expected active turbo line in forge doctor:\n{doc_on_out}"
    );
    let doc_ovr = sb.forge_raw(
        &["doctor"],
        &[
            ("FORGE_TURBO", "true"),
            ("FORGE_FAST_NOOP", "0"),
            ("FORGE_CGU_CACHE", "0"),
            ("FORGE_LINKER", "lld"),
        ],
    );
    let doc_ovr_out = String::from_utf8_lossy(&doc_ovr.stdout);
    assert!(
        doc_ovr_out.contains("FORGE_FAST_NOOP=0 [override]")
            && doc_ovr_out.contains("FORGE_CGU_CACHE=0 [override]")
            && doc_ovr_out.contains("FORGE_LINKER="),
        "expected override annotations in forge doctor:\n{doc_ovr_out}"
    );
    let doc_off = sb.forge_raw(&["doctor"], &[("FORGE_TURBO", "0")]);
    let doc_off_out = String::from_utf8_lossy(&doc_off.stdout);
    assert!(
        !doc_off_out.contains("pass  turbo"),
        "FORGE_TURBO=0 must not show active turbo line:\n{doc_off_out}"
    );

    // 6. Verify child `rustc` receives `FORGE_CGU_CACHE=1` under `FORGE_TURBO=true`,
    //    never receives `FORGE_TURBO`, and honors explicit `FORGE_CGU_CACHE` overrides.
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;

        let spy_dir = sb.root.join("spy-bin");
        fs::create_dir_all(&spy_dir).unwrap();
        let spy_log = sb.root.join("rustc-env.log");
        let spy_bin = spy_dir.join("rustc");
        let real_rustc = toolchain_rustc();
        fs::write(
            &spy_bin,
            format!(
                "#!/bin/sh\ncase \" $* \" in\n  *' --crate-name '*) printf 'TURBO=%s CGU=%s\\n' \"${{FORGE_TURBO-<unset>}}\" \"${{FORGE_CGU_CACHE-<unset>}}\" >> '{}' ;;\nesac\nexec '{}' \"$@\"\n",
                spy_log.display(),
                real_rustc.display(),
            ),
        )
        .unwrap();
        fs::set_permissions(&spy_bin, fs::Permissions::from_mode(0o755)).unwrap();
        let spy_str = spy_bin.to_string_lossy().into_owned();

        let run_spy = |extra: &[(&str, &str)]| -> String {
            let _ = fs::remove_file(&spy_log);
            let mut env = vec![("FORGE_RUSTC", spy_str.as_str()), ("FORGE_NO_PROBE_CACHE", "1")];
            env.extend_from_slice(extra);
            let out = sb.forge(&["check"], &env);
            assert!(out.status.success(), "spy check failed:\n{}", String::from_utf8_lossy(&out.stderr));
            fs::read_to_string(&spy_log).unwrap_or_default()
        };

        // Force a compile so Cargo invokes `rustc` (not only probe calls).
        fs::write(sb.proj().join("src/main.rs"), "fn main() { println!(\"spy-1\"); }\n").unwrap();
        let log_turbo = run_spy(&[("FORGE_TURBO", "true"), ("FORGE_FAST_NOOP", "0")]);
        assert!(!log_turbo.is_empty(), "expected spy rustc invocations");
        assert!(
            log_turbo.lines().all(|l| l == "TURBO=<unset> CGU=1"),
            "FORGE_TURBO=true must strip FORGE_TURBO and forward FORGE_CGU_CACHE=1:\n{log_turbo}"
        );

        fs::write(sb.proj().join("src/main.rs"), "fn main() { println!(\"spy-2\"); }\n").unwrap();
        let log_cgu_off = run_spy(&[
            ("FORGE_TURBO", "true"),
            ("FORGE_FAST_NOOP", "0"),
            ("FORGE_CGU_CACHE", "0"),
        ]);
        assert!(!log_cgu_off.is_empty());
        assert!(
            log_cgu_off.lines().all(|l| l == "TURBO=<unset> CGU=0"),
            "explicit FORGE_CGU_CACHE=0 must override FORGE_TURBO=true:\n{log_cgu_off}"
        );

        fs::write(sb.proj().join("src/main.rs"), "fn main() { println!(\"spy-3\"); }\n").unwrap();
        let log_cgu_verify = run_spy(&[
            ("FORGE_TURBO", "true"),
            ("FORGE_FAST_NOOP", "0"),
            ("FORGE_CGU_CACHE", "verify"),
        ]);
        assert!(!log_cgu_verify.is_empty());
        assert!(
            log_cgu_verify.lines().all(|l| l == "TURBO=<unset> CGU=verify"),
            "explicit FORGE_CGU_CACHE=verify must override FORGE_TURBO=true:\n{log_cgu_verify}"
        );

        fs::write(sb.proj().join("src/main.rs"), "fn main() { println!(\"spy-4\"); }\n").unwrap();
        let log_off = run_spy(&[("FORGE_TURBO", "0")]);
        assert!(!log_off.is_empty());
        assert!(
            log_off.lines().all(|l| l == "TURBO=<unset> CGU=<unset>"),
            "FORGE_TURBO=0 must leave FORGE_CGU_CACHE unset:\n{log_off}"
        );
    }
}

#[test]
fn build_script_file_dir_addition_and_env_invalidation() {
    let sb = Sandbox::new("bs-file-dir-env");
    fs::create_dir_all(sb.proj().join("assets")).unwrap();
    fs::write(sb.proj().join("config.txt"), "cfg1").unwrap();
    fs::write(sb.proj().join("assets/a.txt"), "a1").unwrap();
    fs::write(
        sb.proj().join("build.rs"),
        r#"
fn main() {
    println!("cargo::rerun-if-changed=build.rs");
    println!("cargo::rerun-if-changed=config.txt");
    println!("cargo::rerun-if-changed=assets");
    println!("cargo::rerun-if-env-changed=BUILD_STAMP");
    let cfg = std::fs::read_to_string("config.txt").unwrap();
    let mut names: Vec<String> = std::fs::read_dir("assets")
        .unwrap()
        .flatten()
        .map(|e| e.file_name().to_string_lossy().into_owned())
        .collect();
    names.sort();
    let stamp = std::env::var("BUILD_STAMP").unwrap_or_else(|_| "none".into());
    let out = std::env::var("OUT_DIR").unwrap();
    std::fs::write(format!("{out}/meta.txt"), format!("{cfg}|{}|{stamp}", names.join(","))).unwrap();
}
"#,
    )
    .unwrap();
    fs::write(
        sb.proj().join("src/main.rs"),
        r#"fn main() { println!("{}", include_str!(concat!(env!("OUT_DIR"), "/meta.txt"))); }"#,
    )
    .unwrap();

    sb.warm_to_active_seal(&["build"], &[("BUILD_STAMP", "s1")]);
    assert_eq!(sb.run_bin("demo"), "cfg1|a.txt|s1");

    // 1. Edit explicit `rerun-if-changed=<file>` (`config.txt`).
    fs::write(sb.proj().join("config.txt"), "cfg2").unwrap();
    let after_file = sb.forge(
        &["build"],
        &[("FORGE_FAST_NOOP", "1"), ("FORGE_TRACE", "front"), ("BUILD_STAMP", "s1")],
    );
    assert!(after_file.status.success());
    assert!(!is_noop_hit(&after_file), "editing rerun-if-changed=<file> must invalidate seal");
    assert_eq!(sb.run_bin("demo"), "cfg2|a.txt|s1");

    // 2. Add a brand-new file inside `rerun-if-changed=<dir>` (`assets/`).
    wait_for_fs_settle();
    sb.warm_clean_to_active_seal(&["build"], &[("BUILD_STAMP", "s1")]);
    fs::write(sb.proj().join("assets/b.txt"), "b1").unwrap();
    let after_dir = sb.forge(
        &["build"],
        &[("FORGE_FAST_NOOP", "1"), ("FORGE_TRACE", "front"), ("BUILD_STAMP", "s1")],
    );
    assert!(after_dir.status.success());
    assert!(!is_noop_hit(&after_dir), "adding a file inside rerun-if-changed=<dir> must invalidate seal");
    assert_eq!(sb.run_bin("demo"), "cfg2|a.txt,b.txt|s1");

    // 3. Change `rerun-if-env-changed=BUILD_STAMP`.
    wait_for_fs_settle();
    sb.warm_clean_to_active_seal(&["build"], &[("BUILD_STAMP", "s1")]);
    let after_env = sb.forge(
        &["build"],
        &[("FORGE_FAST_NOOP", "1"), ("FORGE_TRACE", "front"), ("BUILD_STAMP", "s2")],
    );
    assert!(after_env.status.success());
    assert!(!is_noop_hit(&after_env), "changing rerun-if-env-changed var must invalidate seal");
    assert_eq!(sb.run_bin("demo"), "cfg2|a.txt,b.txt|s2");
}

#[test]
fn compile_time_env_and_option_env_changes_invalidate_seal() {
    let sb = Sandbox::new("env-macros");
    fs::write(
        sb.proj().join("src/main.rs"),
        r#"
fn main() {
    let req = env!("APP_REQ");
    let opt = option_env!("APP_OPT").unwrap_or("none");
    println!("{req}:{opt}");
}
"#,
    )
    .unwrap();

    // 1. Warm with APP_REQ=r1 and APP_OPT unset.
    sb.warm_to_active_seal(&["build"], &[("APP_REQ", "r1")]);
    assert_eq!(sb.run_bin("demo"), "r1:none");

    // 2. Setting APP_OPT must invalidate seal and recompile.
    let after_opt_set = sb.forge(
        &["build"],
        &[("FORGE_FAST_NOOP", "1"), ("FORGE_TRACE", "front"), ("APP_REQ", "r1"), ("APP_OPT", "t1")],
    );
    assert!(after_opt_set.status.success());
    assert!(!is_noop_hit(&after_opt_set), "setting option_env!() var must invalidate seal");
    assert_eq!(sb.run_bin("demo"), "r1:t1");

    // 3. Changing APP_REQ must invalidate seal and recompile.
    wait_for_fs_settle();
    sb.warm_clean_to_active_seal(&["build"], &[("APP_REQ", "r1"), ("APP_OPT", "t1")]);
    let after_req_chg = sb.forge(
        &["build"],
        &[("FORGE_FAST_NOOP", "1"), ("FORGE_TRACE", "front"), ("APP_REQ", "r2"), ("APP_OPT", "t1")],
    );
    assert!(after_req_chg.status.success());
    assert!(!is_noop_hit(&after_req_chg), "changing env!() var must invalidate seal");
    assert_eq!(sb.run_bin("demo"), "r2:t1");

    // 4. Unsetting APP_OPT must invalidate seal and recompile.
    wait_for_fs_settle();
    sb.warm_clean_to_active_seal(&["build"], &[("APP_REQ", "r2"), ("APP_OPT", "t1")]);
    let after_opt_unset = sb.forge(
        &["build"],
        &[("FORGE_FAST_NOOP", "1"), ("FORGE_TRACE", "front"), ("APP_REQ", "r2")],
    );
    assert!(after_opt_unset.status.success());
    assert!(!is_noop_hit(&after_opt_unset), "unsetting option_env!() var must invalidate seal");
    assert_eq!(sb.run_bin("demo"), "r2:none");
}

#[test]
fn mtime_preserving_inode_swap_and_plain_cargo_output_overwrite_invalidate_seal() {
    let sb = Sandbox::new("inode-swap-and-plain-cargo");
    sb.warm_to_active_seal(&["build"], &[]);
    assert_eq!(sb.run_bin("demo"), "v1");

    // 1. Atomic rename (inode swap) preserving exact byte length AND exact mtime.
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        let main_rs = sb.proj().join("src/main.rs");
        let tmp_rs = sb.proj().join("src/.main.rs.swap");
        let orig_md = fs::metadata(&main_rs).unwrap();
        let orig_atime = libc::timespec {
            tv_sec: orig_md.atime() as libc::time_t,
            tv_nsec: orig_md.atime_nsec() as libc::c_long,
        };
        let orig_mtime = libc::timespec {
            tv_sec: orig_md.mtime() as libc::time_t,
            tv_nsec: orig_md.mtime_nsec() as libc::c_long,
        };
        // Exact same byte length ("v1" -> "v9").
        fs::write(&tmp_rs, "fn main() { println!(\"v9\"); }\n").unwrap();
        let cpath = std::ffi::CString::new(tmp_rs.to_str().unwrap()).unwrap();
        let times = [orig_atime, orig_mtime];
        let rc = unsafe { libc::utimensat(libc::AT_FDCWD, cpath.as_ptr(), times.as_ptr(), 0) };
        assert_eq!(rc, 0, "utimensat failed");
        fs::rename(&tmp_rs, &main_rs).unwrap();

        let swapped_md = fs::metadata(&main_rs).unwrap();
        assert_eq!(swapped_md.len(), orig_md.len());
        assert_eq!(
            (swapped_md.mtime(), swapped_md.mtime_nsec()),
            (orig_md.mtime(), orig_md.mtime_nsec())
        );
        assert_ne!(swapped_md.ino(), orig_md.ino(), "expected new inode after atomic rename");

        let after_swap = sb.forge(&["build"], &[("FORGE_FAST_NOOP", "1"), ("FORGE_TRACE", "front")]);
        assert!(after_swap.status.success());
        assert!(
            !is_noop_hit(&after_swap),
            "mtime-preserving inode swap MUST invalidate seal:\n{}",
            String::from_utf8_lossy(&after_swap.stderr)
        );
    }

    // 2. Concurrent/interleaved plain `cargo build` modifying output binary in target/.
    // Note: Cargo itself only tracks mtime so after the inode swap above we clear
    // `.forge-noop` and warm a fresh seal before running plain `cargo build`.
    let _ = fs::remove_dir_all(sb.proj().join("target/debug/.forge-noop"));
    wait_for_fs_settle();
    sb.warm_clean_to_active_seal(&["build"], &[]);
    let plain = sb.cargo(&["build"], &[("RUSTFLAGS", "-C debug-assertions=off")]);
    assert!(
        plain.status.success(),
        "plain cargo build failed: {}",
        String::from_utf8_lossy(&plain.stderr)
    );
    let after_plain = sb.forge(&["build"], &[("FORGE_FAST_NOOP", "1"), ("FORGE_TRACE", "front")]);
    assert!(after_plain.status.success());
    assert!(
        !is_noop_hit(&after_plain),
        "interleaved plain cargo modifying outputs MUST invalidate seal:\n{}",
        String::from_utf8_lossy(&after_plain.stderr)
    );
}

#[test]
fn shadow_mode_multi_crate_workspace_zero_mismatches_and_turbo_hit() {
    let sb = Sandbox::new("ws-shadow-turbo");
    write_multi_crate_workspace(&sb, "seed-v1");

    // 1. `FORGE_FAST_NOOP=shadow` across cold -> pending -> active -> active-shadow
    //    must report 0 mismatches on a multi-crate workspace with build.rs.
    let shadow_env = [("FORGE_FAST_NOOP", "shadow")];
    for attempt in 0..4 {
        let out = sb.forge(&["build"], &shadow_env);
        assert!(
            out.status.success(),
            "workspace shadow attempt {attempt} failed:\n{}",
            String::from_utf8_lossy(&out.stderr)
        );
        assert!(out.stdout.is_empty(), "workspace shadow leaked stdout");
        wait_for_fs_settle();
    }
    let shadow_log = sb.home().join("noop-shadow.log");
    assert!(
        !shadow_log.exists(),
        "multi-crate workspace shadow mode must report 0 mismatches; got:\n{:?}",
        fs::read_to_string(&shadow_log)
    );
    assert_eq!(sb.run_bin("app"), "app:seed-v1");

    // 2. `FORGE_TURBO=true` hits fast-path on the multi-crate workspace, and
    //    editing a `build.rs` watched file in a workspace member invalidates it.
    let turbo_env = [("FORGE_TURBO", "true"), ("FORGE_TRACE", "front,noop")];
    let mut hit = false;
    for _ in 0..4 {
        let out = sb.forge(&["build"], &turbo_env);
        assert!(out.status.success());
        if is_noop_hit(&out) {
            hit = true;
            break;
        }
        wait_for_fs_settle();
    }
    assert!(hit, "expected FORGE_TURBO=true noop_seal_hit on multi-crate workspace");

    fs::write(sb.proj().join("crates/corelib/data/seed.txt"), "seed-v2").unwrap();
    let after = sb.forge(&["build"], &turbo_env);
    assert!(after.status.success());
    assert!(!is_noop_hit(&after), "editing member build.rs input must miss workspace seal");
    assert_eq!(sb.run_bin("app"), "app:seed-v2");

    // 3. Re-warm and verify the `FNOOPSL1` seal decoder parses all watched entries cleanly.
    #[cfg(unix)]
    {
        wait_for_fs_settle();
        let _ = fs::remove_dir_all(sb.proj().join("target/debug/.forge-noop"));
        sb.warm_clean_to_active_seal(&["build"], &[]);
        let seal_dir = sb.proj().join("target/debug/.forge-noop");
        let seal_file = fs::read_dir(&seal_dir)
            .unwrap()
            .flatten()
            .map(|e| e.path())
            .find(|p| p.extension().and_then(|e| e.to_str()) == Some("seal"))
            .expect("expected active seal file in .forge-noop/");
        let (_locks, watched) = decode_seal_paths(&fs::read(&seal_file).unwrap());
        assert!(
            watched.iter().any(|p| p.ends_with("crates/corelib/data/seed.txt")),
            "expected rerun-if-changed seed.txt in decoded seal entries"
        );
        assert!(
            watched.iter().any(|p| p.ends_with("crates/app/src/main.rs")),
            "expected app main.rs in decoded seal entries"
        );
    }
}

#[cfg(unix)]
fn decode_seal_paths(bytes: &[u8]) -> (Vec<PathBuf>, Vec<PathBuf>) {
    use std::ffi::OsStr;
    use std::os::unix::ffi::OsStrExt;

    assert!(bytes.len() > 44 && &bytes[..8] == b"FNOOPSL1");
    let payload = &bytes[..bytes.len() - 32];
    let mut pos = 8 + 4 + 1 + 8 + 32 + 32 + 64; // magic..forge_exe_id

    let take_u32 = |pos: &mut usize| -> u32 {
        let v = u32::from_le_bytes(payload[*pos..*pos + 4].try_into().unwrap());
        *pos += 4;
        v
    };
    let take_bytes = |pos: &mut usize| -> Vec<u8> {
        let len = take_u32(pos) as usize;
        let s = payload[*pos..*pos + len].to_vec();
        *pos += len;
        s
    };
    let take_path = |pos: &mut usize| -> PathBuf {
        PathBuf::from(OsStr::from_bytes(&take_bytes(pos)))
    };

    let _cwd = take_bytes(&mut pos);
    let _seal_path = take_bytes(&mut pos);
    let _profile_name = take_bytes(&mut pos);
    let _profile_desc = take_bytes(&mut pos);

    let argv_len = take_u32(&mut pos);
    for _ in 0..argv_len {
        let _ = take_bytes(&mut pos);
    }
    let lock_len = take_u32(&mut pos);
    let mut locks = Vec::with_capacity(lock_len as usize);
    for _ in 0..lock_len {
        locks.push(take_path(&mut pos));
    }
    let notes_len = take_u32(&mut pos);
    for _ in 0..notes_len {
        let _ = take_bytes(&mut pos);
    }
    let extra_env_len = take_u32(&mut pos);
    for _ in 0..extra_env_len {
        let _ = take_bytes(&mut pos);
        let has_val = payload[pos];
        pos += 1;
        if has_val == 1 {
            let _ = take_bytes(&mut pos);
        }
    }

    let entry_len = take_u32(&mut pos);
    let mut entries = Vec::with_capacity(entry_len as usize);
    for _ in 0..entry_len {
        let path = take_path(&mut pos);
        let tag = payload[pos];
        pos += 1;
        if tag != 0 {
            pos += 64; // FileIdentity is 64 bytes
        }
        entries.push(path);
    }
    assert_eq!(pos, payload.len(), "seal decoder drifted from FNOOPSL1 layout");
    (locks, entries)
}

#[cfg(target_os = "linux")]
fn extract_strace_quoted_path(line: &str, base_dir: &Path) -> Option<PathBuf> {
    let open_paren = line.find('(')?;
    let args = &line[open_paren + 1..];
    let q1 = args.find('"')?;
    let rest = &args[q1 + 1..];
    let q2 = rest.find('"')?;
    let raw = &rest[..q2];
    if raw.is_empty() {
        return None;
    }
    let p = PathBuf::from(raw);
    if p.is_absolute() {
        return Some(p);
    }
    // If `dirfd<path>` precedes the quoted relative path, resolve against it.
    let prefix = &args[..q1];
    if let (Some(lt), Some(gt)) = (prefix.find('<'), prefix.rfind('>'))
        && lt < gt
    {
        return Some(PathBuf::from(&prefix[lt + 1..gt]).join(p));
    }
    Some(base_dir.join(p))
}

/// Linux CI `strace` completeness test (Phase 2.4):
/// Traces a real no-op `forge build` on a multi-crate workspace with `build.rs`
/// and asserts that every regular file read inside the workspace (plus Cargo /
/// toolchain `ENOENT` discovery probes) is recorded in the active `FNOOPSL1` seal.
///
/// Skips gracefully only if `strace` is not installed or ptrace is blocked by
/// the execution environment.
#[cfg(target_os = "linux")]
#[test]
fn linux_strace_completeness_for_fast_noop_seal() {
    use std::collections::HashSet;
    use std::ffi::OsStr;

    let sb = Sandbox::new("strace-completeness");
    let probe_log = sb.root.join("strace-probe.log");
    let probe = Command::new("strace")
        .args(["-f", "-y", "-e", "trace=file", "-o"])
        .arg(&probe_log)
        .args(["--", "true"])
        .output();
    match probe {
        Ok(out) if out.status.success() => {}
        Ok(out) => {
            eprintln!(
                "skipping linux_strace_completeness_for_fast_noop_seal: strace probe failed ({}): {}",
                out.status,
                String::from_utf8_lossy(&out.stderr)
            );
            return;
        }
        Err(e) => {
            eprintln!("skipping linux_strace_completeness_for_fast_noop_seal: strace unavailable ({e})");
            return;
        }
    }

    write_multi_crate_workspace(&sb, "strace-v1");
    let _hit = sb.warm_to_active_seal(&["build"], &[]);

    // Decode all watched paths and lock paths from the active `.seal` file.
    let seal_dir = sb.proj().join("target/debug/.forge-noop");
    let seal_file = fs::read_dir(&seal_dir)
        .unwrap()
        .flatten()
        .map(|e| e.path())
        .find(|p| p.extension().and_then(|e| e.to_str()) == Some("seal"))
        .expect("expected active seal file in .forge-noop/");
    let (lock_paths, watched_paths) = decode_seal_paths(&fs::read(&seal_file).unwrap());
    assert!(!watched_paths.is_empty(), "seal must contain watched entries");

    // Canonicalize watched paths too so symlinked temp dirs (/tmp -> ...) match cleanly.
    let mut watched_all: HashSet<PathBuf> = HashSet::new();
    for p in &watched_paths {
        watched_all.insert(p.clone());
        if let Ok(canon) = fs::canonicalize(p) {
            watched_all.insert(canon);
        }
    }
    let mut locks_all: HashSet<PathBuf> = HashSet::new();
    for p in &lock_paths {
        locks_all.insert(p.clone());
        if let Ok(canon) = fs::canonicalize(p) {
            locks_all.insert(canon);
        }
    }

    // Trace a real no-op `forge build --llvm --offline` with FORGE_FAST_NOOP=0.
    let trace_log = sb.root.join("noop-strace.log");
    let mut cmd = Command::new("strace");
    Sandbox::clean_env(&mut cmd);
    cmd.args([
        "-f",
        "-y",
        "-s",
        "4096",
        "-e",
        "trace=openat,open,stat,lstat,newfstatat,statx,access,faccessat,faccessat2",
        "-o",
    ])
    .arg(&trace_log)
    .args(["--", FORGE, "build", "--llvm", "--offline"])
    .current_dir(sb.proj())
    .env("FORGE_CARGO", env!("CARGO"))
    .env("FORGE_RUSTC", toolchain_rustc())
    .env("FORGE_HOME", sb.home())
    .env("CARGO_HOME", sb.cargo_home())
    .env("FORGE_NATIVE_CACHE", "0")
    .env("CARGO_NET_OFFLINE", "true")
    .env("FORGE_FAST_NOOP", "0");
    let out = cmd.output().unwrap();
    assert!(
        out.status.success(),
        "strace forge build failed:\n{}",
        String::from_utf8_lossy(&out.stderr)
    );

    let proj_raw = sb.proj();
    let proj_canon = fs::canonicalize(&proj_raw).unwrap_or_else(|_| proj_raw.clone());
    let trace_text = fs::read_to_string(&trace_log).expect("expected strace output file");

    let mut checked_reads = 0usize;
    let mut missing_reads: Vec<PathBuf> = Vec::new();
    let mut missing_absent_probes: Vec<PathBuf> = Vec::new();

    let is_under_proj = |p: &Path| p.starts_with(&proj_raw) || p.starts_with(&proj_canon);
    let is_ignored_internal = |p: &Path| {
        let s = p.to_string_lossy();
        if s.contains("/.forge-noop/") || s.ends_with("/.forge-noop") {
            return true;
        }
        matches!(
            p.file_name().and_then(OsStr::to_str),
            Some(".rustc_info.json" | "CACHEDIR.TAG" | ".cargo-lock" | ".cargo-build-lock" | ".cargo-artifact-lock")
        )
    };
    let is_covered = |p: &Path| {
        if watched_all.contains(p) || locks_all.contains(p) {
            return true;
        }
        if let Ok(c) = fs::canonicalize(p)
            && (watched_all.contains(&c) || locks_all.contains(&c))
        {
            return true;
        }
        false
    };

    for line in trace_text.lines() {
        // 1. Successful read-only `open` / `openat`: strace `-y` appends `= <fd><resolved_path>`.
        if (line.contains("openat(") || line.contains("open("))
            && !line.contains("O_DIRECTORY")
            && !line.contains("O_WRONLY")
            && !line.contains("O_RDWR")
            && !line.contains("O_CREAT")
            && let Some(eq_idx) = line.rfind(" = ")
        {
            let rhs = &line[eq_idx + 3..];
            if let (Some(lt), Some(gt)) = (rhs.find('<'), rhs.rfind('>'))
                && lt < gt
            {
                let p = PathBuf::from(&rhs[lt + 1..gt]);
                if is_under_proj(&p) && p.is_file() && !is_ignored_internal(&p) {
                    checked_reads += 1;
                    if !is_covered(&p) && !missing_reads.contains(&p) {
                        missing_reads.push(p);
                    }
                }
            }
        }

        // 2. ENOENT probes for Cargo/toolchain discovery files inside the workspace.
        if line.contains("= -1 ENOENT")
            && let Some(probed) = extract_strace_quoted_path(line, &proj_canon)
            && is_under_proj(&probed)
            && let Some(name) = probed.file_name().and_then(OsStr::to_str)
        {
            let is_discovery_probe = match name {
                "Cargo.toml" | "Cargo.lock" | "rust-toolchain" | "rust-toolchain.toml" => true,
                "config" | "config.toml" => probed.parent().and_then(Path::file_name) == Some(OsStr::new(".cargo")),
                _ => false,
            };
            if is_discovery_probe && !is_covered(&probed) && !missing_absent_probes.contains(&probed) {
                missing_absent_probes.push(probed);
            }
        }
    }

    assert!(
        checked_reads >= 8,
        "strace should have observed >= 8 workspace file reads during no-op build, got {checked_reads}"
    );
    assert!(
        missing_reads.is_empty(),
        "strace completeness failure: files read by Cargo/Forge during no-op build are NOT watched by the seal:\n{missing_reads:#?}"
    );
    assert!(
        missing_absent_probes.is_empty(),
        "strace completeness failure: ENOENT Cargo/toolchain discovery probes are NOT watched by the seal:\n{missing_absent_probes:#?}"
    );
}
