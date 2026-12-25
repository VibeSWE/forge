//! `-h` / `--help` prints the usage to stdout and exits 0, as cargo does, for
//! `forge` itself and for every command Forge answers itself, and runs
//! nothing; a bad option is still a usage error on stderr with status 2.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

/// A scratch `FORGE_HOME`, removed on drop, even when an assertion fails.
struct Home(PathBuf);

impl Home {
    fn new(name: &str) -> Self {
        let dir = std::env::temp_dir().join(format!("forge-help-{name}-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        Home(dir)
    }
}

impl std::ops::Deref for Home {
    type Target = Path;

    fn deref(&self) -> &Path {
        &self.0
    }
}

impl AsRef<Path> for Home {
    fn as_ref(&self) -> &Path {
        &self.0
    }
}

impl Drop for Home {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

/// `forge` with `FORGE_HOME` pointing at `home`.
fn forge(home: &Path) -> Command {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_forge"));
    cmd.env("FORGE_HOME", home);
    cmd
}

fn run(home: &Path, args: &[&str]) -> Output {
    forge(home).args(args).output().unwrap()
}

fn text(bytes: &[u8]) -> String {
    String::from_utf8_lossy(bytes).into_owned()
}

#[test]
fn help_prints_the_usage_to_stdout_and_exits_zero() {
    for args in [&["--help"][..], &["-h"], &["help"]] {
        let out = Command::new(env!("CARGO_BIN_EXE_forge")).args(args).output().unwrap();
        let err = text(&out.stderr);
        assert_eq!(out.status.code(), Some(0), "{args:?}: {err}");
        let stdout = text(&out.stdout);
        assert!(stdout.contains("usage:") && stdout.contains("forge gen out.fir"), "{args:?}: {stdout}");
        assert!(stdout.contains("FORGE_TURBO=true|1"), "{args:?}: missing FORGE_TURBO in help:\n{stdout}");
        assert!(stdout.contains("FORGE_FAST_NOOP=1|shadow|0"), "{args:?}: missing FORGE_FAST_NOOP in help:\n{stdout}");
        assert!(stdout.contains("FORGE_CGU_CACHE=1|verify|0"), "{args:?}: missing FORGE_CGU_CACHE in help:\n{stdout}");
        assert!(stdout.contains("FORGE_LINKER=auto|wild|mold|lld|system"), "{args:?}: missing FORGE_LINKER in help:\n{stdout}");
        assert!(out.stderr.is_empty(), "{args:?}: {err}");
    }
}

#[test]
fn a_bad_option_is_still_a_usage_error() {
    let out = Command::new(env!("CARGO_BIN_EXE_forge")).args(["gen", "--bogus"]).output().unwrap();
    assert_eq!(out.status.code(), Some(2));
    assert!(out.stdout.is_empty(), "{}", text(&out.stdout));
    assert!(text(&out.stderr).contains("usage:"));
}

/// `forge help CMD` for a command Forge answers itself is `forge CMD --help`,
/// not cargo's `help`, which knows no such command.
#[test]
fn help_for_a_forge_command_prints_its_usage() {
    let home = Home::new("command");
    let call = |args: &[&str]| {
        forge(&home).args(args).current_dir(&home).env("FORGE_CARGO", "forge-test-no-such-cargo").output().unwrap()
    };
    for cmd in [
        "store", "worktree", "du", "dist", "cross", "setup", "doctor", "self-update", "audit", "unused", "outdated", "size",
        "bloat", "timings", "watch", "docker",
    ] {
        let help = call(&["help", cmd]);
        let flag = call(&[cmd, "--help"]);
        let err = text(&help.stderr);
        assert_eq!(help.status.code(), flag.status.code(), "forge help {cmd}: {err}");
        assert_eq!((help.stdout, help.stderr), (flag.stdout, flag.stderr), "forge help {cmd}");
    }
}

/// `-h` / `--help` after a `forge store` subcommand prints its usage and
/// runs nothing.
#[test]
fn store_subcommands_print_their_usage_for_help() {
    let home = Home::new("store");
    // Something `gc --all` would remove, were it run.
    let blob = home.join("store/v2/blobs/ab/keep");
    fs::create_dir_all(blob.parent().unwrap()).unwrap();
    fs::write(&blob, b"keep").unwrap();
    for (args, usage) in [
        (&["gc", "--help"][..], "usage: forge store gc [--older-than AGE]"),
        (&["gc", "--all", "-h"], "usage: forge store gc [--older-than AGE]"),
        (&["verify", "--help"], "usage: forge store verify [--dry-run]"),
        (&["status", "-h"], "usage: forge store status"),
        (&["path", "--help"], "usage: forge store path"),
    ] {
        let out = forge(&home).arg("store").args(args).current_dir(&home).env_remove("FORGE_STORE").output().unwrap();
        let (stdout, stderr) = (text(&out.stdout), text(&out.stderr));
        assert_eq!(out.status.code(), Some(0), "{args:?}: {stdout}{stderr}");
        assert!(stdout.starts_with(usage), "{args:?}: {stdout}{stderr}");
        assert!(stderr.is_empty(), "{args:?}: {stderr}");
        assert!(blob.exists(), "{args:?} ran the command");
    }
}

/// `forge store s3 check --help` prints the usage and contacts nothing, as
/// `forge store s3 --help` does; other extra arguments are still an error.
#[test]
fn s3_check_help_prints_the_usage() {
    let home = Home::new("s3");
    let call = |args: &[&str]| {
        let mut cmd = forge(&home);
        cmd.args(args).env("FORGE_OFFLINE", "1");
        for (name, _) in std::env::vars_os() {
            if name.to_string_lossy().starts_with("FORGE_STORE_S3") {
                cmd.env_remove(name);
            }
        }
        cmd.output().unwrap()
    };
    for args in [&["store", "s3", "check", "--help"][..], &["store", "s3", "check", "-h"], &["store", "s3", "--help"]] {
        let out = call(args);
        let (stdout, stderr) = (text(&out.stdout), text(&out.stderr));
        assert_eq!(out.status.code(), Some(0), "{args:?}: {stderr}");
        assert_eq!(stdout, "usage: forge store s3 check\n", "{args:?}: {stderr}");
        assert_eq!(stderr, "", "{args:?}");
    }
    let out = call(&["store", "s3", "check", "--bogus"]);
    assert_eq!(out.status.code(), Some(2));
    assert_eq!(text(&out.stdout), "");
    assert_eq!(text(&out.stderr), "usage: forge store s3 check\n");
}

/// `forge worktree --help` prints the usage to stdout and exits 0, as
/// `forge worktree seed --help` does; a missing or unknown subcommand is
/// still an error.
#[cfg(unix)]
#[test]
fn worktree_help_goes_to_stdout() {
    let home = Home::new("worktree");
    for args in [&["worktree", "--help"][..], &["worktree", "-h"], &["worktree", "seed", "--help"]] {
        let out = run(&home, args);
        let (stdout, stderr) = (text(&out.stdout), text(&out.stderr));
        assert_eq!(out.status.code(), Some(0), "{args:?}: {stderr}");
        assert!(stdout.starts_with("usage: forge worktree seed"), "{args:?}\nstdout: {stdout}\nstderr: {stderr}");
        assert_eq!(stderr, "", "{args:?}");
    }
    for args in [&["worktree"][..], &["worktree", "bogus"], &["worktree", "--help", "seed"]] {
        let out = run(&home, args);
        let stderr = text(&out.stderr);
        assert_eq!(out.status.code(), Some(2), "{args:?}: {stderr}");
        assert_eq!(text(&out.stdout), "", "{args:?}");
        assert!(stderr.starts_with("usage: forge worktree seed"), "{args:?}: {stderr}");
    }
}

/// `forge audit --help` prints the usage to stdout; errors keep it on stderr.
#[test]
fn audit_help_goes_to_stdout() {
    let home = Home::new("audit");
    for help in ["--help", "-h"] {
        let out = run(&home, &["audit", help]);
        let (stdout, stderr) = (text(&out.stdout), text(&out.stderr));
        assert_eq!(out.status.code(), Some(0), "{stderr}");
        assert!(stdout.starts_with("usage: forge audit"), "stdout: {stdout}\nstderr: {stderr}");
        assert_eq!(stderr, "");
    }
    let out = run(&home, &["audit", "--frobnicate"]);
    assert_eq!(out.status.code(), Some(2));
    assert_eq!(text(&out.stdout), "");
    assert!(text(&out.stderr).contains("usage: forge audit"));
}

/// `forge size --help` (and its alias `forge bloat`) prints the usage to
/// stdout; errors stay on stderr.
#[test]
fn size_help_goes_to_stdout() {
    let home = Home::new("size");
    for args in [["size", "--help"], ["size", "-h"], ["bloat", "--help"]] {
        let out = run(&home, &args);
        let (stdout, stderr) = (text(&out.stdout), text(&out.stderr));
        assert_eq!(out.status.code(), Some(0), "{args:?}: {stderr}");
        assert!(stdout.starts_with("usage: forge size"), "{args:?}\nstdout: {stdout}\nstderr: {stderr}");
        assert_eq!(stderr, "", "{args:?}");
    }
    let out = run(&home, &["size", "--bogus"]);
    assert_eq!(out.status.code(), Some(2));
    assert_eq!(text(&out.stdout), "");
    assert!(text(&out.stderr).contains("unknown option --bogus"));
}

/// `forge timings --help` prints the usage to stdout.
#[test]
fn timings_help_goes_to_stdout() {
    let home = Home::new("timings");
    for args in [["timings", "--help"], ["timings", "-h"]] {
        let out = run(&home, &args);
        let (stdout, stderr) = (text(&out.stdout), text(&out.stderr));
        assert_eq!(out.status.code(), Some(0), "{args:?}: {stderr}");
        assert!(stdout.starts_with("usage: forge timings"), "{args:?}\nstdout: {stdout}\nstderr: {stderr}");
        assert_eq!(stderr, "", "{args:?}");
    }
}

/// `forge self-update --help` prints the usage to stdout; a bad argument
/// still goes to stderr.
#[test]
fn self_update_help_goes_to_stdout() {
    let home = Home::new("self-update");
    let call = |args: &[&str]| forge(&home).args(args).env("FORGE_OFFLINE", "1").output().unwrap();
    for args in [["self-update", "--help"], ["self-update", "-h"]] {
        let out = call(&args);
        let (stdout, stderr) = (text(&out.stdout), text(&out.stderr));
        assert_eq!(out.status.code(), Some(0), "{args:?}: {stderr}");
        assert!(stdout.starts_with("usage: forge self-update"), "{args:?}\nstdout: {stdout}\nstderr: {stderr}");
        assert_eq!(stderr, "", "{args:?}");
    }
    let out = call(&["self-update", "--bogus"]);
    let stderr = text(&out.stderr);
    assert_eq!(out.status.code(), Some(2));
    assert_eq!(text(&out.stdout), "");
    assert!(stderr.contains("unknown argument: --bogus") && stderr.contains("usage: forge self-update"), "{stderr}");
}

/// A leading `+TOOLCHAIN` selector reaches Forge built-in commands (`doctor`,
/// `--help`, `help <cmd>`, `store`, `--forge-version`) instead of forwarding
/// them to `cargo`; bare `+` and arguments after `--` are not selectors.
#[test]
fn leading_toolchain_reaches_builtins_and_handles_edge_cases() {
    let home = Home::new("plus-toolchain");
    let no_cargo = home.join("forge-test-no-such-cargo");
    let call_no_cargo = |args: &[&str]| {
        forge(&home)
            .args(args)
            .current_dir(&home)
            .env("FORGE_CARGO", &no_cargo)
            .env_remove("FORGE_RUSTC")
            .env_remove("FORGE_STORE")
            .output()
            .unwrap()
    };

    // `forge +<tc> --help` / `-h` / `help` print Forge's own usage.
    for args in [
        &["+nightly-2026-11-13", "--help"][..],
        &["+nightly-2026-11-13", "-h"],
        &["+nightly-2026-11-13", "help"],
    ] {
        let out = call_no_cargo(args);
        let (stdout, stderr) = (text(&out.stdout), text(&out.stderr));
        assert_eq!(out.status.code(), Some(0), "{args:?}: {stderr}");
        assert!(stdout.contains("usage:") && stdout.contains("forge doctor"), "{args:?}: {stdout}");
        assert_eq!(stderr, "", "{args:?}");
    }

    // `forge +<tc> help doctor` and `forge +<tc> doctor --help` print doctor's usage.
    for args in [
        &["+nightly-2026-11-13", "help", "doctor"][..],
        &["+nightly-2026-11-13", "doctor", "--help"],
        &["+nightly-2026-11-13", "doctor", "-h"],
    ] {
        let out = call_no_cargo(args);
        let (stdout, stderr) = (text(&out.stdout), text(&out.stderr));
        assert_eq!(out.status.code(), Some(0), "{args:?}: {stderr}");
        assert_eq!(stdout, "usage: forge doctor\n", "{args:?}");
        assert_eq!(stderr, "", "{args:?}");
    }

    // Unknown flag to `forge +<tc> doctor` is doctor's usage error (exit 2), not cargo's.
    let bad_flag = call_no_cargo(&["+nightly-2026-11-13", "doctor", "--json"]);
    assert_eq!(bad_flag.status.code(), Some(2));
    assert_eq!(text(&bad_flag.stdout), "");
    assert_eq!(text(&bad_flag.stderr), "usage: forge doctor\n");

    // `forge +<tc> doctor` runs Forge's doctor with the requested toolchain, never cargo.
    let rustup_home = home.join("rustup");
    fs::create_dir_all(&rustup_home).unwrap();
    let missing_tc = forge(&home)
        .args(["+forge-test-missing-tc", "doctor"])
        .current_dir(&home)
        .env("RUSTUP_HOME", &rustup_home)
        .env_remove("FORGE_CARGO")
        .env_remove("FORGE_RUSTC")
        .env_remove("RUSTUP_TOOLCHAIN")
        .output()
        .unwrap();
    let (stdout, stderr) = (text(&missing_tc.stdout), text(&missing_tc.stderr));
    assert_eq!(missing_tc.status.code(), Some(1), "stdout: {stdout}\nstderr: {stderr}");
    assert!(stdout.contains("FAIL  toolchain  toolchain `forge-test-missing-tc` not found"), "{stdout}");
    assert!(!stderr.contains("no such command: doctor"), "{stderr}");

    // Other Forge built-ins accept a leading `+TOOLCHAIN` without forwarding to cargo.
    let store_path = call_no_cargo(&["+nightly-2026-11-13", "store", "path"]);
    assert_eq!(store_path.status.code(), Some(0), "{}", text(&store_path.stderr));
    assert!(text(&store_path.stdout).trim().ends_with("store"), "{}", text(&store_path.stdout));

    let fv = call_no_cargo(&["+nightly-2026-11-13", "--forge-version"]);
    assert_eq!(fv.status.code(), Some(0), "{}", text(&fv.stderr));
    assert!(text(&fv.stdout).starts_with("forge "), "{}", text(&fv.stdout));

    // Bare `+` (empty toolchain) is not treated as a valid selector for built-ins.
    for args in [&["+"][..], &["+", "doctor"], &["--", "+nightly", "build"]] {
        let out = call_no_cargo(args);
        let stdout = text(&out.stdout);
        assert_ne!(out.status.code(), Some(0), "{args:?}: stdout={stdout}");
        assert!(!stdout.contains("Forge works") && !stdout.contains("Forge is broken"), "{args:?}: {stdout}");
    }
}
