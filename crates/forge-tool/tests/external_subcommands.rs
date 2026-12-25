//! End-to-end integration tests for third-party Cargo subcommand forwarding
//! (`cargo-ndk`, `cargo-nextest`, Cargo `[alias]` to external subcommands,
//! custom binary names, and `--no-llvm-fallback` enforcement).
#![cfg(unix)]

mod common;

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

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

fn clean_forge_cmd(bin: &Path, ws: &Path, plugin_dir: &Path, fake_backend: &Path, rustc_shim: &Path, dir: &Path) -> Command {
    let mut cmd = Command::new(bin);
    for (name, _) in std::env::vars_os() {
        let name = name.to_string_lossy().into_owned();
        let ours = ["CARGO", "RUST", "FORGE_", "__FORGE_"].iter().any(|p| name.starts_with(p));
        if ours && !matches!(name.as_str(), "CARGO_HOME" | "RUSTUP_HOME") {
            cmd.env_remove(name);
        }
    }
    let orig_path = std::env::var_os("PATH").unwrap_or_default();
    let new_path = std::env::join_paths(std::iter::once(plugin_dir.to_path_buf()).chain(std::env::split_paths(&orig_path))).unwrap();
    cmd.env_remove("CI")
        .current_dir(ws)
        .env("PATH", new_path)
        .env("FORGE_BACKEND", fake_backend)
        .env("FORGE_CARGO", env!("CARGO"))
        .env("FORGE_RUSTC", rustc_shim)
        .env("FORGE_HOME", dir.join("home"))
        .env("FORGE_STORE", dir.join("store"))
        .env("FORGE_NATIVE_CACHE", "0")
        .env("CARGO_NET_OFFLINE", "true");
    cmd
}

fn make_sandbox(tag: &str) -> (PathBuf, PathBuf, PathBuf, PathBuf, PathBuf, PathBuf) {
    let dir = std::env::temp_dir().join(format!("forge-ext-subcmd-{}-{tag}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    let ws = dir.join("ws");
    fs::create_dir_all(ws.join("src")).unwrap();
    fs::write(
        ws.join("Cargo.toml"),
        "[package]\nname = \"demo\"\nversion = \"0.1.0\"\nedition = \"2021\"\n",
    )
    .unwrap();
    fs::write(ws.join("src/lib.rs"), "pub fn val() -> u32 { 7 }\n#[test]\nfn it_works() { assert_eq!(val(), 7); }\n").unwrap();

    let fake_backend = dir.join(format!("librustc_codegen_forge.{}", std::env::consts::DLL_EXTENSION));
    fs::write(&fake_backend, b"fake-backend").unwrap();
    let calls = dir.join("calls");
    let rustc_shim = dir.join("bin/rustc");
    common::write_executable(
        &rustc_shim,
        &format!(
            "#!/bin/sh\n\
             crate=''\n\
             be=llvm\n\
             emit_link=0\n\
             prev=''\n\
             for a in \"$@\"; do\n\
                 case \"$prev\" in\n\
                     --crate-name) crate=\"$a\" ;;\n\
                     -Z) case \"$a\" in codegen-backend=*) be=forge ;; esac ;;\n\
                 esac\n\
                 case \"$a\" in\n\
                     --crate-name=*) crate=\"${{a#--crate-name=}}\" ;;\n\
                     -Zcodegen-backend=*) be=forge ;;\n\
                     --emit=*link*) emit_link=1 ;;\n\
                 esac\n\
                 prev=\"$a\"\n\
             done\n\
             if [ -n \"$crate\" ] && [ \"$emit_link\" = 1 ]; then\n\
                 echo \"$crate $be strict=${{__FORGE_NO_LLVM_FALLBACK:-0}}\" >> {calls:?}\n\
                 if [ \"${{TEST_FAIL_FORGE:-0}}\" = 1 ] && [ \"$be\" = forge ]; then\n\
                     echo '{{\"$message_type\":\"diagnostic\",\"message\":\"forge failed to compile demo.cgu.0: unsupported\"}}' >&2\n\
                     exit 101\n\
                 fi\n\
             fi\n\
             n=$#\n\
             i=0\n\
             skip_next=0\n\
             while [ \"$i\" -lt \"$n\" ]; do\n\
                 a=\"$1\"\n\
                 shift\n\
                 i=$((i + 1))\n\
                 if [ \"$skip_next\" = 1 ]; then\n\
                     skip_next=0\n\
                     continue\n\
                 fi\n\
                 case \"$a\" in\n\
                     -Zcodegen-backend=*) continue ;;\n\
                     -Z)\n\
                         if [ \"$i\" -lt \"$n\" ]; then\n\
                             case \"$1\" in\n\
                                 codegen-backend=*) skip_next=1; continue ;;\n\
                             esac\n\
                         fi\n\
                         ;;\n\
                 esac\n\
                 set -- \"$@\" \"$a\"\n\
             done\n\
             exec {rustc:?} \"$@\"\n",
            calls = calls,
            rustc = toolchain_rustc(),
        ),
    );
    let plugin_dir = dir.join("plugins");
    fs::create_dir_all(&plugin_dir).unwrap();
    (dir, ws, plugin_dir, fake_backend, rustc_shim, calls)
}

#[test]
fn forge_ndk_routes_nested_cargo_build_through_forge_and_honours_no_llvm_fallback() {
    let (dir, ws, plugin_dir, fake_backend, rustc_shim, calls) = make_sandbox("ndk");
    let log = dir.join("ndk.log");

    // Mock `cargo-ndk`: checks `$CARGO --version`, `$CARGO metadata`, then runs
    // `$CARGO build --no-store --offline`.
    common::write_executable(
        &plugin_dir.join("cargo-ndk"),
        &format!(
            "#!/bin/sh\n\
             set -eu\n\
             echo \"args=$*\" >> {log:?}\n\
             ver=\"$(\"$CARGO\" --version)\"\n\
             echo \"ver=$ver\" >> {log:?}\n\
             case \"$ver\" in cargo\\ *) ;; *) echo \"unexpected version: $ver\" >&2; exit 2 ;; esac\n\
             \"$CARGO\" metadata --no-deps --format-version 1 >/dev/null\n\
             exec \"$CARGO\" build --offline\n",
            log = log,
        ),
    );

    // 1. `FORGE_NO_LLVM_FALLBACK=1 forge ndk -t arm64-v8a build` compiles through Forge.
    let out1 = clean_forge_cmd(Path::new(FORGE), &ws, &plugin_dir, &fake_backend, &rustc_shim, &dir)
        .args(["ndk", "-t", "arm64-v8a", "build"])
        .env("FORGE_NO_LLVM_FALLBACK", "1")
        .output()
        .unwrap();
    let stderr1 = String::from_utf8_lossy(&out1.stderr);
    let recorded1 = fs::read_to_string(&calls).unwrap_or_default();
    assert!(out1.status.success(), "forge ndk failed:\nstderr:\n{stderr1}\ncalls:\n{recorded1}");
    assert!(recorded1.contains("demo forge strict=1\n"), "nested build must use Forge with strict mode:\n{recorded1}");
    assert!(stderr1.contains("forge: "), "expected forge summary line:\n{stderr1}");
    assert!(
        fs::read_to_string(&log).unwrap().contains("args=ndk -t arm64-v8a build\n"),
        "cargo-ndk must receive its original arguments"
    );

    // 2. Leading `--no-llvm-fallback` before `ndk` forwards `FORGE_NO_LLVM_FALLBACK=1`
    // and fails hard when the Forge backend fails instead of falling back to LLVM.
    let _ = fs::remove_dir_all(ws.join("target"));
    let _ = fs::remove_dir_all(dir.join("store"));
    let _ = fs::remove_file(&calls);
    let out2 = clean_forge_cmd(Path::new(FORGE), &ws, &plugin_dir, &fake_backend, &rustc_shim, &dir)
        .args(["--no-llvm-fallback", "ndk", "-t", "arm64-v8a", "build"])
        .env("TEST_FAIL_FORGE", "1")
        .output()
        .unwrap();
    let stderr2 = String::from_utf8_lossy(&out2.stderr);
    let recorded2 = fs::read_to_string(&calls).unwrap_or_default();
    let _ = fs::remove_dir_all(&dir);
    assert!(!out2.status.success(), "expected strict forge ndk failure:\nstderr:\n{stderr2}\ncalls:\n{recorded2}");
    assert!(recorded2.contains("demo forge strict=1\n"), "calls:\n{recorded2}");
    assert!(!recorded2.contains("demo llvm"), "must not fall back to LLVM:\n{recorded2}");
    assert!(stderr2.contains("--no-llvm-fallback forbids that"), "expected strict refusal diagnostic:\n{stderr2}");
}

#[test]
fn forge_nextest_and_alias_work_with_custom_bin_name() {
    let (dir, ws, plugin_dir, fake_backend, rustc_shim, calls) = make_sandbox("nextest");

    // Symlink Forge under a custom binary name (matching `--bin-name` / `rforge`).
    let custom_bin = dir.join("custom-bin/myforge");
    fs::create_dir_all(custom_bin.parent().unwrap()).unwrap();
    std::os::unix::fs::symlink(FORGE, &custom_bin).unwrap();

    // Mock `cargo-nextest`: runs `$CARGO --version`, `$CARGO metadata`, and
    // `$CARGO test --no-run --no-store --offline`.
    common::write_executable(
        &plugin_dir.join("cargo-nextest"),
        "#!/bin/sh\n\
         set -eu\n\
         \"$CARGO\" --version >/dev/null\n\
         \"$CARGO\" metadata --no-deps --format-version 1 >/dev/null\n\
         exec \"$CARGO\" test --no-run --no-store --offline\n",
    );

    // 1. Direct `myforge nextest run` routes through Forge without recursion.
    let out1 = clean_forge_cmd(&custom_bin, &ws, &plugin_dir, &fake_backend, &rustc_shim, &dir)
        .args(["nextest", "run"])
        .env("FORGE_NO_LLVM_FALLBACK", "1")
        .output()
        .unwrap();
    let stderr1 = String::from_utf8_lossy(&out1.stderr);
    let recorded1 = fs::read_to_string(&calls).unwrap_or_default();
    assert!(out1.status.success(), "myforge nextest run failed:\nstderr:\n{stderr1}\ncalls:\n{recorded1}");
    assert!(recorded1.contains("demo forge strict=1\n"), "nextest must build through Forge:\n{recorded1}");

    // 2. Cargo `[alias]` expanding to `nextest run` also routes through Forge.
    fs::create_dir_all(ws.join(".cargo")).unwrap();
    fs::write(ws.join(".cargo/config.toml"), "[alias]\nnt = \"nextest run\"\n").unwrap();
    let _ = fs::remove_dir_all(ws.join("target"));
    let _ = fs::remove_file(&calls);
    let out2 = clean_forge_cmd(&custom_bin, &ws, &plugin_dir, &fake_backend, &rustc_shim, &dir)
        .args(["nt"])
        .env("FORGE_NO_LLVM_FALLBACK", "1")
        .output()
        .unwrap();
    let stderr2 = String::from_utf8_lossy(&out2.stderr);
    let recorded2 = fs::read_to_string(&calls).unwrap_or_default();
    let _ = fs::remove_dir_all(&dir);
    assert!(out2.status.success(), "myforge nt alias failed:\nstderr:\n{stderr2}\ncalls:\n{recorded2}");
    assert!(recorded2.contains("demo forge strict=1\n"), "alias to nextest must build through Forge:\n{recorded2}");
}

#[test]
fn global_cargo_flags_before_an_external_subcommand_keep_its_builds_on_forge() {
    let (dir, ws, plugin_dir, fake_backend, rustc_shim, calls) = make_sandbox("globals");
    let log = dir.join("plugin.log");
    common::write_executable(
        &plugin_dir.join("cargo-ndk"),
        &format!(
            "#!/bin/sh\necho \"args=$*\" >> {log:?}\nexec \"$CARGO\" build --no-store --offline\n"
        ),
    );
    let run = |args: &[&str]| {
        let _ = fs::remove_dir_all(ws.join("target"));
        let _ = fs::remove_file(&calls);
        let _ = fs::remove_file(&log);
        let out = clean_forge_cmd(
            Path::new(FORGE),
            &ws,
            &plugin_dir,
            &fake_backend,
            &rustc_shim,
            &dir,
        )
        .args(args)
        .output()
        .unwrap();
        (
            out.status,
            String::from_utf8_lossy(&out.stderr).into_owned(),
            fs::read_to_string(&calls).unwrap_or_default(),
        )
    };

    for globals in [
        &["--offline"][..],
        &["--locked", "-v"],
        &["--config", "net.offline=true"],
        &["--color=never"],
    ] {
        let (status, stderr, compiled) = run(&[globals, &["ndk", "build"]].concat());
        assert!(status.success(), "{globals:?}:\n{stderr}");
        assert_eq!(
            fs::read_to_string(&log).unwrap(),
            "args=ndk build\n",
            "{globals:?}: Cargo does not pass its flags on"
        );
        assert!(
            compiled.contains("demo forge "),
            "{globals:?} must build through Forge:\n{compiled}\n{stderr}"
        );
    }

    // Cargo refuses a flag it cannot read before it starts the subcommand.
    let (status, stderr, _) = run(&["--config", "garbage", "ndk", "build"]);
    let started = log.exists();
    let _ = fs::remove_dir_all(&dir);
    assert_eq!(status.code(), Some(101), "{stderr}");
    assert!(
        stderr.contains("--config argument `garbage`"),
        "expected Cargo's own message:\n{stderr}"
    );
    assert!(!started, "the subcommand must not start");
}

#[test]
fn plugin_alias_can_repeat_global_cargo_flags() {
    let (dir, ws, plugin_dir, fake_backend, rustc_shim, calls) = make_sandbox("alias-globals");
    fs::create_dir_all(ws.join(".cargo")).unwrap();
    fs::write(
        ws.join(".cargo/config.toml"),
        r#"[alias]
q = "-q probe"
off = "--offline probe"
o1 = "--offline o2"
o2 = "--offline probe"
a1 = "-q a2"
a2 = "-q probe"
"#,
    )
    .unwrap();
    common::write_executable(
        &plugin_dir.join("cargo-probe"),
        "#!/bin/sh\nexec \"$CARGO\" build --no-store --offline\n",
    );

    for args in [
        &["-q", "q"][..],
        &["--offline", "off"],
        &["o1"],
        &["--offline", "o1"],
        &["-q", "o1"],
        &["a1"],
        &["-q", "a1"],
    ] {
        let _ = fs::remove_dir_all(ws.join("target"));
        let _ = fs::remove_file(&calls);
        let out = clean_forge_cmd(
            Path::new(FORGE),
            &ws,
            &plugin_dir,
            &fake_backend,
            &rustc_shim,
            &dir,
        )
        .args(args)
        .output()
        .unwrap();
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(out.status.success(), "{args:?}:\n{stderr}");
        let compiled = fs::read_to_string(&calls).unwrap_or_default();
        assert!(
            compiled.contains("demo forge "),
            "{args:?} must build through Forge:\n{compiled}\n{stderr}"
        );
    }
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn plugin_alias_verbosity_matches_cargo() {
    let (dir, ws, plugin_dir, fake_backend, rustc_shim, _) = make_sandbox("alias-verbosity");
    fs::create_dir_all(ws.join(".cargo")).unwrap();
    fs::write(
        ws.join(".cargo/config.toml"),
        r#"[alias]
q = "-q probe"
loud = "--verbose probe"
outer = "-v q"
reverse = "--quiet loud"
duplicate = "-q -q loud"
"#,
    )
    .unwrap();
    let log = dir.join("plugin.log");
    common::write_executable(
        &plugin_dir.join("cargo-probe"),
        &format!("#!/bin/sh\ntouch {log:?}\n"),
    );
    let run = |args: &[&str]| {
        let _ = fs::remove_file(&log);
        clean_forge_cmd(
            Path::new(FORGE),
            &ws,
            &plugin_dir,
            &fake_backend,
            &rustc_shim,
            &dir,
        )
        .args(args)
        .output()
        .unwrap()
    };

    for args in [
        ["-v", "q"],
        ["-vv", "q"],
        ["-q", "loud"],
        ["--verbose", "outer"],
        ["--quiet", "reverse"],
    ] {
        let out = run(&args);
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert_eq!(out.status.code(), Some(101), "{args:?}:\n{stderr}");
        assert!(
            stderr.contains("cannot set both --verbose and --quiet"),
            "{args:?}:\n{stderr}"
        );
        assert!(!log.exists(), "{args:?} must not start the plugin");
    }

    // Cargo parses intermediate aliases but only combines the command line
    // and the final expansion when setting verbosity.
    for name in ["outer", "reverse"] {
        let out = run(&[name]);
        assert!(out.status.success() && log.exists(), "{name}: {out:?}");
    }
    let out = run(&["duplicate"]);
    assert_eq!(out.status.code(), Some(1), "{out:?}");
    assert!(String::from_utf8_lossy(&out.stderr).contains("cannot be used multiple times"));
    assert!(!log.exists());
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn plugin_alias_uses_the_command_line_directory_for_config_and_dispatch() {
    let (dir, ws, plugin_dir, fake_backend, rustc_shim, _) = make_sandbox("alias-directory");
    let sub = ws.join("sub");
    fs::create_dir_all(sub.join(".cargo")).unwrap();
    fs::write(sub.join("extra.toml"), "[net]\noffline = true\n").unwrap();
    fs::write(
        sub.join(".cargo/config.toml"),
        r#"[alias]
conf = "--config extra.toml probe"
change = "-C missing conf"
attached = "-Cmissing probe"
both = "-C=missing --config extra.toml probe"
"#,
    )
    .unwrap();
    common::write_executable(
        &plugin_dir.join("cargo-probe"),
        "#!/bin/sh\npwd -P\necho \"$CARGO\"\n",
    );

    let expected = format!(
        "{}\n{}\n",
        sub.canonicalize().unwrap().display(),
        Path::new(FORGE).canonicalize().unwrap().display()
    );
    for name in ["conf", "change", "attached", "both"] {
        let out = clean_forge_cmd(
            Path::new(FORGE),
            &ws,
            &plugin_dir,
            &fake_backend,
            &rustc_shim,
            &dir,
        )
        .args(["-Zunstable-options", "-C", "sub", name])
        .output()
        .unwrap();
        assert!(out.status.success(), "{name}: {out:?}");
        assert_eq!(String::from_utf8(out.stdout).unwrap(), expected, "{name}");
    }
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn cargo_unstable_help_does_not_start_the_plugin() {
    let (dir, ws, plugin_dir, fake_backend, rustc_shim, _) = make_sandbox("unstable-help");
    let log = dir.join("plugin.log");
    common::write_executable(
        &plugin_dir.join("cargo-probe"),
        &format!("#!/bin/sh\ntouch {log:?}\n"),
    );

    for args in [
        &["-Zhelp", "probe"][..],
        &["-Z", "help", "probe"],
        &["-Z=help", "probe"],
    ] {
        let out = clean_forge_cmd(
            Path::new(FORGE),
            &ws,
            &plugin_dir,
            &fake_backend,
            &rustc_shim,
            &dir,
        )
        .args(args)
        .output()
        .unwrap();
        assert!(
            out.status.success(),
            "{args:?}:\n{}",
            String::from_utf8_lossy(&out.stderr)
        );
        assert!(!log.exists(), "{args:?} must not start the plugin");
        let stdout = String::from_utf8_lossy(&out.stdout);
        assert!(
            stdout.contains("-Z unstable-options"),
            "{args:?} expected Cargo's unstable flags:\n{stdout}"
        );
    }
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn no_llvm_fallback_refuses_external_subcommand_bypass_via_forge_flags_or_tool_override() {
    let (dir, ws, plugin_dir, fake_backend, rustc_shim, calls) = make_sandbox("bypass");

    common::write_executable(
        &plugin_dir.join("cargo-ndk"),
        "#!/bin/sh\n\
         exec \"$CARGO\" build --no-store --offline\n",
    );
    common::write_executable(
        &plugin_dir.join("cargo-stripwrap"),
        "#!/bin/sh\n\
         RUSTC_WRAPPER='' exec \"$CARGO\" build --no-store --offline\n",
    );

    // 1. A flag of Forge's builds before `ndk` cannot be dispatched directly and
    // would fall through to plain cargo: refuse under `FORGE_NO_LLVM_FALLBACK=1`.
    let out1 = clean_forge_cmd(Path::new(FORGE), &ws, &plugin_dir, &fake_backend, &rustc_shim, &dir)
        .args(["--no-store", "ndk", "-t", "arm64-v8a", "build"])
        .env("FORGE_NO_LLVM_FALLBACK", "1")
        .output()
        .unwrap();
    let stderr1 = String::from_utf8_lossy(&out1.stderr);
    assert!(
        !out1.status.success(),
        "expected refusal when a flag would bypass Forge:\n{stderr1}"
    );
    assert!(
        stderr1.contains("external subcommand `ndk` would run through plain cargo and bypass Forge")
            && stderr1.contains("--no-llvm-fallback forbids that"),
        "unexpected stderr:\n{stderr1}"
    );
    assert!(!calls.exists(), "must not have compiled anything via plain cargo");

    // 2. A plugin that clears `RUSTC_WRAPPER=""` before running `$CARGO build`
    // would bypass Forge: refuse under `FORGE_NO_LLVM_FALLBACK=1`.
    let out2 = clean_forge_cmd(Path::new(FORGE), &ws, &plugin_dir, &fake_backend, &rustc_shim, &dir)
        .args(["stripwrap"])
        .env("FORGE_NO_LLVM_FALLBACK", "1")
        .output()
        .unwrap();
    let stderr2 = String::from_utf8_lossy(&out2.stderr);
    let _ = fs::remove_dir_all(&dir);
    assert!(!out2.status.success(), "expected refusal when plugin overrides RUSTC_WRAPPER:\n{stderr2}");
    assert!(
        stderr2.contains("a cargo subcommand overrode RUSTC/RUSTC_WRAPPER/RUSTDOC and would bypass Forge")
            && stderr2.contains("--no-llvm-fallback forbids that"),
        "unexpected stderr:\n{stderr2}"
    );
}
