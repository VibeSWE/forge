//! End-to-end tests for `rforge` alias, custom `--bin-name` / `FORGE_BIN_NAME`,
//! `self-update` binary name preservation, and `install.sh` validation.
#![cfg(unix)]

mod common;

use std::fs;
use std::os::unix::fs::symlink;
use std::path::{Path, PathBuf};
use std::process::Command;

const FORGE: &str = env!("CARGO_BIN_EXE_forge");
#[cfg(not(target_os = "linux"))]
const PLUGIN: &str = "librustc_codegen_forge.dylib";
#[cfg(target_os = "linux")]
const PLUGIN: &str = "librustc_codegen_forge.so";
const DLL: &str = std::env::consts::DLL_EXTENSION;
const PINNED: &str = "nightly-2026-11-13";

#[cfg(not(any(
    all(target_os = "linux", target_env = "gnu", any(target_arch = "aarch64", target_arch = "x86_64")),
    all(target_os = "macos", target_arch = "x86_64"),
)))]
const HOST: &str = "aarch64-apple-darwin";
#[cfg(all(target_os = "macos", target_arch = "x86_64"))]
const HOST: &str = "x86_64-apple-darwin";
#[cfg(all(target_os = "linux", target_env = "gnu", target_arch = "aarch64"))]
const HOST: &str = "aarch64-unknown-linux-gnu";
#[cfg(all(target_os = "linux", target_env = "gnu", target_arch = "x86_64"))]
const HOST: &str = "x86_64-unknown-linux-gnu";

struct Fixture(PathBuf);

impl Drop for Fixture {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

struct Out {
    code: i32,
    stdout: String,
    stderr: String,
}

fn script(path: &Path, text: &str) {
    common::write_executable(path, &format!("#!/bin/sh\n{text}\n"));
}

fn copy_exe(src: &Path, dst: &Path) {
    fs::create_dir_all(dst.parent().unwrap()).unwrap();
    assert!(Command::new("cp").arg(src).arg(dst).status().unwrap().success());
}

fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .to_path_buf()
}

impl Fixture {
    fn new(name: &str) -> Fixture {
        let dir = std::env::temp_dir().join(format!("forge-bin-name-{}-{name}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let primary = String::from_utf8(Command::new("id").arg("-g").output().unwrap().stdout)
            .unwrap()
            .trim()
            .parse()
            .unwrap();
        std::os::unix::fs::chown(&dir, None, Some(primary)).unwrap();
        fs::create_dir_all(dir.join("project/src")).unwrap();
        let f = Fixture(dir.canonicalize().unwrap());
        fs::write(f.0.join("project/Cargo.toml"), "[package]\nname = \"demo\"\nversion = \"0.1.0\"\n").unwrap();
        fs::write(f.0.join("project/src/lib.rs"), "").unwrap();
        fs::create_dir_all(f.0.join("path")).unwrap();
        fs::write(f.0.join(PLUGIN), format!("\0@rpath/librustc_driver-0011223344556677.{DLL}\0")).unwrap();
        copy_exe(Path::new(FORGE), &f.exe());
        f.toolchain(PINNED, "8eb778d04", "0011223344556677");
        f
    }

    fn toolchain(&self, name: &str, commit: &str, driver: &str) {
        let dir = self.0.join("rustup/toolchains").join(format!("{name}-{HOST}"));
        let version = format!(
            "rustc 1.102.0-nightly ({commit})\\ncommit-hash: {commit}\\nhost: {HOST}\\nrelease: 1.102.0-nightly\\n"
        );
        script(
            &dir.join("bin/rustc"),
            &format!("if [ \"$1\" = -vV ]; then printf '{version}'; exit 0; fi\necho \"rustc $*\""),
        );
        script(
            &dir.join("bin/cargo"),
            "if [ \"$1\" = -vV ]; then echo 'cargo 1.102.0-nightly'; exit 0; fi\n\
             echo \"cargo=$0 wrapper=$RUSTC_WRAPPER backend=$__FORGE_BACKEND\"\n\
             exec \"$RUSTC_WRAPPER\" \"$RUSTC\" --crate-name demo --edition=2021 src/lib.rs --crate-type lib --emit=link -C metadata=0 --out-dir \"$PWD/target\"",
        );
        fs::create_dir_all(dir.join("lib")).unwrap();
        fs::write(dir.join("lib").join(format!("librustc_driver-{driver}.{DLL}")), "").unwrap();
    }

    fn exe(&self) -> PathBuf {
        self.0.join("src-bin/forge")
    }

    fn home(&self) -> PathBuf {
        self.0.join("home")
    }

    fn run(&self, exe: &Path, args: &[&str], env: &[(&str, &str)]) -> Out {
        let mut cmd = Command::new(exe);
        for (name, _) in std::env::vars_os() {
            let text = name.to_string_lossy();
            if ["FORGE_", "__FORGE_", "CARGO", "RUSTUP", "RUSTC", "RUSTFLAGS", "RUSTDOCFLAGS"]
                .iter()
                .any(|p| text.starts_with(p))
            {
                cmd.env_remove(&name);
            }
        }
        cmd.args(args)
            .current_dir(self.0.join("project"))
            .env("FORGE_HOME", self.home())
            .env("RUSTUP_HOME", self.0.join("rustup"))
            .env("CARGO_HOME", self.0.join("cargo-home"))
            .env("PATH", format!("{}:/usr/bin:/bin", self.0.join("path").display()))
            .env("SHELL", "/bin/zsh")
            .env("__FORGE_ROSETTA", "0")
            .envs(env.iter().copied());
        let mut tries = 0;
        let out = loop {
            match cmd.output() {
                Ok(o) => break o,
                Err(e) if e.kind() == std::io::ErrorKind::ExecutableFileBusy && tries < 20 => {
                    tries += 1;
                    std::thread::sleep(std::time::Duration::from_millis(10));
                }
                Err(e) => panic!("{e}"),
            }
        };
        Out {
            code: out.status.code().unwrap(),
            stdout: String::from_utf8_lossy(&out.stdout).into_owned(),
            stderr: String::from_utf8_lossy(&out.stderr).into_owned(),
        }
    }
}

#[test]
fn rforge_symlink_and_renamed_binary_work_end_to_end() {
    // 1. Default install via `forge setup` creates `bin/forge` and `bin/rforge -> forge`.
    let f = Fixture::new("default-rforge");
    let setup = f.run(&f.exe(), &["setup", "--backend", f.0.join(PLUGIN).to_str().unwrap()], &[]);
    assert_eq!(setup.code, 0, "{}{}", setup.stdout, setup.stderr);
    let installed_forge = f.home().join("bin/forge");
    let installed_rforge = f.home().join("bin/rforge");
    assert!(installed_forge.is_file());
    assert_eq!(fs::read_link(&installed_rforge).unwrap(), Path::new("forge"));
    assert!(!f.home().join("bin-name").exists());

    // Invoking via `rforge` symlink works for version, check, build, and setup.
    let ver = f.run(&installed_rforge, &["--forge-version"], &[]);
    assert_eq!(ver.code, 0, "{}", ver.stderr);
    assert!(ver.stdout.starts_with("forge "), "{}", ver.stdout);

    for sub in ["check", "build"] {
        let out = f.run(&installed_rforge, &[sub, "--no-store"], &[]);
        assert_eq!(out.code, 0, "{sub}: {}{}", out.stdout, out.stderr);
        assert!(out.stdout.contains("wrapper="), "{sub}: {}", out.stdout);
        assert!(out.stdout.contains("rustc "), "{sub}: {}", out.stdout);
    }

    // Re-running `rforge setup` preserves `bin/forge` and keeps `bin/rforge` as symlink -> forge.
    let re_setup = f.run(&installed_rforge, &["setup"], &[]);
    assert_eq!(re_setup.code, 0, "{}{}", re_setup.stdout, re_setup.stderr);
    assert!(fs::symlink_metadata(&installed_forge).unwrap().file_type().is_file());
    assert_eq!(fs::read_link(&installed_rforge).unwrap(), Path::new("forge"));

    // With Foundry's `forge` ahead on PATH and `home/bin` after it, doctor warns on `forge`
    // and notes that `rforge` resolves to our installation.
    let foundry_dir = f.0.join("foundry-bin");
    script(&foundry_dir.join("forge"), "echo 'foundry 1.0'; exit 1");
    let path = format!(
        "{}:{}:{}:/usr/bin:/bin",
        foundry_dir.display(),
        f.home().join("bin").display(),
        f.0.join("path").display()
    );
    let doc = f.run(&installed_rforge, &["doctor"], &[("PATH", &path)]);
    assert_eq!(doc.code, 0, "{}{}", doc.stdout, doc.stderr);
    assert!(
        doc.stdout.contains("warn  PATH") && doc.stdout.contains("`rforge` resolves to"),
        "{}",
        doc.stdout
    );

    // 2. Renamed binary (`forge-rust`) preserves its name across setup, builds, and doctor
    //    without creating `bin/forge`.
    let custom = Fixture::new("custom-forge-rust");
    let src_custom = custom.0.join("src-bin/forge-rust");
    copy_exe(Path::new(FORGE), &src_custom);
    let setup = custom.run(&src_custom, &["setup", "--backend", custom.0.join(PLUGIN).to_str().unwrap()], &[]);
    assert_eq!(setup.code, 0, "{}{}", setup.stdout, setup.stderr);
    let installed_custom = custom.home().join("bin/forge-rust");
    assert!(fs::symlink_metadata(&installed_custom).unwrap().file_type().is_file());
    assert!(!custom.home().join("bin/forge").exists(), "custom install must not create bin/forge");
    assert!(!custom.home().join("bin/rforge").exists(), "custom install must not create bin/rforge");
    assert_eq!(fs::read_to_string(custom.home().join("bin-name")).unwrap().trim(), "forge-rust");

    let ver = custom.run(&installed_custom, &["--forge-version"], &[]);
    assert_eq!(ver.code, 0, "{}", ver.stderr);
    assert!(ver.stdout.starts_with("forge "), "{}", ver.stdout);

    for sub in ["check", "build"] {
        let out = custom.run(&installed_custom, &[sub, "--no-store"], &[]);
        assert_eq!(out.code, 0, "{sub}: {}{}", out.stdout, out.stderr);
        assert!(out.stdout.contains("wrapper="), "{sub}: {}", out.stdout);
        assert!(out.stdout.contains("rustc "), "{sub}: {}", out.stdout);
    }

    // Even with Foundry's `forge` first on PATH, `forge-rust doctor` passes PATH cleanly!
    let custom_foundry = custom.0.join("foundry-bin");
    script(&custom_foundry.join("forge"), "echo 'foundry 1.0'; exit 1");
    let custom_path = format!(
        "{}:{}:{}:/usr/bin:/bin",
        custom_foundry.display(),
        custom.home().join("bin").display(),
        custom.0.join("path").display()
    );
    let doc = custom.run(&installed_custom, &["doctor"], &[("PATH", &custom_path)]);
    assert_eq!(doc.code, 0, "{}{}", doc.stdout, doc.stderr);
    assert!(
        doc.stdout.contains(&format!("pass  PATH       {}", installed_custom.display())),
        "{}",
        doc.stdout
    );
}

#[test]
#[cfg(any(
    all(target_os = "linux", target_env = "gnu", any(target_arch = "aarch64", target_arch = "x86_64")),
    all(target_os = "macos", target_arch = "aarch64")
))]
fn self_update_preserves_rforge_alias_and_custom_bin_name() {
    let make_release = |f: &Fixture| -> (PathBuf, PathBuf) {
        let release = f.0.join("release");
        let plugin = Path::new("backend").join(PLUGIN);
        let marker = plugin.with_extension("rustc-version");
        fs::create_dir_all(release.join("backend")).unwrap();
        fs::write(release.join(&plugin), "new plugin").unwrap();
        fs::write(release.join("manifest.json"), "{}").unwrap();
        script(
            &release.join("bin/forge"),
            &format!(
                "[ \"$1\" = --forge-version ] && exit 0\n\
                 [ \"$1\" = setup ] && [ \"$2\" = --supports-bin-name ] && exit 0\n\
                 [ \"$1\" = setup ] || exit 2\n\
                 printf configured > \"$FORGE_HOME/{}\" || exit 3\n\
                 exit 0",
                marker.display()
            ),
        );
        let asset = format!("forge-v1.2.3-{HOST}.tar.gz");
        assert!(Command::new("tar")
            .current_dir(&release)
            .args(["-czf", &asset, "bin", "backend", "manifest.json"])
            .status()
            .unwrap()
            .success());
        let hash = if cfg!(target_os = "macos") { "shasum -a 256" } else { "sha256sum" };
        script(
            &f.0.join("path/curl"),
            &format!(
                "for url do :; done\ncd \"$RELEASE\" || exit 1\n\
                 case \"${{url##*/}}\" in SHA256SUMS.txt) {hash} {asset};; {asset}) cat {asset};; *) exit 1;; esac"
            ),
        );
        (release.clone(), release.join("bin/forge"))
    };

    // 1. Default install updated via `rforge` symlink: updates `bin/forge` and preserves `bin/rforge -> forge`.
    let def = Fixture::new("self-update-default");
    let (release, release_bin) = make_release(&def);
    fs::create_dir_all(def.home().join("bin")).unwrap();
    copy_exe(Path::new(FORGE), &def.home().join("bin/forge"));
    symlink("forge", def.home().join("bin/rforge")).unwrap();
    let out = def.run(
        &def.home().join("bin/rforge"),
        &["self-update", "--version", "v1.2.3", "--force"],
        &[("RELEASE", release.to_str().unwrap())],
    );
    assert_eq!(out.code, 0, "{}{}", out.stdout, out.stderr);
    assert_eq!(fs::read(def.home().join("bin/forge")).unwrap(), fs::read(&release_bin).unwrap());
    assert_eq!(fs::read_link(def.home().join("bin/rforge")).unwrap(), Path::new("forge"));
    assert!(!def.home().join("bin-name").exists());

    // 2. Custom `--bin-name forge-rust` install: updates `bin/forge-rust` and never creates `bin/forge`.
    let custom = Fixture::new("self-update-custom");
    let (release, release_bin) = make_release(&custom);
    fs::create_dir_all(custom.home().join("bin")).unwrap();
    copy_exe(Path::new(FORGE), &custom.home().join("bin/forge-rust"));
    fs::write(custom.home().join("bin-name"), "forge-rust\n").unwrap();
    let out = custom.run(
        &custom.home().join("bin/forge-rust"),
        &["self-update", "--version", "v1.2.3", "--force"],
        &[("RELEASE", release.to_str().unwrap())],
    );
    assert_eq!(out.code, 0, "{}{}", out.stdout, out.stderr);
    assert_eq!(fs::read(custom.home().join("bin/forge-rust")).unwrap(), fs::read(&release_bin).unwrap());
    assert!(!custom.home().join("bin/forge").exists(), "custom self-update must not create bin/forge");
    assert!(!custom.home().join("bin/rforge").exists());
    assert_eq!(fs::read_to_string(custom.home().join("bin-name")).unwrap().trim(), "forge-rust");

    // 3. Standalone `--bin-name rforge` install: updates `bin/rforge` as a regular file, never creates `bin/forge`.
    let standalone = Fixture::new("self-update-rforge-only");
    let (release, release_bin) = make_release(&standalone);
    fs::create_dir_all(standalone.home().join("bin")).unwrap();
    copy_exe(Path::new(FORGE), &standalone.home().join("bin/rforge"));
    fs::write(standalone.home().join("bin-name"), "rforge\n").unwrap();
    let out = standalone.run(
        &standalone.home().join("bin/rforge"),
        &["self-update", "--version", "v1.2.3", "--force"],
        &[("RELEASE", release.to_str().unwrap())],
    );
    assert_eq!(out.code, 0, "{}{}", out.stdout, out.stderr);
    assert!(fs::symlink_metadata(standalone.home().join("bin/rforge")).unwrap().file_type().is_file());
    assert_eq!(fs::read(standalone.home().join("bin/rforge")).unwrap(), fs::read(&release_bin).unwrap());
    assert!(!standalone.home().join("bin/forge").exists(), "rforge-only self-update must not create bin/forge");

    // 4. Custom install refuses self-update to an old release that lacks custom bin-name support.
    let old_update = Fixture::new("self-update-old-release");
    let old_release = old_update.0.join("release");
    let plugin = Path::new("backend").join(PLUGIN);
    fs::create_dir_all(old_release.join("backend")).unwrap();
    fs::write(old_release.join(&plugin), "old plugin").unwrap();
    fs::write(old_release.join("manifest.json"), "{}").unwrap();
    script(
        &old_release.join("bin/forge"),
        "[ \"$1\" = --forge-version ] && exit 0\n\
         [ \"$1\" = setup ] && [ \"$2\" = --supports-bin-name ] && exit 2\n\
         [ \"$1\" = setup ] && { mkdir -p \"$FORGE_HOME/bin\"; cp \"$0\" \"$FORGE_HOME/bin/forge\"; exit 0; }\n\
         exit 2",
    );
    let old_asset = format!("forge-v0.2.2-{HOST}.tar.gz");
    assert!(Command::new("tar")
        .current_dir(&old_release)
        .args(["-czf", &old_asset, "bin", "backend", "manifest.json"])
        .status()
        .unwrap()
        .success());
    let hash = if cfg!(target_os = "macos") { "shasum -a 256" } else { "sha256sum" };
    script(
        &old_update.0.join("path/curl"),
        &format!(
            "for url do :; done\ncd \"$RELEASE\" || exit 1\n\
             case \"${{url##*/}}\" in SHA256SUMS.txt) {hash} {old_asset};; {old_asset}) cat {old_asset};; *) exit 1;; esac"
        ),
    );
    fs::create_dir_all(old_update.home().join("bin")).unwrap();
    copy_exe(Path::new(FORGE), &old_update.home().join("bin/rforge"));
    fs::write(old_update.home().join("bin-name"), "rforge\n").unwrap();
    let before = fs::read(old_update.home().join("bin/rforge")).unwrap();
    let out = old_update.run(
        &old_update.home().join("bin/rforge"),
        &["self-update", "--version", "v0.2.2", "--force"],
        &[("RELEASE", old_release.to_str().unwrap())],
    );
    assert_ne!(out.code, 0, "expected downgrade to unsupported release to fail: {}{}", out.stdout, out.stderr);
    assert!(out.stderr.contains("does not support custom binary name"), "{}", out.stderr);
    assert_eq!(fs::read(old_update.home().join("bin/rforge")).unwrap(), before);
    assert!(fs::symlink_metadata(old_update.home().join("bin/forge")).is_err());
}

#[test]
fn install_sh_syntax_validation_and_bin_name_modes() {
    let install_sh = repo_root().join("install.sh");

    // 1. POSIX shell syntax check.
    let syntax = Command::new("sh").arg("-n").arg(&install_sh).output().unwrap();
    assert!(syntax.status.success(), "sh -n install.sh failed: {}", String::from_utf8_lossy(&syntax.stderr));

    // 2. Reject invalid and reserved `--bin-name` and `FORGE_BIN_NAME` values before touching the network.
    for bad in [
        "", ".", "..", ".hidden", ".exe", "-f", "--nightly", "_leading",
        "../evil", "foo/bar", "foo\\bar", "foo bar", "a;b",
        "cc", "CC", "cc.exe", "c++", "gcc", "GCC", "gcc.exe", "g++", "clang", "clang++",
        "ld", "lld", "cargo", "CARGO.EXE", "rustc", "rustup",
        "con", "CON", "con.exe", "prn", "aux", "nul", "NUL.EXE",
        "com1", "COM9", "lpt1", "LPT9",
    ] {
        let via_flag = Command::new("sh")
            .arg(&install_sh)
            .args(["--bin-name", bad])
            .env_remove("FORGE_BIN_NAME")
            .output()
            .unwrap();
        assert!(!via_flag.status.success(), "expected flag rejection for {bad:?}");
        let err = String::from_utf8_lossy(&via_flag.stderr);
        assert!(err.contains("invalid binary name"), "flag {bad:?}: {err}");

        if !bad.is_empty() {
            let via_env = Command::new("sh")
                .arg(&install_sh)
                .env("FORGE_BIN_NAME", bad)
                .output()
                .unwrap();
            assert!(!via_env.status.success(), "expected env rejection for {bad:?}");
            let err = String::from_utf8_lossy(&via_env.stderr);
            assert!(err.contains("invalid binary name"), "env {bad:?}: {err}");
        }
    }

    // 3. End-to-end install.sh execution against a local mock release archive (supported release hosts).
    #[cfg(any(
        all(target_os = "linux", target_env = "gnu", any(target_arch = "aarch64", target_arch = "x86_64")),
        all(target_os = "macos", target_arch = "aarch64")
    ))]
    {
        let f = Fixture::new("install-sh-e2e");
        let release = f.0.join("release");
        fs::create_dir_all(release.join("bin")).unwrap();
        fs::create_dir_all(release.join("backend")).unwrap();
        copy_exe(Path::new(FORGE), &release.join("bin/forge"));
        fs::copy(f.0.join(PLUGIN), release.join("backend").join(PLUGIN)).unwrap();
        fs::write(release.join("manifest.json"), "{}").unwrap();
        let asset = format!("forge-v9.9.9-{HOST}.tar.gz");
        assert!(Command::new("tar")
            .current_dir(&release)
            .args(["-czf", &asset, "bin", "backend", "manifest.json"])
            .status()
            .unwrap()
            .success());
        let hash = if cfg!(target_os = "macos") { "shasum -a 256" } else { "sha256sum" };
        script(
            &f.0.join("path/curl"),
            &format!(
                "out=\n\
                 while [ $# -gt 0 ]; do\n\
                   case \"$1\" in -o) out=$2; shift 2;; *) url=$1; shift;; esac\n\
                 done\n\
                 cd \"$RELEASE\" || exit 1\n\
                 case \"${{url##*/}}\" in\n\
                   SHA256SUMS.txt) {hash} {asset} > \"$out\" ;;\n\
                   {asset}) cp {asset} \"$out\" ;;\n\
                   *) exit 1 ;;\n\
                 esac"
            ),
        );
        // Simulate Foundry's `forge` on PATH (does not understand `--forge-version`).
        let foundry_dir = f.0.join("foundry-bin");
        script(&foundry_dir.join("forge"), "echo 'error: unexpected argument --forge-version' >&2; exit 2");
        let test_path = format!("{}:{}:/usr/bin:/bin", f.0.join("path").display(), foundry_dir.display());

        let run_installer = |home: &Path, args: &[&str], extra_env: &[(&str, &str)]| -> Out {
            let mut cmd = Command::new("sh");
            cmd.arg(&install_sh)
                .args(args)
                .env_remove("FORGE_BIN_NAME")
                .env_remove("FORGE_BACKEND")
                .env("FORGE_HOME", home)
                .env("RUSTUP_HOME", f.0.join("rustup"))
                .env("CARGO_HOME", f.0.join("cargo-home"))
                .env("RELEASE", &release)
                .env("PATH", &test_path)
                .env("SHELL", "/bin/zsh")
                .envs(extra_env.iter().copied());
            let out = cmd.output().unwrap();
            Out {
                code: out.status.code().unwrap(),
                stdout: String::from_utf8_lossy(&out.stdout).into_owned(),
                stderr: String::from_utf8_lossy(&out.stderr).into_owned(),
            }
        };

        // A nightly request selects the latest same-day publication and uses
        // that exact tag for both the checksums and the archive.
        let tag = "nightly-2026-12-19-aaaa";
        let nightly_asset = format!("forge-{tag}-{HOST}.tar.gz");
        fs::hard_link(release.join(&asset), release.join(&nightly_asset)).unwrap();
        let mut first = vec![serde_json::json!({"tag_name":"v1.0.0","draft":false,"prerelease":false}); 100];
        first[0] = serde_json::json!({
            "tag_name":"nightly-2026-12-19-ffff","draft":false,"prerelease":true,"published_at":"2026-12-19T02:00:00Z",
            "body":r#"See }, {"tag_name":"nightly-2099-12-31","draft":false,"prerelease":true}"#
        });
        fs::write(release.join("page1.json"), serde_json::to_vec(&first).unwrap()).unwrap();
        fs::write(release.join("page2.json"), r#"[
            {"tag_name":"nightly-2026-12-20","draft":true,"prerelease":true,"published_at":null},
            {"tag_name":"nightly-2026-12-19-bbbb","draft":false,"prerelease":true,"published_at":"2026-12-19T04:00:00Z","id":9,"author":{"id":100}},
            {
                "id": 10, "author": {"id": 1},
                "tag_name": "nightly-2026-12-19-aaaa",
                "draft": false, "prerelease": true,
                "published_at": "2026-12-19T04:00:00Z"
            },
            {"tag_name":"nightly-2026-12-21","published_at":"2026-12-21T02:00:00Z"}
        ]"#).unwrap();
        let nightly_path = f.0.join("nightly-path");
        // Keep discovery working on minimal hosts even when the test runner has both tools.
        for tool in ["python3", "jq"] {
            script(&nightly_path.join(tool), "exit 127");
        }
        script(&nightly_path.join("curl"), &format!(r#"
            while [ $# -gt 0 ]; do
                case "$1" in -o) out=$2; shift 2;; *) url=$1; shift;; esac
            done
            cd "$RELEASE" || exit 1
            case "$url" in
                "https://api.github.com/repos/example/mirror/releases?per_page=100&page=1") cat page1.json ;;
                "https://api.github.com/repos/example/mirror/releases?per_page=100&page=2") cat page2.json ;;
                */download/{tag}/SHA256SUMS.txt) {hash} {nightly_asset} > "$out" ;;
                */download/{tag}/{nightly_asset}) cp {nightly_asset} "$out" ;;
                *) exit 1 ;;
            esac"#));
        let path = format!("{}:{test_path}", nightly_path.display());
        let out = run_installer(&f.0.join("home-nightly"), &["--nightly"], &[("FORGE_REPO", "example/mirror"), ("PATH", &path)]);
        assert_eq!(out.code, 0, "{}{}", out.stdout, out.stderr);
        assert!(out.stderr.contains(tag), "{}", out.stderr);

        // 3a. Default install detects Foundry collision, installs `forge` + `rforge -> forge`.
        let home_a = f.0.join("home-default");
        let out = run_installer(&home_a, &["--version", "v9.9.9"], &[]);
        assert_eq!(out.code, 0, "{}{}", out.stdout, out.stderr);
        assert!(fs::symlink_metadata(home_a.join("bin/forge")).unwrap().file_type().is_file());
        assert_eq!(fs::read_link(home_a.join("bin/rforge")).unwrap(), Path::new("forge"));
        assert!(!home_a.join("bin-name").exists());
        assert!(
            out.stderr.contains("another 'forge' binary was found on PATH")
                && out.stderr.contains("--bin-name rforge"),
            "{}",
            out.stderr
        );

        // 3b. Re-running with `--bin-name rforge` replaces the symlink with a standalone binary
        //     and removes `bin/forge` so Foundry's `forge` is never shadowed.
        let out = run_installer(&home_a, &["--version", "v9.9.9", "--bin-name", "rforge"], &[]);
        assert_eq!(out.code, 0, "{}{}", out.stdout, out.stderr);
        assert!(fs::symlink_metadata(home_a.join("bin/rforge")).unwrap().file_type().is_file());
        assert!(!home_a.join("bin/forge").exists(), "--bin-name rforge must remove/avoid bin/forge");
        assert_eq!(fs::read_to_string(home_a.join("bin-name")).unwrap().trim(), "rforge");
        assert!(out.stdout.contains("`rforge doctor`") && out.stdout.contains("`rforge self-update`"), "{}", out.stdout);
        assert!(!out.stderr.contains("another 'forge' binary was found"), "{}", out.stderr);

        // 3c. Fresh install via `FORGE_BIN_NAME=forge-rust` creates only `bin/forge-rust`.
        let home_b = f.0.join("home-custom-env");
        let out = run_installer(&home_b, &["--version", "v9.9.9"], &[("FORGE_BIN_NAME", "forge-rust")]);
        assert_eq!(out.code, 0, "{}{}", out.stdout, out.stderr);
        assert!(fs::symlink_metadata(home_b.join("bin/forge-rust")).unwrap().file_type().is_file());
        assert!(!home_b.join("bin/forge").exists());
        assert!(!home_b.join("bin/rforge").exists());
        assert_eq!(fs::read_to_string(home_b.join("bin-name")).unwrap().trim(), "forge-rust");
        assert!(out.stdout.contains("`forge-rust doctor`") && out.stdout.contains("`forge-rust self-update`"), "{}", out.stdout);

        // 3d. Blocker 2 + Nit 4: switching default -> forge-rust -> rforge -> default -> forge-rust -> default
        //     cleans up dangling `bin/rforge` symlinks and stale custom binaries, while preserving unrelated
        //     user non-symlink `bin/rforge` files.
        let home_sw = f.0.join("home-switch");
        let out = run_installer(&home_sw, &["--version", "v9.9.9"], &[]);
        assert_eq!(out.code, 0, "{}{}", out.stdout, out.stderr);
        assert!(fs::symlink_metadata(home_sw.join("bin/forge")).unwrap().file_type().is_file());
        assert_eq!(fs::read_link(home_sw.join("bin/rforge")).unwrap(), Path::new("forge"));

        let out = run_installer(&home_sw, &["--version", "v9.9.9", "--bin-name", "forge-rust"], &[]);
        assert_eq!(out.code, 0, "{}{}", out.stdout, out.stderr);
        assert!(fs::symlink_metadata(home_sw.join("bin/forge-rust")).unwrap().file_type().is_file());
        assert!(fs::symlink_metadata(home_sw.join("bin/forge")).is_err(), "bin/forge must be removed");
        assert!(
            fs::symlink_metadata(home_sw.join("bin/rforge")).is_err(),
            "dangling bin/rforge symlink must be removed when switching to forge-rust"
        );
        assert_eq!(fs::read_to_string(home_sw.join("bin-name")).unwrap().trim(), "forge-rust");

        let out = run_installer(&home_sw, &["--version", "v9.9.9", "--bin-name", "rforge"], &[]);
        assert_eq!(out.code, 0, "{}{}", out.stdout, out.stderr);
        assert!(fs::symlink_metadata(home_sw.join("bin/rforge")).unwrap().file_type().is_file());
        assert!(
            fs::symlink_metadata(home_sw.join("bin/forge-rust")).is_err(),
            "stale bin/forge-rust must be removed when switching to rforge"
        );
        assert_eq!(fs::read_to_string(home_sw.join("bin-name")).unwrap().trim(), "rforge");

        let out = run_installer(&home_sw, &["--version", "v9.9.9"], &[]);
        assert_eq!(out.code, 0, "{}{}", out.stdout, out.stderr);
        assert!(fs::symlink_metadata(home_sw.join("bin/forge")).unwrap().file_type().is_file());
        assert_eq!(fs::read_link(home_sw.join("bin/rforge")).unwrap(), Path::new("forge"));
        assert!(!home_sw.join("bin-name").exists());

        // Switching custom `forge-rust` directly back to default removes `bin/forge-rust`.
        let out = run_installer(&home_sw, &["--version", "v9.9.9", "--bin-name", "forge-rust"], &[]);
        assert_eq!(out.code, 0, "{}{}", out.stdout, out.stderr);
        let out = run_installer(&home_sw, &["--version", "v9.9.9"], &[]);
        assert_eq!(out.code, 0, "{}{}", out.stdout, out.stderr);
        assert!(fs::symlink_metadata(home_sw.join("bin/forge")).unwrap().file_type().is_file());
        assert_eq!(fs::read_link(home_sw.join("bin/rforge")).unwrap(), Path::new("forge"));
        assert!(
            fs::symlink_metadata(home_sw.join("bin/forge-rust")).is_err(),
            "stale bin/forge-rust must be removed when switching back to default"
        );

        // User's unrelated non-symlink `bin/rforge` is preserved when switching default -> forge-rust.
        fs::remove_file(home_sw.join("bin/rforge")).unwrap();
        fs::write(home_sw.join("bin/rforge"), "user-script").unwrap();
        let out = run_installer(&home_sw, &["--version", "v9.9.9", "--bin-name", "forge-rust"], &[]);
        assert_eq!(out.code, 0, "{}{}", out.stdout, out.stderr);
        assert!(fs::symlink_metadata(home_sw.join("bin/forge-rust")).unwrap().file_type().is_file());
        assert!(fs::symlink_metadata(home_sw.join("bin/forge")).is_err());
        assert_eq!(fs::read_to_string(home_sw.join("bin/rforge")).unwrap(), "user-script");

        // 3e. Blocker 3: `--bin-name Forge` and `FORGE_BIN_NAME=FORGE` normalize to default `forge`
        //     and never delete the binary on case-insensitive APFS.
        for (label, args, env) in [
            ("home-case-flag", &["--version", "v9.9.9", "--bin-name", "Forge"][..], &[][..]),
            ("home-case-env", &["--version", "v9.9.9"][..], &[("FORGE_BIN_NAME", "FORGE")][..]),
        ] {
            let home_case = f.0.join(label);
            let out = run_installer(&home_case, args, env);
            assert_eq!(out.code, 0, "{label}: {}{}", out.stdout, out.stderr);
            assert!(
                fs::symlink_metadata(home_case.join("bin/forge")).unwrap().file_type().is_file(),
                "{label}: bin/forge must remain installed"
            );
            assert_eq!(fs::read_link(home_case.join("bin/rforge")).unwrap(), Path::new("forge"));
            assert!(!home_case.join("bin-name").exists(), "{label}: default install must not write bin-name");
            assert!(out.stdout.contains("`forge doctor` (or `rforge doctor`)"), "{label}: {}", out.stdout);
        }

        // 3f. Blocker 1: older release binary lacking `--supports-bin-name` aborts cleanly
        //     without creating `bin/forge` or `bin-name` or modifying an existing install.
        let old_release = f.0.join("old-release");
        fs::create_dir_all(old_release.join("bin")).unwrap();
        fs::create_dir_all(old_release.join("backend")).unwrap();
        script(
            &old_release.join("bin/forge"),
            "[ \"$1\" = --forge-version ] && { echo 'forge v0.2.2 (stable channel)'; exit 0; }\n\
             [ \"$1\" = setup ] && [ \"$2\" = --supports-bin-name ] && { echo 'forge setup: unknown argument: --supports-bin-name' >&2; exit 2; }\n\
             [ \"$1\" = setup ] && { mkdir -p \"$FORGE_HOME/bin\"; cp \"$0\" \"$FORGE_HOME/bin/forge\"; exit 0; }\n\
             exit 2",
        );
        fs::copy(f.0.join(PLUGIN), old_release.join("backend").join(PLUGIN)).unwrap();
        fs::write(old_release.join("manifest.json"), "{}").unwrap();
        let old_asset = format!("forge-v0.2.2-{HOST}.tar.gz");
        assert!(Command::new("tar")
            .current_dir(&old_release)
            .args(["-czf", &old_asset, "bin", "backend", "manifest.json"])
            .status()
            .unwrap()
            .success());
        let old_curl_dir = f.0.join("old-curl-path");
        script(
            &old_curl_dir.join("curl"),
            &format!(
                "out=\n\
                 while [ $# -gt 0 ]; do\n\
                   case \"$1\" in -o) out=$2; shift 2;; *) url=$1; shift;; esac\n\
                 done\n\
                 cd \"$RELEASE\" || exit 1\n\
                 case \"${{url##*/}}\" in\n\
                   SHA256SUMS.txt) {hash} {old_asset} > \"$out\" ;;\n\
                   {old_asset}) cp {old_asset} \"$out\" ;;\n\
                   *) exit 1 ;;\n\
                 esac"
            ),
        );
        let old_path = format!("{}:/usr/bin:/bin", old_curl_dir.display());

        let home_old_fresh = f.0.join("home-old-fresh");
        let out = run_installer(
            &home_old_fresh,
            &["--version", "v0.2.2", "--bin-name", "rforge"],
            &[("RELEASE", old_release.to_str().unwrap()), ("PATH", &old_path)],
        );
        assert_ne!(out.code, 0, "expected old release + --bin-name to fail: {}{}", out.stdout, out.stderr);
        assert!(
            out.stderr.contains("does not support custom --bin-name") && out.stderr.contains("--nightly"),
            "{}",
            out.stderr
        );
        assert!(fs::symlink_metadata(home_old_fresh.join("bin/forge")).is_err());
        assert!(fs::symlink_metadata(home_old_fresh.join("bin/rforge")).is_err());
        assert!(!home_old_fresh.join("bin-name").exists());

        // Existing install is left untouched when old release rejects `--bin-name`.
        let home_old_existing = f.0.join("home-old-existing");
        fs::create_dir_all(home_old_existing.join("bin")).unwrap();
        fs::write(home_old_existing.join("bin/existing"), "keep-me").unwrap();
        fs::write(home_old_existing.join("bin-name"), "existing\n").unwrap();
        let out = run_installer(
            &home_old_existing,
            &["--version", "v0.2.2", "--bin-name", "rforge"],
            &[("RELEASE", old_release.to_str().unwrap()), ("PATH", &old_path)],
        );
        assert_ne!(out.code, 0);
        assert_eq!(fs::read_to_string(home_old_existing.join("bin/existing")).unwrap(), "keep-me");
        assert_eq!(fs::read_to_string(home_old_existing.join("bin-name")).unwrap(), "existing\n");
        assert!(fs::symlink_metadata(home_old_existing.join("bin/forge")).is_err());

        // 3g. Nit 3: hanging third-party `forge` binary on PATH does not hang `install.sh`.
        let hang_dir = f.0.join("hang-bin");
        script(&hang_dir.join("forge"), "exec sleep 30");
        let hang_path = format!("{}:{}:/usr/bin:/bin", f.0.join("path").display(), hang_dir.display());
        let home_hang = f.0.join("home-hang");
        let start = std::time::Instant::now();
        let out = run_installer(&home_hang, &["--version", "v9.9.9"], &[("PATH", &hang_path)]);
        let elapsed = start.elapsed();
        assert_eq!(out.code, 0, "{}{}", out.stdout, out.stderr);
        assert!(elapsed.as_secs() < 10, "install.sh took too long with hanging forge on PATH: {elapsed:?}");
        assert!(
            out.stderr.contains("another 'forge' binary was found on PATH"),
            "hanging third-party forge must be reported as collision: {}",
            out.stderr
        );
    }
}
