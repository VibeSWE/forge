//! `forge setup`, `forge doctor` and the toolchain a build gets, with
//! stand-ins for rustup's toolchains.
#![cfg(unix)]

mod common;

use std::fs;
use std::os::unix::fs::{MetadataExt, PermissionsExt};
use std::path::{Path, PathBuf};
use std::process::Command;

const FORGE: &str = env!("CARGO_BIN_EXE_forge");
#[cfg(not(target_os = "linux"))]
const PLUGIN: &str = "librustc_codegen_forge.dylib";
#[cfg(target_os = "linux")]
const PLUGIN: &str = "librustc_codegen_forge.so";
/// `dylib` or `so`: what rustc's own libraries end with.
const DLL: &str = std::env::consts::DLL_EXTENSION;
const PINNED: &str = "nightly-2026-11-13";

/// The host `forge` accepts (`HOST_TARGET` in `wrapper.rs`), whatever runs
/// the tests: the toolchains are stand-ins.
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

#[test]
#[cfg(any(all(target_os = "linux", target_env = "gnu", any(target_arch = "aarch64", target_arch = "x86_64")), all(target_os = "macos", target_arch = "aarch64")))]
fn a_failed_release_setup_leaves_the_previous_installation_intact() {
    let f = Fixture::new("update-setup");
    let release = f.0.join("release");
    let plugin = Path::new("backend").join(PLUGIN);
    let marker = plugin.with_extension("rustc-version");
    fs::create_dir_all(release.join("backend")).unwrap();
    fs::write(release.join(&plugin), "new plugin").unwrap();
    fs::write(release.join("manifest.json"), "{}").unwrap();
    script(&release.join("bin/forge"), &format!(
        "[ \"$1\" = --forge-version ] && exit 0\n[ \"$1\" = setup ] || exit 2\nprintf configured > \"$FORGE_HOME/{}\" || exit 3\nexit \"$SETUP_EXIT\"", marker.display()
    ));
    let asset = format!("forge-v1.2.3-{HOST}.tar.gz");
    assert!(Command::new("tar").current_dir(&release).args(["-czf", &asset, "bin", "backend", "manifest.json"]).status().unwrap().success());
    let hash = if cfg!(target_os = "macos") { "shasum -a 256" } else { "sha256sum" };
    script(&f.0.join("path/curl"), &format!(
        "for url do :; done\ncd \"$RELEASE\" || exit 1\ncase \"${{url##*/}}\" in SHA256SUMS.txt) {hash} {asset};; {asset}) cat {asset};; *) exit 1;; esac"
    ));
    fs::create_dir_all(f.home().join("bin")).unwrap();
    fs::create_dir_all(f.home().join("backend")).unwrap();
    let previous = [(Path::new("bin/forge"), "old exe"), (&plugin, "old plugin"), (&marker, "old marker"), (Path::new("manifest.json"), "old manifest")];
    for (path, old) in previous {
        fs::write(f.home().join(path), old).unwrap();
    }
    let update = |code| f.forge(&["self-update", "--version", "v1.2.3", "--force"], &[("SETUP_EXIT", code), ("RELEASE", release.to_str().unwrap())]);
    let failed = update("1");
    assert!(failed.code == 1 && failed.stderr.contains("setup"), "{}", failed.stderr);
    for (path, old) in previous {
        assert_eq!(fs::read_to_string(f.home().join(path)).unwrap(), old, "{}", path.display());
    }
    let success = update("0");
    assert_eq!(success.code, 0, "{}", success.stderr);
    assert_eq!(fs::read(f.home().join("bin/forge")).unwrap(), fs::read(release.join("bin/forge")).unwrap());
    assert_eq!(fs::read_to_string(f.home().join(plugin)).unwrap(), "new plugin");
    assert_eq!(fs::read_to_string(f.home().join(marker)).unwrap(), "configured");
    assert_eq!(fs::read_to_string(f.home().join("manifest.json")).unwrap(), "{}");
}

fn script(path: &Path, text: &str) {
    common::write_executable(path, &format!("#!/bin/sh\n{text}\n"));
}

/// The `SHA256SUMS.txt.sig` of the `v0.2.0` release: the release key's
/// signature of other sums.
const V020_SUMS_SIG: &str = "-----BEGIN SSH SIGNATURE-----
U1NIU0lHAAAAAQAAADMAAAALc3NoLWVkMjU1MTkAAAAg/EpwvFPIRIHTfDkFG98yHBzLRu
YNXKBI+jogf9SW7Z8AAAAEZmlsZQAAAAAAAAAGc2hhNTEyAAAAUwAAAAtzc2gtZWQyNTUx
OQAAAEClGIvjJSkuc0FbXvwxUE36LyRQarXExsu02MD/PkivkWQ2MiTPELSCExauDFyq/y
V53cUfQz38sR8S2rs7bLoB
-----END SSH SIGNATURE-----
";

fn publish_nightly_index(release: &Path, tag: &str) {
    let index = serde_json::json!([{"tag_name": tag, "prerelease": true, "draft": false}]);
    fs::write(release.join("releases?per_page=100&page=1"), index.to_string()).unwrap();
}

/// The release archive of `tag` in `release`, with `plugin` as its backend
/// and `manifest`, and the `SHA256SUMS.txt` that lists it.
fn publish(release: &Path, tag: &str, plugin: &str, manifest: &str) -> String {
    let tree = release.join("tree");
    fs::create_dir_all(tree.join("bin")).unwrap();
    fs::create_dir_all(tree.join("backend")).unwrap();
    fs::write(tree.join("bin/forge"), "").unwrap();
    fs::write(tree.join("backend").join(PLUGIN), plugin).unwrap();
    fs::write(tree.join("manifest.json"), manifest).unwrap();
    if tag.starts_with("nightly") {
        publish_nightly_index(release, tag);
    }
    let asset = format!("forge-{tag}-{HOST}.tar.gz");
    let packed = Command::new("tar").arg("-czf").arg(release.join(&asset)).arg("-C").arg(&tree).args(["bin", "backend", "manifest.json"]).status().unwrap();
    assert!(packed.success());
    fs::remove_dir_all(&tree).unwrap();
    let hash = if cfg!(target_os = "macos") { "shasum -a 256" } else { "sha256sum" };
    let sums = Command::new("sh").args(["-c", &format!("{hash} {asset}")]).current_dir(release).output().unwrap();
    assert!(sums.status.success());
    fs::write(release.join("SHA256SUMS.txt"), sums.stdout).unwrap();
    asset
}

/// Whether `forge setup` left a download behind in the Forge home.
fn download_left(home: &Path) -> bool {
    fs::read_dir(home).is_ok_and(|d| d.flatten().any(|e| e.file_name().to_string_lossy().starts_with("forge-setup-download-")))
}

#[test]
#[cfg(any(all(target_os = "linux", target_env = "gnu", any(target_arch = "aarch64", target_arch = "x86_64")), all(target_os = "macos", target_arch = "aarch64")))]
fn nightly_update_check_resolves_the_channel_and_keeps_the_update_command_on_it() {
    let f = Fixture::new("nightly-check");
    let release = f.mirror();
    let tag = "nightly-2026-12-19-abc123";
    publish_nightly_index(&release, tag);
    fs::write(release.join("manifest.json"), r#"{"git_sha":"0123456789abcdef"}"#).unwrap();
    let out = f.forge(&["self-update", "--nightly", "--check"], &[]);
    assert_eq!(out.code, 0, "{}", out.stderr);
    assert!(out.stdout.contains(&format!("available  {tag} (0123456789ab)")), "{}", out.stdout);
    assert!(out.stdout.contains("self-update --nightly"), "{}", out.stdout);
    assert_eq!(f.downloads(), ["releases?per_page=100&page=1", "manifest.json"]);

    let out = f.forge(&["self-update", "--version", tag, "--check"], &[]);
    assert_eq!(out.code, 0, "{}", out.stderr);
    assert!(out.stdout.contains(&format!("self-update --version {tag}")), "{}", out.stdout);
    assert_eq!(f.downloads().len(), 2);
}

/// A Forge install with no plugin (a tool manager installs `forge` alone):
/// `forge setup` downloads the backend of a release, checks it, and installs
/// it as it would one next to `forge`. Then it has one, and downloads nothing.
#[test]
#[cfg(any(all(target_os = "linux", target_env = "gnu", any(target_arch = "aarch64", target_arch = "x86_64")), all(target_os = "macos", target_arch = "aarch64")))]
fn setup_without_a_plugin_downloads_the_backend_of_a_release() {
    let f = Fixture::new("download");
    let release = f.mirror();
    // Resolve the channel and download the unsigned archive by its dated tag.
    let tag = "nightly-2026-12-19-abc123";
    let plugin = stand_in("0011223344556677", "nightly plugin");
    let manifest = format!("{{\"version\":\"{tag}\",\"rustc_toolchain\":\"{PINNED}\"}}");
    let asset = publish(&release, tag, &plugin, &manifest);
    let out = f.forge(&["setup", "--version", "nightly"], &[]);
    assert_eq!(out.code, 0, "{}{}", out.stdout, out.stderr);
    assert_eq!(f.downloads(), ["releases?per_page=100&page=1", "SHA256SUMS.txt", asset.as_str()]);
    assert!(out.stdout.contains(&format!("release    {asset} (SHA-256 checked; nightly releases are not signed)\n")), "{}", out.stdout);
    assert_eq!(fs::read_to_string(f.home().join("backend").join(PLUGIN)).unwrap(), plugin);
    assert!(fs::read_to_string(f.marker()).unwrap().ends_with(&format!("toolchain: {PINNED}\n")));
    assert_eq!(fs::read_to_string(f.home().join("manifest.json")).unwrap(), manifest);
    assert_eq!(fs::read(f.home().join("bin/forge")).unwrap(), fs::read(f.exe()).unwrap());
    assert!(!download_left(&f.home()));

    let doctor = f.doctor(&[]);
    assert!(line(&doctor, "pass", "plugin").contains("built for this rustc"), "{}", doctor.stdout);
    // The `forge` on PATH is the tool manager's, which runs: no need to put
    // the copy in ~/.forge/bin first.
    let managed = format!("{}:{}:/usr/bin:/bin", f.exe().parent().unwrap().display(), f.0.join("path").display());
    let doctor = f.forge(&["doctor"], &[("PATH", &managed)]);
    assert!(line(&doctor, "pass", "PATH").contains(&format!("{} (this forge; ", f.exe().display())), "{}", doctor.stdout);
    assert!(line(&doctor, "pass", "plugin").contains("built for this rustc"), "{}", doctor.stdout);
    // Installed now: setup finds it, as it finds one it is given.
    let again = f.forge(&["setup"], &[]);
    assert_eq!(again.code, 0, "{}{}", again.stdout, again.stderr);
    assert!(!again.stdout.contains("release "), "{}", again.stdout);
    f.setup();
    assert_eq!(f.downloads().len(), 3);
    // `--download` replaces what is installed.
    fs::write(f.home().join("backend").join(PLUGIN), stand_in("0011223344556677", "older")).unwrap();
    let out = f.forge(&["setup", "--version", "nightly", "--download"], &[]);
    assert_eq!(out.code, 0, "{}{}", out.stdout, out.stderr);
    assert_eq!(fs::read_to_string(f.home().join("backend").join(PLUGIN)).unwrap(), plugin);
    assert_eq!(f.downloads().len(), 6);
}

/// A release whose signature or SHA-256 does not hold is not installed, and
/// with a bad signature its archive is not even downloaded.
#[test]
#[cfg(any(all(target_os = "linux", target_env = "gnu", any(target_arch = "aarch64", target_arch = "x86_64")), all(target_os = "macos", target_arch = "aarch64")))]
fn setup_installs_no_release_it_cannot_verify() {
    let f = Fixture::new("download-unverified");
    let release = f.mirror();
    let asset = publish(&release, "v1.2.3", &stand_in("0011223344556677", ""), "{}");
    let refused = |out: Out, why: &str| {
        assert_eq!(out.code, 1, "{}{}", out.stdout, out.stderr);
        assert!(out.stderr.contains(why) && out.stderr.contains("Nothing was installed"), "{}", out.stderr);
        assert!(!f.home().join("backend").exists() && !f.home().join("bin").exists() && !f.home().join("manifest.json").exists());
        assert!(!download_left(&f.home()));
    };
    // Not signed.
    refused(f.forge(&["setup", "--version", "v1.2.3"], &[]), "the v1.2.3 release has no signature (SHA256SUMS.txt.sig)");
    // Signed with the release key, but not these sums.
    fs::write(release.join("SHA256SUMS.txt.sig"), V020_SUMS_SIG).unwrap();
    refused(f.forge(&["setup", "--version", "v1.2.3"], &[]), "SHA256SUMS.txt of the v1.2.3 release: BAD signature");
    assert!(!f.downloads().contains(&asset), "{:?}", f.downloads());
    // An archive that is not the one listed (the nightly, unsigned, is
    // still checked against its SHA-256).
    let nightly = publish(&release, "nightly", &stand_in("0011223344556677", ""), "{}");
    fs::write(release.join(&nightly), "tampered").unwrap();
    refused(f.forge(&["setup", "--version", "nightly"], &[]), "SHA-256 mismatch");
}

/// With no plugin and nothing to download, `forge setup` says what to do,
/// without a request it was told not to make.
#[test]
#[cfg(any(all(target_os = "linux", target_env = "gnu", any(target_arch = "aarch64", target_arch = "x86_64")), all(target_os = "macos", target_arch = "aarch64")))]
fn setup_without_a_plugin_says_what_to_do() {
    let f = Fixture::new("download-none");
    f.mirror();
    // A build from source: no release is known to match it.
    let out = f.forge(&["setup"], &[]);
    assert_eq!(out.code, 1, "{}{}", out.stdout, out.stderr);
    for hint in ["built from source", "cargo build --release -p rustc_codegen_forge", "forge setup --backend", "forge setup --version vX.Y.Z", "#install"] {
        assert!(out.stderr.contains(hint), "{hint}: {}", out.stderr);
    }
    let refused = |args: &[&str], env: &[(&str, &str)], why: &str| {
        let out = f.forge(args, env);
        assert_eq!(out.code, 1, "{args:?}: {}{}", out.stdout, out.stderr);
        assert!(out.stderr.contains(why), "{args:?}: {}", out.stderr);
    };
    refused(&["setup", "--no-download"], &[], "--no-download is set");
    refused(&["setup", "--offline"], &[], "--no-download is set");
    refused(&["setup", "--version", "v1.2.3"], &[("FORGE_OFFLINE", "1")], "not downloading a backend: FORGE_OFFLINE is set");
    refused(&["setup"], &[("FORGE_OFFLINE", "1")], "and FORGE_OFFLINE is set");
    refused(&["setup"], &[("FORGE_BACKEND", "/nonexistent/plugin")], "FORGE_BACKEND: /nonexistent/plugin is not a file");
    for args in [&["setup", "--no-download", "--download"][..], &["setup", "--backend", "x", "--version", "v1.2.3"], &["setup", "--version", "latest"]] {
        let out = f.forge(args, &[]);
        assert!(out.code == 2 && out.stderr.contains("usage: forge setup"), "{args:?}: {}", out.stderr);
    }
    assert_eq!(f.downloads(), Vec::<String>::new());
    // A release that is not there.
    let out = f.forge(&["setup", "--version", "v9.9.9"], &[]);
    assert_eq!(out.code, 1, "{}{}", out.stdout, out.stderr);
    assert!(out.stderr.contains("could not get the backend of the v9.9.9 release") && out.stderr.contains("404"), "{}", out.stderr);
    assert!(out.stderr.contains("Nothing was installed") && out.stderr.contains("forge setup --backend"), "{}", out.stderr);
    assert_eq!(f.downloads(), ["SHA256SUMS.txt"]);
    assert!(!download_left(&f.home()));
}

/// The backend of a release needs its rustc: setup installs it with rustup
/// first, as install.sh does, and says what to do when that did not work.
#[test]
#[cfg(any(all(target_os = "linux", target_env = "gnu", any(target_arch = "aarch64", target_arch = "x86_64")), all(target_os = "macos", target_arch = "aarch64")))]
fn setup_installs_the_toolchain_a_downloaded_backend_needs() {
    let f = Fixture::new("download-toolchain");
    let release = f.mirror();
    let log = f.0.join("rustup.log");
    script(&f.0.join("path/rustup"), &format!("[ \"$1\" = toolchain ] || exit 1\necho \"$@\" >> \"{}\"", log.display()));
    let asset = publish(&release, "nightly", &stand_in("abcdefabcdefabcd", ""), r#"{"rustc_toolchain":"1.100.1"}"#);
    let out = f.forge(&["setup", "--version", "nightly"], &[]);
    assert_eq!(out.code, 1, "{}{}", out.stdout, out.stderr);
    assert_eq!(fs::read_to_string(&log).unwrap(), "toolchain install 1.100.1 --profile minimal --component llvm-tools --component clippy --component rustfmt\n");
    assert!(out.stderr.contains("installing the 1.100.1 toolchain the backend needs (rustup)"), "{}", out.stderr);
    let why = format!("backend/{PLUGIN} of {asset} was built for a rustc that is not installed (rustc_driver-abcdefabcdefabcd)");
    assert!(out.stderr.contains(&why), "{}", out.stderr);
    assert!(out.stderr.contains("(rustup toolchain install 1.100.1 --profile minimal), then run `forge setup --version nightly`"), "{}", out.stderr);
    assert!(!f.home().join("backend").join(PLUGIN).exists() && !download_left(&f.home()));
}

impl Fixture {
    /// A plugin that links against `nightly-2026-11-13`, that toolchain, and
    /// a newer `nightly`.
    fn new(name: &str) -> Fixture {
        let dir = std::env::temp_dir().join(format!("forge-doctor-{}-{name}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        // On macOS a new file takes its directory's group: under
        // `/private/tmp`, `wheel` (gid 0), which every trust check accepts
        // and the user may not `chown` back to. The fixture's files are in
        // the user's primary group, as in a home directory.
        let primary = String::from_utf8(Command::new("id").arg("-g").output().unwrap().stdout).unwrap().trim().parse().unwrap();
        std::os::unix::fs::chown(&dir, None, Some(primary)).unwrap();
        fs::create_dir_all(dir.join("project/src")).unwrap();
        let f = Fixture(dir.canonicalize().unwrap());
        fs::write(f.0.join("project/Cargo.toml"), "[package]\nname = \"demo\"\nversion = \"0.1.0\"\n").unwrap();
        fs::write(f.0.join("project/src/lib.rs"), "").unwrap();
        // `cc` and `ccache` are found here, nothing else.
        fs::create_dir_all(f.0.join("path")).unwrap();
        fs::write(f.0.join(PLUGIN), format!("\0@rpath/librustc_driver-0011223344556677.{DLL}\0")).unwrap();
        // A private copy of forge: no plugin built next to Cargo's binary leaks in.
        fs::create_dir_all(f.0.join("bin")).unwrap();
        // A separate process owns the writable fd, so sibling test threads
        // cannot pass it to their children and make exec fail with ETXTBSY.
        assert!(Command::new("cp").arg(FORGE).arg(f.exe()).status().unwrap().success());
        f.toolchain(PINNED, "8eb778d04", "0011223344556677");
        f.toolchain("nightly", "6181cc4f0", "8899aabbccddeeff");
        f
    }

    fn toolchain_dir(&self, name: &str) -> PathBuf {
        self.0.join("rustup/toolchains").join(format!("{name}-{HOST}"))
    }

    fn toolchain(&self, name: &str, commit: &str, driver: &str) {
        self.toolchain_for(HOST, &self.toolchain_dir(name), commit, driver);
    }

    fn toolchain_for(&self, host: &str, dir: &Path, commit: &str, driver: &str) {
        let version = format!("rustc 1.102.0-nightly ({commit})\\ncommit-hash: {commit}\\nhost: {host}\\nrelease: 1.102.0-nightly\\n");
        // rustc tells how it was called.
        script(&dir.join("bin/rustc"), &format!("if [ \"$1\" = -vV ]; then printf '{version}'; exit 0; fi\necho \"rustc $*\""));
        // cargo compiles one crate.
        script(
            &dir.join("bin/cargo"),
            "if [ \"$1\" = -vV ]; then echo 'cargo 1.102.0-nightly'; exit 0; fi\n\
             if [ \"$1\" = clean ]; then echo \"cargo=$0 clean\"; exit 0; fi\n\
             echo \"cargo=$0 toolchain=$RUSTUP_TOOLCHAIN backend=$__FORGE_BACKEND threads=$__FORGE_THREADS\"\n\
             exec \"$RUSTC_WRAPPER\" \"$RUSTC\" --crate-name demo --edition=2021 src/lib.rs --crate-type lib --emit=link -C metadata=0 --out-dir \"$PWD/target\"",
        );
        fs::create_dir_all(dir.join("lib")).unwrap();
        fs::write(dir.join("lib").join(format!("librustc_driver-{driver}.{DLL}")), "").unwrap();
    }

    fn exe(&self) -> PathBuf {
        self.0.join("bin/forge")
    }

    fn home(&self) -> PathBuf {
        self.0.join("home")
    }

    fn marker(&self) -> PathBuf {
        self.home().join("backend").join(PLUGIN).with_extension("rustc-version")
    }

    /// `curl` serves the files of the returned directory by name (any
    /// release, any repository), and notes each name it is asked for.
    fn mirror(&self) -> PathBuf {
        let release = self.0.join("release");
        fs::create_dir_all(&release).unwrap();
        script(
            &self.0.join("path/curl"),
            &format!(
                "for url do :; done\nname=${{url##*/}}\necho \"$name\" >> \"{}\"\n[ -f \"{}/$name\" ] || {{ echo 'curl: (22) The requested URL returned error: 404' >&2; exit 22; }}\ncat \"{}/$name\"",
                self.0.join("curl.log").display(),
                release.display(),
                release.display()
            ),
        );
        release
    }

    /// The names `curl` was asked for.
    fn downloads(&self) -> Vec<String> {
        fs::read_to_string(self.0.join("curl.log")).unwrap_or_default().lines().map(String::from).collect()
    }

    fn forge(&self, args: &[&str], env: &[(&str, &str)]) -> Out {
        self.run(&self.exe(), args, env)
    }

    fn forge_in(&self, dir: &Path, args: &[&str], env: &[(&str, &str)]) -> Out {
        self.run_in(dir, &self.exe(), args, env)
    }

    fn run(&self, exe: &Path, args: &[&str], env: &[(&str, &str)]) -> Out {
        self.output(self.command(exe, args, env))
    }

    fn run_in(&self, dir: &Path, exe: &Path, args: &[&str], env: &[(&str, &str)]) -> Out {
        self.output(self.command_in(dir, exe, args, env))
    }

    fn command(&self, exe: &Path, args: &[&str], env: &[(&str, &str)]) -> Command {
        self.command_in(&self.0.join("project"), exe, args, env)
    }

    fn command_in(&self, dir: &Path, exe: &Path, args: &[&str], env: &[(&str, &str)]) -> Command {
        let mut cmd = Command::new(exe);
        for (name, _) in std::env::vars_os() {
            let text = name.to_string_lossy();
            if ["FORGE_", "__FORGE_", "CARGO", "RUSTUP", "RUSTC", "RUSTFLAGS", "RUSTDOCFLAGS"].iter().any(|p| text.starts_with(p)) {
                cmd.env_remove(&name);
            }
        }
        cmd.args(args)
            .current_dir(dir)
            .env("FORGE_HOME", self.home())
            .env("RUSTUP_HOME", self.0.join("rustup"))
            .env("CARGO_HOME", self.0.join("cargo-home"))
            .env("PATH", format!("{}:/usr/bin:/bin", self.0.join("path").display()))
            .env("SHELL", "/bin/zsh")
            // Whatever machine runs the tests: Rosetta has its own test.
            .env("__FORGE_ROSETTA", "0")
            .envs(env.iter().copied());
        cmd
    }

    fn output(&self, mut cmd: Command) -> Out {
        // On Linux, a sibling test thread's fork() can briefly hold a writable
        // fd to a freshly-copied test executable before exec() closes it.
        let out = {
            let mut tries = 0;
            loop {
                match cmd.output() {
                    Ok(o) => break o,
                    Err(e) if e.kind() == std::io::ErrorKind::ExecutableFileBusy && tries < 20 => {
                        tries += 1;
                        std::thread::sleep(std::time::Duration::from_millis(10));
                    }
                    Err(e) => panic!("{e}"),
                }
            }
        };
        let text = |b: &[u8]| String::from_utf8_lossy(b).into_owned();
        Out { code: out.status.code().unwrap(), stdout: text(&out.stdout), stderr: text(&out.stderr) }
    }

    fn setup(&self) -> Out {
        let out = self.forge(&["setup", "--backend", self.0.join(PLUGIN).to_str().unwrap()], &[]);
        assert_eq!(out.code, 0, "{}", out.stderr);
        out
    }

    /// Both `forge` and `ccache` are on PATH.
    fn complete(&self) -> Vec<(&'static str, String)> {
        script(&self.0.join("path/ccache"), "exit 1");
        vec![("PATH", format!("{}:{}:/usr/bin:/bin", self.home().join("bin").display(), self.0.join("path").display()))]
    }

    fn doctor(&self, env: &[(&str, &str)]) -> Out {
        let path = self.complete();
        let mut all: Vec<(&str, &str)> = path.iter().map(|(k, v)| (*k, v.as_str())).collect();
        all.extend(env);
        self.forge(&["doctor"], &all)
    }
}

/// The line of a check.
fn line<'a>(out: &'a Out, level: &str, what: &str) -> &'a str {
    let start = format!("{level}  {what} ");
    out.stdout.lines().find(|l| l.starts_with(&start)).unwrap_or_else(|| panic!("no `{start}` in:\n{}{}", out.stdout, out.stderr))
}

#[test]
fn setup_records_the_toolchain_of_the_plugin() {
    let f = Fixture::new("marker");
    let out = f.setup();
    // Not the newer `nightly`, which is what rustup has by that name.
    let marker = fs::read_to_string(f.marker()).unwrap();
    let version = format!("rustc 1.102.0-nightly (8eb778d04)\ncommit-hash: 8eb778d04\nhost: {HOST}\nrelease: 1.102.0-nightly\n");
    assert_eq!(marker, format!("{version}toolchain: {PINNED}\n"));
    assert!(out.stdout.contains(&format!("toolchain  {PINNED}\n")), "{}", out.stdout);
    assert!(out.stdout.contains(&format!("export PATH=\"{}:$PATH\"   # in ~/.zshrc", f.home().join("bin").display())), "{}", out.stdout);
    assert!(out.stdout.contains("ccache     not on PATH: C and C++ objects are cached in ") && !out.stdout.contains("brew install"), "{}", out.stdout);
    // Again, from the marker it wrote, and with another selection.
    f.setup();
    let plugin = f.home().join("backend").join(PLUGIN);
    assert_eq!(f.forge(&["setup", "--backend", plugin.to_str().unwrap()], &[("RUSTUP_TOOLCHAIN", "nightly")]).code, 0);
    assert_eq!(fs::read_to_string(f.marker()).unwrap(), marker);
    let path = f.complete();
    let out = f.forge(&["setup", "--backend", plugin.to_str().unwrap()], &[(path[0].0, &path[0].1)]);
    assert!(!out.stdout.contains("export PATH") && !out.stdout.contains("not on PATH"), "{}", out.stdout);

    // Only `nightly` is that rustc: under its date, which comes with a hint.
    let nightly = f.toolchain_dir("nightly");
    fs::remove_dir_all(&nightly).unwrap();
    fs::rename(f.toolchain_dir(PINNED), &nightly).unwrap();
    fs::create_dir_all(nightly.join("lib/rustlib")).unwrap();
    fs::write(nightly.join("lib/rustlib/multirust-channel-manifest.toml"), "manifest-version = \"2\"\ndate = \"2026-11-13\"\n").unwrap();
    let out = f.setup();
    assert_eq!(fs::read_to_string(f.marker()).unwrap(), marker);
    assert!(out.stdout.contains("rustup toolchain install nightly-2026-11-13"), "{}", out.stdout);

    // No rustc for this plugin.
    fs::remove_dir_all(&nightly).unwrap();
    f.toolchain("nightly", "6181cc4f0", "8899aabbccddeeff");
    let out = f.forge(&["setup", "--backend", f.0.join(PLUGIN).to_str().unwrap()], &[]);
    assert!(out.code == 1 && out.stderr.contains("a rustc that is not installed (rustc_driver-0011223344556677)"), "{}", out.stderr);
    assert_eq!(fs::read_to_string(f.marker()).unwrap(), marker);
}

#[test]
fn setup_refuses_a_backend_directory_others_can_write() {
    let f = Fixture::new("open-dest");
    let backend = f.home().join("backend");
    fs::create_dir_all(&backend).unwrap();
    // Group-writable by a group other users can be in (any but the user's
    // private group: macOS's `staff`, a supplementary group).
    let primary = fs::metadata(&backend).unwrap().gid();
    let mut cases = vec![(0o777, primary)];
    cases.extend(shared_group().map(|gid| (0o775, gid)));
    if private_primary_group() == Some(false) {
        cases.push((0o775, primary));
    }
    for (mode, gid) in cases {
        std::os::unix::fs::chown(&backend, None, Some(gid)).unwrap();
        fs::set_permissions(&backend, fs::Permissions::from_mode(mode)).unwrap();
        let out = f.forge(&["setup", "--backend", f.0.join(PLUGIN).to_str().unwrap()], &[]);
        assert_eq!(out.code, 1, "mode {mode:o}, group {gid}: {}{}", out.stdout, out.stderr);
        assert!(out.stderr.contains("is untrusted") && out.stderr.contains("not installing there"), "{}", out.stderr);
        assert!(!backend.join(PLUGIN).exists() && !f.marker().exists());
        assert!(!f.home().join("bin/forge").exists());
    }
    // Private again: setup goes ahead.
    std::os::unix::fs::chown(&backend, None, Some(primary)).unwrap();
    fs::set_permissions(&backend, fs::Permissions::from_mode(0o700)).unwrap();
    f.setup();
    assert!(backend.join(PLUGIN).is_file());
}

/// Whether the user's primary group is one only the user is in, by the
/// system's own tools: no other member, no other account with it as its
/// primary group, accounts only from local files (or systemd), each
/// database on one `db: sources` line of `nsswitch.conf`, and outside any
/// user namespace. `None` where systemd-userdb has records or services this
/// does not look into.
fn private_primary_group() -> Option<bool> {
    // Only Linux has private groups (and `getent`).
    if !cfg!(target_os = "linux") {
        return Some(false);
    }
    let listed = |dir: &str| fs::read_dir(dir).map_or(Vec::new(), |d| d.map(|e| e.unwrap().file_name().into_string().unwrap()).collect());
    let userdb = ["/etc/userdb", "/run/userdb", "/run/host/userdb", "/usr/local/lib/userdb", "/usr/lib/userdb"].iter().any(|d| !listed(d).is_empty());
    let known = ["io.systemd.Multiplexer", "io.systemd.NameServiceSwitch", "io.systemd.DropIn", "io.systemd.DynamicUser", "io.systemd.Machine"];
    let services = listed("/run/systemd/userdb");
    if userdb || services.iter().any(|s| !known.contains(&s.as_str())) {
        return None;
    }
    let identity = |map: &str| fs::read_to_string(map).is_ok_and(|m| m.split_whitespace().eq(["0", "0", "4294967295"]));
    if !identity("/proc/self/uid_map") || !identity("/proc/self/gid_map") {
        return Some(false);
    }
    let run = |program: &str, args: &[&str]| String::from_utf8(Command::new(program).args(args).output().unwrap().stdout).unwrap();
    let (user, gid) = (run("id", &["-un"]).trim().to_owned(), run("id", &["-g"]).trim().to_owned());
    // systemd's dynamic users and machined's container users have ranges
    // of their own, which their services may answer for.
    let id: u32 = gid.parse().unwrap();
    let serves = |service: &str| services.iter().any(|s| s == service);
    if (serves("io.systemd.DynamicUser") && (61184..=65519).contains(&id)) || (serves("io.systemd.Machine") && id >= 0x10000) {
        return Some(false);
    }
    let group = run("getent", &["group", &gid]);
    let members = group.trim().rsplit(':').next().unwrap_or("");
    let alone = members.split(',').filter(|m| !m.is_empty()).all(|m| m == user);
    let others = run("getent", &["passwd"]).lines().any(|l| l.split(':').nth(3) == Some(gid.as_str()) && l.split(':').next() != Some(user.as_str()));
    // SSSD without a configuration, a socket or a cache, as Ubuntu Desktop
    // installs it, and no symbolic link on the way to them.
    let no_file = |path: &str| fs::symlink_metadata(path).is_err_and(|e| e.kind() == std::io::ErrorKind::NotFound);
    let real_dir = |path: &str| fs::symlink_metadata(path).is_ok_and(|md| md.is_dir());
    let sssd_unused = (no_file("/etc/sssd") || real_dir("/etc/sssd"))
        && no_file("/etc/sssd/sssd.conf")
        && (no_file("/etc/sssd/conf.d") || (real_dir("/etc/sssd/conf.d") && fs::read_dir("/etc/sssd/conf.d").is_ok_and(|mut d| d.next().is_none())))
        && ["/var/lib/sss", "/var/lib/sss/pipes", "/var/lib/sss/mc"].iter().all(|dir| real_dir(dir))
        && no_file("/var/lib/sss/pipes/nss")
        && fs::read_dir("/var/lib/sss/mc").is_ok_and(|mut d| d.next().is_none());
    let local = fs::read_to_string("/etc/nsswitch.conf").map_or(true, |text| {
        ["passwd", "group", "initgroups"].iter().all(|db| {
            let lines: Vec<&str> = text
                .lines()
                .map(|l| l.split('#').next().unwrap().trim_start())
                .filter(|l| l.split(|c: char| c.is_whitespace() || c == ':').next().is_some_and(|name| name.eq_ignore_ascii_case(db)))
                .collect();
            match lines[..] {
                [] => true,
                [line] => line[db.len()..].trim_start().strip_prefix(':').is_some_and(|services| {
                    // Actions (`[NOTFOUND=return]`, spaces and all) are not
                    // sources; one left open, or a stray `]`, is not read.
                    let mut sources = String::new();
                    let mut in_action = false;
                    for c in services.chars() {
                        match (c, in_action) {
                            ('[', false) => in_action = true,
                            (']', true) => {
                                in_action = false;
                                sources.push(' ');
                            }
                            ('[' | ']', _) => return false,
                            (_, true) => {}
                            (c, false) => sources.push(c),
                        }
                    }
                    !in_action && sources.split_whitespace().all(|w| matches!(w, "files" | "compat" | "altfiles" | "systemd") || (w == "sss" && sssd_unused))
                }),
                _ => false,
            }
        })
    });
    Some(!group.is_empty() && alone && !others && local)
}

/// A supplementary group of the user: one other users can be in.
fn shared_group() -> Option<u32> {
    let ids = String::from_utf8(Command::new("id").arg("-G").output().unwrap().stdout).unwrap();
    let primary: u32 = String::from_utf8(Command::new("id").arg("-g").output().unwrap().stdout).unwrap().trim().parse().unwrap();
    ids.split_whitespace().filter_map(|g| g.parse().ok()).find(|&g| g != primary && g != 0)
}

/// Every directory and file of `dir` writable by the user's group
/// (`writable`), as `umask 002` (Ubuntu's and Fedora's default) leaves
/// them, or not.
fn set_group_write(dir: &Path, writable: bool) {
    let md = fs::symlink_metadata(dir).unwrap();
    if md.file_type().is_symlink() {
        return;
    }
    let mode = md.permissions().mode() & 0o7777;
    fs::set_permissions(dir, fs::Permissions::from_mode(if writable { mode | 0o020 } else { mode & !0o020 })).unwrap();
    if md.is_dir() {
        for entry in fs::read_dir(dir).unwrap() {
            set_group_write(&entry.unwrap().path(), writable);
        }
    }
}

#[test]
fn umask_002_trees_work_when_only_the_user_s_private_group_can_write() {
    let f = Fixture::new("umask-002");
    set_group_write(&f.0, true);
    let out = f.forge(&["setup", "--backend", f.0.join(PLUGIN).to_str().unwrap()], &[]);
    match private_primary_group() {
        Some(true) => {}
        // Fail closed: the group may have other members.
        Some(false) => {
            assert!(out.code == 1 && out.stderr.contains("which other users can be in"), "{}{}", out.stdout, out.stderr);
            return;
        }
        None => return eprintln!("skipped: systemd-userdb has records or services this test does not look into"),
    }
    assert_eq!(out.code, 0, "{}{}", out.stdout, out.stderr);
    set_group_write(&f.home(), true);
    let plugin = f.home().join("backend").join(PLUGIN);
    assert_ne!(fs::metadata(&plugin).unwrap().permissions().mode() & 0o020, 0);
    let out = f.doctor(&[]);
    assert_eq!(out.code, 0, "{}", out.stdout);
    assert!(line(&out, "pass", "plugin").contains("built for this rustc"), "{}", out.stdout);
    let build = f.forge(&["build", "--no-store"], &[]);
    assert!(build.code == 0 && build.stdout.contains(&format!("backend={} ", plugin.display())), "{}{}", build.stdout, build.stderr);
    // The same directory, writable by a group others can be in, is not
    // trusted, unless the user says so.
    if let Some(shared) = shared_group() {
        let backend = f.home().join("backend");
        std::os::unix::fs::chown(&backend, None, Some(shared)).unwrap();
        let out = f.doctor(&[]);
        let why = format!("the directory {} is writable by group {shared}, which other users can be in", backend.display());
        assert!(out.code == 1 && line(&out, "FAIL", "plugin").contains(&why), "{}", out.stdout);
        assert!(line(&f.doctor(&[("FORGE_ALLOW_UNTRUSTED_BACKEND", "1")]), "warn", "plugin").contains(&why));
        let build = f.forge(&["build", "--no-store"], &[]);
        assert!(build.stderr.contains(&why) && build.stdout.contains("backend= "), "{}{}", build.stdout, build.stderr);
    }
}

/// In bubblewrap's user namespace, root's directories show as
/// `overflowuid`: the ones above the home directory are trusted, nothing
/// else they hold is. No group is the user's private group in there.
#[test]
#[cfg(target_os = "linux")]
fn a_user_namespace_trusts_only_the_unmapped_directories_above_home() {
    let f = Fixture::new("userns");
    let run = |program: &str, args: &[&str]| Command::new(program).args(args).output().ok().filter(|o| o.status.success());
    let home = run("getent", &["passwd", &unsafe { libc::geteuid() }.to_string()])
        .and_then(|o| String::from_utf8(o.stdout).ok()?.trim().split(':').nth(5).map(PathBuf::from));
    let Some(bwrap) = run("sh", &["-c", "command -v bwrap"]).map(|o| String::from_utf8(o.stdout).unwrap().trim().to_owned()) else {
        return eprintln!("skipped: no bwrap");
    };
    if run(&bwrap, &["--unshare-user", "--ro-bind", "/", "/", "true"]).is_none() {
        return eprintln!("skipped: bwrap cannot create a user namespace here");
    }
    let Some(home) = home.map(|home| home.canonicalize().unwrap_or(home)).filter(|home| f.0.starts_with(home)) else {
        return eprintln!("skipped: the temporary directory is not in the home directory");
    };
    if f.0.ancestors().skip(1).take_while(|dir| dir.starts_with(&home)).any(|dir| fs::metadata(dir).unwrap().mode() & 0o022 != 0) {
        return eprintln!("skipped: a directory between the home directory and the temporary directory is group- or world-writable");
    }
    fs::set_permissions(&f.0, fs::Permissions::from_mode(0o700)).unwrap();
    f.setup();
    set_group_write(&f.0, false);
    let fixture = f.0.to_str().unwrap();
    let sandboxed = |env: &[(&str, &str)]| {
        let path = f.complete();
        let mut all: Vec<(&str, &str)> = path.iter().map(|(k, v)| (*k, v.as_str())).collect();
        all.extend(env);
        let exe = f.exe();
        let args = ["--unshare-user", "--ro-bind", "/", "/", "--bind", fixture, fixture, "--dev", "/dev", "--proc", "/proc", "--", exe.to_str().unwrap(), "doctor"];
        f.output(f.command(Path::new(&bwrap), &args, &all))
    };
    let out = sandboxed(&[]);
    assert_eq!(out.code, 0, "{}{}", out.stdout, out.stderr);
    assert!(line(&out, "pass", "plugin").contains("built for this rustc"), "{}", out.stdout);
    // A plugin in root's `/usr`: who owns that is not known in here.
    let out = sandboxed(&[("FORGE_BACKEND", "/usr/bin/env")]);
    let why = "the directory /usr belongs to another user outside this user namespace (uid 65534)";
    assert!(out.code == 1 && line(&out, "FAIL", "plugin").contains(why), "{}", out.stdout);
    // The user's group: the account files in here may list no one else
    // while it is shared outside, so it is not trusted, private or not.
    let backend = f.home().join("backend");
    let md = fs::metadata(&backend).unwrap();
    fs::set_permissions(&backend, fs::Permissions::from_mode(md.mode() & 0o7777 | 0o020)).unwrap();
    let out = sandboxed(&[]);
    let why = format!("the directory {} is writable by group {}, which other users can be in", backend.display(), md.gid());
    assert!(out.code == 1 && line(&out, "FAIL", "plugin").contains(&why), "{}", out.stdout);
    if private_primary_group() == Some(true) {
        let out = f.doctor(&[]);
        assert!(out.code == 0 && line(&out, "pass", "plugin").contains("built for this rustc"), "{}", out.stdout);
    }
}

#[test]
fn a_newer_nightly_does_not_disable_the_plugin() {
    let f = Fixture::new("newer");
    f.setup();
    let plugin = f.home().join("backend").join(PLUGIN);
    let default = f.forge(&["build", "--no-store"], &[]);
    assert!(default.stdout.contains(&format!("toolchain={PINNED}-{HOST} backend={} ", plugin.display())), "{}", default.stdout);
    assert!(!default.stderr.contains("LLVM"), "{}", default.stderr);
    // `check` is in the same target directory: the same rustc.
    assert!(f.forge(&["check", "--no-store"], &[]).stdout.contains(&format!("toolchain={PINNED}-")));
    // A stable selection is not one of the plugin's.
    assert!(f.forge(&["build", "--no-store"], &[("RUSTUP_TOOLCHAIN", "stable")]).stdout.contains(&format!("toolchain={PINNED}-")));
    // The user's choice.
    for (args, env) in [(&["+nightly", "build", "--no-store"][..], &[][..]), (&["build", "--no-store"], &[("RUSTUP_TOOLCHAIN", "nightly")])] {
        let out = f.forge(args, env);
        assert!(out.stdout.contains(&format!("toolchain=nightly-{HOST} backend= ")), "{}", out.stdout);
    }
    // A marker from before: the plugin says what it links against.
    let marker = fs::read_to_string(f.marker()).unwrap();
    fs::write(f.marker(), marker.replace(&format!("toolchain: {PINNED}\n"), "")).unwrap();
    assert!(f.forge(&["build", "--no-store"], &[]).stdout.contains(&format!("toolchain={PINNED}-")));
}

#[test]
fn different_cargos_are_reported_by_compiling_and_pass_through_commands() {
    let f = Fixture::new("different-cargos");
    f.setup();
    let compiling = f.toolchain_dir(PINNED).join("bin/cargo");
    let pass_through = f.0.join("cargo-home/bin/cargo");
    script(&pass_through, "echo 'pass-through clean'; exit 0");
    let notice = format!(
        "forge: compiling commands use {}; pass-through commands use {}",
        compiling.display(),
        pass_through.display()
    );

    for args in [&["build", "--no-store"][..], &["clean"][..]] {
        let out = f.forge(args, &[]);
        assert_eq!(out.code, 0, "{}{}", out.stdout, out.stderr);
        assert_eq!(out.stderr.matches(&notice).count(), 1, "missing or duplicate notice in:\n{}{}", out.stdout, out.stderr);
    }
    // Cargo's quiet flag also silences Forge's notices.
    for args in [&["build", "--no-store", "--quiet"][..], &["clean", "--quiet"][..]] {
        let out = f.forge(args, &[]);
        assert_eq!(out.code, 0, "{}{}", out.stdout, out.stderr);
        assert!(!out.stderr.contains(&notice), "quiet command printed the notice:\n{}", out.stderr);
    }
}

#[test]
fn matching_cargos_are_not_reported_by_compiling_or_pass_through_commands() {
    let f = Fixture::new("matching-cargos");
    f.setup();
    let compiling = f.toolchain_dir(PINNED).join("bin/cargo");
    let pass_through = f.0.join("cargo-home/bin/cargo");
    fs::create_dir_all(pass_through.parent().unwrap()).unwrap();
    fs::hard_link(&compiling, &pass_through).unwrap();
    let notice = "compiling commands use";

    for args in [&["build", "--no-store"][..], &["clean"][..]] {
        let out = f.forge(args, &[]);
        assert_eq!(out.code, 0, "{}{}", out.stdout, out.stderr);
        assert!(!out.stderr.contains(notice), "matching cargos produced a notice:\n{}", out.stderr);
    }
}

#[test]
fn each_choice_of_a_toolchain_comes_before_the_next() {
    let f = Fixture::new("precedence");
    f.setup();
    for (name, commit) in [("nightly-2026-11-20", "aaaaaaaaa"), ("nightly-2026-11-21", "bbbbbbbbb"), ("nightly-2026-11-22", "ccccccccc")] {
        f.toolchain(name, commit, &commit.repeat(2)[..16]);
    }
    let cargo = f.toolchain_dir("nightly-2026-11-20").join("bin/cargo");
    let forge_cargo = ("FORGE_CARGO", cargo.to_str().unwrap());
    let argument = "+nightly-2026-11-21";
    let variable = ("RUSTUP_TOOLCHAIN", "nightly-2026-11-22");
    let used = |args: &[&str], env: &[(&str, &str)], name: &str| {
        let args = [args, &["build", "--no-store"]].concat();
        let out = f.forge(&args, env);
        let start = format!("cargo={} toolchain={name}-{HOST} ", f.toolchain_dir(name).join("bin/cargo").display());
        assert!(out.code == 0 && out.stdout.starts_with(&start), "no {start}\n{}{}", out.stdout, out.stderr);
    };
    used(&[argument], &[forge_cargo, variable], "nightly-2026-11-20");
    used(&[argument], &[variable], "nightly-2026-11-21");
    used(&[], &[variable], "nightly-2026-11-22");
    used(&[], &[], PINNED);
    fs::remove_dir_all(f.toolchain_dir(PINNED)).unwrap();
    used(&[], &[], "nightly");
    // Without the one in between.
    used(&[], &[forge_cargo, variable], "nightly-2026-11-20");
    used(&[argument], &[forge_cargo], "nightly-2026-11-20");
}

fn warnings(out: &Out) -> Vec<&str> {
    out.stderr.lines().filter(|l| l.starts_with("forge: warning: ")).collect()
}

/// A build that LLVM got because the installation is broken.
fn broken(out: &Out, why: &str) {
    let w = warnings(out);
    assert!(w.len() == 1 && w[0].contains(why) && w[0].contains("with LLVM (`forge doctor` ") && w[0].contains("`forge setup`"), "{}", out.stderr);
    assert!(out.code == 0 && out.stdout.contains(" backend= ") && out.stdout.contains(" -Zthreads=1"), "{}", out.stdout);
}

#[test]
fn an_accidental_llvm_build_says_so_and_has_one_frontend_thread() {
    let f = Fixture::new("fallback");
    f.setup();
    let nightly = [("RUSTUP_TOOLCHAIN", "nightly")];
    broken(&f.forge(&["build", "--no-store"], &nightly), "built for `rustc 1.102.0-nightly (8eb778d04)`, not `rustc 1.102.0-nightly (6181cc4f0)`");
    // Even with --quiet.
    broken(&f.forge(&["-q", "test", "--no-store"], &nightly), "built for");
    broken(&f.forge(&["build", "--no-store"], &[("FORGE_BACKEND", "/nowhere")]), "the Forge plugin is missing");
    // FORGE_THREADS is the user's.
    let out = f.forge(&["build", "--no-store"], &[nightly[0], ("FORGE_THREADS", "3")]);
    assert!(warnings(&out).len() == 1 && out.stdout.contains(" -Zthreads=3"), "{}{}", out.stdout, out.stderr);
    // LLVM on purpose, and a build that has no code to generate.
    for args in [&["build", "--no-store", "--llvm"][..], &["check", "--no-store"]] {
        let out = f.forge(args, &nightly);
        assert!(warnings(&out).is_empty() && !out.stdout.contains("-Zthreads=1"), "{}{}", out.stdout, out.stderr);
    }
    // The toolchain went away.
    fs::remove_dir_all(f.toolchain_dir(PINNED)).unwrap();
    broken(&f.forge(&["build", "--no-store"], &[]), "built for");
}

#[test]
fn a_toolchain_without_a_working_cargo_is_not_used() {
    let f = Fixture::new("cargo");
    f.setup();
    assert!(f.forge(&["build", "--no-store"], &[]).stdout.contains(&format!("toolchain={PINNED}-{HOST} ")));
    let cargo = f.toolchain_dir(PINNED).join("bin/cargo");
    let text = fs::read_to_string(&cargo).unwrap();
    let unusable = |tool: &str| {
        // The next one, which is not the plugin's.
        let out = f.forge(&["build", "--no-store"], &[]);
        broken(&out, "built for");
        assert!(out.stdout.contains(&format!("toolchain=nightly-{HOST} ")), "{}", out.stdout);
        let out = f.doctor(&[]);
        assert!(out.code == 1 && line(&out, "FAIL", "toolchain").contains(&format!("the pinned {PINNED} has no working {tool}")), "{}", out.stdout);
        // Chosen: that one or none.
        let out = f.doctor(&[("RUSTUP_TOOLCHAIN", PINNED)]);
        assert!(out.code == 1 && line(&out, "FAIL", "toolchain").contains(&format!("toolchain `{PINNED}` has no working {tool}")), "{}", out.stdout);
        let out = f.forge(&["build", "--no-store"], &[("RUSTUP_TOOLCHAIN", PINNED)]);
        assert!(out.code == 101 && out.stderr.contains("has no working"), "{}", out.stderr);
        let out = f.doctor(&[("FORGE_CARGO", cargo.to_str().unwrap())]);
        assert!(out.code == 1 && line(&out, "FAIL", "toolchain").contains("do not point to a working toolchain"), "{}", out.stdout);
    };
    // Missing, not executable, failing, and something else.
    fs::remove_file(&cargo).unwrap();
    unusable("cargo");
    fs::write(&cargo, &text).unwrap();
    fs::set_permissions(&cargo, fs::Permissions::from_mode(0o644)).unwrap();
    unusable("cargo");
    script(&cargo, "echo 'cargo 1.102.0-nightly'; exit 1");
    unusable("cargo");
    script(&cargo, "echo hello");
    unusable("cargo");
    common::write_executable(&cargo, &text);
    assert_eq!(f.doctor(&[]).code, 0);
    fs::remove_file(f.toolchain_dir(PINNED).join("bin/rustc")).unwrap();
    unusable("rustc");
}

#[test]
fn a_launcher_outside_of_the_toolchain_is_its_rustc() {
    let f = Fixture::new("launcher");
    f.setup();
    let tc = f.toolchain_dir(PINNED);
    let launcher = f.0.join("launcher/rustc");
    script(&launcher, &format!("[ \"$1 $2\" = '--print sysroot' ] && echo '{0}' && exit 0\nexec '{0}/bin/rustc' \"$@\"", tc.display()));
    let cargo = tc.join("bin/cargo");
    let env = [("FORGE_CARGO", cargo.to_str().unwrap()), ("FORGE_RUSTC", launcher.to_str().unwrap())];
    let out = f.forge(&["build", "--no-store"], &env);
    assert!(warnings(&out).is_empty() && out.stdout.contains(&format!("backend={} ", f.home().join("backend").join(PLUGIN).display())), "{}{}", out.stdout, out.stderr);
    assert_eq!(f.doctor(&env).code, 0);
}

#[test]
fn another_host_is_not_one_of_the_plugin_s() {
    let f = Fixture::new("host");
    f.setup();
    let hosts = ["aarch64-apple-darwin", "x86_64-apple-darwin", "aarch64-unknown-linux-gnu", "x86_64-unknown-linux-gnu"];
    for host in hosts.into_iter().filter(|&h| h != HOST) {
        let name = format!("nightly-2026-11-13-{host}");
        f.toolchain_for(host, &f.0.join("rustup/toolchains").join(&name), "8eb778d04", "0011223344556677");
        let env = [("RUSTUP_TOOLCHAIN", name.as_str())];
        let out = f.doctor(&env);
        assert!(out.code == 1 && line(&out, "FAIL", "toolchain").contains(&format!("requires a {HOST} host (host is {host})")), "{}", out.stdout);
        // The user's choice: LLVM, with a note.
        let out = f.forge(&["build", "--no-store"], &env);
        assert!(out.code == 0 && warnings(&out).is_empty() && out.stdout.contains(" backend= "), "{}{}", out.stdout, out.stderr);
        assert!(out.stderr.contains(&format!("requires a {HOST} host (host is {host})")), "{}", out.stderr);
    }
    // By accident: what is installed as the plugin's is another host's.
    let other = if HOST == "x86_64-unknown-linux-gnu" { "aarch64-unknown-linux-gnu" } else { "x86_64-unknown-linux-gnu" };
    f.toolchain_for(other, &f.toolchain_dir(PINNED), "8eb778d04", "0011223344556677");
    broken(&f.forge(&["build", "--no-store"], &[]), &format!("requires a {HOST} host"));
}

#[test]
fn doctor_passes_a_complete_installation() {
    let f = Fixture::new("healthy");
    f.setup();
    let out = f.doctor(&[]);
    assert_eq!(out.code, 0, "{}", out.stdout);
    line(&out, "pass", "PATH");
    assert!(line(&out, "pass", "host").contains(&format!("{HOST}: ")) && line(&out, "pass", "host").ends_with(PLUGIN), "{}", out.stdout);
    if HOST.contains("-linux-") {
        assert!(line(&out, "pass", "host").contains("native Linux host"));
        line(&out, "pass", "linker");
    }
    assert!(line(&out, "pass", "toolchain").contains(&format!("{PINNED} (pinned by `forge setup`): rustc 1.102.0-nightly (8eb778d04)")));
    assert!(line(&out, "pass", "plugin").contains("built for this rustc"));
    line(&out, "pass", "ccache");
    assert!(line(&out, "pass", "store").contains(&format!("{}: 0 units", f.home().join("store").display())));
    assert!(out.stdout.ends_with("Forge works (0 warnings).\n"), "{}", out.stdout);
    // What the project asks for.
    fs::write(f.0.join("project/rust-toolchain.toml"), format!("[toolchain]\nchannel = \"{PINNED}\"\n")).unwrap();
    line(&f.doctor(&[]), "pass", "project");
    fs::write(f.0.join("project/rust-toolchain.toml"), "[toolchain]\nchannel = \"1.90\"\n").unwrap();
    let out = f.doctor(&[]);
    assert!(out.code == 0 && line(&out, "warn", "project").contains(&format!("asks for 1.90; `forge` builds with {PINNED}")));
    assert_eq!(f.forge(&["doctor", "--fix"], &[]).code, 2);
    // An x64 toolchain on Apple silicon works, translated.
    if cfg!(target_os = "macos") {
        let out = f.doctor(&[("__FORGE_ROSETTA", "1")]);
        assert_eq!(out.code, 0, "{}", out.stdout);
        assert!(line(&out, "warn", "host").contains(&format!("{HOST} under Rosetta")), "{}", out.stdout);
        assert!(out.stdout.contains("rustup set default-host aarch64-apple-darwin"), "{}", out.stdout);
    }
}

#[test]
fn doctor_warns_about_what_still_works() {
    let f = Fixture::new("warnings");
    f.setup();
    let out = f.forge(&["doctor"], &[]);
    assert_eq!(out.code, 0, "{}", out.stdout);
    assert!(line(&out, "warn", "PATH").contains("is not on PATH") && out.stdout.contains("export PATH="));
    let built_in = f.home().join("native-cache").display().to_string();
    assert!(line(&out, "pass", "ccache").contains("not on PATH") && line(&out, "pass", "ccache").ends_with(&built_in));
    let forced = f.doctor(&[("FORGE_NATIVE_CACHE", "1")]);
    assert!(line(&forced, "pass", "ccache").ends_with(&built_in));
    assert!(out.stdout.ends_with("Forge works (1 warning).\n"), "{}", out.stdout);
    assert!(line(&f.forge(&["doctor"], &[("FORGE_NATIVE_CACHE", "0")]), "pass", "ccache").contains("off"));
    // Another `forge` (Foundry's) comes first.
    let other = f.0.join("path/forge");
    script(&other, "exit 0");
    let out = f.forge(&["doctor"], &[]);
    assert!(out.code == 0 && line(&out, "warn", "PATH").contains(&format!("`forge` is {}, not ", other.display())));
    fs::remove_file(other).unwrap();
    // The marker's toolchain has another name now: found, and not pinned.
    fs::rename(f.toolchain_dir(PINNED), f.toolchain_dir("custom")).unwrap();
    let out = f.doctor(&[]);
    assert!(out.code == 0 && line(&out, "warn", "toolchain").contains(&format!("custom (the one the plugin links against): rustc 1.102.0-nightly (8eb778d04); the pinned {PINNED} is not installed")), "{}", out.stdout);
    // No marker.
    fs::remove_file(f.marker()).unwrap();
    let out = f.doctor(&[]);
    assert!(out.code == 0 && line(&out, "warn", "plugin").contains("has no marker"), "{}", out.stdout);
}

#[test]
fn doctor_fails_a_broken_installation() {
    let f = Fixture::new("broken");
    let out = f.doctor(&[]);
    assert!(out.code == 1 && line(&out, "FAIL", "plugin").contains("not installed") && out.stdout.contains("Forge is broken: 1 failed"), "{}", out.stdout);
    f.setup();
    let out = f.doctor(&[("FORGE_BACKEND", "/nowhere")]);
    assert!(out.code == 1 && line(&out, "FAIL", "plugin").contains("FORGE_BACKEND: /nowhere is not a file"));
    // Another rustc, by choice and by accident.
    let out = f.doctor(&[("RUSTUP_TOOLCHAIN", "nightly")]);
    assert!(out.code == 1 && line(&out, "pass", "toolchain").contains("nightly (RUSTUP_TOOLCHAIN)"), "{}", out.stdout);
    assert!(line(&out, "FAIL", "plugin").contains("not `rustc 1.102.0-nightly (6181cc4f0)`"));
    let pinned = f.toolchain_dir(PINNED);
    fs::rename(&pinned, f.0.join("away")).unwrap();
    let out = f.doctor(&[]);
    assert!(out.code == 1 && line(&out, "FAIL", "plugin").contains("built for"));
    assert!(line(&out, "warn", "toolchain").contains("nightly (floating)") && out.stdout.contains("rustup toolchain install nightly-2026-11-13"), "{}", out.stdout);
    fs::rename(f.0.join("away"), &pinned).unwrap();
    // The plugin was replaced under its marker.
    fs::write(f.home().join("backend").join(PLUGIN), "rustc_driver-8899aabbccddeeff").unwrap();
    let out = f.doctor(&[]);
    assert!(out.code == 1 && line(&out, "FAIL", "plugin").contains("links against another rustc than its marker says"), "{}", out.stdout);
    assert!(out.stdout.contains("\n                 forge setup\n"), "{}", out.stdout);
    // rustc would fail to load it: the build says the same, and is LLVM's.
    broken(&f.forge(&["build", "--no-store"], &[]), "links against another rustc than its marker says");
    broken(&f.forge(&["-q", "test", "--no-store"], &[]), "links against another rustc than its marker says");
    f.setup();
    assert!(warnings(&f.forge(&["build", "--no-store"], &[])).is_empty());
    // The store cannot be written.
    fs::write(f.0.join("file"), "").unwrap();
    let out = f.doctor(&[("FORGE_STORE", f.0.join("file").to_str().unwrap())]);
    assert!(out.code == 1 && line(&out, "FAIL", "store").contains("cannot write"), "{}", out.stdout);
    // No toolchain at all.
    fs::remove_dir_all(f.0.join("rustup")).unwrap();
    let out = f.doctor(&[("CARGO_HOME", f.0.join("cargo-home").to_str().unwrap())]);
    assert!(out.code == 1 && line(&out, "FAIL", "toolchain").contains("no Rust toolchain found"), "{}", out.stdout);
}

/// `setup` without `--backend` installs the plugin next to `forge` into
/// `FORGE_HOME`, and the installed plugin then wins over that sibling.
#[test]
fn forge_home_prefers_its_backend_over_a_plugin_next_to_forge() {
    let f = Fixture::new("sibling");
    let sibling = f.exe().with_file_name(PLUGIN);
    fs::copy(f.0.join(PLUGIN), &sibling).unwrap();
    let out = f.forge(&["setup"], &[]);
    assert_eq!(out.code, 0, "{}", out.stderr);
    assert_eq!(fs::read(f.home().join("backend").join(PLUGIN)).unwrap(), fs::read(&sibling).unwrap());
    // A sibling built for another rustc does not hide the installed plugin.
    fs::write(&sibling, format!("\0@rpath/librustc_driver-deadbeefdeadbeef.{DLL}\0")).unwrap();
    let out = f.doctor(&[]);
    assert_eq!(out.code, 0, "{}", out.stdout);
    assert!(line(&out, "pass", "plugin").contains("built for this rustc"));
}

/// Stable `1.100.1` works out of the box with 0 nightly toolchains installed:
/// `forge setup` records `1.100.1`, `forge doctor` passes with 0 warnings, and
/// `RUSTC_BOOTSTRAP=1` is set ONLY on the wrapped `rustc` invocation that
/// passes `-Zcodegen-backend=...` — never on `cargo`, `build.rs`, proc-macros,
/// or `--print` / `-vV` probes.
#[test]
fn stable_toolchain_works_without_nightly_and_scopes_rustc_bootstrap() {
    let f = Fixture::new("stable-only");
    // Remove every nightly toolchain so only stable `1.100.1` exists.
    fs::remove_dir_all(f.0.join("rustup/toolchains")).unwrap();
    let stable_driver = "1122334455667788";
    let stable_plugin = f.0.join("stable-plugin").join(PLUGIN);
    fs::create_dir_all(stable_plugin.parent().unwrap()).unwrap();
    fs::write(&stable_plugin, format!("\0@rpath/librustc_driver-{stable_driver}.{DLL}\0")).unwrap();

    let dir = f.toolchain_dir("1.100.1");
    let version = format!("rustc 1.100.1 (20ddd0171 2026-11-25)\\ncommit-hash: 20ddd0171\\nhost: {HOST}\\nrelease: 1.100.1\\n");
    script(
        &dir.join("bin/rustc"),
        &format!(
            "if [ \"$1\" = -vV ]; then printf '{version}'; exit 0; fi\n\
             if [ \"$1\" = --version ]; then echo 'rustc 1.100.1 (20ddd0171 2026-11-25)'; exit 0; fi\n\
             echo \"rustc bootstrap=${{RUSTC_BOOTSTRAP:-unset}} $*\""
        ),
    );
    script(
        &dir.join("bin/cargo"),
        "if [ \"$1\" = -vV ]; then echo 'cargo 1.100.1'; exit 0; fi\n\
         echo \"cargo bootstrap=${RUSTC_BOOTSTRAP:-unset} toolchain=$RUSTUP_TOOLCHAIN backend=$__FORGE_BACKEND\"\n\
         echo \"build_rs bootstrap=${RUSTC_BOOTSTRAP:-unset} rustc=$($RUSTC --version)\"\n\
         \"$RUSTC_WRAPPER\" \"$RUSTC\" --print cfg\n\
         \"$RUSTC_WRAPPER\" \"$RUSTC\" --crate-name pm --edition=2021 src/lib.rs --crate-type proc-macro --emit=link -C metadata=1 --out-dir \"$PWD/target\"\n\
         \"$RUSTC_WRAPPER\" \"$RUSTC\" --crate-name demo --edition=2021 src/lib.rs --crate-type lib --emit=link -C metadata=0 --out-dir \"$PWD/target\"",
    );
    fs::create_dir_all(dir.join("lib")).unwrap();
    fs::write(dir.join("lib").join(format!("librustc_driver-{stable_driver}.{DLL}")), "").unwrap();

    let out = f.forge(&["setup", "--backend", stable_plugin.to_str().unwrap()], &[]);
    assert_eq!(out.code, 0, "{}{}", out.stdout, out.stderr);
    assert!(out.stdout.contains("toolchain  1.100.1\n"), "{}", out.stdout);

    let doc = f.doctor(&[]);
    assert_eq!(doc.code, 0, "{}{}", doc.stdout, doc.stderr);
    assert!(line(&doc, "pass", "toolchain").contains("1.100.1"), "{}", doc.stdout);
    assert!(line(&doc, "pass", "plugin").contains("built for this rustc"), "{}", doc.stdout);
    assert!(doc.stdout.ends_with("Forge works (0 warnings).\n"), "{}", doc.stdout);

    let installed = f.home().join("backend").join(PLUGIN);
    let backend = format!("-Zcodegen-backend={}", installed.display());
    // With `--no-host-macros` the proc-macro is LLVM's; by default it is
    // Forge's where Forge compiles host code (macOS and glibc Linux).
    let host_macros = cfg!(any(target_os = "macos", all(target_os = "linux", target_env = "gnu")));
    for no_host_macros in [true, false] {
        let args: &[&str] = if no_host_macros { &["build", "--no-store", "--no-host-macros"] } else { &["build", "--no-store"] };
        let build = f.forge(args, &[]);
        assert_eq!(build.code, 0, "{}{}", build.stdout, build.stderr);
        assert!(warnings(&build).is_empty(), "{}", build.stderr);
        // cargo itself and build.rs never see RUSTC_BOOTSTRAP.
        assert!(build.stdout.contains(&format!("cargo bootstrap=unset toolchain=1.100.1-{HOST} backend={}", installed.display())), "{}", build.stdout);
        assert!(build.stdout.contains("build_rs bootstrap=unset rustc=rustc 1.100.1"), "{}", build.stdout);
        // `--print cfg` probe never sees RUSTC_BOOTSTRAP.
        assert!(build.stdout.contains("rustc bootstrap=unset --print cfg"), "{}", build.stdout);
        // A proc-macro LLVM compiles never sees RUSTC_BOOTSTRAP; one Forge
        // compiles sees it with -Zcodegen-backend, as target code does.
        let pm = build.stdout.lines().find(|l| l.contains("--crate-name pm ")).unwrap_or_default();
        if no_host_macros || !host_macros {
            assert!(pm.starts_with("rustc bootstrap=unset ") && !pm.contains(&backend), "{args:?}: {}", build.stdout);
        } else {
            assert!(pm.starts_with("rustc bootstrap=1 ") && pm.contains(&backend), "{args:?}: {}", build.stdout);
        }
        // Target crate compiled with Forge sees RUSTC_BOOTSTRAP=1 AND -Zcodegen-backend.
        let demo = build.stdout.lines().find(|l| l.contains("--crate-name demo ")).unwrap_or_default();
        assert!(demo.starts_with("rustc bootstrap=1 ") && demo.contains(&backend), "{args:?}: {}", build.stdout);
    }
}

/// Dual-plugin installation (`1.100.1` + `nightly-2026-11-13`): Forge selects
/// the matching plugin automatically for stable, `rust-toolchain.toml`, and
/// `+toolchain`, setting `RUSTC_BOOTSTRAP=1` only on stable Forge units.
#[test]
fn dual_plugins_select_stable_and_nightly_automatically() {
    let f = Fixture::new("dual");
    let stable_driver = "1122334455667788";
    let stable_plugin = f.0.join("stable-plugin").join(PLUGIN);
    fs::create_dir_all(stable_plugin.parent().unwrap()).unwrap();
    fs::write(&stable_plugin, format!("\0@rpath/librustc_driver-{stable_driver}.{DLL}\0")).unwrap();

    // Add stable `1.100.1` next to `nightly-2026-11-13`, and record bootstrap in both.
    for (name, release, commit, driver) in [
        ("1.100.1", "1.100.1", "20ddd0171", stable_driver),
        (PINNED, "1.102.0-nightly", "8eb778d04", "0011223344556677"),
    ] {
        let dir = f.toolchain_dir(name);
        let version = format!("rustc {release} ({commit})\\ncommit-hash: {commit}\\nhost: {HOST}\\nrelease: {release}\\n");
        script(
            &dir.join("bin/rustc"),
            &format!("if [ \"$1\" = -vV ]; then printf '{version}'; exit 0; fi\necho \"rustc bootstrap=${{RUSTC_BOOTSTRAP:-unset}} $*\""),
        );
        script(
            &dir.join("bin/cargo"),
            "if [ \"$1\" = -vV ]; then echo 'cargo 1.0'; exit 0; fi\n\
             echo \"cargo bootstrap=${RUSTC_BOOTSTRAP:-unset} toolchain=$RUSTUP_TOOLCHAIN backend=$__FORGE_BACKEND\"\n\
             exec \"$RUSTC_WRAPPER\" \"$RUSTC\" --crate-name demo --edition=2021 src/lib.rs --crate-type lib --emit=link -C metadata=0 --out-dir \"$PWD/target\"",
        );
        fs::create_dir_all(dir.join("lib")).unwrap();
        fs::write(dir.join("lib").join(format!("librustc_driver-{driver}.{DLL}")), "").unwrap();
    }

    // Install stable primary plugin, then nightly plugin alongside it.
    let out = f.forge(&["setup", "--backend", stable_plugin.to_str().unwrap(), "--backend", f.0.join(PLUGIN).to_str().unwrap()], &[]);
    assert_eq!(out.code, 0, "{}{}", out.stdout, out.stderr);
    let primary = f.home().join("backend").join(PLUGIN);
    let nightly_slot = f.home().join("backend").join(PINNED).join(PLUGIN);
    assert!(primary.is_file() && nightly_slot.is_file());

    // Default (no rust-toolchain.toml): selects primary stable `1.100.1` with scoped RUSTC_BOOTSTRAP=1.
    let out = f.forge(&["build", "--no-store"], &[]);
    assert_eq!(out.code, 0, "{}{}", out.stdout, out.stderr);
    assert!(warnings(&out).is_empty(), "{}", out.stderr);
    assert!(out.stdout.contains(&format!("cargo bootstrap=unset toolchain=1.100.1-{HOST} backend={}", primary.display())), "{}", out.stdout);
    assert!(out.stdout.contains("rustc bootstrap=1 --crate-name demo ") && out.stdout.contains(&format!("-Zcodegen-backend={}", primary.display())), "{}", out.stdout);

    // Explicit `+nightly-2026-11-13`: selects nightly plugin WITHOUT RUSTC_BOOTSTRAP=1.
    let out = f.forge(&[&format!("+{PINNED}"), "build", "--no-store"], &[]);
    assert_eq!(out.code, 0, "{}{}", out.stdout, out.stderr);
    assert!(warnings(&out).is_empty(), "{}", out.stderr);
    assert!(out.stdout.contains(&format!("cargo bootstrap=unset toolchain={PINNED}-{HOST} backend={}", nightly_slot.display())), "{}", out.stdout);
    assert!(out.stdout.contains("rustc bootstrap=unset --crate-name demo ") && out.stdout.contains(&format!("-Zcodegen-backend={}", nightly_slot.display())), "{}", out.stdout);

    // Project `rust-toolchain.toml` asking for `nightly-2026-11-13`: selects nightly plugin automatically without RUSTC_BOOTSTRAP.
    fs::write(f.0.join("project/rust-toolchain.toml"), format!("[toolchain]\nchannel = \"{PINNED}\"\n")).unwrap();
    let out = f.forge(&["build", "--no-store"], &[]);
    assert_eq!(out.code, 0, "{}{}", out.stdout, out.stderr);
    assert!(warnings(&out).is_empty(), "{}", out.stderr);
    assert!(out.stdout.contains(&format!("toolchain={PINNED}-{HOST} backend={}", nightly_slot.display())), "{}", out.stdout);
    assert!(out.stdout.contains("rustc bootstrap=unset --crate-name demo "), "{}", out.stdout);
    let doc = f.doctor(&[]);
    assert_eq!(doc.code, 0, "{}{}", doc.stdout, doc.stderr);
    assert!(line(&doc, "pass", "toolchain").contains(PINNED), "{}", doc.stdout);
    assert!(line(&doc, "pass", "plugin").contains("other installed: 1.100.1"), "{}", doc.stdout);

    // Back to no `rust-toolchain.toml` and remove nightly toolchain: implicit `forge setup` still succeeds for stable!
    fs::remove_file(f.0.join("project/rust-toolchain.toml")).unwrap();
    fs::remove_dir_all(f.toolchain_dir(PINNED)).unwrap();
    let out = f.forge(&["setup"], &[]);
    assert_eq!(out.code, 0, "{}{}", out.stdout, out.stderr);
    assert!(out.stdout.contains("toolchain  1.100.1\n") && out.stdout.contains("skipped"), "{}", out.stdout);
    let doc = f.doctor(&[]);
    assert_eq!(doc.code, 0, "{}{}", doc.stdout, doc.stderr);
    assert!(doc.stdout.ends_with("Forge works (0 warnings).\n"), "{}", doc.stdout);
}

/// Stable `1.100.1` with the default store enabled (not `--no-store`):
/// first build compiles with scoped `RUSTC_BOOTSTRAP=1` and ingests the unit
/// into the store; a second build after clearing outputs hits the store
/// without invoking `rustc` again and restores the exact artifact bytes.
#[test]
fn stable_toolchain_default_store_ingest_and_hit() {
    let f = Fixture::new("stable-store");
    fs::remove_dir_all(f.0.join("rustup/toolchains")).unwrap();
    let stable_driver = "1122334455667788";
    let stable_plugin = f.0.join("stable-plugin").join(PLUGIN);
    fs::create_dir_all(stable_plugin.parent().unwrap()).unwrap();
    fs::write(&stable_plugin, format!("\0@rpath/librustc_driver-{stable_driver}.{DLL}\0")).unwrap();

    let dir = f.toolchain_dir("1.100.1");
    let version = format!("rustc 1.100.1 (20ddd0171 2026-11-25)\\ncommit-hash: 20ddd0171\\nhost: {HOST}\\nrelease: 1.100.1\\n");
    let runs_log = f.0.join("rustc-runs.log");
    // Fake rustc that emits a real rlib + dep-info file into --out-dir so the
    // wrapper's store path can ingest and replay the unit. The front-end's
    // one-time probe of the parallel frontend is not a compilation.
    script(
        &dir.join("bin/rustc"),
        &format!(
            "if [ \"$1\" = -vV ]; then printf '{version}'; exit 0; fi\n\
             case \" $* \" in *' --crate-name=forge_threads_probe '*) exit 0 ;; esac\n\
             echo run >> '{}'\n\
             out_dir=''\n\
             prev=''\n\
             for a in \"$@\"; do\n\
               if [ \"$prev\" = --out-dir ]; then out_dir=\"$a\"; fi\n\
               prev=\"$a\"\n\
             done\n\
             printf 'compiled-with-forge-1.100.1' > \"$out_dir/libdemo.rlib\"\n\
             printf '%s/libdemo.rlib: src/lib.rs\\n' \"$out_dir\" > \"$out_dir/demo.d\"\n\
             echo \"rustc bootstrap=${{RUSTC_BOOTSTRAP:-unset}} $*\"",
            runs_log.display()
        ),
    );
    script(
        &dir.join("bin/cargo"),
        "if [ \"$1\" = -vV ]; then echo 'cargo 1.100.1'; exit 0; fi\n\
         mkdir -p \"$PWD/target/debug/deps\"\n\
         printf 'Signature: 8a477f597d28d172789f06886806bc55\\n' > \"$PWD/target/CACHEDIR.TAG\"\n\
         exec \"$RUSTC_WRAPPER\" \"$RUSTC\" --crate-name demo --edition=2021 src/lib.rs --crate-type lib --emit=dep-info,link -C metadata=0 --out-dir \"$PWD/target/debug/deps\"",
    );
    fs::create_dir_all(dir.join("lib")).unwrap();
    fs::write(dir.join("lib").join(format!("librustc_driver-{stable_driver}.{DLL}")), "").unwrap();

    let out = f.forge(&["setup", "--backend", stable_plugin.to_str().unwrap()], &[]);
    assert_eq!(out.code, 0, "{}{}", out.stdout, out.stderr);
    let installed = f.home().join("backend").join(PLUGIN);

    // First build (default store enabled): compiles with RUSTC_BOOTSTRAP=1 + Forge backend and stores the unit.
    let first = f.forge(&["build"], &[]);
    assert_eq!(first.code, 0, "{}{}", first.stdout, first.stderr);
    assert!(warnings(&first).is_empty(), "{}", first.stderr);
    assert!(
        first.stdout.contains("rustc bootstrap=1 --crate-name demo ")
            && first.stdout.contains(&format!("-Zcodegen-backend={}", installed.display())),
        "{}",
        first.stdout
    );
    assert!(first.stderr.contains("0 units from the store, 1 compiled (1 added to the store)"), "{}", first.stderr);
    assert_eq!(fs::read_to_string(&runs_log).unwrap().lines().count(), 1);
    let artifact = f.0.join("project/target/debug/deps/libdemo.rlib");
    assert_eq!(fs::read_to_string(&artifact).unwrap(), "compiled-with-forge-1.100.1");

    // Clear target outputs and build again: store hit skips spawning rustc and restores outputs.
    fs::remove_dir_all(f.0.join("project/target/debug/deps")).unwrap();
    let second = f.forge(&["build"], &[]);
    assert_eq!(second.code, 0, "{}{}", second.stdout, second.stderr);
    assert!(warnings(&second).is_empty(), "{}", second.stderr);
    assert_eq!(fs::read_to_string(&runs_log).unwrap().lines().count(), 1, "store hit must not spawn rustc again");
    assert!(second.stderr.contains("1 unit from the store") && second.stderr.contains("0 compiled (0 added to the store)"), "{}", second.stderr);
    assert_eq!(fs::read_to_string(&artifact).unwrap(), "compiled-with-forge-1.100.1");
}

/// An unmarked top-level plugin built for another rustc is never silently
/// overwritten by `forge setup --backend <other>`: the new plugin goes into
/// its per-toolchain subdirectory instead.
#[test]
fn setup_preserves_unmarked_top_plugin_for_another_rustc() {
    let f = Fixture::new("unmarked-top");
    let stable_driver = "1122334455667788";
    let stable_bytes = format!("\0@rpath/librustc_driver-{stable_driver}.{DLL}\0");
    let backend_dir = f.home().join("backend");
    fs::create_dir_all(&backend_dir).unwrap();
    fs::set_permissions(&backend_dir, fs::Permissions::from_mode(0o700)).unwrap();
    let top = backend_dir.join(PLUGIN);
    fs::write(&top, &stable_bytes).unwrap();
    // Explicitly NO `.rustc-version` marker beside `top`.
    assert!(!f.marker().exists());

    // Installing the nightly plugin must keep the unmarked stable plugin at `top`
    // and place the nightly plugin in `backend/nightly-2026-11-13/<PLUGIN>`.
    let out = f.setup();
    assert_eq!(out.code, 0, "{}{}", out.stdout, out.stderr);
    assert_eq!(fs::read_to_string(&top).unwrap(), stable_bytes);
    let nightly_slot = backend_dir.join(PINNED).join(PLUGIN);
    assert!(nightly_slot.is_file());
    assert!(nightly_slot.with_extension("rustc-version").is_file());
}

/// `RUSTC_BOOTSTRAP=-1` forces even a nightly rustc to reject `-Z` flags.
/// Both the front-end and `wrapper.rs` detect it and fall back cleanly to LLVM
/// without passing `-Zcodegen-backend` or `-Zthreads`.
#[test]
fn rustc_bootstrap_minus_one_falls_back_cleanly_to_llvm() {
    let f = Fixture::new("bootstrap-disabled");
    f.setup();
    // 1. Set in the caller's environment on nightly.
    let out = f.forge(&["build", "--no-store"], &[("RUSTC_BOOTSTRAP", "-1")]);
    assert_eq!(out.code, 0, "{}{}", out.stdout, out.stderr);
    assert!(warnings(&out).is_empty(), "{}", out.stderr);
    assert!(out.stderr.contains("RUSTC_BOOTSTRAP=-1 disables -Zcodegen-backend"), "{}", out.stderr);
    assert!(!out.stdout.contains("-Zcodegen-backend="), "{}", out.stdout);
    assert!(!out.stdout.contains("-Zthreads="), "{}", out.stdout);

    // 2. Injected only when Cargo spawns RUSTC_WRAPPER (e.g. `.cargo/config.toml` [env]):
    // wrapper.rs itself must detect RUSTC_BOOTSTRAP=-1 and strip `-Z` flags.
    let cargo = f.toolchain_dir(PINNED).join("bin/cargo");
    script(
        &cargo,
        "if [ \"$1\" = -vV ]; then echo 'cargo 1.102.0-nightly'; exit 0; fi\n\
         export RUSTC_BOOTSTRAP=-1\n\
         exec \"$RUSTC_WRAPPER\" \"$RUSTC\" --crate-name demo --edition=2021 src/lib.rs --crate-type lib --emit=link -C metadata=0 --out-dir \"$PWD/target\"",
    );
    let out = f.forge(&["build", "--no-store"], &[]);
    assert_eq!(out.code, 0, "{}{}", out.stdout, out.stderr);
    assert!(warnings(&out).is_empty(), "{}", out.stderr);
    assert!(!out.stdout.contains("-Zcodegen-backend="), "{}", out.stdout);
    assert!(!out.stdout.contains("-Zthreads="), "{}", out.stdout);
}

/// `lto = "off"` in a release profile skips Forge's per-crate merge of
/// codegen units and whole-program mode: a warning says so.
#[test]
fn lto_off_in_a_release_profile_warns() {
    let f = Fixture::new("lto-off");
    f.setup();
    let manifest = |profiles: &str| {
        fs::write(f.0.join("project/Cargo.toml"), format!("[package]\nname = \"demo\"\nversion = \"0.1.0\"\n{profiles}")).unwrap();
    };
    let lto_warnings = |args: &[&str], env: &[(&str, &str)]| {
        let out = f.forge(args, env);
        assert_eq!(out.code, 0, "{}{}", out.stdout, out.stderr);
        warnings(&out).iter().filter(|w| w.contains("lto = \"off\"")).map(|w| w.to_string()).collect::<Vec<_>>()
    };
    manifest("[profile.release]\nlto = \"off\"\n[profile.dist]\ninherits = \"release\"\n");
    let release = lto_warnings(&["build", "--release", "--no-store"], &[]);
    assert!(release.len() == 1 && release[0].starts_with("forge: warning: profile `release` sets lto = \"off\"") && release[0].contains("`lto = false`"), "{release:?}");
    // Through `inherits`, named after the profile built.
    let dist = lto_warnings(&["build", "--profile", "dist", "--no-store"], &[]);
    assert!(dist.len() == 1 && dist[0].starts_with("forge: warning: profile `dist` sets"), "{dist:?}");
    // The environment's setting is cargo's too.
    manifest("");
    assert_eq!(lto_warnings(&["build", "--release", "--no-store"], &[("CARGO_PROFILE_RELEASE_LTO", "off")]).len(), 1);
    // Not for `lto = false`, nor when FORGE_LTO says what the user wants, nor for a dev build.
    manifest("[profile.release]\nlto = false\n[profile.dev]\nlto = \"off\"\n");
    assert!(lto_warnings(&["build", "--release", "--no-store"], &[]).is_empty());
    assert!(lto_warnings(&["build", "--no-store"], &[]).is_empty());
    assert!(lto_warnings(&["build", "--release", "--no-store"], &[("CARGO_PROFILE_RELEASE_LTO", "off"), ("FORGE_LTO", "0")]).is_empty());
}

/// Explicit `FORGE_LTO=1`, `FORGE_LTO=auto`, and `FORGE_LTO=local` override a
/// profile's `lto = "off"` by passing `CARGO_PROFILE_<PROFILE>_LTO=false` to
/// Cargo under Forge, while `FORGE_LTO=0` and `--llvm` preserve `lto = "off"`.
#[test]
fn forge_lto_overrides_profile_lto_off_and_supports_local_mode() {
    let f = Fixture::new("lto-off-override");
    f.setup();
    let dir = f.toolchain_dir(PINNED);
    script(
        &dir.join("bin/cargo"),
        "if [ \"$1\" = -vV ]; then echo 'cargo 1.97.0-nightly'; exit 0; fi\n\
         echo \"lto=${FORGE_LTO:-unset} rel_lto=${CARGO_PROFILE_RELEASE_LTO:-unset} dist_lto=${CARGO_PROFILE_DIST_LTO:-unset} test_lto=${CARGO_PROFILE_TEST_LTO:-unset} bench_lto=${CARGO_PROFILE_BENCH_LTO:-unset}\"",
    );
    fs::write(
        f.0.join("project/Cargo.toml"),
        "[package]\nname = \"demo\"\nversion = \"0.1.0\"\n\
         [profile.release]\nlto = \"off\"\n\
         [profile.dist]\ninherits = \"release\"\n",
    )
    .unwrap();

    // Default (unset FORGE_LTO): warns and leaves CARGO_PROFILE_RELEASE_LTO unset.
    let def = f.forge(&["build", "--release", "--no-store"], &[]);
    assert_eq!(def.code, 0, "{}", def.stderr);
    assert!(warnings(&def).iter().any(|w| w.contains("FORGE_LTO=local")), "{}", def.stderr);
    assert!(def.stdout.contains("lto=unset rel_lto=unset"), "{}", def.stdout);

    // FORGE_LTO=0: silences warning and still preserves `lto = "off"`.
    let zero = f.forge(&["build", "--release", "--no-store"], &[("FORGE_LTO", "0")]);
    assert_eq!(zero.code, 0, "{}", zero.stderr);
    assert!(warnings(&zero).is_empty(), "{}", zero.stderr);
    assert!(zero.stdout.contains("lto=0 rel_lto=unset"), "{}", zero.stdout);

    // FORGE_LTO=1 and FORGE_LTO=auto override `lto = "off"` with `false` for Cargo.
    for mode in ["1", "auto"] {
        let out = f.forge(&["build", "--release", "--no-store"], &[("FORGE_LTO", mode)]);
        assert_eq!(out.code, 0, "{}", out.stderr);
        assert!(warnings(&out).is_empty(), "{}", out.stderr);
        assert!(
            out.stdout.contains(&format!("lto={mode} rel_lto=false")),
            "mode={mode} stdout={}",
            out.stdout
        );
    }

    // FORGE_LTO=local overrides `lto = "off"` on release, inherited custom
    // profiles, and test builds, while clearing FORGE_LTO for the plugin.
    let local_rel = f.forge(&["build", "--release", "--no-store"], &[("FORGE_LTO", "local")]);
    assert_eq!(local_rel.code, 0, "{}", local_rel.stderr);
    assert!(warnings(&local_rel).is_empty(), "{}", local_rel.stderr);
    assert!(local_rel.stdout.contains("lto=unset rel_lto=false"), "{}", local_rel.stdout);

    let local_dist = f.forge(&["build", "--profile", "dist", "--no-store"], &[("FORGE_LTO", "local")]);
    assert_eq!(local_dist.code, 0, "{}", local_dist.stderr);
    assert!(warnings(&local_dist).is_empty(), "{}", local_dist.stderr);
    assert!(local_dist.stdout.contains("lto=unset rel_lto=unset dist_lto=false"), "{}", local_dist.stdout);

    let local_test = f.forge(&["test", "--release", "--no-store"], &[("FORGE_LTO", "local")]);
    assert_eq!(local_test.code, 0, "{}", local_test.stderr);
    assert!(warnings(&local_test).is_empty(), "{}", local_test.stderr);
    assert!(
        local_test.stdout.contains("lto=unset rel_lto=false dist_lto=unset test_lto=false bench_lto=false"),
        "{}",
        local_test.stdout
    );

    // Under `--llvm`, Forge does not override `Cargo.toml`'s `lto = "off"` and
    // strips `FORGE_LTO=local` so LLVM store keys stay clean.
    let llvm = f.forge(&["build", "--llvm", "--release", "--no-store"], &[("FORGE_LTO", "local")]);
    assert_eq!(llvm.code, 0, "{}", llvm.stderr);
    assert!(llvm.stdout.contains("lto=unset rel_lto=unset"), "{}", llvm.stdout);
}

#[test]
fn directory_flag_uses_target_projects_toolchain_profile_and_config() {
    let f = Fixture::new("dir-flag");
    f.setup();
    let stable_driver = "1122334455667788";
    let stable_plugin = f.0.join("stable-plugin").join(PLUGIN);
    fs::create_dir_all(stable_plugin.parent().unwrap()).unwrap();
    fs::write(&stable_plugin, format!("\0@rpath/librustc_driver-{stable_driver}.{DLL}\0")).unwrap();
    let dir = f.toolchain_dir("1.100.1");
    let version = format!("rustc 1.100.1 (20ddd0171 2026-11-25)\\ncommit-hash: 20ddd0171\\nhost: {HOST}\\nrelease: 1.100.1\\n");
    script(&dir.join("bin/rustc"), &format!("if [ \"$1\" = -vV ]; then printf '{version}'; exit 0; fi\necho \"rustc $*\""));
    script(
        &dir.join("bin/cargo"),
        "if [ \"$1\" = -vV ]; then echo 'cargo 1.100.1'; exit 0; fi\n\
         echo \"toolchain=$RUSTUP_TOOLCHAIN lto=${FORGE_LTO:-unset} rel_lto=${CARGO_PROFILE_RELEASE_LTO:-unset} unwind=${__FORGE_UNWIND:-unset} rustdocflags=${CARGO_ENCODED_RUSTDOCFLAGS:-unset}\"",
    );
    fs::create_dir_all(dir.join("lib")).unwrap();
    fs::write(dir.join("lib").join(format!("librustc_driver-{stable_driver}.{DLL}")), "").unwrap();
    assert_eq!(f.forge(&["setup", "--backend", stable_plugin.to_str().unwrap()], &[]).code, 0);

    // Caller directory has nightly and no release profile overrides.
    fs::write(f.0.join("project/rust-toolchain.toml"), format!("[toolchain]\nchannel = \"{PINNED}\"\n")).unwrap();
    let target = f.0.join("other");
    fs::create_dir_all(target.join(".cargo")).unwrap();
    fs::write(target.join("rust-toolchain.toml"), "[toolchain]\nchannel = \"1.100.1\"\n").unwrap();
    fs::write(target.join("Cargo.toml"), "[package]\nname = \"other\"\nversion = \"0.1.0\"\n[profile.release]\npanic = \"abort\"\nlto = \"off\"\n").unwrap();
    fs::write(target.join(".cargo/config.toml"), "[build]\nrustdocflags = [\"--cfg\", \"docsrs\"]\n").unwrap();

    let build = f.forge(&["-Z", "unstable-options", "-C", "../other", "build", "--release", "--no-store"], &[]);
    assert_eq!(build.code, 0, "{}{}", build.stdout, build.stderr);
    assert!(build.stdout.contains(&format!("toolchain=1.100.1-{HOST}")), "{}", build.stdout);
    assert!(build.stdout.contains("lto=unset"), "{}", build.stdout);
    assert!(build.stdout.contains("rel_lto=unset"), "{}", build.stdout);
    assert!(build.stdout.contains("unwind=unset"), "{}", build.stdout);

    // `-C child/..` canonicalizes before checking ancestor workspaces.
    let nested = f.0.join("project/nested");
    fs::create_dir_all(nested.join(".cargo")).unwrap();
    fs::write(nested.join("Cargo.toml"), "[workspace]\n[profile.release]\nlto = true\n").unwrap();
    fs::write(f.0.join("project/Cargo.toml"), "[package]\nname = \"caller\"\nversion = \"0.1.0\"\n[profile.release]\nlto = \"off\"\n").unwrap();
    let back = f.forge(&["-Z", "unstable-options", "-C", "nested/..", "build", "--release", "--no-store"], &[]);
    assert_eq!(back.code, 0, "{}{}", back.stdout, back.stderr);
    assert!(!back.stdout.contains("FORGE_LTO=1"), "{}", back.stdout);

    let test = f.forge(&["-Z", "unstable-options", "-C", "../other", "test", "--release", "--no-store"], &[]);
    assert_eq!(test.code, 0, "{}{}", test.stdout, test.stderr);
    assert!(test.stdout.contains("rustdocflags=unset"), "{}", test.stdout);
    assert!(test.stderr.contains("rustdocflags are set in a cargo config"), "{}", test.stderr);
}

#[test]
fn forge_offline_blocks_self_update_without_invoking_network_tools() {
    let f = Fixture::new("offline-self-update");
    let canary = f.0.join("network-called");
    // Plant canary `curl` and `rustup` on PATH: neither may ever be spawned.
    script(&f.0.join("path/curl"), &format!("echo curl >> '{}'\nexit 99", canary.display()));
    script(&f.0.join("path/rustup"), &format!("echo rustup >> '{}'\nexit 99", canary.display()));

    for args in [
        &["self-update"][..],
        &["self-update", "--check"],
        &["self-update", "--nightly"],
        &["self-update", "--version", "v0.1.5"],
    ] {
        let out = f.forge(args, &[("FORGE_OFFLINE", "1")]);
        assert_eq!(out.code, 1, "args={args:?} stdout={} stderr={}", out.stdout, out.stderr);
        assert!(out.stderr.contains("FORGE_OFFLINE"), "args={args:?} stderr={}", out.stderr);
    }
    assert!(!canary.exists(), "FORGE_OFFLINE=1 must never invoke curl or rustup");

    // `--help` still succeeds offline.
    let help = f.forge(&["self-update", "--help"], &[("FORGE_OFFLINE", "1")]);
    assert_eq!(help.code, 0, "{}", help.stderr);
    assert!(help.stdout.contains("FORGE_OFFLINE"), "{}", help.stdout);
}

#[test]
fn offline_build_test_and_setup_work_without_rustup() {
    let f = Fixture::new("no-rustup");
    // Remove rustup entirely: only a pre-installed system toolchain exists.
    fs::remove_dir_all(f.0.join("rustup")).unwrap();

    let sys = f.0.join("sysroot");
    let stable_driver = "1122334455667788";
    let version = format!("rustc 1.100.1 (20ddd0171 2026-11-25)\\ncommit-hash: 20ddd0171\\nhost: {HOST}\\nrelease: 1.100.1\\n");
    script(
        &sys.join("bin/rustc"),
        &format!(
            "if [ \"$1\" = -vV ]; then printf '{version}'; exit 0; fi\n\
             if [ \"$1 $2\" = '--print sysroot' ]; then echo '{}'; exit 0; fi\n\
             echo \"rustc bootstrap=${{RUSTC_BOOTSTRAP:-unset}} $*\"",
            sys.display()
        ),
    );
    script(
        &sys.join("bin/cargo"),
        "if [ \"$1\" = -vV ]; then echo 'cargo 1.100.1'; exit 0; fi\n\
         echo \"cargo=$0 rustup_tc=${RUSTUP_TOOLCHAIN:-unset} net_offline=${CARGO_NET_OFFLINE:-unset} backend=$__FORGE_BACKEND\"\n\
         exec \"$RUSTC_WRAPPER\" \"$RUSTC\" --crate-name demo --edition=2021 src/lib.rs --crate-type lib --emit=link -C metadata=0 --out-dir \"$PWD/target\"",
    );
    fs::create_dir_all(sys.join("lib")).unwrap();
    fs::write(sys.join("lib").join(format!("librustc_driver-{stable_driver}.{DLL}")), "").unwrap();

    // Stage bundled dual plugins (matching 1.100.1 + non-matching nightly).
    let stable_plugin = f.0.join("release-plugins").join(PLUGIN);
    let nightly_plugin = f.0.join("release-plugins/nightly-2026-11-13").join(PLUGIN);
    fs::create_dir_all(nightly_plugin.parent().unwrap()).unwrap();
    fs::write(&stable_plugin, format!("\0@rpath/librustc_driver-{stable_driver}.{DLL}\0")).unwrap();
    fs::write(&nightly_plugin, format!("\0@rpath/librustc_driver-0011223344556677.{DLL}\0")).unwrap();

    // Fake PATH containing pre-installed rustc/cargo and NO rustup anywhere.
    let path_without_rustup = format!("{}:{}:/usr/bin:/bin", sys.join("bin").display(), f.0.join("path").display());
    let base_env = [("PATH", path_without_rustup.as_str()), ("FORGE_OFFLINE", "1")];

    // 1. Direct `FORGE_BACKEND` build works with zero setup and zero rustup.
    let direct = f.forge(
        &["build", "--no-store"],
        &[("PATH", &path_without_rustup), ("FORGE_OFFLINE", "1"), ("FORGE_BACKEND", stable_plugin.to_str().unwrap())],
    );
    assert_eq!(direct.code, 0, "{}{}", direct.stdout, direct.stderr);
    assert!(warnings(&direct).is_empty(), "{}", direct.stderr);
    assert!(direct.stdout.contains("rustup_tc=unset"), "{}", direct.stdout);
    assert!(direct.stdout.contains("net_offline=true"), "{}", direct.stdout);
    assert!(direct.stdout.contains(&format!("backend={}", stable_plugin.display())), "{}", direct.stdout);
    assert!(direct.stdout.contains("rustc bootstrap=1 --crate-name demo "), "{}", direct.stdout);

    // 2. Explicit `+1.100.1` resolves cleanly against pre-installed `rustc -vV` release version.
    let explicit = f.forge(
        &["+1.100.1", "test", "--no-store"],
        &[("PATH", &path_without_rustup), ("FORGE_OFFLINE", "1"), ("FORGE_BACKEND", stable_plugin.to_str().unwrap())],
    );
    assert_eq!(explicit.code, 0, "{}{}", explicit.stdout, explicit.stderr);
    assert!(warnings(&explicit).is_empty(), "{}", explicit.stderr);
    assert!(explicit.stdout.contains(&format!("backend={}", stable_plugin.display())), "{}", explicit.stdout);

    // 3. Unpacked release layout in `FORGE_HOME/backend/` + `forge setup` installs
    //    the matching plugin and skips the non-matching bundled nightly plugin.
    let home_backend = f.home().join("backend");
    fs::create_dir_all(home_backend.join("nightly-2026-11-13")).unwrap();
    fs::set_permissions(f.home(), fs::Permissions::from_mode(0o700)).unwrap();
    fs::set_permissions(&home_backend, fs::Permissions::from_mode(0o700)).unwrap();
    fs::set_permissions(home_backend.join("nightly-2026-11-13"), fs::Permissions::from_mode(0o700)).unwrap();
    fs::copy(&stable_plugin, home_backend.join(PLUGIN)).unwrap();
    fs::copy(&nightly_plugin, home_backend.join("nightly-2026-11-13").join(PLUGIN)).unwrap();
    let setup = f.forge(&["setup"], &base_env);
    assert_eq!(setup.code, 0, "{}{}", setup.stdout, setup.stderr);
    assert!(setup.stdout.contains("(not rustup's)"), "{}", setup.stdout);
    assert!(setup.stdout.contains("skipped: matching rustc not installed"), "{}", setup.stdout);

    // 4. `forge doctor` passes with no spurious `rustup update` warning.
    script(&f.0.join("path/ccache"), "exit 1");
    let doctor_path = format!("{}:{path_without_rustup}", f.home().join("bin").display());
    let doc = f.forge(&["doctor"], &[("PATH", &doctor_path), ("FORGE_OFFLINE", "1")]);
    assert_eq!(doc.code, 0, "{}{}", doc.stdout, doc.stderr);
    assert!(line(&doc, "pass", "toolchain").contains("PATH / environment"), "{}", doc.stdout);
    assert!(line(&doc, "pass", "plugin").contains("built for this rustc"), "{}", doc.stdout);

    // 5. `RUSTC` / `CARGO` env vars also resolve cleanly even when neither is on PATH.
    let empty_path = format!("{}:/usr/bin:/bin", f.0.join("path").display());
    let via_env = f.forge(
        &["build", "--no-store"],
        &[
            ("PATH", &empty_path),
            ("FORGE_OFFLINE", "1"),
            ("RUSTC", sys.join("bin/rustc").to_str().unwrap()),
            ("CARGO", sys.join("bin/cargo").to_str().unwrap()),
        ],
    );
    assert_eq!(via_env.code, 0, "{}{}", via_env.stdout, via_env.stderr);
    assert!(warnings(&via_env).is_empty(), "{}", via_env.stderr);
    assert!(via_env.stdout.contains(&format!("backend={}", f.home().join("backend").join(PLUGIN).display())), "{}", via_env.stdout);
}

/// Multi-stable installation (`1.100.1` + `1.99.1` + `nightly-2026-11-13`):
/// Forge keeps `1.100.1` as the default primary stable plugin and automatically
/// matches `1.99.1` via `rust-toolchain.toml`, `RUSTUP_TOOLCHAIN`, or `+1.99.1`
/// with scoped `RUSTC_BOOTSTRAP=1` and zero LLVM fallbacks.
#[test]
fn multi_stable_plugins_select_1_99_1_automatically() {
    let f = Fixture::new("multi-stable");
    let driver_100 = "1122334455667788";
    let driver_99 = "9988776655443322";
    let driver_nightly = "0011223344556677";

    let plugin_100 = f.0.join("plugin-100").join(PLUGIN);
    let plugin_99 = f.0.join("plugin-99").join(PLUGIN);
    for (p, drv) in [(&plugin_100, driver_100), (&plugin_99, driver_99)] {
        fs::create_dir_all(p.parent().unwrap()).unwrap();
        fs::write(p, format!("\0@rpath/librustc_driver-{drv}.{DLL}\0")).unwrap();
    }

    for (name, release, commit, driver) in [
        ("1.100.1", "1.100.1", "20ddd0171", driver_100),
        ("1.99.1", "1.99.1", "58cf8f9c3", driver_99),
        (PINNED, "1.102.0-nightly", "8eb778d04", driver_nightly),
    ] {
        let dir = f.toolchain_dir(name);
        let version = format!("rustc {release} ({commit})\\ncommit-hash: {commit}\\nhost: {HOST}\\nrelease: {release}\\n");
        script(
            &dir.join("bin/rustc"),
            &format!("if [ \"$1\" = -vV ]; then printf '{version}'; exit 0; fi\necho \"rustc bootstrap=${{RUSTC_BOOTSTRAP:-unset}} $*\""),
        );
        script(
            &dir.join("bin/cargo"),
            "if [ \"$1\" = -vV ]; then echo 'cargo 1.0'; exit 0; fi\n\
             echo \"cargo bootstrap=${RUSTC_BOOTSTRAP:-unset} toolchain=$RUSTUP_TOOLCHAIN backend=$__FORGE_BACKEND\"\n\
             exec \"$RUSTC_WRAPPER\" \"$RUSTC\" --crate-name demo --edition=2021 src/lib.rs --crate-type lib --emit=link -C metadata=0 --out-dir \"$PWD/target\"",
        );
        fs::create_dir_all(dir.join("lib")).unwrap();
        fs::write(dir.join("lib").join(format!("librustc_driver-{driver}.{DLL}")), "").unwrap();
    }

    let out = f.forge(
        &[
            "setup",
            "--backend",
            plugin_100.to_str().unwrap(),
            "--backend",
            plugin_99.to_str().unwrap(),
            "--backend",
            f.0.join(PLUGIN).to_str().unwrap(),
        ],
        &[],
    );
    assert_eq!(out.code, 0, "{}{}", out.stdout, out.stderr);
    let slot_100 = f.home().join("backend").join(PLUGIN);
    let slot_99 = f.home().join("backend/1.99.1").join(PLUGIN);
    let slot_nightly = f.home().join("backend").join(PINNED).join(PLUGIN);
    assert!(slot_100.is_file() && slot_99.is_file() && slot_nightly.is_file());

    // 1. Default build (no pin): uses primary stable 1.100.1.
    let def = f.forge(&["build", "--no-store"], &[]);
    assert_eq!(def.code, 0, "{}{}", def.stdout, def.stderr);
    assert!(warnings(&def).is_empty(), "{}", def.stderr);
    assert!(def.stdout.contains(&format!("toolchain=1.100.1-{HOST} backend={}", slot_100.display())), "{}", def.stdout);
    assert!(def.stdout.contains("rustc bootstrap=1 --crate-name demo "), "{}", def.stdout);

    // 2. Project `rust-toolchain.toml` pinned to `1.99.1`: selects `backend/1.99.1/<PLUGIN>`.
    fs::write(f.0.join("project/rust-toolchain.toml"), "[toolchain]\nchannel = \"1.99.1\"\n").unwrap();
    let pinned = f.forge(&["build", "--no-store"], &[]);
    assert_eq!(pinned.code, 0, "{}{}", pinned.stdout, pinned.stderr);
    assert!(warnings(&pinned).is_empty(), "{}", pinned.stderr);
    assert!(pinned.stdout.contains(&format!("cargo bootstrap=unset toolchain=1.99.1-{HOST} backend={}", slot_99.display())), "{}", pinned.stdout);
    assert!(
        pinned.stdout.contains("rustc bootstrap=1 --crate-name demo ")
            && pinned.stdout.contains(&format!("-Zcodegen-backend={}", slot_99.display())),
        "{}",
        pinned.stdout
    );
    let doc = f.doctor(&[]);
    assert_eq!(doc.code, 0, "{}{}", doc.stdout, doc.stderr);
    assert!(line(&doc, "pass", "toolchain").contains("1.99.1"), "{}", doc.stdout);
    assert!(line(&doc, "pass", "project").contains("1.99.1"), "{}", doc.stdout);
    let plugin_line = line(&doc, "pass", "plugin");
    assert!(plugin_line.contains("1.100.1") && plugin_line.contains(PINNED), "{plugin_line}");

    // 3. `RUSTUP_TOOLCHAIN=1.99.1` (without `rust-toolchain.toml`): selects `1.99.1` plugin.
    fs::remove_file(f.0.join("project/rust-toolchain.toml")).unwrap();
    let by_env = f.forge(&["build", "--no-store"], &[("RUSTUP_TOOLCHAIN", "1.99.1")]);
    assert_eq!(by_env.code, 0, "{}{}", by_env.stdout, by_env.stderr);
    assert!(warnings(&by_env).is_empty(), "{}", by_env.stderr);
    assert!(by_env.stdout.contains(&format!("toolchain=1.99.1-{HOST} backend={}", slot_99.display())), "{}", by_env.stdout);
    assert!(by_env.stdout.contains("rustc bootstrap=1 --crate-name demo "), "{}", by_env.stdout);

    // 4. Explicit `+1.99.1`: selects `1.99.1` plugin.
    let by_arg = f.forge(&["+1.99.1", "build", "--no-store"], &[]);
    assert_eq!(by_arg.code, 0, "{}{}", by_arg.stdout, by_arg.stderr);
    assert!(warnings(&by_arg).is_empty(), "{}", by_arg.stderr);
    assert!(by_arg.stdout.contains(&format!("toolchain=1.99.1-{HOST} backend={}", slot_99.display())), "{}", by_arg.stdout);
}

/// Offline / no-rustup environment with `rustc 1.99.1` on `PATH` and all three
/// bundled plugins (`1.100.1`, `1.99.1`, `nightly`) in `FORGE_HOME/backend/`:
/// `forge build`, `forge setup`, and `forge doctor` match `backend/1.99.1/<PLUGIN>`
/// with zero LLVM fallbacks and zero network calls.
#[test]
fn offline_no_rustup_selects_bundled_1_99_1_plugin_from_path() {
    let f = Fixture::new("no-rustup-199");
    fs::remove_dir_all(f.0.join("rustup")).unwrap();

    let sys = f.0.join("sysroot-199");
    let driver_99 = "9988776655443322";
    let version = format!("rustc 1.99.1 (58cf8f9c3 2026-10-13)\\ncommit-hash: 58cf8f9c3\\nhost: {HOST}\\nrelease: 1.99.1\\n");
    script(
        &sys.join("bin/rustc"),
        &format!(
            "if [ \"$1\" = -vV ]; then printf '{version}'; exit 0; fi\n\
             if [ \"$1 $2\" = '--print sysroot' ]; then echo '{}'; exit 0; fi\n\
             echo \"rustc bootstrap=${{RUSTC_BOOTSTRAP:-unset}} $*\"",
            sys.display()
        ),
    );
    script(
        &sys.join("bin/cargo"),
        "if [ \"$1\" = -vV ]; then echo 'cargo 1.99.1'; exit 0; fi\n\
         echo \"cargo=$0 rustup_tc=${RUSTUP_TOOLCHAIN:-unset} net_offline=${CARGO_NET_OFFLINE:-unset} backend=$__FORGE_BACKEND\"\n\
         exec \"$RUSTC_WRAPPER\" \"$RUSTC\" --crate-name demo --edition=2021 src/lib.rs --crate-type lib --emit=link -C metadata=0 --out-dir \"$PWD/target\"",
    );
    fs::create_dir_all(sys.join("lib")).unwrap();
    fs::write(sys.join("lib").join(format!("librustc_driver-{driver_99}.{DLL}")), "").unwrap();

    // Unpacked 3-plugin release layout in FORGE_HOME/backend/.
    let home_backend = f.home().join("backend");
    for sub in ["1.99.1", PINNED] {
        fs::create_dir_all(home_backend.join(sub)).unwrap();
    }
    fs::set_permissions(f.home(), fs::Permissions::from_mode(0o700)).unwrap();
    fs::set_permissions(&home_backend, fs::Permissions::from_mode(0o700)).unwrap();
    fs::set_permissions(home_backend.join("1.99.1"), fs::Permissions::from_mode(0o700)).unwrap();
    fs::set_permissions(home_backend.join(PINNED), fs::Permissions::from_mode(0o700)).unwrap();
    fs::write(home_backend.join(PLUGIN), format!("\0@rpath/librustc_driver-1122334455667788.{DLL}\0")).unwrap();
    let slot_99 = home_backend.join("1.99.1").join(PLUGIN);
    fs::write(&slot_99, format!("\0@rpath/librustc_driver-{driver_99}.{DLL}\0")).unwrap();
    fs::write(home_backend.join(PINNED).join(PLUGIN), format!("\0@rpath/librustc_driver-0011223344556677.{DLL}\0")).unwrap();

    fs::write(f.0.join("project/rust-toolchain.toml"), "[toolchain]\nchannel = \"1.99.1\"\n").unwrap();
    let path_without_rustup = format!("{}:{}:/usr/bin:/bin", sys.join("bin").display(), f.0.join("path").display());
    let base_env = [("PATH", path_without_rustup.as_str()), ("FORGE_OFFLINE", "1")];

    // 1. Direct build before `forge setup` matches `backend/1.99.1/<PLUGIN>` automatically.
    let build = f.forge(&["build", "--no-store"], &base_env);
    assert_eq!(build.code, 0, "{}{}", build.stdout, build.stderr);
    assert!(warnings(&build).is_empty(), "{}", build.stderr);
    assert!(build.stdout.contains("net_offline=true"), "{}", build.stdout);
    assert!(build.stdout.contains(&format!("backend={}", slot_99.display())), "{}", build.stdout);
    assert!(build.stdout.contains("rustc bootstrap=1 --crate-name demo "), "{}", build.stdout);

    // 2. `forge setup` writes marker for 1.99.1 and skips the two non-matching plugins.
    let setup = f.forge(&["setup"], &base_env);
    assert_eq!(setup.code, 0, "{}{}", setup.stdout, setup.stderr);
    assert!(slot_99.with_extension("rustc-version").is_file());
    assert!(setup.stdout.contains("skipped: matching rustc not installed"), "{}", setup.stdout);

    // 3. `forge doctor` passes with 0 warnings.
    script(&f.0.join("path/ccache"), "exit 1");
    let doctor_path = format!("{}:{path_without_rustup}", f.home().join("bin").display());
    let doc = f.forge(&["doctor"], &[("PATH", &doctor_path), ("FORGE_OFFLINE", "1")]);
    assert_eq!(doc.code, 0, "{}{}", doc.stdout, doc.stderr);
    assert!(line(&doc, "pass", "toolchain").contains("PATH / environment"), "{}", doc.stdout);
    assert!(line(&doc, "pass", "project").contains("1.99.1"), "{}", doc.stdout);
    assert!(line(&doc, "pass", "plugin").contains("built for this rustc"), "{}", doc.stdout);
}

/// A plugin and toolchain for another machine left behind (an x64 rustup on
/// Apple silicon before moving to Arm64): this machine's plugin is used,
/// doctor says what to remove, and `forge setup` replaces it.
#[test]
fn a_plugin_for_another_machine_does_not_pin_its_toolchain() {
    let f = Fixture::new("foreign");
    let other = if HOST == "x86_64-apple-darwin" { "aarch64-apple-darwin" } else { "x86_64-apple-darwin" };
    let foreign_name = format!("{PINNED}-{other}");
    f.toolchain_for(other, &f.0.join("rustup/toolchains").join(&foreign_name), "8eb778d04", "ffeeddccbbaa9988");
    // This machine's plugin in a per-toolchain slot, the other's on top.
    f.setup();
    let backend = f.home().join("backend");
    let (top, slot) = (backend.join(PLUGIN), backend.join(PINNED).join(PLUGIN));
    fs::create_dir_all(slot.parent().unwrap()).unwrap();
    fs::rename(&top, &slot).unwrap();
    fs::rename(f.marker(), slot.with_extension("rustc-version")).unwrap();
    fs::write(&top, format!("\0@rpath/librustc_driver-ffeeddccbbaa9988.{DLL}\0")).unwrap();
    let version = format!("rustc 1.102.0-nightly (8eb778d04)\ncommit-hash: 8eb778d04\nhost: {other}\nrelease: 1.102.0-nightly\n");
    fs::write(f.marker(), format!("{version}toolchain: {foreign_name}\n")).unwrap();

    let out = f.doctor(&[]);
    assert_eq!(out.code, 0, "{}", out.stdout);
    assert!(line(&out, "pass", "toolchain").contains(&format!("{PINNED} (pinned by `forge setup`)")), "{}", out.stdout);
    let plugin = line(&out, "warn", "plugin");
    assert!(plugin.contains(&slot.display().to_string()) && plugin.contains("is for another machine"), "{}", out.stdout);
    assert!(out.stdout.contains(&format!("rm {} ", top.display())), "{}", out.stdout);
    let out = f.forge(&["build", "--no-store"], &[]);
    assert_eq!(out.code, 0, "{}{}", out.stdout, out.stderr);
    assert!(warnings(&out).is_empty(), "{}", out.stderr);
    assert!(out.stdout.contains(&format!("backend={}", slot.display())), "{}", out.stdout);

    // `forge setup` puts this machine's plugin where the other's was.
    f.setup();
    assert!(fs::read_to_string(f.marker()).unwrap().contains(&format!("host: {HOST}\n")));
    assert_eq!(f.doctor(&[]).code, 0);
}

/// A foreign-host plugin sitting next to the `forge` binary (not inside
/// `backend/<slot>/`) must never cause `forge doctor` to suggest `rm -r` on
/// the binary's directory.
#[test]
fn foreign_plugin_next_to_forge_suggests_file_removal_not_rm_r() {
    let f = Fixture::new("foreign-sibling");
    let other = if HOST == "x86_64-apple-darwin" { "aarch64-apple-darwin" } else { "x86_64-apple-darwin" };
    let foreign_name = format!("{PINNED}-{other}");
    f.setup();

    let bin_dir = f.exe().parent().unwrap().to_path_buf();
    let sibling = bin_dir.join(PLUGIN);
    let sibling_marker = sibling.with_extension("rustc-version");
    fs::write(&sibling, format!("\0@rpath/librustc_driver-ffeeddccbbaa9988.{DLL}\0")).unwrap();
    let version = format!("rustc 1.102.0-nightly (8eb778d04)\ncommit-hash: 8eb778d04\nhost: {other}\nrelease: 1.102.0-nightly\n");
    fs::write(&sibling_marker, format!("{version}toolchain: {foreign_name}\n")).unwrap();

    let out = f.doctor(&[]);
    assert_eq!(out.code, 0, "{}", out.stdout);
    let plugin = line(&out, "warn", "plugin");
    assert!(plugin.contains(&sibling.display().to_string()) && plugin.contains("is for another machine"), "{}", out.stdout);
    assert!(!out.stdout.contains("rm -r"), "must not suggest rm -r on exe dir:\n{}", out.stdout);
    assert!(out.stdout.contains(&format!("rm {} {}", sibling.display(), sibling_marker.display())), "{}", out.stdout);

    // If the active plugin loses its marker, `forge doctor` still warns about
    // the missing marker rather than hiding it behind the unrelated foreign plugin.
    fs::remove_file(f.marker()).unwrap();
    let unmarked = f.doctor(&[]);
    assert_eq!(unmarked.code, 0, "{}", unmarked.stdout);
    assert!(line(&unmarked, "warn", "plugin").contains("has no marker"), "{}", unmarked.stdout);
    assert!(unmarked.stdout.contains("forge setup"), "{}", unmarked.stdout);

    // A foreign plugin in a per-toolchain slot inside `backend/` may suggest `rm -r <slot>`.
    f.setup();
    fs::remove_file(&sibling).unwrap();
    fs::remove_file(&sibling_marker).unwrap();
    let slot_dir = f.home().join("backend").join(&foreign_name);
    let slot_plugin = slot_dir.join(PLUGIN);
    fs::create_dir_all(&slot_dir).unwrap();
    fs::write(&slot_plugin, format!("\0@rpath/librustc_driver-ffeeddccbbaa9988.{DLL}\0")).unwrap();
    fs::write(slot_plugin.with_extension("rustc-version"), format!("{version}toolchain: {foreign_name}\n")).unwrap();

    let slot_out = f.doctor(&[]);
    assert_eq!(slot_out.code, 0, "{}", slot_out.stdout);
    assert!(line(&slot_out, "warn", "plugin").contains("is for another machine"), "{}", slot_out.stdout);
    assert!(slot_out.stdout.contains(&format!("rm -r {}", slot_dir.display())), "{}", slot_out.stdout);
}

/// `forge setup` as a user runs it, without `FORGE_HOME`: `~/.forge` is in
/// `home`, and the plugin next to `forge` comes before the installed ones.
fn setup_without_forge_home(f: &Fixture, home: &Path) -> String {
    let mut cmd = Command::new(f.exe());
    for (name, _) in std::env::vars_os() {
        if ["FORGE_", "__FORGE_", "CARGO", "RUSTUP", "RUSTC"].iter().any(|p| name.to_string_lossy().starts_with(p)) {
            cmd.env_remove(&name);
        }
    }
    let out = cmd
        .arg("setup")
        .current_dir(f.0.join("project"))
        .env("HOME", home)
        .env("RUSTUP_HOME", f.0.join("rustup"))
        .env("CARGO_HOME", f.0.join("cargo-home"))
        .env("PATH", format!("{}:/usr/bin:/bin", f.0.join("path").display()))
        .env("__FORGE_ROSETTA", "0")
        .output()
        .unwrap();
    let stdout = String::from_utf8_lossy(&out.stdout).into_owned();
    assert!(out.status.success(), "{stdout}{}", String::from_utf8_lossy(&out.stderr));
    stdout
}

/// How many `backend` lines of `forge setup` name `plugin`.
fn listed(stdout: &str, plugin: &Path) -> usize {
    let canonical = plugin.canonicalize().unwrap();
    stdout.lines().filter(|l| l.strip_prefix("backend    ").is_some_and(|p| Path::new(p.split(" (").next().unwrap()) == canonical)).count()
}

/// A plugin as `forge setup` would see it: linked against `driver`.
fn stand_in(driver: &str, extra: &str) -> String {
    format!("\0@rpath/librustc_driver-{driver}.{DLL}\0{extra}")
}

fn marker_text(host: &str, toolchain: &str) -> String {
    format!("rustc 1.102.0-nightly (8eb778d04)\ncommit-hash: 8eb778d04\nhost: {host}\nrelease: 1.102.0-nightly\ntoolchain: {toolchain}\n")
}

fn other_host() -> &'static str {
    if HOST == "x86_64-apple-darwin" { "aarch64-apple-darwin" } else { "x86_64-apple-darwin" }
}

/// `forge setup` with a new plugin next to `forge`, and in `~/.forge` a
/// plugin for another machine on top plus an older one of this machine in a
/// per-toolchain slot (#745): each slot is listed once, and the top one ends
/// with the new plugin and this machine's marker.
#[test]
fn setup_lists_each_slot_once_with_the_marker_of_its_plugin() {
    let f = Fixture::new("slots");
    let foreign_name = format!("{PINNED}-{}", other_host());
    f.toolchain_for(other_host(), &f.0.join("rustup/toolchains").join(&foreign_name), "8eb778d04", "ffeeddccbbaa9988");
    let home = f.0.join("user");
    let backend = home.join(".forge/backend");
    let (top, slot) = (backend.join(PLUGIN), backend.join(PINNED).join(PLUGIN));
    fs::create_dir_all(slot.parent().unwrap()).unwrap();
    fs::write(&slot, stand_in("0011223344556677", "")).unwrap();
    fs::write(slot.with_extension("rustc-version"), marker_text(HOST, PINNED)).unwrap();
    fs::write(&top, stand_in("ffeeddccbbaa9988", "")).unwrap();
    fs::write(top.with_extension("rustc-version"), marker_text(other_host(), &foreign_name)).unwrap();
    let fresh = stand_in("0011223344556677", "new");
    fs::write(f.exe().with_file_name(PLUGIN), &fresh).unwrap();

    let stdout = setup_without_forge_home(&f, &home);
    assert_eq!((listed(&stdout, &top), listed(&stdout, &slot)), (1, 1), "{stdout}");
    assert!(!stdout.contains("another machine"), "{stdout}");
    assert_eq!(fs::read_to_string(&top).unwrap(), fresh);
    assert!(fs::read_to_string(top.with_extension("rustc-version")).unwrap().contains(&format!("host: {HOST}\n")));
}

/// Two new plugins for the same slot: the plugin next to `forge` and one
/// bundled in `../backend`. The first found keeps the slot, and the other is
/// listed as skipped rather than silently copied over it.
#[test]
fn setup_keeps_the_first_of_two_new_plugins_for_a_slot() {
    let f = Fixture::new("two-new");
    let home = f.0.join("user");
    let fresh = stand_in("0011223344556677", "next to forge");
    fs::write(f.exe().with_file_name(PLUGIN), &fresh).unwrap();
    let bundled = f.0.join("backend").join(PLUGIN);
    fs::create_dir_all(bundled.parent().unwrap()).unwrap();
    fs::write(&bundled, stand_in("0011223344556677", "bundled")).unwrap();

    let stdout = setup_without_forge_home(&f, &home);
    let top = home.join(".forge/backend").join(PLUGIN);
    assert_eq!(fs::read_to_string(&top).unwrap(), fresh);
    assert_eq!(listed(&stdout, &top), 1, "{stdout}");
    assert!(stdout.contains(&format!("backend    {} (skipped: ", bundled.canonicalize().unwrap().display())), "{stdout}");
}

/// With `FORGE_HOME`, installed plugins come before the one next to `forge`:
/// the new plugin still takes the slot, which is listed once.
#[test]
fn setup_with_forge_home_lists_a_replaced_slot_once() {
    let f = Fixture::new("forge-home-order");
    f.setup();
    let top = f.home().join("backend").join(PLUGIN);
    let fresh = stand_in("0011223344556677", "new");
    fs::write(f.exe().with_file_name(PLUGIN), &fresh).unwrap();
    let out = f.forge(&["setup"], &[]);
    assert_eq!(out.code, 0, "{}{}", out.stdout, out.stderr);
    assert_eq!(listed(&out.stdout, &top), 1, "{}", out.stdout);
    assert_eq!(fs::read_to_string(&top).unwrap(), fresh);
    assert!(fs::read_to_string(f.marker()).unwrap().contains(&format!("host: {HOST}\n")));
}

/// Nothing to install: each reason is given, a plugin for another machine
/// as well as one whose rustc is not installed.
#[test]
fn setup_with_nothing_to_install_says_why() {
    let f = Fixture::new("nothing");
    let backend = f.home().join("backend");
    let (top, slot) = (backend.join(PLUGIN), backend.join("gone").join(PLUGIN));
    fs::create_dir_all(slot.parent().unwrap()).unwrap();
    fs::write(&top, stand_in("ffeeddccbbaa9988", "")).unwrap();
    fs::write(top.with_extension("rustc-version"), marker_text(other_host(), &format!("{PINNED}-{}", other_host()))).unwrap();
    fs::write(&slot, stand_in("9999999999999999", "")).unwrap();
    let out = f.forge(&["setup"], &[]);
    assert_eq!(out.code, 1, "{}{}", out.stdout, out.stderr);
    assert!(out.stderr.contains("was built for another machine") && out.stderr.contains("rustc that is not installed"), "{}", out.stderr);
    // Alone, the plugin for another machine is the reason.
    fs::remove_dir_all(slot.parent().unwrap()).unwrap();
    let out = f.forge(&["setup"], &[]);
    assert_eq!(out.code, 1, "{}{}", out.stdout, out.stderr);
    assert!(out.stderr.contains(&format!("{} was built for another machine", top.display())), "{}", out.stderr);
    assert!(!out.stderr.contains("not installed") && !out.stderr.contains("no Rust toolchain"), "{}", out.stderr);
}

/// `--no-llvm-fallback` / `FORGE_NO_LLVM_FALLBACK=1`: a build LLVM would get
/// fails before cargo runs.
#[test]
fn no_llvm_fallback_fails_a_build_llvm_would_get() {
    let f = Fixture::new("strict-build");
    f.setup();
    let nightly = ("RUSTUP_TOOLCHAIN", "nightly");
    let refused = |out: &Out| {
        assert!(out.code == 101 && !out.stdout.contains("cargo="), "{}{}", out.stdout, out.stderr);
        assert!(warnings(out).is_empty(), "{}", out.stderr);
    };
    // A plugin built for another rustc, by flag or by variable, even with --quiet.
    for (args, env) in [
        (&["build", "--no-store", "--no-llvm-fallback"][..], &[nightly][..]),
        (&["-q", "test", "--no-store"][..], &[nightly, ("FORGE_NO_LLVM_FALLBACK", "1")][..]),
        (&["build", "--no-store", "--no-llvm-fallback"][..], &[("FORGE_BACKEND", "/nowhere")][..]),
    ] {
        let out = f.forge(args, env);
        refused(&out);
        assert!(
            out.stderr.starts_with("forge: error: this build would compile everything with LLVM (")
                && out.stderr.contains("), and --no-llvm-fallback forbids that"),
            "{}",
            out.stderr
        );
    }
    let out = f.forge(&["build", "--no-store", "--llvm", "--no-llvm-fallback"], &[]);
    refused(&out);
    assert_eq!(out.stderr.trim(), "forge: error: --llvm and --no-llvm-fallback contradict each other");
    // No code to generate: nothing is refused.
    assert_eq!(f.forge(&["check", "--no-store", "--no-llvm-fallback"], &[nightly]).code, 0);
    let check = f.forge(&["check", "--no-store", "--no-llvm-fallback"], &[("RUSTC_BOOTSTRAP", "-1")]);
    assert!(check.code == 0 && !check.stderr.contains("error"), "{}{}", check.stdout, check.stderr);
    // `0` is off: the usual warning and an LLVM build.
    broken(&f.forge(&["build", "--no-store"], &[nightly, ("FORGE_NO_LLVM_FALLBACK", "0")]), "built for");
    // The flag is Forge's, not cargo's, and a working installation builds.
    let out = f.forge(&["build", "--no-store", "--no-llvm-fallback"], &[]);
    assert!(out.code == 0 && warnings(&out).is_empty() && out.stdout.contains("-Zcodegen-backend="), "{}{}", out.stdout, out.stderr);
    assert!(!out.stdout.contains("--no-llvm-fallback"), "{}", out.stdout);
}

/// Units of a build that LLVM compiles (wasm32 that unwinds, doc tests with
/// `rustdocflags` in a cargo config) or another backend (doc tests whose
/// rustdocflags select it): refused before cargo runs, and only when they
/// are part of the build.
#[test]
fn no_llvm_fallback_refuses_units_llvm_would_compile() {
    let f = Fixture::new("strict-units");
    f.setup();
    let run = |args: &[&str], env: &[(&str, &str)]| {
        let mut args = args.to_vec();
        args.extend(["--no-store", "--no-llvm-fallback"]);
        f.forge(&args, env)
    };
    let refused = |out: &Out, why: &str| {
        assert!(out.code == 101 && !out.stdout.contains("cargo="), "{}{}", out.stdout, out.stderr);
        assert_eq!(out.stderr.trim(), format!("forge: error: {why}, and --no-llvm-fallback forbids that (drop the option to allow LLVM)"));
    };
    let built = |out: &Out| assert!(out.code == 0 && out.stdout.contains("cargo=") && !out.stderr.contains("error"), "{}{}", out.stdout, out.stderr);

    // wasm32 defaults to panic = "abort" in rustc; only an explicit
    // `-C panic=unwind` without exception handling falls back to LLVM.
    let wasm = ["build", "--target", "wasm32-unknown-unknown"];
    built(&run(&wasm, &[]));
    built(&run(&["test", "--no-run", "--target", "wasm32-unknown-unknown"], &[]));
    built(&run(&wasm, &[("CARGO_PROFILE_DEV_PANIC", "unwind")]));
    built(&run(&wasm, &[("CARGO_PROFILE_DEV_PANIC", "abort")]));
    built(&run(&wasm, &[("RUSTFLAGS", "-Ctarget-feature=-exception-handling")]));
    built(&run(&wasm, &[("RUSTFLAGS", "-Cpanic=unwind -Cpanic=abort")]));
    refused(&run(&wasm, &[("RUSTFLAGS", "-Cpanic=unwind")]), "wasm32 units with -Cpanic=unwind without -Ctarget-feature=+exception-handling use LLVM");
    refused(
        &run(&wasm, &[("RUSTFLAGS", "-Cpanic=unwind -Ctarget-feature=-exception-handling")]),
        "wasm32 units with -Cpanic=unwind without -Ctarget-feature=+exception-handling use LLVM",
    );
    // With exception handling they are Forge's when they unwind too.
    built(&run(&wasm, &[("RUSTFLAGS", "-Cpanic=unwind -Ctarget-feature=+exception-handling")]));
    built(&run(&wasm, &[("RUSTFLAGS", "-Cpanic=unwind -Ctarget-cpu=bleeding-edge")]));

    // Doc tests whose rustdocflags select another backend; Forge's own is Forge.
    let cranelift = ("RUSTDOCFLAGS", "-Zcodegen-backend=cranelift");
    refused(&run(&["test"], &[cranelift]), "rustdocflags select another codegen backend (-Zcodegen-backend): doc tests are compiled with it");
    built(&run(&["test", "--no-run"], &[cranelift]));
    let forge_backend = format!("-Zcodegen-backend={}", f.home().join("backend").join(PLUGIN).display());
    built(&run(&["test"], &[("RUSTDOCFLAGS", &forge_backend)]));
    // Without the option: the user's choice, without a note.
    let out = f.forge(&["test", "--no-store"], &[cranelift]);
    assert!(out.code == 0 && out.stderr.is_empty(), "{}{}", out.stdout, out.stderr);

    // Doc tests with rustdocflags from a cargo config are LLVM's.
    fs::create_dir_all(f.0.join("project/.cargo")).unwrap();
    fs::write(f.0.join("project/.cargo/config.toml"), "[build]\nrustdocflags = [\"--cfg\", \"docsrs\"]\n").unwrap();
    let doc = "rustdocflags are set in a cargo config: doc tests are compiled with LLVM";
    for args in [&["test"][..], &["test", "--doc"], &["test", "--lib", "--doc"]] {
        refused(&run(args, &[]), doc);
    }
    // No doc tests run: nothing to refuse (`forge test --fast` builds with `--no-run`).
    for args in [&["test", "--no-run"][..], &["test", "--lib"], &["test", "--tests"], &["test", "--bin", "demo"], &["bench"]] {
        built(&run(args, &[]));
    }
    // (The runner reads what cargo prints.)
    let fast = run(&["test", "--fast"], &[]);
    assert!(fast.code == 0 && !fast.stderr.contains("error"), "{}{}", fast.stdout, fast.stderr);
    // Without the option: a note, and the build goes on.
    let out = f.forge(&["test", "--no-store"], &[]);
    assert!(out.code == 0 && out.stderr.contains(&format!("forge: {doc}")), "{}{}", out.stdout, out.stderr);
}

/// A crate the backend cannot compile: normally given to LLVM and
/// remembered; with `--no-llvm-fallback`, the build fails, nothing is
/// remembered, and what an earlier build gave to LLVM is Forge's again.
#[test]
fn no_llvm_fallback_fails_on_a_crate_the_backend_cannot_compile() {
    let f = Fixture::new("strict-crate");
    f.setup();
    let version = "rustc 1.102.0-nightly (8eb778d04)\\ncommit-hash: 8eb778d04\\nhost: {HOST}\\nrelease: 1.102.0-nightly\\n".replace("{HOST}", HOST);
    // rustc with the plugin fails the way the plugin says it cannot compile something.
    script(
        &f.toolchain_dir(PINNED).join("bin/rustc"),
        &format!(
            r#"if [ "$1" = -vV ]; then printf '{version}'; exit 0; fi
case "$*" in *-Zcodegen-backend=*) echo '{{"$message_type":"diagnostic","message":"forge failed to compile demo.cgu.0: unsupported construct"}}' >&2; exit 1;; esac
echo "rustc $*""#
        ),
    );
    let markers = || fs::read_dir(f.home().join("store/v2/llvm-only")).map_or(0, |d| d.count());
    let cargo_runs = |out: &Out| out.stdout.matches("cargo=").count();
    let error = "forge: error: the Forge backend cannot compile `demo` yet (forge failed to compile demo.cgu.0: unsupported construct): \
                 LLVM would compile it, and --no-llvm-fallback forbids that";
    let strict = |f: &Fixture| {
        let out = f.forge(&["build", "--no-store", "--no-llvm-fallback"], &[]);
        assert!(out.code != 0 && cargo_runs(&out) == 1 && warnings(&out).is_empty(), "{}{}", out.stdout, out.stderr);
        assert_eq!(out.stderr.matches(error).count(), 1, "{}", out.stderr);
    };
    strict(&f);
    assert_eq!(markers(), 0);
    // Without the option: one fallback, remembered.
    let out = f.forge(&["build", "--no-store"], &[]);
    assert!(out.code == 0 && cargo_runs(&out) == 2, "{}{}", out.stdout, out.stderr);
    assert!(warnings(&out).iter().any(|w| w.ends_with("using LLVM for that crate and continuing the build")), "{}", out.stderr);
    assert_eq!(markers(), 1);
    // With it again: Forge tries the crate again instead of LLVM.
    strict(&f);
    assert_eq!(markers(), 1);
}

/// Every path below `dir`, sorted.
fn tree(dir: &Path) -> Vec<PathBuf> {
    let mut paths = Vec::new();
    let mut dirs = vec![dir.to_path_buf()];
    while let Some(dir) = dirs.pop() {
        for path in fs::read_dir(&dir).unwrap().map(|e| e.unwrap().path()) {
            if path.is_dir() {
                dirs.push(path.clone());
            }
            paths.push(path);
        }
    }
    paths.sort();
    paths
}

/// A seeded profile directory (`forge worktree seed`) of a cold target.
fn seed(f: &Fixture, profile_dir: &str) -> PathBuf {
    let marker = f.0.join("project/target").join(profile_dir).join(".forge-seeded");
    fs::create_dir_all(marker.parent().unwrap()).unwrap();
    fs::write(&marker, "").unwrap();
    marker
}

/// A build `--no-llvm-fallback` refuses before cargo runs, with the store,
/// leaves the target directory as it was: a profile directory `forge
/// worktree seed` prepared keeps its `.forge-seeded` marker (the first
/// build that succeeds clears it), and nothing is staged in it
/// (`.forge-pending` incremental pointers, fingerprints).
#[test]
fn no_llvm_fallback_refuses_before_the_target_directory_changes() {
    let f = Fixture::new("strict-seeded");
    f.setup();
    let (host, wasm) = (seed(&f, "debug"), seed(&f, "wasm32-unknown-unknown/debug"));
    let target = f.0.join("project/target");
    let before = tree(&target);
    let wasm_build = ["build", "--target", "wasm32-unknown-unknown", "--no-llvm-fallback"];
    // The whole build (a plugin for another rustc), and wasm32 units that explicitly unwind.
    for (args, env) in [
        (&["build", "--no-llvm-fallback"][..], &[("RUSTUP_TOOLCHAIN", "nightly")][..]),
        (&wasm_build[..], &[("RUSTFLAGS", "-Cpanic=unwind")][..]),
    ] {
        let out = f.forge(args, env);
        assert!(out.code == 101 && !out.stdout.contains("cargo=") && out.stderr.starts_with("forge: error: "), "{}{}", out.stdout, out.stderr);
        assert_eq!(tree(&target), before);
    }
    // Allowed by default (wasm32 defaults to panic = "abort"), the same build runs and clears its marker.
    let out = f.forge(&wasm_build, &[]);
    assert!(out.code == 0 && out.stdout.contains("cargo="), "{}{}", out.stdout, out.stderr);
    assert!(!wasm.exists() && host.exists());
}

/// Target code RUSTFLAGS take from Forge (another `-Zcodegen-backend`, or
/// `-C panic=unwind` over the profile's abort on wasm32) only shows when
/// cargo compiles it: `--no-llvm-fallback` fails the unit before rustc
/// runs, and the seeded target directory keeps its marker.
#[test]
fn no_llvm_fallback_refuses_units_rustflags_take_from_forge() {
    let f = Fixture::new("strict-rustflags");
    f.setup();
    // cargo passes `DEMO_FLAGS` on, as it does RUSTFLAGS.
    script(
        &f.toolchain_dir(PINNED).join("bin/cargo"),
        "if [ \"$1\" = -vV ]; then echo 'cargo 1.102.0-nightly'; exit 0; fi\n\
         echo cargo=\n\
         exec \"$RUSTC_WRAPPER\" \"$RUSTC\" --crate-name demo --edition=2021 src/lib.rs --crate-type lib --emit=link -C metadata=0 --out-dir \"$PWD/target\" $DEMO_FLAGS",
    );
    let marker = seed(&f, "debug");
    let rustc_ran = |out: &Out| out.stdout.lines().any(|l| l.starts_with("rustc "));
    let refused = |args: &[&str], env: &[(&str, &str)], why: &str| {
        let out = f.forge(args, env);
        assert!(out.code == 101 && out.stdout.contains("cargo=") && !rustc_ran(&out), "{}{}", out.stdout, out.stderr);
        let error = format!("forge: error: `demo` {why}, and --no-llvm-fallback forbids that (drop the option to allow LLVM)\n");
        assert!(out.stderr.contains(&error), "{}", out.stderr);
        assert!(marker.exists());
    };
    let strict = ["build", "--no-llvm-fallback"];
    let cranelift = ("DEMO_FLAGS", "-Zcodegen-backend=cranelift");
    refused(&strict, &[cranelift], "would be compiled with the codegen backend its flags select (-Zcodegen-backend=cranelift)");
    refused(
        &["build", "--target", "wasm32-unknown-unknown", "--no-llvm-fallback"],
        &[("CARGO_PROFILE_DEV_PANIC", "abort"), ("DEMO_FLAGS", "--target wasm32-unknown-unknown -C panic=abort -C panic=unwind")],
        "would be compiled with LLVM, as it unwinds (-C panic=unwind) and Forge compiles wasm32 code that unwinds only with -Ctarget-feature=+exception-handling",
    );
    // Without the option: the backend the flags select.
    let out = f.forge(&["build"], &[cranelift]);
    assert!(out.code == 0 && rustc_ran(&out) && out.stdout.matches("-Zcodegen-backend=").count() == 1, "{}{}", out.stdout, out.stderr);
    let forge_backend = format!("-Zcodegen-backend={}", f.home().join("backend").join(PLUGIN).display());
    // On this machine Forge compiles code that unwinds: target code whose
    // `panic = "abort"` RUSTFLAGS override is Forge's, with or without the option.
    for args in [&strict[..], &["build"]] {
        let out = f.forge(args, &[("CARGO_PROFILE_DEV_PANIC", "abort"), ("DEMO_FLAGS", "-C panic=abort -C panic=unwind")]);
        assert!(out.code == 0 && rustc_ran(&out) && out.stdout.contains(&forge_backend), "{}{}", out.stdout, out.stderr);
    }
    // Forge's own plugin, named in the flags, is Forge: the build succeeds.
    let out = f.forge(&strict, &[("DEMO_FLAGS", &forge_backend)]);
    assert!(out.code == 0 && rustc_ran(&out) && out.stdout.contains(&forge_backend), "{}{}", out.stdout, out.stderr);
}

#[test]
fn directory_flag_uses_target_projects_eager_note() {
    let f = Fixture::new("eager-note-dir");
    f.setup();
    let cargo = f.toolchain_dir(PINNED).join("bin/cargo");
    script(
        &cargo,
        "if [ \"$1\" = -vV ]; then echo 'cargo 1.102.0-nightly'; exit 0; fi\n\
         echo \"lazy=${FORGE_LAZY_LIBS:-unset}\"\n\
         if [ -z \"$FORGE_LAZY_LIBS\" ] && [ \"${FAIL_ON_UNSET:-0}\" = 1 ]; then\n\
             printf 'eager\\tdemo\\n' >> \"$__FORGE_SESSION\"\n\
             exit 1\n\
         fi",
    );
    let other = f.0.join("other");
    let third = f.0.join("third");
    for dir in [&other, &third] {
        fs::create_dir_all(dir.join("src")).unwrap();
        fs::write(dir.join("Cargo.toml"), "[package]\nname = \"other\"\nversion = \"0.1.0\"\n").unwrap();
        fs::write(dir.join("src/lib.rs"), "").unwrap();
    }

    // `-C ../other` records the eager note for `other`, not the caller's cwd.
    let via_dir = f.forge(&["-Z", "unstable-options", "-C", "../other", "build", "--no-store"], &[("FAIL_ON_UNSET", "1")]);
    assert_eq!(via_dir.code, 0, "{}{}", via_dir.stdout, via_dir.stderr);
    assert_eq!(via_dir.stdout.lines().collect::<Vec<_>>(), vec!["lazy=unset", "lazy=0"]);

    let in_other = f.forge_in(&other, &["build", "--no-store"], &[]);
    assert_eq!(in_other.code, 0, "{}{}", in_other.stdout, in_other.stderr);
    assert_eq!(in_other.stdout.trim(), "lazy=0");

    let in_caller = f.forge(&["build", "--no-store"], &[]);
    assert_eq!(in_caller.code, 0, "{}{}", in_caller.stdout, in_caller.stderr);
    assert_eq!(in_caller.stdout.trim(), "lazy=unset");

    // `--manifest-path ../third/Cargo.toml` records the eager note for `third`, not the caller's cwd.
    let via_manifest = f.forge(&["build", "--manifest-path", "../third/Cargo.toml", "--no-store"], &[("FAIL_ON_UNSET", "1")]);
    assert_eq!(via_manifest.code, 0, "{}{}", via_manifest.stdout, via_manifest.stderr);
    assert_eq!(via_manifest.stdout.lines().collect::<Vec<_>>(), vec!["lazy=unset", "lazy=0"]);

    let in_third = f.forge_in(&third, &["build", "--no-store"], &[]);
    assert_eq!(in_third.code, 0, "{}{}", in_third.stdout, in_third.stderr);
    assert_eq!(in_third.stdout.trim(), "lazy=0");

    let in_caller = f.forge(&["build", "--no-store"], &[]);
    assert_eq!(in_caller.code, 0, "{}{}", in_caller.stdout, in_caller.stderr);
    assert_eq!(in_caller.stdout.trim(), "lazy=unset");
}

#[test]
fn directory_flag_uses_target_projects_toolchain_in_test_fast() {
    let f = Fixture::new("dir-flag-test-fast");
    f.setup();
    let stable_driver = "1122334455667788";
    let stable_plugin = f.0.join("stable-plugin").join(PLUGIN);
    fs::create_dir_all(stable_plugin.parent().unwrap()).unwrap();
    fs::write(&stable_plugin, format!("\0@rpath/librustc_driver-{stable_driver}.{DLL}\0")).unwrap();
    let stable_dir = f.toolchain_dir("1.100.1");
    let version = format!("rustc 1.100.1 (20ddd0171 2026-11-25)\\ncommit-hash: 20ddd0171\\nhost: {HOST}\\nrelease: 1.100.1\\n");
    script(&stable_dir.join("bin/rustc"), &format!("if [ \"$1\" = -vV ]; then printf '{version}'; exit 0; fi\necho \"rustc $*\""));
    script(
        &stable_dir.join("bin/cargo"),
        "if [ \"$1\" = -vV ]; then echo 'cargo 1.100.1'; exit 0; fi\n\
         prev=\n\
         for a in \"$@\"; do\n\
             if [ \"$prev\" = get ]; then echo \"error: config value \\`$a\\` is not set\" >&2; exit 1; fi\n\
             prev=$a\n\
         done\n\
         case \" $* \" in *\" metadata \"*) echo '{\"packages\":[]}'; exit 0;; esac",
    );
    fs::create_dir_all(stable_dir.join("lib")).unwrap();
    fs::write(stable_dir.join("lib").join(format!("librustc_driver-{stable_driver}.{DLL}")), "").unwrap();
    assert_eq!(f.forge(&["setup", "--backend", stable_plugin.to_str().unwrap()], &[]).code, 0);

    // Caller directory pins 1.100.1; `-C ../other` pins nightly-2026-11-13.
    fs::write(f.0.join("project/rust-toolchain.toml"), "[toolchain]\nchannel = \"1.100.1\"\n").unwrap();
    let other = f.0.join("other");
    fs::create_dir_all(&other).unwrap();
    let other_manifest = other.join("Cargo.toml");
    fs::write(&other_manifest, "[package]\nname = \"other\"\nversion = \"0.1.0\"\n").unwrap();
    fs::write(other.join("rust-toolchain.toml"), format!("[toolchain]\nchannel = \"{PINNED}\"\n")).unwrap();

    let test_bin = f.0.join("other-test");
    script(
        &test_bin,
        "case \"$*\" in\n\
             \"--list --format terse\") echo 'checks_cargo: test'; exit 0;;\n\
             \"--list --format terse --ignored\") exit 0;;\n\
         esac\n\
         echo \"CARGO=$CARGO\"\n\
         case \"$CARGO\" in *nightly-2026-11-13*) exit 0;; *) exit 1;; esac",
    );
    let expected_cargo = f.toolchain_dir(PINNED).join("bin/cargo");
    script(
        &expected_cargo,
        &format!(
            "if [ \"$1\" = -vV ]; then echo 'cargo 1.102.0-nightly'; exit 0; fi\n\
             prev=\n\
             for a in \"$@\"; do\n\
                 if [ \"$prev\" = get ]; then echo \"error: config value \\`$a\\` is not set\" >&2; exit 1; fi\n\
                 prev=$a\n\
             done\n\
             case \" $* \" in *\" metadata \"*) echo '{{\"packages\":[]}}'; exit 0;; esac\n\
             echo '{{\"reason\":\"compiler-artifact\",\"package_id\":\"path+file://{}#0.1.0\",\"manifest_path\":\"{}\",\"target\":{{\"kind\":[\"lib\"],\"name\":\"other\"}},\"profile\":{{\"test\":true}},\"executable\":\"{}\"}}'",
            other.display(),
            other_manifest.display(),
            test_bin.display(),
        ),
    );

    let out = f.forge(&["-Z", "unstable-options", "-C", "../other", "test", "--fast", "--no-capture"], &[]);
    assert_eq!(out.code, 0, "{}{}", out.stdout, out.stderr);
    assert!(out.stdout.contains(&format!("CARGO={}", expected_cargo.display())), "{}{}", out.stdout, out.stderr);
}

#[test]
fn plus_toolchain_doctor_selects_explicit_toolchain_over_env() {
    let f = Fixture::new("plus-tc-doctor");
    f.setup();

    // `+nightly-2026-11-13` overrides `RUSTUP_TOOLCHAIN=nightly` and passes doctor.
    let out = f.forge(&[&format!("+{PINNED}"), "doctor"], &[("RUSTUP_TOOLCHAIN", "nightly")]);
    assert_eq!(out.code, 0, "{}{}", out.stdout, out.stderr);
    assert!(line(&out, "pass", "toolchain").contains(&format!("{PINNED} (+toolchain)")), "{}", out.stdout);
    assert!(line(&out, "pass", "plugin").contains("built for this rustc"), "{}", out.stdout);
    assert!(out.stderr.is_empty(), "{}", out.stderr);

    // `+nightly` overrides `RUSTUP_TOOLCHAIN=nightly-2026-11-13` and reports the plugin mismatch.
    let out = f.forge(&["+nightly", "doctor"], &[("RUSTUP_TOOLCHAIN", PINNED)]);
    assert_eq!(out.code, 1, "{}{}", out.stdout, out.stderr);
    assert!(line(&out, "pass", "toolchain").contains("nightly (+toolchain)"), "{}", out.stdout);
    assert!(line(&out, "FAIL", "plugin").contains("built for"), "{}", out.stdout);
    assert!(out.stdout.contains("+toolchain, RUSTUP_TOOLCHAIN, FORGE_CARGO"), "{}", out.stdout);
    assert!(out.stderr.is_empty(), "{}", out.stderr);

    // Unknown toolchain fails inside `forge doctor`, never forwarding `doctor` to cargo.
    let out = f.forge(&["+does-not-exist", "doctor"], &[]);
    assert_eq!(out.code, 1, "{}{}", out.stdout, out.stderr);
    assert!(line(&out, "FAIL", "toolchain").contains("toolchain `does-not-exist` not found"), "{}", out.stdout);
    assert!(out.stderr.is_empty(), "{}", out.stderr);

    // Flags to `doctor` after `+toolchain` still reach doctor's parser.
    let out = f.forge(&[&format!("+{PINNED}"), "doctor", "--json"], &[]);
    assert_eq!(out.code, 2, "{}{}", out.stdout, out.stderr);
    assert_eq!(out.stderr.trim(), "usage: forge doctor");

    // Cargo subcommands with `+toolchain` keep working identically.
    let build = f.forge(&[&format!("+{PINNED}"), "build", "--no-store"], &[("RUSTUP_TOOLCHAIN", "nightly")]);
    assert_eq!(build.code, 0, "{}{}", build.stdout, build.stderr);
    assert!(build.stdout.contains(&format!("toolchain={PINNED}-{HOST} ")), "{}", build.stdout);
    assert!(build.stdout.contains("-Zcodegen-backend="), "{}", build.stdout);

    // When the pinned toolchain's cargo breaks, `+nightly doctor` still checks `nightly`
    // and `+{PINNED} doctor` reports the chosen toolchain's missing cargo.
    let cargo = f.toolchain_dir(PINNED).join("bin/cargo");
    fs::write(&cargo, "#!/bin/sh\nexit 1\n").unwrap();
    let other = f.forge(&["+nightly", "doctor"], &[]);
    assert_eq!(other.code, 1, "{}{}", other.stdout, other.stderr);
    assert!(line(&other, "pass", "toolchain").contains("nightly (+toolchain)"), "{}", other.stdout);
    let broken_tc = f.forge(&[&format!("+{PINNED}"), "doctor"], &[]);
    assert_eq!(broken_tc.code, 1, "{}{}", broken_tc.stdout, broken_tc.stderr);
    assert!(line(&broken_tc, "FAIL", "toolchain").contains(&format!("toolchain `{PINNED}` has no working cargo")), "{}", broken_tc.stdout);
}

#[test]
fn missing_plugin_under_forge_home_hints_about_forge_store() {
    let f = Fixture::new("forge-home-hint");
    let doc = f.doctor(&[]);
    assert_eq!(doc.code, 1, "{}{}", doc.stdout, doc.stderr);
    let plugin_line = line(&doc, "FAIL", "plugin");
    assert!(
        plugin_line.contains("FORGE_HOME") && plugin_line.contains("FORGE_STORE"),
        "{plugin_line}"
    );
    let build = f.forge(&["build", "--no-store"], &[]);
    broken(&build, "the Forge plugin is missing under FORGE_HOME (use FORGE_STORE to move only the build store)");
}

#[test]
fn forge_backend_accepts_directory_layouts_in_doctor_and_build() {
    let f = Fixture::new("backend-dir");
    f.setup();

    let installed_plugin = f.home().join("backend").join(PLUGIN);
    let installed_marker = f.marker();
    let plugin_bytes = fs::read(&installed_plugin).unwrap();
    let marker_text = fs::read_to_string(&installed_marker).unwrap();

    // 1. Directory directly containing the plugin file (and marker).
    let flat_dir = f.0.join("flat-backend");
    fs::create_dir_all(&flat_dir).unwrap();
    fs::set_permissions(&flat_dir, fs::Permissions::from_mode(0o700)).unwrap();
    let flat_plugin = flat_dir.join(PLUGIN);
    fs::write(&flat_plugin, &plugin_bytes).unwrap();
    fs::write(flat_plugin.with_extension("rustc-version"), &marker_text).unwrap();

    let flat_doc = f.doctor(&[("FORGE_BACKEND", flat_dir.to_str().unwrap())]);
    assert_eq!(flat_doc.code, 0, "{}{}", flat_doc.stdout, flat_doc.stderr);
    assert!(
        line(&flat_doc, "pass", "plugin").contains(&flat_plugin.display().to_string()),
        "{}",
        flat_doc.stdout
    );
    let flat_build = f.forge(&["build", "--no-store"], &[("FORGE_BACKEND", flat_dir.to_str().unwrap())]);
    assert_eq!(flat_build.code, 0, "{}{}", flat_build.stdout, flat_build.stderr);
    assert!(warnings(&flat_build).is_empty(), "{}", flat_build.stderr);
    let canon_flat_plugin = flat_plugin.canonicalize().unwrap();
    assert!(
        flat_build.stdout.contains(&format!("backend={} ", canon_flat_plugin.display())),
        "{}",
        flat_build.stdout
    );
    assert!(
        flat_build.stdout.contains(&format!("-Zcodegen-backend={}", canon_flat_plugin.display())),
        "{}",
        flat_build.stdout
    );

    // 2. Root backend/ directory containing <toolchain>/<PLUGIN> subdirectories.
    let multi_dir = f.0.join("multi-backend");
    let matching_slot = multi_dir.join(PINNED);
    let other_slot = multi_dir.join("1.99.1");
    fs::create_dir_all(&matching_slot).unwrap();
    fs::create_dir_all(&other_slot).unwrap();
    fs::set_permissions(&multi_dir, fs::Permissions::from_mode(0o700)).unwrap();
    fs::set_permissions(&matching_slot, fs::Permissions::from_mode(0o700)).unwrap();
    fs::set_permissions(&other_slot, fs::Permissions::from_mode(0o700)).unwrap();
    let slot_plugin = matching_slot.join(PLUGIN);
    fs::write(&slot_plugin, &plugin_bytes).unwrap();
    fs::write(slot_plugin.with_extension("rustc-version"), &marker_text).unwrap();
    fs::write(other_slot.join(PLUGIN), b"\0@rpath/librustc_driver-0011223344556677.dylib\0").unwrap();

    let multi_doc = f.doctor(&[("FORGE_BACKEND", multi_dir.to_str().unwrap())]);
    assert_eq!(multi_doc.code, 0, "{}{}", multi_doc.stdout, multi_doc.stderr);
    assert!(
        line(&multi_doc, "pass", "plugin").contains(&slot_plugin.display().to_string()),
        "{}",
        multi_doc.stdout
    );
    let multi_build = f.forge(&["build", "--no-store"], &[("FORGE_BACKEND", multi_dir.to_str().unwrap())]);
    assert_eq!(multi_build.code, 0, "{}{}", multi_build.stdout, multi_build.stderr);
    assert!(warnings(&multi_build).is_empty(), "{}", multi_build.stderr);
    let canon_slot_plugin = slot_plugin.canonicalize().unwrap();
    assert!(
        multi_build.stdout.contains(&format!("backend={} ", canon_slot_plugin.display())),
        "{}",
        multi_build.stdout
    );
    assert!(
        multi_build.stdout.contains(&format!("-Zcodegen-backend={}", canon_slot_plugin.display())),
        "{}",
        multi_build.stdout
    );

    // 3. Empty directory produces an actionable error in doctor, build, and setup.
    let empty_dir = f.0.join("empty-backend");
    fs::create_dir_all(&empty_dir).unwrap();
    let empty_str = empty_dir.to_str().unwrap();

    let empty_doc = f.doctor(&[("FORGE_BACKEND", empty_str)]);
    assert_eq!(empty_doc.code, 1, "{}{}", empty_doc.stdout, empty_doc.stderr);
    let fail_line = line(&empty_doc, "FAIL", "plugin");
    assert!(
        fail_line.contains(&format!("FORGE_BACKEND: no {PLUGIN} found in {empty_str}"))
            && fail_line.contains(&format!("<toolchain>/{PLUGIN}")),
        "{fail_line}"
    );

    let empty_build = f.forge(&["build", "--no-store"], &[("FORGE_BACKEND", empty_str)]);
    broken(&empty_build, &format!("FORGE_BACKEND: no {PLUGIN} found in {empty_str}"));

    let empty_strict = f.forge(&["build", "--no-store", "--no-llvm-fallback"], &[("FORGE_BACKEND", empty_str)]);
    assert_eq!(empty_strict.code, 101, "{}{}", empty_strict.stdout, empty_strict.stderr);
    assert!(
        empty_strict.stderr.contains(&format!("FORGE_BACKEND: no {PLUGIN} found in {empty_str}"))
            && empty_strict.stderr.contains(&format!("<toolchain>/{PLUGIN}")),
        "{}",
        empty_strict.stderr
    );

    let empty_setup = f.forge(&["setup"], &[("FORGE_BACKEND", empty_str)]);
    assert_eq!(empty_setup.code, 1, "{}{}", empty_setup.stdout, empty_setup.stderr);
    assert!(
        empty_setup.stderr.contains(&format!("FORGE_BACKEND: no {PLUGIN} found in {empty_str}"))
            && empty_setup.stderr.contains(&format!("<toolchain>/{PLUGIN}")),
        "{}",
        empty_setup.stderr
    );
}
