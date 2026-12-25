//! `forge worktree seed` with a real cargo and a dependency from a local
//! git repository.
#![cfg(unix)]

mod common;

use std::fs;
use std::os::unix::fs::symlink;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

struct Fixture {
    dir: PathBuf,
}

impl Drop for Fixture {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.dir);
    }
}

fn git(dir: &Path, args: &[&str]) {
    let out = Command::new("git")
        .args(["-c", "user.name=test", "-c", "user.email=test@localhost", "-c", "commit.gpgsign=false", "-C"])
        .arg(dir)
        .args(args)
        .output()
        .unwrap();
    assert!(out.status.success(), "git {args:?}: {}", String::from_utf8_lossy(&out.stderr));
}

fn write(path: PathBuf, text: &str) {
    fs::create_dir_all(path.parent().unwrap()).unwrap();
    fs::write(path, text).unwrap();
}

impl Fixture {
    fn new(name: &str) -> Fixture {
        let dir = std::env::temp_dir().join(format!("forge-seed-{}-{name}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let dir = dir.canonicalize().unwrap();
        // A dependency with a build script that counts its runs and
        // generates code, and one that embeds its OUT_DIR.
        for (krate, code) in [
            ("dep", "include!(concat!(env!(\"OUT_DIR\"), \"/gen.rs\"));"),
            ("embeds", "pub fn out() -> &'static str { env!(\"OUT_DIR\") }"),
        ] {
            let repo = dir.join(krate);
            write(repo.join("Cargo.toml"), &format!("[package]\nname = \"{krate}\"\nversion = \"1.0.0\"\nedition = \"2021\"\n"));
            write(repo.join("src/lib.rs"), code);
            write(
                repo.join("build.rs"),
                &format!(
                    "use std::{{env, fs, io::Write}};\nfn main() {{\n\
                     fs::write(format!(\"{{}}/gen.rs\", env::var(\"OUT_DIR\").unwrap()), \"pub fn v() -> i32 {{ 40 }}\").unwrap();\n\
                     println!(\"cargo:rerun-if-changed=build.rs\");\nprintln!(\"cargo:rustc-link-search=native={{}}\", env::var(\"OUT_DIR\").unwrap());\n\
                     fs::File::options().create(true).append(true).open({:?}).unwrap().write_all(b\"{krate}\\n\").unwrap();\n}}\n",
                    dir.join("runs")
                ),
            );
            git(&repo, &["init", "-q"]);
            git(&repo, &["add", "."]);
            git(&repo, &["commit", "-qm", "init"]);
        }
        let main = dir.join("main");
        write(
            main.join("Cargo.toml"),
            &format!(
                "[package]\nname = \"app\"\nversion = \"0.1.0\"\nedition = \"2021\"\n[workspace]\nmembers = [\"member\"]\n[dependencies]\n\
                 dep = {{ git = \"file://{0}/dep\" }}\nembeds = {{ git = \"file://{0}/embeds\" }}\nmember = {{ path = \"member\" }}\n",
                dir.display()
            ),
        );
        write(main.join("src/main.rs"), "fn main() { println!(\"{} {}\", dep::v() + member::v(), embeds::out()); }");
        write(main.join("member/Cargo.toml"), "[package]\nname = \"member\"\nversion = \"0.1.0\"\nedition = \"2021\"\n");
        write(main.join("member/src/lib.rs"), "pub fn v() -> i32 { 1 }");
        write(main.join(".gitignore"), "target\n");
        let f = Fixture { dir };
        git(&main, &["init", "-q"]);
        assert!(f.cargo("main", &["generate-lockfile"]).status.success());
        git(&main, &["add", "."]);
        git(&main, &["commit", "-qm", "init"]);
        // Checked out before the build: its files are older than the
        // fingerprints.
        git(&main, &["worktree", "add", "-q", "-b", "two", f.dir.join("two").to_str().unwrap()]);
        f
    }

    fn command(&self, program: impl AsRef<std::ffi::OsStr>, dir: &str) -> Command {
        let mut cmd = Command::new(program);
        cmd.current_dir(self.dir.join(dir)).env("CARGO_HOME", self.dir.join("cargo-home")).env("FORGE_HOME", self.dir.join("forge-home"));
        for (name, _) in std::env::vars_os() {
            let text = name.to_string_lossy();
            if text.starts_with("CARGO_") && text != "CARGO_HOME"
                || text.starts_with("GIT_")
                || text.contains("RUSTFLAGS")
                || text.contains("RUSTC")
                || text == "CI"
                || text == "FORGE_STORE_INCREMENTAL"
                || text == "FORGE_STORE_INCR_MAX_SIZE"
            {
                cmd.env_remove(&name);
            }
        }
        cmd
    }

    fn cargo(&self, dir: &str, args: &[&str]) -> Output {
        self.command(env!("CARGO"), dir).args(args).output().unwrap()
    }

    fn run(&self, dir: &str) -> String {
        let out = self.cargo(dir, &["run", "--offline"]);
        assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
        String::from_utf8(out.stdout).unwrap().trim().to_string()
    }

    fn seed(&self, dir: &str, args: &[&str]) -> (bool, String) {
        let out = self.command(env!("CARGO_BIN_EXE_forge"), dir).args(["worktree", "seed"]).args(args).output().unwrap();
        (out.status.success(), String::from_utf8_lossy(if out.status.success() { &out.stdout } else { &out.stderr }).into_owned())
    }

    fn script_runs(&self, krate: &str) -> usize {
        fs::read_to_string(self.dir.join("runs")).unwrap_or_default().lines().filter(|l| *l == krate).count()
    }
}

#[test]
fn a_worktree_reuses_dependencies_and_sees_its_own_sources() {
    let f = Fixture::new("reuse");
    let two = f.dir.join("two");
    // Other sources, written before the main worktree is built.
    fs::write(two.join("member/src/lib.rs"), "pub fn v() -> i32 { 2 }").unwrap();
    let (ok, why) = f.seed("two", &[]);
    assert!(!ok && why.contains("nothing to seed from"), "{why}");
    assert!(f.run("main").starts_with("41 "));
    let (ok, line) = f.seed("two", &[]);
    assert!(ok && line.contains("seeded"), "{line}");
    assert!(!two.join("target/debug/incremental").exists());
    assert!(!two.join("target/debug/app").exists());
    assert!(fs::read_dir(&two).unwrap().all(|e| !e.unwrap().file_name().to_string_lossy().starts_with(".forge-seed")));

    let out = f.run("two");
    assert!(out.starts_with("42 "), "cargo must not take the other worktree's crate for this one: {out}");
    assert_eq!(f.script_runs("dep"), 1, "the dependency's build script is reused");
    // A crate that names the other checkout is built here.
    assert!(out.contains("/two/target/"), "{out}");
    let quiet = f.cargo("two", &["build", "--offline"]);
    assert!(!String::from_utf8_lossy(&quiet.stderr).contains("Compiling"), "the second build has nothing to do");
    // Nothing is shared with the other checkout, and it is still fresh.
    fs::write(two.join("member/src/lib.rs"), "pub fn v() -> i32 { 3 }").unwrap();
    assert!(f.run("two").starts_with("43 "));
    let main = f.cargo("main", &["build", "--offline"]);
    assert!(!String::from_utf8_lossy(&main.stderr).contains("Compiling"));
    fs::remove_dir_all(f.dir.join("main/target")).unwrap();
    assert!(f.run("two").starts_with("43 "));
}

#[test]
fn an_existing_target_directory_is_left_alone() {
    let f = Fixture::new("existing");
    let target = f.dir.join("two/target");
    f.run("main");
    let seed = |args: &[&str], expected: &str| {
        let (ok, text) = f.seed("two", args);
        assert_eq!(ok, expected == "seeded", "{text}");
        assert!(text.contains(expected), "{text}");
    };
    write(target.join("mine"), "x");
    seed(&[], "--force");
    assert_eq!(fs::read_to_string(target.join("mine")).unwrap(), "x");
    // A build that is running there keeps it even then.
    // Its lock can be all there is of it.
    for name in [".cargo-lock", "debug/.cargo-lock", "some-triple/release/.cargo-lock"] {
        write(target.join(name), "");
        let lock = fs::File::options().write(true).open(target.join(name)).unwrap();
        lock.lock().unwrap();
        seed(&["--force"], "a build is running");
        drop(lock);
    }
    seed(&["--force"], "seeded");
    assert!(!target.join("mine").exists());
    // An empty directory is as good as none.
    fs::remove_dir_all(&target).unwrap();
    fs::create_dir(&target).unwrap();
    seed(&[f.dir.join("main").to_str().unwrap()], "seeded");
    // A build of the other checkout is not copied half done.
    let lock = fs::File::options().write(true).open(f.dir.join("main/target/debug/.cargo-lock")).unwrap();
    lock.lock().unwrap();
    seed(&["--force"], "a build is running");
    drop(lock);

    // A link, with or without something behind it.
    let shared = f.dir.join("shared");
    write(shared.join("theirs"), "x");
    fs::remove_dir_all(&target).unwrap();
    for (to, args) in [(&shared, &[][..]), (&shared, &["--force"]), (&f.dir.join("main/target"), &["--force"]), (&f.dir.join("absent"), &["--force"])] {
        symlink(to, &target).unwrap();
        seed(args, "symbolic link");
        assert_eq!(&fs::read_link(&target).unwrap(), to);
        fs::remove_file(&target).unwrap();
    }
    assert_eq!(fs::read_to_string(shared.join("theirs")).unwrap(), "x");
    assert!(f.dir.join("main/target/debug").is_dir());
    fs::write(&target, "").unwrap();
    seed(&["--force"], "not a directory");
    fs::remove_file(&target).unwrap();

    seed(&["."], "FROM is this worktree");
    seed(&["../dep"], "not a checkout of this repository");
    let (ok, why) = f.seed("main", &[]);
    assert!(!ok && why.contains("main worktree"), "{why}");
    let out = f.command(env!("CARGO_BIN_EXE_forge"), "two").args(["worktree", "seed"]).env("CARGO_TARGET_DIR", &shared).output().unwrap();
    assert!(!out.status.success() && String::from_utf8_lossy(&out.stderr).contains("CARGO_TARGET_DIR"));
    assert!(!target.exists());
}

#[test]
fn worktree_seed_first_forge_build_hits_store_and_restores_incremental() {
    let f = Fixture::new("seed-portable-incr");
    let forge_build_raw = |dir: &str| {
        f.command(env!("CARGO_BIN_EXE_forge"), dir)
            .args(["build", "--llvm", "--offline"])
            .env("FORGE_CARGO", env!("CARGO"))
            .env("FORGE_VERBOSE", "1")
            .env("FORGE_NATIVE_CACHE", "0")
            .env("FORGE_STORE_INCREMENTAL", "1")
            .output()
            .unwrap()
    };
    let forge_build = |dir: &str| {
        let out = forge_build_raw(dir);
        let stderr = String::from_utf8_lossy(&out.stderr).into_owned();
        assert!(out.status.success(), "{stderr}");
        stderr
    };

    // Cold build in main populates store + portable incremental session in v2/incr/ for `member`.
    let log1 = forge_build("main");
    assert!(log1.contains("miss member ") && log1.contains("stored"), "{log1}");

    // Seed `two` from `main`: third-party deps are cloned, workspace crates are left for Cargo.
    let (ok, line) = f.seed("two", &[]);
    assert!(ok && line.contains("seeded"), "{line}");
    assert!(f.dir.join("two/target/debug/.forge-seeded").is_file());
    assert!(!f.dir.join("two/target/debug/incremental").exists());

    // A failed build in a freshly seeded worktree must NOT remove `.forge-seeded`.
    let member_lib = f.dir.join("two/member/src/lib.rs");
    let orig_member = fs::read_to_string(&member_lib).unwrap();
    fs::write(&member_lib, "pub fn v() -> i32 { compile_error!(\"boom\") }").unwrap();
    let failed = forge_build_raw("two");
    assert!(!failed.status.success(), "expected compile failure");
    assert!(
        f.dir.join("two/target/debug/.forge-seeded").is_file(),
        "failed build must preserve .forge-seeded"
    );
    fs::write(&member_lib, &orig_member).unwrap();

    // First successful `forge build` in seeded `two` hits the store for `member`,
    // does NOT re-run `dep`'s build script, clears `.forge-seeded`, and on
    // nightly (where `--llvm` can use `-Zremap-cwd-prefix` without
    // `RUSTC_BOOTSTRAP=1`) stages ONLY a lazy `.forge-pending/member-*.ptr` pointer.
    let log2 = forge_build("two");
    assert!(log2.contains("hit member "), "expected store hit for workspace crate `member` after worktree seed:\n{log2}");
    assert_eq!(f.script_runs("dep"), 1, "seeded dependency build script must not re-run");
    assert!(!f.dir.join("two/target/debug/.forge-seeded").exists());

    let rustc_bin = Path::new(env!("CARGO")).with_file_name("rustc");
    let rustc_vv = Command::new(if rustc_bin.is_file() { rustc_bin.as_os_str() } else { std::ffi::OsStr::new("rustc") })
        .arg("-vV")
        .output()
        .ok()
        .map(|o| String::from_utf8_lossy(&o.stdout).into_owned())
        .unwrap_or_default();
    if !(rustc_vv.contains("nightly") || rustc_vv.contains("dev")) {
        return;
    }

    let incr = f.dir.join("two/target/debug/incremental");
    let pending = incr.join(".forge-pending");
    let has_member_ptr = fs::read_dir(&pending)
        .into_iter()
        .flatten()
        .flatten()
        .any(|e| {
            let n = e.file_name().to_string_lossy().into_owned();
            n.starts_with("member") && n.ends_with(".ptr")
        });
    assert!(has_member_ptr, "expected lazy pending pointer for `member` in {}", pending.display());
    let has_eager_session = fs::read_dir(&incr)
        .into_iter()
        .flatten()
        .flatten()
        .any(|e| e.file_name().to_string_lossy().starts_with("member-"));
    assert!(!has_eager_session, "wt2 checkout build must stay lazy (no eager incremental dir)");

    // First warm edit in `two` consumes the pending pointer, materializes the cached
    // session before invoking rustc, and reuses it without discarding cache!
    fs::write(&member_lib, "pub fn v() -> i32 { 2 }").unwrap();
    let log3 = forge_build("two");
    assert!(!log3.contains("completely ignoring cache"), "{log3}");
    assert!(!log3.contains("could not create session directory lock file"), "{log3}");
    let has_member_session = fs::read_dir(&incr)
        .into_iter()
        .flatten()
        .flatten()
        .any(|e| e.file_name().to_string_lossy().starts_with("member-"));
    assert!(has_member_session, "expected materialized incremental session for `member` after first edit in {}", incr.display());
    let ptr_still_there = fs::read_dir(&pending)
        .into_iter()
        .flatten()
        .flatten()
        .any(|e| e.file_name().to_string_lossy().starts_with("member"));
    assert!(!ptr_still_there, "pending pointer for `member` must be consumed after first edit");
}

#[path = "worktree_seed/snapshots.rs"]
mod snapshots;
