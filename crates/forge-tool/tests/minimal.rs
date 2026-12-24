//! Exercise the driver boundary with a real Cargo project, including the fast runner.
use std::fs;
use std::path::PathBuf;
use std::process::{Command, Output};

struct Project(PathBuf);

impl Project {
    fn new() -> Self {
        let nonce = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let root = std::env::temp_dir().join(format!("forge-brief-test-{}-{nonce}", std::process::id()));
        fs::create_dir_all(root.join("src")).unwrap();
        fs::create_dir_all(root.join("tmp")).unwrap();
        fs::write(
            root.join("Cargo.toml"),
            "[package]\nname='brief'\nversion='0.1.0'\nedition='2021'\n[workspace]\n",
        )
        .unwrap();
        fs::write(
            root.join("src/main.rs"),
            r#"
fn main() { println!("{}", std::env::args().nth(1).unwrap()); }
#[test] fn good() { assert_eq!(2 + 2, 4); }
#[test] fn bad() { assert_eq!(21, 22); }
"#,
        )
        .unwrap();
        Self(root)
    }

    fn run(&self, args: &[&str]) -> Output {
        let mut cmd = Command::new(env!("CARGO_BIN_EXE_forge"));
        for (key, _) in std::env::vars_os() {
            if key.to_string_lossy().starts_with("FORGE_") || key.to_string_lossy().starts_with("__FORGE_") {
                cmd.env_remove(key);
            }
        }
        cmd.current_dir(&self.0)
            .args(args)
            .args(["--offline", "--llvm"])
            .env("CARGO_TARGET_DIR", self.0.join("target"))
            .env("FORGE_HOME", self.0.join("home"))
            .env("TMPDIR", self.0.join("tmp"))
            .env("TMP", self.0.join("tmp"))
            .output()
            .unwrap()
    }

    fn logs(&self) -> Vec<PathBuf> {
        fs::read_dir(self.0.join("tmp"))
            .unwrap()
            .filter_map(Result::ok)
            .filter(|e| e.file_name().to_string_lossy().starts_with("forge-minimal-"))
            .map(|e| e.path().join("output.log"))
            .collect()
    }
}

impl Drop for Project {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

#[test]
fn success_is_silent_failures_keep_their_status_and_private_log() {
    let p = Project::new();
    let ok = p.run(&["--minimal", "test", "good"]);
    assert!(ok.status.success(), "{ok:?}");
    assert!(ok.stdout.is_empty() && ok.stderr.is_empty(), "{ok:?}");
    assert!(p.logs().is_empty());
    for (args, status) in [(&["test", "--minimal"][..], 101), (&["test", "--fast", "--minimal"], 100)] {
        let out = p.run(args);
        let err = String::from_utf8_lossy(&out.stderr);
        assert_eq!(out.status.code(), Some(status), "{err}");
        assert!(out.stdout.is_empty());
        assert!(
            err.contains("bad") && err.contains("src/main.rs:") && err.contains("left: 21") && err.contains("right: 22"),
            "{err}"
        );
        assert!(
            !err.contains("PASS ") && !err.contains("... ok") && !err.contains("Finished "),
            "{err}"
        );
        let path = p
            .logs()
            .into_iter()
            .find(|f| err.contains(f.to_string_lossy().as_ref()))
            .unwrap();
        let raw = fs::read_to_string(&path).unwrap();
        assert!(
            raw.contains("bad") && (raw.contains("Summary") || raw.contains("test result: FAILED")),
            "{raw}"
        );
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            assert_eq!(fs::metadata(path).unwrap().permissions().mode() & 0o077, 0);
        }
    }
    let normal = p.run(&["test", "good"]);
    assert!(normal.status.success() && String::from_utf8_lossy(&normal.stdout).contains("test result: ok"));
}

#[test]
fn json_and_application_stdout_are_preserved() {
    let p = Project::new();
    let json = p.run(&["check", "--minimal", "--message-format=json"]);
    assert!(json.status.success(), "{json:?}");
    assert!(String::from_utf8_lossy(&json.stdout).contains("build-finished"));
    let run = Command::new(env!("CARGO_BIN_EXE_forge"))
        .current_dir(&p.0)
        .args(["run", "--offline", "--llvm", "--minimal", "--", "--minimal"])
        .env("FORGE_HOME", p.0.join("home"))
        .env("CARGO_TARGET_DIR", p.0.join("target"))
        .output()
        .unwrap();
    assert!(run.status.success(), "{run:?}");
    assert_eq!(String::from_utf8_lossy(&run.stdout).trim(), "--minimal");
    assert!(run.stderr.is_empty());
}
