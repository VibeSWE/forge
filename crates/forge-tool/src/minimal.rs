//! Opt-in build diagnostics. Re-enter the normal driver without the flag so
//! Cargo, plugins and the fast test runner all see their original arguments.
//! A private file keeps both streams ordered without buffering a build in RAM.

use crate::{child, front, noop_seal, private_tmp::PrivateDir};
use std::collections::VecDeque;
use std::fs::File;
use std::io::{self, BufRead, BufReader, Read};
use std::process::Command;

#[derive(Debug, PartialEq, Eq)]
pub(crate) enum Mode {
    Capture,
    KeepStdout,
}

fn requests_output(args: &[String]) -> bool {
    args.iter().enumerate().any(|(i, arg)| {
        if matches!(
            arg.as_str(),
            "-h" | "--help" | "-V" | "--version" | "--json" | "--unit-graph" | "--list"
        ) {
            return true;
        }
        let (flag, value) = arg
            .split_once('=')
            .unwrap_or_else(|| (arg, args.get(i + 1).map_or("", String::as_str)));
        matches!(flag, "--message-format" | "--format") && (value.starts_with("json") || value.starts_with("libtest-json"))
    })
}

pub(crate) fn take(args: &mut Vec<String>) -> Option<Mode> {
    let before = args.iter().take_while(|a| a.as_str() != "--");
    if !before.clone().any(|a| a == "--minimal") {
        return None;
    }
    // Resolve +toolchain and Cargo's global flags after removing the option,
    // even when --minimal is the first argument.
    let end = before.clone().count();
    let filtered: Vec<_> = before.filter(|a| *a != "--minimal").cloned().collect();
    let parsed = front::parse_cargo_args(&filtered);
    let command = parsed.subcommand.as_deref().unwrap_or("");
    let keep_stdout = matches!(command, "run" | "r");
    let build = front::kind_of(command) != front::Kind::Plain || matches!(command, "fmt" | "nextest" | "setup" | "cross");
    // Other subcommands may define their own --minimal. Never steal it.
    if !build && !matches!(command, "" | "help" | "metadata" | "tree" | "doctor" | "store" | "du") {
        return None;
    }
    let output_requested = requests_output(&filtered)
        || matches!(command, "test" | "t" | "bench") && requests_output(&args[end..])
        || command == "nextest" && parsed.cargo.get(parsed.subcommand_at + 1).is_some_and(|a| a == "list");
    args.splice(..end, filtered);
    if !build || output_requested {
        return None;
    }
    Some(if keep_stdout { Mode::KeepStdout } else { Mode::Capture })
}

pub(crate) fn run(args: &[String], mode: Mode) -> io::Result<i32> {
    let dir = PrivateDir::new("minimal")?;
    let log = dir.create_file("output.log")?;
    let mut cmd = Command::new(std::env::current_exe()?);
    if mode == Mode::Capture {
        cmd.stdout(log.try_clone()?);
    }
    cmd.args(args).stderr(log);
    let status = child::status(&mut cmd)?;
    drop(cmd);
    if status.success() {
        return Ok(0);
    }
    let code = child::exit_code(status);
    let path = dir.keep().join("output.log");
    eprintln!("exit={code}  raw={}", path.display());
    // Reading a log must never change the exit status of the underlying check.
    match File::open(&path).and_then(|file| diagnostics(BufReader::new(file))) {
        Ok(text) if !text.is_empty() => eprintln!("{text}"),
        Err(e) => eprintln!("forge: cannot read log: {e}"),
        _ => {}
    }
    Ok(code)
}

fn diagnostic(line: &str) -> bool {
    [
        "error:",
        "error[",
        "fatal:",
        "FAIL ",
        "TIMEOUT ",
        "FAILED ",
        "panic:",
        "thread '",
        "assertion ",
        "Diff in ",
        "forge test --fast:",
        "xtask error:",
    ]
    .iter()
    .any(|prefix| line.starts_with(prefix))
        || line.ends_with("... FAILED")
        || line.contains(": error[")
        || line.contains(": error:")
}

fn diagnostics(mut reader: impl BufRead) -> io::Result<String> {
    const LIMIT: usize = 1200;
    let mut messages = Vec::new();
    let mut tail = VecDeque::new();
    let mut summary = None;
    let mut buf = Vec::new();
    let mut context = 0;
    let mut reason = false;
    loop {
        // Bound an individual line too (large generated source, binary test output).
        buf.clear();
        if reader.by_ref().take(16 * 1024).read_until(b'\n', &mut buf)? == 0 {
            break;
        }
        if !buf.ends_with(b"\n") {
            reader.skip_until(b'\n')?;
        }
        let clean = noop_seal::strip_ansi_csi(&String::from_utf8_lossy(&buf));
        let line: String = clean.trim().chars().filter(|c| !c.is_control()).take(320).collect();
        if line.is_empty() {
            continue;
        }
        if ["error: could not compile", "error: test failed", "test result: FAILED"]
            .iter()
            .any(|s| line.starts_with(s))
        {
            summary = Some(line);
            continue;
        }
        if [
            "Compiling ",
            "Checking ",
            "Finished ",
            "Running ",
            "Starting ",
            "PASS ",
            "warning:",
            "Summary ",
            "test result: ok",
        ]
        .iter()
        .any(|s| line.starts_with(s))
            || line.ends_with("... ok")
            || line.chars().all(|c| c == '-' || c == '.')
        {
            context = 0;
            reason = false;
            continue;
        }
        if tail.len() == 3 {
            tail.pop_front();
        }
        tail.push_back(line.clone());
        // Cargo and libtest put the actual reason on the following line.
        if line == "Caused by:" {
            reason = true;
            continue;
        }
        if diagnostic(&line) {
            context = 6;
        } else if !reason {
            if context == 0 {
                continue;
            }
            context -= 1;
            if !["-->", ":::", "left:", "right:", "help:", "= help:"]
                .iter()
                .any(|s| line.starts_with(s))
                && !(line.starts_with('|') && line.contains("expected "))
            {
                continue;
            }
        }
        reason = line.contains("panicked at ") && line.ends_with(':');
        if !messages.contains(&line) {
            messages.push(line);
        }
        if messages.len() == 24 {
            break;
        }
    }
    if messages.is_empty() {
        if let Some(line) = summary {
            messages.push(line);
        } else {
            messages.extend(tail);
        }
    }
    let mut text = messages.join("\n");
    if text.len() > LIMIT || messages.len() >= 24 {
        text.truncate(text.floor_char_boundary(LIMIT - 20));
        text.push_str("\n… see full log");
    }
    Ok(text)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn plan(argv: &[&str]) -> (Option<Mode>, Vec<String>) {
        let mut args: Vec<_> = argv.iter().map(|s| s.to_string()).collect();
        (take(&mut args), args)
    }

    #[test]
    fn removes_only_driver_flags() {
        let (mode, args) = plan(&["+nightly", "--minimal", "test", "--fast", "--minimal", "--", "--minimal"]);
        assert_eq!(mode, Some(Mode::Capture));
        assert_eq!(args, ["+nightly", "test", "--fast", "--", "--minimal"]);
        assert_eq!(plan(&["--minimal", "+nightly", "check"]).0, Some(Mode::Capture));
        let (mode, args) = plan(&["run", "--minimal", "--", "--list"]);
        assert_eq!(mode, Some(Mode::KeepStdout));
        assert_eq!(args, ["run", "--", "--list"]);
        for input in [
            &["run", "--", "--minimal"][..],
            &["plugin", "--minimal"],
            &["check", "--quiet"],
        ] {
            let (mode, args) = plan(input);
            assert_eq!(mode, None);
            assert_eq!(args, input);
        }
    }

    #[test]
    fn output_requests_still_have_output() {
        for input in [
            &["--minimal", "--help"][..],
            &["--minimal", "test", "--fast", "--list"],
            &["--minimal", "test", "--", "--list"],
            &["--minimal", "test", "--", "--format=json"],
            &["--minimal", "test", "--", "--format", "json"],
            &["--minimal", "nextest", "run", "--message-format=libtest-json"],
            &["--minimal", "nextest", "list"],
            &["--minimal", "+nightly", "nextest", "list"],
            &["--minimal", "build", "--message-format=json-render-diagnostics"],
            &["--minimal", "check", "--message-format", "json"],
            &["--minimal", "metadata", "--format-version", "1"],
        ] {
            let (mode, args) = plan(input);
            assert_eq!(mode, None, "{input:?}");
            assert_eq!(args, &input[1..]);
        }
    }

    #[test]
    fn keeps_errors_locations_and_assertions() {
        let log = b"  Checking crate\nwarning: unused\n --> skipped.rs:7\n\x1b[31merror[E0502]\x1b[0m: bad borrow\n --> src/lib.rs:3:9\nerror: could not compile crate\n";
        assert_eq!(diagnostics(&log[..]).unwrap(), "error[E0502]: bad borrow\n--> src/lib.rs:3:9");
        let log = b"PASS [0s] good\nFAIL [1s] bad\nthread 'bad' panicked at src/lib.rs:5:3\n left: 1\n right: 2\nSummary [1s] 2 tests run\nFAIL [1s] bad\n";
        assert_eq!(
            diagnostics(&log[..]).unwrap(),
            "FAIL [1s] bad\nthread 'bad' panicked at src/lib.rs:5:3\nleft: 1\nright: 2"
        );
        let log = b"thread 'x' panicked at src/lib.rs:8:2:\nexpected a widget\nstack backtrace:\n...\n";
        assert_eq!(
            diagnostics(&log[..]).unwrap(),
            "thread 'x' panicked at src/lib.rs:8:2:\nexpected a widget"
        );
        let log = b"error: failed to load manifest\n\nCaused by:\n  No such file or directory\n";
        assert_eq!(
            diagnostics(&log[..]).unwrap(),
            "error: failed to load manifest\nNo such file or directory"
        );
    }

    #[test]
    fn unknown_failures_and_arbitrary_bytes_are_bounded() {
        let log = b"Compiling noisy\nnot enough disk space\n";
        assert_eq!(diagnostics(&log[..]).unwrap(), "not enough disk space");
        let mut bytes = vec![0xff; 200_000];
        bytes.extend_from_slice(b"\nerror: root cause\n");
        for i in 0..30 {
            bytes.extend_from_slice(format!("error: {i} {}\n", "🙂".repeat(150)).as_bytes());
        }
        let text = diagnostics(&bytes[..]).unwrap();
        assert!(text.starts_with("error: root cause"));
        assert!(text.len() <= 1200 && text.ends_with("see full log"));
    }
}
