//! `forge watch`: run forge commands again when the sources change.
//!
//! ```text
//! forge watch [-x CMD]... [-s SHELL]... [-w PATH]... [-i GLOB]...
//!             [--debounce-ms N] [--clear] [--postpone] [--once] [--poll] [-- FORGE ARGS]
//! ```
//!
//! What changed is decided by comparing two snapshots of the watched trees
//! (the modification time and size of every file that is not ignored).
//! The operating system only says *when* to look: FSEvents on macOS,
//! inotify on Linux, and ReadDirectoryChangesW on Windows wake the loop,
//! so an idle watch costs nothing, and a rare timed scan makes up for an
//! event that was lost. Elsewhere, and
//! with `--poll`, the trees are scanned on a timer that slows down on big
//! trees to stay under a few percent of one core.
//!
//! A change stops the command that is running (SIGTERM to its process
//! group, see `child.rs`) and starts the chain again from its first step.
//! A command that ends takes what it left running with it, in the same
//! way, before the next one starts.

use std::borrow::Cow;
use std::collections::{BTreeSet, HashMap, HashSet};
use std::fs;
use std::io::IsTerminal;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant, SystemTime};

use crate::child;

/// How long a stopped command gets to end after SIGTERM.
const STOP_GRACE: Duration = Duration::from_secs(3);

const HELP: &str = "\
forge watch: run forge commands again when the sources change

usage: forge watch [options] [-- <forge args>]
  -x, --exec <CMD>       forge command to run (default: check); several run in order and
                         stop at the first that fails: -x check -x test -x \"run -- --port 1\"
  -s, --shell <CMD>      shell command to run, in order with the -x ones
  -w, --watch <PATH>     file or directory to watch (default: the workspace)
  -i, --ignore <GLOB>    ignore these paths, like a .gitignore line: \"*.snap\", docs, gen/**
      --debounce-ms <N>  run once nothing changed for N ms (default 150)
  -c, --clear            clear the screen before each run
      --postpone         wait for the first change before the first run
      --once             stop after the first complete run, with its exit code
      --poll             scan on a timer instead of FSEvents / inotify / ReadDirectoryChangesW
      --no-vcs-ignores   do not read the .gitignore of the watched directories
  -- <forge args>        one more command, given as is: forge watch -- test -p app -- --nocapture

always ignored: target directories (anything with a CACHEDIR.TAG), .git, .hg, .svn, .jj,
.forge, node_modules, and the temporary files of editors. A command that writes into the
watched tree (a report, generated code) starts itself again: ignore what it writes with -i.";

/// One command of the chain.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Step {
    /// `forge <args>`.
    Forge(Vec<String>),
    /// `sh -c <text>`.
    Shell(String),
}

impl Step {
    fn label(&self) -> String {
        match self {
            Step::Forge(args) => format!("forge {}", args.join(" ")),
            Step::Shell(text) => text.clone(),
        }
    }

    fn command(&self, forge: &Path) -> Command {
        let mut cmd = match self {
            Step::Forge(args) => {
                let mut cmd = Command::new(forge);
                cmd.args(args);
                cmd
            }
            Step::Shell(text) => {
                let (shell, flag) = if cfg!(windows) { ("cmd", "/C") } else { ("sh", "-c") };
                let mut cmd = Command::new(shell);
                cmd.args([flag, text]);
                cmd
            }
        };
        // It leads its own group (`child::Group`), in the background: it
        // cannot read the terminal.
        cmd.stdin(Stdio::null());
        cmd
    }
}

#[derive(Debug, PartialEq, Eq)]
pub struct Options {
    pub steps: Vec<Step>,
    pub roots: Vec<PathBuf>,
    pub ignores: Vec<String>,
    pub debounce: Duration,
    pub clear: bool,
    pub postpone: bool,
    pub once: bool,
    pub poll: bool,
    pub vcs_ignores: bool,
    pub help: bool,
}

/// Splits a command like a shell does: blanks separate words, quotes and
/// backslashes keep them.
pub fn split_words(text: &str) -> Result<Vec<String>, String> {
    let mut words = Vec::new();
    let mut word = String::new();
    let mut started = false;
    let mut chars = text.chars();
    while let Some(c) = chars.next() {
        match c {
            '\'' => {
                started = true;
                loop {
                    match chars.next() {
                        Some('\'') => break,
                        Some(c) => word.push(c),
                        None => return Err(format!("unbalanced ' in `{text}`")),
                    }
                }
            }
            '"' => {
                started = true;
                loop {
                    match chars.next() {
                        Some('"') => break,
                        Some('\\') => match chars.next() {
                            Some(c @ ('"' | '\\' | '$' | '`')) => word.push(c),
                            Some(c) => word.extend(['\\', c]),
                            None => return Err(format!("unbalanced \" in `{text}`")),
                        },
                        Some(c) => word.push(c),
                        None => return Err(format!("unbalanced \" in `{text}`")),
                    }
                }
            }
            '\\' => {
                started = true;
                word.push(chars.next().ok_or_else(|| format!("`{text}` ends with a backslash"))?);
            }
            c if c.is_whitespace() => {
                if started {
                    words.push(std::mem::take(&mut word));
                    started = false;
                }
            }
            c => {
                started = true;
                word.push(c);
            }
        }
    }
    if started {
        words.push(word);
    }
    Ok(words)
}

/// The option an argument names and the value attached to it:
/// `--flag value`, `--flag=value`, `-f value` and `-fvalue`.
fn split_flag(arg: &str) -> (&str, Option<&str>) {
    match arg.split_once('=') {
        Some((flag, value)) if flag.starts_with("--") => (flag, Some(value)),
        _ if arg.len() > 2 && arg.is_char_boundary(2) && arg.starts_with('-') && !arg.starts_with("--") => (&arg[..2], Some(&arg[2..])),
        _ => (arg, None),
    }
}

/// Whether `parse` reads `arg` as one of its own options, or as the `--`
/// that ends them.
fn is_watch_option(arg: &str) -> bool {
    matches!(
        split_flag(arg).0,
        "--" | "-x" | "--exec" | "-s" | "--shell" | "-w" | "--watch" | "-i" | "--ignore" | "--debounce-ms" | "-c" | "--clear" | "--postpone" | "--once" | "--poll" | "--no-vcs-ignores" | "-h" | "--help"
    )
}

pub fn parse(args: &[String]) -> Result<Options, String> {
    let mut o = Options {
        steps: Vec::new(),
        roots: Vec::new(),
        ignores: Vec::new(),
        debounce: Duration::from_millis(150),
        clear: false,
        postpone: false,
        once: false,
        poll: std::env::var_os("FORGE_WATCH_POLL").is_some_and(|v| v != "0"),
        vcs_ignores: true,
        help: false,
    };
    let mut i = 0;
    while i < args.len() {
        let arg = args[i].as_str();
        i += 1;
        if arg == "--" {
            if i < args.len() {
                o.steps.push(Step::Forge(args[i..].to_vec()));
            }
            break;
        }
        let (flag, attached) = split_flag(arg);
        let attached = attached.map(str::to_string);
        let mut value = || match attached.clone() {
            Some(value) => Ok(value),
            None => {
                // An option of forge watch is not a value: `-w --once` names
                // no root and must not turn --once off. Anything else is,
                // even when it starts with `-` (`-x --version` runs
                // `forge --version`), and the attached form (`-w=--once`,
                // `-w--once`) names any value.
                match args.get(i) {
                    Some(next) if is_watch_option(next) => Err(format!("{flag} needs a value: `{next}` is an option of forge watch")),
                    Some(next) => {
                        i += 1;
                        Ok(next.clone())
                    }
                    None => Err(format!("{flag} needs a value")),
                }
            }
        };
        match flag {
            "-x" | "--exec" => {
                let words = split_words(&value()?)?;
                if words.is_empty() {
                    return Err("-x needs a command".into());
                }
                // `-x "cargo test"` and `-x "forge test"`, out of habit.
                let skip = matches!(words[0].as_str(), "cargo" | "forge") as usize;
                o.steps.push(Step::Forge(words[skip..].to_vec()));
            }
            "-s" | "--shell" => o.steps.push(Step::Shell(value()?)),
            "-w" | "--watch" => o.roots.push(PathBuf::from(value()?)),
            "-i" | "--ignore" => o.ignores.push(value()?),
            "--debounce-ms" => {
                let text = value()?;
                o.debounce = Duration::from_millis(text.parse().map_err(|_| format!("--debounce-ms: `{text}` is not a number of milliseconds"))?);
            }
            "-c" | "--clear" if attached.is_none() => o.clear = true,
            "--postpone" if attached.is_none() => o.postpone = true,
            "--once" if attached.is_none() => o.once = true,
            "--poll" if attached.is_none() => o.poll = true,
            "--no-vcs-ignores" if attached.is_none() => o.vcs_ignores = false,
            "-h" | "--help" if attached.is_none() => o.help = true,
            _ => return Err(format!("unknown option `{arg}` (see forge watch --help)")),
        }
    }
    if o.steps.is_empty() {
        o.steps.push(Step::Forge(vec!["check".into()]));
    }
    Ok(o)
}

// ---------------------------------------------------------------------
// What is ignored.

enum FailedMemo {
    Flat { bits: Vec<bool>, stride: usize },
    Sparse(HashSet<(usize, usize)>),
}

impl FailedMemo {
    fn new(pat_len: usize, text_len: usize) -> Self {
        let stride = text_len + 1;
        match pat_len.checked_add(1).and_then(|p| p.checked_mul(stride)) {
            Some(cells) if cells <= 65_536 => Self::Flat { bits: vec![false; cells], stride },
            _ => Self::Sparse(HashSet::new()),
        }
    }

    fn contains(&self, p: usize, t: usize) -> bool {
        match self {
            Self::Flat { bits, stride } => bits[p * stride + t],
            Self::Sparse(set) => set.contains(&(p, t)),
        }
    }

    fn insert(&mut self, p: usize, t: usize) {
        match self {
            Self::Flat { bits, stride } => bits[p * *stride + t] = true,
            Self::Sparse(set) => {
                set.insert((p, t));
            }
        }
    }
}

fn has_multiple_wildcard_runs(pattern: &[u8]) -> bool {
    let mut runs = 0u8;
    let mut prev_star = false;
    let mut i = 0;
    while i < pattern.len() {
        if pattern[i] == b'\\' {
            prev_star = false;
            i += 2;
            continue;
        }
        if pattern[i] == b'*' {
            if !prev_star {
                runs += 1;
                if runs >= 2 {
                    return true;
                }
                prev_star = true;
            }
        } else {
            prev_star = false;
        }
        i += 1;
    }
    false
}

/// Matches `text` against a glob: `?`, `*` (within a path component),
/// `**` (across them, as a whole path component, like a .gitignore) and
/// `[...]` classes with ranges, `[!...]` negation, `\` escapes and
/// `[:name:]` classes, as a .gitignore reads them.
pub fn glob(pattern: &[u8], text: &[u8]) -> bool {
    let pattern = collapse_stars(pattern);
    let pattern = pattern.as_ref();
    // Patterns with at most one wildcard run never backtrack exponentially;
    // skip memoization overhead on common globs like `*.rs`.
    if !has_multiple_wildcard_runs(pattern) {
        return glob_plain(pattern, text);
    }
    let mut failed = FailedMemo::new(pattern.len(), text.len());
    glob_in(pattern, text, &mut failed)
}

/// A run of stars is `**` only where a .gitignore makes it one: as a whole
/// path component (at the start or after a `/`, and at the end or before
/// one). Anywhere else it matches like one `*`, so `a**b` stays within a
/// component and `***` is not `**` followed by `*`.
fn collapse_stars(pattern: &[u8]) -> Cow<'_, [u8]> {
    let mut out: Option<Vec<u8>> = None;
    let mut i = 0;
    while i < pattern.len() {
        if pattern[i] == b'\\' {
            if let Some(out) = &mut out {
                out.extend_from_slice(&pattern[i..(i + 2).min(pattern.len())]);
            }
            i += 2;
            continue;
        }
        if pattern[i] != b'*' {
            if let Some(out) = &mut out {
                out.push(pattern[i]);
            }
            i += 1;
            continue;
        }
        let start = i;
        while i < pattern.len() && pattern[i] == b'*' {
            i += 1;
        }
        let component = (start == 0 || pattern[start - 1] == b'/') && (i == pattern.len() || pattern[i] == b'/');
        let kept = if component { (i - start).min(2) } else { 1 };
        if kept == i - start {
            if let Some(out) = &mut out {
                out.extend_from_slice(&pattern[start..i]);
            }
        } else {
            let out = out.get_or_insert_with(|| pattern[..start].to_vec());
            out.extend(std::iter::repeat_n(b'*', kept));
        }
    }
    out.map_or(Cow::Borrowed(pattern), Cow::Owned)
}

/// One `[...]` class as git's wildmatch reads it: whether `c` is in it and
/// the pattern after its closing `]`. `None` for a class git cannot read (one
/// that never ends, or ends inside a `\` escape or a `[:name:]`): git matches
/// nothing with it, not a literal `[`.
fn class(rest: &[u8], c: u8) -> Option<(bool, &[u8])> {
    let (mut rest, negated) = match rest {
        [b'!' | b'^', rest @ ..] => (rest, true),
        rest => (rest, false),
    };
    let mut prev = 0;
    let mut found = false;
    loop {
        let (&one, after) = rest.split_first()?;
        rest = after;
        match one {
            // `\` quotes the next character, even a `]` or a `-`.
            b'\\' => {
                let (&literal, after) = rest.split_first()?;
                rest = after;
                found |= literal == c;
                prev = literal;
            }
            // A range: `a-z`, and its end may be quoted (`a-\]`).
            b'-' if prev != 0 && rest.first().is_some_and(|&b| b != b']') => {
                let (&first, after) = rest.split_first().unwrap();
                let (end, after) = if first == b'\\' { after.split_first().map(|(&end, after)| (end, after))? } else { (first, after) };
                rest = after;
                found |= prev <= c && c <= end;
                prev = 0;
            }
            // `[:name:]`: a named class. `[` then `:` without a closing `:]`
            // is an ordinary set holding `[`.
            b'[' if rest.first() == Some(&b':') => {
                let scan = &rest[1..];
                let close = scan.iter().position(|&b| b == b']')?;
                match scan[..close].strip_suffix(b":") {
                    Some(name) => {
                        rest = &scan[close + 1..];
                        found |= named_class(name, c)?;
                        prev = 0;
                    }
                    None => {
                        found |= c == b'[';
                        prev = b'[';
                    }
                }
            }
            _ => {
                found |= one == c;
                prev = one;
            }
        }
        match rest.first() {
            Some(b']') => return Some((found != negated, &rest[1..])),
            Some(_) => {}
            None => return None,
        }
    }
}

/// A `[:name:]` class, ASCII-only as in git's C locale. `None` for a name git
/// does not know: it makes the whole class match nothing.
fn named_class(name: &[u8], c: u8) -> Option<bool> {
    Some(match name {
        b"alnum" => c.is_ascii_alphanumeric(),
        b"alpha" => c.is_ascii_alphabetic(),
        b"blank" => c == b' ' || c == b'\t',
        b"cntrl" => c.is_ascii_control(),
        b"digit" => c.is_ascii_digit(),
        b"graph" => c.is_ascii_graphic(),
        b"lower" => c.is_ascii_lowercase(),
        b"print" => c.is_ascii_graphic() || c == b' ',
        b"punct" => c.is_ascii_punctuation(),
        // Git's own ASCII table: unlike C `isspace`, it leaves out \v and \f.
        b"space" => matches!(c, b' ' | b'\t' | b'\n' | b'\r'),
        b"upper" => c.is_ascii_uppercase(),
        b"xdigit" => c.is_ascii_hexdigit(),
        _ => return None,
    })
}

fn glob_plain(pattern: &[u8], text: &[u8]) -> bool {
    match pattern {
        [] => text.is_empty(),
        [b'*', b'*', b'/', rest @ ..] => glob_plain(rest, text) || text.iter().enumerate().any(|(i, &c)| c == b'/' && glob_plain(rest, &text[i + 1..])),
        [b'*', b'*', rest @ ..] => (0..=text.len()).any(|i| glob_plain(rest, &text[i..])),
        [b'*', rest @ ..] => (0..=text.len()).take_while(|&i| i == 0 || text[i - 1] != b'/').any(|i| glob_plain(rest, &text[i..])),
        [b'?', rest @ ..] => text.first().is_some_and(|&c| c != b'/') && glob_plain(rest, &text[1..]),
        [b'[', rest @ ..] => {
            let Some((&c, text)) = text.split_first() else { return false };
            class(rest, c).is_some_and(|(found, after)| found && c != b'/' && glob_plain(after, text))
        }
        [b'\\', literal, rest @ ..] | [literal, rest @ ..] => text.first() == Some(literal) && glob_plain(rest, &text[1..]),
    }
}

/// `glob`, remembering which (pattern, text) suffixes failed: each pair is
/// tried once, so `*a*a*a*b` against a long name is not exponential.
fn glob_in(pattern: &[u8], text: &[u8], failed: &mut FailedMemo) -> bool {
    if failed.contains(pattern.len(), text.len()) {
        return false;
    }
    let matched = match pattern {
        [] => text.is_empty(),
        [b'*', b'*', b'/', rest @ ..] => glob_in(rest, text, failed) || text.iter().enumerate().any(|(i, &c)| c == b'/' && glob_in(rest, &text[i + 1..], failed)),
        [b'*', b'*', rest @ ..] => (0..=text.len()).any(|i| glob_in(rest, &text[i..], failed)),
        [b'*', rest @ ..] => (0..=text.len()).take_while(|&i| i == 0 || text[i - 1] != b'/').any(|i| glob_in(rest, &text[i..], failed)),
        [b'?', rest @ ..] => text.first().is_some_and(|&c| c != b'/') && glob_in(rest, &text[1..], failed),
        [b'[', rest @ ..] => match text.split_first() {
            Some((&c, rest_text)) => class(rest, c).is_some_and(|(found, after)| found && c != b'/' && glob_in(after, rest_text, failed)),
            None => false,
        },
        [b'\\', literal, rest @ ..] | [literal, rest @ ..] => text.first() == Some(literal) && glob_in(rest, &text[1..], failed),
    };
    if !matched {
        failed.insert(pattern.len(), text.len());
    }
    matched
}

/// One line of a `.gitignore`, or one `-i`.
#[derive(Debug, Clone, PartialEq, Eq)]
struct Rule {
    glob: String,
    /// `!pattern`: what matches is watched after all.
    negated: bool,
    /// `pattern/`: directories only.
    dir_only: bool,
    /// A `/` in the pattern: matched against the whole path, not the name.
    anchored: bool,
}

impl Rule {
    fn parse(line: &str) -> Option<Rule> {
        // As in a .gitignore: spaces at the end do not count unless a
        // backslash quotes them (`name\ `), spaces at the start do, and
        // `\#` and `\!` start a name. The glob reads the backslashes.
        let mut line = line.strip_suffix('\r').unwrap_or(line);
        while let Some(rest) = line.strip_suffix(' ') {
            let backslashes = rest.len() - rest.trim_end_matches('\\').len();
            if backslashes % 2 == 1 {
                break;
            }
            line = rest;
        }
        if line.is_empty() || line.starts_with('#') {
            return None;
        }
        let (negated, line) = line.strip_prefix('!').map_or((false, line), |rest| (true, rest));
        let (dir_only, line) = line.strip_suffix('/').map_or((false, line), |rest| (true, rest));
        let anchored = line.contains('/');
        let glob = line.strip_prefix('/').unwrap_or(line).to_string();
        (!glob.is_empty()).then_some(Rule { glob, negated, dir_only, anchored })
    }

    fn matches(&self, rel: &str, name: &str, is_dir: bool) -> bool {
        (is_dir || !self.dir_only) && glob(self.glob.as_bytes(), if self.anchored { rel } else { name }.as_bytes())
    }
}

/// What an editor or a tool writes next to a file while saving it.
fn temporary(name: &str) -> bool {
    let swap = name.len() > 4 && name.as_bytes()[name.len() - 4..name.len() - 1] == *b".sw";
    name.ends_with('~')
        || name.starts_with(".#")
        || (name.starts_with('#') && name.ends_with('#'))
        || swap
        || [".tmp", ".temp", ".crswap", ".kate-swp", "___jb_tmp___", "___jb_old___"].iter().any(|s| name.ends_with(s))
        || name.starts_with(".goutputstream-")
        || matches!(name, ".DS_Store" | "4913")
}

/// The ignore rules of one watched root.
#[derive(Debug, Default)]
pub struct Ignore {
    rules: Vec<Rule>,
}

impl Ignore {
    /// `.gitignore` lines first, then the `-i` globs: the last rule that
    /// matches decides.
    pub fn new(gitignore: &str, custom: &[String]) -> Ignore {
        Ignore { rules: gitignore.lines().chain(custom.iter().map(String::as_str)).filter_map(Rule::parse).collect() }
    }

    /// `rel` is the path below the root, with `/` between its components;
    /// `name` is its last one.
    pub fn matches(&self, rel: &str, name: &str, is_dir: bool) -> bool {
        let builtin = if is_dir {
            matches!(name, ".git" | ".hg" | ".svn" | ".jj" | ".forge" | "node_modules") || rel == "target"
        } else {
            temporary(name)
        };
        builtin || self.rules.iter().rev().find(|rule| rule.matches(rel, name, is_dir)).is_some_and(|rule| !rule.negated)
    }
}

// ---------------------------------------------------------------------
// Snapshots.

/// What tells that a file changed.
type Stamp = (Option<SystemTime>, u64);

fn stamp(meta: &fs::Metadata) -> Stamp {
    (meta.modified().ok(), meta.len())
}

struct Root {
    /// Canonical: what FSEvents reports.
    path: PathBuf,
    ignore: Ignore,
}

impl Root {
    fn load_ignore(path: &Path, opts: &Options) -> Ignore {
        let gitignore = if opts.vcs_ignores { fs::read_to_string(path.join(".gitignore")).unwrap_or_default() } else { String::new() };
        Ignore::new(&gitignore, &opts.ignores)
    }
}

/// The state of the watched trees.
#[derive(Default)]
struct Scan {
    files: HashMap<PathBuf, Stamp>,
    /// Every directory that was read (and the roots that are files).
    dirs: Vec<PathBuf>,
    /// The directories that were skipped.
    pruned: Vec<PathBuf>,
}

fn scan(roots: &[Root]) -> Scan {
    let mut out = Scan::default();
    for root in roots {
        let Ok(meta) = fs::metadata(&root.path) else { continue };
        if !meta.is_dir() {
            out.files.insert(root.path.clone(), stamp(&meta));
            out.dirs.push(root.path.clone());
            continue;
        }
        let mut stack = vec![(root.path.clone(), String::new())];
        while let Some((dir, rel)) = stack.pop() {
            let Ok(entries) = fs::read_dir(&dir) else { continue };
            let (mut files, mut subdirs, mut pruned) = (Vec::new(), Vec::new(), Vec::new());
            let mut cache = false;
            for entry in entries.flatten() {
                let name = entry.file_name();
                let Some(name) = name.to_str() else { continue };
                // What cargo marks its target directories with.
                if name == "CACHEDIR.TAG" && !rel.is_empty() {
                    cache = true;
                    break;
                }
                let Ok(kind) = entry.file_type() else { continue };
                // A link to a file is that file; a link to a directory is
                // not followed (it can loop).
                let linked = if kind.is_symlink() {
                    match fs::metadata(entry.path()) {
                        Ok(meta) if meta.is_file() => Some(meta),
                        _ => continue,
                    }
                } else {
                    None
                };
                let is_dir = kind.is_dir();
                let below = if rel.is_empty() { name.to_string() } else { format!("{rel}/{name}") };
                if root.ignore.matches(&below, name, is_dir) {
                    if is_dir {
                        pruned.push(entry.path());
                    }
                } else if is_dir {
                    subdirs.push((entry.path(), below));
                } else if let Some(meta) = linked.or_else(|| entry.metadata().ok()) {
                    files.push((entry.path(), stamp(&meta)));
                }
            }
            if cache {
                out.pruned.push(dir);
                continue;
            }
            out.dirs.push(dir);
            out.files.extend(files);
            out.pruned.extend(pruned);
            stack.extend(subdirs);
        }
    }
    out
}

/// The files that are new, gone or different, sorted.
fn diff(old: &HashMap<PathBuf, Stamp>, new: &HashMap<PathBuf, Stamp>) -> Vec<PathBuf> {
    let mut changed: Vec<PathBuf> = new.iter().filter(|(path, stamp)| old.get(*path) != Some(stamp)).map(|(path, _)| path.clone()).collect();
    changed.extend(old.keys().filter(|path| !new.contains_key(*path)).cloned());
    changed.sort();
    changed
}

/// Collects changes until nothing changed for a while.
#[derive(Debug)]
pub struct Debounce {
    quiet: Duration,
    pending: BTreeSet<PathBuf>,
    last: Option<Instant>,
}

impl Debounce {
    pub fn new(quiet: Duration) -> Debounce {
        Debounce { quiet, pending: BTreeSet::new(), last: None }
    }

    pub fn add(&mut self, changed: Vec<PathBuf>, now: Instant) {
        if !changed.is_empty() {
            self.pending.extend(changed);
            self.last = Some(now);
        }
    }

    /// How long until the pending changes are due, if there are any.
    pub fn remaining(&self, now: Instant) -> Option<Duration> {
        self.last.map(|last| (last + self.quiet).saturating_duration_since(now))
    }

    /// The pending changes, once they are due.
    pub fn take_ready(&mut self, now: Instant) -> Option<Vec<PathBuf>> {
        if self.remaining(now)? > Duration::ZERO {
            return None;
        }
        self.last = None;
        Some(std::mem::take(&mut self.pending).into_iter().collect())
    }
}

// ---------------------------------------------------------------------
// What says when to look.

#[cfg(target_os = "macos")]
mod fsevents {
    //! A stream of FSEvents, used as a wake-up call only.

    use std::ffi::{CStr, OsStr, c_char, c_void};
    use std::os::unix::ffi::OsStrExt;
    use std::path::{Path, PathBuf};
    use std::sync::{Arc, Condvar, Mutex, PoisonError, RwLock};
    use std::time::Duration;

    #[repr(C)]
    struct Context {
        version: isize,
        info: *mut c_void,
        retain: Option<extern "C" fn(info: *const c_void) -> *const c_void>,
        release: Option<extern "C" fn(info: *const c_void)>,
        copy_description: *const c_void,
    }

    #[repr(C)]
    struct Opaque {
        _private: [u8; 0],
    }

    type Callback = extern "C" fn(stream: *const c_void, info: *mut c_void, count: usize, paths: *mut c_void, flags: *const u32, ids: *const u64);

    /// What the stream needs of CoreServices (FSEvents and the
    /// CoreFoundation it re-exports), found when a stream is made: the
    /// framework is not linked, so that the processes that never watch
    /// (every rustc wrapper) do not load it at startup (see
    /// `crate::framework`).
    #[derive(Clone, Copy)]
    struct Api {
        type_array_callbacks: *const Opaque,
        string_create_with_bytes: unsafe extern "C" fn(allocator: *const c_void, bytes: *const u8, len: isize, encoding: u32, external: u8) -> *const c_void,
        array_create: unsafe extern "C" fn(allocator: *const c_void, values: *const *const c_void, count: isize, callbacks: *const Opaque) -> *const c_void,
        release: unsafe extern "C" fn(object: *const c_void),
        stream_create: unsafe extern "C" fn(allocator: *const c_void, callback: Callback, context: *const Context, paths: *const c_void, since: u64, latency: f64, flags: u32) -> *mut c_void,
        stream_set_dispatch_queue: unsafe extern "C" fn(stream: *mut c_void, queue: *mut c_void),
        stream_start: unsafe extern "C" fn(stream: *mut c_void) -> u8,
        stream_stop: unsafe extern "C" fn(stream: *mut c_void),
        stream_invalidate: unsafe extern "C" fn(stream: *mut c_void),
        stream_release: unsafe extern "C" fn(stream: *mut c_void),
    }

    impl Api {
        fn load() -> Option<Api> {
            let lib = crate::framework::Framework::open(c"/System/Library/Frameworks/CoreServices.framework/CoreServices")?;
            // SAFETY: each symbol with the type of its C declaration.
            unsafe {
                Some(Api {
                    type_array_callbacks: lib.symbol(c"kCFTypeArrayCallBacks")?,
                    string_create_with_bytes: lib.symbol(c"CFStringCreateWithBytes")?,
                    array_create: lib.symbol(c"CFArrayCreate")?,
                    release: lib.symbol(c"CFRelease")?,
                    stream_create: lib.symbol(c"FSEventStreamCreate")?,
                    stream_set_dispatch_queue: lib.symbol(c"FSEventStreamSetDispatchQueue")?,
                    stream_start: lib.symbol(c"FSEventStreamStart")?,
                    stream_stop: lib.symbol(c"FSEventStreamStop")?,
                    stream_invalidate: lib.symbol(c"FSEventStreamInvalidate")?,
                    stream_release: lib.symbol(c"FSEventStreamRelease")?,
                })
            }
        }
    }

    unsafe extern "C" {
        fn dispatch_queue_create(label: *const c_char, attributes: *const c_void) -> *mut c_void;
        fn dispatch_release(object: *mut c_void);
    }

    const UTF8: u32 = 0x0800_0100;
    const SINCE_NOW: u64 = u64::MAX;
    /// `kFSEventStreamCreateFlagNoDefer | kFSEventStreamCreateFlagFileEvents`.
    const FLAGS: u32 = 0x2 | 0x10;

    struct Shared {
        woken: Mutex<bool>,
        wake: Condvar,
        /// Events below these directories do not count.
        pruned: RwLock<Vec<PathBuf>>,
    }

    pub struct Stream {
        api: Api,
        stream: *mut c_void,
        queue: *mut c_void,
        shared: Arc<Shared>,
    }

    /// The stream takes a reference to the `Shared` it calls back with...
    extern "C" fn retain_shared(info: *const c_void) -> *const c_void {
        // SAFETY: `info` is the `Arc<Shared>` of `Stream::new`, alive: its
        // caller holds a reference.
        unsafe { Arc::increment_strong_count(info as *const Shared) };
        info
    }

    /// ... and gives it back when it is freed: nothing is leaked, and
    /// nothing is freed under a callback that still runs.
    extern "C" fn release_shared(info: *const c_void) {
        // SAFETY: gives back one reference `retain_shared` took.
        unsafe { Arc::decrement_strong_count(info as *const Shared) };
    }

    extern "C" fn on_events(_stream: *const c_void, info: *mut c_void, count: usize, paths: *mut c_void, _flags: *const u32, _ids: *const u64) {
        // SAFETY: `info` is the `Shared` the stream holds a reference to
        // (`retain_shared`); without
        // `kFSEventStreamCreateFlagUseCFTypes`, `paths` is `count` C strings.
        let shared = unsafe { &*(info as *const Shared) };
        let paths = unsafe { std::slice::from_raw_parts(paths as *const *const c_char, count) };
        let pruned = shared.pruned.read().unwrap_or_else(PoisonError::into_inner);
        let counts = paths.iter().any(|&path| {
            let path = Path::new(OsStr::from_bytes(unsafe { CStr::from_ptr(path) }.to_bytes()));
            !pruned.iter().any(|dir| path.starts_with(dir))
        });
        if counts {
            *shared.woken.lock().unwrap_or_else(PoisonError::into_inner) = true;
            shared.wake.notify_all();
        }
    }

    impl Stream {
        /// Watches the directories `dirs` and everything below them.
        pub fn new(dirs: &[PathBuf]) -> Option<Stream> {
            let api = Api::load()?;
            let shared = Arc::new(Shared { woken: Mutex::new(false), wake: Condvar::new(), pruned: RwLock::new(Vec::new()) });
            // SAFETY: plain CoreFoundation calls; every object created here
            // is released, and the stream keeps what it needs.
            unsafe {
                let strings: Vec<*const c_void> =
                    dirs.iter().map(|dir| dir.as_os_str().as_bytes()).map(|bytes| (api.string_create_with_bytes)(std::ptr::null(), bytes.as_ptr(), bytes.len() as isize, UTF8, 0)).collect();
                if strings.iter().any(|s| s.is_null()) || strings.is_empty() {
                    strings.iter().filter(|s| !s.is_null()).for_each(|&s| (api.release)(s));
                    return None;
                }
                let array = (api.array_create)(std::ptr::null(), strings.as_ptr(), strings.len() as isize, api.type_array_callbacks);
                strings.iter().for_each(|&s| (api.release)(s));
                if array.is_null() {
                    return None;
                }
                // The callback may still run while the stream is torn
                // down: the stream has its own reference to the state,
                // taken and given back through the context's callbacks.
                let info = Arc::as_ptr(&shared) as *mut c_void;
                let context = Context { version: 0, info, retain: Some(retain_shared), release: Some(release_shared), copy_description: std::ptr::null() };
                let stream = (api.stream_create)(std::ptr::null(), on_events, &context, array, SINCE_NOW, 0.02, FLAGS);
                (api.release)(array);
                if stream.is_null() {
                    return None;
                }
                let queue = dispatch_queue_create(c"forge.watch".as_ptr(), std::ptr::null());
                (api.stream_set_dispatch_queue)(stream, queue);
                if (api.stream_start)(stream) == 0 {
                    (api.stream_invalidate)(stream);
                    (api.stream_release)(stream);
                    dispatch_release(queue);
                    return None;
                }
                Some(Stream { api, stream, queue, shared })
            }
        }

        pub fn set_pruned(&self, pruned: &[PathBuf]) {
            let mut current = self.shared.pruned.write().unwrap_or_else(PoisonError::into_inner);
            if *current != pruned {
                *current = pruned.to_vec();
            }
        }

        /// Whether something changed, now or within `timeout`.
        pub fn wait(&self, timeout: Duration) -> bool {
            let mut woken = self.shared.woken.lock().unwrap_or_else(PoisonError::into_inner);
            if !*woken {
                woken = self.shared.wake.wait_timeout(woken, timeout).unwrap_or_else(PoisonError::into_inner).0;
            }
            std::mem::take(&mut *woken)
        }
    }

    impl Drop for Stream {
        fn drop(&mut self) {
            // SAFETY: the stream and its queue were created in `new`.
            unsafe {
                (self.api.stream_stop)(self.stream);
                (self.api.stream_invalidate)(self.stream);
                (self.api.stream_release)(self.stream);
                dispatch_release(self.queue);
            }
        }
    }

    #[cfg(test)]
    mod tests {
        use super::*;
        use std::time::Instant;

        /// Every symbol of CoreServices resolves: a typo in one name would
        /// make `Api::load` return `None`, and `forge watch` would fall back
        /// to polling without a word.
        #[test]
        fn core_services_symbols_all_resolve() {
            assert!(Api::load().is_some(), "CoreServices or one of its FSEvents symbols did not load");
        }

        /// The stream holds its callback's state while it lives, and no
        /// longer.
        #[test]
        fn a_stream_gives_back_what_it_holds() {
            let dir = crate::private_tmp::PrivateDir::new("watch-fsevents").unwrap();
            let Some(stream) = Stream::new(&[dir.path().canonicalize().unwrap()]) else {
                eprintln!("no FSEvents here");
                return;
            };
            let shared = stream.shared.clone();
            // This one, the stream's handle, and the system's.
            assert_eq!(Arc::strong_count(&shared), 3);
            drop(stream);
            let deadline = Instant::now() + Duration::from_secs(20);
            while Arc::strong_count(&shared) > 1 {
                assert!(Instant::now() < deadline, "{} references are left", Arc::strong_count(&shared));
                std::thread::sleep(Duration::from_millis(5));
            }
        }
    }
}

#[cfg(target_os = "linux")]
mod inotify {
    //! An inotify descriptor, used as a wake-up call only.

    use std::collections::{HashMap, HashSet};
    use std::ffi::CString;
    use std::os::fd::{AsRawFd, FromRawFd, OwnedFd};
    use std::os::unix::ffi::OsStrExt;
    use std::path::PathBuf;
    use std::time::Duration;

    const MASK: u32 = libc::IN_MODIFY | libc::IN_CLOSE_WRITE | libc::IN_CREATE | libc::IN_DELETE | libc::IN_MOVED_FROM | libc::IN_MOVED_TO | libc::IN_DELETE_SELF | libc::IN_MOVE_SELF;

    pub struct Watches {
        fd: OwnedFd,
        /// The watch descriptor of every directory that is watched.
        watched: HashMap<PathBuf, i32>,
    }

    impl Watches {
        pub fn new() -> Option<Watches> {
            // SAFETY: a new descriptor, owned from here on.
            let fd = unsafe { libc::inotify_init1(libc::IN_NONBLOCK | libc::IN_CLOEXEC) };
            (fd >= 0).then(|| Watches { fd: unsafe { OwnedFd::from_raw_fd(fd) }, watched: HashMap::new() })
        }

        /// Watches the directories of `dirs`, and only them: one that is
        /// no longer there (gone, or ignored now) is no longer watched.
        /// Watching one again changes nothing. False when the kernel
        /// refuses (`fs.inotify.max_user_watches`).
        pub fn watch(&mut self, dirs: &[PathBuf]) -> bool {
            let mut watched = HashMap::with_capacity(dirs.len());
            for dir in dirs {
                let Ok(path) = CString::new(dir.as_os_str().as_bytes()) else { continue };
                // SAFETY: `path` is a C string that outlives the call.
                let descriptor = unsafe { libc::inotify_add_watch(self.fd.as_raw_fd(), path.as_ptr(), MASK) };
                if descriptor >= 0 {
                    watched.insert(dir.clone(), descriptor);
                } else if std::io::Error::last_os_error().raw_os_error() == Some(libc::ENOSPC) {
                    // (A directory that just went away is not a refusal.)
                    return false;
                }
            }
            // A directory that was renamed keeps its descriptor under its
            // new name: only the descriptors nothing has anymore go. The
            // kernel already forgot the ones of deleted directories, and
            // says so here, harmlessly.
            let live: HashSet<i32> = watched.values().copied().collect();
            for descriptor in self.watched.values().filter(|descriptor| !live.contains(descriptor)) {
                // SAFETY: a descriptor `inotify_add_watch` returned for this instance.
                unsafe { libc::inotify_rm_watch(self.fd.as_raw_fd(), *descriptor) };
            }
            self.watched = watched;
            true
        }

        /// How many directories the kernel watches for this instance.
        #[cfg(test)]
        pub fn kernel_count(&self) -> usize {
            let info = std::fs::read_to_string(format!("/proc/self/fdinfo/{}", self.fd.as_raw_fd())).unwrap();
            info.lines().filter(|line| line.starts_with("inotify ")).count()
        }

        /// Whether something changed, now or within `timeout`.
        pub fn wait(&self, timeout: Duration) -> bool {
            let mut poll = libc::pollfd { fd: self.fd.as_raw_fd(), events: libc::POLLIN, revents: 0 };
            let millis = timeout.as_millis().min(i32::MAX as u128) as i32;
            // SAFETY: one valid `pollfd`.
            if unsafe { libc::poll(&mut poll, 1, millis) } <= 0 {
                return false;
            }
            // The events only say that something happened: drop them.
            let mut buffer = [0u8; 4096];
            // SAFETY: reads at most the buffer's length; the descriptor does not block.
            while unsafe { libc::read(self.fd.as_raw_fd(), buffer.as_mut_ptr().cast(), buffer.len()) } > 0 {}
            true
        }
    }
}

#[cfg(windows)]
mod dirchanges {
    //! `ReadDirectoryChangesW` on every watched tree, used as a wake-up
    //! call only. Overlapped reads signal an event each: waiting on them
    //! needs no thread.

    use std::cell::Cell;
    use std::ffi::{OsString, c_void};
    use std::fs;
    use std::os::windows::ffi::OsStringExt;
    use std::os::windows::fs::OpenOptionsExt;
    use std::os::windows::io::{AsRawHandle, FromRawHandle, OwnedHandle};
    use std::path::{Path, PathBuf};
    use std::time::{Duration, Instant};

    #[repr(C)]
    struct Overlapped {
        internal: usize,
        internal_high: usize,
        offset: u32,
        offset_high: u32,
        event: *mut c_void,
    }

    unsafe extern "system" {
        fn CreateEventW(attributes: *const c_void, manual_reset: i32, initial_state: i32, name: *const u16) -> *mut c_void;
        fn ResetEvent(event: *mut c_void) -> i32;
        fn ReadDirectoryChangesW(
            directory: *mut c_void, buffer: *mut c_void, length: u32, watch_subtree: i32, filter: u32,
            returned: *mut u32, overlapped: *mut Overlapped, completion: *const c_void,
        ) -> i32;
        fn GetOverlappedResult(file: *mut c_void, overlapped: *mut Overlapped, transferred: *mut u32, wait: i32) -> i32;
        fn CancelIoEx(file: *mut c_void, overlapped: *mut Overlapped) -> i32;
        fn WaitForMultipleObjects(count: u32, handles: *const *mut c_void, wait_all: i32, millis: u32) -> u32;
    }

    const FILE_LIST_DIRECTORY: u32 = 0x0001;
    const FILE_FLAG_BACKUP_SEMANTICS: u32 = 0x0200_0000;
    const FILE_FLAG_OVERLAPPED: u32 = 0x4000_0000;
    /// Names (files and directories), sizes, writes and creations.
    const FILTER: u32 = 0x0001 | 0x0002 | 0x0008 | 0x0010 | 0x0040;
    const WAIT_TIMEOUT: u32 = 258;
    const MAXIMUM_WAIT_OBJECTS: usize = 64;
    const ERROR_IO_INCOMPLETE: i32 = 996;
    /// What one read can return; the most a network share takes.
    const BUFFER_WORDS: usize = 16 * 1024;

    /// One tree: the directory, and the read in flight on it. The kernel
    /// writes to `overlapped` and `buffer` until the read completes or is
    /// cancelled, so they are on the heap, owned through raw pointers.
    struct Watch {
        dir: fs::File,
        path: PathBuf,
        event: OwnedHandle,
        overlapped: *mut Overlapped,
        buffer: *mut [u32; BUFFER_WORDS],
        armed: Cell<bool>,
    }

    impl Watch {
        fn new(path: &Path) -> Option<Watch> {
            let dir = fs::File::options()
                .access_mode(FILE_LIST_DIRECTORY)
                .custom_flags(FILE_FLAG_BACKUP_SEMANTICS | FILE_FLAG_OVERLAPPED)
                .open(path)
                .ok()?;
            // SAFETY: a new manual-reset event, owned from here on.
            let event = unsafe { CreateEventW(std::ptr::null(), 1, 0, std::ptr::null()) };
            if event.is_null() {
                return None;
            }
            let event = unsafe { OwnedHandle::from_raw_handle(event) };
            let overlapped = Box::into_raw(Box::new(Overlapped { internal: 0, internal_high: 0, offset: 0, offset_high: 0, event: event.as_raw_handle() }));
            let buffer = Box::into_raw(Box::new([0u32; BUFFER_WORDS]));
            let watch = Watch { dir, path: path.to_path_buf(), event, overlapped, buffer, armed: Cell::new(false) };
            watch.arm().then_some(watch)
        }

        /// Starts the next read: what changes from now on is kept for it.
        fn arm(&self) -> bool {
            // SAFETY: no read is in flight on this handle (the last one
            // completed); the buffer and the structure outlive the next one
            // (see `Drop`).
            let armed = unsafe {
                ResetEvent(self.event.as_raw_handle());
                ReadDirectoryChangesW(
                    self.dir.as_raw_handle(), self.buffer.cast(), (BUFFER_WORDS * 4) as u32, 1, FILTER,
                    std::ptr::null_mut(), self.overlapped, std::ptr::null(),
                ) != 0
            };
            self.armed.set(armed);
            armed
        }

        /// Whether the read in flight completed with a change that counts.
        /// `None` while it has not completed. A read that cannot start
        /// again (the tree is gone) reports a change once, then nothing:
        /// the loop's own scans still run.
        fn take(&self, pruned: &[PathBuf]) -> Option<bool> {
            if !self.armed.get() {
                return None;
            }
            let mut returned = 0u32;
            // SAFETY: the read in flight on this handle uses this structure.
            let ok = unsafe { GetOverlappedResult(self.dir.as_raw_handle(), self.overlapped, &mut returned, 0) } != 0;
            if !ok && std::io::Error::last_os_error().raw_os_error() == Some(ERROR_IO_INCOMPLETE) {
                return None;
            }
            // A read that failed, or found more than its buffer held,
            // reports nothing in particular: everything may have changed.
            let counts = !ok || returned == 0 || {
                // SAFETY: the read completed: the kernel wrote `returned`
                // bytes of the buffer and no longer touches it.
                let bytes = unsafe { std::slice::from_raw_parts(self.buffer.cast::<u8>(), (returned as usize).min(BUFFER_WORDS * 4)) };
                counts(&self.path, bytes, pruned)
            };
            self.arm();
            Some(counts)
        }
    }

    impl Drop for Watch {
        fn drop(&mut self) {
            // SAFETY: once the read in flight is cancelled and has
            // completed, nothing writes to the two allocations any more.
            unsafe {
                if self.armed.get() {
                    CancelIoEx(self.dir.as_raw_handle(), self.overlapped);
                    let mut returned = 0u32;
                    GetOverlappedResult(self.dir.as_raw_handle(), self.overlapped, &mut returned, 1);
                }
                drop(Box::from_raw(self.overlapped));
                drop(Box::from_raw(self.buffer));
            }
        }
    }

    /// Whether `records` (`FILE_NOTIFY_INFORMATION`s, names relative to
    /// `base`) name something outside the `pruned` directories. Each
    /// record: the offset of the next one (u32, 0 for the last), the
    /// action (u32), the name's length in bytes (u32), then the name in
    /// UTF-16. Records that do not parse count.
    pub(super) fn counts(base: &Path, records: &[u8], pruned: &[PathBuf]) -> bool {
        let u32_at = |at: usize| records.get(at..at + 4).map(|b| u32::from_ne_bytes(b.try_into().unwrap()) as usize);
        let mut at = 0;
        loop {
            let (Some(next), Some(len)) = (u32_at(at), u32_at(at + 8)) else { return true };
            let Some(name) = records.get(at + 12..at + 12 + len) else { return true };
            let name: Vec<u16> = name.as_chunks::<2>().0.iter().map(|&c| u16::from_ne_bytes(c)).collect();
            let path = base.join(OsString::from_wide(&name));
            if !pruned.iter().any(|dir| path.starts_with(dir)) {
                return true;
            }
            if next == 0 {
                return false;
            }
            at += next;
        }
    }

    pub struct Watches {
        watches: Vec<Watch>,
        /// Changes below these directories do not count.
        pruned: Vec<PathBuf>,
    }

    impl Watches {
        /// Watches the directories `dirs` and everything below them.
        pub fn new(dirs: &[PathBuf]) -> Option<Watches> {
            if dirs.is_empty() || dirs.len() > MAXIMUM_WAIT_OBJECTS {
                return None;
            }
            let watches = dirs.iter().map(|dir| Watch::new(dir)).collect::<Option<Vec<_>>>()?;
            Some(Watches { watches, pruned: Vec::new() })
        }

        pub fn set_pruned(&mut self, pruned: &[PathBuf]) {
            if self.pruned != pruned {
                self.pruned = pruned.to_vec();
            }
        }

        /// Whether something changed, now or within `timeout`.
        pub fn wait(&self, timeout: Duration) -> bool {
            let deadline = Instant::now() + timeout;
            loop {
                let events: Vec<*mut c_void> = self.watches.iter().filter(|w| w.armed.get()).map(|w| w.event.as_raw_handle()).collect();
                let left = deadline.saturating_duration_since(Instant::now());
                if events.is_empty() {
                    std::thread::sleep(left);
                    return false;
                }
                let millis = left.as_micros().div_ceil(1000).min(u128::from(u32::MAX - 1)) as u32;
                // SAFETY: `events` holds open event handles.
                let woken = unsafe { WaitForMultipleObjects(events.len() as u32, events.as_ptr(), 0, millis) };
                if woken == WAIT_TIMEOUT || woken as usize >= events.len() {
                    return false;
                }
                // Every read that completed, not only the first one.
                let mut counts = false;
                for watch in &self.watches {
                    counts |= watch.take(&self.pruned).unwrap_or(false);
                }
                if counts {
                    return true;
                }
                if Instant::now() >= deadline {
                    return false;
                }
            }
        }
    }
}

/// What wakes the loop up.
enum Notifier {
    /// Nothing: the trees are scanned on a timer.
    Poll,
    #[cfg(target_os = "macos")]
    FsEvents(fsevents::Stream),
    #[cfg(target_os = "linux")]
    Inotify(inotify::Watches),
    #[cfg(windows)]
    DirChanges(dirchanges::Watches),
}

impl Notifier {
    fn new(roots: &[Root], poll: bool) -> Notifier {
        if poll {
            return Notifier::Poll;
        }
        // A file is watched through its directory.
        #[cfg(any(target_os = "macos", windows))]
        let dirs: Vec<PathBuf> = roots.iter().map(|root| if root.path.is_dir() { root.path.clone() } else { root.path.parent().unwrap_or(&root.path).to_path_buf() }).collect();
        #[cfg(target_os = "macos")]
        if let Some(stream) = fsevents::Stream::new(&dirs) {
            return Notifier::FsEvents(stream);
        }
        #[cfg(windows)]
        if let Some(watches) = dirchanges::Watches::new(&dirs) {
            return Notifier::DirChanges(watches);
        }
        #[cfg(target_os = "linux")]
        if let Some(watches) = inotify::Watches::new() {
            return Notifier::Inotify(watches);
        }
        let _ = roots;
        Notifier::Poll
    }

    fn name(&self) -> &'static str {
        match self {
            Notifier::Poll => "polling",
            #[cfg(target_os = "macos")]
            Notifier::FsEvents(_) => "fsevents",
            #[cfg(target_os = "linux")]
            Notifier::Inotify(_) => "inotify",
            #[cfg(windows)]
            Notifier::DirChanges(_) => "ReadDirectoryChangesW",
        }
    }

    /// Tells the notifier what the last scan read and skipped.
    fn update(&mut self, scan: &Scan) {
        match self {
            Notifier::Poll => {}
            #[cfg(target_os = "macos")]
            Notifier::FsEvents(stream) => stream.set_pruned(&scan.pruned),
            #[cfg(target_os = "linux")]
            Notifier::Inotify(watches) => {
                if !watches.watch(&scan.dirs) {
                    status("too many directories for inotify (fs.inotify.max_user_watches): polling instead");
                    *self = Notifier::Poll;
                }
            }
            #[cfg(windows)]
            Notifier::DirChanges(watches) => watches.set_pruned(&scan.pruned),
        }
        let _ = scan;
    }

    /// Waits for `timeout`, or less if the system reports a change
    /// (returns true).
    fn wait(&self, timeout: Duration) -> bool {
        match self {
            Notifier::Poll => {
                std::thread::sleep(timeout);
                false
            }
            #[cfg(target_os = "macos")]
            Notifier::FsEvents(stream) => stream.wait(timeout),
            #[cfg(target_os = "linux")]
            Notifier::Inotify(watches) => watches.wait(timeout),
            #[cfg(windows)]
            Notifier::DirChanges(watches) => watches.wait(timeout),
        }
    }
}

/// The watched trees, and what they looked like at the last scan.
struct Watcher {
    roots: Vec<Root>,
    notifier: Notifier,
    files: HashMap<PathBuf, Stamp>,
    last_scan: Instant,
    /// How long the last scan took.
    cost: Duration,
}

impl Watcher {
    fn new(opts: &Options, default_root: &Path) -> Result<Watcher, String> {
        let paths = if opts.roots.is_empty() { vec![default_root.to_path_buf()] } else { opts.roots.clone() };
        let mut roots = Vec::new();
        for path in paths {
            let path = path.canonicalize().map_err(|e| format!("cannot watch {}: {e}", path.display()))?;
            let ignore = Root::load_ignore(&path, opts);
            roots.push(Root { path, ignore });
        }
        // The notifier first: what changes during the first scan is reported.
        let notifier = Notifier::new(&roots, opts.poll);
        let mut watcher = Watcher { roots, notifier, files: HashMap::new(), last_scan: Instant::now(), cost: Duration::ZERO };
        watcher.rescan(opts);
        Ok(watcher)
    }

    /// Scans again, and returns what changed since the last scan.
    fn rescan(&mut self, opts: &Options) -> Vec<PathBuf> {
        let start = Instant::now();
        let mut new = scan(&self.roots);
        let changed = diff(&self.files, &new.files);
        // New rules apply from the next scan on, like the edit of any file.
        for root in &mut self.roots {
            if changed.contains(&root.path.join(".gitignore")) {
                root.ignore = Root::load_ignore(&root.path, opts);
            }
        }
        self.files = std::mem::take(&mut new.files);
        self.notifier.update(&new);
        self.last_scan = Instant::now();
        self.cost = self.last_scan - start;
        changed
    }

    /// The least time between two scans the system asks for.
    fn min_gap(&self) -> Duration {
        (self.cost * 10).max(Duration::from_millis(5))
    }

    /// The time between two scans nothing asks for: a safety net with a
    /// notifier, the only way to see a change without one.
    fn idle_interval(&self) -> Duration {
        match self.notifier {
            Notifier::Poll => (self.cost * 20).clamp(Duration::from_millis(100), Duration::from_secs(5)),
            #[cfg(any(target_os = "macos", target_os = "linux", windows))]
            _ => (self.cost * 50).clamp(Duration::from_secs(2), Duration::from_secs(30)),
        }
    }
}

// ---------------------------------------------------------------------
// The commands.

/// One run of the chain.
struct Run<'a> {
    steps: &'a [Step],
    forge: &'a Path,
    index: usize,
    child: Option<child::Group>,
    /// The exit code, once the chain is over.
    code: Option<i32>,
    started: Instant,
}

impl<'a> Run<'a> {
    fn start(steps: &'a [Step], forge: &'a Path) -> Run<'a> {
        child::set_busy(true);
        Run { steps, forge, index: 0, child: None, code: None, started: Instant::now() }
    }

    /// Moves the chain forward. The exit code once it is over: the first
    /// failure, or 0 after the last step.
    fn poll(&mut self) -> Option<i32> {
        while self.code.is_none() {
            if let Some(group) = &mut self.child {
                if !group.leader_exited() {
                    return None;
                }
                // The step is over. What it left running (a server it put
                // in the background) is stopped before the next step, and
                // before its handle is gone: nothing would stop it later.
                let status = group.stop(STOP_GRACE);
                self.child = None;
                match status {
                    Ok(status) if status.success() => self.index += 1,
                    Ok(status) => self.code = Some(child::exit_code(status)),
                    Err(_) => self.code = Some(1),
                }
                continue;
            }
            let Some(step) = self.steps.get(self.index) else {
                self.code = Some(0);
                break;
            };
            if self.steps.len() > 1 {
                status(&format!("[{}/{}] {}", self.index + 1, self.steps.len(), step.label()));
            }
            match child::Group::spawn(&mut step.command(self.forge)) {
                Ok(group) => self.child = Some(group),
                Err(e) => {
                    status(&format!("cannot run `{}`: {e}", step.label()));
                    self.code = Some(127);
                }
            }
        }
        self.code
    }

    /// How soon to look at the child again: often at first, for a short
    /// command, then rarely, for a server.
    fn tick(&self) -> Duration {
        Duration::from_millis(if self.started.elapsed() < Duration::from_secs(2) { 4 } else { 40 })
    }

    fn label(&self) -> String {
        self.steps.get(self.index.min(self.steps.len() - 1)).map_or_else(String::new, Step::label)
    }

    fn stop(mut self) {
        if let Some(group) = &mut self.child {
            let _ = group.stop(STOP_GRACE);
        }
        child::set_busy(false);
    }
}

fn colors() -> bool {
    std::io::stderr().is_terminal() && std::env::var_os("NO_COLOR").is_none()
}

fn status(text: &str) {
    if colors() {
        eprintln!("\x1b[1;36mforge watch:\x1b[0m {text}");
    } else {
        eprintln!("forge watch: {text}");
    }
}

fn paint(text: &str, color: &str) -> String {
    if colors() { format!("\x1b[{color}m{text}\x1b[0m") } else { text.to_string() }
}

fn seconds(d: Duration) -> String {
    format!("{:.2}s", d.as_secs_f64())
}

/// `a.rs, b.rs (+3 more)`, relative to `base` when below it.
fn describe(changed: &[PathBuf], base: &Path) -> String {
    const SHOWN: usize = 3;
    let mut text = changed.iter().take(SHOWN).map(|p| p.strip_prefix(base).unwrap_or(p).display().to_string()).collect::<Vec<_>>().join(", ");
    if changed.len() > SHOWN {
        text += &format!(" (+{} more)", changed.len() - SHOWN);
    }
    text
}

/// Watches until the user stops it (or, with `--once`, a run completes).
fn watch(opts: &Options, forge: &Path, cwd: &Path, default_root: &Path) -> Result<i32, String> {
    let mut watcher = Watcher::new(opts, default_root)?;
    let commands = opts.steps.iter().map(|s| format!("`{}`", s.label())).collect::<Vec<_>>().join(", ");
    let places = watcher.roots.iter().map(|r| if r.path == cwd { ".".to_string() } else { r.path.strip_prefix(cwd).unwrap_or(&r.path).display().to_string() }).collect::<Vec<_>>().join(", ");
    status(&format!("watching {places} ({} files, {}) to run {commands}", watcher.files.len(), watcher.notifier.name()));
    let mut debounce = Debounce::new(opts.debounce);
    let mut run = (!opts.postpone).then(|| Run::start(&opts.steps, forge));
    if run.is_none() {
        status("waiting for a change");
    }
    let mut next_scan = Instant::now() + watcher.idle_interval();
    // A run was stopped for the changes that are pending.
    let mut restarting = false;
    loop {
        if child::interrupted() {
            if let Some(run) = run.take() {
                run.stop();
            }
            return Ok(child::interrupted_code());
        }
        if let Some(current) = &mut run
            && let Some(code) = current.poll()
        {
            let (label, took) = (current.label(), seconds(current.started.elapsed()));
            run = None;
            child::set_busy(false);
            match code {
                0 => status(&format!("{} in {took}: {commands}", paint("ok", "1;32"))),
                _ => status(&format!("{} in {took}: `{label}` exited with {code}", paint("failed", "1;31"))),
            }
            if opts.once {
                return Ok(code);
            }
            status("waiting for a change");
        }
        let now = Instant::now();
        let until = run.as_ref().map_or(next_scan, |run| next_scan.min(now + run.tick()));
        if watcher.notifier.wait(until.saturating_duration_since(now)) {
            next_scan = next_scan.min(watcher.last_scan + watcher.min_gap());
        }
        if Instant::now() >= next_scan {
            let changed = watcher.rescan(opts);
            let now = Instant::now();
            debounce.add(changed, now);
            next_scan = now + debounce.remaining(now).unwrap_or_else(|| watcher.idle_interval());
        }
        if let Some(changed) = debounce.take_ready(Instant::now()) {
            if let Some(run) = run.take() {
                run.stop();
                restarting = true;
                // Stopping takes time, and the command may write while it
                // ends: what changed meanwhile belongs to this restart.
                // Starting now would run on a tree that is still moving,
                // and start over at the next scan.
                let late = watcher.rescan(opts);
                if !late.is_empty() {
                    let now = Instant::now();
                    debounce.add(changed, now);
                    debounce.add(late, now);
                    next_scan = now + debounce.remaining(now).unwrap_or_else(|| watcher.idle_interval());
                    continue;
                }
            }
            let restarted = std::mem::take(&mut restarting);
            if opts.clear {
                // Clears the screen and what scrolled out of it.
                eprint!("\x1b[2J\x1b[3J\x1b[H");
            }
            status(&format!("{} {}{}", paint("changed", "1;33"), describe(&changed, cwd), if restarted { ": restarting" } else { "" }));
            run = Some(Run::start(&opts.steps, forge));
        }
    }
}

fn apply_toolchain(opts: &mut Options, toolchain: Option<&str>) {
    let Some(tc) = toolchain else { return };
    let arg = format!("+{tc}");
    for step in &mut opts.steps {
        if let Step::Forge(words) = step
            && !words.first().is_some_and(|w| w.len() > 1 && w.starts_with('+'))
        {
            words.insert(0, arg.clone());
        }
    }
}

/// `forge [+TOOLCHAIN] watch <args>`. Returns the exit code.
pub fn cmd_with_toolchain(toolchain: Option<&str>, args: &[String]) -> i32 {
    let mut opts = match parse(args) {
        Ok(opts) => opts,
        Err(e) => {
            eprintln!("forge watch: {e}");
            return 2;
        }
    };
    if opts.help {
        println!("{HELP}");
        return 0;
    }
    apply_toolchain(&mut opts, toolchain);
    let (forge, cwd) = match (std::env::current_exe(), std::env::current_dir().and_then(|d| d.canonicalize())) {
        (Ok(forge), Ok(cwd)) => (forge, cwd),
        (Err(e), _) | (_, Err(e)) => {
            eprintln!("forge watch: {e}");
            return 1;
        }
    };
    // The whole workspace: an edit in a sibling crate counts.
    let root = crate::front::workspace_root(&cwd).unwrap_or_else(|| cwd.clone());
    child::catch_interrupts();
    match watch(&opts, &forge, &cwd, &root) {
        Ok(code) => code,
        Err(e) => {
            eprintln!("forge watch: {e}");
            1
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::private_tmp::PrivateDir;

    fn args(list: &[&str]) -> Vec<String> {
        list.iter().map(|s| s.to_string()).collect()
    }

    fn forge(list: &[&str]) -> Step {
        Step::Forge(args(list))
    }

    fn write(dir: &Path, file: &str, text: &str) {
        let path = dir.join(file);
        fs::create_dir_all(path.parent().unwrap()).unwrap();
        fs::write(path, text).unwrap();
    }

    fn options(list: &[&str]) -> Options {
        parse(&args(list)).unwrap()
    }

    #[test]
    fn words_split_like_a_shell() {
        assert_eq!(split_words("run -- --port 1").unwrap(), ["run", "--", "--port", "1"]);
        assert_eq!(split_words("  test  'a b'  \"c \\\"d\\\"\" e\\ f ''").unwrap(), ["test", "a b", "c \"d\"", "e f", ""]);
        assert_eq!(split_words("").unwrap(), Vec::<String>::new());
        assert!(split_words("test 'open").is_err());
        assert!(split_words("test \"open").is_err());
    }

    #[test]
    fn options_are_parsed() {
        let o = options(&[]);
        assert_eq!(o.steps, [forge(&["check"])]);
        assert_eq!((o.debounce, o.clear, o.postpone, o.once, o.vcs_ignores), (Duration::from_millis(150), false, false, false, true));

        // The commands keep their order, whatever they are.
        let o = options(&["-x", "check", "-s", "echo done", "--exec=test -p app", "-xclippy", "-x", "cargo doc", "--", "run", "--", "a b"]);
        assert_eq!(o.steps, [forge(&["check"]), Step::Shell("echo done".into()), forge(&["test", "-p", "app"]), forge(&["clippy"]), forge(&["doc"]), forge(&["run", "--", "a b"])]);

        let o = options(&["-w", "src", "--watch=Cargo.toml", "-i", "*.snap", "--ignore", "docs", "--debounce-ms", "20", "-c", "--postpone", "--once", "--poll", "--no-vcs-ignores"]);
        assert_eq!(o.roots, [PathBuf::from("src"), PathBuf::from("Cargo.toml")]);
        assert_eq!(o.ignores, ["*.snap", "docs"]);
        assert_eq!((o.debounce, o.clear, o.postpone, o.once, o.poll, o.vcs_ignores), (Duration::from_millis(20), true, true, true, true, false));

        for bad in [&["-x"][..], &["--debounce-ms", "soon"], &["--frobnicate"], &["check"], &["-x", ""], &["--once=1"]] {
            assert!(parse(&args(bad)).is_err(), "{bad:?}");
        }
        assert!(options(&["--help"]).help);
    }

    #[test]
    fn leading_toolchain_propagates_to_watch_forge_steps() {
        let mut o = options(&["-x", "test", "-x", "+stable clippy", "-s", "echo ok"]);
        apply_toolchain(&mut o, Some("nightly-2026-11-13"));
        assert_eq!(
            o.steps,
            [
                forge(&["+nightly-2026-11-13", "test"]),
                forge(&["+stable", "clippy"]),
                Step::Shell("echo ok".into()),
            ]
        );
        let mut default_opts = options(&[]);
        apply_toolchain(&mut default_opts, Some("nightly-2026-11-13"));
        assert_eq!(default_opts.steps, [forge(&["+nightly-2026-11-13", "check"])]);
    }

    #[test]
    fn an_option_is_not_a_value() {
        // `-i --once` must not ignore `--once` and leave --once off.
        for bad in [
            &["-x", "--once"][..],
            &["-s", "--once"],
            &["-w", "--once"],
            &["-i", "--once"],
            &["--debounce-ms", "--once"],
        ] {
            assert!(parse(&args(bad)).is_err(), "{bad:?}");
        }
        // The attached form still names a value that starts with `-`.
        let o = options(&["--exec=--once", "--shell=--once", "--watch=--once", "--ignore=--once"]);
        assert_eq!(o.steps, [forge(&["--once"]), Step::Shell("--once".into())]);
        assert_eq!(o.roots, [PathBuf::from("--once")]);
        assert_eq!(o.ignores, ["--once"]);
        let o = options(&["-w--once", "-i--once"]);
        assert_eq!(o.roots, [PathBuf::from("--once")]);
        assert_eq!(o.ignores, ["--once"]);
        // Only an option of forge watch is refused: `-x --version` runs
        // `forge --version`, and `-i -x` and `-s --` are errors.
        let o = options(&["-x", "--version", "-i", "-generated", "--once"]);
        assert_eq!(o.steps, [forge(&["--version"])]);
        assert_eq!(o.ignores, ["-generated"]);
        assert!(o.once);
        assert!(parse(&args(&["-i", "-x"])).is_err());
        assert!(parse(&args(&["-s", "--"])).is_err());
    }

    #[test]
    fn globs_match() {
        let yes = [("*.rs", "main.rs"), ("*", "a"), ("a?c", "abc"), ("src/*.rs", "src/a.rs"), ("src/**", "src/a/b.rs"), ("**/gen", "gen"), ("**/gen", "a/b/gen"), ("a/**/z", "a/z"), ("a/**/z", "a/b/c/z"), ("[a-c]x", "bx"), ("[!a-c]x", "dx"), ("*.sw[a-p]", "x.swp"), ("a\\*", "a*"), ("", "")];
        for (pattern, text) in yes {
            assert!(glob(pattern.as_bytes(), text.as_bytes()), "{pattern} should match {text}");
        }
        let no = [("*.rs", "src/main.rs"), ("a?c", "a/c"), ("src/*.rs", "src/a/b.rs"), ("**/gen", "regen"), ("[a-c]x", "dx"), ("[!a-c]x", "bx"), ("a\\*", "ab"), ("a", "ab"), ("ab", "a")];
        for (pattern, text) in no {
            assert!(!glob(pattern.as_bytes(), text.as_bytes()), "{pattern} should not match {text}");
        }
    }

    /// As a .gitignore: a run of stars is `**` only as a whole path
    /// component, and matches like one `*` anywhere else.
    #[test]
    fn star_runs_match_like_a_gitignore() {
        // (Each expectation was checked against `git ls-files -o --exclude-standard`.)
        let ignored = [
            ("****/.rs", "x/.rs"),
            ("src/**.rs", "src/a.rs"),
            ("a/**/b", "a/b"),
            ("a/**", "a/x/y"),
            ("**/b.rs", "a/b.rs"),
            ("***/x", "a/b/x"),
            ("a/***/x", "a/b/c/x"),
            ("x/***.rs", "x/a.rs"),
        ];
        for (pattern, text) in ignored {
            assert!(glob(pattern.as_bytes(), text.as_bytes()), "{pattern} should match {text}");
        }
        let kept = [
            ("****/.rs", "a.rs"),
            ("src/**.rs", "src/a/b.rs"),
            ("a**b/c", "a/x/b/c"),
            ("a/**b", "a/x/yb"),
            ("x/***.rs", "x/a/b.rs"),
        ];
        for (pattern, text) in kept {
            assert!(!glob(pattern.as_bytes(), text.as_bytes()), "{pattern} should not match {text}");
        }
    }

    /// `glob` before it was memoized: the reference it is checked against.
    fn glob_reference(pattern: &[u8], text: &[u8]) -> bool {
        match pattern {
            [] => text.is_empty(),
            [b'*', b'*', b'/', rest @ ..] => glob_reference(rest, text) || text.iter().enumerate().any(|(i, &c)| c == b'/' && glob_reference(rest, &text[i + 1..])),
            [b'*', b'*', rest @ ..] => (0..=text.len()).any(|i| glob_reference(rest, &text[i..])),
            [b'*', rest @ ..] => (0..=text.len()).take_while(|&i| i == 0 || text[i - 1] != b'/').any(|i| glob_reference(rest, &text[i..])),
            [b'?', rest @ ..] => text.first().is_some_and(|&c| c != b'/') && glob_reference(rest, &text[1..]),
            [b'[', rest @ ..] if rest.iter().skip(1).any(|&c| c == b']') => {
                let Some((&c, text)) = text.split_first() else { return false };
                let (negated, mut class) = match rest {
                    [b'!' | b'^', class @ ..] => (true, class),
                    class => (false, class),
                };
                let mut found = false;
                let mut first = true;
                loop {
                    match class {
                        [b']', after @ ..] if !first => return found != negated && c != b'/' && glob_reference(after, text),
                        [low, b'-', high, after @ ..] if *high != b']' => {
                            found |= (*low..=*high).contains(&c);
                            class = after;
                        }
                        [one, after @ ..] => {
                            found |= *one == c;
                            class = after;
                        }
                        [] => return false,
                    }
                    first = false;
                }
            }
            [b'\\', literal, rest @ ..] | [literal, rest @ ..] => text.first() == Some(literal) && glob_reference(rest, &text[1..]),
        }
    }

    #[test]
    fn globs_with_many_stars_stay_fast() {
        let start = std::time::Instant::now();
        let name = "a".repeat(64);
        assert!(!glob(b"*a*a*a*a*a*a*a*a*b", name.as_bytes()));
        assert!(!glob(b"*[a]*[a]*[a]*[a]*[a]*[a]*[a]*[a]*b", name.as_bytes()));
        assert!(!glob(b"**a**a**a**a**a**a**b", format!("{name}/{name}/{name}").as_bytes()));
        assert!(glob(b"*a*a*a*a*a*a*a*a*", name.as_bytes()));
        assert!(start.elapsed() < std::time::Duration::from_secs(1), "{:?}", start.elapsed());
    }

    #[test]
    fn memoized_globs_match_like_before() {
        // Small patterns and paths from a fixed generator, against the plain recursive matcher.
        let mut seed = 0x2545f4914f6cdd1du64;
        let mut next = |n: usize| {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (seed % n as u64) as usize
        };
        let parts: [&[u8]; 9] = [b"a", b"b", b"/", b"*", b"**", b"**/", b"?", b"[ab]", b"[!a]"];
        for _ in 0..20000 {
            let pattern: Vec<u8> = (0..next(7)).flat_map(|_| parts[next(parts.len())].iter().copied()).collect();
            // `glob` matches the pattern with its star runs settled (see
            // `collapse_stars`); the memoized matcher must match that exactly.
            let pattern = collapse_stars(&pattern).into_owned();
            let text: Vec<u8> = (0..next(9)).map(|_| b"ab/"[next(3)]).collect();
            assert_eq!(glob(&pattern, &text), glob_reference(&pattern, &text), "{:?} {:?}", String::from_utf8_lossy(&pattern), String::from_utf8_lossy(&text));
        }
    }

    #[test]
    fn ignore_rules_follow_gitignore() {
        let ignore = Ignore::new("# comment\n*.log\n!keep.log\n/dist/\ndocs/gen\nbuild/\n", &args(&["*.snap", "fixtures"]));
        let ignored = |rel: &str, is_dir: bool| ignore.matches(rel, rel.rsplit('/').next().unwrap(), is_dir);
        // By name anywhere, unless a later rule takes it back.
        assert!(ignored("a.log", false) && ignored("deep/down/a.log", false));
        assert!(!ignored("keep.log", false) && !ignored("deep/keep.log", false));
        // Anchored patterns match the whole path.
        assert!(ignored("dist", true) && !ignored("sub/dist", true) && !ignored("dist", false));
        assert!(ignored("docs/gen", true) && !ignored("other/docs/gen", true));
        assert!(ignored("a/build", true) && !ignored("a/build", false));
        // -i.
        assert!(ignored("tests/x.snap", false) && ignored("tests/fixtures", true) && ignored("fixtures", false));
        assert!(!ignored("src/main.rs", false) && !ignored("src", true) && !ignored(".cargo/config.toml", false));
    }

    /// Spaces are part of a name: at its start, and at its end when a
    /// backslash says so.
    #[test]
    fn ignore_rules_keep_the_spaces_that_count() {
        let rule = |line: &str| Rule::parse(line).map(|rule| rule.glob);
        assert_eq!(rule("name  ").as_deref(), Some("name"));
        assert_eq!(rule("  name").as_deref(), Some("  name"));
        assert_eq!(rule("name\\ ").as_deref(), Some("name\\ "));
        assert_eq!(rule("name\\   ").as_deref(), Some("name\\ "));
        // (The backslash itself is quoted: the space after it is not.)
        assert_eq!(rule("name\\\\ ").as_deref(), Some("name\\\\"));
        assert_eq!(rule("a b").as_deref(), Some("a b"));
        assert_eq!(rule("name\t").as_deref(), Some("name\t"));
        assert_eq!(rule("name\r").as_deref(), Some("name"));
        assert_eq!((rule(""), rule("   "), rule("# comment"), rule("!"), rule("/")), (None, None, None, None, None));
        assert_eq!(rule(" # not a comment").as_deref(), Some(" # not a comment"));

        let ignore = Ignore::new(" leading.txt\ntrailing\\ \nplain   \n\\#hash\n\\!bang\n", &args(&[" custom "]));
        let ignored = |name: &str| ignore.matches(name, name, false);
        assert!(ignored(" leading.txt") && !ignored("leading.txt"));
        assert!(ignored("trailing ") && !ignored("trailing"));
        assert!(ignored("plain") && !ignored("plain   "));
        assert!(ignored("#hash") && ignored("!bang"));
        assert!(ignored(" custom") && !ignored("custom"));
    }

    /// `[...]` classes as a .gitignore reads them: `\` quotes the next
    /// character even a `]` or a `-`, `[[:name:]]` is a named class, and a
    /// class git cannot read matches nothing.
    #[test]
    fn ignore_classes_follow_gitignore() {
        // Each expectation was checked against `git check-ignore`.
        let ignored = |pattern: &str, name: &str| Rule::parse(pattern).is_some_and(|rule| rule.matches(name, name, false));
        let yes = [
            // A range, and a quoted `-` that is not one.
            ("[a-c]", "b"),
            ("[a\\-c]", "a"),
            ("[a\\-c]", "-"),
            ("[a\\-c]", "c"),
            // `\` quotes `]` and `\`; a quoted `]` does not close the class.
            ("[\\]]", "]"),
            ("[\\]a]", "]"),
            ("[\\]a]", "a"),
            ("[\\\\]", "\\"),
            // A quoted character can start a range, and end one.
            ("[\\a-c]", "b"),
            ("[a-\\c]", "b"),
            ("[a-\\c]", "c"),
            // Named classes, alone and with a set or a range.
            ("[[:alpha:]]", "a"),
            ("[[:alpha:]]", "Z"),
            ("[![:alpha:]]", "1"),
            ("[[:alpha:][:digit:]]", "5"),
            ("[[:alpha:]0-9]", "7"),
            ("[a[:digit:]]", "5"),
            ("[[:space:]]", " "),
            ("[[:space:]]", "\t"),
            ("[[:punct:]]", "!"),
            ("[[:xdigit:]]", "f"),
            ("[[:upper:]]", "A"),
            // `]` first is a member, and `[!...]` negates.
            ("[]]", "]"),
            ("[!]]", "a"),
            ("[a/]", "a"),
        ];
        for (pattern, name) in yes {
            assert!(ignored(pattern, name), "{pattern} should ignore {name:?}");
        }
        let no = [
            ("[a-c]", "d"),
            // A quoted `-` is a member, not a range: b is not in [a\-c].
            ("[a\\-c]", "b"),
            ("[\\]]", "\\"),
            ("[\\]a]", "\\"),
            ("[\\a-c]", "\\"),
            // A class that never ends, or ends inside an escape, matches nothing.
            ("[a\\]", "a"),
            ("[a", "a"),
            ("[[:alpha:]", "a"),
            // An unknown named class matches nothing, and `[[:]]` is the set
            // `[` `:` closed by its first `]`, then a literal `]`.
            ("[[:foo:]]", "a"),
            ("[[:]]", "["),
            ("[[:]]", ":"),
            ("[[:alpha:]]", "1"),
            ("[[:alpha:]]", "_"),
            ("[![:alpha:]]", "a"),
            // Git's own ASCII table leaves \v out of [:space:].
            ("[[:space:]]", "\x0b"),
            ("[[:punct:]]", "a"),
            ("[[:xdigit:]]", "g"),
            ("[[:upper:]]", "a"),
            ("[]]", "a"),
            ("[!]]", "]"),
        ];
        for (pattern, name) in no {
            assert!(!ignored(pattern, name), "{pattern} should not ignore {name:?}");
        }
        // The same through a loaded .gitignore.
        let ignore = Ignore::new("[[:alpha:]].txt\n[\\]].log\n", &[]);
        assert!(ignore.matches("a.txt", "a.txt", false) && ignore.matches("].log", "].log", false));
        assert!(!ignore.matches("1.txt", "1.txt", false) && !ignore.matches("a.log", "a.log", false));
    }

    #[test]
    fn build_and_editor_files_are_always_ignored() {
        let ignore = Ignore::new("!target\n!.git\n", &[]);
        for dir in [".git", "a/.git", ".hg", ".svn", ".jj", ".forge", "web/node_modules", "target"] {
            assert!(ignore.matches(dir, dir.rsplit('/').next().unwrap(), true), "{dir}");
        }
        // A module named `target` is not cargo's directory.
        assert!(!ignore.matches("src/target", "target", true));
        for file in ["main.rs~", ".#main.rs", "#main.rs#", ".main.rs.swp", "main.rs.swx", "x.tmp", ".DS_Store", "4913", "main.rs___jb_tmp___", ".goutputstream-AB12"] {
            assert!(temporary(file) && ignore.matches(file, file, false), "{file}");
        }
        for file in ["main.rs", ".gitignore", ".env", "sw", "a.swift", "tmp", "notes.txt"] {
            assert!(!temporary(file), "{file}");
        }
    }

    fn roots(dir: &Path, opts: &Options) -> Vec<Root> {
        let path = dir.canonicalize().unwrap();
        vec![Root { ignore: Root::load_ignore(&path, opts), path }]
    }

    fn names(dir: &Path, paths: &[PathBuf]) -> Vec<String> {
        let dir = dir.canonicalize().unwrap();
        paths.iter().map(|p| p.strip_prefix(&dir).unwrap().to_str().unwrap().replace('\\', "/")).collect()
    }

    #[test]
    fn scans_skip_what_is_ignored() {
        let dir = PrivateDir::new("watch-scan").unwrap();
        let d = dir.path();
        for file in ["Cargo.toml", "src/main.rs", "src/target/mod.rs", "src/deep/er/x.rs", ".cargo/config.toml"] {
            write(d, file, "x");
        }
        for file in ["target/debug/app", ".git/HEAD", ".forge/x", "out/CACHEDIR.TAG", "out/debug/app.d", "src/main.rs~", "src/.main.rs.swp", "gen/a.rs", "notes.snap", "web/node_modules/p/index.js"] {
            write(d, file, "x");
        }
        write(d, ".gitignore", "/gen\n");
        let opts = options(&["-i", "*.snap"]);
        let found = scan(&roots(d, &opts));
        let mut files = names(d, &found.files.keys().cloned().collect::<Vec<_>>());
        files.sort();
        assert_eq!(files, [".cargo/config.toml", ".gitignore", "Cargo.toml", "src/deep/er/x.rs", "src/main.rs", "src/target/mod.rs"]);
        let mut pruned = names(d, &found.pruned);
        pruned.sort();
        assert_eq!(pruned, [".forge", ".git", "gen", "out", "target", "web/node_modules"]);
        assert!(found.dirs.contains(&d.canonicalize().unwrap().join("src/deep/er")));

        // Without the .gitignore, `gen` is watched.
        let found = scan(&roots(d, &options(&["--no-vcs-ignores"])));
        assert!(found.files.contains_key(&d.canonicalize().unwrap().join("gen/a.rs")));
    }

    #[test]
    fn a_file_can_be_a_root() {
        let dir = PrivateDir::new("watch-file").unwrap();
        write(dir.path(), "Cargo.toml", "a");
        write(dir.path(), "other.txt", "a");
        let file = dir.path().canonicalize().unwrap().join("Cargo.toml");
        let root = vec![Root { path: file.clone(), ignore: Ignore::default() }];
        let before = scan(&root);
        assert_eq!(before.files.keys().collect::<Vec<_>>(), [&file]);
        write(dir.path(), "Cargo.toml", "longer");
        write(dir.path(), "other.txt", "longer");
        assert_eq!(diff(&before.files, &scan(&root).files), [file]);
    }

    #[test]
    fn changes_are_detected() {
        let dir = PrivateDir::new("watch-diff").unwrap();
        let d = dir.path();
        for file in ["a.rs", "b.rs", "sub/c.rs", "sub/d.rs"] {
            write(d, file, "one");
        }
        let opts = options(&[]);
        let roots = roots(d, &opts);
        let before = scan(&roots).files;
        assert_eq!(diff(&before, &scan(&roots).files), Vec::<PathBuf>::new());

        // Another size, another time, a new file, a file that is gone; an
        // ignored file does not count.
        write(d, "a.rs", "longer");
        let later = fs::File::options().write(true).open(d.join("b.rs")).unwrap();
        later.set_modified(SystemTime::now() + Duration::from_secs(5)).unwrap();
        write(d, "sub/new.rs", "one");
        fs::remove_file(d.join("sub/d.rs")).unwrap();
        write(d, "target/debug/x", "one");
        write(d, "sub/c.rs~", "one");
        let after = scan(&roots).files;
        assert_eq!(names(d, &diff(&before, &after)), ["a.rs", "b.rs", "sub/d.rs", "sub/new.rs"]);
        assert_eq!(diff(&after, &scan(&roots).files), Vec::<PathBuf>::new());
    }

    #[test]
    fn debounce_waits_for_quiet() {
        let t0 = Instant::now();
        let ms = Duration::from_millis;
        let paths = |list: &[&str]| list.iter().map(PathBuf::from).collect::<Vec<_>>();
        let mut d = Debounce::new(ms(100));
        assert_eq!((d.remaining(t0), d.take_ready(t0)), (None, None));
        d.add(Vec::new(), t0);
        assert_eq!(d.remaining(t0), None);

        d.add(paths(&["b", "a"]), t0);
        assert_eq!((d.remaining(t0 + ms(30)), d.take_ready(t0 + ms(99))), (Some(ms(70)), None));
        // Another change starts the wait again; a file counts once.
        d.add(paths(&["a", "c"]), t0 + ms(60));
        assert_eq!(d.take_ready(t0 + ms(120)), None);
        assert_eq!(d.remaining(t0 + ms(120)), Some(ms(40)));
        assert_eq!(d.take_ready(t0 + ms(160)), Some(paths(&["a", "b", "c"])));
        assert_eq!((d.remaining(t0 + ms(160)), d.take_ready(t0 + ms(500))), (None, None));

        // No delay: due at once.
        let mut d = Debounce::new(Duration::ZERO);
        d.add(paths(&["a"]), t0);
        assert_eq!(d.take_ready(t0), Some(paths(&["a"])));
    }

    #[test]
    fn changed_files_are_described() {
        let base = Path::new("/work/app");
        let paths: Vec<PathBuf> = ["/work/app/src/a.rs", "/work/app/b.rs", "/elsewhere/c.rs", "/work/app/d.rs", "/work/app/e.rs"].iter().map(PathBuf::from).collect();
        assert_eq!(describe(&paths[..2], base).replace('\\', "/"), "src/a.rs, b.rs");
        assert_eq!(describe(&paths, base).replace('\\', "/"), "src/a.rs, b.rs, /elsewhere/c.rs (+2 more)");
    }

    /// Scans until `watcher` reports a change.
    fn next_change(watcher: &mut Watcher, opts: &Options) -> Vec<PathBuf> {
        let deadline = Instant::now() + Duration::from_secs(20);
        loop {
            watcher.notifier.wait(Duration::from_millis(20));
            let changed = watcher.rescan(opts);
            if !changed.is_empty() {
                return changed;
            }
            assert!(Instant::now() < deadline, "no change was seen");
        }
    }

    #[test]
    fn the_watcher_sees_edits_and_new_ignore_rules() {
        let dir = PrivateDir::new("watch-live").unwrap();
        let d = dir.path();
        write(d, "src/lib.rs", "one");
        write(d, "gen/out.rs", "one");
        let opts = options(&["--poll"]);
        let mut watcher = Watcher::new(&opts, d).unwrap();
        assert_eq!(watcher.notifier.name(), "polling");
        assert_eq!(watcher.files.len(), 2);
        write(d, "src/lib.rs", "three");
        assert_eq!(names(d, &next_change(&mut watcher, &opts)), ["src/lib.rs"]);
        // The .gitignore is read again when it changes.
        write(d, ".gitignore", "gen\n");
        assert_eq!(names(d, &next_change(&mut watcher, &opts)), [".gitignore"]);
        assert_eq!(names(d, &next_change(&mut watcher, &opts)), ["gen/out.rs"]);
        write(d, "gen/out.rs", "longer");
        write(d, "src/new.rs", "one");
        assert_eq!(names(d, &next_change(&mut watcher, &opts)), ["src/new.rs"]);
        assert!(Watcher::new(&options(&["-w", "/no/such/place"]), d).is_err());
    }

    /// The system's notifier wakes the loop up for a watched file, in a
    /// directory made after the watch started too.
    #[cfg(any(target_os = "macos", target_os = "linux", windows))]
    #[test]
    fn the_system_reports_changes() {
        let dir = PrivateDir::new("watch-native").unwrap();
        let d = dir.path();
        write(d, "src/lib.rs", "one");
        write(d, "target/CACHEDIR.TAG", "");
        let opts = options(&[]);
        let mut watcher = Watcher::new(&opts, d).unwrap();
        if watcher.notifier.name() == "polling" {
            eprintln!("no notifier here: only polling was tested");
            return;
        }
        // Events from before the watch can still arrive.
        while watcher.notifier.wait(Duration::from_millis(300)) {}
        // The system reports a change when it gets to it. While its daemon is
        // busy (the other tests writing files are enough), FSEvents reports
        // one late or not at all, and no flag says which. `watch` scans on a
        // timer for that; here the file is written until a change is
        // reported, more often than the wait for a silence below, so that
        // no report of one file is left for the next.
        let deadline = Instant::now() + Duration::from_secs(300);
        let woken_by = |watcher: &mut Watcher, file: &str| {
            let woken = loop {
                write(d, file, "more text");
                if watcher.notifier.wait(Duration::from_millis(200)) {
                    break true;
                }
                if Instant::now() >= deadline {
                    break false;
                }
            };
            let changed = if woken { next_change(watcher, &opts) } else { Vec::new() };
            while watcher.notifier.wait(Duration::from_millis(300)) {}
            (woken, names(d, &changed))
        };
        assert_eq!(woken_by(&mut watcher, "src/lib.rs"), (true, vec!["src/lib.rs".to_string()]));
        assert_eq!(woken_by(&mut watcher, "src/new/deep/mod.rs"), (true, vec!["src/new/deep/mod.rs".to_string()]));
        assert_eq!(woken_by(&mut watcher, "src/new/deep/mod.rs"), (true, vec!["src/new/deep/mod.rs".to_string()]));
    }

    /// Changes inside an ignored directory, or a target directory, do not
    /// wake the loop; one next to it does.
    #[cfg(windows)]
    #[test]
    fn windows_notifier_skips_what_the_scan_skips() {
        let dir = PrivateDir::new("watch-windows").unwrap();
        let d = dir.path();
        write(d, "src/lib.rs", "one");
        write(d, "target/CACHEDIR.TAG", "");
        write(d, "gen/out.rs", "one");
        write(d, ".gitignore", "/gen\n");
        let opts = options(&[]);
        let watcher = Watcher::new(&opts, d).unwrap();
        assert_eq!(watcher.notifier.name(), "ReadDirectoryChangesW");
        while watcher.notifier.wait(Duration::from_millis(300)) {}
        for file in ["target/debug/libx.rlib", "target/debug/deps/x.d", "gen/out.rs", "gen/new/deep.rs"] {
            write(d, file, "build output");
        }
        assert!(!watcher.notifier.wait(Duration::from_millis(500)), "pruned trees woke the loop");
        write(d, "src/lib.rs", "two");
        assert!(watcher.notifier.wait(Duration::from_secs(20)));
        // Dropping a watch with a read in flight cancels it.
        drop(watcher);
        write(d, "src/lib.rs", "three");
    }

    #[cfg(windows)]
    #[test]
    fn windows_change_records_are_read_to_the_last() {
        let record = |name: &str, last: bool| {
            let name: Vec<u8> = name.encode_utf16().flat_map(u16::to_ne_bytes).collect();
            // Records start on 4-byte boundaries.
            let size = (12 + name.len()).next_multiple_of(4);
            let mut r = vec![0u8; size];
            r[0..4].copy_from_slice(&(if last { 0 } else { size as u32 }).to_ne_bytes());
            r[4..8].copy_from_slice(&3u32.to_ne_bytes());
            r[8..12].copy_from_slice(&(name.len() as u32).to_ne_bytes());
            r[12..12 + name.len()].copy_from_slice(&name);
            r
        };
        let base = Path::new(r"C:\work\project");
        let pruned = [base.join("target"), base.join("gen")];
        let mut built = record(r"target\debug\libx.rlib", false);
        built.extend(record(r"gen\out.rs", true));
        assert!(!dirchanges::counts(base, &built, &pruned));
        let mut edited = record(r"target\debug\libx.rlib", false);
        edited.extend(record(r"src\lib.rs", true));
        assert!(dirchanges::counts(base, &edited, &pruned));
        // A directory merely named like a pruned one counts.
        assert!(dirchanges::counts(base, &record(r"targets\x", true), &pruned));
        // Records that do not parse count.
        assert!(dirchanges::counts(base, &built[..built.len() - 3], &pruned));
        assert!(dirchanges::counts(base, &[], &pruned));
    }

    /// Runs the chain to its end, like the loop does.
    #[cfg(unix)]
    fn run_chain(steps: &[Step]) -> i32 {
        let forge = PathBuf::from("/no/forge/here");
        let mut run = Run::start(steps, &forge);
        let deadline = Instant::now() + Duration::from_secs(30);
        loop {
            if let Some(code) = run.poll() {
                run.stop();
                return code;
            }
            assert!(Instant::now() < deadline, "the chain never ended");
            std::thread::sleep(run.tick());
        }
    }

    #[cfg(unix)]
    #[test]
    fn commands_run_in_order_until_one_fails() {
        let dir = PrivateDir::new("watch-chain").unwrap();
        let log = dir.path().join("log");
        let say = |word: &str, code: i32| Step::Shell(format!("echo {word} >> '{}'; exit {code}", log.display()));
        assert_eq!(run_chain(&[say("one", 0), say("two", 0), say("three", 0)]), 0);
        assert_eq!(fs::read_to_string(&log).unwrap(), "one\ntwo\nthree\n");
        fs::remove_file(&log).unwrap();
        assert_eq!(run_chain(&[say("one", 0), say("two", 3), say("three", 0)]), 3);
        assert_eq!(fs::read_to_string(&log).unwrap(), "one\ntwo\n");
        // A command that cannot start ends the chain too.
        assert_eq!(run_chain(&[Step::Forge(args(&["check"])), say("never", 0)]), 127);
        assert_eq!(fs::read_to_string(&log).unwrap(), "one\ntwo\n");
    }

    /// Shell step that checks whether the pid recorded in `pid_file` is still
    /// running (not reaped and not a zombie/dead process waiting for init),
    /// writing `running` or `gone` to `seen`.
    ///
    /// Uses a single read of `/proc/$pid/stat` on Linux (and `ps` elsewhere)
    /// rather than `kill -0 $pid && ! grep ... /proc/$pid/stat`: if init reaps
    /// a zombie between `kill -0` and `grep`, `grep` fails with ENOENT and
    /// `! grep` wrongly reports `running`.
    #[cfg(unix)]
    fn check_running_step(pid_file: &Path, seen: &Path) -> Step {
        #[cfg(target_os = "linux")]
        let script = format!(
            "pid=$(cat '{}'); stat=$(cat \"/proc/$pid/stat\" 2>/dev/null); rest=${{stat##*) }}; state=${{rest%% *}}; case \"$stat:$state\" in :*|*:Z|*:X) echo gone ;; *) echo running ;; esac > '{}'",
            pid_file.display(),
            seen.display(),
        );
        #[cfg(not(target_os = "linux"))]
        let script = format!(
            "pid=$(cat '{}'); state=$(ps -o state= -p \"$pid\" 2>/dev/null | tr -d '[:space:]'); case \"$state\" in ''|Z*) echo gone ;; *) echo running ;; esac > '{}'",
            pid_file.display(),
            seen.display(),
        );
        Step::Shell(script)
    }

    /// A step that ends leaves nothing running: what it put in the
    /// background is stopped before the next step starts.
    #[cfg(unix)]
    #[test]
    fn a_command_that_ends_takes_its_children_with_it() {
        let dir = PrivateDir::new("watch-left").unwrap();
        let (pid_file, seen) = (dir.path().join("pid"), dir.path().join("seen"));
        // The second step sees whether the first one's child still runs.
        let steps = [Step::Shell(format!("sleep 60 & echo $! > '{}'; exit 0", pid_file.display())), check_running_step(&pid_file, &seen)];
        let start = Instant::now();
        assert_eq!(run_chain(&steps), 0);
        assert!(start.elapsed() < Duration::from_secs(30), "{:?}", start.elapsed());
        assert_eq!(fs::read_to_string(&seen).unwrap(), "gone\n");

        // After a step that fails, too; and the chain is over for good.
        fs::remove_file(&pid_file).unwrap();
        let steps = [Step::Shell(format!("sleep 60 & echo $! > '{}'; exit 4", pid_file.display())), Step::Shell("exit 0".into())];
        let forge = PathBuf::from("/no/forge/here");
        let mut run = Run::start(&steps, &forge);
        let deadline = Instant::now() + Duration::from_secs(30);
        while run.poll().is_none() {
            assert!(Instant::now() < deadline, "the chain never ended");
            std::thread::sleep(run.tick());
        }
        assert_eq!((run.poll(), run.poll()), (Some(4), Some(4)));
        let left: i32 = fs::read_to_string(&pid_file).unwrap().trim().parse().unwrap();
        assert!((0..1000).any(|_| {
            std::thread::sleep(Duration::from_millis(2));
            (unsafe { libc::kill(left, 0) }) != 0
                || fs::read_to_string(format!("/proc/{left}/stat"))
                    .is_ok_and(|stat| stat.rsplit_once(')').and_then(|(_, rest)| rest.split_ascii_whitespace().next()).is_some_and(|s| matches!(s, "Z" | "X")))
        }));
        run.stop();
    }

    /// A command killed by a signal keeps its number in the exit code, as
    /// the shells report it (and `forge run` does).
    #[cfg(unix)]
    #[test]
    fn a_command_killed_by_a_signal_keeps_its_number() {
        assert_eq!(run_chain(&[Step::Shell("kill -TERM $$".into())]), 128 + libc::SIGTERM);
        assert_eq!(run_chain(&[Step::Shell("kill -SEGV $$".into())]), 128 + libc::SIGSEGV);
        // A command that exits keeps its own code.
        assert_eq!(run_chain(&[Step::Shell("exit 3".into())]), 3);
    }

    /// What is no longer read is no longer watched by the kernel.
    #[cfg(target_os = "linux")]
    #[test]
    fn inotify_forgets_what_is_gone_or_ignored() {
        let dir = PrivateDir::new("watch-inotify").unwrap();
        let d = dir.path();
        for file in ["src/a/x.rs", "src/b/x.rs", "gen/deep/x.rs", "old/x.rs"] {
            write(d, file, "one");
        }
        let opts = options(&[]);
        let mut watcher = Watcher::new(&opts, d).unwrap();
        let count = |watcher: &Watcher| match &watcher.notifier {
            Notifier::Inotify(watches) => Some(watches.kernel_count()),
            _ => None,
        };
        if count(&watcher).is_none() {
            eprintln!("no inotify here");
            return;
        }
        // The root, src, src/a, src/b, gen, gen/deep, old.
        assert_eq!(count(&watcher), Some(7));
        // Ignored from now on: two directories less (the new rules apply
        // at the scan after the one that sees the .gitignore).
        write(d, ".gitignore", "/gen\n");
        watcher.rescan(&opts);
        watcher.rescan(&opts);
        assert_eq!(count(&watcher), Some(5));
        // Gone, renamed, and new.
        fs::remove_dir_all(d.join("old")).unwrap();
        fs::rename(d.join("src/a"), d.join("src/c")).unwrap();
        write(d, "src/new/x.rs", "one");
        watcher.rescan(&opts);
        assert_eq!(count(&watcher), Some(5));
        // The renamed directory is still watched, under its new name.
        while watcher.notifier.wait(Duration::from_millis(200)) {}
        write(d, "src/c/x.rs", "longer");
        assert!(watcher.notifier.wait(Duration::from_secs(20)));
        // Nothing accumulates.
        for _ in 0..3 {
            watcher.rescan(&opts);
        }
        assert_eq!(count(&watcher), Some(5));
    }

    #[cfg(unix)]
    #[test]
    fn a_running_command_is_stopped_with_its_children() {
        let dir = PrivateDir::new("watch-stop").unwrap();
        let marker = dir.path().join("started");
        let steps = [Step::Shell(format!("touch '{}'; sleep 60 & wait", marker.display())), Step::Shell("exit 9".into())];
        let forge = PathBuf::from("/no/forge/here");
        let mut run = Run::start(&steps, &forge);
        let deadline = Instant::now() + Duration::from_secs(30);
        while !marker.exists() {
            assert_eq!(run.poll(), None);
            assert!(Instant::now() < deadline);
            std::thread::sleep(Duration::from_millis(2));
        }
        let start = Instant::now();
        run.stop();
        assert!(start.elapsed() < Duration::from_secs(2), "{:?}", start.elapsed());
    }
}
