//! Direct No-Op Seal (Phase 2): skip spawning Cargo when provably clean.
//!
//! Soundness principle (Cargo-equivalence):
//! The seal never decides freshness independently. It replays Cargo's own
//! no-op verdict once a build has been observed to be a complete no-op with
//! identical settled file identities before and after Cargo (`I_pre == I_post`),
//! and every mutable filesystem object Cargo or Forge's front-end consults
//! (including absent-path sentinels) still has the exact same kernel
//! `FileIdentity` (volume/dev, 128-bit file ID/inode, size, mtime, ctime/ChangeTime).
//!
//! Any ambiguity, unsettled file, unsupported filesystem, held Cargo lock,
//! cached compiler/build-script warning, or identity mismatch fails closed to
//! the normal Cargo path.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::ffi::{OsStr, OsString};
use std::fs::{self, File};
use std::io::{self, BufRead, BufReader, Read, Write};
use std::path::{Component, Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

#[cfg(unix)]
use std::os::unix::ffi::{OsStrExt, OsStringExt};

use crate::hash::Hasher;
use crate::store::{self, DirIdentity, FileIdentity};

/// Environment variable selecting direct no-op seal behavior:
/// - unset / `0`: off (default)
/// - `shadow`: verify seal, still run Cargo, log any false-fresh disagreement
///   to `$FORGE_HOME/noop-shadow.log` (surfaced by `forge doctor`)
/// - `1`: enforcing fast path (skip spawning Cargo when seal verifies cleanly)
///
/// Excluded from `front::compilation_config` and stripped from Cargo's child
/// environment so toggling it never invalidates Cargo fingerprints or Forge
/// store keys.
pub(crate) const FORGE_FAST_NOOP_ENV: &str = "FORGE_FAST_NOOP";

const SEAL_MAGIC: &[u8; 8] = b"FNOOPSL1";
const SCHEMA_VERSION: u32 = 1;
const SEAL_TTL: Duration = Duration::from_secs(24 * 60 * 60);
const SEAL_LRU_LIMIT: usize = 8;
const MAX_BUILD_SCRIPT_ENTRIES: usize = 5_000;
const MAX_SEAL_ENTRIES: usize = 50_000;
const MAX_PATH_DEP_MANIFESTS: usize = 2_048;
const MAX_SEAL_FILE_BYTES: u64 = 16 * 1024 * 1024;
const MAX_PTR_FILE_BYTES: u64 = 64 * 1024;
const MAX_CAPTURED_STDERR_BYTES: usize = 256 * 1024;
const PARALLEL_THRESHOLD: usize = 128;
const PARALLEL_MAX_THREADS: usize = 8;
const PARALLEL_MIN_PER_THREAD: usize = 32;
const SHADOW_LOG_FILE: &str = "noop-shadow.log";
const NOOP_DIR_NAME: &str = ".forge-noop";
const NOOP_INDEX_DIR: &str = "noop-index";

/// Tight shell-noise denylist excluded from the bulk environment digest.
/// Any denylisted variable named in a unit's `dep-*` env-deps or a build
/// script's `rerun-if-env-changed` is explicitly recorded and checked on the
/// fast path (except `FORGE_FAST_NOOP` and `FORGE_TRACE`, which are stripped
/// from Cargo's child environment).
///
/// `FORGE_TURBO` is intentionally NOT denylisted so toggling it (which can
/// change effective linker or CGU cache settings) invalidates and seals cleanly.
const ENV_DENYLIST: &[&str] = &[
    "_",
    "OLDPWD",
    "SHLVL",
    "PS1",
    "PROMPT",
    "TERM_SESSION_ID",
    "WINDOWID",
    "SECURITYSESSIONID",
    FORGE_FAST_NOOP_ENV,
    "FORGE_TRACE",
];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Mode {
    Off,
    Shadow,
    Enforce,
}

impl Mode {
    pub(crate) fn from_env() -> Self {
        Self::from_vars(
            std::env::var_os(FORGE_FAST_NOOP_ENV).as_deref(),
            std::env::var_os(crate::front::FORGE_TURBO_ENV).as_deref(),
        )
    }

    #[cfg(test)]
    pub(crate) fn from_var(val: Option<&OsStr>) -> Self {
        Self::from_vars(val, None)
    }

    /// Resolve effective fast no-op mode from `FORGE_FAST_NOOP` and `FORGE_TURBO`.
    /// Any explicit non-empty `FORGE_FAST_NOOP` value always wins over `FORGE_TURBO`.
    pub(crate) fn from_vars(fast_noop: Option<&OsStr>, turbo: Option<&OsStr>) -> Self {
        if let Some(val) = fast_noop
            && val.to_str().is_none_or(|s| !s.trim().is_empty())
        {
            let Some(s) = val.to_str() else {
                return Self::Off;
            };
            return match s.trim().to_ascii_lowercase().as_str() {
                "1" | "true" | "yes" | "on" | "enforce" => Self::Enforce,
                "shadow" => Self::Shadow,
                _ => Self::Off,
            };
        }
        if crate::front::parse_turbo_var(turbo).0 {
            Self::Enforce
        } else {
            Self::Off
        }
    }

    pub(crate) fn is_active(self) -> bool {
        self != Self::Off
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ColorChoice {
    Auto = 0,
    Always = 1,
    Never = 2,
}

impl ColorChoice {
    fn from_u8(v: u8) -> Option<Self> {
        match v {
            0 => Some(Self::Auto),
            1 => Some(Self::Always),
            2 => Some(Self::Never),
            _ => None,
        }
    }

    fn parse(s: &str) -> Option<Self> {
        match s {
            "auto" => Some(Self::Auto),
            "always" => Some(Self::Always),
            "never" => Some(Self::Never),
            _ => None,
        }
    }
}

/// Information extracted from raw `argv` before alias expansion or TOML parse.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct EligibleInvocation {
    pub mode: Mode,
    pub quiet: bool,
    pub color: Option<ColorChoice>,
    pub release: bool,
    pub profile_arg: Option<String>,
    pub cwd: PathBuf,
    pub forge_exe: PathBuf,
    pub forge_exe_id: FileIdentity,
    pub raw_argv: Vec<String>,
    pub env_digest: [u8; 32],
    pub key: [u8; 32],
    pub key_hex: String,
    pub started: Instant,
}

/// Check whether `args` and current environment are eligible for the direct
/// no-op seal fast path and JSON injection. Runs BEFORE alias expansion,
/// toolchain lookup, plugin checks, or TOML parsing.
pub(crate) fn check_eligible(args: &[String], timings_log: Option<&Path>) -> Option<EligibleInvocation> {
    let mode = Mode::from_env();
    if !mode.is_active() || timings_log.is_some() {
        return None;
    }
    if crate::front::from_plugin() {
        return None;
    }
    if forge::ir::time::enabled()
        || std::env::var_os("FORGE_VERBOSE").is_some()
        || std::env::var_os("FORGE_EXPLAIN_MISSES").is_some_and(|v| !v.is_empty() && v != "0")
        || env_cargo_term_verbose()
        // The profile's contents are not among the files a seal checks.
        || std::env::var_os(crate::wrapper::PGO_USE_ENV).is_some_and(|v| !v.is_empty())
    {
        return None;
    }

    let parsed = parse_raw_eligibility(args)?;
    let cwd = std::env::current_dir().ok()?;
    let forge_exe = std::env::current_exe().ok()?;
    let forge_exe_id = FileIdentity::from_path(&forge_exe)?;
    let env_digest = compute_env_digest(std::env::vars_os());
    let key = compute_seal_key(&cwd, args, &forge_exe, &forge_exe_id, &env_digest);
    let key_hex = crate::hash::hex(&key[..16]);

    Some(EligibleInvocation {
        mode,
        quiet: parsed.quiet,
        color: parsed.color,
        release: parsed.release,
        profile_arg: parsed.profile_arg,
        cwd,
        forge_exe,
        forge_exe_id,
        raw_argv: args.to_vec(),
        env_digest,
        key,
        key_hex,
        started: Instant::now(),
    })
}

#[derive(Debug, PartialEq, Eq)]
struct RawEligibility {
    quiet: bool,
    color: Option<ColorChoice>,
    release: bool,
    profile_arg: Option<String>,
}

/// Pure argument scanner for fast-path eligibility (pre-alias, zero I/O).
fn parse_raw_eligibility(args: &[String]) -> Option<RawEligibility> {
    let mut i = 0;
    // Optional leading +toolchain selector.
    if let Some(first) = args.first()
        && first.starts_with('+')
    {
        if first.len() == 1 {
            return None;
        }
        i = 1;
    }

    let mut subcommand: Option<&str> = None;
    let mut quiet = false;
    let mut color = None;
    let mut release = false;
    let mut profile_arg: Option<String> = None;

    while i < args.len() {
        let arg = args[i].as_str();
        i += 1;

        // Disallow `--` pass-through tokens (build/check do not use them).
        if arg == "--" {
            return None;
        }

        // Disallowed flags anywhere in argv.
        if matches!(
            arg,
            "--message-format"
                | "--verbose"
                | "--timings"
                | "--unit-graph"
                | "--build-plan"
                | "--artifact-dir"
                | "--out-dir"
                | "--future-incompat-report"
                | "--help"
                | "-h"
                | "--version"
                | "-V"
                | "--explain-misses"
                | "-Z"
        ) {
            return None;
        }
        if arg.starts_with("--message-format=")
            || arg.starts_with("--timings=")
            || arg.starts_with("--artifact-dir=")
            || arg.starts_with("--out-dir=")
            || arg.starts_with("-Z")
        {
            return None;
        }

        // Flags that take a separate value: skip their value so value tokens
        // like `-p foo-v` or `--config ...` aren't mistaken for subcommands or flags.
        if let Some(val) = arg.strip_prefix("--color=") {
            color = Some(ColorChoice::parse(val)?);
            continue;
        }
        if arg == "--color" {
            let val = args.get(i)?.as_str();
            i += 1;
            color = Some(ColorChoice::parse(val)?);
            continue;
        }
        if let Some(val) = arg.strip_prefix("--profile=") {
            profile_arg = Some(val.to_string());
            continue;
        }
        if arg == "--profile" {
            let val = args.get(i)?.as_str();
            i += 1;
            profile_arg = Some(val.to_string());
            continue;
        }
        if arg == "--release" {
            release = true;
            continue;
        }
        if arg == "--quiet" {
            quiet = true;
            continue;
        }

        // Separate-value long flags (Cargo + Forge).
        if matches!(
            arg,
            "--config"
                | "--package"
                | "--exclude"
                | "--bin"
                | "--example"
                | "--test"
                | "--bench"
                | "--features"
                | "--jobs"
                | "--target"
                | "--target-dir"
                | "--manifest-path"
                | "--lockfile-path"
                | "--power"
        ) {
            // Must have a value following.
            args.get(i)?;
            i += 1;
            continue;
        }

        if arg.starts_with("--") {
            // Other long flags (`--all-targets`, `--workspace`, `--lib`, `--bins`,
            // `--llvm`, `--unwind`, `--no-store`, `--offline`, `--frozen`, `--locked`,
            // `--features=...`, `--package=...`, `--target=...`, etc.).
            continue;
        }

        if arg.starts_with('-') && arg.len() > 1 {
            // Short option or cluster: walk characters.
            let bytes = &arg.as_bytes()[1..];
            let mut idx = 0;
            while idx < bytes.len() {
                match bytes[idx] {
                    // Disallowed short flags.
                    b'v' | b'h' | b'V' | b'Z' => return None,
                    b'q' => {
                        quiet = true;
                        idx += 1;
                    }
                    b'r' => {
                        release = true;
                        idx += 1;
                    }
                    // Short options that take a value (attached rest of arg or next arg).
                    b'p' | b'j' | b'F' | b'C' => {
                        if idx + 1 == bytes.len() {
                            args.get(i)?;
                            i += 1;
                        }
                        break;
                    }
                    // Unknown short flag: fail closed.
                    _ => return None,
                }
            }
            continue;
        }

        // Positional token: must be the subcommand (first positional only).
        if subcommand.is_none() {
            if matches!(arg, "build" | "b" | "check" | "c") {
                subcommand = Some(arg);
            } else {
                return None;
            }
        } else {
            // Extra unexpected positional arg for build/check: fail closed.
            return None;
        }
    }

    subcommand?;
    Some(RawEligibility { quiet, color, release, profile_arg })
}

fn is_env_denylisted(name: &OsStr) -> bool {
    name.to_str().is_some_and(|s| ENV_DENYLIST.contains(&s))
}

/// BLAKE3 digest of all environment variables sorted by key, excluding ONLY
/// the documented shell-noise denylist.
pub(crate) fn compute_env_digest(vars: impl Iterator<Item = (OsString, OsString)>) -> [u8; 32] {
    let mut entries: Vec<(Vec<u8>, Vec<u8>)> = vars
        .filter(|(k, _)| !is_env_denylisted(k))
        .map(|(k, v)| (encode_os_bytes(&k), encode_os_bytes(&v)))
        .collect();
    entries.sort();
    let mut h = Hasher::derive_key("forge noop seal v1 env");
    for (k, v) in entries {
        h.field(k);
        h.field(v);
    }
    *blake3::Hash::from_bytes(hex_to_32(&h.hex())).as_bytes()
}

fn hex_to_32(hex: &str) -> [u8; 32] {
    let mut out = [0u8; 32];
    let bytes = hex.as_bytes();
    for (i, slot) in out.iter_mut().enumerate() {
        let hi = hex_nibble(bytes.get(i * 2).copied().unwrap_or(b'0'));
        let lo = hex_nibble(bytes.get(i * 2 + 1).copied().unwrap_or(b'0'));
        *slot = (hi << 4) | lo;
    }
    out
}

fn hex_nibble(b: u8) -> u8 {
    match b {
        b'0'..=b'9' => b - b'0',
        b'a'..=b'f' => b - b'a' + 10,
        b'A'..=b'F' => b - b'A' + 10,
        _ => 0,
    }
}

fn compute_seal_key(
    cwd: &Path,
    argv: &[String],
    forge_exe: &Path,
    forge_exe_id: &FileIdentity,
    env_digest: &[u8; 32],
) -> [u8; 32] {
    let mut h = Hasher::derive_key("forge noop seal v1 key");
    h.field(SCHEMA_VERSION.to_le_bytes());
    h.field(encode_os_bytes(cwd.as_os_str()));
    h.field((argv.len() as u64).to_le_bytes());
    for a in argv {
        h.field(a.as_bytes());
    }
    h.field(encode_os_bytes(forge_exe.as_os_str()));
    let mut id_buf = Vec::with_capacity(64);
    encode_identity(forge_exe_id, &mut id_buf);
    h.field(&id_buf);
    h.field(env_digest);
    hex_to_32(&h.hex())
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum EntryExpect {
    Absent,
    Present(FileIdentity),
    PresentDir(FileIdentity),
    /// Uplifted artifact copy directly under `<profile>/` or `<profile>/examples/`
    /// (and its sibling `.d`/`.pdb`). Cargo re-links/re-clones these on every
    /// no-op, so their inode/ctime refreshes during a Cargo run, while the
    /// backing artifact in `out/`/`deps/` and all fingerprints stay strictly
    /// settled `< run_started`. On the fast path, `PresentUplift` is verified
    /// identically to `Present` (exact `FileIdentity` + settled).
    PresentUplift(FileIdentity),
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct WatchedEntry {
    pub path: PathBuf,
    pub expect: EntryExpect,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct NoopSeal {
    pub pending: bool,
    pub term_quiet: bool,
    pub term_color: ColorChoice,
    pub created_unix_secs: u64,
    pub key: [u8; 32],
    pub env_digest: [u8; 32],
    pub forge_exe_id: FileIdentity,
    pub cwd: PathBuf,
    pub seal_path: PathBuf,
    pub profile_name: String,
    pub profile_desc: String,
    pub raw_argv: Vec<String>,
    pub lock_paths: Vec<PathBuf>,
    pub replay_notes: Vec<String>,
    pub extra_env_checks: Vec<(String, Option<Vec<u8>>)>,
    pub entries: Vec<WatchedEntry>,
}

impl NoopSeal {
    /// Deterministic digest of the tracked state (`entries`, `extra_env_checks`,
    /// `replay_notes`, profile description) used to verify `I_pre == I_post`
    /// when promoting a `pending` seal to `active`.
    pub(crate) fn state_digest(&self) -> [u8; 32] {
        let mut h = Hasher::derive_key("forge noop seal v1 state");
        h.field(self.profile_name.as_bytes());
        h.field(self.profile_desc.as_bytes());
        h.field([self.term_quiet as u8, self.term_color as u8]);
        h.field((self.replay_notes.len() as u64).to_le_bytes());
        for note in &self.replay_notes {
            h.field(note.as_bytes());
        }
        h.field((self.extra_env_checks.len() as u64).to_le_bytes());
        for (k, v) in &self.extra_env_checks {
            h.field(k.as_bytes());
            match v {
                Some(bytes) => {
                    h.field([1u8]);
                    h.field(bytes);
                }
                None => h.field([0u8]),
            }
        }
        h.field((self.entries.len() as u64).to_le_bytes());
        let mut id_buf = Vec::with_capacity(64);
        for e in &self.entries {
            h.field(encode_os_bytes(e.path.as_os_str()));
            match e.expect {
                EntryExpect::Absent => h.field([0u8]),
                EntryExpect::Present(id) => {
                    h.field([1u8]);
                    id_buf.clear();
                    encode_identity(&id, &mut id_buf);
                    h.field(&id_buf);
                }
                EntryExpect::PresentDir(id) => {
                    h.field([2u8]);
                    id_buf.clear();
                    encode_identity(&id, &mut id_buf);
                    h.field(&id_buf);
                }
                EntryExpect::PresentUplift(_) => {
                    // Uplift inode/ctime refreshes when Cargo re-clones on a no-op;
                    // its backing artifact in `out/`/`deps/` is hashed in full above.
                    h.field([3u8]);
                }
            }
        }
        hex_to_32(&h.hex())
    }

    pub(crate) fn encode(&self) -> Option<Vec<u8>> {
        let mut out = Vec::with_capacity(self.entries.len() * 128 + 512);
        out.extend_from_slice(SEAL_MAGIC);
        out.extend_from_slice(&SCHEMA_VERSION.to_le_bytes());
        let flags = (self.pending as u8) | ((self.term_quiet as u8) << 1) | ((self.term_color as u8) << 2);
        out.push(flags);
        out.extend_from_slice(&self.created_unix_secs.to_le_bytes());
        out.extend_from_slice(&self.key);
        out.extend_from_slice(&self.env_digest);
        encode_identity(&self.forge_exe_id, &mut out);
        encode_path(&self.cwd, &mut out)?;
        encode_path(&self.seal_path, &mut out)?;
        encode_str(&self.profile_name, &mut out)?;
        encode_str(&self.profile_desc, &mut out)?;

        out.extend_from_slice(&u32::try_from(self.raw_argv.len()).ok()?.to_le_bytes());
        for a in &self.raw_argv {
            encode_str(a, &mut out)?;
        }

        out.extend_from_slice(&u32::try_from(self.lock_paths.len()).ok()?.to_le_bytes());
        for lp in &self.lock_paths {
            encode_path(lp, &mut out)?;
        }

        out.extend_from_slice(&u32::try_from(self.replay_notes.len()).ok()?.to_le_bytes());
        for note in &self.replay_notes {
            encode_str(note, &mut out)?;
        }

        out.extend_from_slice(&u32::try_from(self.extra_env_checks.len()).ok()?.to_le_bytes());
        for (k, v) in &self.extra_env_checks {
            encode_str(k, &mut out)?;
            match v {
                None => out.push(0),
                Some(bytes) => {
                    out.push(1);
                    encode_bytes(bytes, &mut out)?;
                }
            }
        }

        out.extend_from_slice(&u32::try_from(self.entries.len()).ok()?.to_le_bytes());
        for e in &self.entries {
            encode_path(&e.path, &mut out)?;
            match e.expect {
                EntryExpect::Absent => out.push(0),
                EntryExpect::Present(id) => {
                    out.push(1);
                    encode_identity(&id, &mut out);
                }
                EntryExpect::PresentDir(id) => {
                    out.push(2);
                    encode_identity(&id, &mut out);
                }
                EntryExpect::PresentUplift(id) => {
                    out.push(3);
                    encode_identity(&id, &mut out);
                }
            }
        }

        let checksum = blake3::hash(&out);
        out.extend_from_slice(checksum.as_bytes());
        Some(out)
    }

    pub(crate) fn decode(bytes: &[u8]) -> Option<Self> {
        if bytes.len() < SEAL_MAGIC.len() + 4 + 32 {
            return None;
        }
        let payload_len = bytes.len() - 32;
        let payload = &bytes[..payload_len];
        let expected_sum = &bytes[payload_len..];
        if blake3::hash(payload).as_bytes() != expected_sum {
            return None;
        }
        if payload.get(..SEAL_MAGIC.len()) != Some(SEAL_MAGIC.as_slice()) {
            return None;
        }
        let mut r = Reader::new(&payload[SEAL_MAGIC.len()..]);
        let version = r.take_u32()?;
        if version != SCHEMA_VERSION {
            return None;
        }
        let flags = r.take_u8()?;
        let pending = (flags & 1) != 0;
        let term_quiet = (flags & 2) != 0;
        let term_color = ColorChoice::from_u8((flags >> 2) & 3)?;
        let created_unix_secs = r.take_u64()?;
        let key = r.take_32()?;
        let env_digest = r.take_32()?;
        let forge_exe_id = r.take_identity()?;
        let cwd = r.take_path()?;
        let seal_path = r.take_path()?;
        let profile_name = r.take_string()?;
        let profile_desc = r.take_string()?;

        let argv_len = r.take_u32()? as usize;
        if argv_len > 4096 {
            return None;
        }
        let mut raw_argv = Vec::with_capacity(argv_len);
        for _ in 0..argv_len {
            raw_argv.push(r.take_string()?);
        }

        let lock_len = r.take_u32()? as usize;
        if lock_len > 64 {
            return None;
        }
        let mut lock_paths = Vec::with_capacity(lock_len);
        for _ in 0..lock_len {
            lock_paths.push(r.take_path()?);
        }

        let notes_len = r.take_u32()? as usize;
        if notes_len > 256 {
            return None;
        }
        let mut replay_notes = Vec::with_capacity(notes_len);
        for _ in 0..notes_len {
            replay_notes.push(r.take_string()?);
        }

        let extra_env_len = r.take_u32()? as usize;
        if extra_env_len > 256 {
            return None;
        }
        let mut extra_env_checks = Vec::with_capacity(extra_env_len);
        for _ in 0..extra_env_len {
            let k = r.take_string()?;
            let v = match r.take_u8()? {
                0 => None,
                1 => Some(r.take_bytes()?.to_vec()),
                _ => return None,
            };
            extra_env_checks.push((k, v));
        }

        let entry_len = r.take_u32()? as usize;
        if entry_len > MAX_SEAL_ENTRIES {
            return None;
        }
        let mut entries = Vec::with_capacity(entry_len);
        for _ in 0..entry_len {
            let path = r.take_path()?;
            let expect = match r.take_u8()? {
                0 => EntryExpect::Absent,
                1 => EntryExpect::Present(r.take_identity()?),
                2 => EntryExpect::PresentDir(r.take_identity()?),
                3 => EntryExpect::PresentUplift(r.take_identity()?),
                _ => return None,
            };
            entries.push(WatchedEntry { path, expect });
        }

        if !r.is_eof() {
            return None;
        }

        Some(Self {
            pending,
            term_quiet,
            term_color,
            created_unix_secs,
            key,
            env_digest,
            forge_exe_id,
            cwd,
            seal_path,
            profile_name,
            profile_desc,
            raw_argv,
            lock_paths,
            replay_notes,
            extra_env_checks,
            entries,
        })
    }
}

/// Outcome of the early fast-path probe at the top of `front::cargo_with`.
#[derive(Debug)]
pub(crate) enum FastPathProbe {
    /// Enforcing mode hit: Cargo was NOT spawned; replay has already been
    /// printed; exit 0 immediately.
    HitExitZero,
    /// Proceed with the normal Cargo path (with JSON injection enabled).
    RunNormal(Box<NormalRunState>),
}

/// State carried from the early fast-path probe into `run_cargo_traced` so
/// post-run sealing can promote `pending -> active` (`I_pre == I_post`) and
/// shadow mode can compare our verdict against Cargo's actual result.
#[derive(Clone, Debug)]
pub(crate) struct NormalRunState {
    pub inv: EligibleInvocation,
    /// If a `pending` or `active` seal existed for this key AND all its
    /// identities matched BEFORE Cargo ran, this holds its `state_digest()`.
    pub pre_verified_digest: Option<[u8; 32]>,
    /// In `Shadow` mode: whether an `active` seal verified cleanly (meaning
    /// enforcing mode would have skipped Cargo).
    pub shadow_would_skip: bool,
    /// Existing seal path (if any) so we can remove a stale seal on dirty builds.
    pub existing_seal_path: Option<PathBuf>,
}

fn noop_trace_enabled() -> bool {
    std::env::var_os("FORGE_TRACE").is_some_and(|v| v.to_string_lossy().contains("noop"))
}

fn noop_trace(msg: impl AsRef<str>) {
    if noop_trace_enabled() {
        eprintln!("forge: noop-seal: {}", msg.as_ref());
    }
}

fn env_cargo_bool_true(name: &str) -> bool {
    std::env::var_os(name)
        .and_then(|v| v.into_string().ok())
        .is_some_and(|s| matches!(s.trim().to_ascii_lowercase().as_str(), "true" | "1"))
}

/// Returns `true` if `CARGO_TERM_VERBOSE` is set to any value other than empty,
/// `false`, or `0` (fails closed on unrecognized values).
fn env_cargo_term_verbose() -> bool {
    let Some(val) = std::env::var_os("CARGO_TERM_VERBOSE") else {
        return false;
    };
    let Some(s) = val.to_str() else {
        return true;
    };
    !matches!(s.trim().to_ascii_lowercase().as_str(), "" | "false" | "0")
}

fn read_capped(path: &Path, max_bytes: u64) -> io::Result<Vec<u8>> {
    let file = File::open(path)?;
    let len = file.metadata()?.len();
    if len > max_bytes {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("file exceeds {max_bytes}-byte cap ({len} bytes)"),
        ));
    }
    let mut buf = Vec::with_capacity(usize::try_from(len).unwrap_or(0));
    file.take(max_bytes + 1).read_to_end(&mut buf)?;
    if buf.len() as u64 > max_bytes {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("file grew past {max_bytes}-byte cap while reading"),
        ));
    }
    Ok(buf)
}

/// Rebuild a path from its components so `/` separators become native `\` on
/// Windows (important when a path carries a `\\?\` verbatim prefix where Win32
/// does not normalize forward slashes).
fn normalize_path(path: &Path) -> PathBuf {
    let mut out = PathBuf::new();
    for comp in path.components() {
        out.push(comp.as_os_str());
    }
    out
}

/// Join `rel` onto `base`, normalizing path separators across platforms so
/// relative paths containing `/` never break `\\?\` verbatim prefixes on Windows.
fn join_rel_normalized(base: &Path, rel: &Path) -> PathBuf {
    if rel.is_absolute() {
        return normalize_path(rel);
    }
    let mut out = base.to_path_buf();
    for comp in rel.components() {
        match comp {
            Component::CurDir => {}
            other => out.push(other.as_os_str()),
        }
    }
    out
}

/// Try the O(1) direct no-op seal fast path.
///
/// Runs FIRST in `front::cargo_with`, before alias expansion, toolchain
/// resolution, plugin lookup, or TOML parsing.
pub(crate) fn try_fast_path(inv: EligibleInvocation) -> FastPathProbe {
    let run_normal = |inv, pre_verified_digest, shadow_would_skip, existing_seal_path| {
        FastPathProbe::RunNormal(Box::new(NormalRunState {
            inv,
            pre_verified_digest,
            shadow_would_skip,
            existing_seal_path,
        }))
    };

    let seal_path = locate_seal_path(&inv);
    let Some(seal_path) = seal_path else {
        noop_trace("miss: no seal file located");
        return run_normal(inv, None, false, None);
    };

    let Ok(bytes) = read_capped(&seal_path, MAX_SEAL_FILE_BYTES) else {
        noop_trace(format!("miss: failed to read seal {}", seal_path.display()));
        return run_normal(inv, None, false, None);
    };

    let Some(seal) = NoopSeal::decode(&bytes) else {
        noop_trace(format!("miss: seal decode/checksum failed {}", seal_path.display()));
        return run_normal(inv, None, false, Some(seal_path));
    };

    // Header match against this invocation.
    if seal.key != inv.key
        || seal.env_digest != inv.env_digest
        || seal.forge_exe_id != inv.forge_exe_id
        || seal.cwd != inv.cwd
        || seal.raw_argv != inv.raw_argv
        || seal.seal_path != seal_path
    {
        noop_trace("miss: seal header mismatch");
        return run_normal(inv, None, false, Some(seal_path));
    }

    // 24h TTL check (forces a real Cargo run to refresh Cargo's global cache tracker).
    let now = SystemTime::now();
    let now_secs = now.duration_since(UNIX_EPOCH).map_or(0, |d| d.as_secs());
    if now_secs < seal.created_unix_secs || now_secs - seal.created_unix_secs > SEAL_TTL.as_secs() {
        noop_trace("miss: seal TTL expired");
        return run_normal(inv, None, false, Some(seal_path));
    }

    // Check any denylisted env vars explicitly referenced by dep-info or build scripts.
    if !verify_extra_env(&seal.extra_env_checks) {
        noop_trace("miss: extra env dep changed");
        return run_normal(inv, None, false, Some(seal_path));
    }

    // Non-blocking exclusive try_lock on Cargo's build-dir lock(s).
    let Some(_locks) = try_lock_cargo_locks(&seal.lock_paths) else {
        noop_trace("miss: cargo build-dir lock busy or missing");
        return run_normal(inv, None, false, Some(seal_path));
    };

    // Verify all recorded identities in S (parallel when large, sequential otherwise).
    if !verify_entries(&seal.entries, now) {
        if noop_trace_enabled() {
            for e in &seal.entries {
                if !verify_one(e, now) {
                    noop_trace(format!(
                        "miss: entry failed verification: {} (expected {:?})",
                        e.path.display(),
                        e.expect
                    ));
                    break;
                }
            }
        }
        return run_normal(inv, None, false, Some(seal_path));
    }

    // Everything in S verified cleanly!
    if seal.pending {
        // Still pending: carry pre-run state digest so this run can promote to active.
        noop_trace("pending seal verified cleanly before Cargo; promoting on post-run match");
        let digest = seal.state_digest();
        return run_normal(inv, Some(digest), false, Some(seal_path));
    }

    // Active seal verified!
    match inv.mode {
        Mode::Enforce => {
            emit_replay_output(&inv, &seal);
            FastPathProbe::HitExitZero
        }
        Mode::Shadow => {
            let digest = seal.state_digest();
            run_normal(inv, Some(digest), true, Some(seal_path))
        }
        Mode::Off => unreachable!(),
    }
}

fn pointer_path(forge_home: &Path, key_hex: &str) -> PathBuf {
    forge_home.join("cache").join(NOOP_INDEX_DIR).join(format!("{key_hex}.ptr"))
}

fn locate_seal_path(inv: &EligibleInvocation) -> Option<PathBuf> {
    let ptr = pointer_path(&store::forge_home(), &inv.key_hex);
    if let Ok(bytes) = read_capped(&ptr, MAX_PTR_FILE_BYTES)
        && let Some(path) = decode_os_bytes(&bytes).map(PathBuf::from)
        && path.is_file()
    {
        return Some(path);
    }

    // O(1) fallback under `./target/<profile>/.forge-noop/<key>.seal` if index
    // pointer was wiped.
    let profile_dir = match inv.profile_arg.as_deref() {
        Some("dev") => "debug",
        Some("test") => "debug",
        Some("release") | Some("bench") => "release",
        Some(other) => other,
        None if inv.release => "release",
        None => "debug",
    };
    let candidate = inv
        .cwd
        .join("target")
        .join(profile_dir)
        .join(NOOP_DIR_NAME)
        .join(format!("{}.seal", inv.key_hex));
    candidate.is_file().then_some(candidate)
}

fn verify_extra_env(checks: &[(String, Option<Vec<u8>>)]) -> bool {
    for (name, expected) in checks {
        let actual = std::env::var_os(name).map(|v| encode_os_bytes(&v));
        if &actual != expected {
            return false;
        }
    }
    true
}

struct LockGuard(Vec<File>);

impl Drop for LockGuard {
    fn drop(&mut self) {
        for f in &self.0 {
            let _ = f.unlock();
        }
    }
}

/// Non-blocking exclusive `try_lock` on Cargo's recorded build-dir lock files.
/// Returns `None` if any lock is held or cannot be locked.
fn try_lock_cargo_locks(paths: &[PathBuf]) -> Option<LockGuard> {
    let mut held: Vec<File> = Vec::with_capacity(paths.len());
    for path in paths {
        let file = match File::options().read(true).write(true).open(path) {
            Ok(f) => f,
            // Lock file missing (e.g. target dir cleaned): fail closed.
            Err(_) => {
                for f in &held {
                    let _ = f.unlock();
                }
                return None;
            }
        };
        if file.try_lock().is_err() {
            for f in &held {
                let _ = f.unlock();
            }
            return None;
        }
        held.push(file);
    }
    Some(LockGuard(held))
}

fn verify_one(entry: &WatchedEntry, now: SystemTime) -> bool {
    match entry.expect {
        EntryExpect::Absent => {
            matches!(fs::symlink_metadata(&entry.path), Err(e) if e.kind() == io::ErrorKind::NotFound)
        }
        EntryExpect::Present(expected) | EntryExpect::PresentUplift(expected) => {
            FileIdentity::from_path(&entry.path).is_some_and(|id| id == expected && id.settled(now))
        }
        EntryExpect::PresentDir(expected) => matches!(
            FileIdentity::dir_from_path(&entry.path),
            DirIdentity::Dir(Some(id)) if id == expected && id.settled(now)
        ),
    }
}

pub(crate) fn verify_entries(entries: &[WatchedEntry], now: SystemTime) -> bool {
    if entries.len() < PARALLEL_THRESHOLD {
        return entries.iter().all(|e| verify_one(e, now));
    }
    let threads = std::thread::available_parallelism()
        .map_or(1, |n| n.get())
        .min(PARALLEL_MAX_THREADS)
        .min(entries.len() / PARALLEL_MIN_PER_THREAD)
        .max(1);
    if threads <= 1 {
        return entries.iter().all(|e| verify_one(e, now));
    }

    let failed = AtomicBool::new(false);
    let chunk = entries.len().div_ceil(threads);
    std::thread::scope(|s| {
        let mut handles = Vec::with_capacity(threads);
        for slice in entries.chunks(chunk) {
            let failed = &failed;
            if let Ok(h) = std::thread::Builder::new().spawn_scoped(s, move || {
                for entry in slice {
                    if failed.load(Ordering::Relaxed) {
                        return;
                    }
                    if !verify_one(entry, now) {
                        failed.store(true, Ordering::Relaxed);
                        return;
                    }
                }
            }) {
                handles.push(h);
            } else {
                for entry in slice {
                    if failed.load(Ordering::Relaxed) {
                        break;
                    }
                    if !verify_one(entry, now) {
                        failed.store(true, Ordering::Relaxed);
                        break;
                    }
                }
            }
        }
        for h in handles {
            if h.join().is_err() {
                failed.store(true, Ordering::Relaxed);
            }
        }
    });
    !failed.load(Ordering::Relaxed)
}

fn should_use_color(cli_color: Option<ColorChoice>, config_color: ColorChoice) -> bool {
    use std::io::IsTerminal;
    let choice = cli_color
        .or_else(|| {
            std::env::var("CARGO_TERM_COLOR")
                .ok()
                .and_then(|v| ColorChoice::parse(v.trim()))
        })
        .unwrap_or(config_color);
    match choice {
        ColorChoice::Always => true,
        ColorChoice::Never => false,
        ColorChoice::Auto => {
            if std::env::var_os("NO_COLOR").is_some_and(|v| !v.is_empty()) {
                return false;
            }
            if std::env::var_os("CLICOLOR_FORCE").is_some_and(|v| !v.is_empty() && v != "0") {
                return true;
            }
            if std::env::var_os("CLICOLOR").is_some_and(|v| v == "0") {
                return false;
            }
            match std::env::var_os("TERM") {
                Some(t) if t == "dumb" => return false,
                #[cfg(unix)]
                None => return false,
                _ => {}
            }
            io::stderr().is_terminal()
        }
    }
}

fn format_finished_line(profile_name: &str, profile_desc: &str, elapsed: Duration, color: bool) -> String {
    let secs = elapsed.as_secs_f64();
    if color {
        format!("\x1b[1m\x1b[92m    Finished\x1b[0m `{profile_name}` profile [{profile_desc}] target(s) in {secs:.2}s\n")
    } else {
        format!("    Finished `{profile_name}` profile [{profile_desc}] target(s) in {secs:.2}s\n")
    }
}

fn emit_replay_output(inv: &EligibleInvocation, seal: &NoopSeal) {
    let mut err = io::stderr().lock();
    for line in &seal.replay_notes {
        let _ = writeln!(err, "{line}");
    }
    let quiet = inv.quiet || env_cargo_bool_true("CARGO_TERM_QUIET") || seal.term_quiet;
    if !quiet {
        let color = should_use_color(inv.color, seal.term_color);
        let finished = format_finished_line(&seal.profile_name, &seal.profile_desc, inv.started.elapsed(), color);
        let _ = err.write_all(finished.as_bytes());
    }
}

fn write_all_retry_eintr(out: &mut impl Write, mut buf: &[u8]) -> io::Result<()> {
    while !buf.is_empty() {
        match out.write(buf) {
            Ok(0) => return Err(io::Error::new(io::ErrorKind::WriteZero, "failed to write whole buffer")),
            Ok(n) => buf = &buf[n..],
            Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(e),
        }
    }
    Ok(())
}

/// Stream Cargo's stderr to our own stderr in real time while capturing up to
/// `MAX_CAPTURED_STDERR_BYTES` so sealing can refuse whenever Cargo printed any
/// warning or extra diagnostic line (P1).
pub(crate) fn tee_stderr<R: io::Read>(
    mut reader: R,
    captured: &mut Vec<u8>,
    truncated: &mut bool,
) -> io::Result<()> {
    let mut buf = [0u8; 4096];
    let mut stderr = io::stderr();
    let mut stderr_closed = false;
    loop {
        let n = match reader.read(&mut buf) {
            Ok(n) => n,
            Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(e),
        };
        if n == 0 {
            break;
        }
        let chunk = &buf[..n];
        if !stderr_closed {
            match write_all_retry_eintr(&mut stderr, chunk).and_then(|()| stderr.flush()) {
                Ok(()) => {}
                Err(e) if e.kind() == io::ErrorKind::BrokenPipe => stderr_closed = true,
                Err(_) => {}
            }
        }
        if !*truncated {
            let remaining = MAX_CAPTURED_STDERR_BYTES.saturating_sub(captured.len());
            if chunk.len() <= remaining {
                captured.extend_from_slice(chunk);
            } else {
                captured.extend_from_slice(&chunk[..remaining]);
                *truncated = true;
            }
        }
    }
    Ok(())
}

/// Strip ANSI CSI sequences (`\x1b[...<final>`) for inspection of Cargo's
/// stderr lines.
pub(crate) fn strip_ansi_csi(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let bytes = s.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == 0x1b && bytes.get(i + 1) == Some(&b'[') {
            i += 2;
            while i < bytes.len() {
                let b = bytes[i];
                i += 1;
                if (0x40..=0x7e).contains(&b) {
                    break;
                }
            }
            continue;
        }
        let ch = s[i..].chars().next().unwrap();
        out.push(ch);
        i += ch.len_utf8();
    }
    out
}

/// Verify that Cargo's captured stderr contains ONLY silence (quiet mode) or a
/// single standard `Finished ... target(s) in ...` status line. Any warning
/// (`warning: unused manifest key`, `no edition set`, `.cargo/config is
/// deprecated`, `Patch ... was not used`, etc.) or unexpected line fails closed
/// so a seal hit can never swallow Cargo's own warnings.
pub(crate) fn cargo_stderr_is_clean_noop(raw: &[u8]) -> Result<(), String> {
    let text = std::str::from_utf8(raw).map_err(|_| "cargo stderr was non-utf8".to_string())?;
    let stripped = strip_ansi_csi(text);
    let mut finished_count = 0usize;
    for raw_line in stripped.split('\n') {
        let visible = if raw_line.contains('\r') {
            let segments: Vec<&str> = raw_line.split('\r').collect();
            for seg in &segments[..segments.len() - 1] {
                let s = seg.trim();
                if s.contains("warning:") || s.contains("error:") || s.contains("note:") {
                    return Err(format!("cargo stderr had diagnostic before CR: {s}"));
                }
            }
            segments.last().copied().unwrap_or("")
        } else {
            raw_line
        };
        let trimmed = visible.trim();
        if trimmed.is_empty() {
            continue;
        }
        if trimmed.starts_with("Finished ") && trimmed.contains(" target(s) in ") {
            finished_count += 1;
            if finished_count > 1 {
                return Err("cargo stderr had multiple Finished lines".into());
            }
            continue;
        }
        return Err(format!("cargo stderr had extra line: {trimmed}"));
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Cargo JSON streaming capture (P2.1)
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
pub(crate) struct CapturedArtifact {
    pub fresh: bool,
    pub package_id: String,
    pub manifest_path: PathBuf,
    pub target_kinds: Vec<String>,
    pub target_name: String,
    pub profile_test: bool,
    pub filenames: Vec<PathBuf>,
    pub executable: Option<PathBuf>,
}

#[derive(Clone, Debug)]
pub(crate) struct CapturedBuildScript {
    pub package_id: String,
    pub out_dir: PathBuf,
}

#[derive(Default, Debug)]
pub(crate) struct CargoJsonCapture {
    pub artifacts: Vec<CapturedArtifact>,
    pub build_scripts: Vec<CapturedBuildScript>,
    pub build_finished_success: Option<bool>,
    pub saw_compiler_message: bool,
}

impl CargoJsonCapture {
    /// Drain Cargo's piped stdout line by line, parsing Cargo JSON messages
    /// without ever leaking them to user stdout, while passing through any
    /// non-Cargo-JSON lines unchanged.
    pub(crate) fn read_stream<R: io::Read>(&mut self, reader: R) -> io::Result<()> {
        let mut buf = BufReader::new(reader);
        let mut line = Vec::new();
        let mut stdout = io::stdout();
        let mut stdout_closed = false;
        loop {
            line.clear();
            let n = match buf.read_until(b'\n', &mut line) {
                Ok(n) => n,
                Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
                Err(e) => return Err(e),
            };
            if n == 0 {
                break;
            }
            if let Ok(text) = std::str::from_utf8(&line) {
                let trimmed = text.trim_end_matches(['\r', '\n']);
                if trimmed.starts_with('{')
                    && let Ok(val) = serde_json::from_str::<serde_json::Value>(trimmed)
                    && let Some(reason) = val.get("reason").and_then(|v| v.as_str())
                {
                    self.consume_message(reason, &val);
                    continue;
                }
            }
            if !stdout_closed {
                match write_all_retry_eintr(&mut stdout, &line).and_then(|()| stdout.flush()) {
                    Ok(()) => {}
                    Err(e) if e.kind() == io::ErrorKind::BrokenPipe => stdout_closed = true,
                    Err(_) => {}
                }
            }
        }
        Ok(())
    }

    fn consume_message(&mut self, reason: &str, val: &serde_json::Value) {
        match reason {
            "compiler-artifact" => {
                let Some(fresh) = val.get("fresh").and_then(|v| v.as_bool()) else {
                    return;
                };
                let Some(package_id) = val.get("package_id").and_then(|v| v.as_str()) else {
                    return;
                };
                let Some(manifest_path) = val.get("manifest_path").and_then(|v| v.as_str()) else {
                    return;
                };
                let target_kinds = val
                    .get("target")
                    .and_then(|t| t.get("kind"))
                    .and_then(|k| k.as_array())
                    .map(|arr| {
                        arr.iter()
                            .filter_map(|v| v.as_str().map(str::to_owned))
                            .collect()
                    })
                    .unwrap_or_default();
                let target_name = val
                    .get("target")
                    .and_then(|t| t.get("name"))
                    .and_then(|v| v.as_str())
                    .unwrap_or("")
                    .to_string();
                let profile_test = val
                    .get("profile")
                    .and_then(|p| p.get("test"))
                    .and_then(|v| v.as_bool())
                    .unwrap_or(false);
                let filenames = val
                    .get("filenames")
                    .and_then(|f| f.as_array())
                    .map(|arr| {
                        arr.iter()
                            .filter_map(|v| v.as_str().map(PathBuf::from))
                            .collect()
                    })
                    .unwrap_or_default();
                let executable = val
                    .get("executable")
                    .and_then(|v| v.as_str())
                    .map(PathBuf::from);
                self.artifacts.push(CapturedArtifact {
                    fresh,
                    package_id: package_id.to_string(),
                    manifest_path: PathBuf::from(manifest_path),
                    target_kinds,
                    target_name,
                    profile_test,
                    filenames,
                    executable,
                });
            }
            "build-script-executed" => {
                if let (Some(package_id), Some(out_dir)) = (
                    val.get("package_id").and_then(|v| v.as_str()),
                    val.get("out_dir").and_then(|v| v.as_str()),
                ) {
                    self.build_scripts.push(CapturedBuildScript {
                        package_id: package_id.to_string(),
                        out_dir: PathBuf::from(out_dir),
                    });
                }
            }
            "build-finished" => {
                self.build_finished_success = val.get("success").and_then(|v| v.as_bool());
            }
            "compiler-message" => {
                self.saw_compiler_message = true;
            }
            _ => {}
        }
    }
}

// ---------------------------------------------------------------------------
// Post-Cargo sealing & shadow verification (P2.2)
// ---------------------------------------------------------------------------

/// Context supplied by `front::run_cargo_traced` after Cargo finishes.
pub(crate) struct SealContext<'a> {
    pub state: &'a NormalRunState,
    pub run_started: SystemTime,
    pub cargo_success: bool,
    pub capture: &'a CargoJsonCapture,
    pub captured_stderr: &'a [u8],
    pub stderr_truncated: bool,
    pub session_log: &'a str,
    pub cwd: &'a Path,
    pub project_dir: &'a Path,
    pub ws_root: Option<&'a Path>,
    pub build_dir: Option<&'a Path>,
    pub profile_name: &'a str,
    pub profile_dir_name: &'a str,
    pub profile_desc: String,
    pub targets: &'a [String],
    pub config_overrides: &'a [String],
    pub rustc_path: &'a Path,
    pub cargo_path: &'a Path,
    pub rustdoc_path: &'a Path,
    pub sysroot: &'a Path,
    pub host_target: &'a str,
    pub plugin_path: Option<&'a Path>,
    pub store_root: &'a Path,
    pub rustc_id: &'a str,
    pub backend_id: Option<&'a str>,
    pub eager_note: Option<&'a Path>,
    /// Encoded `__FORGE_LINKER` value forwarded to the wrapper, if any.
    pub linker_env: Option<&'a str>,
    pub replay_notes: Vec<String>,
}

/// Complete post-run shadow comparison and seal update (`pending` / `active`).
pub(crate) fn finalize_after_cargo(ctx: &SealContext<'_>) {
    let cargo_noop_reason = check_cargo_was_noop(ctx);
    let cargo_was_noop = cargo_noop_reason.is_none();

    // Shadow mode comparison: detect any FALSE_FRESH disagreement!
    if ctx.state.inv.mode == Mode::Shadow && ctx.state.shadow_would_skip && !cargo_was_noop {
        let reason = cargo_noop_reason.as_deref().unwrap_or("unknown");
        log_shadow_disagreement(
            &store::forge_home(),
            ctx.cwd,
            &ctx.state.inv.raw_argv,
            reason,
        );
    }

    if !cargo_was_noop {
        if let Some(reason) = &cargo_noop_reason {
            noop_trace(format!("not noop: {reason}"));
        }
        // Build did real work or failed: remove any stale seal for this key so
        // it cannot stay around until overwritten.
        if let Some(old) = &ctx.state.existing_seal_path {
            let _ = fs::remove_file(old);
        }
        return;
    }

    // Attempt to construct a complete, settled, sound identity set S.
    let mut seal = match build_seal(ctx) {
        Ok(seal) => seal,
        Err(why) => {
            noop_trace(format!("skip: {why}"));
            if let Some(old) = &ctx.state.existing_seal_path {
                let _ = fs::remove_file(old);
            }
            return;
        }
    };

    // Two-phase lifecycle:
    // - If a previous seal's S matched BEFORE Cargo ran (`pre_verified_digest`)
    //   and equals `I_post` (`seal.state_digest()`), promote to `active` (`pending = false`).
    // - Otherwise write as `pending = true` so the next clean no-op promotes it.
    let post_digest = seal.state_digest();
    seal.pending = ctx.state.pre_verified_digest != Some(post_digest);
    noop_trace(if seal.pending {
        format!(
            "wrote pending seal ({} entries, pre_verified={})",
            seal.entries.len(),
            ctx.state.pre_verified_digest.is_some()
        )
    } else {
        format!("promoted active seal ({} entries)", seal.entries.len())
    });

    write_seal_atomic(&seal, &ctx.state.inv.key_hex);
}

fn check_cargo_was_noop(ctx: &SealContext<'_>) -> Option<String> {
    if !ctx.cargo_success {
        return Some("cargo exited non-zero".into());
    }
    if ctx.capture.build_finished_success == Some(false) {
        return Some("cargo build-finished reported success=false".into());
    }
    if ctx.capture.saw_compiler_message {
        return Some("cargo emitted compiler-message".into());
    }
    if ctx.stderr_truncated {
        return Some("cargo stderr exceeded capture cap".into());
    }
    if let Err(why) = cargo_stderr_is_clean_noop(ctx.captured_stderr) {
        return Some(why);
    }
    if ctx.capture.artifacts.is_empty() {
        return Some("no compiler-artifact messages".into());
    }
    if !ctx.session_log.is_empty() {
        return Some("wrapper session log non-empty".into());
    }
    if let Some(dirty) = ctx.capture.artifacts.iter().find(|a| !a.fresh) {
        return Some(format!("artifact not fresh: {} ({})", dirty.target_name, dirty.package_id));
    }
    // Check that no build script actually ran during this Cargo invocation.
    for bs in &ctx.capture.build_scripts {
        let Some(paths) = resolve_build_script_paths(&bs.out_dir) else {
            return Some(format!("unrecognized build script out_dir: {}", bs.out_dir.display()));
        };
        let Some(ts_id) = FileIdentity::from_path(&paths.invoked_ts) else {
            return Some(format!("missing build script invoked.timestamp: {}", paths.invoked_ts.display()));
        };
        if !ts_id.settled(ctx.run_started) {
            return Some(format!("build script ran during build: {}", bs.package_id));
        }
        let Some(out_id) = FileIdentity::from_path(&paths.output) else {
            return Some(format!("missing build script output: {}", paths.output.display()));
        };
        if !out_id.settled(ctx.run_started) {
            return Some(format!("build script output updated during build: {}", bs.package_id));
        }
    }
    None
}

// ---------------------------------------------------------------------------
// Complete identity set S builder (§2.2)
// ---------------------------------------------------------------------------

struct SealBuilder {
    run_started: SystemTime,
    entries: BTreeMap<PathBuf, EntryExpect>,
    extra_env_names: BTreeSet<String>,
    fs_ok_cache: HashMap<u64, bool>,
    failed: Option<String>,
}

impl SealBuilder {
    fn new(run_started: SystemTime) -> Self {
        Self {
            run_started,
            entries: BTreeMap::new(),
            extra_env_names: BTreeSet::new(),
            fs_ok_cache: HashMap::new(),
            failed: None,
        }
    }

    fn fail(&mut self, msg: impl Into<String>) {
        if self.failed.is_none() {
            self.failed = Some(msg.into());
        }
    }

    fn insert(&mut self, path: PathBuf, expect: EntryExpect) {
        if self.failed.is_some() {
            return;
        }
        if self.entries.len() >= MAX_SEAL_ENTRIES {
            self.fail("entry limit exceeded");
            return;
        }
        match self.entries.get(&path) {
            Some(prev) if prev == &expect => {}
            Some(_) => {
                // Conflicting expectations for the same path: fail closed.
                self.fail(format!("conflicting expectations for {}", path.display()));
            }
            None => {
                self.entries.insert(path, expect);
            }
        }
    }

    fn check_fs(&mut self, path: &Path, dev: u64) -> bool {
        if let Some(&ok) = self.fs_ok_cache.get(&dev) {
            return ok;
        }
        let ok = is_identity_capable_fs(path);
        self.fs_ok_cache.insert(dev, ok);
        ok
    }

    fn record_required_file(&mut self, path: &Path) {
        if self.failed.is_some() {
            return;
        }
        let Some(id) = FileIdentity::from_path(path) else {
            self.fail(format!("missing/unidentifiable file {}", path.display()));
            return;
        };
        if !id.settled(self.run_started) {
            self.fail(format!("unsettled file {}", path.display()));
            return;
        }
        if !self.check_fs(path, id.dev) {
            self.fail(format!("unsupported fs for {}", path.display()));
            return;
        }
        self.insert(path.to_path_buf(), EntryExpect::Present(id));
    }

    fn record_uplift_file(&mut self, path: &Path) {
        if self.failed.is_some() {
            return;
        }
        let Some(id) = FileIdentity::from_path(path) else {
            self.fail(format!("missing/unidentifiable uplift {}", path.display()));
            return;
        };
        if !self.check_fs(path, id.dev) {
            self.fail(format!("unsupported fs for uplift {}", path.display()));
            return;
        }
        self.insert(path.to_path_buf(), EntryExpect::PresentUplift(id));
    }

    fn record_file_or_absent(&mut self, path: &Path) {
        if self.failed.is_some() {
            return;
        }
        match fs::symlink_metadata(path) {
            Err(e) if e.kind() == io::ErrorKind::NotFound => {
                self.insert(path.to_path_buf(), EntryExpect::Absent);
            }
            Ok(md) if md.is_dir() => self.record_dir_or_absent(path),
            Ok(_) => self.record_required_file(path),
            Err(e) => {
                self.fail(format!("metadata error on {}: {e}", path.display()));
            }
        }
    }

    fn record_dir_or_absent(&mut self, path: &Path) {
        if self.failed.is_some() {
            return;
        }
        match FileIdentity::dir_from_path(path) {
            DirIdentity::Dir(Some(id)) => {
                if !id.settled(self.run_started) {
                    self.fail(format!("unsettled dir {}", path.display()));
                    return;
                }
                if !self.check_fs(path, id.dev) {
                    self.fail(format!("unsupported fs for dir {}", path.display()));
                    return;
                }
                self.insert(path.to_path_buf(), EntryExpect::PresentDir(id));
            }
            DirIdentity::NotFound => {
                self.insert(path.to_path_buf(), EntryExpect::Absent);
            }
            other => {
                self.fail(format!("dir_from_path {:?} on {}", other, path.display()));
            }
        }
    }

    fn record_required_dir(&mut self, path: &Path) {
        if self.failed.is_some() {
            return;
        }
        match FileIdentity::dir_from_path(path) {
            DirIdentity::Dir(Some(id)) if id.settled(self.run_started) && self.check_fs(path, id.dev) => {
                self.insert(path.to_path_buf(), EntryExpect::PresentDir(id));
            }
            other => {
                self.fail(format!("required dir {:?} on {}", other, path.display()));
            }
        }
    }

    fn record_dir_and_immediate_subdirs(&mut self, dir: &Path) {
        if self.failed.is_some() {
            return;
        }
        self.record_dir_or_absent(dir);
        if self.failed.is_some() || !matches!(self.entries.get(dir), Some(EntryExpect::PresentDir(_))) {
            return;
        }
        let Ok(rd) = fs::read_dir(dir) else {
            self.fail(format!("read_dir failed on {}", dir.display()));
            return;
        };
        for entry in rd {
            let Ok(entry) = entry else {
                self.fail(format!("read_dir entry error in {}", dir.display()));
                return;
            };
            let Ok(ft) = entry.file_type() else {
                self.fail(format!("file_type error in {}", dir.display()));
                return;
            };
            if ft.is_dir() {
                self.record_required_dir(&entry.path());
            }
        }
    }

    fn note_env_dep(&mut self, var: &str) {
        // Track denylisted env vars referenced by dep-info / rerun-if-env-changed
        // (except FORGE_FAST_NOOP / FORGE_TRACE which never reach Cargo).
        if var != FORGE_FAST_NOOP_ENV && var != "FORGE_TRACE" && ENV_DENYLIST.contains(&var) {
            self.extra_env_names.insert(var.to_string());
        }
    }
}

fn build_seal(ctx: &SealContext<'_>) -> Result<NoopSeal, String> {
    let build_dir = ctx.build_dir.ok_or("build_dir unresolved")?;
    let primary_profile_dir = if let Some(first_target) = ctx.targets.first() {
        build_dir.join(first_target).join(ctx.profile_dir_name)
    } else {
        build_dir.join(ctx.profile_dir_name)
    };
    if !primary_profile_dir.is_dir() {
        return Err(format!("primary_profile_dir missing: {}", primary_profile_dir.display()));
    }

    let mut b = SealBuilder::new(ctx.run_started);
    let forge_home = store::forge_home();
    let cargo_home = crate::audit::cargo_home();
    let rustup_home = crate::front::rustup_home();

    // 1. Invocation & Forge binary.
    b.record_required_file(&ctx.state.inv.forge_exe);

    // 2. Toolchain: rustc, cargo, rustdoc, plugin, sysroot rustlib dirs,
    //    rustup settings.toml, rust-toolchain{,.toml} in cwd/project_dir and all ancestors.
    b.record_required_file(ctx.rustc_path);
    b.record_required_file(ctx.cargo_path);
    b.record_file_or_absent(ctx.rustdoc_path);
    if let Some(plugin) = ctx.plugin_path {
        b.record_required_file(plugin);
        b.record_file_or_absent(&crate::front::version_marker(plugin));
    } else {
        // If running under LLVM without a plugin, track default plugin locations
        // so installing a plugin later invalidates the seal.
        b.record_file_or_absent(&forge_home.join("backend").join(crate::front::PLUGIN));
    }
    // <sysroot>/lib/rustlib/<target>/lib for host and every target.
    if !ctx.sysroot.as_os_str().is_empty() {
        let mut sys_targets: BTreeSet<&str> = BTreeSet::new();
        sys_targets.insert(ctx.host_target);
        for t in ctx.targets {
            sys_targets.insert(t.as_str());
        }
        for t in sys_targets {
            let lib_dir = ctx.sysroot.join("lib").join("rustlib").join(t).join("lib");
            b.record_dir_or_absent(&lib_dir);
        }
    }
    b.record_file_or_absent(&rustup_home.join("settings.toml"));
    record_ancestor_files(&mut b, ctx.cwd, &["rust-toolchain", "rust-toolchain.toml"]);
    if ctx.project_dir != ctx.cwd {
        record_ancestor_files(&mut b, ctx.project_dir, &["rust-toolchain", "rust-toolchain.toml"]);
    }

    // 3. Cargo config: .cargo/config{,.toml} in cwd/project_dir & all ancestors,
    //    $CARGO_HOME/config{,.toml}, --config <file>, and `include`d files.
    let mut config_patch_manifests: Vec<PathBuf> = Vec::new();
    let term_cfg = record_cargo_configs(
        &mut b,
        ctx.cwd,
        ctx.project_dir,
        &cargo_home,
        ctx.config_overrides,
        &mut config_patch_manifests,
    )
    .ok_or_else(|| b.failed.clone().unwrap_or_else(|| "cargo config scan failed".into()))?;
    if term_cfg.verbose {
        // Cargo config sets `term.verbose = true`: refuse to seal.
        return Err("term.verbose=true".into());
    }

    // 4. Workspace, ancestor Cargo.toml files (B2), and ALL path-dep manifests (B1):
    //    root, lockfile, all members, member-glob parents, ancestor Cargo.toml
    //    sentinels, and recursive [dependencies]/[dev-dependencies]/[build-dependencies]/
    //    [target.*.*]/[workspace.dependencies]/[patch.*] path deps (manifests + configs).
    record_ancestor_files(&mut b, ctx.cwd, &["Cargo.toml"]);
    if ctx.project_dir != ctx.cwd {
        record_ancestor_files(&mut b, ctx.project_dir, &["Cargo.toml"]);
    }
    if let Some(ws) = ctx.ws_root
        && ws != ctx.cwd
        && ws != ctx.project_dir
    {
        record_ancestor_files(&mut b, ws, &["Cargo.toml"]);
    }

    let mut seen_manifests: HashSet<PathBuf> = HashSet::new();
    let mut manifest_budget = MAX_PATH_DEP_MANIFESTS;
    let mut member_manifests: Vec<PathBuf> = Vec::new();
    if let Some(ws) = ctx.ws_root {
        let ws_manifest = ws.join("Cargo.toml");
        b.record_required_file(&ws_manifest);
        b.record_file_or_absent(&ws.join("Cargo.lock"));
        record_workspace_members(&mut b, ws, &mut member_manifests);
        record_manifest_path_deps(&mut b, &ws_manifest, &mut seen_manifests, &mut manifest_budget);
    }
    let proj_manifest = ctx.project_dir.join("Cargo.toml");
    b.record_file_or_absent(&proj_manifest);
    b.record_file_or_absent(&ctx.project_dir.join("Cargo.lock"));
    if matches!(b.entries.get(&proj_manifest), Some(EntryExpect::Present(_))) {
        record_manifest_path_deps(&mut b, &proj_manifest, &mut seen_manifests, &mut manifest_budget);
    }
    for m in &member_manifests {
        if matches!(b.entries.get(m), Some(EntryExpect::Present(_))) {
            record_manifest_path_deps(&mut b, m, &mut seen_manifests, &mut manifest_budget);
        }
    }
    for m in &config_patch_manifests {
        b.record_file_or_absent(m);
        if matches!(b.entries.get(m), Some(EntryExpect::Present(_))) {
            record_manifest_path_deps(&mut b, m, &mut seen_manifests, &mut manifest_budget);
        }
    }

    // 5. Forge state feeding Cargo env: host_generation log, llvm-only dir,
    //    eager note, $FORGE_HOME/config.toml, plugin-meta & tool-version cache files.
    b.record_file_or_absent(&forge_home.join("config.toml"));
    if let Some(backend_id) = ctx.backend_id {
        let host_log_path = host_log_path(ctx.store_root, ctx.rustc_id, backend_id);
        b.record_file_or_absent(&host_log_path);
    }
    b.record_dir_or_absent(&ctx.store_root.join(store::STORE_VERSION).join("llvm-only"));
    if let Some(eager) = ctx.eager_note {
        b.record_file_or_absent(eager);
    }
    record_external_linker_shim(&mut b, ctx.linker_env);
    record_forge_cache_files(&mut b, &forge_home);

    // 6. Registry & git sentinels.
    let reg_src = cargo_home.join("registry").join("src");
    b.record_dir_and_immediate_subdirs(&reg_src);
    let git_checkouts = cargo_home.join("git").join("checkouts");
    b.record_dir_and_immediate_subdirs(&git_checkouts);

    // Collect all profile dirs involved (host + cross targets) and index their
    // fingerprint directories once so per-unit lookup is O(1).
    let mut profile_dirs: Vec<PathBuf> = Vec::new();
    profile_dirs.push(primary_profile_dir.clone());
    let host_profile_dir = build_dir.join(ctx.profile_dir_name);
    if !profile_dirs.contains(&host_profile_dir) && host_profile_dir.is_dir() {
        profile_dirs.push(host_profile_dir);
    }
    for t in ctx.targets {
        let d = build_dir.join(t).join(ctx.profile_dir_name);
        if !profile_dirs.contains(&d) && d.is_dir() {
            profile_dirs.push(d);
        }
    }
    for pdir in &profile_dirs {
        b.record_dir_or_absent(&pdir.join("deps").join(".forge-host"));
    }

    let fp_index = FingerprintIndex::scan(&profile_dirs);
    let uplift_dirs = UpliftDirs::new(&profile_dirs);

    // Map package_id -> manifest_path (and pkg_root) for build-script lookup.
    let mut pkg_roots: HashMap<String, PathBuf> = HashMap::new();
    let mut seen_path_pkgs: HashSet<PathBuf> = HashSet::new();
    let mut dep_dir_budget = MAX_BUILD_SCRIPT_ENTRIES;

    // 7. Per-unit Cargo state, outputs, dep-info sources, and target auto-discovery dirs.
    for art in &ctx.capture.artifacts {
        if let Some(err) = b.failed.take() {
            return Err(err);
        }
        let is_path_pkg = classify_package(&art.package_id, &art.manifest_path, &cargo_home)?;
        if let Some(pkg_root) = art.manifest_path.parent() {
            pkg_roots.insert(art.package_id.clone(), pkg_root.to_path_buf());
            if is_path_pkg && seen_path_pkgs.insert(pkg_root.to_path_buf()) {
                b.record_required_file(&art.manifest_path);
                record_target_autodiscovery_dirs(&mut b, pkg_root);
                record_manifest_path_deps(&mut b, &art.manifest_path, &mut seen_manifests, &mut manifest_budget);
            }
        } else if is_path_pkg {
            return Err("path pkg missing manifest parent".into());
        }

        // Record every output file in filenames + executable + sibling .d/.rmeta/.pdb.
        let is_custom_build = art.target_kinds.iter().any(|k| k == "custom-build");
        for f in &art.filenames {
            record_output_and_siblings(&mut b, f, &uplift_dirs, is_custom_build);
        }
        if let Some(exe) = &art.executable {
            record_output_and_siblings(&mut b, exe, &uplift_dirs, is_custom_build);
        }

        // Match this artifact to its exact fingerprint unit(s) (fine-grained or classic).
        let matched = fp_index.match_artifact(art);
        if matched.is_empty() {
            // Fail closed: cannot verify a unit whose fingerprint wasn't located.
            return Err(format!("fingerprint not found for {} ({})", art.target_name, art.package_id));
        }
        for unit in matched {
            if !unit.fine_grained {
                record_classic_unit_backing(&mut b, unit, art, &uplift_dirs);
                if let Some(err) = b.failed.take() {
                    return Err(err);
                }
            }
            record_fingerprint_unit(
                &mut b,
                unit,
                is_path_pkg,
                art.manifest_path.parent(),
                build_dir,
                ctx.ws_root,
                &mut dep_dir_budget,
            )
            .ok_or_else(|| b.failed.clone().unwrap_or_else(|| format!("fp unit failed for {}", unit.stem)))?;
        }
    }

    // 8. Build scripts (RunCustomBuild).
    let mut build_script_entry_budget = MAX_BUILD_SCRIPT_ENTRIES;
    for bs in &ctx.capture.build_scripts {
        if let Some(err) = b.failed.take() {
            return Err(err);
        }
        let pkg_root = pkg_roots.get(&bs.package_id).map(PathBuf::as_path);
        let is_path_pkg = match pkg_root {
            Some(r) => classify_package(&bs.package_id, &r.join("Cargo.toml"), &cargo_home)?,
            None => false,
        };
        record_build_script(
            &mut b,
            bs,
            pkg_root,
            is_path_pkg,
            &mut build_script_entry_budget,
        )
        .ok_or_else(|| b.failed.clone().unwrap_or_else(|| format!("build script failed for {}", bs.package_id)))?;
    }

    if let Some(err) = b.failed.take() {
        return Err(err);
    }

    // Collect Cargo build-dir lock paths that currently exist.
    let mut lock_paths: Vec<PathBuf> = Vec::new();
    for pdir in &profile_dirs {
        for name in [".cargo-lock", ".cargo-build-lock", ".cargo-artifact-lock"] {
            let p = pdir.join(name);
            if p.is_file() && !lock_paths.contains(&p) {
                lock_paths.push(p);
            }
        }
    }
    let root_lock = build_dir.join(".cargo-lock");
    if root_lock.is_file() && !lock_paths.contains(&root_lock) {
        lock_paths.push(root_lock);
    }

    let seal_path = primary_profile_dir
        .join(NOOP_DIR_NAME)
        .join(format!("{}.seal", ctx.state.inv.key_hex));

    let extra_env_checks: Vec<(String, Option<Vec<u8>>)> = b
        .extra_env_names
        .into_iter()
        .map(|name| {
            let val = std::env::var_os(&name).map(|v| encode_os_bytes(&v));
            (name, val)
        })
        .collect();

    let entries: Vec<WatchedEntry> = b
        .entries
        .into_iter()
        .map(|(path, expect)| WatchedEntry { path, expect })
        .collect();

    let created_unix_secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs());

    Ok(NoopSeal {
        pending: true,
        term_quiet: term_cfg.quiet,
        term_color: term_cfg.color,
        created_unix_secs,
        key: ctx.state.inv.key,
        env_digest: ctx.state.inv.env_digest,
        forge_exe_id: ctx.state.inv.forge_exe_id,
        cwd: ctx.state.inv.cwd.clone(),
        seal_path,
        profile_name: ctx.profile_name.to_string(),
        profile_desc: ctx.profile_desc.clone(),
        raw_argv: ctx.state.inv.raw_argv.clone(),
        lock_paths,
        replay_notes: ctx.replay_notes.clone(),
        extra_env_checks,
        entries,
    })
}

fn host_log_path(store_root: &Path, rustc_id: &str, backend_id: &str) -> PathBuf {
    let mut h = Hasher::derive_key("forge store v2 host log");
    h.field(rustc_id);
    h.field(backend_id);
    store_root
        .join(store::STORE_VERSION)
        .join("llvm-only")
        .join(format!("host-log-{}", &h.hex()[..32]))
}

fn record_ancestor_files(b: &mut SealBuilder, start: &Path, names: &[&str]) {
    for dir in start.ancestors() {
        for name in names {
            b.record_file_or_absent(&dir.join(name));
        }
    }
}

#[derive(Clone, Copy, Debug)]
struct CargoTermConfig {
    quiet: bool,
    verbose: bool,
    color: ColorChoice,
}

impl Default for CargoTermConfig {
    fn default() -> Self {
        Self { quiet: false, verbose: false, color: ColorChoice::Auto }
    }
}

/// Record every Cargo config file consulted for `cwd` / `project_dir` (present
/// or `Absent`), plus `--config <file>` overrides and recursive `include`d
/// config files. Also extracts effective `term.{quiet,verbose,color}` and any
/// `[patch.*]` path dependency manifests.
fn record_cargo_configs(
    b: &mut SealBuilder,
    cwd: &Path,
    project_dir: &Path,
    cargo_home: &Path,
    overrides: &[String],
    patch_manifests: &mut Vec<PathBuf>,
) -> Option<CargoTermConfig> {
    // Lowest to highest precedence: CARGO_HOME, ancestors top-down, cwd, overrides.
    let mut raw_dirs: Vec<PathBuf> = cwd.ancestors().map(|d| d.join(".cargo")).collect();
    raw_dirs.push(cargo_home.to_path_buf());
    raw_dirs.reverse();

    if project_dir != cwd {
        for d in project_dir.ancestors() {
            raw_dirs.push(d.join(".cargo"));
        }
    }

    // Deduplicate config directories by canonical path (when existing) so
    // projects under `$HOME` where `CARGO_HOME == $HOME/.cargo` do not visit
    // the same config directory twice (F1). Keep the highest-precedence
    // position (last occurrence) by walking backwards.
    let mut seen_dirs: HashSet<PathBuf> = HashSet::new();
    let mut dirs_rev: Vec<PathBuf> = Vec::with_capacity(raw_dirs.len());
    for dir in raw_dirs.into_iter().rev() {
        let key = fs::canonicalize(&dir).unwrap_or_else(|_| dir.clone());
        if seen_dirs.insert(key) {
            dirs_rev.push(dir);
        }
    }
    dirs_rev.reverse();
    let dirs = dirs_rev;

    let mut term = CargoTermConfig::default();
    let mut active_stack: HashSet<PathBuf> = HashSet::new();
    let mut processed: HashSet<PathBuf> = HashSet::new();

    for dir in &dirs {
        for name in ["config.toml", "config"] {
            let path = dir.join(name);
            b.record_file_or_absent(&path);
            if b.failed.is_some() {
                return None;
            }
            if matches!(b.entries.get(&path), Some(EntryExpect::Present(_))) {
                process_config_file(
                    b,
                    &path,
                    &mut term,
                    &mut active_stack,
                    &mut processed,
                    patch_manifests,
                )?;
            }
        }
    }

    for spec in overrides {
        let candidate = join_rel_normalized(cwd, Path::new(spec));
        if candidate.is_file() || !spec.contains('=') {
            b.record_file_or_absent(&candidate);
            if b.failed.is_some() {
                return None;
            }
            if matches!(b.entries.get(&candidate), Some(EntryExpect::Present(_))) {
                process_config_file(
                    b,
                    &candidate,
                    &mut term,
                    &mut active_stack,
                    &mut processed,
                    patch_manifests,
                )?;
            }
        } else if let Ok(doc) = toml_edit::Document::parse(spec.clone()) {
            apply_term_from_doc(&doc, &mut term);
            collect_patch_manifests_from_doc(&doc, cwd, patch_manifests);
        }
    }

    Some(term)
}

fn config_patch_base_dir(config_path: &Path) -> &Path {
    let parent = config_path.parent().unwrap_or(Path::new("."));
    if parent.file_name() == Some(OsStr::new(".cargo")) {
        parent.parent().unwrap_or(parent)
    } else {
        parent
    }
}

fn process_config_file(
    b: &mut SealBuilder,
    path: &Path,
    term: &mut CargoTermConfig,
    active_stack: &mut HashSet<PathBuf>,
    processed: &mut HashSet<PathBuf>,
    patch_manifests: &mut Vec<PathBuf>,
) -> Option<()> {
    let canon = fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf());
    if !active_stack.insert(canon.clone()) {
        // Genuine cycle in config `include` graph: fail closed.
        b.fail(format!("cycle in cargo config include {}", path.display()));
        return None;
    }
    if !processed.insert(canon.clone()) {
        // Already processed via an earlier config dir, symlink alias
        // (`config` -> `config.toml`), or diamond include (F1): skip cleanly
        // without triggering a false cycle error.
        active_stack.remove(&canon);
        return Some(());
    }
    let result = (|| -> Option<()> {
        let text = match fs::read_to_string(path) {
            Ok(t) => t,
            Err(e) => {
                b.fail(format!("read cargo config {} failed: {e}", path.display()));
                return None;
            }
        };
        let doc = match toml_edit::Document::parse(text) {
            Ok(d) => d,
            Err(e) => {
                b.fail(format!("parse cargo config {} failed: {e}", path.display()));
                return None;
            }
        };

        // Process `include` first (Cargo gives included files lower precedence than the including file).
        if let Some(inc) = doc.get("include") {
            let base = path.parent().unwrap_or(Path::new("."));
            let Some(items) = parse_config_includes(inc) else {
                b.fail(format!("unsupported cargo config include in {}", path.display()));
                return None;
            };
            for (rel, optional) in items {
                let inc_path = join_rel_normalized(base, Path::new(&rel));
                b.record_file_or_absent(&inc_path);
                if b.failed.is_some() {
                    return None;
                }
                match b.entries.get(&inc_path) {
                    Some(EntryExpect::Present(_)) => {
                        process_config_file(
                            b,
                            &inc_path,
                            term,
                            active_stack,
                            processed,
                            patch_manifests,
                        )?;
                    }
                    Some(EntryExpect::Absent) if optional => {}
                    _ => {
                        b.fail(format!("missing required cargo config include {}", inc_path.display()));
                        return None;
                    }
                }
            }
        }

        apply_term_from_doc(&doc, term);
        collect_patch_manifests_from_doc(&doc, config_patch_base_dir(path), patch_manifests);
        Some(())
    })();
    active_stack.remove(&canon);
    result
}

fn parse_config_includes(item: &toml_edit::Item) -> Option<Vec<(String, bool)>> {
    let mut out = Vec::new();
    if let Some(s) = item.as_str() {
        out.push((s.to_string(), false));
        return Some(out);
    }
    if let Some(arr) = item.as_array() {
        for elem in arr.iter() {
            if let Some(s) = elem.as_str() {
                out.push((s.to_string(), false));
            } else {
                let tbl = elem.as_inline_table()?;
                let path = tbl.get("path")?.as_str()?.to_string();
                let optional = tbl.get("optional").and_then(|v| v.as_bool()).unwrap_or(false);
                out.push((path, optional));
            }
        }
        return Some(out);
    }
    if let Some(arr) = item.as_array_of_tables() {
        for tbl in arr.iter() {
            let path = tbl.get("path")?.as_str()?.to_string();
            let optional = tbl.get("optional").and_then(|v| v.as_bool()).unwrap_or(false);
            out.push((path, optional));
        }
        return Some(out);
    }
    None
}

fn apply_term_from_doc(doc: &toml_edit::Document<String>, term: &mut CargoTermConfig) {
    let Some(t) = doc.get("term").and_then(|v| v.as_table_like()) else {
        return;
    };
    if let Some(q) = t.get("quiet").and_then(|v| v.as_bool()) {
        term.quiet = q;
    }
    if let Some(v) = t.get("verbose").and_then(|v| v.as_bool()) {
        term.verbose = v;
    }
    if let Some(c) = t.get("color").and_then(|v| v.as_str()).and_then(ColorChoice::parse) {
        term.color = c;
    }
}

fn collect_patch_manifests_from_doc(
    doc: &toml_edit::Document<String>,
    base_dir: &Path,
    out: &mut Vec<PathBuf>,
) {
    if let Some(patch) = doc.get("patch").and_then(|p| p.as_table_like()) {
        for (_, registry) in patch.iter() {
            let Some(deps) = registry.as_table_like() else { continue };
            for (_, dep) in deps.iter() {
                if let Some(rel) = dep.get("path").and_then(|p| p.as_str()) {
                    out.push(join_rel_normalized(base_dir, Path::new(rel)).join("Cargo.toml"));
                }
            }
        }
    }
}

fn collect_dep_table_path_manifests(
    item: Option<&toml_edit::Item>,
    base_dir: &Path,
    out: &mut Vec<PathBuf>,
) {
    let Some(tbl) = item.and_then(|v| v.as_table_like()) else {
        return;
    };
    for (_, dep) in tbl.iter() {
        if let Some(rel) = dep.get("path").and_then(|p| p.as_str()) {
            out.push(join_rel_normalized(base_dir, Path::new(rel)).join("Cargo.toml"));
        }
    }
}

/// Extract every `{ path = "..." }` dependency manifest referenced by a Cargo
/// manifest across `[dependencies]`, `[dev-dependencies]`/`[dev_dependencies]`,
/// `[build-dependencies]`/`[build_dependencies]`, `[target.*.*]`,
/// `[workspace.dependencies]`, `[patch.*]`, and `[replace]` (B1).
fn collect_all_path_dep_manifests(
    doc: &toml_edit::Document<String>,
    manifest_dir: &Path,
    out: &mut Vec<PathBuf>,
) {
    const DEP_SECTIONS: &[&str] = &[
        "dependencies",
        "dev-dependencies",
        "dev_dependencies",
        "build-dependencies",
        "build_dependencies",
    ];
    for section in DEP_SECTIONS {
        collect_dep_table_path_manifests(doc.get(section), manifest_dir, out);
    }
    if let Some(targets) = doc.get("target").and_then(|t| t.as_table_like()) {
        for (_, target_cfg) in targets.iter() {
            let Some(target_tbl) = target_cfg.as_table_like() else { continue };
            for section in DEP_SECTIONS {
                collect_dep_table_path_manifests(target_tbl.get(section), manifest_dir, out);
            }
        }
    }
    if let Some(ws_tbl) = doc.get("workspace").and_then(|w| w.as_table_like()) {
        collect_dep_table_path_manifests(ws_tbl.get("dependencies"), manifest_dir, out);
    }
    collect_dep_table_path_manifests(doc.get("replace"), manifest_dir, out);
    collect_patch_manifests_from_doc(doc, manifest_dir, out);
}

/// Recursively record `Cargo.toml` for all path dependencies reachable from
/// `manifest_path` (even unbuilt ones such as `[dev-dependencies]`, optional
/// deps, target-specific deps, `[workspace.dependencies]`, and `[patch.*]`).
fn record_manifest_path_deps(
    b: &mut SealBuilder,
    manifest_path: &Path,
    seen: &mut HashSet<PathBuf>,
    budget: &mut usize,
) {
    if b.failed.is_some() {
        return;
    }
    let canon = fs::canonicalize(manifest_path).unwrap_or_else(|_| manifest_path.to_path_buf());
    if !seen.insert(canon) {
        return;
    }
    if *budget == 0 {
        b.fail("path dependency manifest limit exceeded");
        return;
    }
    *budget -= 1;

    let Ok(text) = fs::read_to_string(manifest_path) else {
        b.fail(format!("read manifest {} failed", manifest_path.display()));
        return;
    };
    let Ok(doc) = toml_edit::Document::parse(text) else {
        b.fail(format!("parse manifest {} failed", manifest_path.display()));
        return;
    };
    let Some(manifest_dir) = manifest_path.parent() else {
        return;
    };

    let mut path_deps = Vec::new();
    collect_all_path_dep_manifests(&doc, manifest_dir, &mut path_deps);
    for dep_manifest in path_deps {
        b.record_required_file(&dep_manifest);
        if b.failed.is_some() {
            return;
        }
        record_manifest_path_deps(b, &dep_manifest, seen, budget);
        if b.failed.is_some() {
            return;
        }
    }
}

fn record_workspace_members(b: &mut SealBuilder, ws_root: &Path, member_manifests: &mut Vec<PathBuf>) {
    let Ok(text) = fs::read_to_string(ws_root.join("Cargo.toml")) else {
        b.fail("read workspace Cargo.toml failed");
        return;
    };
    let Ok(doc) = toml_edit::Document::parse(text) else {
        b.fail("parse workspace Cargo.toml failed");
        return;
    };

    if let Some(members) = doc
        .get("workspace")
        .and_then(|w| w.get("members"))
        .and_then(|m| m.as_array())
    {
        for elem in members.iter() {
            let Some(pattern) = elem.as_str() else { continue };
            if pattern.contains(['*', '?', '[']) {
                // Record the parent directory before the first glob wildcard, and
                // if `**` is present fail closed.
                if pattern.contains("**") {
                    b.fail("workspace glob ** unsupported");
                    return;
                }
                let mut static_prefix = PathBuf::from(ws_root);
                for comp in Path::new(pattern).components() {
                    let s = comp.as_os_str().to_string_lossy();
                    if s.contains(['*', '?', '[']) {
                        break;
                    }
                    static_prefix.push(comp.as_os_str());
                }
                b.record_dir_or_absent(&static_prefix);
                // Also record every member Cargo.toml under that parent dir.
                if let Ok(rd) = fs::read_dir(&static_prefix) {
                    for entry in rd.flatten() {
                        if entry.file_type().is_ok_and(|ft| ft.is_dir()) {
                            let m = entry.path().join("Cargo.toml");
                            if m.is_file() {
                                b.record_required_file(&m);
                                member_manifests.push(m);
                            }
                        }
                    }
                }
            } else {
                let m = join_rel_normalized(ws_root, Path::new(pattern)).join("Cargo.toml");
                b.record_file_or_absent(&m);
                member_manifests.push(m);
            }
        }
    }
}

fn record_external_linker_shim(b: &mut SealBuilder, linker_env: Option<&str>) {
    if let Some(crate::wrapper::ForgeLinker::External { shim_dir, .. }) =
        linker_env.and_then(crate::wrapper::ForgeLinker::parse_env)
    {
        // Follow `<shim_dir>/ld` to record the resolved `wild`/`mold` binary identity
        // so upgrading or removing the external linker invalidates the no-op seal.
        b.record_required_file(&shim_dir.join("ld"));
    }
}

fn record_forge_cache_files(b: &mut SealBuilder, forge_home: &Path) {
    let cache_dir = forge_home.join("cache");
    let Ok(rd) = fs::read_dir(&cache_dir) else {
        return;
    };
    for entry in rd.flatten() {
        let name = entry.file_name();
        let Some(name_str) = name.to_str() else { continue };
        if name_str.starts_with("plugin-meta-") || name_str.starts_with("tool-version-") {
            b.record_required_file(&entry.path());
        }
    }
}

fn manifest_is_under_cargo_home(manifest_path: &Path, cargo_home: &Path) -> bool {
    if let (Ok(canon_manifest), Ok(canon_home)) = (fs::canonicalize(manifest_path), fs::canonicalize(cargo_home)) {
        return canon_manifest.starts_with(&canon_home);
    }
    normalize_path(manifest_path).starts_with(normalize_path(cargo_home))
}

/// Classify a package as a local path package (`Ok(true)`) or an immutable
/// `$CARGO_HOME` external package (`Ok(false)`). Refuses to seal (`Err`) any
/// non-path package (e.g., `registry+...` or directory source replacement) whose
/// manifest lives outside `$CARGO_HOME`, such as a local `vendor/` directory.
fn classify_package(package_id: &str, manifest_path: &Path, cargo_home: &Path) -> Result<bool, String> {
    if is_path_package(package_id, manifest_path, cargo_home) {
        return Ok(true);
    }
    if !manifest_is_under_cargo_home(manifest_path, cargo_home) {
        return Err(format!(
            "vendored or non-CARGO_HOME external package: {package_id} ({})",
            manifest_path.display()
        ));
    }
    Ok(false)
}

fn is_path_package(package_id: &str, manifest_path: &Path, cargo_home: &Path) -> bool {
    if package_id.starts_with("path+") {
        return true;
    }
    if package_id.starts_with("registry+") || package_id.starts_with("git+") {
        return false;
    }
    // Older Cargo format: `name 0.1.0 (path+file://...)`
    if package_id.contains("(path+") {
        return true;
    }
    if package_id.contains("(registry+") || package_id.contains("(git+") {
        return false;
    }
    !manifest_is_under_cargo_home(manifest_path, &cargo_home.join("registry"))
        && !manifest_is_under_cargo_home(manifest_path, &cargo_home.join("git"))
}

fn record_target_autodiscovery_dirs(b: &mut SealBuilder, pkg_root: &Path) {
    b.record_required_dir(pkg_root);
    b.record_dir_or_absent(&pkg_root.join("src"));
    b.record_dir_and_immediate_subdirs(&pkg_root.join("src").join("bin"));
    b.record_dir_and_immediate_subdirs(&pkg_root.join("examples"));
    b.record_dir_and_immediate_subdirs(&pkg_root.join("tests"));
    b.record_dir_and_immediate_subdirs(&pkg_root.join("benches"));
}

struct UpliftDirs {
    paths: Vec<PathBuf>,
    ids: Vec<FileIdentity>,
}

impl UpliftDirs {
    fn new(profile_dirs: &[PathBuf]) -> Self {
        let mut paths = Vec::with_capacity(profile_dirs.len() * 2);
        let mut ids = Vec::with_capacity(profile_dirs.len() * 2);
        for pdir in profile_dirs {
            for candidate in [pdir.clone(), pdir.join("examples")] {
                if let DirIdentity::Dir(Some(id)) = FileIdentity::dir_from_path(&candidate) {
                    ids.push(id);
                }
                paths.push(candidate);
            }
        }
        Self { paths, ids }
    }

    fn is_uplift_path(&self, path: &Path) -> bool {
        let Some(parent) = path.parent() else {
            return false;
        };
        if self.paths.iter().any(|d| d == parent) {
            return true;
        }
        if let DirIdentity::Dir(Some(pid)) = FileIdentity::dir_from_path(parent) {
            return self.ids.iter().any(|id| id.same_file(&pid));
        }
        false
    }
}

fn is_classic_custom_build_uplift(path: &Path, is_custom_build: bool) -> bool {
    if !is_custom_build {
        return false;
    }
    let Some(parent) = path.parent() else {
        return false;
    };
    let Some(grandparent) = parent.parent() else {
        return false;
    };
    grandparent.file_name() == Some(OsStr::new("build"))
}

fn record_output_and_siblings(
    b: &mut SealBuilder,
    artifact: &Path,
    uplift_dirs: &UpliftDirs,
    is_custom_build: bool,
) {
    let norm = normalize_path(artifact);
    let uplifted = uplift_dirs.is_uplift_path(&norm) || is_classic_custom_build_uplift(&norm, is_custom_build);
    record_output_and_siblings_with_uplift(b, &norm, uplifted);
}

fn record_output_and_siblings_with_uplift(b: &mut SealBuilder, artifact: &Path, uplifted: bool) {
    let record = |b: &mut SealBuilder, p: &Path| {
        if uplifted {
            b.record_uplift_file(p);
        } else {
            b.record_required_file(p);
        }
    };
    record(b, artifact);
    // Sibling `.d` file (e.g. `target/debug/foo.d` or `out/foo.d`).
    let d_path = artifact.with_extension("d");
    if d_path != artifact && d_path.is_file() {
        record(b, &d_path);
    }
    // Sibling `.rmeta` next to `.rlib`.
    if artifact.extension().and_then(OsStr::to_str) == Some("rlib") {
        let rmeta = artifact.with_extension("rmeta");
        if rmeta.is_file() {
            record(b, &rmeta);
        }
    }
    // Windows `.pdb` next to `.exe` / `.dll`.
    if cfg!(windows) {
        let pdb = artifact.with_extension("pdb");
        if pdb != artifact && pdb.is_file() {
            record(b, &pdb);
        }
    }
}

/// On Cargo's classic layout (`!unit.fine_grained`), uplifted binaries/examples/
/// dylibs in `target/<profile>/` are copied (not hard-linked) on macOS, so
/// deleting the backing file in `target/<profile>/deps/` (hashed or unhashed)
/// or its `.d` would not touch the uplifted copy (B4). Record the backing
/// artifact plus its siblings as required present files, failing closed if any
/// uplifted artifact has no backing file.
fn record_classic_unit_backing(
    b: &mut SealBuilder,
    unit: &IndexedFpUnit,
    art: &CapturedArtifact,
    uplift_dirs: &UpliftDirs,
) {
    let is_example = art.target_kinds.iter().any(|k| k == "example");
    let is_custom_build = art.target_kinds.iter().any(|k| k == "custom-build");
    let mut seen: HashSet<PathBuf> = HashSet::new();
    for path in art.executable.iter().chain(art.filenames.iter()) {
        let norm = normalize_path(path);
        if !seen.insert(norm.clone()) {
            continue;
        }
        let Some(name) = norm.file_name() else {
            continue;
        };
        if uplift_dirs.is_uplift_path(&norm) {
            if let Some(backing) = candidate_backing_path(unit, name, is_example) {
                record_output_and_siblings_with_uplift(b, &backing, false);
            } else {
                b.fail(format!("missing classic backing artifact for {}", norm.display()));
                return;
            }
        } else if is_classic_custom_build_uplift(&norm, is_custom_build) {
            if let Some(parent) = norm.parent()
                && let Some(backing) = classic_custom_build_backing_path(parent, unit, &art.target_name)
            {
                record_output_and_siblings_with_uplift(b, &backing, false);
            } else {
                b.fail(format!("missing classic custom-build backing artifact for {}", norm.display()));
                return;
            }
        }
    }
}

fn classic_custom_build_backing_path(
    build_unit_dir: &Path,
    unit: &IndexedFpUnit,
    target_name: &str,
) -> Option<PathBuf> {
    let suffix = std::env::consts::EXE_SUFFIX;
    let underscored = target_name.replace('-', "_");
    let hashed = build_unit_dir.join(format!("{underscored}-{}{suffix}", unit.unit_hash));
    if hashed.is_file() {
        return Some(hashed);
    }
    if underscored != target_name {
        let raw_hashed = build_unit_dir.join(format!("{target_name}-{}{suffix}", unit.unit_hash));
        if raw_hashed.is_file() {
            return Some(raw_hashed);
        }
    }
    None
}

// ---------------------------------------------------------------------------
// Fingerprint unit indexing & matching (both Classic and Cargo 1.100 layouts)
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
struct IndexedFpUnit {
    unit_hash: String,
    stem: String,
    fp_dir: PathBuf,
    out_dir: Option<PathBuf>,
    profile_dir: PathBuf,
    fine_grained: bool,
}

struct FingerprintIndex {
    /// Keyed by `(unit_hash, stem)` for direct O(1) lookup when hash is known.
    by_hash: HashMap<String, Vec<IndexedFpUnit>>,
    /// Keyed by `(pkg_name, stem)` for uplifted binaries/examples whose hash
    /// is not in the uplifted filename.
    by_pkg_stem: HashMap<(String, String), Vec<IndexedFpUnit>>,
}

impl FingerprintIndex {
    fn scan(profile_dirs: &[PathBuf]) -> Self {
        let mut by_hash: HashMap<String, Vec<IndexedFpUnit>> = HashMap::new();
        let mut by_pkg_stem: HashMap<(String, String), Vec<IndexedFpUnit>> = HashMap::new();

        for pdir in profile_dirs {
            // 1. Cargo 1.100 fine-grained layout: `<profile>/build/<pkg>/<hash>/fingerprint/`
            if let Ok(pkgs) = fs::read_dir(pdir.join("build")) {
                for pkg_entry in pkgs.flatten() {
                    let pkg_name = pkg_entry.file_name().to_string_lossy().into_owned();
                    let pkg_path = pkg_entry.path();
                    if !pkg_path.is_dir() {
                        continue;
                    }
                    let Ok(hashes) = fs::read_dir(&pkg_path) else { continue };
                    for hash_entry in hashes.flatten() {
                        let hash_name = hash_entry.file_name().to_string_lossy().into_owned();
                        if !is_hex16(&hash_name) {
                            continue;
                        }
                        let hash_dir = hash_entry.path();
                        let fp_dir = hash_dir.join("fingerprint");
                        if !fp_dir.is_dir() {
                            continue;
                        }
                        let out_dir = hash_dir.join("out");
                        for stem in fp_stems_in_dir(&fp_dir) {
                            let unit = IndexedFpUnit {
                                unit_hash: hash_name.clone(),
                                stem: stem.clone(),
                                fp_dir: fp_dir.clone(),
                                out_dir: out_dir.is_dir().then(|| out_dir.clone()),
                                profile_dir: pdir.clone(),
                                fine_grained: true,
                            };
                            by_hash.entry(hash_name.clone()).or_default().push(unit.clone());
                            by_pkg_stem.entry((pkg_name.clone(), stem)).or_default().push(unit);
                        }
                    }
                }
            }

            // 2. Classic layout: `<profile>/.fingerprint/<pkg>-<hash>/`
            if let Ok(fps) = fs::read_dir(pdir.join(".fingerprint")) {
                for entry in fps.flatten() {
                    let name = entry.file_name().to_string_lossy().into_owned();
                    let Some((pkg_name, unit_hash)) = name.rsplit_once('-') else {
                        continue;
                    };
                    if !is_hex16(unit_hash) {
                        continue;
                    }
                    let fp_dir = entry.path();
                    if !fp_dir.is_dir() {
                        continue;
                    }
                    for stem in fp_stems_in_dir(&fp_dir) {
                        let unit = IndexedFpUnit {
                            unit_hash: unit_hash.to_string(),
                            stem: stem.clone(),
                            fp_dir: fp_dir.clone(),
                            out_dir: None,
                            profile_dir: pdir.clone(),
                            fine_grained: false,
                        };
                        by_hash.entry(unit_hash.to_string()).or_default().push(unit.clone());
                        by_pkg_stem
                            .entry((pkg_name.to_string(), stem))
                            .or_default()
                            .push(unit);
                    }
                }
            }
        }

        Self { by_hash, by_pkg_stem }
    }

    fn match_artifact(&self, art: &CapturedArtifact) -> Vec<&IndexedFpUnit> {
        let expected_stem = expected_fp_stem(art);
        // Fast path: extract exact 16-hex unit hash directly from `filenames`.
        for f in &art.filenames {
            if let Some(hash) = extract_unit_hash_from_artifact_path(f)
                && let Some(units) = self.by_hash.get(&hash)
            {
                let matching: Vec<&IndexedFpUnit> = units
                    .iter()
                    .filter(|u| expected_stem.as_deref().is_none_or(|s| u.stem == s))
                    .collect();
                if !matching.is_empty() {
                    return matching;
                }
                return units.iter().collect();
            }
        }

        // Fallback for uplifted artifacts (`target/debug/my-bin` or `target/debug/examples/my-ex`):
        // match by `(pkg_name, expected_stem)` and narrow by matching output artifact.
        let Some(pkg_name) = package_name_from_id(&art.package_id) else {
            return Vec::new();
        };
        let Some(stem) = expected_stem else {
            return Vec::new();
        };
        let Some(candidates) = self.by_pkg_stem.get(&(pkg_name, stem)) else {
            return Vec::new();
        };
        if candidates.len() == 1 {
            return candidates.iter().collect();
        }
        // Narrow multiple candidates (e.g. `check` vs `build` or different feature hashes)
        // by matching the uplifted artifact's backing file in `out/` or `deps/`/`examples/`.
        if let Some(uplift) = art.executable.as_deref().or_else(|| art.filenames.first().map(PathBuf::as_path))
            && let Some(uplift_name) = uplift.file_name()
            && let Some(uplift_id) = FileIdentity::from_path(uplift)
        {
            let is_example = art.target_kinds.iter().any(|k| k == "example");
            let mut exact = Vec::new();
            let mut size_match = Vec::new();
            for u in candidates {
                let backing = candidate_backing_path(u, uplift_name, is_example);
                if let Some(bp) = backing
                    && let Some(bid) = FileIdentity::from_path(&bp)
                {
                    if bid.same_file(&uplift_id) || (bid.len == uplift_id.len && bid.mtime == uplift_id.mtime && bid.mtime_nsec == uplift_id.mtime_nsec) {
                        exact.push(u);
                    } else if bid.len == uplift_id.len {
                        size_match.push(u);
                    }
                }
            }
            if !exact.is_empty() {
                return exact;
            }
            if !size_match.is_empty() {
                return size_match;
            }
        }
        // Conservative fallback: track all matching candidates (only non-check if uplift exists).
        let with_out: Vec<&IndexedFpUnit> = candidates
            .iter()
            .filter(|u| {
                if let Some(uplift) = art.executable.as_deref().or_else(|| art.filenames.first().map(PathBuf::as_path))
                    && let Some(name) = uplift.file_name()
                {
                    let is_ex = art.target_kinds.iter().any(|k| k == "example");
                    candidate_backing_path(u, name, is_ex).is_some_and(|p| p.is_file())
                } else {
                    true
                }
            })
            .collect();
        if !with_out.is_empty() {
            with_out
        } else {
            candidates.iter().collect()
        }
    }
}

fn candidate_backing_path(u: &IndexedFpUnit, uplift_name: &OsStr, is_example: bool) -> Option<PathBuf> {
    if u.fine_grained {
        let out_dir = u.out_dir.as_ref()?;
        let direct = out_dir.join(uplift_name);
        if direct.is_file() {
            return Some(direct);
        }
        // Hyphen-to-underscore variant inside `out/`.
        let underscored = uplift_name.to_string_lossy().replace('-', "_");
        let alt = out_dir.join(underscored);
        if alt.is_file() {
            return Some(alt);
        }
        return None;
    }
    let dir = if is_example {
        u.profile_dir.join("examples")
    } else {
        u.profile_dir.join("deps")
    };
    let raw_name = uplift_name.to_string_lossy();
    let underscored = raw_name.replace('-', "_");
    let hashed_name = |name: &str| -> String {
        if let Some((base, ext)) = name.rsplit_once('.') {
            format!("{base}-{}.{ext}", u.unit_hash)
        } else {
            format!("{name}-{}", u.unit_hash)
        }
    };
    // 1. Classic hashed backing file (`deps/<underscored>-<hash>[.<ext>]`, plus raw name).
    let p_hashed = dir.join(hashed_name(&underscored));
    if p_hashed.is_file() {
        return Some(p_hashed);
    }
    if raw_name != underscored {
        let p_raw_hashed = dir.join(hashed_name(&raw_name));
        if p_raw_hashed.is_file() {
            return Some(p_raw_hashed);
        }
    }
    // 2. Classic unhashed backing file (path-package dylib/cdylib units and MSVC
    //    executables omit `-<hash>` in `deps/`, e.g. `deps/libfoo.dylib`, `deps/my_bin.exe`).
    let p_direct = dir.join(uplift_name);
    if p_direct.is_file() {
        return Some(p_direct);
    }
    if raw_name != underscored {
        let p_alt = dir.join(&underscored);
        if p_alt.is_file() {
            return Some(p_alt);
        }
    }
    None
}

fn fp_stems_in_dir(fp_dir: &Path) -> Vec<String> {
    let Ok(rd) = fs::read_dir(fp_dir) else {
        return Vec::new();
    };
    let mut stems = Vec::new();
    for entry in rd.flatten() {
        let name = entry.file_name();
        let Some(s) = name.to_str() else { continue };
        if let Some(stem) = s.strip_suffix(".json")
            && !stem.starts_with("run-build-script-")
        {
            stems.push(stem.to_string());
        }
    }
    stems
}

fn expected_fp_stem(art: &CapturedArtifact) -> Option<String> {
    let kind = art.target_kinds.first()?.as_str();
    let name = &art.target_name;
    let stem = if art.profile_test {
        match kind {
            "lib" | "rlib" | "dylib" | "cdylib" | "staticlib" | "proc-macro" => format!("test-lib-{name}"),
            "bin" => format!("test-bin-{name}"),
            "example" => format!("test-example-{name}"),
            "test" => format!("test-integration-test-{name}"),
            "bench" => format!("test-bench-{name}"),
            _ => return None,
        }
    } else {
        match kind {
            "lib" | "rlib" | "dylib" | "cdylib" | "staticlib" | "proc-macro" => format!("lib-{name}"),
            "bin" => format!("bin-{name}"),
            "custom-build" => format!("build-script-{name}"),
            "example" => format!("example-{name}"),
            "test" => format!("integration-test-{name}"),
            "bench" => format!("bench-{name}"),
            _ => return None,
        }
    };
    Some(stem)
}

fn extract_unit_hash_from_artifact_path(path: &Path) -> Option<String> {
    // Fine-grained: `.../build/<pkg>/<16hex>/out/<file>`
    if let Some(out_dir) = path.parent()
        && out_dir.file_name() == Some(OsStr::new("out"))
        && let Some(hash_dir) = out_dir.parent()
        && let Some(hash) = hash_dir.file_name().and_then(OsStr::to_str)
        && is_hex16(hash)
    {
        return Some(hash.to_string());
    }
    // Classic custom-build uplift: `.../build/<pkg>-<16hex>/build-script-*`
    if let Some(unit_dir) = path.parent()
        && let Some(build_dir) = unit_dir.parent()
        && build_dir.file_name() == Some(OsStr::new("build"))
        && let Some(unit_name) = unit_dir.file_name().and_then(OsStr::to_str)
        && let Some((_, hash)) = unit_name.rsplit_once('-')
        && is_hex16(hash)
    {
        return Some(hash.to_string());
    }
    // Classic: `.../deps/libfoo-<16hex>.rlib` or `.../deps/foo-<16hex>.rmeta`
    let stem = path.file_stem()?.to_str()?;
    let (_, hash) = stem.rsplit_once('-')?;
    is_hex16(hash).then(|| hash.to_string())
}

fn package_name_from_id(package_id: &str) -> Option<String> {
    // Cargo 1.77+ PackageIdSpec: `path+file:///...#pkg@0.1.0` or `...#0.1.0`
    if let Some((_, frag)) = package_id.rsplit_once('#') {
        if let Some((name, _ver)) = frag.split_once('@') {
            return Some(name.to_string());
        }
        // When `#0.1.0` omits `@`, package name is the last path segment before `#`.
        let before = package_id.rsplit_once('#')?.0;
        let last = before.rsplit('/').next()?;
        if !last.is_empty() {
            return Some(last.to_string());
        }
    }
    // Classic PackageId: `pkg 0.1.0 (path+file://...)`
    package_id.split_whitespace().next().map(str::to_owned)
}

fn is_hex16(s: &str) -> bool {
    s.len() == 16 && s.bytes().all(|b| b.is_ascii_hexdigit())
}

fn record_fingerprint_unit(
    b: &mut SealBuilder,
    unit: &IndexedFpUnit,
    is_path_pkg: bool,
    pkg_root: Option<&Path>,
    build_dir: &Path,
    ws_root: Option<&Path>,
    dep_dir_budget: &mut usize,
) -> Option<()> {
    let hash_file = unit.fp_dir.join(&unit.stem);
    let json_file = unit.fp_dir.join(format!("{}.json", unit.stem));
    let dep_file = unit.fp_dir.join(format!("dep-{}", unit.stem));
    let output_file = unit.fp_dir.join(format!("output-{}", unit.stem));
    let invoked_ts = unit.fp_dir.join("invoked.timestamp");

    // Hash file + JSON file MUST exist and be settled.
    b.record_required_file(&hash_file);
    b.record_required_file(&json_file);
    b.record_file_or_absent(&dep_file);
    b.record_file_or_absent(&output_file);
    b.record_file_or_absent(&invoked_ts);
    if b.failed.is_some() {
        return None;
    }

    // Verify invoked.timestamp was not updated during this Cargo run.
    if let Some(EntryExpect::Present(ts_id)) = b.entries.get(&invoked_ts)
        && !ts_id.settled(b.run_started)
    {
        b.fail(format!("unsettled invoked.timestamp {}", invoked_ts.display()));
        return None;
    }

    // Refuse to seal if `output-*` contains any cached warning/diagnostic!
    if matches!(b.entries.get(&output_file), Some(EntryExpect::Present(_))) {
        match output_cache_has_diagnostics(&output_file) {
            Some(false) => {}
            Some(true) => {
                b.fail(format!("cached diagnostics in {}", output_file.display()));
                return None;
            }
            None => {
                b.fail(format!("failed to read output cache {}", output_file.display()));
                return None;
            }
        }
    }

    // Record out_dir sibling artifacts (`.d`, `.rmeta`, un-uplifted copies).
    if let Some(out_dir) = &unit.out_dir
        && let Ok(rd) = fs::read_dir(out_dir)
    {
        for entry in rd.flatten() {
            let p = entry.path();
            if p.is_file() {
                let name = entry.file_name();
                let name_str = name.to_string_lossy();
                // Skip ephemeral `.rcgu.o` / `.rcgu.obj` objects (tracked by Cargo incremental
                // session dir; compiler outputs are the `.rlib`/`.rmeta`/bin/`.d`).
                if !name_str.ends_with(".rcgu.o") && !name_str.ends_with(".rcgu.obj") {
                    b.record_required_file(&p);
                }
            }
        }
        // Track fine-grained `.forge-host` dir if present or absent.
        b.record_dir_or_absent(&out_dir.join(".forge-host"));
    }

    // Parse `<stem>.json` to find `CheckDepInfo` and record every source file
    // and env-dep for path packages.
    let json_text = match fs::read_to_string(&json_file) {
        Ok(t) => t,
        Err(e) => {
            b.fail(format!("read fp json {} failed: {e}", json_file.display()));
            return None;
        }
    };
    let fp_val: serde_json::Value = match serde_json::from_str(&json_text) {
        Ok(v) => v,
        Err(e) => {
            b.fail(format!("parse fp json {} failed: {e}", json_file.display()));
            return None;
        }
    };
    if let Some(locals) = fp_val.get("local").and_then(|l| l.as_array()) {
        for local in locals {
            if let Some(cdi) = local.get("CheckDepInfo")
                && let Some(dep_rel) = cdi.get("dep_info").and_then(|v| v.as_str())
            {
                let dep_path = join_rel_normalized(build_dir, Path::new(dep_rel));
                b.record_required_file(&dep_path);
                if b.failed.is_some() {
                    return None;
                }
                if is_path_pkg {
                    let Some(pkg_root) = pkg_root else {
                        b.fail(format!("missing pkg_root for {}", unit.stem));
                        return None;
                    };
                    let dep_bytes = match fs::read(&dep_path) {
                        Ok(bytes) => bytes,
                        Err(e) => {
                            b.fail(format!("read dep-info {} failed: {e}", dep_path.display()));
                            return None;
                        }
                    };
                    let Some(parsed) = parse_cargo_dep_info(&dep_bytes, pkg_root, build_dir, ws_root) else {
                        b.fail(format!("parse dep-info {} failed", dep_path.display()));
                        return None;
                    };
                    for src_path in parsed.files {
                        // B3: Dep-info source entries MUST exist (fail closed, NEVER record Absent).
                        // If an entry is a directory, track it recursively up to the cap.
                        match fs::metadata(&src_path) {
                            Ok(md) if md.is_dir() => {
                                if walk_tree_capped(b, &src_path, false, dep_dir_budget).is_none() {
                                    b.fail(format!("dep-info dir walk failed on {}", src_path.display()));
                                    return None;
                                }
                            }
                            Ok(_) => {
                                b.record_required_file(&src_path);
                            }
                            Err(e) => {
                                b.fail(format!("missing/unreadable dep-info source {}: {e}", src_path.display()));
                                return None;
                            }
                        }
                        if b.failed.is_some() {
                            return None;
                        }
                    }
                    for env_name in parsed.env_vars {
                        b.note_env_dep(&env_name);
                    }
                }
            } else if local.get("Precalculated").is_some() {
                // Precalculated is normal for registry/git crates.
                if is_path_pkg {
                    // A path compiler unit with Precalculated instead of CheckDepInfo:
                    // fail closed so we never miss a source dependency.
                    b.fail(format!("path unit {} has Precalculated local fp", unit.stem));
                    return None;
                }
            } else if local.get("RerunIfEnvChanged").is_some() {
                if let Some(var) = local
                    .get("RerunIfEnvChanged")
                    .and_then(|v| v.get("var"))
                    .and_then(|v| v.as_str())
                {
                    b.note_env_dep(var);
                }
            } else if local.get("RerunIfChanged").is_none() {
                // Unknown local fingerprint variant: fail closed.
                b.fail(format!("unknown local fp variant in {}", json_file.display()));
                return None;
            }
        }
    }

    Some(())
}

/// Returns `Some(true)` if Cargo's `output-<stem>` cache file contains any
/// warning/diagnostic/future-incompat notice that Cargo would replay on a no-op
/// build, `Some(false)` if it is empty or only contains Cargo's silent internal
/// `$message_type == "unused_extern"` metadata lines, or `None` on I/O error
/// (fail closed).
pub(crate) fn output_cache_has_diagnostics(path: &Path) -> Option<bool> {
    let text = fs::read_to_string(path).ok()?;
    for line in text.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let Ok(val) = serde_json::from_str::<serde_json::Value>(trimmed) else {
            // Non-JSON output: Cargo may print it on no-op -> fail closed!
            return Some(true);
        };
        let silent_unused_extern =
            val.get("$message_type").and_then(|v| v.as_str()) == Some("unused_extern");
        if !silent_unused_extern {
            return Some(true);
        }
    }
    Some(false)
}

// ---------------------------------------------------------------------------
// Cargo binary `dep-*` parser
// ---------------------------------------------------------------------------

#[derive(Debug, PartialEq, Eq)]
pub(crate) struct ParsedDepInfo {
    pub files: Vec<PathBuf>,
    pub env_vars: Vec<String>,
}

/// Parse Cargo's binary `dep-<kind>-<name>` file (both classic v1 and Cargo
/// 1.78+/1.100 checksum-extended v1 `0xff 0x01`). Fails closed (`None`) on any
/// unknown version, unknown path type, checksum mode, or trailing garbage.
pub(crate) fn parse_cargo_dep_info(
    data: &[u8],
    pkg_root: &Path,
    build_root: &Path,
    ws_root: Option<&Path>,
) -> Option<ParsedDepInfo> {
    let mut r = Reader::new(data);
    let version = r.take_u32()?;
    if version != 1 {
        return None;
    }

    // Detect Cargo 1.78+/1.100 checksum header (`0xff`, subversion `1`).
    let has_checksum_flags = if r.peek_u8() == Some(0xff) {
        let _marker = r.take_u8()?;
        let subver = r.take_u8()?;
        if subver != 1 {
            return None;
        }
        true
    } else {
        false
    };

    let file_count = r.take_u32()? as usize;
    if file_count > MAX_SEAL_ENTRIES {
        return None;
    }
    let mut files = Vec::with_capacity(file_count);
    for _ in 0..file_count {
        let path_type = r.take_u8()?;
        let raw_path = r.take_bytes()?;
        let rel_os = decode_os_bytes(raw_path)?;
        let rel = Path::new(&rel_os);
        let resolved = match path_type {
            // PackageRootRelative
            0 => join_rel_normalized(pkg_root, rel),
            // BuildRootRelative (also holds absolute paths, where join_rel_normalized returns the normalized absolute path)
            1 => join_rel_normalized(build_root, rel),
            // WorkspaceRootRelative (Cargo 1.85+/1.100 workspace-root-relative dep paths)
            2 => join_rel_normalized(ws_root?, rel),
            _ => return None,
        };
        if has_checksum_flags {
            let has_cksum = r.take_u8()?;
            if has_cksum != 0 {
                // Checksum-freshness mode (unstable `-Z checksum-freshness`): fail closed.
                return None;
            }
        }
        files.push(resolved);
    }

    let env_count = r.take_u32()? as usize;
    if env_count > 4096 {
        return None;
    }
    let mut env_vars = Vec::with_capacity(env_count);
    for _ in 0..env_count {
        let k = r.take_string()?;
        let has_val = r.take_u8()?;
        match has_val {
            0 => {}
            1 => {
                let _val = r.take_bytes()?;
            }
            _ => return None,
        }
        env_vars.push(k);
    }

    if !r.is_eof() {
        return None;
    }

    Some(ParsedDepInfo { files, env_vars })
}

// ---------------------------------------------------------------------------
// Build script tracking (RunCustomBuild)
// ---------------------------------------------------------------------------

struct BuildScriptPaths {
    fp_dir: PathBuf,
    output: PathBuf,
    stderr: PathBuf,
    root_output: PathBuf,
    invoked_ts: PathBuf,
}

fn resolve_build_script_paths(out_dir: &Path) -> Option<BuildScriptPaths> {
    let out_dir = normalize_path(out_dir);
    if out_dir.file_name() != Some(OsStr::new("out")) {
        return None;
    }
    let unit_dir = out_dir.parent()?;
    // Fine-grained layout: `<profile>/build/<pkg>/<hash>/out`
    let fg_fp = unit_dir.join("fingerprint");
    let fg_run = unit_dir.join("run");
    if fg_fp.is_dir() && fg_run.is_dir() {
        let invoked_ts = if fg_run.join("invoked.timestamp").is_file() {
            fg_run.join("invoked.timestamp")
        } else {
            fg_fp.join("invoked.timestamp")
        };
        return Some(BuildScriptPaths {
            fp_dir: fg_fp,
            output: fg_run.join("stdout"),
            stderr: fg_run.join("stderr"),
            root_output: fg_run.join("root-output"),
            invoked_ts,
        });
    }
    // Classic layout: `<profile>/build/<pkg>-<hash>/out`
    let pkg_hash = unit_dir.file_name()?;
    let build_parent = unit_dir.parent()?;
    if build_parent.file_name() != Some(OsStr::new("build")) {
        return None;
    }
    let profile_dir = build_parent.parent()?;
    let classic_fp = profile_dir.join(".fingerprint").join(pkg_hash);
    if classic_fp.is_dir() {
        let invoked_ts = if unit_dir.join("invoked.timestamp").is_file() {
            unit_dir.join("invoked.timestamp")
        } else {
            classic_fp.join("invoked.timestamp")
        };
        return Some(BuildScriptPaths {
            fp_dir: classic_fp,
            output: unit_dir.join("output"),
            stderr: unit_dir.join("stderr"),
            root_output: unit_dir.join("root-output"),
            invoked_ts,
        });
    }
    None
}

fn build_script_has_warnings(output: &Path, stderr: &Path) -> Option<bool> {
    if let Ok(md) = fs::metadata(stderr)
        && md.len() > 0
    {
        return Some(true);
    }
    let text = fs::read_to_string(output).ok()?;
    for line in text.lines() {
        if line.starts_with("cargo:warning=")
            || line.starts_with("cargo::warning=")
            || line.starts_with("cargo::error=")
        {
            return Some(true);
        }
    }
    Some(false)
}

fn record_build_script(
    b: &mut SealBuilder,
    bs: &CapturedBuildScript,
    pkg_root: Option<&Path>,
    is_path_pkg: bool,
    budget: &mut usize,
) -> Option<()> {
    let Some(paths) = resolve_build_script_paths(&bs.out_dir) else {
        b.fail(format!("unrecognized build script out_dir {}", bs.out_dir.display()));
        return None;
    };

    // Refuse to seal if a path package's build script emitted cargo::warning / stderr
    // (Cargo only replays build-script warnings for local path packages, never
    // for registry or git dependencies).
    if is_path_pkg {
        match build_script_has_warnings(&paths.output, &paths.stderr) {
            Some(false) => {}
            Some(true) => {
                b.fail(format!("build script {} emitted warning/stderr", bs.package_id));
                return None;
            }
            None => {
                b.fail(format!("failed to read build script output {}", paths.output.display()));
                return None;
            }
        }
    }

    b.record_required_file(&paths.output);
    b.record_required_file(&paths.root_output);
    b.record_required_file(&paths.invoked_ts);
    b.record_file_or_absent(&paths.stderr);
    b.record_required_dir(&paths.fp_dir);

    // Find `run-build-script-*.json` inside `paths.fp_dir`.
    let rd = match fs::read_dir(&paths.fp_dir) {
        Ok(rd) => rd,
        Err(e) => {
            b.fail(format!("read_dir {} failed: {e}", paths.fp_dir.display()));
            return None;
        }
    };
    let mut json_file: Option<PathBuf> = None;
    let mut hash_file: Option<PathBuf> = None;
    for entry in rd.flatten() {
        let name = entry.file_name();
        let Some(s) = name.to_str() else { continue };
        if s.starts_with("run-build-script-") && s.ends_with(".json") {
            let stem = &s[..s.len() - ".json".len()];
            hash_file = Some(paths.fp_dir.join(stem));
            json_file = Some(entry.path());
            break;
        }
    }
    let (Some(hash_file), Some(json_file)) = (hash_file, json_file) else {
        b.fail(format!("missing run-build-script-*.json in {}", paths.fp_dir.display()));
        return None;
    };
    b.record_required_file(&hash_file);
    b.record_required_file(&json_file);
    if b.failed.is_some() {
        return None;
    }

    let text = match fs::read_to_string(&json_file) {
        Ok(t) => t,
        Err(e) => {
            b.fail(format!("read {} failed: {e}", json_file.display()));
            return None;
        }
    };
    let val: serde_json::Value = match serde_json::from_str(&text) {
        Ok(v) => v,
        Err(e) => {
            b.fail(format!("parse {} failed: {e}", json_file.display()));
            return None;
        }
    };
    let Some(locals) = val.get("local").and_then(|l| l.as_array()) else {
        b.fail(format!("missing local array in {}", json_file.display()));
        return None;
    };

    for local in locals {
        if let Some(ric) = local.get("RerunIfChanged") {
            if let Some(arr) = ric.get("paths").and_then(|p| p.as_array()) {
                for item in arr {
                    let Some(raw) = item.as_str() else {
                        b.fail(format!("non-string rerun-if-changed path in {}", json_file.display()));
                        return None;
                    };
                    let raw = raw.trim_end_matches('\r');
                    let is_abs = Path::new(raw).is_absolute();
                    // For immutable registry/git dependencies, relative rerun-if-changed
                    // paths live inside `$CARGO_HOME/{registry/src,git/checkouts}` (already
                    // guarded by the registry/git directory sentinels). Still track any
                    // external absolute rerun-if-changed path (e.g. system pkg-config files).
                    if !is_path_pkg && !is_abs {
                        continue;
                    }
                    let resolved = if is_abs {
                        normalize_path(Path::new(raw))
                    } else {
                        let Some(root) = pkg_root else {
                            b.fail(format!("missing pkg_root for rerun-if-changed {}", raw));
                            return None;
                        };
                        join_rel_normalized(root, Path::new(raw))
                    };
                    if record_rerun_path(b, &resolved, budget).is_none() {
                        b.fail(format!("record_rerun_path failed on {}", resolved.display()));
                        return None;
                    }
                }
            }
        } else if let Some(env_obj) = local.get("RerunIfEnvChanged") {
            if let Some(var) = env_obj.get("var").and_then(|v| v.as_str()) {
                b.note_env_dep(var);
            }
        } else if local.get("Precalculated").is_some() {
            // Legacy build script without `rerun-if-*`: for path packages,
            // track every file & dir in the package root (skipping `.git` and `target`),
            // failing closed if > MAX_BUILD_SCRIPT_ENTRIES.
            if is_path_pkg {
                let Some(root) = pkg_root else {
                    b.fail(format!("missing pkg_root for legacy build script {}", bs.package_id));
                    return None;
                };
                if walk_tree_capped(b, root, true, budget).is_none() {
                    b.fail(format!("legacy build script tree walk failed on {}", root.display()));
                    return None;
                }
            }
        } else {
            // Unknown local fingerprint variant: fail closed.
            b.fail(format!("unknown build script local fp variant in {}", json_file.display()));
            return None;
        }
    }

    Some(())
}

fn record_rerun_path(b: &mut SealBuilder, path: &Path, budget: &mut usize) -> Option<()> {
    match fs::symlink_metadata(path) {
        Err(e) if e.kind() == io::ErrorKind::NotFound => {
            if *budget == 0 {
                return None;
            }
            *budget -= 1;
            b.record_file_or_absent(path);
            b.failed.is_none().then_some(())
        }
        Ok(md) if md.is_dir() => walk_tree_capped(b, path, false, budget),
        Ok(_) => {
            if *budget == 0 {
                return None;
            }
            *budget -= 1;
            b.record_required_file(path);
            b.failed.is_none().then_some(())
        }
        Err(_) => None,
    }
}

fn walk_tree_capped(b: &mut SealBuilder, root: &Path, skip_vcs_and_target: bool, budget: &mut usize) -> Option<()> {
    let mut stack = vec![(root.to_path_buf(), 0usize)];
    while let Some((dir, depth)) = stack.pop() {
        if *budget == 0 {
            return None;
        }
        *budget -= 1;
        b.record_required_dir(&dir);
        if b.failed.is_some() {
            return None;
        }
        let rd = fs::read_dir(&dir).ok()?;
        for entry in rd {
            let entry = entry.ok()?;
            let name = entry.file_name();
            if skip_vcs_and_target && (name == ".git" || (depth == 0 && name == "target")) {
                continue;
            }
            let ft = entry.file_type().ok()?;
            if ft.is_symlink() {
                // Resolve symlinks carefully: fail closed on symlink loops or broken links.
                let p = entry.path();
                if p.is_dir() {
                    return None;
                }
                if *budget == 0 {
                    return None;
                }
                *budget -= 1;
                b.record_required_file(&p);
                if b.failed.is_some() {
                    return None;
                }
            } else if ft.is_dir() {
                stack.push((entry.path(), depth + 1));
            } else {
                if *budget == 0 {
                    return None;
                }
                *budget -= 1;
                b.record_required_file(&entry.path());
                if b.failed.is_some() {
                    return None;
                }
            }
        }
    }
    Some(())
}

// ---------------------------------------------------------------------------
// Atomic seal write + LRU eviction + index pointer
// ---------------------------------------------------------------------------

fn write_seal_atomic(seal: &NoopSeal, key_hex: &str) {
    let Some(bytes) = seal.encode() else { return };
    let Some(dir) = seal.seal_path.parent() else { return };
    if fs::create_dir_all(dir).is_err() {
        return;
    }
    if write_file_atomic(&seal.seal_path, &bytes).is_err() {
        return;
    }
    evict_seal_lru(dir);

    // Update O(1) lookup pointer in `$FORGE_HOME/cache/noop-index/<key>.ptr`.
    let ptr = pointer_path(&store::forge_home(), key_hex);
    if let Some(parent) = ptr.parent()
        && fs::create_dir_all(parent).is_ok()
    {
        let raw = encode_os_bytes(seal.seal_path.as_os_str());
        let _ = write_file_atomic(&ptr, &raw);
    }
}

fn write_file_atomic(path: &Path, bytes: &[u8]) -> io::Result<()> {
    let (tmp, mut file) = loop {
        let tmp = store::temp_sibling(path);
        if tmp == path {
            continue;
        }
        match File::create_new(&tmp) {
            Ok(file) => break (tmp, file),
            Err(e) if e.kind() == io::ErrorKind::AlreadyExists => continue,
            Err(e) => return Err(e),
        }
    };
    let res = file.write_all(bytes);
    drop(file);
    if let Err(e) = res.and_then(|_| fs::rename(&tmp, path)) {
        let _ = fs::remove_file(&tmp);
        return Err(e);
    }
    Ok(())
}

fn evict_seal_lru(dir: &Path) {
    let Ok(rd) = fs::read_dir(dir) else { return };
    let mut seals: Vec<(SystemTime, PathBuf)> = rd
        .flatten()
        .filter_map(|e| {
            let p = e.path();
            if p.extension().and_then(OsStr::to_str) != Some("seal") {
                return None;
            }
            let mt = e.metadata().ok()?.modified().ok()?;
            Some((mt, p))
        })
        .collect();
    if seals.len() <= SEAL_LRU_LIMIT {
        return;
    }
    // Newest first.
    seals.sort_by_key(|a| std::cmp::Reverse(a.0));
    for (_, old) in seals.into_iter().skip(SEAL_LRU_LIMIT) {
        let _ = fs::remove_file(old);
    }
}

// ---------------------------------------------------------------------------
// Shadow disagreement log & `forge doctor` integration
// ---------------------------------------------------------------------------

pub(crate) fn shadow_log_path(forge_home: &Path) -> PathBuf {
    forge_home.join(SHADOW_LOG_FILE)
}

pub(crate) fn log_shadow_disagreement(forge_home: &Path, cwd: &Path, argv: &[String], detail: &str) {
    let path = shadow_log_path(forge_home);
    if let Some(parent) = path.parent() {
        let _ = fs::create_dir_all(parent);
    }
    let ts = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs());
    let argv_joined = argv.join(" ");
    let clean = |s: &str| s.replace(['\t', '\r', '\n'], " ");
    let line = format!(
        "FALSE_FRESH\t{ts}\tcwd={}\targv={}\tdetail={}\n",
        clean(&cwd.display().to_string()),
        clean(&argv_joined),
        clean(detail),
    );
    if let Ok(mut f) = fs::OpenOptions::new().create(true).append(true).open(&path) {
        let _ = f.write_all(line.as_bytes());
    }
}

/// Format shadow disagreement summary for `forge doctor`, if any disagreements
/// have been recorded in `$FORGE_HOME/noop-shadow.log`.
pub(crate) fn format_doctor_shadow_status(forge_home: &Path) -> Option<String> {
    let path = shadow_log_path(forge_home);
    let text = fs::read_to_string(&path).ok()?;
    let lines: Vec<&str> = text.lines().filter(|l| !l.trim().is_empty()).collect();
    if lines.is_empty() {
        return None;
    }
    let count = lines.len();
    let latest = lines.last().copied().unwrap_or("");
    Some(format!(
        "warn  noop-seal  {count} shadow disagreement{} in {}\n                 latest: {latest}",
        if count == 1 { "" } else { "s" },
        path.display(),
    ))
}

/// Print shadow disagreement summary during `forge doctor` when present.
pub(crate) fn print_doctor_shadow_status(forge_home: &Path) {
    if let Some(msg) = format_doctor_shadow_status(forge_home) {
        println!("{msg}");
    }
}

// ---------------------------------------------------------------------------
// Profile `Finished` description helper
// ---------------------------------------------------------------------------

/// Compute Cargo's exact `Finished` profile description (e.g.
/// `"unoptimized + debuginfo"`, `"optimized"`, `"optimized + debuginfo"`) from
/// workspace manifest, profile defaults, env overrides, and `--config` overrides.
pub(crate) fn resolve_profile_description(
    manifest: Option<&toml_edit::Document<String>>,
    profile_name: &str,
    config_overrides: &[String],
) -> String {
    // Follow `inherits` chain up to depth 8.
    let mut chain = Vec::new();
    let mut cur = profile_name.to_string();
    for _ in 0..8 {
        if chain.contains(&cur) {
            break;
        }
        chain.push(cur.clone());
        let next = manifest
            .and_then(|d| d.get("profile"))
            .and_then(|p| p.get(&cur))
            .and_then(|p| p.get("inherits"))
            .and_then(|i| i.as_str())
            .map(str::to_owned);
        match next {
            Some(inh) => cur = inh,
            None => break,
        }
    }

    // Built-in Cargo profile defaults at the root of the chain.
    let root = chain.last().map(String::as_str).unwrap_or("dev");
    let (mut opt_level, mut debug_on) = match root {
        "release" | "bench" => ("3".to_string(), false),
        _ => ("0".to_string(), true),
    };

    // Apply manifest tables from base to leaf.
    for name in chain.iter().rev() {
        if let Some(tbl) = manifest
            .and_then(|d| d.get("profile"))
            .and_then(|p| p.get(name))
            .and_then(|p| p.as_table_like())
        {
            if let Some(ol) = tbl.get("opt-level") {
                if let Some(i) = ol.as_integer() {
                    opt_level = i.to_string();
                } else if let Some(s) = ol.as_str() {
                    opt_level = s.to_string();
                }
            }
            if let Some(dbg) = tbl.get("debug") {
                debug_on = parse_debug_enabled(dbg);
            }
        }
    }

    // Apply `CARGO_PROFILE_<UPPER>_OPT_LEVEL` / `CARGO_PROFILE_<UPPER>_DEBUG`.
    let env_prefix = format!("CARGO_PROFILE_{}", profile_name.to_ascii_uppercase().replace('-', "_"));
    if let Ok(ol) = std::env::var(format!("{env_prefix}_OPT_LEVEL"))
        && !ol.is_empty()
    {
        opt_level = ol;
    }
    if let Ok(dbg) = std::env::var(format!("{env_prefix}_DEBUG"))
        && !dbg.is_empty()
    {
        debug_on = parse_debug_str(&dbg);
    }

    // Apply `--config` overrides.
    for spec in config_overrides {
        if spec.contains('=')
            && let Ok(doc) = toml_edit::Document::parse(spec.clone())
            && let Some(tbl) = doc
                .get("profile")
                .and_then(|p| p.get(profile_name))
                .and_then(|p| p.as_table_like())
        {
            if let Some(ol) = tbl.get("opt-level") {
                if let Some(i) = ol.as_integer() {
                    opt_level = i.to_string();
                } else if let Some(s) = ol.as_str() {
                    opt_level = s.to_string();
                }
            }
            if let Some(dbg) = tbl.get("debug") {
                debug_on = parse_debug_enabled(dbg);
            }
        }
    }

    let opt_str = if opt_level == "0" { "unoptimized" } else { "optimized" };
    if debug_on {
        format!("{opt_str} + debuginfo")
    } else {
        opt_str.to_string()
    }
}

fn parse_debug_enabled(item: &toml_edit::Item) -> bool {
    if let Some(b) = item.as_bool() {
        return b;
    }
    if let Some(i) = item.as_integer() {
        return i != 0;
    }
    if let Some(s) = item.as_str() {
        return parse_debug_str(s);
    }
    true
}

fn parse_debug_str(s: &str) -> bool {
    !matches!(s.trim().to_ascii_lowercase().as_str(), "0" | "false" | "none")
}

// ---------------------------------------------------------------------------
// Filesystem identity allowlist (§2.5)
// ---------------------------------------------------------------------------

/// Returns `true` only on filesystems known to maintain reliable, unforgeable
/// file IDs and `ctime`/`ChangeTime` semantics.
///
/// Allowlist:
/// - macOS: APFS, HFS+
/// - Linux: ext2/3/4, XFS, Btrfs, ZFS, tmpfs, overlayfs, bcachefs
/// - Windows: NTFS, ReFS
/// - Everything else (FAT/exFAT, SMB/NFS, 9p/drvfs, FUSE): fail closed (`false`).
pub(crate) fn is_identity_capable_fs(path: &Path) -> bool {
    #[cfg(target_os = "macos")]
    {
        use std::ffi::{CStr, CString};
        let Ok(cpath) = CString::new(path.as_os_str().as_bytes()) else {
            return false;
        };
        let mut st: libc::statfs = unsafe { std::mem::zeroed() };
        if unsafe { libc::statfs(cpath.as_ptr(), &mut st) } != 0 {
            return false;
        }
        let fstype = unsafe { CStr::from_ptr(st.f_fstypename.as_ptr()) };
        matches!(fstype.to_str(), Ok("apfs" | "hfs"))
    }
    #[cfg(target_os = "linux")]
    {
        use std::ffi::CString;
        const EXT4_SUPER_MAGIC: i64 = 0xEF53;
        const XFS_SUPER_MAGIC: i64 = 0x5846_5342;
        const BTRFS_SUPER_MAGIC: i64 = 0x9123_683E;
        const ZFS_SUPER_MAGIC: i64 = 0x2FC1_2FC1;
        const TMPFS_MAGIC: i64 = 0x0102_1994;
        const OVERLAYFS_SUPER_MAGIC: i64 = 0x794C_7630;
        const BCACHEFS_SUPER_MAGIC: i64 = 0xCA45_1A4E;

        let Ok(cpath) = CString::new(path.as_os_str().as_bytes()) else {
            return false;
        };
        let mut st: libc::statfs = unsafe { std::mem::zeroed() };
        if unsafe { libc::statfs(cpath.as_ptr(), &mut st) } != 0 {
            return false;
        }
        let ftype = st.f_type as i64;
        matches!(
            ftype,
            EXT4_SUPER_MAGIC
                | XFS_SUPER_MAGIC
                | BTRFS_SUPER_MAGIC
                | ZFS_SUPER_MAGIC
                | TMPFS_MAGIC
                | OVERLAYFS_SUPER_MAGIC
                | BCACHEFS_SUPER_MAGIC
        )
    }
    #[cfg(windows)]
    {
        win_fs_allowlist::is_ntfs_or_refs(path)
    }
    #[cfg(not(any(target_os = "macos", target_os = "linux", windows)))]
    {
        let _ = path;
        false
    }
}

#[cfg(windows)]
mod win_fs_allowlist {
    use std::ffi::c_void;
    use std::os::windows::fs::OpenOptionsExt;
    use std::os::windows::io::AsRawHandle;
    use std::path::Path;

    const FILE_FLAG_BACKUP_SEMANTICS: u32 = 0x0200_0000;
    const FILE_READ_ATTRIBUTES: u32 = 0x0080;

    unsafe extern "system" {
        fn GetVolumeInformationByHandleW(
            file: *mut c_void,
            vol_name: *mut u16,
            vol_name_size: u32,
            vol_serial: *mut u32,
            max_comp_len: *mut u32,
            fs_flags: *mut u32,
            fs_name: *mut u16,
            fs_name_size: u32,
        ) -> i32;
    }

    pub(super) fn is_ntfs_or_refs(path: &Path) -> bool {
        let Ok(file) = std::fs::OpenOptions::new()
            .access_mode(FILE_READ_ATTRIBUTES)
            .custom_flags(FILE_FLAG_BACKUP_SEMANTICS)
            .open(path)
        else {
            return false;
        };
        let mut fs_name = [0u16; 64];
        let ok = unsafe {
            GetVolumeInformationByHandleW(
                file.as_raw_handle(),
                std::ptr::null_mut(),
                0,
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                fs_name.as_mut_ptr(),
                fs_name.len() as u32,
            )
        };
        if ok == 0 {
            return false;
        }
        let len = fs_name.iter().position(|&c| c == 0).unwrap_or(fs_name.len());
        let name = String::from_utf16_lossy(&fs_name[..len]);
        name.eq_ignore_ascii_case("NTFS") || name.eq_ignore_ascii_case("ReFS")
    }
}

// ---------------------------------------------------------------------------
// Compact binary encoding/decoding helpers
// ---------------------------------------------------------------------------

fn encode_os_bytes(s: &OsStr) -> Vec<u8> {
    #[cfg(unix)]
    {
        s.as_bytes().to_vec()
    }
    #[cfg(not(unix))]
    {
        s.to_string_lossy().as_bytes().to_vec()
    }
}

fn decode_os_bytes(raw: &[u8]) -> Option<OsString> {
    #[cfg(unix)]
    {
        Some(OsString::from_vec(raw.to_vec()))
    }
    #[cfg(not(unix))]
    {
        std::str::from_utf8(raw).ok().map(OsString::from)
    }
}

fn encode_bytes(raw: &[u8], out: &mut Vec<u8>) -> Option<()> {
    out.extend_from_slice(&u32::try_from(raw.len()).ok()?.to_le_bytes());
    out.extend_from_slice(raw);
    Some(())
}

fn encode_str(s: &str, out: &mut Vec<u8>) -> Option<()> {
    encode_bytes(s.as_bytes(), out)
}

fn encode_path(p: &Path, out: &mut Vec<u8>) -> Option<()> {
    #[cfg(unix)]
    {
        encode_bytes(p.as_os_str().as_bytes(), out)
    }
    #[cfg(not(unix))]
    {
        encode_bytes(p.to_str()?.as_bytes(), out)
    }
}

fn encode_identity(id: &FileIdentity, out: &mut Vec<u8>) {
    out.extend_from_slice(&id.dev.to_le_bytes());
    out.extend_from_slice(&id.ino.to_le_bytes());
    out.extend_from_slice(&id.len.to_le_bytes());
    out.extend_from_slice(&id.mtime.to_le_bytes());
    out.extend_from_slice(&id.mtime_nsec.to_le_bytes());
    out.extend_from_slice(&id.ctime.to_le_bytes());
    out.extend_from_slice(&id.ctime_nsec.to_le_bytes());
}

struct Reader<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    fn new(buf: &'a [u8]) -> Self {
        Self { buf, pos: 0 }
    }

    fn is_eof(&self) -> bool {
        self.pos == self.buf.len()
    }

    fn peek_u8(&self) -> Option<u8> {
        self.buf.get(self.pos).copied()
    }

    fn take_u8(&mut self) -> Option<u8> {
        let b = *self.buf.get(self.pos)?;
        self.pos += 1;
        Some(b)
    }

    fn take_u32(&mut self) -> Option<u32> {
        let end = self.pos.checked_add(4)?;
        let s: [u8; 4] = self.buf.get(self.pos..end)?.try_into().ok()?;
        self.pos = end;
        Some(u32::from_le_bytes(s))
    }

    fn take_u64(&mut self) -> Option<u64> {
        let end = self.pos.checked_add(8)?;
        let s: [u8; 8] = self.buf.get(self.pos..end)?.try_into().ok()?;
        self.pos = end;
        Some(u64::from_le_bytes(s))
    }

    fn take_i64(&mut self) -> Option<i64> {
        let end = self.pos.checked_add(8)?;
        let s: [u8; 8] = self.buf.get(self.pos..end)?.try_into().ok()?;
        self.pos = end;
        Some(i64::from_le_bytes(s))
    }

    fn take_u128(&mut self) -> Option<u128> {
        let end = self.pos.checked_add(16)?;
        let s: [u8; 16] = self.buf.get(self.pos..end)?.try_into().ok()?;
        self.pos = end;
        Some(u128::from_le_bytes(s))
    }

    fn take_32(&mut self) -> Option<[u8; 32]> {
        let end = self.pos.checked_add(32)?;
        let s: [u8; 32] = self.buf.get(self.pos..end)?.try_into().ok()?;
        self.pos = end;
        Some(s)
    }

    fn take_bytes(&mut self) -> Option<&'a [u8]> {
        let len = self.take_u32()? as usize;
        let end = self.pos.checked_add(len)?;
        let slice = self.buf.get(self.pos..end)?;
        self.pos = end;
        Some(slice)
    }

    fn take_string(&mut self) -> Option<String> {
        let raw = self.take_bytes()?;
        std::str::from_utf8(raw).ok().map(str::to_owned)
    }

    fn take_path(&mut self) -> Option<PathBuf> {
        let raw = self.take_bytes()?;
        decode_os_bytes(raw).map(PathBuf::from)
    }

    fn take_identity(&mut self) -> Option<FileIdentity> {
        Some(FileIdentity {
            dev: self.take_u64()?,
            ino: self.take_u128()?,
            len: self.take_u64()?,
            mtime: self.take_i64()?,
            mtime_nsec: self.take_i64()?,
            ctime: self.take_i64()?,
            ctime_nsec: self.take_i64()?,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn s(items: &[&str]) -> Vec<String> {
        items.iter().map(|v| (*v).to_string()).collect()
    }

    #[test]
    fn mode_parsing() {
        assert_eq!(Mode::from_var(None), Mode::Off);
        assert_eq!(Mode::from_var(Some(OsStr::new("0"))), Mode::Off);
        assert_eq!(Mode::from_var(Some(OsStr::new(""))), Mode::Off);
        assert_eq!(Mode::from_var(Some(OsStr::new("bogus"))), Mode::Off);
        assert_eq!(Mode::from_var(Some(OsStr::new("shadow"))), Mode::Shadow);
        assert_eq!(Mode::from_var(Some(OsStr::new("SHADOW"))), Mode::Shadow);
        assert_eq!(Mode::from_var(Some(OsStr::new("1"))), Mode::Enforce);
        assert_eq!(Mode::from_var(Some(OsStr::new("true"))), Mode::Enforce);
    }

    #[test]
    fn eligibility_accepts_and_rejects_expected_invocations() {
        for ok in [
            &["build"][..],
            &["b"],
            &["check"],
            &["c"],
            &["+nightly", "build", "--release"],
            &["build", "-p", "foo-v", "--all-targets"],
            &["build", "-q", "--color=never"],
            &["build", "--profile", "custom", "--offline"],
            &["-q", "check", "--workspace"],
            &["build", "-qr"],
        ] {
            assert!(parse_raw_eligibility(&s(ok)).is_some(), "expected eligible: {ok:?}");
        }
        assert!(parse_raw_eligibility(&s(&["build", "-qr"])).unwrap().quiet);
        assert!(parse_raw_eligibility(&s(&["build", "-qr"])).unwrap().release);

        for bad in [
            &[][..],
            &["test"],
            &["run"],
            &["bench"],
            &["doc"],
            &["clippy"],
            &["build", "--message-format=json"],
            &["build", "--message-format", "short"],
            &["build", "-v"],
            &["build", "-vv"],
            &["build", "--verbose"],
            &["build", "-qv"],
            &["build", "--timings"],
            &["build", "--timings=html"],
            &["build", "--unit-graph"],
            &["build", "--build-plan"],
            &["build", "--artifact-dir", "out"],
            &["build", "--out-dir=out"],
            &["build", "-Z", "unstable-options"],
            &["build", "-Zthreads=4"],
            &["build", "--future-incompat-report"],
            &["build", "--help"],
            &["build", "-h"],
            &["build", "-V"],
            &["build", "--version"],
            &["build", "--explain-misses"],
            &["+", "build"],
            &["build", "--", "extra"],
        ] {
            assert!(parse_raw_eligibility(&s(bad)).is_none(), "expected ineligible: {bad:?}");
        }
    }

    #[test]
    fn env_digest_ignores_denylist_and_tracks_everything_else() {
        let base = compute_env_digest(
            [("A", "1"), ("B", "2")]
                .into_iter()
                .map(|(k, v)| (OsString::from(k), OsString::from(v))),
        );
        let with_noise = compute_env_digest(
            [
                ("A", "1"),
                ("B", "2"),
                ("SHLVL", "4"),
                ("OLDPWD", "/tmp"),
                ("FORGE_FAST_NOOP", "1"),
                ("FORGE_TRACE", "front"),
                ("TERM_SESSION_ID", "xyz"),
            ]
            .into_iter()
            .map(|(k, v)| (OsString::from(k), OsString::from(v))),
        );
        assert_eq!(base, with_noise);

        let with_custom = compute_env_digest(
            [("A", "1"), ("B", "2"), ("CUSTOM_VAR", "hello")]
                .into_iter()
                .map(|(k, v)| (OsString::from(k), OsString::from(v))),
        );
        assert_ne!(base, with_custom);

        // `FORGE_TURBO` must stay tracked in the noop seal env digest so toggling
        // turbo mode never reuses a seal from a different effective configuration.
        let with_turbo = compute_env_digest(
            [("A", "1"), ("B", "2"), ("FORGE_TURBO", "true")]
                .into_iter()
                .map(|(k, v)| (OsString::from(k), OsString::from(v))),
        );
        assert_ne!(base, with_turbo);
    }

    #[test]
    fn mode_from_vars_honors_turbo_and_explicit_overrides() {
        let os = |s: &'static str| Some(OsStr::new(s));
        // Default off when both unset or false.
        assert_eq!(Mode::from_vars(None, None), Mode::Off);
        assert_eq!(Mode::from_vars(None, os("0")), Mode::Off);
        assert_eq!(Mode::from_vars(None, os("false")), Mode::Off);
        assert_eq!(Mode::from_vars(None, os("off")), Mode::Off);
        assert_eq!(Mode::from_vars(None, os("no")), Mode::Off);
        assert_eq!(Mode::from_vars(None, os("")), Mode::Off);

        // FORGE_TURBO enables Enforce when FORGE_FAST_NOOP is unset or empty.
        for val in ["1", "true", "TRUE", " yes ", "ON"] {
            assert_eq!(Mode::from_vars(None, os(val)), Mode::Enforce, "turbo={val}");
            assert_eq!(Mode::from_vars(os(""), os(val)), Mode::Enforce, "empty fast_noop + turbo={val}");
        }

        // Explicit FORGE_FAST_NOOP always wins over FORGE_TURBO.
        assert_eq!(Mode::from_vars(os("0"), os("true")), Mode::Off);
        assert_eq!(Mode::from_vars(os("false"), os("1")), Mode::Off);
        assert_eq!(Mode::from_vars(os("off"), os("true")), Mode::Off);
        assert_eq!(Mode::from_vars(os("shadow"), os("true")), Mode::Shadow);
        assert_eq!(Mode::from_vars(os("1"), os("0")), Mode::Enforce);
    }

    #[test]
    fn seal_binary_roundtrip_and_corruption_detection() {
        let id = FileIdentity {
            dev: 7,
            ino: 42,
            len: 100,
            mtime: 1_700_000_000,
            mtime_nsec: 123,
            ctime: 1_700_000_000,
            ctime_nsec: 456,
        };
        let seal = NoopSeal {
            pending: false,
            term_quiet: false,
            term_color: ColorChoice::Auto,
            created_unix_secs: 1_700_000_100,
            key: [0x11; 32],
            env_digest: [0x22; 32],
            forge_exe_id: id,
            cwd: PathBuf::from("/workspace"),
            seal_path: PathBuf::from("/workspace/target/debug/.forge-noop/abc.seal"),
            profile_name: "dev".into(),
            profile_desc: "unoptimized + debuginfo".into(),
            raw_argv: s(&["build"]),
            lock_paths: vec![PathBuf::from("/workspace/target/debug/.cargo-lock")],
            replay_notes: vec!["forge: note".into()],
            extra_env_checks: vec![("SHLVL".into(), Some(b"2".to_vec())), ("PS1".into(), None)],
            entries: vec![
                WatchedEntry { path: PathBuf::from("/workspace/Cargo.toml"), expect: EntryExpect::Present(id) },
                WatchedEntry { path: PathBuf::from("/workspace/src"), expect: EntryExpect::PresentDir(id) },
                WatchedEntry { path: PathBuf::from("/workspace/rust-toolchain.toml"), expect: EntryExpect::Absent },
            ],
        };
        let mut bytes = seal.encode().unwrap();
        assert_eq!(NoopSeal::decode(&bytes), Some(seal.clone()));
        // Flip one bit -> checksum must reject!
        bytes[20] ^= 1;
        assert_eq!(NoopSeal::decode(&bytes), None);
    }

    #[test]
    fn parse_cargo_dep_info_handles_v1_checksum_extended_and_classic() {
        // Real Cargo 1.100 dep-bin-probe payload with 3 files + 2 env vars.
        let data = b"\x01\x00\x00\x00\xff\x01\x03\x00\x00\x00\x00\x0b\x00\x00\x00src/main.rs\x00\x02\x0a\x00\x00\x00Cargo.toml\x00\x01\x2e\x00\x00\x00debug/build/probe/192fe062d52bdd28/out/gen.txt\x00\x02\x00\x00\x00\x07\x00\x00\x00SET_VAR\x01\x03\x00\x00\x00abc\x09\x00\x00\x00UNSET_VAR\x00";
        let parsed = parse_cargo_dep_info(data, Path::new("/ws/pkg"), Path::new("/ws/target"), Some(Path::new("/ws"))).unwrap();
        assert_eq!(
            parsed.files,
            vec![
                PathBuf::from("/ws/pkg/src/main.rs"),
                PathBuf::from("/ws/Cargo.toml"),
                PathBuf::from("/ws/target/debug/build/probe/192fe062d52bdd28/out/gen.txt"),
            ]
        );
        assert_eq!(parsed.env_vars, vec!["SET_VAR", "UNSET_VAR"]);

        // Trailing garbage fails closed.
        let mut bad = data.to_vec();
        bad.push(0);
        assert!(parse_cargo_dep_info(&bad, Path::new("/ws/pkg"), Path::new("/ws/target"), Some(Path::new("/ws"))).is_none());
    }

    #[test]
    fn output_cache_distinguishes_silent_unused_extern_from_warnings() {
        let dir = store::test_dir("noop-output-cache");
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();

        let empty = dir.join("empty");
        fs::write(&empty, "").unwrap();
        assert_eq!(output_cache_has_diagnostics(&empty), Some(false));

        let silent = dir.join("silent");
        fs::write(
            &silent,
            "{\"$message_type\":\"unused_extern\",\"lint_level\":\"force-warn\",\"unused_extern_names\":[]}\n",
        )
        .unwrap();
        assert_eq!(output_cache_has_diagnostics(&silent), Some(false));

        let warn = dir.join("warn");
        fs::write(
            &warn,
            "{\"$message_type\":\"unused_extern\",\"lint_level\":\"force-warn\",\"unused_extern_names\":[]}\n\
             {\"$message_type\":\"diagnostic\",\"message\":\"unused variable\",\"level\":\"warning\"}\n",
        )
        .unwrap();
        assert_eq!(output_cache_has_diagnostics(&warn), Some(true));

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn shadow_log_and_doctor_status() {
        let dir = store::test_dir("noop-shadow-log");
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();

        assert_eq!(format_doctor_shadow_status(&dir), None);
        log_shadow_disagreement(&dir, Path::new("/ws/app"), &s(&["build"]), "artifact not fresh: app");
        let status = format_doctor_shadow_status(&dir).unwrap();
        assert!(status.contains("1 shadow disagreement in"), "{status}");
        assert!(status.contains("FALSE_FRESH") && status.contains("artifact not fresh: app"), "{status}");

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn profile_description_matches_cargo_defaults_and_overrides() {
        let doc = toml_edit::Document::parse(
            "[profile.custom]\ninherits = \"dev\"\nopt-level = 1\n\
             [profile.nodebug]\ninherits = \"dev\"\ndebug = false\n"
                .to_string(),
        )
        .unwrap();
        assert_eq!(resolve_profile_description(Some(&doc), "dev", &[]), "unoptimized + debuginfo");
        assert_eq!(resolve_profile_description(Some(&doc), "release", &[]), "optimized");
        assert_eq!(resolve_profile_description(Some(&doc), "custom", &[]), "optimized + debuginfo");
        assert_eq!(resolve_profile_description(Some(&doc), "nodebug", &[]), "unoptimized");
    }

    #[test]
    fn identity_capable_fs_allows_temp_dir() {
        assert!(is_identity_capable_fs(&std::env::temp_dir()));
    }

    #[test]
    fn parallel_verify_entries_matches_and_detects_single_mutation() {
        let dir = store::test_dir("noop-par-verify");
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();

        let count = PARALLEL_THRESHOLD + 64;
        let mut entries = Vec::with_capacity(count);
        for i in 0..count {
            let p = dir.join(format!("f-{i:04}.txt"));
            fs::write(&p, format!("payload-{i}")).unwrap();
            let id = FileIdentity::from_path(&p).unwrap();
            entries.push(WatchedEntry { path: p, expect: EntryExpect::Present(id) });
        }
        // Wait so all files are settled.
        if !cfg!(target_os = "macos") {
            std::thread::sleep(Duration::from_millis(40));
        } else {
            std::thread::sleep(Duration::from_millis(5));
        }
        assert!(verify_entries(&entries, SystemTime::now()));

        // Mutate one entry near the end -> parallel verifier must return false.
        let target = &entries[count - 7].path;
        fs::write(target, "changed").unwrap();
        assert!(!verify_entries(&entries, SystemTime::now()));

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn lru_eviction_keeps_at_most_eight_seals() {
        let dir = store::test_dir("noop-lru");
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();

        for i in 0..12 {
            let p = dir.join(format!("seal-{i:02}.seal"));
            fs::write(&p, b"data").unwrap();
            std::thread::sleep(Duration::from_millis(5));
        }
        evict_seal_lru(&dir);
        let remaining = fs::read_dir(&dir)
            .unwrap()
            .flatten()
            .filter(|e| e.path().extension().and_then(OsStr::to_str) == Some("seal"))
            .count();
        assert_eq!(remaining, SEAL_LRU_LIMIT);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn build_script_warning_detection() {
        let dir = store::test_dir("noop-bs-warn");
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();

        let out = dir.join("stdout");
        let err = dir.join("stderr");
        fs::write(&out, "cargo::rerun-if-changed=build.rs\n").unwrap();
        fs::write(&err, "").unwrap();
        assert_eq!(build_script_has_warnings(&out, &err), Some(false));

        fs::write(&out, "cargo::warning=watch out\n").unwrap();
        assert_eq!(build_script_has_warnings(&out, &err), Some(true));

        fs::write(&out, "cargo:warning=legacy warning\n").unwrap();
        assert_eq!(build_script_has_warnings(&out, &err), Some(true));

        fs::write(&out, "cargo::rerun-if-changed=build.rs\n").unwrap();
        fs::write(&err, "some stderr").unwrap();
        assert_eq!(build_script_has_warnings(&out, &err), Some(true));

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn cargo_config_dedup_diamond_include_and_genuine_cycle() {
        let dir = store::test_dir("noop-cfg-f1");
        let _ = fs::remove_dir_all(&dir);
        let cargo_home = dir.join(".cargo");
        let proj = dir.join("work").join("app");
        fs::create_dir_all(&cargo_home).unwrap();
        fs::create_dir_all(&proj).unwrap();

        // 1. CARGO_HOME is an ancestor `.cargo/` dir of `proj` (same as $HOME/.cargo).
        fs::write(cargo_home.join("config.toml"), "[build]\njobs = 2\n").unwrap();
        if !cfg!(target_os = "macos") {
            std::thread::sleep(Duration::from_millis(40));
        } else {
            std::thread::sleep(Duration::from_millis(5));
        }
        let mut b = SealBuilder::new(SystemTime::now());
        let mut patches = Vec::new();
        let term = record_cargo_configs(&mut b, &proj, &proj, &cargo_home, &[], &mut patches);
        assert!(term.is_some(), "ancestor CARGO_HOME must not fail as cycle: {:?}", b.failed);

        // 2. Diamond include: config.toml -> [a.toml, b.toml], and b.toml -> a.toml.
        fs::write(cargo_home.join("a.toml"), "[term]\nquiet = true\n").unwrap();
        fs::write(cargo_home.join("b.toml"), "include = [\"a.toml\"]\n").unwrap();
        fs::write(cargo_home.join("config.toml"), "include = [\"a.toml\", \"b.toml\"]\n").unwrap();
        if !cfg!(target_os = "macos") {
            std::thread::sleep(Duration::from_millis(40));
        } else {
            std::thread::sleep(Duration::from_millis(5));
        }
        let mut b = SealBuilder::new(SystemTime::now());
        let mut patches = Vec::new();
        let term = record_cargo_configs(&mut b, &proj, &proj, &cargo_home, &[], &mut patches);
        assert!(term.is_some(), "diamond include must succeed: {:?}", b.failed);
        assert!(term.unwrap().quiet);

        // 3. Genuine include cycle: a.toml -> b.toml -> a.toml must fail closed!
        fs::write(cargo_home.join("a.toml"), "include = [\"b.toml\"]\n").unwrap();
        if !cfg!(target_os = "macos") {
            std::thread::sleep(Duration::from_millis(40));
        } else {
            std::thread::sleep(Duration::from_millis(5));
        }
        let mut b = SealBuilder::new(SystemTime::now());
        let mut patches = Vec::new();
        let term = record_cargo_configs(&mut b, &proj, &proj, &cargo_home, &[], &mut patches);
        assert!(term.is_none(), "genuine include cycle must fail closed");

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn dep_info_missing_source_fails_closed() {
        let dir = store::test_dir("noop-dep-b3");
        let _ = fs::remove_dir_all(&dir);
        let fp_dir = dir.join("target/debug/build/demo/0123456789abcdef/fingerprint");
        fs::create_dir_all(&fp_dir).unwrap();
        let stem = "bin-demo";
        fs::write(fp_dir.join(stem), "12345").unwrap();
        let dep_rel = "debug/build/demo/0123456789abcdef/fingerprint/dep-bin-demo";
        fs::write(
            fp_dir.join(format!("{stem}.json")),
            format!("{{\"local\":[{{\"CheckDepInfo\":{{\"dep_info\":\"{dep_rel}\",\"fingerprint\":\"mtime\"}}}}]}}"),
        )
        .unwrap();
        // Dep-info referencing a non-existent `src/missing.rs` (PackageRootRelative = 0).
        let mut dep_bytes = Vec::new();
        dep_bytes.extend_from_slice(&1u32.to_le_bytes()); // version 1
        dep_bytes.extend_from_slice(&1u32.to_le_bytes()); // 1 file
        dep_bytes.push(0u8); // PackageRootRelative
        let rel = b"src/missing.rs";
        dep_bytes.extend_from_slice(&(rel.len() as u32).to_le_bytes());
        dep_bytes.extend_from_slice(rel);
        dep_bytes.extend_from_slice(&0u32.to_le_bytes()); // 0 env vars
        fs::write(fp_dir.join(format!("dep-{stem}")), dep_bytes).unwrap();

        if !cfg!(target_os = "macos") {
            std::thread::sleep(Duration::from_millis(40));
        } else {
            std::thread::sleep(Duration::from_millis(5));
        }
        let unit = IndexedFpUnit {
            unit_hash: "0123456789abcdef".into(),
            stem: stem.into(),
            fp_dir,
            out_dir: None,
            profile_dir: dir.join("target/debug"),
            fine_grained: true,
        };
        let now = SystemTime::now();
        let mut b = SealBuilder::new(now);
        let mut budget = MAX_BUILD_SCRIPT_ENTRIES;
        let res = record_fingerprint_unit(
            &mut b,
            &unit,
            true,
            Some(&dir),
            &dir.join("target"),
            Some(&dir),
            &mut budget,
        );
        assert!(res.is_none(), "missing dep-info source MUST fail closed");
        assert!(b.failed.is_some());
        assert!(!b.entries.contains_key(&dir.join("src/missing.rs")));

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn cargo_stderr_clean_noop_accepts_finished_and_rejects_warnings() {
        assert!(cargo_stderr_is_clean_noop(b"").is_ok());
        assert!(cargo_stderr_is_clean_noop(
            b"    Finished `dev` profile [unoptimized + debuginfo] target(s) in 0.01s\n"
        ).is_ok());
        assert!(cargo_stderr_is_clean_noop(
            b"\x1b[1m\x1b[92m    Finished\x1b[0m `dev` profile [unoptimized + debuginfo] target(s) in 0.01s\n"
        ).is_ok());
        assert!(cargo_stderr_is_clean_noop(
            b"warning: unused manifest key: bogus\n    Finished `dev` profile [unoptimized + debuginfo] target(s) in 0.01s\n"
        ).is_err());
        assert!(cargo_stderr_is_clean_noop(
            b"\x1b[1m\x1b[93mwarning\x1b[0m: `.cargo/config` is deprecated\n    Finished `dev` profile [unoptimized + debuginfo] target(s) in 0.01s\n"
        ).is_err());
        assert!(cargo_stderr_is_clean_noop(&[0xff, 0xfe]).is_err());
    }

    #[test]
    fn read_capped_and_reader_overflow_and_non_utf8_stdout() {
        let dir = store::test_dir("noop-nits");
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();

        let p = dir.join("big.bin");
        fs::write(&p, vec![0x42u8; 128]).unwrap();
        assert!(read_capped(&p, 128).is_ok());
        assert!(read_capped(&p, 64).is_err());

        // Overflow length in Reader::take_bytes must return None, never panic.
        let mut raw = Vec::new();
        raw.extend_from_slice(&u32::MAX.to_le_bytes());
        raw.extend_from_slice(&[1, 2, 3, 4]);
        let mut r = Reader::new(&raw);
        assert!(r.take_bytes().is_none());

        // Non-UTF-8 bytes in CargoJsonCapture::read_stream must not error.
        let stream: &[u8] = b"\xff\xfe\n{\"reason\":\"build-finished\",\"success\":true}\n";
        let mut cap = CargoJsonCapture::default();
        assert!(cap.read_stream(stream).is_ok());
        assert_eq!(cap.build_finished_success, Some(true));

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn collect_all_path_dep_manifests_covers_all_sections() {
        let doc = toml_edit::Document::parse(
            r#"
[dependencies]
a = { path = "crates/a" }
[dev-dependencies]
b = { path = "crates/b" }
[dev_dependencies]
b2 = { path = "crates/b2" }
[build-dependencies]
c = { path = "crates/c" }
[build_dependencies]
c2 = { path = "crates/c2" }
[target.'cfg(unix)'.dev-dependencies]
d = { path = "crates/d" }
[target.'cfg(unix)'.build_dependencies]
d2 = { path = "crates/d2" }
[workspace.dependencies]
e = { path = "crates/e" }
[patch.crates-io]
f = { path = "crates/f" }
[replace]
"g:0.1.0" = { path = "crates/g" }
"#
            .to_string(),
        )
        .unwrap();
        let mut out = Vec::new();
        collect_all_path_dep_manifests(&doc, Path::new("/ws"), &mut out);
        for name in ["a", "b", "b2", "c", "c2", "d", "d2", "e", "f", "g"] {
            let expected = PathBuf::from(format!("/ws/crates/{name}/Cargo.toml"));
            assert!(out.contains(&expected), "missing {expected:?} in {out:?}");
        }
    }

    #[test]
    fn classic_backing_path_hashed_unhashed_and_fail_closed() {
        let dir = store::test_dir("noop-classic-b4");
        let _ = fs::remove_dir_all(&dir);
        let profile_dir = dir.join("target/debug");
        let deps_dir = profile_dir.join("deps");
        let fp_dir = profile_dir.join(".fingerprint/demo-0123456789abcdef");
        fs::create_dir_all(&deps_dir).unwrap();
        fs::create_dir_all(&fp_dir).unwrap();

        let unit = IndexedFpUnit {
            unit_hash: "0123456789abcdef".into(),
            stem: "lib-foo".into(),
            fp_dir,
            out_dir: None,
            profile_dir: profile_dir.clone(),
            fine_grained: false,
        };
        let uplift_dirs = UpliftDirs::new(std::slice::from_ref(&profile_dir));

        // 1. Hashed backing file (`deps/demo-0123456789abcdef` + `.d`).
        let hashed_bin = deps_dir.join("demo-0123456789abcdef");
        let hashed_d = deps_dir.join("demo-0123456789abcdef.d");
        let uplifted_bin = profile_dir.join("demo");
        fs::write(&hashed_bin, b"bin").unwrap();
        fs::write(&hashed_d, b"dep").unwrap();
        fs::write(&uplifted_bin, b"bin").unwrap();
        assert_eq!(
            candidate_backing_path(&unit, OsStr::new("demo"), false),
            Some(hashed_bin.clone())
        );

        // 2. Unhashed backing file (`deps/libfoo.dylib` and `deps/my_bin.exe`).
        let unhashed_dylib = deps_dir.join("libfoo.dylib");
        let uplifted_dylib = profile_dir.join("libfoo.dylib");
        fs::write(&unhashed_dylib, b"dylib").unwrap();
        fs::write(&uplifted_dylib, b"dylib").unwrap();
        assert_eq!(
            candidate_backing_path(&unit, OsStr::new("libfoo.dylib"), false),
            Some(unhashed_dylib.clone())
        );

        let unhashed_exe = deps_dir.join("my_bin.exe");
        fs::write(&unhashed_exe, b"exe").unwrap();
        assert_eq!(
            candidate_backing_path(&unit, OsStr::new("my-bin.exe"), false),
            Some(unhashed_exe.clone())
        );

        if !cfg!(target_os = "macos") {
            std::thread::sleep(Duration::from_millis(40));
        } else {
            std::thread::sleep(Duration::from_millis(5));
        }

        // `record_classic_unit_backing` succeeds for unhashed `libfoo.dylib` and records it.
        let art_ok = CapturedArtifact {
            fresh: true,
            package_id: "path+file:///ws#foo@0.1.0".into(),
            manifest_path: dir.join("Cargo.toml"),
            target_kinds: vec!["dylib".into()],
            target_name: "foo".into(),
            profile_test: false,
            filenames: vec![uplifted_dylib.clone()],
            executable: None,
        };
        let mut b = SealBuilder::new(SystemTime::now());
        record_classic_unit_backing(&mut b, &unit, &art_ok, &uplift_dirs);
        assert!(b.failed.is_none(), "expected unhashed backing to succeed: {:?}", b.failed);
        assert!(
            b.entries.contains_key(&unhashed_dylib),
            "expected unhashed backing {:?} to be recorded",
            unhashed_dylib
        );

        // 3. Deleting the backing file MUST cause `record_classic_unit_backing` to fail closed!
        fs::remove_file(&unhashed_dylib).unwrap();
        let mut b_missing = SealBuilder::new(SystemTime::now());
        record_classic_unit_backing(&mut b_missing, &unit, &art_ok, &uplift_dirs);
        assert!(
            b_missing.failed.is_some(),
            "missing classic backing file MUST fail closed"
        );

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn classify_package_rejects_vendored_outside_cargo_home() {
        let dir = store::test_dir("noop-vendor-classify");
        let _ = fs::remove_dir_all(&dir);
        let cargo_home = dir.join("cargo_home");
        let reg_manifest = cargo_home.join("registry/src/index/serde-1.0.0/Cargo.toml");
        let vendor_manifest = dir.join("proj/vendor/serde/Cargo.toml");
        let path_manifest = dir.join("proj/Cargo.toml");
        fs::create_dir_all(reg_manifest.parent().unwrap()).unwrap();
        fs::create_dir_all(vendor_manifest.parent().unwrap()).unwrap();
        fs::create_dir_all(path_manifest.parent().unwrap()).unwrap();
        fs::write(&reg_manifest, "").unwrap();
        fs::write(&vendor_manifest, "").unwrap();
        fs::write(&path_manifest, "").unwrap();

        assert_eq!(
            classify_package("path+file:///proj#demo@0.1.0", &path_manifest, &cargo_home),
            Ok(true)
        );
        assert_eq!(
            classify_package("registry+https://github.com/rust-lang/crates.io-index#serde@1.0.0", &reg_manifest, &cargo_home),
            Ok(false)
        );
        assert!(
            classify_package("registry+https://github.com/rust-lang/crates.io-index#serde@1.0.0", &vendor_manifest, &cargo_home).is_err(),
            "vendored registry package outside CARGO_HOME must refuse to seal"
        );

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn walk_tree_capped_skips_root_target_only_not_nested_target() {
        let dir = store::test_dir("noop-nested-target");
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(dir.join("target")).unwrap();
        fs::create_dir_all(dir.join("src/target")).unwrap();
        let root_target_file = dir.join("target/ignored.txt");
        let nested_target_file = dir.join("src/target/data.txt");
        fs::write(&root_target_file, "ignore").unwrap();
        fs::write(&nested_target_file, "track").unwrap();

        if !cfg!(target_os = "macos") {
            std::thread::sleep(Duration::from_millis(40));
        } else {
            std::thread::sleep(Duration::from_millis(5));
        }
        let mut b = SealBuilder::new(SystemTime::now());
        let mut budget = MAX_BUILD_SCRIPT_ENTRIES;
        assert!(walk_tree_capped(&mut b, &dir, true, &mut budget).is_some());
        assert!(b.failed.is_none(), "{:?}", b.failed);
        assert!(!b.entries.contains_key(&root_target_file), "root target/ must be skipped");
        assert!(b.entries.contains_key(&nested_target_file), "nested src/target/data.txt MUST be tracked");

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn record_cargo_configs_prefers_existing_file_with_equals_in_name() {
        let dir = store::test_dir("noop-cfg-equals");
        let _ = fs::remove_dir_all(&dir);
        let cargo_home = dir.join("cargo_home");
        let proj = dir.join("proj");
        fs::create_dir_all(&cargo_home).unwrap();
        fs::create_dir_all(&proj).unwrap();
        let cfg_file = proj.join("cfg=1.toml");
        fs::write(&cfg_file, "[term]\nquiet = true\n").unwrap();

        if !cfg!(target_os = "macos") {
            std::thread::sleep(Duration::from_millis(40));
        } else {
            std::thread::sleep(Duration::from_millis(5));
        }
        let mut b = SealBuilder::new(SystemTime::now());
        let mut patches = Vec::new();
        let overrides = vec!["cfg=1.toml".to_string()];
        let term = record_cargo_configs(&mut b, &proj, &proj, &cargo_home, &overrides, &mut patches).unwrap();
        assert!(term.quiet, "existing --config file containing '=' must be loaded as a file");
        assert!(b.entries.contains_key(&cfg_file));

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn tee_stderr_retries_on_interrupted() {
        struct EintrReader<'a> {
            data: &'a [u8],
            pos: usize,
            interrupts_left: usize,
        }
        impl io::Read for EintrReader<'_> {
            fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
                if self.interrupts_left > 0 {
                    self.interrupts_left -= 1;
                    return Err(io::Error::new(io::ErrorKind::Interrupted, "simulated EINTR"));
                }
                if self.pos >= self.data.len() {
                    return Ok(0);
                }
                let n = (self.data.len() - self.pos).min(buf.len());
                buf[..n].copy_from_slice(&self.data[self.pos..self.pos + n]);
                self.pos += n;
                Ok(n)
            }
        }
        let mut r = EintrReader { data: b"    Finished `dev` profile [unoptimized + debuginfo] target(s) in 0.01s\n", pos: 0, interrupts_left: 2 };
        let mut cap = Vec::new();
        let mut trunc = false;
        assert!(tee_stderr(&mut r, &mut cap, &mut trunc).is_ok());
        assert!(!trunc);
        assert!(cargo_stderr_is_clean_noop(&cap).is_ok());
    }

    #[cfg(unix)]
    #[test]
    fn external_linker_shim_in_seal_invalidates_on_upgrade_or_removal() {
        let dir = store::test_dir("noop-seal-linker-shim");
        let bin = dir.join("wild");
        let shim_dir = dir.join("shim");
        fs::create_dir_all(&shim_dir).unwrap();
        fs::write(&bin, b"wild-v1").unwrap();
        std::os::unix::fs::symlink(&bin, shim_dir.join("ld")).unwrap();

        let run_started = SystemTime::now() + Duration::from_secs(3);
        let mut b = SealBuilder::new(run_started);
        let encoded = format!("wild\t{}\tWild 0.4.0", shim_dir.display());
        record_external_linker_shim(&mut b, Some(&encoded));
        assert!(b.failed.is_none(), "{:?}", b.failed);
        let entries: Vec<WatchedEntry> = b
            .entries
            .into_iter()
            .map(|(path, expect)| WatchedEntry { path, expect })
            .collect();
        assert_eq!(entries.len(), 1);
        assert_eq!(entries[0].path, shim_dir.join("ld"));
        assert!(verify_entries(&entries, run_started));

        // Upgrading the target binary behind `<shim_dir>/ld` invalidates the seal.
        fs::write(&bin, b"wild-v2-upgraded").unwrap();
        assert!(!verify_entries(&entries, SystemTime::now() + Duration::from_secs(6)));

        // Removing the target binary also invalidates the seal.
        fs::remove_file(&bin).unwrap();
        assert!(!verify_entries(&entries, SystemTime::now() + Duration::from_secs(6)));

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn forge_dev_dylib_is_tracked_in_noop_seal_env() {
        assert!(!ENV_DENYLIST.contains(&crate::dev_dylib::ENV_FLAG));
    }

    /// Cargo must run again to link the build scripts and proc-macros anew.
    #[test]
    fn forge_host_linker_is_tracked_in_noop_seal_env() {
        let digest = |vars: &[(&str, &str)]| compute_env_digest(vars.iter().map(|(k, v)| (OsString::from(k), OsString::from(v))));
        assert_ne!(digest(&[]), digest(&[(crate::wrapper::HOST_LINKER_ENV, "keep")]));
    }
}
