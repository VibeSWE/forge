//! `forge self-update`: replace the installed `forge` and backend with a
//! release from GitHub, and `forge --forge-version`.
//!
//! ```text
//! forge self-update                    # latest stable release
//! forge self-update --version v0.1.0   # that release
//! forge self-update --nightly          # latest nightly pre-release
//! forge self-update --check            # what is installed and what is available
//! ```
//!
//! The release archives are the ones `install.sh` downloads:
//! `forge-<tag>-<target>.tar.gz`, with `bin/forge` (`bin/forge.exe` on
//! Windows), `backend/<plugin>` and
//! `manifest.json`, listed in the release's `SHA256SUMS.txt`. Downloads go
//! through `curl`, archives are unpacked by `tar`, and every archive is
//! checked against its SHA-256 before anything is replaced.
//!
//! `forge setup` uses the same code to download the backend of the release a
//! standalone `forge` was built from ([`download_backend`]); it also checks
//! the release's signature of `SHA256SUMS.txt` (see `sshsig.rs`).

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

use crate::file_lock::LockedFile;
use crate::front::PLUGIN;
use crate::install::Json;
use crate::{private_tmp, sha256, sshsig, store};

/// The repository releases come from (`FORGE_REPO` overrides it).
pub const DEFAULT_REPO: &str = "0xtlt/forge";
/// The nightly channel name and legacy pre-release tag.
pub const NIGHTLY: &str = "nightly";
/// The primary stable rustc toolchain Forge ships a prebuilt backend for.
pub const STABLE_TOOLCHAIN: &str = STABLE_TOOLCHAINS[0];
/// All stable rustc toolchains Forge ships prebuilt backends for (primary first).
pub const STABLE_TOOLCHAINS: &[&str] = &["1.101.0", "1.100.1", "1.99.1"];
/// The hosts a release archive is built for.
pub const RELEASE_TARGETS: &[&str] =
    &["aarch64-apple-darwin", "x86_64-unknown-linux-gnu", "aarch64-unknown-linux-gnu", "x86_64-pc-windows-msvc"];
const SUMS: &str = "SHA256SUMS.txt";
/// The prefix of the directory an update keeps the replaced files in.
const BACKUP_TAG: &str = "update-backup";
/// The prefix of the directory a failed rollback leaves the files it could
/// not put back in, for the user: old backups are removed, these are not.
const RECOVERY_TAG: &str = "update-recovery";
/// The file in the Forge home whose lock serializes updates.
const LOCK_FILE: &str = ".self-update.lock";
/// The keys stable releases are signed with, and how (SECURITY.md).
const ALLOWED_SIGNERS: &str = include_str!("../../../keys/allowed_signers");
const SIGNER_IDENTITY: &str = "releases@forge.prismsdk.dev";
const SIGNATURE_NAMESPACE: &str = "file";

/// The default installed CLI binary name.
pub(crate) const DEFAULT_BIN_NAME: &str = "forge";
/// The alias installed alongside `forge` on default installs.
pub(crate) const ALIAS_BIN_NAME: &str = "rforge";
/// Optional file in `$FORGE_HOME` recording a custom binary name from `--bin-name`.
pub(crate) const BIN_NAME_FILE: &str = "bin-name";

/// The `forge` binary, relative to a release archive.
fn forge_bin() -> PathBuf {
    Path::new("bin").join(format!("{DEFAULT_BIN_NAME}{}", std::env::consts::EXE_SUFFIX))
}

/// Strips a trailing `.exe` (case-insensitive) for cross-platform reserved-name checks.
fn strip_exe_suffix(name: &str) -> &str {
    if name.len() > 4 && name[name.len() - 4..].eq_ignore_ascii_case(".exe") {
        &name[..name.len() - 4]
    } else {
        name
    }
}

/// Strips a trailing `.exe` on Windows (case-insensitive); unchanged on Unix.
pub(crate) fn bin_name_stem(name: &str) -> &str {
    if cfg!(windows) { strip_exe_suffix(name) } else { name }
}

/// Reserved compiler drivers, Rust toolchain binaries, and Windows device names
/// that must not be used as a custom `--bin-name`.
fn is_reserved_bin_name(name: &str) -> bool {
    let stem = strip_exe_suffix(name).to_ascii_lowercase();
    matches!(
        stem.as_str(),
        "cc" | "c++"
            | "gcc"
            | "g++"
            | "clang"
            | "clang++"
            | "ld"
            | "lld"
            | "cargo"
            | "rustc"
            | "rustup"
            | "con"
            | "prn"
            | "aux"
            | "nul"
            | "com1"
            | "com2"
            | "com3"
            | "com4"
            | "com5"
            | "com6"
            | "com7"
            | "com8"
            | "com9"
            | "lpt1"
            | "lpt2"
            | "lpt3"
            | "lpt4"
            | "lpt5"
            | "lpt6"
            | "lpt7"
            | "lpt8"
            | "lpt9"
    )
}

/// Whether `name` is a safe, non-reserved single binary name:
/// `^[A-Za-z0-9][A-Za-z0-9._-]*$` (including after stripping `.exe` on Windows),
/// and not a reserved compiler/toolchain or Windows device name.
pub(crate) fn valid_bin_name(name: &str) -> bool {
    let ok = |s: &str| {
        let bytes = s.as_bytes();
        !bytes.is_empty()
            && bytes[0].is_ascii_alphanumeric()
            && bytes[1..].iter().all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'-'))
    };
    ok(name) && ok(bin_name_stem(name)) && !is_reserved_bin_name(name)
}

/// Executable file name inside `$FORGE_HOME/bin` for logical `name`.
pub(crate) fn bin_file_name(name: &str) -> String {
    let stem = bin_name_stem(name);
    format!("{stem}{}", std::env::consts::EXE_SUFFIX)
}

fn normalize_bin_stem(raw: &str) -> Option<String> {
    if !valid_bin_name(raw) {
        return None;
    }
    let stem = bin_name_stem(raw);
    if stem.eq_ignore_ascii_case(DEFAULT_BIN_NAME) {
        Some(DEFAULT_BIN_NAME.to_string())
    } else {
        Some(stem.to_string())
    }
}

fn file_name_stem(path: &Path) -> Option<String> {
    normalize_bin_stem(path.file_name()?.to_str()?)
}

/// Reads `$FORGE_HOME/bin-name` if it is a small regular file containing a valid name.
pub(crate) fn read_recorded_bin_name(home: &Path) -> Option<String> {
    let path = home.join(BIN_NAME_FILE);
    let md = fs::symlink_metadata(&path).ok()?;
    if !md.file_type().is_file() || md.len() > 256 {
        return None;
    }
    let text = fs::read_to_string(&path).ok()?;
    normalize_bin_stem(text.trim())
}

/// Atomically records a custom binary name in `$FORGE_HOME/bin-name`.
pub(crate) fn write_recorded_bin_name(home: &Path, name: &str) -> std::io::Result<()> {
    let Some(stem) = normalize_bin_stem(name) else {
        return Err(std::io::Error::new(std::io::ErrorKind::InvalidInput, format!("invalid binary name: {name}")));
    };
    let dest = home.join(BIN_NAME_FILE);
    let tmp = store::temp_sibling(&dest);
    let written = store::create_private_file(&tmp)
        .and_then(|mut f| std::io::Write::write_all(&mut f, format!("{stem}\n").as_bytes()));
    if let Err(e) = written.and_then(|()| fs::rename(&tmp, &dest)) {
        let _ = fs::remove_file(&tmp);
        return Err(e);
    }
    Ok(())
}

/// If `bin_dir` has no default `forge` binary and contains exactly one regular
/// non-hidden installed executable with a valid name, returns its stem.
fn single_installed_bin(bin_dir: &Path) -> Option<String> {
    let mut found = None;
    for entry in fs::read_dir(bin_dir).ok()?.flatten() {
        let path = entry.path();
        let Ok(md) = fs::symlink_metadata(&path) else { continue };
        if !md.file_type().is_file() {
            continue;
        }
        let Some(name) = entry.file_name().to_str().map(str::to_owned) else { continue };
        if name.starts_with('.') || name.ends_with(".debug") {
            continue;
        }
        if cfg!(windows) && !name.to_ascii_lowercase().ends_with(".exe") {
            continue;
        }
        let Some(stem) = normalize_bin_stem(&name) else { continue };
        if stem == DEFAULT_BIN_NAME {
            continue;
        }
        if found.is_some() {
            return None;
        }
        found = Some(stem);
    }
    found
}

/// Resolves which logical binary name (e.g. `"forge"`, `"rforge"`, `"forge-rust"`)
/// belongs to `home`, preserving default installs (`forge` + `rforge` alias) and
/// custom `--bin-name` installs alike.
pub(crate) fn installed_bin_name_for(home: &Path, current_exe: Option<&Path>, argv0: Option<&Path>) -> String {
    if let Some(recorded) = read_recorded_bin_name(home) {
        return recorded;
    }

    let bin_dir = home.join("bin");
    let default_bin = bin_dir.join(bin_file_name(DEFAULT_BIN_NAME));
    if fs::symlink_metadata(&default_bin).is_ok() {
        return DEFAULT_BIN_NAME.to_string();
    }

    if let (Ok(bin_canon), Some(exe_canon)) = (bin_dir.canonicalize(), current_exe.and_then(|p| p.canonicalize().ok()))
        && exe_canon.parent() == Some(bin_canon.as_path())
        && let Some(stem) = file_name_stem(&exe_canon)
    {
        return stem;
    }

    if let Some(name) = argv0.and_then(file_name_stem).filter(|n| n != DEFAULT_BIN_NAME) {
        return name;
    }
    if let Some(name) = current_exe.and_then(file_name_stem).filter(|n| n != DEFAULT_BIN_NAME) {
        return name;
    }

    if let Some(single) = single_installed_bin(&bin_dir) {
        return single;
    }

    DEFAULT_BIN_NAME.to_string()
}

pub(crate) fn installed_bin_name(home: &Path) -> String {
    let exe = std::env::current_exe().ok();
    let argv0 = std::env::args_os().next().map(PathBuf::from);
    installed_bin_name_for(home, exe.as_deref(), argv0.as_deref())
}

/// What this binary is: set by the release workflows at build time.
#[derive(Debug, Clone, PartialEq)]
pub struct BuildInfo {
    /// The release tag (`v0.1.0`, `nightly-YYYY-MM-DD`), or `v<crate version>` for a local build.
    pub version: String,
    pub git_sha: Option<String>,
    /// `stable`, `nightly`, `nix`, or `dev` for a local build.
    pub channel: String,
    /// The rustc nightly the backend is built with (`rust-toolchain.toml`).
    pub toolchain: Option<String>,
}

impl BuildInfo {
    pub fn current() -> BuildInfo {
        let nonempty = |v: Option<&str>| v.map(str::trim).filter(|v| !v.is_empty()).map(String::from);
        BuildInfo {
            version: nonempty(option_env!("FORGE_BUILD_TAG")).unwrap_or_else(|| format!("v{}", env!("CARGO_PKG_VERSION"))),
            git_sha: nonempty(option_env!("FORGE_BUILD_SHA")),
            channel: nonempty(option_env!("FORGE_BUILD_CHANNEL")).unwrap_or_else(|| "dev".into()),
            toolchain: toolchain_channel(include_str!("../../../rust-toolchain.toml")),
        }
    }

    /// The first line of [`BuildInfo::describe`]: `forge v0.2.0 (<commit>, stable channel)`.
    pub fn headline(&self) -> String {
        let mut extra = Vec::new();
        if let Some(sha) = &self.git_sha {
            extra.push(sha.chars().take(12).collect::<String>());
        }
        extra.push(format!("{} channel", self.channel));
        format!("forge {} ({})", self.version, extra.join(", "))
    }

    pub fn describe(&self) -> String {
        let mut s = self.headline();
        if let Some(tc) = &self.toolchain {
            s += &format!("\ntoolchain {} (stable), {tc}", STABLE_TOOLCHAINS.join(", "));
        }
        s += &format!("\nhost {}", crate::wrapper::HOST_TARGET);
        s
    }
}

/// The `channel = "..."` of a `rust-toolchain.toml`.
pub fn toolchain_channel(toml: &str) -> Option<String> {
    toml.lines().map(str::trim).filter(|l| !l.starts_with('#')).find_map(|l| {
        let rest = l.strip_prefix("channel")?.trim_start().strip_prefix('=')?.trim();
        let v = rest.strip_prefix('"')?.split('"').next()?;
        (!v.is_empty()).then(|| v.to_string())
    })
}

/// Which release to install.
#[derive(Debug, Clone, PartialEq)]
pub enum Request {
    Latest,
    Nightly,
    Tag(String),
}

impl Request {
    pub(crate) fn resolve(&self, repo: &str) -> Result<String, String> {
        match self {
            Request::Latest => latest_tag(repo),
            Request::Nightly => latest_nightly(repo, &fetch),
            Request::Tag(tag) => Ok(tag.clone()),
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct Options {
    pub request: Request,
    pub check: bool,
    pub force: bool,
}

const USAGE: &str = "usage: forge self-update [--version vX.Y.Z | --nightly] [--check] [--force]\n\
    \x20 (no flag)        the latest stable release\n\
    \x20 --version TAG    that release (`0.1.0` means `v0.1.0`; `nightly` is --nightly)\n\
    \x20 --nightly        the latest nightly pre-release\n\
    \x20 --check          print the installed and available versions, change nothing\n\
    \x20 --force          reinstall even if it is the installed version\n\
    environment: FORGE_HOME (default ~/.forge), FORGE_REPO (default 0xtlt/forge), FORGE_OFFLINE=1 (disable network)";

/// A tag as typed (`0.1.0`, `v0.1.0`, `nightly`) as the request it names.
pub fn normalize_tag(raw: &str) -> Result<Request, String> {
    let raw = raw.trim();
    if raw.is_empty() {
        return Err("empty version".into());
    }
    if raw.eq_ignore_ascii_case(NIGHTLY) {
        return Ok(Request::Nightly);
    }
    if raw.eq_ignore_ascii_case("latest") || raw.eq_ignore_ascii_case("stable") {
        return Ok(Request::Latest);
    }
    if !raw.bytes().all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'-' | b'_' | b'+')) || raw.starts_with(['-', '.']) {
        return Err(format!("not a release tag: {raw}"));
    }
    let tag = if raw.as_bytes()[0].is_ascii_digit() { format!("v{raw}") } else { raw.to_string() };
    Ok(Request::Tag(tag))
}

pub fn parse_args(args: &[String]) -> Result<Options, String> {
    let mut o = Options { request: Request::Latest, check: false, force: false };
    let mut chosen: Option<(&str, Request)> = None;
    let mut choose = |flag: &'static str, r: Request| -> Result<(), String> {
        match &chosen {
            Some((prev, req)) if *req != r => Err(format!("{prev} and {flag} name different releases")),
            _ => {
                chosen = Some((flag, r));
                Ok(())
            }
        }
    };
    let mut it = args.iter();
    while let Some(a) = it.next() {
        match a.as_str() {
            "--check" => o.check = true,
            "--force" | "-f" => o.force = true,
            "--nightly" => choose("--nightly", Request::Nightly)?,
            "--stable" => choose("--stable", Request::Latest)?,
            "--version" | "-V" => {
                let flag = if a == "-V" { "-V" } else { "--version" };
                choose(flag, normalize_tag(it.next().ok_or(format!("{flag} needs a tag"))?)?)?
            }
            _ if a.starts_with("--version=") => choose("--version", normalize_tag(&a["--version=".len()..])?)?,
            "-h" | "--help" => return Err(String::new()),
            _ => return Err(format!("unknown argument: {a}")),
        }
    }
    o.request = chosen.map_or(Request::Latest, |(_, r)| r);
    Ok(o)
}

/// The release archive of `tag` for `target`.
pub fn asset_name(tag: &str, target: &str) -> String {
    format!("forge-{tag}-{target}.tar.gz")
}

pub fn download_url(repo: &str, tag: &str, file: &str) -> String {
    format!("https://github.com/{repo}/releases/download/{tag}/{file}")
}

/// The tag `https://github.com/<repo>/releases/latest` redirects to.
pub fn tag_from_latest_url(url: &str) -> Option<String> {
    let tag = url.trim().split("/releases/tag/").nth(1)?.split(['?', '#', '/']).next()?;
    match normalize_tag(tag).ok()? {
        Request::Tag(t) if nightly_date(&t).is_none() => Some(t),
        _ => None,
    }
}

/// `SHA256SUMS.txt` lines: `<64 hex>  <name>` (or `<hex> *<name>`).
pub fn parse_sums(text: &str) -> Result<Vec<(String, String)>, String> {
    let mut out = Vec::new();
    for (n, line) in text.lines().enumerate() {
        let line = line.trim_end_matches('\r');
        if line.trim().is_empty() {
            continue;
        }
        let bad = || format!("{SUMS}:{}: malformed line: {line}", n + 1);
        let (hash, name) = line.split_once(' ').ok_or_else(bad)?;
        let name = name.trim_start_matches(' ').trim_start_matches('*');
        if hash.len() != 64 || !hash.bytes().all(|b| b.is_ascii_hexdigit()) || name.is_empty() {
            return Err(bad());
        }
        out.push((hash.to_ascii_lowercase(), name.to_string()));
    }
    Ok(out)
}

/// The SHA-256 `SHA256SUMS.txt` lists for `name`.
pub fn expected_sum(text: &str, name: &str) -> Result<String, String> {
    let sums = parse_sums(text)?;
    let mut found = sums.iter().filter(|(_, n)| n == name);
    match (found.next(), found.next()) {
        (Some((h, _)), None) => Ok(h.clone()),
        (Some(_), Some(_)) => Err(format!("{SUMS} lists {name} twice")),
        (None, _) => Err(format!("{SUMS} does not list {name}")),
    }
}

/// `data` hashes to the sum `SHA256SUMS.txt` lists for `name`.
pub fn verify(data: &[u8], sums: &str, name: &str) -> Result<(), String> {
    let expected = expected_sum(sums, name)?;
    if sha256::matches(data, &expected) {
        Ok(())
    } else {
        Err(format!("SHA-256 mismatch for {name}: expected {expected}, got {}", sha256::hex_of(data)))
    }
}

/// Whether the installed build already is what `request` resolved to.
pub fn up_to_date(current: &BuildInfo, request: &Request, tag: &str, remote_sha: Option<&str>) -> bool {
    match request {
        Request::Nightly => {
            current.channel == NIGHTLY
                && matches!((current.git_sha.as_deref(), remote_sha), (Some(a), Some(b)) if a == b)
        }
        Request::Tag(_) if nightly_date(tag).is_some() => current.channel == NIGHTLY && current.version == tag,
        _ => current.channel == "stable" && current.version == tag,
    }
}

/// What every download starts with. `-q` must come first: it keeps curl
/// from reading `~/.curlrc` (a proxy, `insecure`, extra output options).
/// The timeouts are `install.sh`'s, so a stalled server can't hang an update.
/// Retries happen in Rust so partial stdout from a timed-out attempt is never
/// concatenated onto the next attempt.
const CURL_ARGS: &[&str] = &["-q", "--proto", "=https", "--tlsv1.2", "-fsSL", "--connect-timeout", "15", "--max-time", "300"];

const CURL_RETRIES: u32 = 3;

fn curl_with(bin: &Path, args: &[&str]) -> Result<Vec<u8>, String> {
    let mut last_err = String::new();
    for attempt in 0..=CURL_RETRIES {
        let mut cmd = Command::new(bin);
        cmd.args(CURL_ARGS).args(args);
        let out = crate::child::output(&mut cmd)
            .map_err(|e| format!("curl: {e} (self-update needs curl on PATH)"))?;
        if out.status.success() {
            return Ok(out.stdout);
        }
        last_err = String::from_utf8_lossy(&out.stderr).trim().to_string();
        // A file the release does not have does not come with a retry.
        if last_err.contains("returned error: 404") {
            break;
        }
        if attempt < CURL_RETRIES && !cfg!(test) {
            std::thread::sleep(std::time::Duration::from_secs(1 << attempt));
        }
    }
    let url = args.last().copied().unwrap_or("");
    Err(format!("download failed: {url}: {last_err}"))
}

fn curl(args: &[&str]) -> Result<Vec<u8>, String> {
    curl_with(Path::new("curl"), args)
}

/// The contents of `url`, downloaded with `curl`.
pub(crate) fn fetch(url: &str) -> Result<Vec<u8>, String> {
    curl(&[url])
}

/// The repository releases come from: `FORGE_REPO`, or 0xtlt/forge.
pub(crate) fn release_repo() -> Result<String, String> {
    let repo = std::env::var("FORGE_REPO").ok().filter(|r| !r.is_empty()).unwrap_or_else(|| DEFAULT_REPO.into());
    if !valid_repo(&repo) {
        return Err(format!("FORGE_REPO must look like owner/repo, got {repo:?}"));
    }
    Ok(repo)
}

fn latest_tag(repo: &str) -> Result<String, String> {
    let url = format!("https://github.com/{repo}/releases/latest");
    let null = if cfg!(windows) { "NUL" } else { "/dev/null" };
    let effective = curl(&["-o", null, "-w", "%{url_effective}", &url])?;
    tag_from_latest_url(&String::from_utf8_lossy(&effective))
        .ok_or_else(|| format!("{repo} has no stable release yet (try --nightly)"))
}

/// The legacy tag sorts before every dated nightly. Keep the accepted syntax
/// narrow: setup exempts these tags from the stable signature requirement.
fn nightly_date(tag: &str) -> Option<&str> {
    if tag == NIGHTLY {
        return Some("");
    }
    let rest = tag.strip_prefix("nightly-")?;
    let (date, suffix) = rest.split_at_checked(10)?;
    if !suffix.is_empty() {
        let suffix = suffix.strip_prefix('-')?;
        if !suffix.as_bytes().first()?.is_ascii_alphanumeric()
            || !suffix.bytes().all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'-' | b'_' | b'+'))
        {
            return None;
        }
    }
    if !date.bytes().enumerate().all(|(i, b)| if i == 4 || i == 7 { b == b'-' } else { b.is_ascii_digit() }) {
        return None;
    }
    let month = date[5..7].parse::<u8>().ok()?;
    let day = date[8..].parse::<u8>().ok()?;
    ((1..=12).contains(&month) && (1..=31).contains(&day)).then_some(date)
}

/// A short SHA is not chronological. Rank by UTC date, then publication
/// time and release ID for multiple builds on the same day.
fn latest_nightly(repo: &str, fetch: &dyn Fn(&str) -> Result<Vec<u8>, String>) -> Result<String, String> {
    let mut best = None;
    for page in 1.. {
        let url = format!("https://api.github.com/repos/{repo}/releases?per_page=100&page={page}");
        let data = fetch(&url).map_err(|e| {
            format!("{e}. If GitHub rate-limited the request, pin a build with --version nightly-YYYY-MM-DD")
        })?;
        let releases: Vec<serde_json::Value> = serde_json::from_slice(&data).map_err(|e| format!("invalid release list for {repo}: {e}"))?;
        for release in &releases {
            if release["draft"] != false || release["prerelease"] != true {
                continue;
            }
            let Some(tag) = release["tag_name"].as_str() else { continue };
            let Some(date) = nightly_date(tag) else { continue };
            let published = release["published_at"].as_str().unwrap_or_default();
            let id = release["id"].as_u64().unwrap_or_default();
            let candidate = (date.to_owned(), published.to_owned(), id, tag.to_owned());
            best = best.max(Some(candidate));
        }
        if releases.len() < 100 {
            break;
        }
    }
    best.map(|(_, _, _, tag)| tag).ok_or_else(|| format!("{repo} has no nightly pre-release yet"))
}

fn manifest_sha(json: &str) -> Option<String> {
    Json::parse(json)?.str("git_sha").map(String::from)
}

fn manifest_toolchain(json: &str) -> Option<String> {
    Json::parse(json)?.str("rustc_toolchain").map(str::trim).filter(|t| !t.is_empty()).map(String::from)
}

/// `owner/repo` with GitHub's name charset.
pub fn valid_repo(repo: &str) -> bool {
    let ok = |p: &str| !p.is_empty() && !p.starts_with('.') && p.chars().all(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.'));
    matches!(repo.split_once('/'), Some((o, r)) if ok(o) && ok(r))
}

/// A rustup toolchain name: no spaces, flags or path separators.
fn valid_toolchain(tc: &str) -> bool {
    !tc.is_empty() && !tc.starts_with('-') && tc.chars().all(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.'))
}

pub fn cmd(args: &[String]) -> i32 {
    let opts = match parse_args(args) {
        Ok(o) => o,
        Err(e) if e.is_empty() => {
            println!("{USAGE}");
            return 0;
        }
        Err(e) => {
            eprintln!("forge self-update: {e}");
            eprintln!("{USAGE}");
            return 2;
        }
    };
    match run(&opts) {
        Ok(()) => 0,
        Err(e) => {
            eprintln!("forge self-update: {e}");
            1
        }
    }
}

fn run(opts: &Options) -> Result<(), String> {
    let current = BuildInfo::current();
    if current.channel == "nix" {
        return Err("this Forge build is managed by Nix. Run `nix profile upgrade forge` or update the Forge input in your flake.".into());
    }
    if crate::front::offline_mode() {
        return Err("disabled because FORGE_OFFLINE is set (network access is blocked)".into());
    }
    let repo = release_repo()?;
    let target = crate::wrapper::HOST_TARGET;
    if !RELEASE_TARGETS.contains(&target) {
        return Err(format!("no prebuilt release for {target}: build Forge from source (see README.md)"));
    }
    let tag = opts.request.resolve(&repo)?;
    let remote_sha = match opts.request {
        Request::Nightly => {
            let json = curl(&[&download_url(&repo, &tag, "manifest.json")])?;
            manifest_sha(&String::from_utf8_lossy(&json))
        }
        _ => None,
    };
    let fresh = up_to_date(&current, &opts.request, &tag, remote_sha.as_deref());
    if opts.check {
        let cmd_name = installed_bin_name(&store::forge_home());
        println!("installed  {}", current.headline());
        let short = remote_sha.as_deref().map(|s| format!(" ({})", s.chars().take(12).collect::<String>())).unwrap_or_default();
        println!("available  {tag}{short} for {target}");
        if fresh {
            println!("up to date");
        } else {
            let args = match &opts.request {
                Request::Latest => String::new(),
                Request::Nightly => " --nightly".into(),
                Request::Tag(tag) => format!(" --version {tag}"),
            };
            println!("update available: {cmd_name} self-update{args}");
        }
        return Ok(());
    }
    if fresh && !opts.force {
        println!("forge {tag} is already installed (--force reinstalls it)");
        return Ok(());
    }
    install(&repo, &tag, target)
}

/// The rustup arguments that install `tc`: the toolchain the backend links
/// against, its build tools, and the clippy/rustfmt components `forge clippy`
/// and `forge fmt` run.
pub(crate) fn rustup_install_args(tc: &str) -> Vec<&str> {
    let components = ["llvm-tools", "clippy", "rustfmt"];
    let mut args = vec!["toolchain", "install", tc, "--profile", "minimal"];
    args.extend(components.into_iter().flat_map(|c| ["--component", c]));
    if tc.contains("nightly") {
        args.extend(["--component", "rustc-dev", "--component", "rust-src"]);
    }
    args
}

fn install(repo: &str, tag: &str, target: &str) -> Result<(), String> {
    let home = store::forge_home();
    store::create_private_dir_all(&home).map_err(|e| format!("{}: {e}", home.display()))?;
    // Staged inside FORGE_HOME, so the final renames stay on one file system.
    let stage = private_tmp::PrivateDir::new_in(&home, "self-update").map_err(|e| format!("{}: {e}", home.display()))?;
    let asset = asset_name(tag, target);
    eprintln!("forge: downloading {asset} from {repo}");
    let archive = fetch_verified(&fetch, repo, tag, &asset, &Trust::ChecksumOnly)?;
    eprintln!("forge: SHA-256 verified");

    let io = |p: &Path, e: std::io::Error| format!("{}: {e}", p.display());
    let unpacked = unpack_archive(&stage, &asset, &archive)?;
    regular_dir(&unpacked.join("bin"))?;
    let plugins = bundled_plugins(&unpacked)?;
    let new_bin = regular_file(&unpacked.join(forge_bin()))?;
    // The new binary must at least start on this machine.
    let mut probe = Command::new(&new_bin);
    probe.arg("--forge-version");
    let ok = crate::child::output(&mut probe).is_ok_and(|o| o.status.success());
    if !ok {
        return Err(format!("the forge binary in {asset} does not run on this machine"));
    }

    let target_bin = installed_bin_name(&home);
    if target_bin != DEFAULT_BIN_NAME {
        let mut cap = Command::new(&new_bin);
        cap.args(["setup", "--supports-bin-name"]);
        let supported = crate::child::output(&mut cap).is_ok_and(|o| o.status.success());
        if !supported {
            return Err(format!(
                "Forge {tag} does not support custom binary name `{target_bin}`; try `{target_bin} self-update --nightly` or a release that supports --bin-name (nothing was changed)"
            ));
        }
    }

    // The primary backend loads into the rustc it was built against: install
    // that toolchain before touching the current install, so a failure leaves
    // the old Forge in place.
    let manifest = unpacked.join("manifest.json");
    let toolchain = fs::read_to_string(&manifest).ok().and_then(|j| manifest_toolchain(&j));
    if let Some(tc) = &toolchain {
        if !valid_toolchain(tc) {
            return Err(format!("manifest.json names an invalid toolchain {tc:?}; nothing was changed"));
        }
        eprintln!("forge: installing the {tc} toolchain the backend needs (rustup)");
        let ok = Command::new("rustup")
            .args(rustup_install_args(tc))
            .status()
            .is_ok_and(|s| s.success());
        if !ok {
            return Err(format!("rustup could not install the {tc} toolchain; nothing was changed"));
        }
    }

    let mut non_bin_files = plugins.clone();
    let has_manifest = if manifest.is_file() {
        regular_file(&manifest)?;
        non_bin_files.push(PathBuf::from("manifest.json"));
        true
    } else {
        false
    };
    // Give setup a clean release layout. It can write markers for several
    // toolchains before failing, so none of those writes may hit the live home.
    let prepared = stage.path().canonicalize().map_err(|e| io(stage.path(), e))?;
    for file in non_bin_files.iter().chain(std::iter::once(&forge_bin())) {
        let staged = prepared.join(file);
        let parent = staged.parent().expect("staged file has a parent");
        store::create_private_dir_all(parent).map_err(|e| io(parent, e))?;
        fs::rename(unpacked.join(file), &staged).map_err(|e| io(&staged, e))?;
    }
    let mut setup_cmd = Command::new(prepared.join(forge_bin()));
    setup_cmd
        .env("FORGE_HOME", &prepared)
        .env_remove("FORGE_BACKEND")
        // The plugins are all there: nothing to download.
        .env("FORGE_OFFLINE", "1")
        .arg("setup")
        .stderr(std::process::Stdio::inherit());
    let setup = crate::child::output(&mut setup_cmd)
        .map_err(|e| format!("could not run the new forge setup: {e}"))?;
    if !setup.status.success() {
        eprint!("{}", String::from_utf8_lossy(&setup.stdout));
        return Err(format!("the new forge setup failed ({}); the installed files were left in place", setup.status));
    }
    for plugin in plugins {
        let marker = crate::front::version_marker(&plugin);
        let staged = prepared.join(&marker);
        match fs::symlink_metadata(&staged) {
            Ok(m) if m.is_file() => non_bin_files.push(marker),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                eprintln!("forge: setup produced no toolchain marker for {}", plugin.display());
            }
            Ok(_) => return Err(format!("{} is not a regular file", staged.display())),
            Err(e) => return Err(io(&staged, e)),
        }
    }
    let mut swaps = Vec::with_capacity(non_bin_files.len() + 3);
    for file in non_bin_files {
        let dest = home.join(&file);
        if let Some(parent) = dest.parent().filter(|p| *p != home) {
            store::create_private_dir_all(parent).map_err(|e| io(parent, e))?;
            reject_symlink(parent)?;
        }
        swaps.push((Some(prepared.join(file)), dest));
    }
    if !has_manifest {
        // A release without a manifest must remove the previous release's copy.
        swaps.push((None, home.join("manifest.json")));
    }
    stage_binary_swaps(&home, &prepared, &target_bin, &mut swaps)?;
    replace_files_atomically(&home, &swaps)?;
    println!("forge {tag} installed in {}", home.display());
    Ok(())
}

/// Adds atomic binary swaps for `target_bin` from `prepared` into `home`:
/// - default (`forge`): updates `bin/forge` and ensures `bin/rforge` alias exists.
/// - custom (`<NAME>`): updates `bin/<NAME>` and `bin-name`, without creating `bin/forge`.
fn stage_binary_swaps(
    home: &Path,
    prepared: &Path,
    target_bin: &str,
    swaps: &mut Vec<(Option<PathBuf>, PathBuf)>,
) -> Result<(), String> {
    let target_bin = normalize_bin_stem(target_bin).ok_or_else(|| format!("invalid binary name: {target_bin}"))?;
    let io = |p: &Path, e: std::io::Error| format!("{}: {e}", p.display());
    let bin_dir = home.join("bin");
    store::create_private_dir_all(&bin_dir).map_err(|e| io(&bin_dir, e))?;
    reject_symlink(&bin_dir)?;

    let staged_bin = prepared.join(forge_bin());
    let dest_bin = bin_dir.join(bin_file_name(&target_bin));
    swaps.push((Some(staged_bin.clone()), dest_bin));

    if target_bin == DEFAULT_BIN_NAME {
        #[cfg(unix)]
        {
            let alias_staged = prepared.join("bin").join(ALIAS_BIN_NAME);
            let _ = fs::remove_file(&alias_staged);
            std::os::unix::fs::symlink(DEFAULT_BIN_NAME, &alias_staged).map_err(|e| io(&alias_staged, e))?;
            swaps.push((Some(alias_staged), bin_dir.join(ALIAS_BIN_NAME)));
        }
        #[cfg(windows)]
        {
            let alias_file = bin_file_name(ALIAS_BIN_NAME);
            let alias_staged = prepared.join("bin").join(&alias_file);
            fs::copy(&staged_bin, &alias_staged).map_err(|e| io(&alias_staged, e))?;
            swaps.push((Some(alias_staged), bin_dir.join(&alias_file)));
        }
        let bin_name_dest = home.join(BIN_NAME_FILE);
        if fs::symlink_metadata(&bin_name_dest).is_ok() {
            swaps.push((None, bin_name_dest));
        }
    } else {
        let staged_name = prepared.join(BIN_NAME_FILE);
        store::create_private_file(&staged_name)
            .and_then(|mut f| std::io::Write::write_all(&mut f, format!("{target_bin}\n").as_bytes()))
            .map_err(|e| io(&staged_name, e))?;
        swaps.push((Some(staged_name), home.join(BIN_NAME_FILE)));
    }
    Ok(())
}

/// How a downloaded release is trusted.
pub(crate) enum Trust {
    /// `SHA256SUMS.txt.sig` must be a good signature of `SHA256SUMS.txt` by
    /// one of these keys, and the archive must have the SHA-256 it lists.
    Signed(Vec<sshsig::Signer>),
    /// The SHA-256 `SHA256SUMS.txt` lists, downloaded over HTTPS, only.
    ChecksumOnly,
}

impl Trust {
    /// Only nightly releases are unsigned (SECURITY.md).
    pub(crate) fn for_tag(tag: &str) -> Trust {
        if nightly_date(tag).is_some() { Trust::ChecksumOnly } else { Trust::Signed(sshsig::parse_allowed_signers(ALLOWED_SIGNERS)) }
    }
}

/// Downloads the archive `asset` of the release `tag` with `fetch` and
/// checks it as `trust` says. The signature is checked before the archive
/// is downloaded.
fn fetch_verified(fetch: &dyn Fn(&str) -> Result<Vec<u8>, String>, repo: &str, tag: &str, asset: &str, trust: &Trust) -> Result<Vec<u8>, String> {
    let sums = fetch(&download_url(repo, tag, SUMS))?;
    if let Trust::Signed(signers) = trust {
        let name = format!("{SUMS}.sig");
        let sig = fetch(&download_url(repo, tag, &name)).map_err(|e| format!("the {tag} release has no signature ({name}): {e}"))?;
        sshsig::verify(&String::from_utf8_lossy(&sig), &sums, signers, SIGNER_IDENTITY, SIGNATURE_NAMESPACE)
            .map_err(|e| format!("{SUMS} of the {tag} release: {e}"))?;
    }
    let archive = fetch(&download_url(repo, tag, asset))?;
    verify(&archive, &String::from_utf8_lossy(&sums), asset)?;
    Ok(archive)
}

/// Unpacks the checked `archive` into `<stage>/unpacked`.
fn unpack_archive(stage: &private_tmp::PrivateDir, asset: &str, archive: &[u8]) -> Result<PathBuf, String> {
    let io = |p: &Path, e: std::io::Error| format!("{}: {e}", p.display());
    let tarball = stage.path().join(asset);
    stage.create_file(asset).and_then(|mut f| std::io::Write::write_all(&mut f, archive)).map_err(|e| io(&tarball, e))?;
    let unpacked = stage.path().join("unpacked");
    store::create_private_dir_all(&unpacked).map_err(|e| io(&unpacked, e))?;
    let status = Command::new("tar").arg("-xzf").arg(&tarball).arg("-C").arg(&unpacked).status().map_err(|e| format!("tar: {e}"))?;
    if !status.success() {
        return Err(format!("tar could not unpack {asset}"));
    }
    Ok(unpacked)
}

/// The plugins of an unpacked release, relative to it: `backend/<PLUGIN>`,
/// then those for other toolchains, `backend/<toolchain>/<PLUGIN>`.
fn bundled_plugins(unpacked: &Path) -> Result<Vec<PathBuf>, String> {
    let unpacked_backend = regular_dir(&unpacked.join("backend"))?;
    regular_file(&unpacked_backend.join(PLUGIN))?;
    let mut plugins = vec![Path::new("backend").join(PLUGIN)];
    if let Ok(rd) = fs::read_dir(&unpacked_backend) {
        let mut entries: Vec<_> = rd.flatten().collect();
        entries.sort_by_key(|e| e.file_name());
        for entry in entries {
            let path = entry.path();
            let Ok(md) = fs::symlink_metadata(&path) else { continue };
            if !md.file_type().is_dir() {
                continue;
            }
            let Some(name) = entry.file_name().to_str().map(str::to_owned) else { continue };
            if !valid_toolchain(&name) {
                return Err(format!("archive contains invalid backend directory {name:?}; nothing was changed"));
            }
            let candidate = path.join(PLUGIN);
            if candidate.exists() {
                regular_file(&candidate)?;
                plugins.push(Path::new("backend").join(name).join(PLUGIN));
            }
        }
    }
    Ok(plugins)
}

/// The release whose backend `forge setup` downloads: the one `requested`
/// (`--version`), or the one this forge was built from. Err: why there is
/// none.
pub(crate) fn setup_release(build: &BuildInfo, requested: Option<&Request>) -> Result<Request, String> {
    match (requested, build.channel.as_str()) {
        (Some(Request::Latest), _) => Err("--version must name a release (vX.Y.Z or nightly)".into()),
        (Some(request), _) => Ok(request.clone()),
        // An implicit download must match the installed binary, even after a newer nightly ships.
        (None, "stable" | NIGHTLY) => Ok(Request::Tag(build.version.clone())),
        (None, "nix") => Err("this forge is managed by Nix, which provides its backend (FORGE_BACKEND)".into()),
        (None, _) => Err(format!("this forge ({}) was built from source, so no release is known to match it", build.version)),
    }
}

/// A release's backend, downloaded and checked for `forge setup`. Its files
/// stay in a private directory in the Forge home, removed when this is
/// dropped.
pub(crate) struct Downloaded {
    _stage: private_tmp::PrivateDir,
    pub tag: String,
    pub asset: String,
    /// Whether `SHA256SUMS.txt` was signed (else only the SHA-256 was checked).
    pub signed: bool,
    /// The unpacked archive.
    pub unpacked: PathBuf,
    /// `<unpacked>/backend/<PLUGIN>`, then those for other toolchains.
    pub plugins: Vec<PathBuf>,
    /// `<unpacked>/manifest.json`, a regular file.
    pub manifest: Option<PathBuf>,
    /// The rustc toolchain the primary plugin is built for (`manifest.json`).
    pub toolchain: Option<String>,
}

/// Downloads the archive of the release `tag` for this host into a private
/// directory in `home`, checks it as `trust` says, and unpacks it. With
/// `same_commit` (a nightly forge), the release must be built from that
/// commit. Nothing is installed.
pub(crate) fn download_backend(
    home: &Path,
    repo: &str,
    tag: &str,
    same_commit: Option<&str>,
    fetch: &dyn Fn(&str) -> Result<Vec<u8>, String>,
    trust: &Trust,
) -> Result<Downloaded, String> {
    let target = crate::wrapper::HOST_TARGET;
    if !RELEASE_TARGETS.contains(&target) {
        return Err(format!("there is no prebuilt release for {target}"));
    }
    let asset = asset_name(tag, target);
    let stage = private_tmp::PrivateDir::new_in(home, "setup-download").map_err(|e| format!("{}: {e}", home.display()))?;
    eprintln!("forge: downloading {asset} from {repo}");
    let archive = fetch_verified(fetch, repo, tag, &asset, trust)?;
    let signed = matches!(trust, Trust::Signed(_));
    eprintln!("forge: {}", if signed { "signature and SHA-256 verified" } else { "SHA-256 verified (nightly releases are not signed)" });
    let unpacked = unpack_archive(&stage, &asset, &archive)?;
    let plugins: Vec<PathBuf> = bundled_plugins(&unpacked)?.into_iter().map(|p| unpacked.join(p)).collect();
    // What tar made of the archive's modes: only the user may change them.
    #[cfg(unix)]
    for plugin in &plugins {
        use std::os::unix::fs::PermissionsExt;
        let io = |p: &Path, e: std::io::Error| format!("{}: {e}", p.display());
        for dir in plugin.ancestors().skip(1).take_while(|d| d.starts_with(unpacked.join("backend"))) {
            fs::set_permissions(dir, fs::Permissions::from_mode(0o700)).map_err(|e| io(dir, e))?;
        }
        fs::set_permissions(plugin, fs::Permissions::from_mode(0o644)).map_err(|e| io(plugin, e))?;
    }
    let path = unpacked.join("manifest.json");
    let manifest = fs::symlink_metadata(&path).is_ok().then(|| regular_file(&path)).transpose()?;
    let text = manifest.as_deref().and_then(|m| fs::read_to_string(m).ok());
    let toolchain = text.as_deref().and_then(manifest_toolchain);
    if let Some(tc) = toolchain.as_deref().filter(|tc| !valid_toolchain(tc)) {
        return Err(format!("manifest.json names an invalid toolchain {tc:?}"));
    }
    if let (Some(want), Some(got)) = (same_commit, text.as_deref().and_then(manifest_sha))
        && want != got
    {
        let short = |s: &str| s.chars().take(12).collect::<String>();
        return Err(format!(
            "the {tag} release is now built from {}, and this forge from {}: their backends may not match.\n\
             `forge self-update --nightly` installs the newer forge with its backend",
            short(&got),
            short(want)
        ));
    }
    Ok(Downloaded { _stage: stage, tag: tag.into(), asset, signed, unpacked, plugins, manifest, toolchain })
}

fn regular_dir(p: &Path) -> Result<PathBuf, String> {
    match fs::symlink_metadata(p) {
        Ok(m) if m.file_type().is_dir() => Ok(p.to_path_buf()),
        Ok(_) => Err(format!("{} in the archive is not a directory", p.display())),
        Err(_) => Err(format!("the archive has no {} directory", p.file_name().and_then(|n| n.to_str()).unwrap_or("?"))),
    }
}

fn reject_symlink(p: &Path) -> Result<(), String> {
    if fs::symlink_metadata(p).is_ok_and(|m| m.file_type().is_symlink()) {
        return Err(format!("refusing to install into symlinked directory {}", p.display()));
    }
    Ok(())
}

/// Back up every destination before the first rename, removing destinations
/// that have no replacement. If any step fails, put the earlier files back
/// and keep any backups that could not be restored.
fn replace_files_atomically(home: &Path, swaps: &[(Option<PathBuf>, PathBuf)]) -> Result<(), String> {
    let io = |p: &Path, e: std::io::Error| format!("{}: {e}", p.display());
    // Serialize the live swaps so rolling one update back cannot undo
    // another update that just succeeded. A regular file, because Windows
    // does not lock a directory; the file stays.
    let _lock = {
        let path = home.join(LOCK_FILE);
        let mut options = fs::File::options();
        options.read(true).write(true).create(true).truncate(false);
        // A symbolic link planted there is not followed.
        #[cfg(unix)]
        std::os::unix::fs::OpenOptionsExt::custom_flags(&mut options, libc::O_NOFOLLOW);
        let file = options.open(&path).map_err(|e| io(&path, e))?;
        LockedFile::exclusive(file).map_err(|e| io(&path, e))?
    };
    #[cfg(windows)]
    remove_old_backups(home);
    let backup_dir = private_tmp::PrivateDir::new_in(home, BACKUP_TAG).map_err(|e| io(home, e))?;
    // Windows cannot rename a file over a running executable (the forge.exe
    // doing this update), but it can rename the executable away: there, the
    // backups are the destinations moved aside, and a failure puts all of
    // them back.
    let moved = cfg!(windows);
    let mut backups = Vec::with_capacity(swaps.len());
    for (idx, (_, to)) in swaps.iter().enumerate() {
        let dst = backup_dir.path().join(format!("old-{idx}"));
        match back_up(to, &dst, moved) {
            Ok(backup) => backups.push((to.as_path(), backup)),
            Err(e) if moved => return Err(restore_files(e, &backups, backup_dir)),
            Err(e) => return Err(e),
        }
    }
    for (idx, (from, to)) in swaps.iter().enumerate() {
        let result = match from {
            Some(from) => fs::rename(from, to),
            None => match fs::remove_file(to) {
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(()),
                result => result,
            },
        };
        if let Err(e) = result {
            let undo = if moved { backups.len() } else { idx };
            return Err(restore_files(io(to, e), &backups[..undo], backup_dir));
        }
    }
    Ok(())
}

/// Removes the backups earlier updates could not: Windows does not delete
/// an executable while it runs, and the forge.exe that ran an update is in
/// its backup. A backup less than a day old may belong to an update still
/// running, and is kept.
#[cfg(windows)]
fn remove_old_backups(home: &Path) {
    let prefix = format!("forge-{BACKUP_TAG}-");
    let Ok(entries) = fs::read_dir(home) else { return };
    for entry in entries.flatten() {
        let old = entry
            .metadata()
            .and_then(|m| m.modified())
            .ok()
            .and_then(|t| t.elapsed().ok())
            .is_some_and(|age| age > std::time::Duration::from_secs(24 * 60 * 60));
        if old && entry.file_name().to_str().is_some_and(|n| n.starts_with(&prefix)) && entry.file_type().is_ok_and(|t| t.is_dir()) {
            let _ = fs::remove_dir_all(entry.path());
        }
    }
}

/// Backs up the installed file `to` as `dst`, moving it there when `moved`
/// (else linking or copying it). `None`: there is no such file.
fn back_up(to: &Path, dst: &Path, moved: bool) -> Result<Option<PathBuf>, String> {
    let io = |p: &Path, e: std::io::Error| format!("{}: {e}", p.display());
    match fs::symlink_metadata(to) {
        Ok(md) if md.file_type().is_file() && moved => fs::rename(to, dst).map_err(|e| io(to, e))?,
        Ok(md) if md.file_type().is_file() => {
            fs::hard_link(to, dst).or_else(|_| fs::copy(to, dst).map(|_| ())).map_err(|e| io(dst, e))?
        }
        Ok(md) if md.is_symlink() => {
            #[cfg(unix)]
            {
                let target = fs::read_link(to).map_err(|e| io(to, e))?;
                std::os::unix::fs::symlink(&target, dst).map_err(|e| io(dst, e))?;
            }
            #[cfg(not(unix))]
            {
                if moved {
                    fs::rename(to, dst).map_err(|e| io(to, e))?;
                } else {
                    fs::hard_link(to, dst).map_err(|e| io(dst, e))?;
                }
            }
        }
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(io(to, e)),
        Ok(_) => return Err(format!("{} is not an installed file", to.display())),
    }
    Ok(Some(dst.to_path_buf()))
}

fn restore_files(mut error: String, completed: &[(&Path, Option<PathBuf>)], backups: private_tmp::PrivateDir) -> String {
    let mut stuck = Vec::new();
    for (dest, backup) in completed.iter().rev() {
        let result = match backup {
            Some(b) => fs::rename(b, dest),
            None => match fs::remove_file(dest) {
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(()),
                result => result,
            },
        };
        if let Err(e) = result {
            stuck.push((dest, backup, e));
        }
    }
    if stuck.is_empty() {
        return error;
    }
    // A later update removes backup directories a day old. The one the user
    // needs to recover from is renamed out of their way, running executable
    // and all; if the rename fails, it keeps its name.
    let from = backups.keep();
    let to = recovery_dir(&from);
    let kept = match to.as_deref().map(|to| fs::rename(&from, to)) {
        Some(Ok(())) => to.unwrap_or_default(),
        _ => from.clone(),
    };
    for (dest, backup, e) in stuck {
        error.push_str(&format!("
could not restore {}: {e}", dest.display()));
        if let Some(b) = backup.as_deref().and_then(|b| b.strip_prefix(&from).ok()) {
            error.push_str(&format!(" (backup {})", kept.join(b).display()));
        }
    }
    error.push_str(&format!("
backups kept in {}", kept.display()));
    error
}

/// `forge-update-recovery-…` for the backup directory `forge-update-backup-…`.
fn recovery_dir(backups: &Path) -> Option<PathBuf> {
    let name = backups.file_name()?.to_str()?;
    let id = name.strip_prefix(&format!("forge-{BACKUP_TAG}-"))?;
    Some(backups.with_file_name(format!("forge-{RECOVERY_TAG}-{id}")))
}

fn regular_file(p: &Path) -> Result<PathBuf, String> {
    match fs::symlink_metadata(p) {
        Ok(m) if m.file_type().is_file() => Ok(p.to_path_buf()),
        Ok(_) => Err(format!("{} in the archive is not a regular file", p.display())),
        Err(_) => Err(format!("the archive has no {}", p.file_name().and_then(|n| n.to_str()).unwrap_or("?"))),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn args(s: &[&str]) -> Vec<String> {
        s.iter().map(|s| s.to_string()).collect()
    }

    #[test]
    fn repo_and_toolchain_validation() {
        assert!(valid_repo("0xtlt/forge") && valid_repo("a-b/c_d.e"));
        for bad in ["", "forge", "a/b/c", "/b", "a/", "a b/c", "a/..", "a/b?x", "a/\"b"] {
            assert!(!valid_repo(bad), "{bad}");
        }
        assert_eq!(manifest_toolchain(r#"{"rustc_toolchain":"nightly-2026-11-01"}"#).as_deref(), Some("nightly-2026-11-01"));
        assert!(valid_toolchain("nightly-2026-11-01") && !valid_toolchain("--x") && !valid_toolchain("a b"));
    }

    #[test]
    fn cli_arguments() {
        let o = parse_args(&[]).unwrap();
        assert_eq!(o, Options { request: Request::Latest, check: false, force: false });
        assert_eq!(parse_args(&args(&["--nightly"])).unwrap().request, Request::Nightly);
        assert_eq!(parse_args(&args(&["--version", "v0.1.0"])).unwrap().request, Request::Tag("v0.1.0".into()));
        assert_eq!(parse_args(&args(&["--version=0.2.0"])).unwrap().request, Request::Tag("v0.2.0".into()));
        assert_eq!(parse_args(&args(&["--version", "nightly"])).unwrap().request, Request::Nightly);
        let o = parse_args(&args(&["--check", "--nightly", "--force"])).unwrap();
        assert!(o.check && o.force && o.request == Request::Nightly);
        assert!(parse_args(&args(&["--version"])).is_err());
        assert!(parse_args(&args(&["--nightly", "--version", "v0.1.0"])).is_err());
        assert_eq!(parse_args(&args(&["--stable", "--nightly"])), Err("--stable and --nightly name different releases".into()));
        assert_eq!(parse_args(&args(&["--nightly", "--stable"])), Err("--nightly and --stable name different releases".into()));
        assert_eq!(parse_args(&args(&["--version=v0.1.0", "--stable"])), Err("--version and --stable name different releases".into()));
        assert_eq!(parse_args(&args(&["--nightly", "--version", "v0.1.0"])), Err("--nightly and --version name different releases".into()));
        assert_eq!(parse_args(&args(&["--stable", "--version", "latest"])).unwrap().request, Request::Latest);
        assert_eq!(parse_args(&args(&["-V", "0.1.0"])).unwrap().request, Request::Tag("v0.1.0".into()));
        assert_eq!(parse_args(&args(&["-V"])), Err("-V needs a tag".into()));
        assert_eq!(parse_args(&args(&["--version"])), Err("--version needs a tag".into()));
        assert_eq!(parse_args(&args(&["-V", "0.1.0", "--nightly"])), Err("-V and --nightly name different releases".into()));
        assert!(parse_args(&args(&["--bogus"])).is_err());
        assert_eq!(parse_args(&args(&["--help"])), Err(String::new()));
    }

    #[test]
    fn tags_are_normalized() {
        assert_eq!(normalize_tag("0.1.0"), Ok(Request::Tag("v0.1.0".into())));
        assert_eq!(normalize_tag("v1.2.3-rc.1"), Ok(Request::Tag("v1.2.3-rc.1".into())));
        assert_eq!(normalize_tag("NIGHTLY"), Ok(Request::Nightly));
        assert_eq!(normalize_tag("latest"), Ok(Request::Latest));
        for bad in ["", "../x", "v1/2", "-v1", "v1 2", "a;b"] {
            assert!(normalize_tag(bad).is_err(), "{bad}");
        }
    }

    #[test]
    fn curl_ignores_curlrc_and_times_out() {
        assert_eq!(CURL_ARGS[0], "-q");
        assert!(CURL_ARGS.windows(2).any(|w| w == ["--connect-timeout", "15"]) && CURL_ARGS.windows(2).any(|w| w == ["--max-time", "300"]));
        assert!(!CURL_ARGS.contains(&"--retry"));
    }

    #[cfg(unix)]
    #[test]
    fn curl_retry_discards_partial_stdout_from_failed_attempt() {
        use std::os::unix::fs::PermissionsExt;
        let dir = private_tmp::PrivateDir::new("curl-retry").unwrap();
        let count = dir.path().join("count");
        let script = dir.path().join("fake-curl");
        fs::write(
            &script,
            format!(
                "#!/bin/sh\nc=\"{}\"\nn=0\n[ -f \"$c\" ] && n=$(cat \"$c\")\nn=$((n + 1))\necho \"$n\" > \"$c\"\nif [ \"$n\" -eq 1 ]; then\n  printf 'partial-bytes'\n  exit 28\nfi\nprintf 'complete-archive'\n",
                count.display()
            ),
        )
        .unwrap();
        fs::set_permissions(&script, fs::Permissions::from_mode(0o700)).unwrap();
        let bytes = curl_with(&script, &["https://example.invalid/asset.tar.gz"]).unwrap();
        assert_eq!(bytes, b"complete-archive");
    }

    #[cfg(unix)]
    #[test]
    fn curl_does_not_retry_a_missing_file() {
        use std::os::unix::fs::PermissionsExt;
        let dir = private_tmp::PrivateDir::new("curl-404").unwrap();
        let count = dir.path().join("count");
        let script = dir.path().join("fake-curl");
        fs::write(
            &script,
            format!("#!/bin/sh\necho x >> \"{}\"\necho 'curl: (22) The requested URL returned error: 404' >&2\nexit 22\n", count.display()),
        )
        .unwrap();
        fs::set_permissions(&script, fs::Permissions::from_mode(0o700)).unwrap();
        let err = curl_with(&script, &["https://example.invalid/SHA256SUMS.txt.sig"]).unwrap_err();
        assert!(err.contains("SHA256SUMS.txt.sig") && err.contains("404"), "{err}");
        assert_eq!(fs::read_to_string(&count).unwrap().lines().count(), 1);
    }

    #[test]
    fn nightly_tags_and_pins() {
        assert_eq!(nightly_date("nightly"), Some(""));
        for tag in ["nightly-2026-12-09", "nightly-2026-12-09-f0123abc", "nightly-2026-12-09-f0123abc-2"] {
            assert_eq!(nightly_date(tag), Some("2026-12-09"));
            assert_eq!(normalize_tag(tag), Ok(Request::Tag(tag.into())));
        }
        for bad in [
            "nightly-", "nightly-preview", "nightly-2026-1-02", "nightly-2026-13-01", "nightly-2026-01-00",
            "nightly-2026-01-02-", "nightly-2026-01-02-/foo", "nightly-2026-01-02x", "nightly-2026-01-0é",
        ] {
            assert_eq!(nightly_date(bad), None, "{bad}");
        }
    }

    #[test]
    fn nightly_resolution_ignores_drafts_and_prefers_dated_prereleases() {
        let mut releases = serde_json::json!([
            {"tag_name":"nightly-2026-12-31","draft":true,"prerelease":true},
            {"tag_name":"nightly-2026-12-30","draft":false,"prerelease":false},
            {"tag_name":"v3.0.0-rc1","draft":false,"prerelease":true},
            {"tag_name":"nightly-broken","draft":false,"prerelease":true}
        ]);
        let resolve = |list: &serde_json::Value| latest_nightly("o/r", &|_| Ok(list.to_string().into_bytes()));
        assert!(resolve(&releases).unwrap_err().contains("no nightly"));
        releases.as_array_mut().unwrap().push(serde_json::json!({"tag_name":"nightly","draft":false,"prerelease":true}));
        assert_eq!(resolve(&releases).unwrap(), NIGHTLY);
        releases.as_array_mut().unwrap().push(serde_json::json!({"tag_name":"nightly-2026-12-09","draft":false,"prerelease":true}));
        assert_eq!(resolve(&releases).unwrap(), "nightly-2026-12-09");
        assert!(latest_nightly("o/r", &|_| Ok(b"invalid".to_vec())).is_err());
        let err = latest_nightly("o/r", &|_| Err("rate limited".into())).unwrap_err();
        assert!(err.contains("rate limited") && err.contains("--version nightly-YYYY-MM-DD"), "{err}");
    }

    #[test]
    fn nightly_resolution_orders_by_date_then_publication_across_pages() {
        let release = |tag, time, id| serde_json::json!({
            "tag_name": tag, "published_at": time, "id": id, "draft": false, "prerelease": true
        });
        let mut first = vec![release("nightly", "2026-12-31T12:00:00Z", 5); 100];
        first[0] = release("nightly-2026-12-10-ffff", "2026-12-10T01:00:00Z", 2);
        first[1] = release("nightly-2026-12-09", "2026-12-11T00:00:00Z", 4);
        let second = [
            release("nightly-2026-12-10-aaaa", "2026-12-10T02:00:00Z", 3),
            release("nightly-2026-12-10-bbbb", "2026-12-10T02:00:00Z", 1),
        ];
        let tag = latest_nightly("owner/repo", &|url| match url {
            "https://api.github.com/repos/owner/repo/releases?per_page=100&page=1" => Ok(serde_json::to_vec(&first).unwrap()),
            "https://api.github.com/repos/owner/repo/releases?per_page=100&page=2" => Ok(serde_json::to_vec(&second).unwrap()),
            _ => panic!("unexpected URL {url}"),
        }).unwrap();
        assert_eq!(tag, "nightly-2026-12-10-aaaa");
    }

    #[test]
    fn setup_downloads_the_release_of_this_forge() {
        let build = |version: &str, channel: &str| BuildInfo { version: version.into(), git_sha: Some("abc".into()), channel: channel.into(), toolchain: None };
        assert_eq!(setup_release(&build("v0.2.1", "stable"), None), Ok(Request::Tag("v0.2.1".into())));
        assert_eq!(setup_release(&build(NIGHTLY, NIGHTLY), None), Ok(Request::Tag(NIGHTLY.into())));
        // Asked for.
        assert_eq!(setup_release(&build("v0.2.1", "dev"), Some(&Request::Tag("v0.2.0".into()))), Ok(Request::Tag("v0.2.0".into())));
        assert_eq!(setup_release(&build("v0.2.1", "stable"), Some(&Request::Nightly)), Ok(Request::Nightly));
        assert!(setup_release(&build("v0.2.1", "stable"), Some(&Request::Latest)).is_err());
        // None is known to match.
        assert!(setup_release(&build("v0.2.1", "dev"), None).unwrap_err().contains("built from source"));
        assert!(setup_release(&build("v0.2.1", "nix"), None).unwrap_err().contains("Nix"));
        let tag = "nightly-2026-12-19-abc123";
        assert_eq!(setup_release(&build(tag, NIGHTLY), None), Ok(Request::Tag(tag.into())));
        assert!(matches!(Trust::for_tag(tag), Trust::ChecksumOnly));
        assert!(matches!(Trust::for_tag("nightly-preview"), Trust::Signed(_)));
        assert!(matches!(Trust::for_tag("v0.2.1"), Trust::Signed(keys) if keys.len() == 1));
        assert!(matches!(Trust::for_tag(NIGHTLY), Trust::ChecksumOnly));
    }

    /// A release's files for this host, served from memory: what was asked
    /// for is noted.
    #[cfg(unix)]
    struct Release {
        files: std::collections::HashMap<String, Vec<u8>>,
        asked: std::cell::RefCell<Vec<String>>,
    }

    #[cfg(unix)]
    impl Release {
        /// The archive of `tag` as the release workflow packs it, with
        /// `manifest`, and the `SHA256SUMS.txt` that lists it.
        fn new(dir: &Path, tag: &str, manifest: &str) -> (Release, String) {
            let tree = dir.join("tree");
            fs::create_dir_all(tree.join("bin")).unwrap();
            fs::create_dir_all(tree.join("backend/1.99.1")).unwrap();
            fs::write(tree.join(forge_bin()), "#!/bin/sh\n").unwrap();
            fs::write(tree.join("backend").join(PLUGIN), "primary plugin").unwrap();
            fs::write(tree.join("backend/1.99.1").join(PLUGIN), "older plugin").unwrap();
            fs::write(tree.join("manifest.json"), manifest).unwrap();
            let asset = asset_name(tag, crate::wrapper::HOST_TARGET);
            let out = dir.join(&asset);
            let packed = Command::new("tar").arg("-czf").arg(&out).arg("-C").arg(&tree).args(["bin", "backend", "manifest.json"]).status().unwrap();
            assert!(packed.success());
            let archive = fs::read(&out).unwrap();
            let sums = format!("{}  {asset}\n{}  forge-{tag}-other.tar.gz\n", sha256::hex_of(&archive), sha256::hex_of(b"other"));
            let files = [(asset.clone(), archive), (SUMS.to_string(), sums.into_bytes())].into_iter().collect();
            (Release { files, asked: Default::default() }, asset)
        }

        fn fetch(&self, url: &str) -> Result<Vec<u8>, String> {
            let name = url.strip_prefix("https://github.com/o/r/releases/download/").and_then(|rest| rest.split_once('/')).unwrap().1;
            self.asked.borrow_mut().push(name.to_string());
            self.files.get(name).cloned().ok_or_else(|| format!("download failed: {url}: curl: (22) The requested URL returned error: 404"))
        }

        fn sign(&mut self, key: &aws_lc_rs::signature::Ed25519KeyPair) {
            let sig = sshsig::testing::sign(key, &self.files[SUMS], SIGNATURE_NAMESPACE, "sha512");
            self.files.insert(format!("{SUMS}.sig"), sig.into_bytes());
        }

        fn asked(&self) -> Vec<String> {
            self.asked.borrow().clone()
        }
    }

    #[cfg(unix)]
    fn trusting(key: &aws_lc_rs::signature::Ed25519KeyPair) -> Trust {
        Trust::Signed(sshsig::parse_allowed_signers(&sshsig::testing::allowed(key, SIGNER_IDENTITY, "namespaces=\"file\"")))
    }

    /// The staging directories `download_backend` left in `home`.
    #[cfg(unix)]
    fn staged(home: &Path) -> Vec<PathBuf> {
        fs::read_dir(home).unwrap().map(|e| e.unwrap().path()).collect()
    }

    #[cfg(unix)]
    #[test]
    fn a_signed_release_backend_is_downloaded_checked_and_unpacked() {
        if !RELEASE_TARGETS.contains(&crate::wrapper::HOST_TARGET) {
            return;
        }
        let dir = private_tmp::PrivateDir::new("setup-download").unwrap();
        let home = dir.path().join("home");
        store::create_private_dir_all(&home).unwrap();
        let manifest = r#"{"version":"v9.9.9","git_sha":"abc","rustc_toolchain":"1.100.1"}"#;
        let (mut release, asset) = Release::new(dir.path(), "v9.9.9", manifest);
        let key = sshsig::testing::key_pair(11);
        release.sign(&key);
        let got = download_backend(&home, "o/r", "v9.9.9", None, &|url| release.fetch(url), &trusting(&key)).unwrap();
        // The signature first, the archive only once it holds.
        assert_eq!(release.asked(), [SUMS.to_string(), format!("{SUMS}.sig"), asset.clone()]);
        assert!(got.signed && got.asset == asset && got.tag == "v9.9.9");
        assert_eq!(got.toolchain.as_deref(), Some("1.100.1"));
        let rel: Vec<PathBuf> = got.plugins.iter().map(|p| p.strip_prefix(&got.unpacked).unwrap().to_path_buf()).collect();
        assert_eq!(rel, [Path::new("backend").join(PLUGIN), Path::new("backend/1.99.1").join(PLUGIN)]);
        assert_eq!(fs::read_to_string(&got.plugins[0]).unwrap(), "primary plugin");
        assert_eq!(fs::read_to_string(&got.plugins[1]).unwrap(), "older plugin");
        assert_eq!(fs::read_to_string(got.manifest.as_ref().unwrap()).unwrap(), manifest);
        // Setup may load them: no one else can change them.
        for plugin in &got.plugins {
            assert_eq!(crate::front::untrusted_plugin(plugin), None, "{}", plugin.display());
        }
        // In the Forge home until setup is done.
        assert!(got.unpacked.starts_with(&home));
        drop(got);
        assert_eq!(staged(&home), Vec::<PathBuf>::new());
    }

    #[cfg(unix)]
    #[test]
    fn a_release_that_fails_its_checks_is_not_unpacked() {
        if !RELEASE_TARGETS.contains(&crate::wrapper::HOST_TARGET) {
            return;
        }
        let dir = private_tmp::PrivateDir::new("setup-download-bad").unwrap();
        let home = dir.path().join("home");
        store::create_private_dir_all(&home).unwrap();
        let (mut release, asset) = Release::new(dir.path(), "v9.9.9", "{}");
        let key = sshsig::testing::key_pair(12);
        let attempt = |release: &Release, trust: &Trust| {
            release.asked.borrow_mut().clear();
            let err = download_backend(&home, "o/r", "v9.9.9", None, &|url| release.fetch(url), trust).err().expect("refused");
            assert_eq!(staged(&home), Vec::<PathBuf>::new(), "{err}");
            err
        };

        // No signature, or one by another key: the archive is not even downloaded.
        let err = attempt(&release, &trusting(&key));
        assert!(err.contains("has no signature (SHA256SUMS.txt.sig)"), "{err}");
        release.sign(&sshsig::testing::key_pair(13));
        let err = attempt(&release, &trusting(&key));
        assert!(err.contains("not made with the key of"), "{err}");
        assert!(!release.asked().contains(&asset));

        // Sums changed after they were signed.
        release.sign(&key);
        let sums = release.files.get_mut(SUMS).unwrap();
        sums[0] = if sums[0] == b'0' { b'1' } else { b'0' };
        let err = attempt(&release, &trusting(&key));
        assert!(err.contains("BAD signature"), "{err}");
        assert!(!release.asked().contains(&asset));

        // The archive is not the one the signed sums list.
        let mut fresh = Release::new(&dir.path().join("again"), "v9.9.9", "{}").0;
        fresh.files.insert(asset.clone(), b"tampered".to_vec());
        fresh.sign(&key);
        let err = attempt(&fresh, &trusting(&key));
        assert!(err.contains("SHA-256 mismatch"), "{err}");

        // Unsigned nightly: its SHA-256 still holds.
        let err = attempt(&fresh, &Trust::ChecksumOnly);
        assert!(err.contains("SHA-256 mismatch"), "{err}");
        assert!(!fresh.asked().contains(&format!("{SUMS}.sig")));

        // A missing release.
        let empty = Release { files: Default::default(), asked: Default::default() };
        let err = attempt(&empty, &trusting(&key));
        assert!(err.contains("404"), "{err}");
    }

    #[cfg(unix)]
    #[test]
    fn a_nightly_forge_gets_the_backend_of_its_own_commit() {
        if !RELEASE_TARGETS.contains(&crate::wrapper::HOST_TARGET) {
            return;
        }
        let dir = private_tmp::PrivateDir::new("setup-download-nightly").unwrap();
        let home = dir.path().join("home");
        store::create_private_dir_all(&home).unwrap();
        let (release, _) = Release::new(dir.path(), NIGHTLY, r#"{"git_sha":"0123456789abcdef"}"#);
        let get = |sha| download_backend(&home, "o/r", NIGHTLY, sha, &|url| release.fetch(url), &Trust::ChecksumOnly);
        let got = get(Some("0123456789abcdef")).unwrap();
        assert!(!got.signed);
        drop(got);
        let err = get(Some("fedcba9876543210")).err().unwrap();
        assert!(err.contains("now built from 0123456789ab, and this forge from fedcba987654") && err.contains("self-update --nightly"), "{err}");
        assert_eq!(staged(&home), Vec::<PathBuf>::new());
    }

    #[test]
    fn asset_and_urls() {
        assert_eq!(asset_name("v0.1.0", "aarch64-apple-darwin"), "forge-v0.1.0-aarch64-apple-darwin.tar.gz");
        assert_eq!(asset_name(NIGHTLY, "x86_64-unknown-linux-gnu"), "forge-nightly-x86_64-unknown-linux-gnu.tar.gz");
        assert_eq!(
            download_url("o/r", "v0.1.0", "SHA256SUMS.txt"),
            "https://github.com/o/r/releases/download/v0.1.0/SHA256SUMS.txt"
        );
        assert!(RELEASE_TARGETS.iter().all(|t| crate::wrapper::FORGE_TARGETS.contains(t) || crate::wrapper::is_experimental_windows(t)));
        assert!(RELEASE_TARGETS.iter().all(|t| crate::wrapper::host_supported(t)));
    }

    #[test]
    fn the_toolchain_install_includes_clippy_and_rustfmt() {
        let components = |args: &[&str]| -> Vec<String> {
            args.windows(2)
                .filter(|w| w[0] == "--component")
                .map(|w| w[1].to_string())
                .collect()
        };
        let stable = components(&rustup_install_args("1.100.1"));
        assert_eq!(stable, ["llvm-tools", "clippy", "rustfmt"], "{stable:?}");
        let nightly = components(&rustup_install_args("nightly-2026-11-13"));
        assert_eq!(
            nightly,
            ["llvm-tools", "clippy", "rustfmt", "rustc-dev", "rust-src"],
            "{nightly:?}"
        );
    }

    #[test]
    fn latest_redirect_names_the_tag() {
        assert_eq!(tag_from_latest_url("https://github.com/o/r/releases/tag/v0.3.1\n"), Some("v0.3.1".into()));
        assert_eq!(tag_from_latest_url("https://github.com/o/r/releases/tag/v0.3.1?x=1"), Some("v0.3.1".into()));
        // No release: GitHub stays on /releases.
        assert_eq!(tag_from_latest_url("https://github.com/o/r/releases"), None);
        assert_eq!(tag_from_latest_url("https://github.com/o/r/releases/tag/nightly"), None);
        assert_eq!(tag_from_latest_url("https://github.com/o/r/releases/tag/nightly-2026-12-19"), None);
    }

    #[test]
    fn sums_are_parsed_and_checked() {
        let a = sha256::hex_of(b"archive a");
        let b = sha256::hex_of(b"archive b");
        let text = format!("{a}  forge-v0.1.0-aarch64-apple-darwin.tar.gz\r\n\n{} *b.tar.gz\n", b.to_uppercase());
        let sums = parse_sums(&text).unwrap();
        assert_eq!(sums, vec![(a.clone(), "forge-v0.1.0-aarch64-apple-darwin.tar.gz".into()), (b.clone(), "b.tar.gz".into())]);
        assert_eq!(expected_sum(&text, "b.tar.gz"), Ok(b));
        assert!(verify(b"archive a", &text, "forge-v0.1.0-aarch64-apple-darwin.tar.gz").is_ok());
        assert!(verify(b"archive b", &text, "b.tar.gz").is_ok());
        let err = verify(b"tampered", &text, "b.tar.gz").unwrap_err();
        assert!(err.contains("mismatch"), "{err}");
        assert!(verify(b"archive a", &text, "missing.tar.gz").unwrap_err().contains("does not list"));
        assert!(parse_sums("abc  x.tar.gz").is_err());
        assert!(parse_sums(&a).is_err());
        let twice = format!("{a}  x\n{a}  x\n");
        assert!(expected_sum(&twice, "x").unwrap_err().contains("twice"));
    }

    #[test]
    fn toolchain_and_build_info() {
        let toml = "# channel = \"old\"\n[toolchain]\nchannel = \"nightly-2026-11-13\"\ncomponents = []\n";
        assert_eq!(toolchain_channel(toml).as_deref(), Some("nightly-2026-11-13"));
        assert_eq!(toolchain_channel("[toolchain]\n"), None);
        let info = BuildInfo::current();
        assert!(info.version.starts_with('v') || nightly_date(&info.version).is_some());
        assert!(info.toolchain.is_some());
        let desc = info.describe();
        assert!(desc.starts_with("forge "));
        assert_eq!(desc.lines().next(), Some(info.headline().as_str()));
        let full = BuildInfo { version: "v0.2.0".into(), git_sha: Some("0123456789abcdef".into()), channel: "stable".into(), toolchain: None };
        assert_eq!(full.headline(), "forge v0.2.0 (0123456789ab, stable channel)");
        let dev = BuildInfo { git_sha: None, channel: "dev".into(), ..full };
        assert_eq!(dev.headline(), "forge v0.2.0 (dev channel)");
        assert_eq!(STABLE_TOOLCHAIN, "1.101.0");
        assert!(desc.contains("1.101.0, 1.100.1, 1.99.1"), "{desc}");
        assert_eq!(manifest_sha(r#"{"version":"nightly","git_sha":"abc123"}"#).as_deref(), Some("abc123"));
    }

    #[test]
    fn up_to_date_compares_channel_and_version() {
        let mut cur = BuildInfo { version: "v0.1.0".into(), git_sha: Some("abc".into()), channel: "stable".into(), toolchain: None };
        assert!(up_to_date(&cur, &Request::Latest, "v0.1.0", None));
        assert!(!up_to_date(&cur, &Request::Latest, "v0.2.0", None));
        assert!(!up_to_date(&cur, &Request::Nightly, NIGHTLY, Some("abc")));
        cur.channel = "dev".into();
        assert!(!up_to_date(&cur, &Request::Tag("v0.1.0".into()), "v0.1.0", None));
        cur.channel = NIGHTLY.into();
        cur.version = NIGHTLY.into();
        assert!(up_to_date(&cur, &Request::Nightly, NIGHTLY, Some("abc")));
        assert!(!up_to_date(&cur, &Request::Nightly, NIGHTLY, Some("def")));
        assert!(!up_to_date(&cur, &Request::Nightly, NIGHTLY, None));
        cur.version = "nightly-2026-12-18".into();
        assert!(up_to_date(&cur, &Request::Nightly, "nightly-2026-12-19", Some("abc")));
        let pin = Request::Tag(cur.version.clone());
        assert!(up_to_date(&cur, &pin, &cur.version, None));
        assert!(!up_to_date(&cur, &pin, "nightly-2026-12-19", None));
    }

    #[test]
    fn a_failed_restore_preserves_the_backup_and_continues() {
        let home = private_tmp::PrivateDir::new("update-restore").unwrap();
        let backups = private_tmp::PrivateDir::new_in(home.path(), BACKUP_TAG).unwrap();
        let saved = backups.path().join("old-1");
        fs::write(&saved, "original").unwrap();
        let blocked = home.path().join("blocked");
        fs::create_dir(&blocked).unwrap();
        fs::write(blocked.join("entry"), "").unwrap();
        let new_file = home.path().join("new-file");
        fs::write(&new_file, "").unwrap();
        let error = restore_files("update failed".into(), &[(&new_file, None), (&blocked, Some(saved.clone()))], backups);
        assert!(!new_file.exists());
        // The backup left the directory old backups are removed from, for
        // one they are not.
        assert!(!saved.exists());
        let kept: Vec<PathBuf> = fs::read_dir(home.path()).unwrap().map(|e| e.unwrap().path()).filter(|p| p.is_dir() && *p != blocked).collect();
        assert_eq!(kept.len(), 1, "{kept:?}");
        let name = kept[0].file_name().unwrap().to_str().unwrap();
        assert!(name.starts_with(&format!("forge-{RECOVERY_TAG}-")) && !name.starts_with(&format!("forge-{BACKUP_TAG}-")), "{name}");
        let saved = kept[0].join("old-1");
        assert_eq!(fs::read_to_string(&saved).unwrap(), "original");
        assert!(error.contains(saved.to_string_lossy().as_ref()), "{error}");
        assert!(error.contains(&format!("backups kept in {}", kept[0].display())), "{error}");
    }

    #[test]
    fn updates_wait_for_the_lock_file() {
        let root = store::test_dir("self-update-lock");
        let (stage, dest) = (root.join("stage"), root.join("dest"));
        fs::create_dir_all(&stage).unwrap();
        // PrivateDir rejects a group-writable staging parent, whatever the umask.
        #[cfg(unix)]
        fs::set_permissions(&stage, std::os::unix::fs::PermissionsExt::from_mode(0o700)).unwrap();
        fs::create_dir_all(&dest).unwrap();
        let file = dest.join("forge");
        fs::write(&file, "old").unwrap();
        fs::write(stage.join("new"), "new").unwrap();
        // Another update holds the lock.
        let held = fs::File::options().read(true).write(true).create(true).truncate(false).open(stage.join(LOCK_FILE)).unwrap();
        held.lock().unwrap();
        let update = {
            let (stage, file) = (stage.clone(), file.clone());
            std::thread::spawn(move || replace_files_atomically(&stage, &[(Some(stage.join("new")), file)]))
        };
        std::thread::sleep(std::time::Duration::from_millis(300));
        assert_eq!(fs::read_to_string(&file).unwrap(), "old");
        held.unlock().unwrap();
        update.join().unwrap().unwrap();
        assert_eq!(fs::read_to_string(&file).unwrap(), "new");
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    #[cfg(windows)]
    fn running_executables_are_replaced_and_restored() {
        let root = store::test_dir("self-update-running");
        let (stage, dest) = (root.join("stage"), root.join("dest"));
        fs::create_dir_all(&stage).unwrap();
        fs::create_dir_all(dest.join("bin")).unwrap();
        // A running copy of cmd.exe stands for the forge.exe doing the update.
        let exe = dest.join("bin").join("forge.exe");
        let system = std::env::var_os("SystemRoot").map(PathBuf::from).unwrap_or_else(|| PathBuf::from(r"C:\Windows"));
        fs::copy(system.join("System32").join("cmd.exe"), &exe).unwrap();
        let mut child = Command::new(&exe)
            .args(["/c", "ping", "-n", "30", "127.0.0.1"])
            .stdout(std::process::Stdio::null())
            .spawn()
            .unwrap();
        std::thread::sleep(std::time::Duration::from_millis(300));
        assert!(fs::rename(stage.join("missing"), &exe).is_err());
        let old_len = fs::metadata(&exe).unwrap().len();

        // A later failure (a directory in the way) puts the running one back.
        let blocked = dest.join("blocked");
        fs::create_dir_all(blocked.join("keep")).unwrap();
        fs::write(stage.join("new"), "new forge").unwrap();
        fs::write(stage.join("other"), "x").unwrap();
        let err = replace_files_atomically(&stage, &[(Some(stage.join("new")), exe.clone()), (Some(stage.join("other")), blocked.clone())]);
        assert!(err.is_err());
        assert_eq!(fs::metadata(&exe).unwrap().len(), old_len);

        // Replacing it while it runs succeeds.
        replace_files_atomically(&stage, &[(Some(stage.join("new")), exe.clone())]).unwrap();
        assert_eq!(fs::read_to_string(&exe).unwrap(), "new forge");
        child.kill().ok();
        child.wait().ok();
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn atomic_swap_replaces_and_rolls_back_on_failure() {
        let root = store::test_dir("self-update-atomic");
        let stage = root.join("stage");
        let dest = root.join("dest");
        fs::create_dir_all(stage.join("new")).unwrap();
        // PrivateDir rejects a group-writable staging parent, whatever the umask.
        #[cfg(unix)]
        fs::set_permissions(&stage, std::os::unix::fs::PermissionsExt::from_mode(0o700)).unwrap();
        fs::create_dir_all(&dest).unwrap();

        let existing = dest.join("existing");
        let brand_new = dest.join("brand-new");
        let blocked = dest.join("blocked");
        fs::write(&existing, "old-existing").unwrap();
        // A non-empty directory cannot be replaced by renaming a file over it.
        fs::create_dir_all(&blocked).unwrap();
        fs::write(blocked.join("keep"), "stay").unwrap();

        let s1 = stage.join("new/1");
        let s2 = stage.join("new/2");
        let s3 = stage.join("new/3");
        fs::write(&s1, "new-existing").unwrap();
        fs::write(&s2, "new-file").unwrap();
        fs::write(&s3, "wont-land").unwrap();

        let manifest = dest.join("manifest.json");
        fs::write(&manifest, "old-manifest").unwrap();
        let err = replace_files_atomically(
            &stage,
            &[(Some(s1), existing.clone()), (Some(s2), brand_new.clone()), (None, manifest.clone()), (Some(s3), blocked.clone())],
        );
        assert!(err.is_err());
        // Earlier swaps were rolled back: existing restored, newly created removed.
        assert_eq!(fs::read_to_string(&existing).unwrap(), "old-existing");
        assert!(!brand_new.exists());
        assert!(blocked.is_dir());
        assert_eq!(fs::read_to_string(&manifest).unwrap(), "old-manifest");

        // The last source disappeared after preparation. Undo the replacement,
        // the newly installed file, and the manifest removal.
        fs::write(stage.join("new/1"), "new-existing").unwrap();
        fs::write(stage.join("new/2"), "new-file").unwrap();
        let err = replace_files_atomically(&stage, &[
            (Some(stage.join("new/1")), existing.clone()),
            (Some(stage.join("new/2")), brand_new.clone()),
            (None, manifest.clone()),
            (None, dest.join("already-absent")),
            (Some(stage.join("new/missing")), dest.join("missing")),
        ]);
        assert!(err.is_err());
        assert!(!err.unwrap_err().contains("could not restore"));
        assert_eq!(fs::read_to_string(&existing).unwrap(), "old-existing");
        assert!(!brand_new.exists());
        assert_eq!(fs::read_to_string(&manifest).unwrap(), "old-manifest");

        // Happy path: all files land cleanly and stale manifest is removed.
        let ok1 = stage.join("new/ok1");
        let ok2 = stage.join("new/ok2");
        fs::write(&ok1, "v2-existing").unwrap();
        fs::write(&ok2, "v2-brand-new").unwrap();
        replace_files_atomically(&stage, &[(Some(ok1), existing.clone()), (Some(ok2), brand_new.clone()), (None, manifest.clone())]).unwrap();
        assert!(!manifest.exists());
        replace_files_atomically(&stage, &[(None, manifest)]).unwrap();
        assert_eq!(fs::read_to_string(&existing).unwrap(), "v2-existing");
        assert_eq!(fs::read_to_string(&brand_new).unwrap(), "v2-brand-new");

        let _ = fs::remove_dir_all(root);
    }

    #[test]
    fn bin_name_validation_accepts_safe_names_and_rejects_unsafe_ones() {
        for good in ["forge", "Forge", "FORGE", "rforge", "RForge", "forge-rust", "forge_2.0", "a.b-c_1", "com0", "com10"] {
            assert!(valid_bin_name(good), "expected valid: {good}");
        }
        assert_eq!(normalize_bin_stem("Forge").as_deref(), Some("forge"));
        assert_eq!(normalize_bin_stem("FORGE").as_deref(), Some("forge"));
        assert_eq!(normalize_bin_stem("forge-rust").as_deref(), Some("forge-rust"));

        for bad in [
            "", ".", "..", ".hidden", ".exe", "-f", "--nightly", "_leading",
            "../evil", "foo/bar", "foo\\bar", "foo bar", "foo\tbar", "foo\nbar", "a;b", "a$b",
            // Reserved compiler drivers and Rust tools (case-insensitive, with or without .exe).
            "cc", "CC", "cc.exe", "c++", "gcc", "GCC", "gcc.exe", "g++", "clang", "CLANG", "clang++",
            "ld", "LD", "lld", "LLD.exe", "cargo", "CARGO", "cargo.exe", "rustc", "RUSTC.EXE", "rustup", "RustUp",
            // Windows reserved device names (case-insensitive, with or without .exe).
            "con", "CON", "con.exe", "prn", "PRN.exe", "aux", "AUX", "nul", "NUL.EXE",
            "com1", "COM5", "com9", "com3.exe", "lpt1", "LPT4", "lpt9", "LPT9.exe",
        ] {
            assert!(!valid_bin_name(bad), "expected invalid: {bad:?}");
        }
    }

    #[test]
    fn installed_bin_name_detects_default_alias_and_custom_layouts() {
        let root = store::test_dir("bin-name-resolve");
        let fresh = root.join("fresh");
        fs::create_dir_all(&fresh).unwrap();
        assert_eq!(
            installed_bin_name_for(&fresh, Some(Path::new("/opt/bin/forge")), Some(Path::new("forge"))),
            "forge"
        );
        // Case-insensitive `Forge`/`FORGE` normalizes to default `forge` on all platforms.
        assert_eq!(
            installed_bin_name_for(&fresh, Some(Path::new("/opt/bin/Forge")), Some(Path::new("Forge"))),
            "forge"
        );
        assert_eq!(
            installed_bin_name_for(&fresh, Some(Path::new("/opt/bin/FORGE")), Some(Path::new("FORGE"))),
            "forge"
        );
        // Fresh home invoked via a custom binary name or external symlink preserves that name.
        assert_eq!(
            installed_bin_name_for(&fresh, Some(Path::new("/opt/bin/forge-rust")), Some(Path::new("/opt/bin/forge-rust"))),
            "forge-rust"
        );
        assert_eq!(
            installed_bin_name_for(&fresh, Some(Path::new("/opt/bin/forge")), Some(Path::new("/opt/bin/rforge"))),
            "rforge"
        );

        // Default install (`bin/forge` + `bin/rforge -> forge`): both invocations resolve to `forge`.
        let default_home = root.join("default");
        let default_bin_dir = default_home.join("bin");
        fs::create_dir_all(&default_bin_dir).unwrap();
        let default_exe = default_bin_dir.join(bin_file_name("forge"));
        fs::write(&default_exe, "exe").unwrap();
        #[cfg(unix)]
        {
            let alias = default_bin_dir.join("rforge");
            std::os::unix::fs::symlink("forge", &alias).unwrap();
            assert_eq!(installed_bin_name_for(&default_home, Some(&alias), Some(&alias)), "forge");
        }
        assert_eq!(installed_bin_name_for(&default_home, Some(&default_exe), Some(&default_exe)), "forge");

        // Recorded `bin-name` takes precedence.
        let custom_home = root.join("custom");
        fs::create_dir_all(custom_home.join("bin")).unwrap();
        write_recorded_bin_name(&custom_home, "forge-rust").unwrap();
        assert_eq!(
            installed_bin_name_for(&custom_home, Some(Path::new("/other/forge")), Some(Path::new("forge"))),
            "forge-rust"
        );

        // Unrecorded custom binary in `$FORGE_HOME/bin` (no `bin/forge`) is detected.
        let manual_home = root.join("manual");
        let manual_bin_dir = manual_home.join("bin");
        fs::create_dir_all(&manual_bin_dir).unwrap();
        let manual_exe = manual_bin_dir.join(bin_file_name("forge-rust"));
        fs::write(&manual_exe, "exe").unwrap();
        assert_eq!(installed_bin_name_for(&manual_home, Some(&manual_exe), Some(&manual_exe)), "forge-rust");
        assert_eq!(
            installed_bin_name_for(&manual_home, Some(Path::new("/other/forge")), Some(Path::new("forge"))),
            "forge-rust"
        );

        // Invalid or symlinked `bin-name` metadata is ignored.
        let bad_home = root.join("bad");
        fs::create_dir_all(&bad_home).unwrap();
        fs::write(bad_home.join(BIN_NAME_FILE), "../evil\n").unwrap();
        assert_eq!(read_recorded_bin_name(&bad_home), None);
        #[cfg(unix)]
        {
            let target = root.join("outside-name");
            fs::write(&target, "forge-rust\n").unwrap();
            let sym_home = root.join("sym");
            fs::create_dir_all(&sym_home).unwrap();
            std::os::unix::fs::symlink(&target, sym_home.join(BIN_NAME_FILE)).unwrap();
            assert_eq!(read_recorded_bin_name(&sym_home), None);
        }

        let _ = fs::remove_dir_all(root);
    }

    #[test]
    fn stage_binary_swaps_preserves_default_alias_and_custom_name() {
        let root = store::test_dir("stage-bin-swaps");

        // 1. Default install updates `bin/forge`, ensures `bin/rforge` alias, and rolls back cleanly.
        let default_home = root.join("default-home");
        let default_prepared = root.join("default-prepared");
        store::create_private_dir_all(&default_home).unwrap();
        fs::create_dir_all(default_prepared.join("bin")).unwrap();
        fs::write(default_prepared.join(forge_bin()), "new-default-bin").unwrap();
        let mut swaps = Vec::new();
        stage_binary_swaps(&default_home, &default_prepared, DEFAULT_BIN_NAME, &mut swaps).unwrap();
        replace_files_atomically(&default_home, &swaps).unwrap();
        assert_eq!(fs::read_to_string(default_home.join(forge_bin())).unwrap(), "new-default-bin");
        #[cfg(unix)]
        assert_eq!(fs::read_link(default_home.join("bin/rforge")).unwrap(), Path::new("forge"));
        #[cfg(windows)]
        assert_eq!(fs::read_to_string(default_home.join("bin/rforge.exe")).unwrap(), "new-default-bin");

        // Rollback preserves previous `rforge` symlink when a later swap fails.
        #[cfg(unix)]
        {
            let fail_prepared = root.join("fail-prepared");
            fs::create_dir_all(fail_prepared.join("bin")).unwrap();
            fs::write(fail_prepared.join(forge_bin()), "broken-release").unwrap();
            let blocked = default_home.join("blocked");
            fs::create_dir_all(&blocked).unwrap();
            fs::write(blocked.join("keep"), "stay").unwrap();
            let mut fail_swaps = Vec::new();
            stage_binary_swaps(&default_home, &fail_prepared, DEFAULT_BIN_NAME, &mut fail_swaps).unwrap();
            let dummy = fail_prepared.join("dummy");
            fs::write(&dummy, "x").unwrap();
            fail_swaps.push((Some(dummy), blocked));
            assert!(replace_files_atomically(&default_home, &fail_swaps).is_err());
            assert_eq!(fs::read_to_string(default_home.join(forge_bin())).unwrap(), "new-default-bin");
            assert_eq!(fs::read_link(default_home.join("bin/rforge")).unwrap(), Path::new("forge"));
        }

        // 2. Custom install (`forge-rust`) updates only `bin/forge-rust` and never creates `bin/forge`.
        let custom_home = root.join("custom-home");
        let custom_prepared = root.join("custom-prepared");
        store::create_private_dir_all(&custom_home).unwrap();
        fs::create_dir_all(custom_prepared.join("bin")).unwrap();
        fs::write(custom_prepared.join(forge_bin()), "new-custom-bin").unwrap();
        let mut custom_swaps = Vec::new();
        stage_binary_swaps(&custom_home, &custom_prepared, "forge-rust", &mut custom_swaps).unwrap();
        replace_files_atomically(&custom_home, &custom_swaps).unwrap();
        assert_eq!(
            fs::read_to_string(custom_home.join("bin").join(bin_file_name("forge-rust"))).unwrap(),
            "new-custom-bin"
        );
        assert_eq!(read_recorded_bin_name(&custom_home).as_deref(), Some("forge-rust"));
        assert!(!custom_home.join(forge_bin()).exists());
        assert!(!custom_home.join("bin").join(bin_file_name(ALIAS_BIN_NAME)).exists());

        // 3. Case-insensitive `Forge` behaves identically to default install (`bin/forge` + `bin/rforge`).
        let case_home = root.join("case-home");
        let case_prepared = root.join("case-prepared");
        store::create_private_dir_all(&case_home).unwrap();
        fs::create_dir_all(case_prepared.join("bin")).unwrap();
        fs::write(case_prepared.join(forge_bin()), "case-default-bin").unwrap();
        let mut case_swaps = Vec::new();
        stage_binary_swaps(&case_home, &case_prepared, "Forge", &mut case_swaps).unwrap();
        replace_files_atomically(&case_home, &case_swaps).unwrap();
        assert_eq!(fs::read_to_string(case_home.join(forge_bin())).unwrap(), "case-default-bin");
        assert!(!case_home.join(BIN_NAME_FILE).exists());
        #[cfg(unix)]
        assert_eq!(fs::read_link(case_home.join("bin/rforge")).unwrap(), Path::new("forge"));
        #[cfg(windows)]
        assert_eq!(fs::read_to_string(case_home.join("bin/rforge.exe")).unwrap(), "case-default-bin");

        let _ = fs::remove_dir_all(root);
    }
}
