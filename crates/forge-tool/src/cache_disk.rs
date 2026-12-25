//! Local incremental sessions are independent of the shared store's pack LRU.
//! Only the wrapper's successful publications carry a receipt. A directory
//! name, Cargo.toml, Git worktree record or store hit alone grants no authority.

use crate::store::{self, human};
use crate::{front, trust::Writers};
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::ffi::{CString, OsStr};
use std::fs::{self, File, Metadata, TryLockError};
use std::io::{self, ErrorKind};
use std::os::fd::{AsRawFd, FromRawFd};
use std::os::unix::ffi::OsStrExt;
use std::os::unix::fs::MetadataExt;
use std::path::{Component, Path, PathBuf};
use std::process::Command;
use std::time::{Duration, Instant, SystemTime};

const HELP: &str = "usage: forge cache doctor [--workspace DIR]... [--max-size N[K|M|G]]
                          [--workspace-max-size N[K|M|G]] [--dry-run | --apply]

Inspect the current Cargo workspace or the specified workspace roots.
Every value can also follow an equals sign, as in --workspace=DIR.
--max-size limits logical incremental bytes across the selected workspaces.
--workspace-max-size limits each workspace first. Both limits default to off.
Only --apply with an explicit limit removes eligible Forge sessions.
Shared stores and stale Git worktrees are always report-only.";

#[derive(Default)]
struct Options {
    roots: Vec<PathBuf>,
    global: Option<u64>,
    each: Option<u64>,
    apply: bool,
}

fn parse(args: &[String]) -> Option<Options> {
    let (cmd, args) = args.split_first()?;
    if cmd != "doctor" {
        return None;
    }
    let mut opts = Options::default();
    let mut mode = None;
    let mut args = args.iter();
    while let Some(arg) = args.next() {
        let (flag, inline) = match arg.split_once('=') {
            Some((flag @ ("--workspace" | "--max-size" | "--workspace-max-size"), value)) => {
                (flag, Some(value))
            }
            _ => (arg.as_str(), None),
        };
        match flag {
            "--apply" | "--dry-run" if mode.is_none() => mode = Some(arg == "--apply"),
            "--workspace" => {
                // A separate value that looks like an option is a missing
                // value. `--workspace=-dir` cannot be mistaken for one.
                let root = match inline {
                    Some(root) => root,
                    None => args.next().filter(|root| !root.starts_with('-'))?,
                };
                if root.is_empty() {
                    return None;
                }
                opts.roots.push(root.into());
            }
            "--max-size" if opts.global.is_none() => {
                opts.global = Some(store::parse_size(
                    inline.or_else(|| args.next().map(String::as_str))?,
                )?)
            }
            "--workspace-max-size" if opts.each.is_none() => {
                opts.each = Some(store::parse_size(
                    inline.or_else(|| args.next().map(String::as_str))?,
                )?)
            }
            _ => return None,
        }
    }
    opts.apply = mode.unwrap_or(false);
    (!opts.apply || opts.global.is_some() || opts.each.is_some()).then_some(opts)
}

pub fn cmd(args: &[String]) -> i32 {
    if args.iter().any(|a| a == "-h" || a == "--help") {
        println!("{HELP}");
        return 0;
    }
    let Some(opts) = parse(args) else {
        eprintln!("{HELP}");
        return 2;
    };
    // Finding the project's Cargo can go through rustup, which would download
    // a missing toolchain. A report must not do that. Versions before 1.28
    // ignore the first variable, so leave them nowhere to download from.
    // SAFETY: nothing has started a thread yet.
    unsafe {
        std::env::set_var("RUSTUP_AUTO_INSTALL", "0");
        std::env::set_var("RUSTUP_DIST_SERVER", "file:///dev/null/no-installs");
    }
    match doctor(opts) {
        Ok(()) => 0,
        Err(e) => {
            eprintln!("forge cache doctor: {e}");
            1
        }
    }
}

type Id = (u64, u64);
fn id(md: &Metadata) -> Id {
    (md.dev(), md.ino())
}

#[derive(Default, Debug)]
struct Usage {
    logical: u64,
    allocated: u64,
    skipped: u64,
}

fn at(path: &Path, err: io::Error) -> io::Error {
    io::Error::new(err.kind(), format!("{}: {err}", path.display()))
}

// The shared store can be collected while reporting, and a busy profile is
// deliberately measured without blocking the build. Missing entries are a
// normal race. All other failures must identify the path.
fn present<T>(path: &Path, result: io::Result<T>) -> io::Result<Option<T>> {
    match result {
        Ok(value) => Ok(Some(value)),
        Err(e) if e.kind() == ErrorKind::NotFound => Ok(None),
        Err(e) => Err(at(path, e)),
    }
}

fn entries(path: &Path) -> io::Result<impl Iterator<Item = io::Result<fs::DirEntry>> + '_> {
    Ok(present(path, fs::read_dir(path))?
        .into_iter()
        .flatten()
        .filter_map(|entry| present(path, entry).transpose()))
}

#[derive(Clone, Default)]
struct Seen {
    inodes: HashSet<Id>,
    repeated: HashSet<Id>,
}

// Deduplicate hard links across the entire invocation. st_blocks can include
// shared CoW extents, and says nothing about space pinned by snapshots.
fn measure(dir: &Path, depth: u8, seen: &mut Seen, usage: &mut Usage) -> io::Result<()> {
    let Some(root) = present(dir, fs::symlink_metadata(dir))? else {
        usage.skipped += 1;
        return Ok(());
    };
    if !root.is_dir() {
        return Err(at(dir, invalid("expected a real cache directory")));
    }
    if !seen.inodes.insert(id(&root)) {
        return Ok(());
    }
    for entry in entries(dir)? {
        let entry = entry?;
        let Some(md) = present(&entry.path(), entry.metadata())? else {
            usage.skipped += 1;
            continue;
        };
        if md.is_dir() && depth > 0 {
            measure(&entry.path(), depth - 1, seen, usage)?;
        } else if md.is_file() {
            if md.nlink() > 1 && !seen.inodes.insert(id(&md)) {
                seen.repeated.insert(id(&md));
            } else {
                usage.logical = usage.logical.saturating_add(md.len());
                usage.allocated = usage
                    .allocated
                    .saturating_add(md.blocks().saturating_mul(512));
            }
        } else {
            usage.skipped += 1;
        }
    }
    Ok(())
}

fn available(path: &Path) -> Option<u64> {
    let parent = path.ancestors().find(|p| p.exists())?;
    let name = CString::new(parent.as_os_str().as_bytes()).ok()?;
    let mut stat = std::mem::MaybeUninit::uninit();
    // SAFETY: name is terminated and stat is writable, initialized on success.
    let stat = unsafe {
        if libc::statvfs(name.as_ptr(), stat.as_mut_ptr()) != 0 {
            return None;
        }
        stat.assume_init()
    };
    u64::try_from(u128::from(stat.f_bavail) * u128::from(stat.f_frsize)).ok()
}

fn report(label: &str, path: &Path, usage: &Usage) {
    println!(
        "{label} {}: {} logical, {} allocated (estimate), {} available, {} skipped entries",
        path.display(),
        human(usage.logical),
        human(usage.allocated),
        available(path)
            .map(human)
            .unwrap_or_else(|| "unknown".into()),
        usage.skipped
    );
}

// Git's list is diagnostic only. Never use a path from it as a scan or GC root.
fn stale_worktrees(data: &[u8]) -> Vec<PathBuf> {
    let mut path = None;
    let mut stale = Vec::new();
    for field in data.split(|&b| b == 0) {
        if let Some(name) = field.strip_prefix(b"worktree ") {
            path = Some(PathBuf::from(OsStr::from_bytes(name)));
        } else if field.is_empty() {
            path = None;
        } else if (field == b"prunable" || field.starts_with(b"prunable "))
            && let Some(p) = path.take()
        {
            stale.push(p);
        }
    }
    stale
}

fn worktrees(root: &Path) -> Vec<PathBuf> {
    let mut git = Command::new("git");
    for var in [
        "GIT_DIR",
        "GIT_WORK_TREE",
        "GIT_COMMON_DIR",
        "GIT_INDEX_FILE",
        "GIT_PREFIX",
        "GIT_OBJECT_DIRECTORY",
    ] {
        git.env_remove(var);
    }
    match git
        .current_dir(root)
        .args(["worktree", "list", "--porcelain", "-z"])
        .output()
    {
        Ok(out) if out.status.success() => stale_worktrees(&out.stdout),
        _ => {
            println!("{}: Git worktree status unavailable", root.display());
            Vec::new()
        }
    }
}

fn invalid(reason: &str) -> io::Error {
    io::Error::other(reason)
}

fn real_dir(path: &Path) -> io::Result<bool> {
    match fs::symlink_metadata(path) {
        Ok(md) if md.is_dir() => Ok(true),
        Ok(_) => Err(invalid(&format!(
            "{} is linked or not a directory",
            path.display()
        ))),
        Err(e) if e.kind() == ErrorKind::NotFound => Ok(false),
        Err(e) => Err(at(path, e)),
    }
}

fn check_target(root: &Path) -> io::Result<()> {
    if [
        "CARGO_TARGET_DIR",
        "CARGO_BUILD_TARGET_DIR",
        "CARGO_BUILD_BUILD_DIR",
    ]
    .iter()
    .any(|k| std::env::var_os(k).is_some_and(|s| !s.is_empty()))
        || front::cargo_config_sets_target_or_build_dir(root)
    {
        return Err(invalid(
            "external or uncertain Cargo target/build directory",
        ));
    }
    Ok(())
}

// Only Cargo knows about excluded packages, `package.workspace` and members
// that a manifest forgot. A guess could report or clean another workspace.
fn workspace_root(dir: &Path) -> io::Result<PathBuf> {
    front::cargo_workspace_root(dir).map_err(|e| {
        invalid(&format!(
            "cannot determine the Cargo workspace of {}: {e}",
            dir.display()
        ))
    })
}

fn roots(paths: &[PathBuf]) -> io::Result<BTreeSet<PathBuf>> {
    let mut roots = BTreeSet::new();
    if paths.is_empty() {
        let cwd = std::env::current_dir()?;
        check_target(&cwd)?;
        roots.insert(workspace_root(&cwd)?);
    }
    for path in paths {
        let abs = std::path::absolute(path)?;
        if path.components().any(|c| c == Component::ParentDir) || abs.canonicalize()? != abs {
            return Err(invalid("use a real workspace root without links or '..'"));
        }
        let root = workspace_root(&abs)?;
        if root != abs {
            return Err(invalid(&format!(
                "{} is not a workspace root; its workspace is {}",
                abs.display(),
                root.display()
            )));
        }
        roots.insert(abs);
    }
    for root in &roots {
        let manifest = root.join("Cargo.toml");
        if !fs::symlink_metadata(&manifest)?.is_file()
            || !front::read_manifest(root)
                .is_some_and(|d| d.contains_key("workspace") || d.contains_key("package"))
        {
            return Err(invalid(&format!("invalid workspace {}", root.display())));
        }
        check_target(root)?;
        real_dir(&root.join("target"))?;
    }
    Ok(roots)
}

fn profiles(target: &Path) -> io::Result<Vec<PathBuf>> {
    let mut result = Vec::new();
    if real_dir(target)? {
        for entry in entries(target)? {
            let entry = entry?;
            if !present(&entry.path(), entry.file_type())?.is_some_and(|t| t.is_dir()) {
                continue;
            }
            let dir = entry.path();
            if real_dir(&dir.join("incremental"))? {
                result.push(dir);
                continue;
            }
            for child in entries(&dir)? {
                let child = child?;
                if present(&child.path(), child.file_type())?.is_some_and(|t| t.is_dir())
                    && real_dir(&child.path().join("incremental"))?
                {
                    result.push(child.path());
                }
            }
        }
    }
    result.sort();
    Ok(result)
}

// All mutations use single components relative to pinned directories. Never
// re-resolve a path from the report for recursive removal.
fn component(name: &OsStr) -> io::Result<CString> {
    if name.is_empty() || name == "." || name == ".." || name.as_bytes().contains(&b'/') {
        return Err(invalid("invalid path component"));
    }
    CString::new(name.as_bytes()).map_err(io::Error::other)
}

fn open_at(parent: &File, name: &OsStr, flags: i32) -> io::Result<File> {
    let name = component(name)?;
    let flags = flags | libc::O_NOFOLLOW | libc::O_CLOEXEC | libc::O_NONBLOCK;
    // SAFETY: parent stays open, name is terminated, no O_CREAT.
    let fd = unsafe { libc::openat(parent.as_raw_fd(), name.as_ptr(), flags) };
    if fd < 0 {
        return Err(io::Error::last_os_error());
    }
    // SAFETY: openat returned a new descriptor.
    Ok(unsafe { File::from_raw_fd(fd) })
}

fn owned(md: &Metadata) -> bool {
    let writers = Writers::current();
    md.uid() == writers.euid && !writers.others_can_write(md.mode(), md.gid())
}

fn directory(path: &Path) -> io::Result<File> {
    let mut dir = File::open("/")?;
    let mut current = PathBuf::from("/");
    for part in path
        .strip_prefix("/")
        .map_err(io::Error::other)?
        .components()
    {
        let Component::Normal(name) = part else {
            return Err(invalid("invalid directory"));
        };
        dir = open_at(&dir, name, libc::O_DIRECTORY)?;
        let md = dir.metadata()?;
        let writers = Writers::current();
        current.push(name);
        if !writers.owner(&current, md.uid())
            || (writers.others_can_write(md.mode(), md.gid()) && md.mode() & 0o1000 == 0)
        {
            return Err(invalid("untrusted directory"));
        }
    }
    Ok(dir)
}

fn lock(parent: &File, name: &str) -> io::Result<File> {
    let file = open_at(parent, OsStr::new(name), libc::O_RDWR)?;
    let md = file.metadata()?;
    if !md.is_file() || md.nlink() != 1 || !owned(&md) {
        return Err(invalid("unsafe lock"));
    }
    file.try_lock().map_err(io::Error::from)?;
    // On Linux flock and POSIX byte-range locks are independent. Require
    // both, from offset zero to EOF. macOS already arbitrates between them.
    #[cfg(target_os = "linux")]
    // SAFETY: file is an open, writable descriptor at offset zero.
    if unsafe { libc::lockf(file.as_raw_fd(), libc::F_TLOCK, 0) } != 0 {
        return Err(io::Error::last_os_error());
    }
    Ok(file)
}

const CARGO_LOCKS: [&str; 3] = [".cargo-lock", ".cargo-build-lock", ".cargo-artifact-lock"];

fn cargo_locks(root: &Path, profile: &Path) -> io::Result<Vec<(PathBuf, File)>> {
    let mut held = Vec::new();
    let mut build_lock = false;
    for path in profile.ancestors().take_while(|p| *p != root) {
        let dir = directory(path)?;
        if !owned(&dir.metadata()?) {
            return Err(invalid("unsafe target"));
        }
        for name in CARGO_LOCKS {
            match lock(&dir, name) {
                Ok(file) => {
                    build_lock |= path == profile && name != ".cargo-artifact-lock";
                    held.push((path.join(name), file));
                }
                Err(e) if e.kind() == ErrorKind::NotFound => {}
                Err(e) => return Err(e),
            }
        }
    }
    if !build_lock {
        return Err(invalid("missing Cargo profile lock"));
    }
    Ok(held)
}

fn lock_name(path: &Path) -> Option<String> {
    let name = path.file_name()?.to_str()?;
    let fields = name.strip_prefix("s-")?.split('-').collect::<Vec<_>>();
    if fields.len() != 3
        || fields.iter().any(|s| {
            s.is_empty()
                || !s
                    .bytes()
                    .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit())
        })
    {
        return None;
    }
    store::incremental_session_lock_name(name)
}

const ATTR: &std::ffi::CStr = c"user.forge.session.v1";

// An xattr stays outside rustc's input files and disappears with the session.
// A copied receipt is useless: it binds the path, directory and child inodes.
// Filesystems without xattrs support reporting only.
fn write_receipt(dir: &File, digest: &[u8; 32]) -> bool {
    let fd = dir.as_raw_fd();
    let attr = ATTR.as_ptr();
    // SAFETY: fd is borrowed, attr is terminated, digest has 32 bytes.
    unsafe {
        #[cfg(target_os = "linux")]
        let rc = libc::fsetxattr(fd, attr, digest.as_ptr().cast(), 32, libc::XATTR_CREATE);
        #[cfg(target_os = "macos")]
        let rc = libc::fsetxattr(fd, attr, digest.as_ptr().cast(), 32, 0, libc::XATTR_CREATE);
        rc == 0
    }
}

fn read_receipt(dir: &File) -> Option<[u8; 32]> {
    let fd = dir.as_raw_fd();
    let attr = ATTR.as_ptr();
    let mut buf = [0u8; 32];
    // SAFETY: fd is borrowed, attr is terminated, buf has 32 writable bytes.
    unsafe {
        #[cfg(target_os = "linux")]
        let len = libc::fgetxattr(fd, attr, buf.as_mut_ptr().cast(), 32);
        #[cfg(target_os = "macos")]
        let len = libc::fgetxattr(fd, attr, buf.as_mut_ptr().cast(), 32, 0, 0);
        (len == 32).then_some(buf)
    }
}

#[derive(Debug, PartialEq)]
struct Session {
    path: PathBuf,
    bytes: u64,
    exclusive_blocks: u64,
    metadata_links: Option<u64>,
    used: SystemTime,
    digest: [u8; 32],
    files: BTreeMap<std::ffi::OsString, Id>,
    /// Objects with other names, and how many of those.
    linked: BTreeMap<Id, u64>,
    /// Those other names, once [`KeptObjects`] has found them all.
    outputs: BTreeSet<PathBuf>,
}

/// The objects rustc keeps next to a unit's other outputs, by inode. It does
/// so where debuggers read the debug info there and not in the linked file:
/// always on macOS, whose dev profile has `split-debuginfo=unpacked`. The
/// session's object is a hard link to the kept one.
#[derive(Default)]
struct KeptObjects(HashMap<Id, BTreeSet<PathBuf>>);

impl KeptObjects {
    /// `deps`, `examples` and Cargo's newer `build/<package>/<hash>/out`. In
    /// the older layout that is `build/<package>-<hash>/out/out`: whatever a
    /// build script calls `out`. Only a real directory there is searched.
    fn list(profile: &Path) -> io::Result<Self> {
        let mut dirs = Vec::new();
        for name in ["deps", "examples"] {
            let dir = profile.join(name);
            if real_dir(&dir)? {
                dirs.push(dir);
            }
        }
        let build = profile.join("build");
        if real_dir(&build)? {
            for package in directories(&build)? {
                for unit in directories(&package)? {
                    let out = unit.join("out");
                    if present(&out, fs::symlink_metadata(&out))?.is_some_and(|md| md.is_dir()) {
                        dirs.push(out);
                    }
                }
            }
        }
        let mut kept = Self::default();
        for dir in dirs {
            for entry in entries(&dir)? {
                let entry = entry?;
                if entry.file_name().as_bytes().ends_with(b".rcgu.o")
                    && let Some(md) = present(&entry.path(), entry.metadata())?
                    && md.is_file()
                    && md.nlink() > 1
                {
                    kept.0.entry(id(&md)).or_default().insert(entry.path());
                }
            }
        }
        Ok(kept)
    }

    /// The other names of a session's objects. An object can have several:
    /// rustc links a reused one again under a new name. A name that is not
    /// found can be another session's, or anything else: then the object is
    /// not this session's to account for.
    fn names(&self, session: &Session) -> io::Result<BTreeSet<PathBuf>> {
        let mut names = BTreeSet::new();
        for (key, &others) in &session.linked {
            let mut found = 0;
            for path in self.0.get(key).into_iter().flatten() {
                if present(path, fs::symlink_metadata(path))?.is_some_and(|md| id(&md) == *key) {
                    found += 1;
                    names.insert(path.clone());
                }
            }
            if found != others {
                return Err(invalid(&format!(
                    "an object has {others} other links, {found} of them kept Cargo outputs"
                )));
            }
        }
        Ok(names)
    }
}

fn directories(path: &Path) -> io::Result<Vec<PathBuf>> {
    let mut found = Vec::new();
    for entry in entries(path)? {
        let entry = entry?;
        if present(&entry.path(), entry.file_type())?.is_some_and(|t| t.is_dir()) {
            found.push(entry.path());
        }
    }
    Ok(found)
}

fn inspect(source: &Path, path: &Path, dir: &File) -> io::Result<Session> {
    let md = dir.metadata()?;
    if !owned(&md) || id(&fs::symlink_metadata(source)?) != id(&md) {
        return Err(invalid("untrusted or replaced session"));
    }
    let mut hash = blake3::Hasher::new_derive_key("forge local incremental receipt v1");
    hash.update(path.as_os_str().as_bytes());
    hash.update(&md.dev().to_le_bytes());
    hash.update(&md.ino().to_le_bytes());
    let lock = lock_name(path).ok_or_else(|| invalid("invalid session name"))?;
    let sibling = fs::symlink_metadata(path.with_file_name(lock))?;
    if !owned(&sibling) || !sibling.is_file() || sibling.nlink() != 1 || sibling.dev() != md.dev() {
        return Err(invalid("invalid session lock"));
    }
    hash.update(&sibling.ino().to_le_bytes());
    let profile = path
        .ancestors()
        .nth(3)
        .ok_or_else(|| invalid("invalid profile"))?;
    for name in CARGO_LOCKS {
        match fs::symlink_metadata(profile.join(name)) {
            Ok(lock) if owned(&lock) && lock.is_file() && lock.nlink() == 1 => {
                // The first build after a check creates the artifact lock.
                // It guards the outputs, not this session, and any removal
                // still has to hold it when it exists.
                if name != ".cargo-artifact-lock" {
                    hash.update(name.as_bytes());
                    hash.update(&lock.dev().to_le_bytes());
                    hash.update(&lock.ino().to_le_bytes());
                }
            }
            Err(e) if e.kind() == ErrorKind::NotFound => {}
            _ => return Err(invalid("invalid Cargo lock")),
        }
    }
    let mut used = md.modified()?;
    let mut bytes = 0u64;
    let mut exclusive_blocks = 0u64;
    let mut metadata_links = None;
    let mut files = BTreeMap::new();
    let mut linked = BTreeMap::new();
    let mut entries = fs::read_dir(source)?.collect::<io::Result<Vec<_>>>()?;
    entries.sort_by_key(|e| e.file_name());
    for entry in entries {
        let child = entry.metadata()?;
        let name = entry.file_name();
        let metadata = name == "metadata.rmeta";
        if metadata {
            metadata_links = Some(child.nlink());
        }
        if !child.is_file() || !owned(&child) || child.dev() != md.dev() {
            return Err(invalid("unexpected session entry"));
        }
        if child.nlink() == 1 {
            exclusive_blocks = exclusive_blocks.saturating_add(child.blocks());
        } else if Path::new(&name).extension() == Some(OsStr::new("o")) {
            // The caller has to find every other name. The change time below
            // voids the receipt when a name comes or goes.
            linked.insert(id(&child), child.nlink() - 1);
        } else if !(metadata && child.nlink() == 2) {
            return Err(invalid("a session file has unexpected hard links"));
        }
        hash.update(name.as_bytes());
        hash.update(&[0]);
        hash.update(&child.ino().to_le_bytes());
        hash.update(&child.len().to_le_bytes());
        used = used.max(child.modified()?);
        if metadata {
            // Cargo rewinds the linked output's mtime after check, and
            // replacing that output changes ctime. Bind the actual bytes
            // instead. Our own verification must not refresh LRU via atime.
            let file = open_at(dir, &name, libc::O_RDONLY)?;
            let opened = file.metadata()?;
            if !opened.is_file() || id(&opened) != id(&child) {
                return Err(invalid("metadata replaced"));
            }
            hash.update_reader(file)?;
        } else {
            hash.update(&child.ctime().to_le_bytes());
            hash.update(&child.ctime_nsec().to_le_bytes());
            used = used.max(child.accessed()?);
        }
        bytes = bytes
            .checked_add(child.len())
            .ok_or_else(|| invalid("size overflow"))?;
        files.insert(name, id(&child));
    }
    if !files.contains_key(OsStr::new("dep-graph.bin")) || bytes == 0 {
        return Err(invalid("incomplete session"));
    }
    Ok(Session {
        path: path.into(),
        bytes,
        exclusive_blocks,
        metadata_links,
        used,
        digest: *hash.finalize().as_bytes(),
        files,
        linked,
        outputs: BTreeSet::new(),
    })
}

/// Stamp only the staging inode, immediately before publication. A racing
/// replacement at the destination must never acquire a Forge receipt.
pub fn record_install(source: &Path, path: &Path) {
    let Some(root) = std::env::var_os("__FORGE_WORKSPACE_ROOT") else {
        return;
    };
    record_at(Path::new(&root), source, path);
}

fn record_at(root: &Path, source: &Path, path: &Path) {
    record_verified(root, source, path, None, None);
}

fn record_verified(root: &Path, source: &Path, path: &Path, key: Option<Id>, metadata: Option<Id>) {
    let Ok(source) = std::path::absolute(source) else {
        return;
    };
    let Ok(path) = std::path::absolute(path) else {
        return;
    };
    let Ok(relative) = path.strip_prefix(root.join("target")) else {
        return;
    };
    if !matches!(relative.components().count(), 4 | 5)
        || relative
            .components()
            .any(|c| !matches!(c, Component::Normal(_)))
        || relative.ancestors().nth(2).and_then(Path::file_name) != Some(OsStr::new("incremental"))
        || !source.starts_with(root.join("target"))
        || lock_name(&path).is_none()
    {
        return;
    }
    if let Ok(dir) = directory(&source)
        && key.is_none_or(|k| dir.metadata().is_ok_and(|md| id(&md) == k))
        && let Ok(session) = inspect(&source, &path, &dir)
        && metadata.is_none_or(|k| session.files.get(OsStr::new("metadata.rmeta")) == Some(&k))
    {
        write_receipt(&dir, &session.digest);
    }
}

/// A token-matched backend report identifies exactly the working directory
/// rustc locked. Finalization changes its suffix but preserves the inode.
#[derive(Debug, PartialEq, Eq)]
pub(crate) struct WorkingSession {
    key: Id,
    krate: String,
    prefix: String,
}

impl WorkingSession {
    pub fn parse(line: &str, token: &str) -> Option<Self> {
        let mut words = line.split(' ');
        if words.next()? != token {
            return None;
        }
        let key = (words.next()?.parse().ok()?, words.next()?.parse().ok()?);
        let krate = words.next()?;
        let prefix = words.next()?;
        if words.next().is_some()
            || !store::valid_single_component(krate)
            || !store::valid_single_component(prefix)
            || lock_name(Path::new(&format!("{prefix}-a"))).is_none()
        {
            return None;
        }
        Some(Self {
            key,
            krate: krate.into(),
            prefix: prefix.into(),
        })
    }

    pub fn record(&self, incr: &Path, name: &str) {
        if self.krate.rsplit_once('-').is_none_or(|(k, _)| k != name) {
            return;
        }
        let parent = incr.join(&self.krate);
        let Ok(parent) = std::path::absolute(parent) else {
            return;
        };
        let Ok(dir) = directory(&parent) else { return };
        let lockfile = format!("{}.lock", self.prefix);
        let Ok(_guard) = lock(&dir, &lockfile) else {
            return;
        };
        let Ok(entries) = fs::read_dir(&parent) else {
            return;
        };
        for entry in entries {
            let Ok(entry) = entry else { return };
            let path = entry.path();
            if lock_name(&path).as_deref() == Some(lockfile.as_str()) {
                record_finalized(&path, self.key, None);
            }
        }
    }
}

/// Check builds skip join_codegen. Accept only a *new* directory whose
/// metadata is the other link to this invocation's new Cargo output.
pub(crate) struct CheckSession {
    incr: PathBuf,
    name: String,
    output: PathBuf,
    previous: HashSet<Id>,
    old_output: Option<Id>,
}

impl CheckSession {
    pub fn before(incr: &Path, name: &str, out: &Path, stem: &str) -> Option<Self> {
        let incr = std::path::absolute(incr).ok()?;
        let relative = out.strip_prefix(incr.parent()?).ok()?;
        let parts = relative.components().collect::<Vec<_>>();
        let supported = relative == Path::new("deps")
            || matches!(parts.as_slice(), [Component::Normal(build), Component::Normal(_), Component::Normal(_), Component::Normal(leaf)] if *build == "build" && *leaf == "out");
        if !store::valid_single_component(stem) || !supported {
            return None;
        }
        directory(out).ok()?;
        let output = out.join(format!("lib{stem}.rmeta"));
        let old_output = match output.symlink_metadata() {
            Ok(md) if md.is_file() => Some(id(&md)),
            Err(e) if e.kind() == ErrorKind::NotFound => None,
            _ => return None,
        };
        let mut check = Self {
            incr,
            name: name.into(),
            output,
            previous: HashSet::new(),
            old_output,
        };
        check.previous = check.sessions()?.into_values().collect();
        Some(check)
    }

    fn sessions(&self) -> Option<BTreeMap<PathBuf, Id>> {
        let mut found = BTreeMap::new();
        if !real_dir(&self.incr).ok()? {
            return Some(found);
        }
        directory(&self.incr).ok()?;
        for entry in fs::read_dir(&self.incr).ok()? {
            let entry = entry.ok()?;
            if !entry.file_type().ok()?.is_dir()
                || entry
                    .file_name()
                    .to_str()?
                    .rsplit_once('-')
                    .is_none_or(|(k, _)| k != self.name)
            {
                continue;
            }
            for child in fs::read_dir(entry.path()).ok()? {
                let child = child.ok()?;
                let md = child.metadata().ok()?;
                if md.is_dir() {
                    found.insert(child.path(), id(&md));
                }
            }
        }
        Some(found)
    }

    pub fn record(self) {
        let Ok(md) = self.output.symlink_metadata() else {
            return;
        };
        if !md.is_file() || !owned(&md) || md.nlink() != 2 || Some(id(&md)) == self.old_output {
            return;
        }
        let Some(sessions) = self.sessions() else {
            return;
        };
        for (path, key) in sessions {
            if self.previous.contains(&key) {
                continue;
            }
            let Some(name) = lock_name(&path) else {
                continue;
            };
            let Ok(dir) = directory(path.parent().unwrap()) else {
                continue;
            };
            let Ok(_guard) = lock(&dir, &name) else {
                continue;
            };
            record_finalized(&path, key, Some(id(&md)));
        }
    }
}

fn record_finalized(path: &Path, key: Id, metadata: Option<Id>) {
    let Some(root) = std::env::var_os("__FORGE_WORKSPACE_ROOT") else {
        return;
    };
    record_verified(Path::new(&root), path, path, Some(key), metadata);
}

/// rustc locks a session before it creates the `-working` directory, and
/// until it exits. It collects those whose lock is free. Use the same proof
/// to tell a session that a failed compile left behind from an active one.
/// It has no receipt and is never removed here, but it cannot be using a
/// finalized session. Keep the returned locks while relying on that.
fn abandoned_sessions(parent: &File, crate_dir: &Path) -> io::Result<Vec<File>> {
    let mut held = Vec::new();
    for entry in fs::read_dir(crate_dir)? {
        let name = entry?.file_name();
        let Some(prefix) = name.as_bytes().strip_suffix(b"-working") else {
            continue;
        };
        let file = std::str::from_utf8(prefix)
            .ok()
            .and_then(|prefix| lock_name(Path::new(&format!("{prefix}-a"))))
            .ok_or_else(|| invalid("unknown working session"))?;
        held.push(lock(parent, &file).map_err(|_| invalid("working session"))?);
    }
    Ok(held)
}

fn unchanged(parent: &File, name: &OsStr, expected: Id, flags: i32) -> io::Result<()> {
    if id(&open_at(parent, name, flags)?.metadata()?) != expected {
        return Err(invalid("replaced entry"));
    }
    Ok(())
}

fn unlink(parent: &File, name: &OsStr, flags: i32) -> io::Result<()> {
    let name = component(name)?;
    // SAFETY: parent is held open, name is one terminated component.
    if unsafe { libc::unlinkat(parent.as_raw_fd(), name.as_ptr(), flags) } != 0 {
        return Err(io::Error::last_os_error());
    }
    Ok(())
}

/// `kept` lists the profile's kept objects, or says why it cannot, once for
/// all of its sessions and only when one of them needs it. A planned session
/// brings its own list.
fn session(
    path: &Path,
    expected: Option<&Session>,
    locks: &[(PathBuf, File)],
    kept: &mut Option<Result<KeptObjects, String>>,
) -> io::Result<Session> {
    let name = lock_name(path).ok_or_else(|| invalid("not finalized"))?;
    let crate_dir = path.parent().ok_or_else(|| invalid("no crate"))?;
    let parent = directory(crate_dir)?;
    if !owned(&parent.metadata()?) {
        return Err(invalid("untrusted crate"));
    }
    let guard = lock(&parent, &name)?;
    let _abandoned = abandoned_sessions(&parent, crate_dir)?;
    let leaf = path.file_name().unwrap();
    let dir = open_at(&parent, leaf, libc::O_DIRECTORY)?;
    let digest = read_receipt(&dir).ok_or_else(|| invalid("missing receipt"))?;
    let mut snapshot = inspect(path, path, &dir)?;
    if digest != snapshot.digest || snapshot.used > SystemTime::now() {
        return Err(invalid("changed since its receipt"));
    }
    if !snapshot.linked.is_empty() {
        if kept.is_none() {
            let profile = path
                .ancestors()
                .nth(3)
                .ok_or_else(|| invalid("invalid profile"))?;
            *kept = Some(KeptObjects::list(profile).map_err(|e| e.to_string()));
        }
        snapshot.outputs = match kept.as_ref().unwrap() {
            Ok(kept) => kept.names(&snapshot)?,
            Err(reason) => return Err(invalid(reason)),
        };
    }
    if let Some(expected) = expected {
        if locks.is_empty()
            || expected != &snapshot
            || id(&directory(crate_dir)?.metadata()?) != id(&parent.metadata()?)
        {
            return Err(invalid("session changed since inspection"));
        }
        for (path, file) in locks {
            if id(&fs::symlink_metadata(path)?) != id(&file.metadata()?) {
                return Err(invalid("Cargo lock replaced"));
            }
        }
        // Do not reopen this file: closing any descriptor for the same
        // inode releases the process's POSIX locks on Linux.
        if id(&fs::symlink_metadata(crate_dir.join(&name))?) != id(&guard.metadata()?) {
            return Err(invalid("session lock replaced"));
        }
        unchanged(&parent, leaf, id(&dir.metadata()?), libc::O_DIRECTORY)?;
        for (name, &key) in &snapshot.files {
            unchanged(&dir, name, key, libc::O_RDONLY)?;
            unlink(&dir, name, 0)?;
        }
        unchanged(&parent, leaf, id(&dir.metadata()?), libc::O_DIRECTORY)?;
        unlink(&parent, leaf, libc::AT_REMOVEDIR)?;
        // Leave the sibling lock in place. A waiter may have it open already.
    }
    Ok(snapshot)
}

struct Workspace {
    root: PathBuf,
    usage: Usage,
    sessions: Vec<Session>,
    /// Why sessions are protected: how many, and one of them.
    protected: BTreeMap<String, (u64, PathBuf)>,
}

impl Workspace {
    fn protect(&mut self, path: &Path, reason: String) {
        let (count, _) = self
            .protected
            .entry(reason)
            .or_insert_with(|| (0, path.into()));
        *count += 1;
    }
}

fn scan(root: &Path, seen: &mut Seen) -> io::Result<Workspace> {
    let mut ws = Workspace {
        root: root.into(),
        usage: Usage::default(),
        sessions: Vec::new(),
        protected: BTreeMap::new(),
    };
    for profile in profiles(&root.join("target"))? {
        let incr = profile.join("incremental");
        let locks = cargo_locks(root, &profile);
        measure(&incr, 4, seen, &mut ws.usage)?;
        let held = match locks {
            Ok(held) => held,
            Err(e) => {
                println!(
                    "protected {} (busy or uncertain Cargo locks: {e})",
                    profile.display()
                );
                continue;
            }
        };
        let mut kept = None;
        for entry in entries(&incr)? {
            let entry = entry?;
            if !present(&entry.path(), entry.file_type())?.is_some_and(|t| t.is_dir())
                || entry.file_name().as_bytes().starts_with(b".")
            {
                continue;
            }
            for child in entries(&entry.path())? {
                let child = child?;
                let path = child.path();
                if present(&path, child.file_type())?.is_some_and(|t| t.is_dir()) {
                    match session(&path, None, &held, &mut kept) {
                        Ok(s) => ws.sessions.push(s),
                        Err(e) => ws.protect(&path, e.to_string()),
                    }
                }
            }
        }
    }
    Ok(ws)
}

fn scan_all(roots: BTreeSet<PathBuf>, seen: &mut Seen) -> io::Result<Vec<Workspace>> {
    let mut workspaces = roots
        .into_iter()
        .map(|root| scan(&root, seen))
        .collect::<io::Result<Vec<_>>>()?;
    // The usual second link is a Cargo output outside the measured trees.
    // If both links are in scope, removing one cannot save the logical bytes.
    // Wait until every root has been measured before trusting either session.
    for ws in &mut workspaces {
        let (shared, sessions): (Vec<_>, _) =
            std::mem::take(&mut ws.sessions).into_iter().partition(|s| {
                s.files
                    .get(OsStr::new("metadata.rmeta"))
                    .is_some_and(|id| seen.repeated.contains(id))
            });
        ws.sessions = sessions;
        for s in shared {
            ws.protect(&s.path, "its metadata is also counted elsewhere".into());
        }
    }
    Ok(workspaces)
}

fn plan(workspaces: &[Workspace], opts: &Options) -> Vec<(usize, usize)> {
    let mut remaining: Vec<u64> = workspaces.iter().map(|w| w.usage.logical).collect();
    let mut total: u128 = remaining.iter().copied().map(u128::from).sum();
    let mut candidates: Vec<_> = workspaces
        .iter()
        .enumerate()
        .flat_map(|(i, ws)| (0..ws.sessions.len()).map(move |j| (i, j)))
        .collect();
    candidates.sort_by_key(|&(i, j)| {
        let s = &workspaces[i].sessions[j];
        (s.used, &s.path)
    });
    let mut selected = Vec::new();
    // Satisfy local excess first so it counts toward the global target.
    for local in [true, false] {
        candidates.retain(|&(i, j)| {
            let over = if local {
                opts.each.is_some_and(|n| remaining[i] > n)
            } else {
                opts.global.is_some_and(|n| total > u128::from(n))
            };
            if over {
                let bytes = workspaces[i].sessions[j].bytes;
                remaining[i] = remaining[i].saturating_sub(bytes);
                total = total.saturating_sub(u128::from(bytes));
                selected.push((i, j));
            }
            !over
        });
    }
    selected
}

fn reclaim(root: &Path, expected: &Session) -> io::Result<()> {
    check_target(root)?;
    let profile = expected
        .path
        .ancestors()
        .nth(3)
        .ok_or_else(|| invalid("invalid profile"))?;
    let relative = profile
        .strip_prefix(root.join("target"))
        .map_err(io::Error::other)?;
    if !matches!(relative.components().count(), 1 | 2) {
        return Err(invalid("external target"));
    }
    let locks = cargo_locks(root, profile)?;
    // Look only where the scan found the kept objects. A name that appeared
    // since then is missing from the count, and protects the session.
    let mut kept = KeptObjects::default();
    for path in &expected.outputs {
        if let Some(md) = present(path, fs::symlink_metadata(path))? {
            kept.0.entry(id(&md)).or_default().insert(path.clone());
        }
    }
    session(&expected.path, Some(expected), &locks, &mut Some(Ok(kept))).map(|_| ())
}

/// One doctor at a time per workspace. Two would find each other's short
/// Cargo locks, and call the data busy or a budget unmet. This only orders
/// them: every removal still needs Cargo's and rustc's locks. So it is safe
/// to go on when the target cannot be locked, or after waiting too long.
fn take_turns(roots: &BTreeSet<PathBuf>, patience: Duration) -> Vec<File> {
    let deadline = Instant::now() + patience;
    let mut waiting = false;
    let mut held = Vec::new();
    for root in roots {
        let Ok(target) = directory(&root.join("target")) else {
            continue;
        };
        while let Err(TryLockError::WouldBlock) = target.try_lock() {
            if Instant::now() >= deadline {
                break;
            }
            if !waiting {
                eprintln!("waiting for another forge cache doctor");
                waiting = true;
            }
            std::thread::sleep(Duration::from_millis(20));
        }
        held.push(target);
    }
    held
}

fn doctor(opts: Options) -> io::Result<()> {
    let roots = roots(&opts.roots)?;
    let mut stores = BTreeSet::new();
    let mut stale = BTreeSet::new();
    for root in &roots {
        let configured = std::path::absolute(store::Store::resolve_root(root).path)?;
        let path = match configured.canonicalize() {
            Ok(path) => path,
            Err(e) if e.kind() == ErrorKind::NotFound && !configured.is_symlink() => configured,
            Err(e) => return Err(at(&configured, e)),
        };
        if roots
            .iter()
            .any(|r| path.starts_with(r.join("target")) || r.starts_with(&path))
        {
            return Err(invalid("shared store overlaps workspace or target"));
        }
        stores.insert(path);
        stale.extend(worktrees(root));
    }
    for path in stale {
        println!("stale Git worktree (prunable): {}", path.display());
    }
    let mut seen = Seen::default();
    for path in stores {
        let mut usage = Usage::default();
        if real_dir(&path)? {
            measure(&path, 16, &mut seen, &mut usage)?;
        }
        report("shared store", &path, &usage);
    }
    let stores = seen.clone();
    let _turn = take_turns(&roots, Duration::from_secs(30));
    let workspaces = scan_all(roots, &mut seen)?;
    for ws in &workspaces {
        report("workspace incremental", &ws.root, &ws.usage);
        let eligible: u64 = ws.sessions.iter().map(|s| s.bytes).sum();
        println!(
            "  {} verified inactive sessions ({}), {} protected",
            ws.sessions.len(),
            human(eligible),
            human(ws.usage.logical.saturating_sub(eligible))
        );
        for (reason, (count, path)) in &ws.protected {
            println!(
                "  protected, {reason}: {count}, for example {}",
                path.display()
            );
        }
    }
    enforce(&workspaces, &opts, stores)
}

/// `stores` holds the files already counted for the shared stores.
fn enforce(workspaces: &[Workspace], opts: &Options, mut stores: Seen) -> io::Result<()> {
    let limit = |n: Option<u64>| n.map(human).unwrap_or_else(|| "off".into());
    println!(
        "logical budgets: global {}, per workspace {}",
        limit(opts.global),
        limit(opts.each)
    );
    let mut remaining: Vec<_> = workspaces.iter().map(|w| w.usage.logical).collect();
    let mut changed = 0u64;
    let mut blocks = 0u64;
    let mode = if opts.apply { "apply" } else { "dry-run" };
    for (i, j) in plan(workspaces, opts) {
        let ws = &workspaces[i];
        let s = &ws.sessions[j];
        if opts.apply
            && let Err(e) = reclaim(&ws.root, s)
        {
            let state = match s.path.symlink_metadata() {
                Err(e) if e.kind() == ErrorKind::NotFound => "already gone",
                _ => "protected",
            };
            eprintln!("{state} {}: {e}", s.path.display());
            continue;
        }
        println!("{mode}: {} {}", human(s.bytes), s.path.display());
        remaining[i] = remaining[i].saturating_sub(s.bytes);
        changed = changed.saturating_add(s.bytes);
        blocks = blocks.saturating_add(s.exclusive_blocks);
    }
    let unmet = |sizes: &[u64]| {
        opts.global
            .is_some_and(|n| sizes.iter().copied().fold(0, u64::saturating_add) > n)
            || opts.each.is_some_and(|n| sizes.iter().any(|&v| v > n))
    };
    if opts.apply && unmet(&remaining) {
        // Cargo, rustc or another doctor can remove data after the scan.
        // Only what is left now can keep the budget from being met.
        for (ws, size) in workspaces.iter().zip(&mut remaining) {
            let mut usage = Usage::default();
            for profile in profiles(&ws.root.join("target"))? {
                measure(&profile.join("incremental"), 4, &mut stores, &mut usage)?;
            }
            *size = usage.logical;
        }
    }
    println!(
        "{mode}: {} logical selected, {} allocated without other links (estimate), {} logical remaining",
        human(changed),
        human(blocks.saturating_mul(512)),
        human(remaining.iter().copied().fold(0, u64::saturating_add))
    );
    if unmet(&remaining) {
        if opts.apply {
            return Err(invalid("budget unmet: protected data remains"));
        }
        println!("budget unmet: protected data remains");
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::private_tmp::PrivateDir;
    use std::os::unix::fs::{PermissionsExt, symlink};
    use std::time::UNIX_EPOCH;

    /// Whether this is the process that runs `test` and nothing else. The
    /// caller returns if not: the test has then passed in such a process.
    ///
    /// The doctor closes its locks without unlocking them. A child that
    /// another thread starts shares them until its `exec`, so a lock released
    /// here can still be busy. The doctor has no such thread, but this process
    /// has those of the other tests. Use this in every test that needs a lock
    /// to be free again.
    ///
    /// The homes are empty, and no variable moves the target directory.
    fn alone<T: Fn()>(test: T) -> bool {
        const CHILD: &str = "FORGE_TEST_CACHE_DISK_CHILD";
        let name = std::any::type_name_of_val(&test);
        let name = name.split_once("::").unwrap().1;
        if std::env::var_os(CHILD).is_some_and(|child| child == name) {
            return true;
        }
        let temp = PrivateDir::new("disk-env").unwrap();
        let out = Command::new(std::env::current_exe().unwrap())
            .args(["--exact", name])
            .env(CHILD, name)
            .env("FORGE_HOME", temp.path().join("forge"))
            .env("CARGO_HOME", temp.path().join("cargo"))
            .env_remove("FORGE_STORE")
            .env_remove("CARGO_TARGET_DIR")
            .env_remove("CARGO_BUILD_TARGET_DIR")
            .env_remove("CARGO_BUILD_BUILD_DIR")
            .output()
            .unwrap();
        let said = String::from_utf8_lossy(&out.stdout);
        // A name that matches no test also succeeds.
        assert!(
            out.status.success() && said.contains("test result: ok. 1 passed;"),
            "{name}: {}\n{said}{}",
            out.status,
            String::from_utf8_lossy(&out.stderr)
        );
        false
    }

    fn fixture() -> (PrivateDir, PathBuf, PathBuf) {
        let temp = PrivateDir::new("disk-budget").unwrap();
        let root = temp.path().canonicalize().unwrap().join("demo");
        let profile = root.join("target/debug");
        let path = profile.join("incremental/demo-123/s-abc-123-def");
        fs::create_dir_all(&path).unwrap();
        fs::write(root.join("Cargo.toml"), "[workspace]\n").unwrap();
        for name in CARGO_LOCKS {
            fs::write(profile.join(name), []).unwrap();
        }
        fs::write(path.with_file_name("s-abc-123.lock"), []).unwrap();
        fs::write(path.join("dep-graph.bin"), [7; 128]).unwrap();
        (temp, root, path)
    }

    fn check(
        path: &Path,
        expected: Option<&Session>,
        locks: &[(PathBuf, File)],
    ) -> io::Result<Session> {
        session(path, expected, locks, &mut None)
    }

    fn publish(root: &Path, path: &Path) {
        let tmp = path.with_file_name(".forge-incr-tmp-test");
        fs::rename(path, &tmp).unwrap();
        record_at(root, &tmp, path);
        fs::rename(tmp, path).unwrap();
    }

    #[test]
    fn linked_metadata_survives_cleanup_without_inflating_the_estimate() {
        if !alone(linked_metadata_survives_cleanup_without_inflating_the_estimate) {
            return;
        }
        let (_temp, root, path) = fixture();
        let data = path.join("dep-graph.bin");
        let metadata = path.join("metadata.rmeta");
        let output = root.join("libdemo.rmeta");
        fs::write(&metadata, [1; 8192]).unwrap();
        fs::hard_link(&metadata, &output).unwrap();
        publish(&root, &path);
        let locks = cargo_locks(&root, &root.join("target/debug")).unwrap();
        let plan = check(&path, None, &locks).unwrap();
        assert_eq!(plan.bytes, 8192 + 128);
        assert_eq!(plan.exclusive_blocks, data.metadata().unwrap().blocks());
        check(&path, Some(&plan), &locks).unwrap();
        assert!(!path.exists());
        assert_eq!(fs::read(output).unwrap(), [1; 8192]);
    }

    #[test]
    fn output_replacement_changes_the_estimate_and_invalidates_the_old_plan() {
        if !alone(output_replacement_changes_the_estimate_and_invalidates_the_old_plan) {
            return;
        }
        let (_temp, root, path) = fixture();
        let metadata = path.join("metadata.rmeta");
        let output = root.join("libdemo.rmeta");
        fs::write(&metadata, [1; 8192]).unwrap();
        fs::hard_link(&metadata, &output).unwrap();
        publish(&root, &path);
        let locks = cargo_locks(&root, &root.join("target/debug")).unwrap();
        let plan = check(&path, None, &locks).unwrap();
        fs::remove_file(&output).unwrap();
        fs::write(&output, "replacement").unwrap();
        assert!(check(&path, Some(&plan), &locks).is_err());
        let next = check(&path, None, &locks).unwrap();
        assert_eq!(
            next.exclusive_blocks,
            plan.exclusive_blocks + metadata.metadata().unwrap().blocks()
        );
        check(&path, Some(&next), &locks).unwrap();
        assert_eq!(fs::read_to_string(output).unwrap(), "replacement");
    }

    #[test]
    fn metadata_timestamp_rewind_is_allowed_but_content_changes_are_not() {
        if !alone(metadata_timestamp_rewind_is_allowed_but_content_changes_are_not) {
            return;
        }
        let (_temp, root, path) = fixture();
        let metadata = path.join("metadata.rmeta");
        fs::write(&metadata, b"before").unwrap();
        publish(&root, &path);
        File::open(&metadata)
            .unwrap()
            .set_modified(UNIX_EPOCH)
            .unwrap();
        assert_eq!(scan(&root, &mut Seen::default()).unwrap().sessions.len(), 1);
        fs::write(&metadata, b"edited").unwrap();
        File::open(&metadata)
            .unwrap()
            .set_modified(UNIX_EPOCH)
            .unwrap();
        assert!(
            scan(&root, &mut Seen::default())
                .unwrap()
                .sessions
                .is_empty()
        );
    }

    #[test]
    fn other_hard_links_and_extra_metadata_links_remain_protected() {
        for name in ["metadata.rmeta", "object.o"] {
            let (_temp, root, path) = fixture();
            let file = path.join(name);
            fs::write(&file, [1; 1024]).unwrap();
            fs::hard_link(&file, root.join("alias")).unwrap();
            if name == "metadata.rmeta" {
                fs::hard_link(&file, root.join("extra")).unwrap();
            }
            publish(&root, &path);
            assert!(
                scan(&root, &mut Seen::default())
                    .unwrap()
                    .sessions
                    .is_empty()
            );
        }
    }

    /// What rustc leaves on macOS, in Cargo's old and new layouts. The third
    /// name is that of an object that a warm build reused.
    #[test]
    fn objects_kept_for_debuggers_survive_their_session() {
        if !alone(objects_kept_for_debuggers_survive_their_session) {
            return;
        }
        let (_temp, root, path) = fixture();
        let profile = root.join("target/debug");
        let object = path.join("cgu.o");
        fs::write(&object, [1; 8192]).unwrap();
        let outputs = [
            profile.join("deps/demo-123.cgu.abc.rcgu.o"),
            profile.join("examples/demo-123.cgu.abc.rcgu.o"),
            profile.join("build/demo/123/out/demo.cgu.def.rcgu.o"),
        ];
        for output in &outputs {
            fs::create_dir_all(output.parent().unwrap()).unwrap();
            fs::hard_link(&object, output).unwrap();
        }
        publish(&root, &path);
        let ws = scan(&root, &mut Seen::default()).unwrap();
        assert!(ws.protected.is_empty(), "{:?}", ws.protected);
        let [plan] = &ws.sessions[..] else { panic!() };
        assert_eq!(plan.outputs, BTreeSet::from(outputs.clone()));
        assert_eq!(plan.bytes, 8192 + 128);
        assert_eq!(
            plan.exclusive_blocks,
            path.join("dep-graph.bin").metadata().unwrap().blocks()
        );
        reclaim(&root, plan).unwrap();
        assert!(!path.exists());
        for output in outputs {
            assert_eq!(fs::read(output).unwrap(), [1; 8192]);
        }
    }

    #[test]
    fn a_link_that_is_no_kept_object_protects_the_session() {
        // One name is a kept object in each case, the other is not.
        for other in [
            "alias.rcgu.o",
            "target/debug/demo.cgu.abc.rcgu.o",
            "target/debug/deps/alias.o",
            "target/debug/build/demo/out/demo.cgu.abc.rcgu.o",
            "target/release/deps/demo.cgu.abc.rcgu.o",
            "target/debug/incremental/demo-123/s-xyz-456-def/cgu.o",
        ] {
            let (_temp, root, path) = fixture();
            let object = path.join("cgu.o");
            fs::write(&object, [1; 1024]).unwrap();
            for name in ["target/debug/deps/demo.cgu.abc.rcgu.o", other] {
                let name = root.join(name);
                fs::create_dir_all(name.parent().unwrap()).unwrap();
                fs::hard_link(&object, name).unwrap();
            }
            publish(&root, &path);
            let ws = scan(&root, &mut Seen::default()).unwrap();
            assert!(ws.sessions.is_empty(), "{other}");
            let reason = "an object has 2 other links, 1 of them kept Cargo outputs";
            assert_eq!(ws.protected[reason], (1, path), "{other}");
        }
        // Only objects are kept. A linked directory is not searched.
        for (file, deps) in [("dep-graph.bin", true), ("cgu.o", false)] {
            let (_temp, root, path) = fixture();
            let file = path.join(file);
            fs::write(&file, [1; 1024]).unwrap();
            let elsewhere = root.join("elsewhere");
            fs::create_dir(&elsewhere).unwrap();
            fs::hard_link(&file, elsewhere.join("demo.cgu.abc.rcgu.o")).unwrap();
            let dir = root.join("target/debug/deps");
            if deps {
                fs::rename(&elsewhere, dir).unwrap();
            } else {
                symlink(&elsewhere, dir).unwrap();
            }
            publish(&root, &path);
            let ws = scan(&root, &mut Seen::default()).unwrap();
            assert!(ws.sessions.is_empty(), "{file:?}");
        }
    }

    /// An object of the session, which rustc also keeps in `deps`.
    fn keep_object(root: &Path, path: &Path) -> PathBuf {
        let object = path.join("cgu.o");
        let output = root.join("target/debug/deps/demo.cgu.abc.rcgu.o");
        fs::write(&object, [1; 1024]).unwrap();
        fs::create_dir(output.parent().unwrap()).unwrap();
        fs::hard_link(&object, &output).unwrap();
        output
    }

    /// Cargo's older layout has a build script's own files where the newer one
    /// has a unit's outputs.
    #[test]
    fn a_file_that_a_build_script_calls_out_does_not_protect_the_sessions() {
        if !alone(a_file_that_a_build_script_calls_out_does_not_protect_the_sessions) {
            return;
        }
        let (_temp, root, path) = fixture();
        let output = keep_object(&root, &path);
        let out = root.join("target/debug/build/demo-123/out/out");
        fs::create_dir_all(out.parent().unwrap()).unwrap();
        fs::write(&out, "generated").unwrap();
        publish(&root, &path);
        let ws = scan(&root, &mut Seen::default()).unwrap();
        assert!(ws.protected.is_empty(), "{:?}", ws.protected);
        let [plan] = &ws.sessions[..] else { panic!() };
        reclaim(&root, plan).unwrap();
        assert!(!path.exists());
        assert_eq!(fs::read(output).unwrap(), [1; 1024]);
        assert_eq!(fs::read_to_string(out).unwrap(), "generated");
    }

    #[test]
    fn a_link_that_a_build_script_calls_out_is_not_followed() {
        let (_temp, root, path) = fixture();
        let output = keep_object(&root, &path);
        let elsewhere = root.join("elsewhere");
        fs::create_dir(&elsewhere).unwrap();
        fs::write(elsewhere.join("file"), "keep me").unwrap();
        let hidden = elsewhere.join("demo.cgu.def.rcgu.o");
        fs::hard_link(&output, &hidden).unwrap();
        let profile = root.join("target/debug");
        let out = profile.join("build/demo-123/out/out");
        fs::create_dir_all(out.parent().unwrap()).unwrap();
        let key = id(&output.metadata().unwrap());
        let found = HashMap::from([(key, BTreeSet::from([output]))]);
        let file = elsewhere.join("file");
        for target in [Path::new("nowhere"), Path::new("out"), &file, &elsewhere] {
            let _ = fs::remove_file(&out);
            symlink(target, &out).unwrap();
            assert_eq!(KeptObjects::list(&profile).unwrap().0, found, "{target:?}");
        }
        // The name behind the last link is not counted, so it protects.
        publish(&root, &path);
        let ws = scan(&root, &mut Seen::default()).unwrap();
        assert!(ws.sessions.is_empty());
        let reason = "an object has 2 other links, 1 of them kept Cargo outputs";
        assert_eq!(ws.protected[reason], (1, path));
        assert!(hidden.is_file() && out.is_symlink());
    }

    #[test]
    fn a_failed_search_for_kept_objects_protects_the_sessions_and_runs_once() {
        if !alone(a_failed_search_for_kept_objects_protects_the_sessions_and_runs_once) {
            return;
        }
        let (_temp, root, path) = fixture();
        let profile = root.join("target/debug");
        keep_object(&root, &path);
        publish(&root, &path);

        // The directories that Cargo makes itself have to be real ones.
        let build = profile.join("build");
        fs::write(&build, "no directory").unwrap();
        let reason = format!("{} is linked or not a directory", build.display());
        let ws = scan(&root, &mut Seen::default()).unwrap();
        assert!(ws.sessions.is_empty());
        assert_eq!(ws.protected[&reason], (1, path.clone()));

        // The profile's other sessions get the same answer without a search.
        let mut kept = None;
        let mut again = || session(&path, None, &[], &mut kept).map_err(|e| e.to_string());
        assert_eq!(again().unwrap_err(), reason);
        fs::remove_file(&build).unwrap();
        assert_eq!(again().unwrap_err(), reason);
        assert_eq!(check(&path, None, &[]).unwrap().path, path);

        // A directory that cannot be searched can hide a name.
        let unit = build.join("demo-123/out");
        fs::create_dir_all(unit.join("out")).unwrap();
        for dir in [unit.join("out"), unit] {
            fs::set_permissions(&dir, fs::Permissions::from_mode(0o000)).unwrap();
            let readable = fs::read_dir(&dir).is_ok();
            let found = KeptObjects::list(&profile);
            fs::set_permissions(&dir, fs::Permissions::from_mode(0o700)).unwrap();
            // Nothing stops root.
            if !readable {
                let reason = found.err().unwrap().to_string();
                assert!(reason.contains(dir.to_str().unwrap()), "{reason}");
            }
        }
        assert_eq!(KeptObjects::list(&profile).unwrap().0.len(), 1);
    }

    #[test]
    fn a_kept_object_that_changes_after_planning_blocks_reclamation() {
        if !alone(a_kept_object_that_changes_after_planning_blocks_reclamation) {
            return;
        }
        let output = Path::new("target/debug/deps/demo.cgu.abc.rcgu.o");
        let change: [fn(&Path, &Path); 3] = [
            |output, _| fs::remove_file(output).unwrap(),
            |output, root| fs::rename(output, root.join("alias")).unwrap(),
            |output, root| fs::hard_link(output, root.join("alias")).unwrap(),
        ];
        for change in change {
            let (_temp, root, path) = fixture();
            let object = path.join("cgu.o");
            let output = root.join(output);
            fs::write(&object, [1; 1024]).unwrap();
            fs::create_dir(output.parent().unwrap()).unwrap();
            fs::hard_link(&object, &output).unwrap();
            publish(&root, &path);
            let ws = scan(&root, &mut Seen::default()).unwrap();
            assert_eq!(ws.sessions.len(), 1);
            // Kernels stamp files with a clock that ticks every few ms.
            std::thread::sleep(Duration::from_millis(20));
            change(&output, &root);
            assert!(reclaim(&root, &ws.sessions[0]).is_err());
            assert!(
                scan(&root, &mut Seen::default())
                    .unwrap()
                    .sessions
                    .is_empty()
            );
            assert_eq!(fs::read(&object).unwrap(), [1; 1024]);
        }
    }

    #[test]
    fn session_reports_must_match_the_invocation_and_stay_under_the_profile() {
        for bad in [
            "wrong 1 2 demo-123 s-abc-123",
            "token 1 2 ../demo s-abc-123",
            "token 1 2 demo-123 ../s-abc-123",
            "token 1 2 demo-123 s-abc-123 extra",
            "token 1 2 demo-123 s-abc-123-working",
            "token bad 2 demo-123 s-abc-123",
        ] {
            assert!(WorkingSession::parse(bad, "token").is_none());
        }
        let good = WorkingSession::parse("token 1 2 demo-123 s-abc-123", "token").unwrap();
        assert_eq!(good.key, (1, 2));
    }

    #[test]
    fn missing_entries_are_skipped_and_other_errors_name_the_path() {
        let (_temp, root, path) = fixture();
        let mut usage = Usage::default();
        measure(&path.join("vanished"), 4, &mut Seen::default(), &mut usage).unwrap();
        assert_eq!(usage.skipped, 1);
        let bad = root.join("Cargo.toml").join("bad");
        let err = measure(&bad, 4, &mut Seen::default(), &mut usage).unwrap_err();
        assert!(err.to_string().contains(bad.to_str().unwrap()));
    }

    #[test]
    fn budgets_require_explicit_valid_options() {
        let options = |args: &str| {
            parse(
                &args
                    .split_whitespace()
                    .map(str::to_owned)
                    .collect::<Vec<_>>(),
            )
        };
        for bad in [
            "doctor --apply",
            "doctor --max-size -1",
            "doctor --workspace --apply",
            "doctor --workspace= --max-size 0",
            "doctor --workspace",
            "doctor --max-size 0 --apply --dry-run",
            "doctor --max-size 2 --max-size 0",
            "doctor --workspace-max-size 0 --aply",
            "clean --apply",
        ] {
            assert!(options(bad).is_none(), "{bad}");
        }
        let opts =
            options("doctor --workspace one --workspace two --workspace-max-size 1M --max-size 2G")
                .unwrap();
        assert_eq!(opts.roots, [Path::new("one"), Path::new("two")]);
        let inline =
            options("doctor --workspace=one --workspace=a=b --workspace=-c --apply --max-size=0");
        assert_eq!(
            inline.unwrap().roots,
            [Path::new("one"), Path::new("a=b"), Path::new("-c")]
        );
        assert_eq!(
            (opts.each, opts.global, opts.apply),
            (Some(1_000_000), Some(2_000_000_000), false)
        );
        assert!(options("doctor --max-size 0 --apply").unwrap().apply);
        let limits = options("doctor --max-size=5G --workspace-max-size=2M").unwrap();
        assert_eq!(
            (limits.global, limits.each),
            (Some(5_000_000_000), Some(2_000_000))
        );
    }

    #[test]
    fn local_then_global_lru_counts_each_session_once() {
        let ws = |ages: &[u64]| Workspace {
            root: PathBuf::new(),
            usage: Usage {
                logical: ages.len() as u64 * 10,
                ..Usage::default()
            },
            sessions: ages
                .iter()
                .map(|&n| Session {
                    path: n.to_string().into(),
                    used: UNIX_EPOCH + Duration::from_secs(n),
                    bytes: 10,
                    exclusive_blocks: 1,
                    metadata_links: None,
                    files: BTreeMap::new(),
                    digest: [0; 32],
                    linked: BTreeMap::new(),
                    outputs: BTreeSet::new(),
                })
                .collect(),
            protected: BTreeMap::new(),
        };
        let workspaces = [ws(&[9, 5, 7]), ws(&[1, 8])];
        let mut opts = Options::default();
        assert!(plan(&workspaces, &opts).is_empty());
        opts.each = Some(20);
        assert_eq!(plan(&workspaces, &opts), [(0, 1)]);
        opts.global = Some(40);
        assert_eq!(plan(&workspaces, &opts), [(0, 1)]);
        opts.global = Some(25);
        assert_eq!(plan(&workspaces, &opts), [(0, 1), (1, 0), (0, 2)]);
        opts.each = None;
        opts.global = Some(40);
        assert_eq!(plan(&workspaces, &opts), [(1, 0)]);
    }

    #[test]
    fn metadata_already_counted_in_the_store_cannot_pay_for_a_budget() {
        let (_temp, root, path) = fixture();
        let shared = root.join("shared");
        fs::create_dir(&shared).unwrap();
        let metadata = path.join("metadata.rmeta");
        fs::write(&metadata, [1; 8192]).unwrap();
        fs::hard_link(metadata, shared.join("blob")).unwrap();
        publish(&root, &path);
        let mut seen = Seen::default();
        let mut usage = Usage::default();
        measure(&shared, 3, &mut seen, &mut usage).unwrap();
        let ws = scan_all(BTreeSet::from([root]), &mut seen).unwrap();
        assert_eq!(usage.logical, 8192);
        assert_eq!(ws[0].usage.logical, 128);
        assert!(ws[0].sessions.is_empty());
    }

    #[test]
    fn hard_links_count_once_and_symlinks_are_never_followed() {
        let (_temp, root, path) = fixture();
        let shared = root.join("shared");
        fs::create_dir(&shared).unwrap();
        fs::hard_link(path.join("dep-graph.bin"), shared.join("blob")).unwrap();
        symlink(&shared, path.join("link")).unwrap();
        let mut seen = Seen::default();
        let mut usage = Usage::default();
        measure(&shared, 3, &mut seen, &mut usage).unwrap();
        assert_eq!(usage.logical, 128);
        let ws = scan(&root, &mut seen).unwrap();
        assert_eq!((ws.usage.logical, ws.usage.skipped), (0, 1));
        assert!(ws.sessions.is_empty());
        assert!(available(&root).is_some());
    }

    #[test]
    fn git_paths_are_nul_delimited_and_only_prunable_entries_are_stale() {
        let list = b"worktree /one\0HEAD abc\0\0worktree /old\ncheckout\0prunable missing gitdir\0\0worktree /two\0locked reason\0\0";
        assert_eq!(stale_worktrees(list), [PathBuf::from("/old\ncheckout")]);
    }

    #[test]
    fn links_and_invalid_components_are_refused() {
        let (temp, root, path) = fixture();
        for bad in ["..", ".", "", "abc/def", "/tmp", "a\0b"] {
            assert!(component(OsStr::new(bad)).is_err());
        }
        for bad in [
            "s-abc-123-working",
            "s-abc--def",
            "s-abc-123.lock",
            "s-abc-a-more-abc",
        ] {
            assert!(lock_name(Path::new(bad)).is_none());
        }
        let link = temp.path().join("alias");
        symlink(&root, &link).unwrap();
        assert!(roots(&[link]).is_err());
        assert!(roots(&[root.join("target/..")]).is_err());
        assert!(roots(&[root.join("missing")]).is_err());
        let target = root.join("target");
        let outside = root.join("outside");
        fs::rename(&target, &outside).unwrap();
        symlink(&outside, &target).unwrap();
        assert!(scan(&root, &mut Seen::default()).is_err());
        assert!(directory(&path).is_err());
    }

    #[test]
    fn unverified_or_active_sessions_are_protected() {
        if !alone(unverified_or_active_sessions_are_protected) {
            return;
        }
        let (_temp, root, path) = fixture();
        let scan_here = || scan(&root, &mut Seen::default()).unwrap().sessions;
        assert!(scan_here().is_empty());
        publish(&root, &path);
        let initial = scan_here();
        assert_eq!(initial.len(), 1);
        let working = path.with_file_name("s-xyz-456-working");
        fs::create_dir(&working).unwrap();
        assert!(scan_here().is_empty());
        fs::remove_dir(&working).unwrap();
        let profile = root.join("target/debug");
        for lock in [
            profile.join(".cargo-lock"),
            profile.join(".cargo-build-lock"),
            profile.join(".cargo-artifact-lock"),
            root.join("target/.cargo-lock"),
            path.with_file_name("s-abc-123.lock"),
        ] {
            let held = File::create(&lock).unwrap();
            held.lock().unwrap();
            assert!(scan_here().is_empty(), "{}", lock.display());
            drop(held);
            assert_eq!(scan_here().len(), 1);
        }
        fs::remove_file(profile.join(".cargo-lock")).unwrap();
        fs::remove_file(profile.join(".cargo-build-lock")).unwrap();
        assert!(scan_here().is_empty());
        assert!(path.join("dep-graph.bin").exists());
    }

    #[test]
    fn a_working_session_with_a_free_lock_is_kept_but_blocks_no_other() {
        if !alone(a_working_session_with_a_free_lock_is_kept_but_blocks_no_other) {
            return;
        }
        let (_temp, root, path) = fixture();
        publish(&root, &path);
        let count = || scan(&root, &mut Seen::default()).unwrap().sessions.len();
        let working = path.with_file_name("s-xyz-456-working");
        let lock = path.with_file_name("s-xyz-456.lock");
        fs::create_dir(&working).unwrap();
        fs::write(working.join("dep-graph.bin"), "partial").unwrap();
        // No lock file: nothing proves that rustc is done with it.
        assert_eq!(count(), 0);
        fs::write(&lock, []).unwrap();
        assert_eq!(count(), 1);
        let held = File::open(&lock).unwrap();
        held.lock().unwrap();
        assert_eq!(count(), 0);
        drop(held);
        fs::hard_link(&lock, root.join("alias")).unwrap();
        assert_eq!(count(), 0);
        fs::remove_file(root.join("alias")).unwrap();
        // The lock of the finalized session cannot also vouch for another.
        let same = path.with_file_name("s-abc-123-working");
        fs::create_dir(&same).unwrap();
        assert_eq!(count(), 0);
        fs::remove_dir(&same).unwrap();
        let unknown = path.with_file_name("other-working");
        fs::create_dir(&unknown).unwrap();
        assert_eq!(count(), 0);
        fs::remove_dir(&unknown).unwrap();

        let locks = cargo_locks(&root, &root.join("target/debug")).unwrap();
        let planned = check(&path, None, &locks).unwrap();
        let held = File::open(&lock).unwrap();
        held.lock().unwrap();
        assert!(check(&path, Some(&planned), &locks).is_err());
        assert!(path.join("dep-graph.bin").exists());
        drop(held);
        check(&path, Some(&planned), &locks).unwrap();
        assert!(!path.exists());
        assert_eq!(
            fs::read_to_string(working.join("dep-graph.bin")).unwrap(),
            "partial"
        );
        assert!(lock.is_file());
    }

    #[test]
    fn data_removed_after_the_scan_does_not_leave_a_budget_unmet() {
        if !alone(data_removed_after_the_scan_does_not_leave_a_budget_unmet) {
            return;
        }
        let (_temp, root, path) = fixture();
        publish(&root, &path);
        let opts = Options {
            global: Some(0),
            each: Some(0),
            apply: true,
            ..Options::default()
        };
        let workspaces = [scan(&root, &mut Seen::default()).unwrap()];
        assert_eq!(workspaces[0].sessions.len(), 1);
        fs::remove_dir_all(&path).unwrap();
        enforce(&workspaces, &opts, Seen::default()).unwrap();
        // What is left still counts, whoever wrote it and whenever.
        fs::create_dir(&path).unwrap();
        fs::write(path.join("dep-graph.bin"), "new").unwrap();
        assert!(enforce(&workspaces, &opts, Seen::default()).is_err());
        assert!(path.join("dep-graph.bin").exists());
    }

    #[test]
    fn an_artifact_lock_created_after_a_check_keeps_the_receipt() {
        if !alone(an_artifact_lock_created_after_a_check_keeps_the_receipt) {
            return;
        }
        let (_temp, root, path) = fixture();
        let profile = root.join("target/debug");
        let artifact = profile.join(".cargo-artifact-lock");
        let count = || scan(&root, &mut Seen::default()).unwrap().sessions.len();
        fs::remove_file(&artifact).unwrap();
        publish(&root, &path);
        assert_eq!(count(), 1);
        fs::write(&artifact, []).unwrap();
        assert_eq!(count(), 1);
        // It still has to be free, stay the same file and have one link.
        let held = File::open(&artifact).unwrap();
        held.lock().unwrap();
        assert_eq!(count(), 0);
        drop(held);
        let locks = cargo_locks(&root, &profile).unwrap();
        let planned = check(&path, None, &locks).unwrap();
        // Keep the old inode alive: its number must not be reused.
        fs::rename(&artifact, root.join("saved")).unwrap();
        fs::write(&artifact, []).unwrap();
        assert!(check(&path, Some(&planned), &locks).is_err());
        drop(locks);
        assert_eq!(count(), 1);
        fs::hard_link(&artifact, root.join("alias")).unwrap();
        assert_eq!(count(), 0);
        fs::remove_file(root.join("alias")).unwrap();
        // A replaced build lock voids the receipt.
        let build = profile.join(".cargo-build-lock");
        fs::rename(&build, root.join("saved-build")).unwrap();
        fs::write(&build, []).unwrap();
        assert_eq!(count(), 0);
        assert!(path.join("dep-graph.bin").exists());
    }

    #[test]
    fn replaced_lock_or_working_session_after_planning_blocks_reclamation() {
        if !alone(replaced_lock_or_working_session_after_planning_blocks_reclamation) {
            return;
        }
        let (_temp, root, path) = fixture();
        publish(&root, &path);
        let profile = root.join("target/debug");
        let locks = cargo_locks(&root, &profile).unwrap();
        let original = check(&path, None, &locks).unwrap();
        let working = path.with_file_name("s-def-123-working");
        fs::create_dir(&working).unwrap();
        assert!(check(&path, Some(&original), &locks).is_err());
        fs::remove_dir(&working).unwrap();
        for lock in [
            profile.join(".cargo-build-lock"),
            path.with_file_name("s-abc-123.lock"),
        ] {
            let backup = lock.with_extension("saved");
            fs::rename(&lock, &backup).unwrap();
            fs::write(&lock, []).unwrap();
            assert!(check(&path, Some(&original), &locks).is_err());
            fs::rename(backup, &lock).unwrap();
        }
        assert_eq!(fs::read(path.join("dep-graph.bin")).unwrap(), [7; 128]);
    }

    #[test]
    fn external_targets_and_copied_receipts_never_qualify() {
        if !alone(external_targets_and_copied_receipts_never_qualify) {
            return;
        }
        let (_temp, root, path) = fixture();
        publish(&root.join("other"), &path);
        assert!(
            scan(&root, &mut Seen::default())
                .unwrap()
                .sessions
                .is_empty()
        );
        publish(&root, &path);
        let original = check(&path, None, &[]).unwrap();
        let copy = path.with_file_name("s-xyz-456-def");
        fs::create_dir(&copy).unwrap();
        fs::write(copy.with_file_name("s-xyz-456.lock"), []).unwrap();
        fs::copy(path.join("dep-graph.bin"), copy.join("dep-graph.bin")).unwrap();
        assert!(write_receipt(&directory(&copy).unwrap(), &original.digest));
        assert!(check(&copy, None, &[]).is_err());
        let extra = path.join("unexpected.txt");
        fs::write(&extra, "keep me").unwrap();
        assert!(
            scan(&root, &mut Seen::default())
                .unwrap()
                .sessions
                .is_empty()
        );
        assert_eq!(fs::read_to_string(extra).unwrap(), "keep me");
    }

    #[test]
    fn replacement_and_symlink_races_after_planning_preserve_data() {
        if !alone(replacement_and_symlink_races_after_planning_preserve_data) {
            return;
        }
        let (_temp, root, path) = fixture();
        publish(&root, &path);
        let locks = cargo_locks(&root, &root.join("target/debug")).unwrap();
        let original = check(&path, None, &locks).unwrap();
        let sibling = path.with_file_name("saved");
        fs::rename(&path, &sibling).unwrap();
        symlink(&sibling, &path).unwrap();
        assert!(check(&path, Some(&original), &locks).is_err());
        fs::remove_file(&path).unwrap();
        fs::rename(&sibling, &path).unwrap();
        let file = path.join("dep-graph.bin");
        fs::rename(&file, &sibling).unwrap();
        fs::write(&file, [9; 128]).unwrap();
        assert!(check(&path, Some(&original), &locks).is_err());
        assert_eq!(fs::read(&file).unwrap(), [9; 128]);
        fs::remove_file(&file).unwrap();
        symlink(&sibling, &file).unwrap();
        assert!(check(&path, Some(&original), &locks).is_err());
        assert_eq!(fs::read(&sibling).unwrap(), [7; 128]);
    }

    #[test]
    fn doctor_dry_run_and_apply_are_isolated() {
        if !alone(doctor_dry_run_and_apply_are_isolated) {
            return;
        }
        let (_temp, root, path) = fixture();
        publish(&root, &path);
        let opts = |apply| Options {
            roots: vec![root.clone(), root.clone()],
            global: Some(0),
            apply,
            ..Options::default()
        };
        assert_eq!(roots(&opts(false).roots).unwrap().len(), 1);
        doctor(opts(false)).unwrap();
        assert!(path.is_dir());
        let planned = check(&path, None, &[]).unwrap();
        let held = File::open(root.join("target/debug/.cargo-lock")).unwrap();
        held.lock().unwrap();
        assert!(reclaim(&root, &planned).is_err());
        assert!(doctor(opts(true)).is_err());
        assert!(path.exists());
        drop(held);
        fs::create_dir(root.join(".cargo")).unwrap();
        let config = root.join(".cargo/config.toml");
        fs::write(&config, "[build]\ntarget-dir='elsewhere'").unwrap();
        assert!(doctor(opts(true)).is_err());
        assert!(path.is_dir());
        fs::write(&config, "[build]\nbuild-dir='elsewhere'").unwrap();
        assert!(doctor(opts(true)).is_err());
        fs::write(&config, "[invalid").unwrap();
        assert!(doctor(opts(true)).is_err());
        fs::remove_file(config).unwrap();
        // Another doctor has its turn, and holds a Cargo lock for a moment.
        // Wait for it instead of calling the profile busy.
        let turn = take_turns(&BTreeSet::from([root.clone()]), Duration::ZERO);
        let held = File::open(root.join("target/debug/.cargo-lock")).unwrap();
        held.lock().unwrap();
        let other = std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(300));
            drop((held, turn));
        });
        doctor(opts(true)).unwrap();
        other.join().unwrap();
        assert!(!path.exists());
        assert!(path.with_file_name("s-abc-123.lock").is_file());
    }
}
