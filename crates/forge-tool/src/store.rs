//! The shared build store (`~/.forge/store` unless `FORGE_STORE` is set).
//!
//! ```text
//! <store>/v2/blobs/ab/<blake3>[.zst]  one file per distinct output content (cold unshared blobs may be zstd-compressed)
//! <store>/v2/units/ab/<K1>/<K2>         manifest of one compiled unit
//! <store>/v2/incr/ab/<K1>/<K2>          optional portable incremental session record (mtime = LRU)
//! <store>/v2/incr-packs/ab/<pack>.zst   solid zstd-compressed workspace incremental session pack
//! <store>/v2/incr-packs/ab/<id>.chunk   independently compressed incremental block
//! <store>/v2/incr.lock                  dedicated lock for incremental packs and incremental LRU gc
//! <store>/v2/incr-repair.lock           serializes replacement of damaged blocks under incr.lock
//! <store>/v2/incr.gc                    when the last opportunistic incremental LRU sweep ran
//! <store>/v2/inflight/ab/<K1>.lock      in-flight single-flight compilation lock
//! <store>/v2/keys/<blake3(pkg)>/<K1>    opt-in: what went into K1 (see `explain.rs`)
//! <store>/v2/test-verdicts/ab/<key>.verdict  opt-in passing test verdicts (and `.list` test discovery)
//! <store>/v2/stats.log                  one line per hit / stored unit
//! <store>/v2/gc.lock                    shared by writers, exclusive for gc
//! <store>/v2/gc.auto                    when the last automatic collection started
//! ```
//!
//! Blobs are content-addressed, so identical outputs are stored once.
//! Manifests are addressed by the unit's inputs (see `wrapper.rs`). Files
//! enter and leave the store as copy-on-write clones on APFS, Linux
//! filesystems with reflink support and Windows ReFS volumes (Dev Drives):
//! the project's `target/` and the store share the same disk blocks, so
//! neither can corrupt the other. Where cloning is unsupported (or across
//! volumes), Forge falls back to a copy. The subvolumes of one btrfs
//! filesystem are one volume here, although each has its own `st_dev`.
//!
//! Integrity: every blob is named by the BLAKE3 digest of its content and every
//! manifest records the digest and size of each output, so all reads are
//! verified before anything reaches a target directory. `forge store verify`
//! audits a whole store and moves damaged or tampered entries to
//! `<store>/v2/quarantine`; with `FORGE_STORE_VERIFY=1` a build does the same
//! for any entry that fails verification on read (and says so on stderr).
//!
//! Hardening: the directories the store creates are private to their owner
//! (`0700` on Unix), the files it writes are created afresh (`O_EXCL`, `0600`
//! for manifests and logs) and renamed into place, store files are opened
//! without following symbolic links, and keys and blob names must be
//! lowercase BLAKE3 hex so they can never name a path outside their shard.

use std::borrow::Cow;
use std::collections::{BTreeMap, HashMap};
#[cfg(any(target_os = "macos", target_os = "linux"))]
use std::ffi::CString;
use std::ffi::OsStr;
use std::fmt::Write as _;
use std::fs;
use std::io::{self, BufRead, Read, Seek, Write};
#[cfg(any(target_os = "macos", target_os = "linux"))]
use std::os::unix::ffi::OsStrExt;
#[cfg(unix)]
use std::os::unix::fs::{MetadataExt, PermissionsExt};
use std::path::{Component, Path, PathBuf};
#[cfg(target_os = "linux")]
use std::sync::atomic::AtomicUsize;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use crate::hash;

mod chunks;

/// Active on-disk store layout version (`v2` = BLAKE3 content addressing).
pub(crate) const STORE_VERSION: &str = "v2";
/// Previous SHA-256 store layout, cleaned up by `forge store gc` (see
/// [`gc_legacy_v1`]).
const LEGACY_STORE_VERSION: &str = "v1";

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Method {
    Clone,
    Hardlink,
    Copy,
}

impl Method {
    pub fn name(self) -> &'static str {
        match self {
            Method::Clone => "clone",
            Method::Hardlink => "hardlink",
            Method::Copy => "copy",
        }
    }
}

/// Controls how store outputs are restored into target directories.
///
/// Configured via `FORGE_STORE_LINK_MODE=auto|hardlink|copy` (default `auto`).
/// `FORGE_STORE_NO_CLONE` (set to any value) forces [`LinkMode::Copy`] for
/// backwards compatibility.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum LinkMode {
    Auto,
    Hardlink,
    Copy,
}

pub fn link_mode() -> LinkMode {
    if std::env::var_os("FORGE_STORE_NO_CLONE").is_some() {
        return LinkMode::Copy;
    }
    match std::env::var("FORGE_STORE_LINK_MODE").ok().as_deref() {
        Some(v) if v.eq_ignore_ascii_case("copy") => LinkMode::Copy,
        Some(v) if v.eq_ignore_ascii_case("hardlink") => LinkMode::Hardlink,
        _ => LinkMode::Auto,
    }
}

/// Per-output restore policy passed by callers such as the rustc wrapper.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[cfg_attr(not(unix), allow(dead_code))]
pub enum RestorePolicy {
    /// Allow read-only (`0444`) hardlinking of non-empty `.rlib` and IR sidecar
    /// outputs, including sharing an already-linked (`nlink > 1`) blob when the
    /// unit also writes a fresh `.rmeta` for Cargo's freshness check.
    AllowSharedHardlink,
    /// Allow read-only executable (`0555`) hardlinking of non-empty executable
    /// build-script binaries and proc-macro shared libraries (`.so`/`.dylib`)
    /// under explicit `FORGE_STORE_LINK_MODE=hardlink` only (never `auto`),
    /// sharing an already-linked (`nlink > 1`) blob whenever its `mtime` is at
    /// least `min_mtime` (if any).
    AllowSharedExecHardlink,
    /// Allow read-only (`0444`) hardlinking only when the blob is exclusive
    /// (`nlink == 1`, so its `mtime` can be refreshed safely); fall back to
    /// single-pass copy+verify when `nlink > 1`.
    ExclusiveHardlinkOnly,
    /// Never hardlink (e.g. final user binaries, test binaries, `cdylib`/`dylib`,
    /// `.rmeta`, C/C++ native object files, or incremental session files).
    NoHardlink,
}

/// Per-output ingest policy passed by callers such as the rustc wrapper.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[cfg_attr(not(unix), allow(dead_code))]
pub enum IngestPolicy {
    /// Allow read-only (`0444`) hard-link-back on non-reflink filesystems for
    /// non-empty, non-executable `.rlib` and IR sidecar outputs, including
    /// atomically replacing the worktree output with an existing shared store
    /// blob when the unit also writes a fresh `.rmeta`.
    AllowSharedHardlink,
    /// Allow read-only executable (`0555`) hard-link-back on non-reflink
    /// filesystems under explicit `FORGE_STORE_LINK_MODE=hardlink` only (never
    /// `auto`) for non-empty executable build-script binaries and proc-macro
    /// shared libraries (`.so`/`.dylib`). Case A (creating a new blob)
    /// preserves the freshly compiled output's `mtime`; Case B (replacing the
    /// output with an existing blob) succeeds only when the existing blob's
    /// `mtime` is at least `min_mtime`.
    AllowSharedExecHardlink(SystemTime),
    /// Allow hard-link-back when creating a new blob (preserving the worktree
    /// output's `mtime`), and when the blob already exists only replace the
    /// worktree output if the existing blob is already at least as new.
    ExclusiveHardlinkOnly,
    /// Never hard-link-back (e.g. `.rmeta`, final user binaries, test binaries,
    /// `cdylib`/`dylib`, C/C++ native objects, or incremental session files).
    NoHardlink,
}

/// The extensions of the modules the Forge plugin writes next to an rlib for
/// whole-program LTO: the crate's own, and the C and C++ its build script
/// compiled with `FORGE_CC=forge` and `FORGE_CXX=forge`.
pub(crate) const IR_EXTENSIONS: [&str; 2] = ["forge-lto", "forge-c-ir"];

/// Whether `path` is one of those modules ([`IR_EXTENSIONS`]).
pub(crate) fn is_ir_sidecar(path: &Path) -> bool {
    path.extension().is_some_and(|ext| IR_EXTENSIONS.iter().any(|ir| ext.eq_ignore_ascii_case(ir)))
}

/// Strict allowlist of output extensions eligible for read-only (`0444`)
/// hardlinking on non-reflink filesystems.
///
/// Only `.rlib` archives and IR sidecars ([`IR_EXTENSIONS`]) use `0444`
/// hardlinking:
/// - Plain `cargo` always unlinks `.rlib` files before invoking `rustc`,
///   the sidecars are written via temp-file + atomic rename (and
///   proactively unlinked by Forge before recompiling), and post-processing
///   tools (`strip`, `objcopy`, `patchelf`) never mutate either format.
/// - Every Cargo library unit writes a copied `.rmeta` (`0644`) beside the
///   `.rlib`, keeping downstream freshness checks accurate across worktrees.
pub(crate) fn hardlink_eligible_path(path: &Path) -> bool {
    path.extension().is_some_and(|ext| ext.eq_ignore_ascii_case("rlib")) || is_ir_sidecar(path)
}

/// Defense-in-depth allowlist of output paths eligible for opt-in read-only
/// executable (`0555`) hardlinking under `FORGE_STORE_LINK_MODE=hardlink`:
/// - Build-script executables (`build_script_*`, no extension)
/// - Proc-macro shared libraries (`.so` on Linux, `.dylib` on macOS)
///
/// Restricted strictly to explicit `LinkMode::Hardlink` (never `LinkMode::Auto`)
/// because plain `cargo` / `rust-analyzer` overwrite these outputs in place
/// rather than unlinking them first. Callers must additionally verify the Cargo
/// unit kind (`--crate-type bin` with `build_script_*` crate name, or
/// `--crate-type proc-macro`, never `--test`, `cdylib`, `dylib`, or final user
/// binaries) before selecting `AllowSharedExecHardlink`.
#[cfg(unix)]
pub(crate) fn hardlink_exec_eligible_path(path: &Path) -> bool {
    let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
        return false;
    };
    if let Some(ext) = path.extension().and_then(|e| e.to_str()) {
        ext.eq_ignore_ascii_case("so") || ext.eq_ignore_ascii_case("dylib")
    } else {
        name.starts_with("build_script_")
    }
}

#[cfg(unix)]
fn running_as_root() -> bool {
    // SAFETY: `geteuid` has no preconditions and always succeeds.
    unsafe { libc::geteuid() == 0 }
}

/// In-process cache of whether reflink (`FICLONE` / `clonefile`) is supported
/// for a `(src_dev, dst_dev)` filesystem pair so non-reflink filesystems such
/// as Linux `ext4` do not pay a failing `FICLONE` ioctl on every artifact.
#[cfg(unix)]
mod reflink_cache {
    use std::collections::HashMap;
    use std::io;
    use std::sync::{Mutex, OnceLock};

    static CACHE: OnceLock<Mutex<HashMap<(u64, u64), bool>>> = OnceLock::new();

    fn map() -> &'static Mutex<HashMap<(u64, u64), bool>> {
        CACHE.get_or_init(|| Mutex::new(HashMap::new()))
    }

    pub(super) fn get(src_dev: u64, dst_dev: u64) -> Option<bool> {
        map().lock().unwrap_or_else(std::sync::PoisonError::into_inner).get(&(src_dev, dst_dev)).copied()
    }

    pub(super) fn set(src_dev: u64, dst_dev: u64, supported: bool) {
        map().lock().unwrap_or_else(std::sync::PoisonError::into_inner).insert((src_dev, dst_dev), supported);
    }

    /// Errors that indicate the filesystem pair cannot reflink (safe to cache
    /// as `false`), rather than per-file or transient failures such as
    /// `EINVAL` (e.g. btrfs `nodatacow`), `EEXIST`, `ENOENT`, `EACCES`, or
    /// `ENOSPC`.
    #[allow(unreachable_patterns)] // On Linux, ENOTSUP == EOPNOTSUPP.
    pub(super) fn is_unsupported_error(err: &io::Error) -> bool {
        if err.kind() == io::ErrorKind::Unsupported {
            return true;
        }
        matches!(
            err.raw_os_error(),
            Some(libc::EOPNOTSUPP | libc::ENOTSUP | libc::ENOSYS | libc::ENOTTY)
        )
    }
}

/// Whether a clone from the device `src_dev` to `dst_dev` is worth trying.
/// Linux has to try even when they differ: btrfs gives each subvolume its
/// own `st_dev`, and `FICLONE` works between those of one filesystem (often
/// `/` and `/home`). Elsewhere a clone never leaves its device.
#[cfg(unix)]
fn may_clone_between(src_dev: u64, dst_dev: u64) -> bool {
    (src_dev == dst_dev || cfg!(target_os = "linux")) && reflink_cache::get(src_dev, dst_dev) != Some(false)
}

/// Runs `clone`, which clones a file of the device `src_dev` to `dst_dev`,
/// and remembers what that shows of the two. Once they turn out not to
/// clone, it is not run again: it fails with `EXDEV` between devices, and
/// as unsupported within one.
#[cfg(unix)]
fn clone_between(src_dev: u64, dst_dev: u64, clone: impl FnOnce() -> io::Result<()>) -> io::Result<()> {
    if may_clone_between(src_dev, dst_dev) {
        match clone() {
            Ok(()) => {
                reflink_cache::set(src_dev, dst_dev, true);
                return Ok(());
            }
            // `EXDEV` within one device says nothing about it: before
            // Linux 5.18, two mounts of a filesystem did not clone.
            Err(e) if reflink_cache::is_unsupported_error(&e) || (src_dev != dst_dev && is_exdev(&e)) => {
                reflink_cache::set(src_dev, dst_dev, false);
            }
            Err(e) => return Err(e),
        }
    }
    Err(if src_dev == dst_dev { io::ErrorKind::Unsupported.into() } else { io::Error::from_raw_os_error(libc::EXDEV) })
}

/// Sets `file`'s modification time to the filesystem's own current clock.
///
/// Using `futimens(fd, NULL)` (`UTIME_NOW`) on Unix avoids stamping files with
/// high-resolution `CLOCK_REALTIME` ahead of Linux's `CLOCK_REALTIME_COARSE`
/// filesystem clock (which can otherwise make a restored artifact appear up to
/// 4 ms newer than Cargo's `.fingerprint` file created immediately afterward).
pub(crate) fn touch_file_now(file: &fs::File) -> io::Result<()> {
    #[cfg(unix)]
    {
        use std::os::fd::AsRawFd;
        // SAFETY: `file` holds a valid open descriptor and NULL requests `UTIME_NOW`.
        if unsafe { libc::futimens(file.as_raw_fd(), std::ptr::null()) } == 0 {
            Ok(())
        } else {
            Err(io::Error::last_os_error())
        }
    }
    #[cfg(not(unix))]
    {
        file.set_modified(SystemTime::now())
    }
}

#[cfg(unix)]
fn path_dev(path: &Path) -> Option<u64> {
    if let Ok(md) = fs::symlink_metadata(path) {
        return Some(md.dev());
    }
    nearest_existing(path).map(|(_, dev)| dev)
}

/// `path` or its nearest existing ancestor, and the device it is on.
#[cfg(unix)]
fn nearest_existing(path: &Path) -> Option<(PathBuf, u64)> {
    let abs = std::path::absolute(path).ok()?;
    abs.ancestors().find_map(|p| fs::metadata(p).ok().map(|m| (p.to_path_buf(), m.dev())))
}

#[cfg(target_os = "macos")]
fn clone_file(src: &Path, dst: &Path) -> io::Result<()> {
    use std::ffi::{c_char, c_int};
    unsafe extern "C" {
        fn clonefile(src: *const c_char, dst: *const c_char, flags: u32) -> c_int;
    }
    if link_mode() == LinkMode::Copy {
        return Err(io::ErrorKind::Unsupported.into());
    }
    let s = CString::new(src.as_os_str().as_bytes())?;
    let d = CString::new(dst.as_os_str().as_bytes())?;
    // Clone a link at `src` as a link (which the callers then reject as not
    // a regular file), never the file it points to.
    const CLONE_NOFOLLOW: u32 = 0x0001;
    // SAFETY: both are valid NUL-terminated paths.
    if unsafe { clonefile(s.as_ptr(), d.as_ptr(), CLONE_NOFOLLOW) } == 0 { Ok(()) } else { Err(io::Error::last_os_error()) }
}

/// Makes the open file `to` a copy-on-write clone of `from`.
#[cfg(target_os = "linux")]
fn ficlone(from: &fs::File, to: &fs::File) -> io::Result<()> {
    use std::os::fd::AsRawFd;
    // SAFETY: both descriptors stay open for the duration of the call.
    if unsafe { libc::ioctl(to.as_raw_fd(), libc::FICLONE, from.as_raw_fd()) } == 0 { Ok(()) } else { Err(io::Error::last_os_error()) }
}

/// Whether files of the directory `from` can be cloned into `to`. Either
/// may be missing: its nearest existing parent answers for it. Only
/// `FICLONE` knows, so it is tried on two empty files without a name, which
/// show in no directory and leave nothing behind.
///
/// None when it could not be tried: a directory that takes no such file (it
/// is someone else's, it is mounted read-only, or its filesystem has no
/// `O_TMPFILE`) says nothing about what the filesystem does with a clone.
#[cfg(target_os = "linux")]
fn can_reflink(from: &Path, to: &Path) -> Option<bool> {
    use std::os::unix::fs::OpenOptionsExt;
    let ((from, from_dev), (to, to_dev)) = nearest_existing(from).zip(nearest_existing(to))?;
    if let Some(known) = reflink_cache::get(from_dev, to_dev) {
        return Some(known);
    }
    let unnamed = |dir: &Path| fs::File::options().read(true).write(true).mode(0o600).custom_flags(libc::O_TMPFILE).open(dir).ok();
    let (src, dst) = unnamed(&from).zip(unnamed(&to))?;
    reflink_answer(&clone_between(from_dev, to_dev, || ficlone(&src, &dst)))
}

/// What a clone that was tried says of its two directories. Only the errors
/// of a filesystem that has no reflinks, or of two filesystems, are a no.
/// The others are about the attempt (no space left, `nodatacow` on one side).
#[cfg(target_os = "linux")]
fn reflink_answer(tried: &io::Result<()>) -> Option<bool> {
    match tried {
        Ok(()) => Some(true),
        Err(e) if is_exdev(e) || reflink_cache::is_unsupported_error(e) => Some(false),
        Err(_) => None,
    }
}

/// Whether `path`, or its nearest existing parent, is on btrfs: the one
/// filesystem whose directories can have different `st_dev`s.
#[cfg(target_os = "linux")]
fn on_btrfs(path: &Path) -> bool {
    const BTRFS_SUPER_MAGIC: i64 = 0x9123_683E;
    let Some((dir, _)) = nearest_existing(path) else { return false };
    let Ok(dir) = CString::new(dir.as_os_str().as_bytes()) else { return false };
    // SAFETY: a `statfs` holds only integers.
    let mut st: libc::statfs = unsafe { std::mem::zeroed() };
    // SAFETY: `dir` is NUL-terminated, and `st` is where the call writes.
    let known = unsafe { libc::statfs(dir.as_ptr(), &mut st) } == 0;
    known && st.f_type as i64 == BTRFS_SUPER_MAGIC
}

#[cfg(target_os = "linux")]
fn clone_file(src: &Path, dst: &Path) -> io::Result<()> {
    if link_mode() == LinkMode::Copy {
        return Err(io::ErrorKind::Unsupported.into());
    }
    // Never a link, a FIFO or a device: only the regular file at `src`.
    let from = open_nonblocking(src, true)?;
    let md = from.metadata()?;
    let modified = md.modified()?;
    let perms = md.permissions();
    let mut options = fs::File::options();
    options.write(true).create_new(true);
    std::os::unix::fs::OpenOptionsExt::mode(&mut options, perms.mode() & 0o777);
    let to = options.open(dst)?;
    let result = ficlone(&from, &to)
        // Like `clonefile`, keep the modification time: callers rely on it.
        .and_then(|()| to.set_permissions(perms))
        .and_then(|()| to.set_modified(modified));
    if result.is_err() {
        // Callers fall back to creating `dst` themselves.
        drop(to);
        let _ = fs::remove_file(dst);
    }
    result
}

/// Block clone on volumes that share blocks between files (ReFS, which a
/// Dev Drive uses): the new file points at the same clusters until either
/// side writes to them.
#[cfg(windows)]
fn clone_file(src: &Path, dst: &Path) -> io::Result<()> {
    if link_mode() == LinkMode::Copy {
        return Err(io::ErrorKind::Unsupported.into());
    }
    block_clone::clone(src, dst)
}

#[cfg(not(any(target_os = "macos", target_os = "linux", windows)))]
fn clone_file(_src: &Path, _dst: &Path) -> io::Result<()> {
    Err(io::ErrorKind::Unsupported.into())
}

/// Opens `path` (file or directory, following symlinks) for metadata queries
/// only (`FILE_READ_ATTRIBUTES`), sharing full access with concurrent readers
/// and writers.
#[cfg(windows)]
fn open_attributes(path: &Path) -> io::Result<fs::File> {
    use std::os::windows::fs::OpenOptionsExt;
    const FILE_READ_ATTRIBUTES: u32 = 0x0080;
    const FILE_SHARE_ALL: u32 = 0x0000_0001 | 0x0000_0002 | 0x0000_0004;
    const FILE_FLAG_BACKUP_SEMANTICS: u32 = 0x0200_0000;
    fs::File::options()
        .access_mode(FILE_READ_ATTRIBUTES)
        .share_mode(FILE_SHARE_ALL)
        .custom_flags(FILE_FLAG_BACKUP_SEMANTICS)
        .open(path)
}

#[cfg(windows)]
mod block_clone {
    use std::ffi::c_void;
    use std::fs;
    use std::io;
    use std::os::windows::fs::{MetadataExt, OpenOptionsExt};
    use std::os::windows::io::AsRawHandle;
    use std::path::Path;

    unsafe extern "system" {
        fn GetVolumeInformationByHandleW(
            file: *mut c_void, name: *mut u16, name_len: u32, serial: *mut u32,
            max_component: *mut u32, flags: *mut u32, fs_name: *mut u16, fs_name_len: u32,
        ) -> i32;
        fn DeviceIoControl(
            device: *mut c_void, code: u32, input: *const c_void, input_len: u32,
            output: *mut c_void, output_len: u32, returned: *mut u32, overlapped: *mut c_void,
        ) -> i32;
    }

    const FILE_SUPPORTS_BLOCK_REFCOUNTING: u32 = 0x0800_0000;
    const FSCTL_GET_INTEGRITY_INFORMATION: u32 = 0x0009_027C;
    const FSCTL_SET_INTEGRITY_INFORMATION: u32 = 0x0009_C280;
    const FSCTL_SET_SPARSE: u32 = 0x0009_00C4;
    const FSCTL_DUPLICATE_EXTENTS_TO_FILE: u32 = 0x0009_8344;
    const FILE_FLAG_OPEN_REPARSE_POINT: u32 = 0x0020_0000;
    const FILE_ATTRIBUTE_SPARSE_FILE: u32 = 0x0200;
    /// A volume's serial number and whether it shares blocks between
    /// files, if it could be asked.
    pub(super) type Volume = Option<(u32, bool)>;
    /// `ERROR_NOT_SAME_DEVICE`: what [`super::is_exdev`] looks for.
    pub(super) const ERROR_NOT_SAME_DEVICE: i32 = 17;
    /// One request clones less than 4 GiB. A whole number of clusters.
    const CHUNK: u64 = 1 << 30;

    #[repr(C)]
    #[derive(Default)]
    struct IntegrityInformation {
        checksum_algorithm: u16,
        reserved: u16,
        flags: u32,
        checksum_chunk_size: u32,
        cluster_size: u32,
    }

    #[repr(C)]
    struct SetIntegrityInformation {
        checksum_algorithm: u16,
        reserved: u16,
        flags: u32,
    }

    #[repr(C)]
    struct DuplicateExtentsData {
        file_handle: *mut c_void,
        source_offset: i64,
        target_offset: i64,
        byte_count: i64,
    }

    fn control<I, O>(file: &fs::File, code: u32, input: Option<&I>, output: Option<&mut O>) -> io::Result<()> {
        let (input, input_len) = input.map_or((std::ptr::null(), 0), |i| (i as *const I as *const c_void, size_of::<I>() as u32));
        let (output, output_len) = output.map_or((std::ptr::null_mut(), 0), |o| (o as *mut O as *mut c_void, size_of::<O>() as u32));
        let mut returned = 0;
        // SAFETY: the buffers match the lengths passed and outlive the
        // synchronous call; the handle stays open for its duration.
        let ok = unsafe {
            DeviceIoControl(file.as_raw_handle(), code, input, input_len, output, output_len, &mut returned, std::ptr::null_mut())
        };
        if ok != 0 { Ok(()) } else { Err(io::Error::last_os_error()) }
    }

    /// The serial number of the volume holding `file`, and whether that
    /// volume can share blocks between files.
    fn volume(file: &fs::File) -> io::Result<(u32, bool)> {
        let (mut serial, mut flags) = (0, 0);
        // SAFETY: the handle is open, and the call writes only the two
        // integers passed; every other buffer is null with a zero length.
        let ok = unsafe {
            GetVolumeInformationByHandleW(
                file.as_raw_handle(), std::ptr::null_mut(), 0, &mut serial,
                std::ptr::null_mut(), &mut flags, std::ptr::null_mut(), 0,
            )
        };
        if ok == 0 {
            return Err(io::Error::last_os_error());
        }
        Ok((serial, flags & FILE_SUPPORTS_BLOCK_REFCOUNTING != 0))
    }

    /// [`volume`] for the nearest existing ancestor of `path` (links followed).
    pub(super) fn path_volume(path: &Path) -> Option<(u32, bool)> {
        let abs = std::path::absolute(path).ok()?;
        let dir = abs.ancestors().find_map(|p| super::open_attributes(p).ok())?;
        volume(&dir).ok()
    }

    fn integrity(file: &fs::File) -> io::Result<IntegrityInformation> {
        let mut info = IntegrityInformation::default();
        control::<(), _>(file, FSCTL_GET_INTEGRITY_INFORMATION, None, Some(&mut info))?;
        Ok(info)
    }

    /// Clones the regular file `src` (never what a link at it points to)
    /// into a new file `dst` on the same volume, with `src`'s modification
    /// time and read-only attribute. Fails with `Unsupported` where either
    /// volume cannot share blocks, and with `ERROR_NOT_SAME_DEVICE` across
    /// two volumes that both can. Leaves nothing at `dst` on failure.
    pub(super) fn clone(src: &Path, dst: &Path) -> io::Result<()> {
        let from = fs::File::options().read(true).custom_flags(FILE_FLAG_OPEN_REPARSE_POINT).open(src)?;
        let md = from.metadata()?;
        if !md.is_file() {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "not a regular file"));
        }
        let (serial, shares_blocks) = volume(&from)?;
        if !shares_blocks {
            return Err(io::ErrorKind::Unsupported.into());
        }
        let source = integrity(&from)?;
        let to = fs::File::options().read(true).write(true).create_new(true).open(dst)?;
        let result = (|| {
            let (to_serial, to_shares_blocks) = volume(&to)?;
            if to_serial != serial {
                return Err(if to_shares_blocks {
                    io::Error::from_raw_os_error(ERROR_NOT_SAME_DEVICE)
                } else {
                    io::ErrorKind::Unsupported.into()
                });
            }
            // Both files must agree on sparseness and integrity streams,
            // and the target needs its final size before the clone.
            if md.file_attributes() & FILE_ATTRIBUTE_SPARSE_FILE != 0 {
                control::<(), ()>(&to, FSCTL_SET_SPARSE, None, None)?;
            }
            let target = integrity(&to)?;
            if (target.checksum_algorithm, target.flags) != (source.checksum_algorithm, source.flags) {
                let set = SetIntegrityInformation { checksum_algorithm: source.checksum_algorithm, reserved: 0, flags: source.flags };
                control::<_, ()>(&to, FSCTL_SET_INTEGRITY_INFORMATION, Some(&set), None)?;
            }
            let len = md.len();
            to.set_len(len)?;
            // Offsets and lengths are whole clusters. The last one may run
            // past the end of the file; the file keeps the length set above.
            let cluster = u64::from(source.cluster_size);
            if !CHUNK.is_multiple_of(cluster) {
                return Err(io::ErrorKind::Unsupported.into());
            }
            let end = len.div_ceil(cluster) * cluster;
            let mut offset = 0;
            while offset < end {
                let count = (end - offset).min(CHUNK);
                let request = DuplicateExtentsData {
                    file_handle: from.as_raw_handle(),
                    source_offset: offset as i64,
                    target_offset: offset as i64,
                    byte_count: count as i64,
                };
                control::<_, ()>(&to, FSCTL_DUPLICATE_EXTENTS_TO_FILE, Some(&request), None)?;
                offset += count;
            }
            // Like `clonefile`, keep the modification time: callers rely on it.
            to.set_modified(md.modified()?)?;
            to.set_permissions(md.permissions())
        })();
        if result.is_err() {
            drop(to);
            let _ = fs::remove_file(dst);
        }
        result
    }
}

#[cfg(target_os = "macos")]
fn can_replace_clone(path: &Path) -> bool {
    use std::ffi::{c_char, c_int, c_void};
    unsafe extern "C" {
        fn listxattr(path: *const c_char, names: *mut c_char, size: usize, options: c_int) -> isize;
        fn acl_get_link_np(path: *const c_char, acl_type: c_int) -> *mut c_void;
        fn acl_free(acl: *mut c_void) -> c_int;
    }
    const XATTR_NOFOLLOW: c_int = 1;
    const ACL_TYPE_EXTENDED: c_int = 0x100;
    let Ok(path) = CString::new(path.as_os_str().as_bytes()) else { return false };
    // An output's path can carry attributes and access rules independently
    // of its contents. Only reclone plain files.
    // SAFETY: path is NUL-terminated and the query passes no output buffer.
    unsafe {
        if listxattr(path.as_ptr(), std::ptr::null_mut(), 0, XATTR_NOFOLLOW) != 0 {
            return false;
        }
        let acl = acl_get_link_np(path.as_ptr(), ACL_TYPE_EXTENDED);
        if acl.is_null() {
            // Darwin reports ENOENT for an existing file without an ACL.
            return io::Error::last_os_error().kind() == io::ErrorKind::NotFound;
        }
        acl_free(acl);
        false
    }
}

/// No extended attributes, which on Linux also hold POSIX ACLs and security labels.
#[cfg(target_os = "linux")]
fn can_replace_clone(path: &Path) -> bool {
    let Ok(path) = CString::new(path.as_os_str().as_bytes()) else { return false };
    // SAFETY: path is NUL-terminated and the query passes no output buffer.
    match unsafe { libc::llistxattr(path.as_ptr(), std::ptr::null_mut(), 0) } {
        0 => true,
        // ENOTSUP is EOPNOTSUPP on Linux: a filesystem without attributes.
        n if n < 0 => io::Error::last_os_error().raw_os_error() == Some(libc::EOPNOTSUPP),
        _ => false,
    }
}

/// No BSD file flags (`chflags`) on the file.
#[cfg(target_os = "macos")]
fn no_file_flags(md: &fs::Metadata) -> bool {
    std::os::macos::fs::MetadataExt::st_flags(md) == 0
}

/// Non-macOS Unix keeps no BSD `st_flags` in `stat`.
#[cfg(all(unix, not(target_os = "macos")))]
fn no_file_flags(_md: &fs::Metadata) -> bool {
    true
}

/// Copy-on-write clone of `src` at `dst` (which must not exist), or a plain
/// copy where the filesystem cannot clone.
#[cfg(unix)]
pub fn clone_or_copy(src: &Path, dst: &Path) -> io::Result<Method> {
    clone_or_copy_with(src, dst, || clone_file(src, dst), || {})
}

#[cfg(unix)]
fn is_exdev(err: &io::Error) -> bool {
    err.raw_os_error() == Some(libc::EXDEV)
}

#[cfg(windows)]
fn is_exdev(err: &io::Error) -> bool {
    err.raw_os_error() == Some(block_clone::ERROR_NOT_SAME_DEVICE)
}

#[cfg(not(any(unix, windows)))]
fn is_exdev(_err: &io::Error) -> bool {
    false
}

#[cfg(any(unix, test))]
fn clone_or_copy_with(
    src: &Path,
    dst: &Path,
    clone: impl FnOnce() -> io::Result<()>,
    on_exdev: impl FnOnce(),
) -> io::Result<Method> {
    // `clone_file` would clone a link as a link: copy what it points to.
    if fs::symlink_metadata(src).is_ok_and(|md| md.is_file()) {
        match clone() {
            Ok(()) => return Ok(Method::Clone),
            Err(e) if is_exdev(&e) => on_exdev(),
            Err(_) => {}
        }
    }
    copy_new(src, dst)?;
    Ok(Method::Copy)
}

/// Copies `src` to a new file `dst`, with `src`'s permissions. Unlike
/// [`fs::copy`] it fails on any entry already at `dst` (a planted symlink
/// included) instead of writing through it.
pub fn copy_new(src: &Path, dst: &Path) -> io::Result<u64> {
    let mut from = open_nonblocking(src, false)?;
    let perms = from.metadata()?.permissions();
    let mut options = fs::File::options();
    options.write(true).create_new(true);
    #[cfg(unix)]
    std::os::unix::fs::OpenOptionsExt::mode(&mut options, perms.mode() & 0o777);
    let mut to = options.open(dst)?;
    let result = io::copy(&mut from, &mut to).and_then(|n| to.set_permissions(perms).map(|()| n));
    if result.is_err() {
        drop(to);
        let _ = fs::remove_file(dst);
    }
    result
}

/// Opens an existing store file for reading without following a symbolic
/// link at its last component, and checks that what was opened is a
/// regular file (checked on the descriptor, so it cannot be swapped between
/// the check and the read).
pub(crate) fn open_regular(path: &Path) -> io::Result<fs::File> {
    open_nonblocking(path, true)
}

/// Opens `path` for reading and checks, on the descriptor, that it is a
/// regular file. On Unix the open does not block (`O_NONBLOCK`): a FIFO or
/// a device planted where a file belongs would otherwise hang the open or
/// the read until some writer shows up. Blocking reads are restored once
/// the descriptor is known to be a regular file. `no_follow`: a symbolic
/// link at the last component is refused (`O_NOFOLLOW`).
pub(crate) fn open_nonblocking(path: &Path, no_follow: bool) -> io::Result<fs::File> {
    let mut options = fs::File::options();
    options.read(true);
    #[cfg(unix)]
    std::os::unix::fs::OpenOptionsExt::custom_flags(&mut options, libc::O_NONBLOCK | if no_follow { libc::O_NOFOLLOW } else { 0 });
    #[cfg(not(unix))]
    let _ = no_follow;
    let file = options.open(path);
    // ELOOP: the last component is a symlink.
    #[cfg(unix)]
    let file = file.map_err(|e| {
        if no_follow && e.raw_os_error() == Some(libc::ELOOP) {
            return io::Error::new(io::ErrorKind::InvalidData, "store entry is a symbolic link");
        }
        e
    });
    let file = file?;
    if !file.metadata()?.is_file() {
        return Err(io::Error::new(io::ErrorKind::InvalidData, "not a regular store file"));
    }
    #[cfg(unix)]
    {
        use std::os::fd::AsRawFd;
        let fd = file.as_raw_fd();
        // SAFETY: `fd` is open for the lifetime of `file`.
        let flags = unsafe { libc::fcntl(fd, libc::F_GETFL) };
        if flags < 0 || unsafe { libc::fcntl(fd, libc::F_SETFL, flags & !libc::O_NONBLOCK) } < 0 {
            return Err(io::Error::last_os_error());
        }
    }
    Ok(file)
}

/// `mkdir -p` whose new directories are private to their owner (`0700` on
/// Unix). Existing directories keep their mode: a store shared on purpose
/// stays shared.
pub(crate) fn create_private_dir_all(dir: &Path) -> io::Result<()> {
    let mut builder = fs::DirBuilder::new();
    builder.recursive(true);
    #[cfg(unix)]
    std::os::unix::fs::DirBuilderExt::mode(&mut builder, 0o700);
    builder.create(dir)
}

/// Creates the new file `path` (never an entry that was there, symlinks
/// included), readable and writable by its owner only on Unix.
pub(crate) fn create_private_file(path: &Path) -> io::Result<fs::File> {
    let mut options = fs::File::options();
    options.write(true).create_new(true);
    #[cfg(unix)]
    std::os::unix::fs::OpenOptionsExt::mode(&mut options, 0o600);
    options.open(path)
}

/// `FORGE_STORE_VERIFY=1`: quarantine (and report) store entries that fail
/// verification when a build reads them.
pub fn verify_on_read() -> bool {
    std::env::var_os("FORGE_STORE_VERIFY").is_some_and(|v| !v.is_empty() && v != "0")
}

/// Had the file stopped changing at `at`, so that a later write must leave
/// another timestamp? Linux stamps files with a clock that ticks every few
/// milliseconds, and some filesystems only keep whole seconds.
pub fn settled(md: &fs::Metadata, at: SystemTime) -> bool {
    changed(md).is_some_and(|changed| settled_time(changed, at))
}

/// When the file last changed, whatever its modification time says.
pub(crate) fn changed(md: &fs::Metadata) -> Option<SystemTime> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        let secs = u64::try_from(md.ctime()).ok()?;
        Some(UNIX_EPOCH + Duration::new(secs, md.ctime_nsec() as u32))
    }
    #[cfg(not(unix))]
    md.modified().ok()
}

fn settled_time(changed: SystemTime, at: SystemTime) -> bool {
    let nanos = changed.duration_since(UNIX_EPOCH).map_or(0, |d| d.subsec_nanos());
    let margin = match nanos {
        0 => Duration::from_secs(2),
        _ if cfg!(target_os = "macos") => Duration::ZERO,
        _ => Duration::from_millis(20),
    };
    changed + margin < at
}

/// Stable per-file identity (device/volume, 128-bit file id / inode, size, mtime, ctime).
///
/// On Unix, reads `(st_dev, st_ino, st_size, mtime, ctime)` from `fs::Metadata`.
/// On Windows, queries `GetFileInformationByHandleEx` for `FileIdInfo` (128-bit
/// file ID, required for uniqueness on ReFS Dev Drives) and `FileBasicInfo`
/// (`ChangeTime` is the NTFS/ReFS kernel-maintained equivalent of POSIX `ctime`)
/// using a metadata-only handle (`FILE_READ_ATTRIBUTES`), returning `None` on
/// filesystems without stable file IDs or `ChangeTime`.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) struct FileIdentity {
    pub dev: u64,
    pub ino: u128,
    pub len: u64,
    pub mtime: i64,
    pub mtime_nsec: i64,
    pub ctime: i64,
    pub ctime_nsec: i64,
}

/// Result of inspecting a path expected to be a directory in a single open/stat.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum DirIdentity {
    Dir(Option<FileIdentity>),
    NotDir,
    NotFound,
    OtherError,
}

/// The end of a [`FileIdentity::proven_stamp`].
const PROVEN: &str = ":e";

impl FileIdentity {
    #[cfg(unix)]
    pub(crate) fn from_metadata(md: &fs::Metadata) -> Option<Self> {
        Some(Self {
            dev: md.dev(),
            ino: md.ino() as u128,
            len: md.len(),
            mtime: md.mtime(),
            mtime_nsec: md.mtime_nsec(),
            ctime: md.ctime(),
            ctime_nsec: md.ctime_nsec(),
        })
    }

    pub(crate) fn from_file(file: &fs::File) -> Option<Self> {
        #[cfg(unix)]
        {
            Self::from_metadata(&file.metadata().ok()?)
        }
        #[cfg(windows)]
        {
            win_file_id::from_file(file)
        }
        #[cfg(not(any(unix, windows)))]
        {
            let _ = file;
            None
        }
    }

    pub(crate) fn from_path(path: &Path) -> Option<Self> {
        #[cfg(unix)]
        {
            Self::from_metadata(&fs::metadata(path).ok()?)
        }
        #[cfg(windows)]
        {
            win_file_id::from_path(path)
        }
        #[cfg(not(any(unix, windows)))]
        {
            let _ = path;
            None
        }
    }

    /// Checks whether `path` is a directory and captures its `FileIdentity` in
    /// a single `stat` on Unix or a single metadata-only handle open on Windows.
    pub(crate) fn dir_from_path(path: &Path) -> DirIdentity {
        #[cfg(unix)]
        {
            match fs::metadata(path) {
                Ok(md) if md.is_dir() => DirIdentity::Dir(Self::from_metadata(&md)),
                Ok(_) => DirIdentity::NotDir,
                Err(e) if e.kind() == io::ErrorKind::NotFound => DirIdentity::NotFound,
                Err(_) => DirIdentity::OtherError,
            }
        }
        #[cfg(windows)]
        {
            win_file_id::dir_from_path(path)
        }
        #[cfg(not(any(unix, windows)))]
        {
            match fs::metadata(path) {
                Ok(md) if md.is_dir() => DirIdentity::Dir(None),
                Ok(_) => DirIdentity::NotDir,
                Err(e) if e.kind() == io::ErrorKind::NotFound => DirIdentity::NotFound,
                Err(_) => DirIdentity::OtherError,
            }
        }
    }

    /// Reuses an existing `fs::Metadata` on Unix (zero extra `stat` syscalls)
    /// and queries by path on non-Unix platforms.
    pub(crate) fn from_path_with_metadata(path: &Path, md: &fs::Metadata) -> Option<Self> {
        #[cfg(unix)]
        {
            let _ = path;
            Self::from_metadata(md)
        }
        #[cfg(not(unix))]
        {
            let _ = md;
            Self::from_path(path)
        }
    }

    pub(crate) fn same_file(&self, other: &Self) -> bool {
        self.dev == other.dev && self.ino == other.ino
    }

    /// Canonical identity stamp string for `.forge-ids` and sidecar caches.
    /// Contains only ASCII digits/hex (plus optional leading `-` on pre-1970
    /// timestamps) and `:`, never tabs or newlines.
    pub(crate) fn stamp_string(&self) -> String {
        #[cfg(windows)]
        {
            format!(
                "{}:{:032x}:{}:{}:{}:{}:{}",
                self.dev, self.ino, self.len, self.mtime, self.mtime_nsec, self.ctime, self.ctime_nsec,
            )
        }
        #[cfg(not(windows))]
        {
            format!(
                "{}:{}:{}:{}:{}:{}:{}",
                self.dev, self.ino, self.len, self.mtime, self.mtime_nsec, self.ctime, self.ctime_nsec,
            )
        }
    }

    /// Must any later change of this file leave another `ctime`, however soon
    /// it comes? `file` is the open file, for its filesystem. This holds from
    /// the moment the identity was read, so unlike [`Self::settled`] it needs
    /// no time to pass.
    #[cfg(target_os = "linux")]
    pub(crate) fn exact(&self, file: &fs::File) -> bool {
        self.ctime_nsec != 0 && multigrain::stamps(file)
    }

    /// A [`Self::stamp_string`] that [`Self::holds`] at once: nothing was
    /// writing to the file when it was taken, and the identity is
    /// [`Self::exact`]. Earlier versions of Forge never find it.
    #[cfg(target_os = "linux")]
    fn proven_stamp(&self) -> String {
        format!("{}{PROVEN}", self.stamp_string())
    }

    /// Is this the identity `stamp` was made of, and can no file that changed
    /// since have it? `at` is when the caller started to look.
    pub(crate) fn holds(&self, stamp: &str, at: SystemTime) -> bool {
        match stamp.strip_suffix(PROVEN) {
            Some(stamp) => stamp == self.stamp_string(),
            None => self.settled(at) && stamp == self.stamp_string(),
        }
    }

    pub(crate) fn settled(&self, at: SystemTime) -> bool {
        let to_time = |secs: i64, nsec: i64| -> Option<SystemTime> {
            let secs = u64::try_from(secs).ok()?;
            let nsec = u32::try_from(nsec).ok()?;
            Some(UNIX_EPOCH + Duration::new(secs, nsec))
        };
        let Some(ctime) = to_time(self.ctime, self.ctime_nsec) else { return false };
        #[cfg(windows)]
        let changed = match to_time(self.mtime, self.mtime_nsec) {
            Some(mtime) => ctime.max(mtime),
            None => return false,
        };
        #[cfg(not(windows))]
        let changed = ctime;
        settled_time(changed, at)
    }
}

/// Multigrain timestamps (Linux 6.13): a file whose `ctime` was read gets a
/// fine-grained one, different from it, at its next change, instead of the
/// time of the last tick.
#[cfg(target_os = "linux")]
mod multigrain {
    use std::ffi::CStr;
    use std::fs::File;
    use std::os::fd::AsRawFd;
    use std::sync::OnceLock;

    /// The filesystems on disk that had them from the start (`FS_MGTIME`).
    /// ext4 shares its number with ext2, which only keeps whole seconds
    /// ([`super::FileIdentity::exact`] refuses those).
    ///
    /// Not tmpfs, which has them too: a program that maps one of its files
    /// and reads a page before it writes there changes no time at all.
    const EXT4: i64 = 0xEF53;
    const XFS: i64 = 0x5846_5342;
    const BTRFS: i64 = 0x9123_683E;

    /// Does the filesystem of the open file `file` have them?
    pub(super) fn stamps(file: &File) -> bool {
        static KERNEL: OnceLock<bool> = OnceLock::new();
        *KERNEL.get_or_init(|| release().is_some_and(|release| since_6_13(&release)))
            && matches!(filesystem(file), Some(EXT4 | XFS | BTRFS))
    }

    fn filesystem(file: &File) -> Option<i64> {
        // SAFETY: a `statfs` holds only integers.
        let mut st: libc::statfs = unsafe { std::mem::zeroed() };
        // SAFETY: the descriptor is open, and `st` is where the call writes.
        (unsafe { libc::fstatfs(file.as_raw_fd(), &mut st) } == 0).then_some(st.f_type as i64)
    }

    fn release() -> Option<String> {
        // SAFETY: a `utsname` holds only character arrays.
        let mut name: libc::utsname = unsafe { std::mem::zeroed() };
        // SAFETY: `name` is where the call writes.
        if unsafe { libc::uname(&mut name) } != 0 {
            return None;
        }
        // SAFETY: the kernel ends each of its strings with a NUL.
        Some(unsafe { CStr::from_ptr(name.release.as_ptr()) }.to_str().ok()?.to_owned())
    }

    pub(super) fn since_6_13(release: &str) -> bool {
        let mut numbers = release.split(|c: char| !c.is_ascii_digit()).map(str::parse::<u32>);
        matches!((numbers.next(), numbers.next()), (Some(Ok(major)), Some(Ok(minor))) if (major, minor) >= (6, 13))
    }
}

/// A read lease on a file (`F_SETLEASE`): proof that nobody opened it for
/// writing since. It is only given while no writer has the file open or
/// mapped, and an open for writing breaks it first. A rename, a link and a
/// new date leave it, and so does an open for reading that empties the file
/// (`O_RDONLY | O_TRUNC`): the length shows that one. A writer waits only as
/// long as this is held.
#[cfg(target_os = "linux")]
struct ReadLease(fs::File);

#[cfg(target_os = "linux")]
impl ReadLease {
    /// Each holds a descriptor: a tool that stages thousands of files at once
    /// does without.
    const MOST: usize = 128;

    fn held() -> &'static AtomicUsize {
        static HELD: AtomicUsize = AtomicUsize::new(0);
        &HELD
    }

    /// Leases the open file `file`, which must be open for reading only.
    fn take(file: &fs::File) -> Option<Self> {
        use std::os::fd::AsRawFd;
        // `<asm-generic/fcntl.h>`, missing from the `libc` crate.
        const F_SETSIG: libc::c_int = 10;
        if Self::held().fetch_add(1, Ordering::Relaxed) >= Self::MOST {
            Self::held().fetch_sub(1, Ordering::Relaxed);
            return None;
        }
        let Ok(file) = file.try_clone() else {
            Self::held().fetch_sub(1, Ordering::Relaxed);
            return None;
        };
        let lease = Self(file);
        let fd = lease.0.as_raw_fd();
        // A broken lease sends a signal to its owner. SIGIO, the default,
        // would end the process: ask for one that is ignored, then for none.
        // SAFETY: `fd` is open, and these commands take an integer.
        let given = unsafe {
            libc::fcntl(fd, F_SETSIG, libc::SIGURG) == 0
                && libc::fcntl(fd, libc::F_SETLEASE, libc::F_RDLCK) == 0
                && libc::fcntl(fd, libc::F_SETOWN, 0) == 0
        };
        given.then_some(lease)
    }

    /// The identity the file has now, if it still has the bytes of the
    /// version `verified`, read under this lease, and any later change must
    /// show in it.
    fn identity(&self, verified: &fs::Metadata) -> Option<FileIdentity> {
        use std::os::fd::AsRawFd;
        // In this order: a write before this line broke the lease, and a
        // write after it changes the `ctime` read here.
        let id = FileIdentity::from_file(&self.0)?;
        let before = FileIdentity::from_metadata(verified)?;
        let same = id.same_file(&before) && (id.len, id.mtime, id.mtime_nsec) == (before.len, before.mtime, before.mtime_nsec);
        // SAFETY: the descriptor is open.
        let unbroken = unsafe { libc::fcntl(self.0.as_raw_fd(), libc::F_GETLEASE) } == libc::F_RDLCK;
        (same && unbroken && id.exact(&self.0)).then_some(id)
    }
}

#[cfg(target_os = "linux")]
impl Drop for ReadLease {
    fn drop(&mut self) {
        use std::os::fd::AsRawFd;
        // Like [`FileLock`]: a child forked meanwhile shares the open file.
        // SAFETY: the descriptor is open.
        unsafe { libc::fcntl(self.0.as_raw_fd(), libc::F_SETLEASE, libc::F_UNLCK) };
        Self::held().fetch_sub(1, Ordering::Relaxed);
    }
}

#[cfg(windows)]
mod win_file_id {
    use std::ffi::c_void;
    use std::fs;
    use std::io;
    use std::os::windows::io::AsRawHandle;
    use std::path::Path;

    use super::{DirIdentity, FileIdentity};

    const FILE_BASIC_INFO_CLASS: u32 = 0;
    const FILE_STANDARD_INFO_CLASS: u32 = 1;
    const FILE_ID_INFO_CLASS: u32 = 18;
    const FILE_ATTRIBUTE_DIRECTORY: u32 = 0x10;
    /// 100-nanosecond ticks between 1601-01-01 and 1970-01-01.
    const WINDOWS_TO_UNIX_EPOCH_TICKS: i64 = 116_444_736_000_000_000;

    #[repr(C)]
    #[derive(Default)]
    struct FileBasicInfo {
        creation_time: i64,
        last_access_time: i64,
        last_write_time: i64,
        change_time: i64,
        file_attributes: u32,
        _pad: u32,
    }

    #[repr(C)]
    #[derive(Default)]
    struct FileStandardInfo {
        allocation_size: i64,
        end_of_file: i64,
        number_of_links: u32,
        delete_pending: u8,
        directory: u8,
        _pad: [u8; 2],
    }

    #[repr(C)]
    #[derive(Default)]
    struct FileIdInfo {
        volume_serial_number: u64,
        file_id: [u8; 16],
    }

    unsafe extern "system" {
        fn GetFileInformationByHandleEx(
            file: *mut c_void,
            info_class: u32,
            info: *mut c_void,
            buffer_size: u32,
        ) -> i32;
    }

    /// # Safety
    ///
    /// `T` must match the exact Win32 structure layout expected by `info_class`.
    unsafe fn query<T: Default>(file: &fs::File, info_class: u32) -> Option<T> {
        let mut out = T::default();
        // SAFETY: `file` is a valid open handle, the caller guarantees `T`
        // matches `info_class`, and `out` lives for the synchronous Win32 call.
        let ok = unsafe {
            GetFileInformationByHandleEx(
                file.as_raw_handle(),
                info_class,
                (&mut out as *mut T).cast::<c_void>(),
                size_of::<T>() as u32,
            )
        };
        (ok != 0).then_some(out)
    }

    fn filetime_to_unix(ticks: i64) -> Option<(i64, i64)> {
        if ticks <= 0 {
            return None;
        }
        let unix_ticks = ticks.checked_sub(WINDOWS_TO_UNIX_EPOCH_TICKS)?;
        let secs = unix_ticks.div_euclid(10_000_000);
        let nsec = unix_ticks.rem_euclid(10_000_000) * 100;
        Some((secs, nsec))
    }

    fn finish_identity(file: &fs::File, basic: &FileBasicInfo, is_dir: bool) -> Option<FileIdentity> {
        // SAFETY: `FILE_ID_INFO_CLASS` (18) fills `FILE_ID_INFO`, matching `FileIdInfo`.
        let id_info: FileIdInfo = unsafe { query(file, FILE_ID_INFO_CLASS)? };
        let ino = u128::from_le_bytes(id_info.file_id);
        if id_info.volume_serial_number == 0 || ino == 0 {
            return None;
        }
        let (mtime, mtime_nsec) = filetime_to_unix(basic.last_write_time)?;
        let (ctime, ctime_nsec) = filetime_to_unix(basic.change_time)?;
        let len = if is_dir {
            0
        } else {
            // SAFETY: `FILE_STANDARD_INFO_CLASS` (1) fills `FILE_STANDARD_INFO`, matching `FileStandardInfo`.
            let standard: FileStandardInfo = unsafe { query(file, FILE_STANDARD_INFO_CLASS)? };
            u64::try_from(standard.end_of_file).ok()?
        };
        Some(FileIdentity {
            dev: id_info.volume_serial_number,
            ino,
            len,
            mtime,
            mtime_nsec,
            ctime,
            ctime_nsec,
        })
    }

    pub(super) fn from_file(file: &fs::File) -> Option<FileIdentity> {
        // SAFETY: `FILE_BASIC_INFO_CLASS` (0) fills `FILE_BASIC_INFO`, matching `FileBasicInfo`.
        let basic: FileBasicInfo = unsafe { query(file, FILE_BASIC_INFO_CLASS)? };
        let is_dir = basic.file_attributes & FILE_ATTRIBUTE_DIRECTORY != 0;
        finish_identity(file, &basic, is_dir)
    }

    pub(super) fn from_path(path: &Path) -> Option<FileIdentity> {
        let file = super::open_attributes(path).ok()?;
        from_file(&file)
    }

    pub(super) fn dir_from_path(path: &Path) -> DirIdentity {
        let file = match super::open_attributes(path) {
            Ok(file) => file,
            Err(e) if e.kind() == io::ErrorKind::NotFound => return DirIdentity::NotFound,
            Err(_) => return DirIdentity::OtherError,
        };
        // SAFETY: `FILE_BASIC_INFO_CLASS` (0) fills `FILE_BASIC_INFO`, matching `FileBasicInfo`.
        let Some(basic) = (unsafe { query::<FileBasicInfo>(&file, FILE_BASIC_INFO_CLASS) }) else {
            return DirIdentity::OtherError;
        };
        if basic.file_attributes & FILE_ATTRIBUTE_DIRECTORY == 0 {
            return DirIdentity::NotDir;
        }
        DirIdentity::Dir(finish_identity(&file, &basic, true))
    }
}

/// Bytes of `path` that no clone shares: 0 for a file whose blocks are all
/// shared with a clone. APFS reports the same private size for every hard
/// link to an inode, so `du` accounts for the link count. `None` where the
/// OS cannot tell.
#[cfg(target_os = "macos")]
pub fn private_size(path: &Path) -> Option<u64> {
    use std::os::fd::AsRawFd;
    /// `EF_MAY_SHARE_BLOCKS`: the file is a clone, or was cloned.
    const MAY_SHARE_BLOCKS: u64 = 0x1;
    /// `EF_IS_SPARSE`: part of the file has no blocks.
    const IS_SPARSE: u64 = 0x10;
    let (size, flags) = private_size_and_flags(path)?;
    // APFS gives a file its blocks when it is written out, and the last
    // close of a descriptor open for writing does that. A child forked by
    // another thread has such a descriptor until its `exec`: the file is
    // whole and closed here, and none of its blocks are its own yet. They
    // would pass for blocks shared with a clone. Writing the file out
    // settles it; a file that was never cloned and has blocks to wait for
    // is the only one asked twice.
    if flags & MAY_SHARE_BLOCKS == 0
        && (size == 0 || flags & IS_SPARSE != 0)
        && let Ok(file) = open_regular(path)
        && file.metadata().is_ok_and(|md| md.len() > 0)
        // SAFETY: `file` is an open descriptor.
        && unsafe { libc::fsync(file.as_raw_fd()) } == 0
        && let Some((settled, _)) = private_size_and_flags(path)
    {
        return Some(settled);
    }
    Some(size)
}

/// What APFS says of `path` now: its private bytes, and its `EF_*` flags.
#[cfg(target_os = "macos")]
fn private_size_and_flags(path: &Path) -> Option<(u64, u64)> {
    use std::ffi::{c_char, c_int, c_void};
    #[repr(C)]
    struct AttrList {
        bitmapcount: u16,
        reserved: u16,
        commonattr: u32,
        volattr: u32,
        dirattr: u32,
        fileattr: u32,
        forkattr: u32,
    }
    #[repr(C, packed(4))]
    struct Buf {
        len: u32,
        size: i64,
        flags: u64,
    }
    unsafe extern "C" {
        fn getattrlist(path: *const c_char, list: *mut c_void, buf: *mut c_void, size: usize, options: u32) -> c_int;
    }
    const ATTR_CMNEXT_PRIVATESIZE: u32 = 0x8;
    const ATTR_CMNEXT_EXT_FLAGS: u32 = 0x200;
    const FSOPT_NOFOLLOW: u32 = 0x1;
    const FSOPT_ATTR_CMN_EXTENDED: u32 = 0x20;
    let p = CString::new(path.as_os_str().as_bytes()).ok()?;
    let mut list = AttrList { bitmapcount: 5, reserved: 0, commonattr: 0, volattr: 0, dirattr: 0, fileattr: 0, forkattr: ATTR_CMNEXT_PRIVATESIZE | ATTR_CMNEXT_EXT_FLAGS };
    let mut buf = Buf { len: 0, size: 0, flags: 0 };
    // SAFETY: the buffers are valid for the sizes passed.
    let r = unsafe {
        getattrlist(
            p.as_ptr(),
            (&raw mut list).cast(),
            (&raw mut buf).cast(),
            size_of::<Buf>(),
            FSOPT_NOFOLLOW | FSOPT_ATTR_CMN_EXTENDED,
        )
    };
    let (len, size, flags) = (buf.len, buf.size, buf.flags);
    (r == 0 && len as usize >= size_of::<Buf>() && size >= 0).then_some((size as u64, flags))
}

#[cfg(target_os = "linux")]
pub fn private_size(path: &Path) -> Option<u64> {
    use std::os::fd::AsRawFd;
    const FS_IOC_FIEMAP: u64 = 0xC020_660B;
    const FIEMAP_FLAG_SYNC: u32 = 0x0000_0001;
    const FIEMAP_EXTENT_LAST: u32 = 0x0001;
    const FIEMAP_EXTENT_SHARED: u32 = 0x2000;
    const BATCH: usize = 64;
    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    struct FiemapExtent {
        fe_logical: u64,
        fe_physical: u64,
        fe_length: u64,
        fe_reserved64: [u64; 2],
        fe_flags: u32,
        fe_reserved: [u32; 3],
    }
    #[repr(C)]
    struct Fiemap {
        fm_start: u64,
        fm_length: u64,
        fm_flags: u32,
        fm_mapped_extents: u32,
        fm_extent_count: u32,
        fm_reserved: u32,
        fm_extents: [FiemapExtent; BATCH],
    }
    let file = open_nonblocking(path, true).ok()?;
    if file.metadata().ok()?.blocks() == 0 {
        return Some(0);
    }
    let (mut private, mut shared, mut start) = (0u64, 0u64, 0u64);
    loop {
        let mut fm = Fiemap {
            fm_start: start,
            fm_length: u64::MAX,
            // btrfs maps a rewrite that is not yet on disk to the old, shared extent.
            fm_flags: if start == 0 { FIEMAP_FLAG_SYNC } else { 0 },
            fm_mapped_extents: 0,
            fm_extent_count: BATCH as u32,
            fm_reserved: 0,
            fm_extents: [FiemapExtent::default(); BATCH],
        };
        // SAFETY: `fm` holds room for the `fm_extent_count` extents it asks for.
        if unsafe { libc::ioctl(file.as_raw_fd(), FS_IOC_FIEMAP as libc::Ioctl, &raw mut fm) } != 0 {
            return None;
        }
        let extents = &fm.fm_extents[..(fm.fm_mapped_extents as usize).min(BATCH)];
        let Some(last) = extents.last() else { break };
        for e in extents {
            // Unwritten (preallocated) and inline extents hold blocks of their own too.
            if e.fe_flags & FIEMAP_EXTENT_SHARED != 0 {
                shared = shared.saturating_add(e.fe_length);
            } else {
                private = private.saturating_add(e.fe_length);
            }
        }
        let next = last.fe_logical.saturating_add(last.fe_length);
        if last.fe_flags & FIEMAP_EXTENT_LAST != 0 || next <= start {
            break;
        }
        start = next;
    }
    // After the sync, so that it counts what compression left on disk.
    let allocated = file.metadata().ok()?.blocks().saturating_mul(512);
    // Extent lengths are logical while `allocated` is what compression left.
    Some(match (private, shared) {
        (_, 0) => allocated,
        (0, _) => 0,
        (private, shared) => (u128::from(allocated) * u128::from(private) / (u128::from(private) + u128::from(shared))) as u64,
    })
}

#[cfg(all(unix, not(any(target_os = "macos", target_os = "linux"))))]
pub fn private_size(_path: &Path) -> Option<u64> {
    None
}

pub fn now_secs() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0)
}

pub(crate) fn esc(s: &str) -> Cow<'_, str> {
    let mut chars = s.match_indices(['\\', '\n', '\t', '\r']).peekable();
    if chars.peek().is_none() {
        return Cow::Borrowed(s);
    }
    let mut escaped = String::with_capacity(s.len() + 1);
    let mut start = 0;
    for (i, matched) in chars {
        escaped.push_str(&s[start..i]);
        escaped.push_str(match matched.as_bytes()[0] {
            b'\\' => "\\\\",
            b'\n' => "\\n",
            b'\t' => "\\t",
            _ => "\\r",
        });
        start = i + 1;
    }
    escaped.push_str(&s[start..]);
    Cow::Owned(escaped)
}

pub(crate) fn unesc(s: &str) -> String {
    if !s.contains('\\') {
        return s.to_owned();
    }
    let mut out = String::with_capacity(s.len());
    let mut it = s.chars();
    while let Some(c) = it.next() {
        if c != '\\' {
            out.push(c);
            continue;
        }
        match it.next() {
            Some('n') => out.push('\n'),
            Some('t') => out.push('\t'),
            Some('r') => out.push('\r'),
            Some(o) => out.push(o),
            None => {}
        }
    }
    out
}

/// Blob names and store keys: 64 lowercase hex digits (a BLAKE3 digest). Nothing
/// else is ever joined to a store path: `..`, `/` or a short name could
/// escape the shard, or panic when the shard prefix is sliced off.
pub(crate) fn valid_blob_id(s: &str) -> bool {
    s.len() == 64 && s.bytes().all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
}

/// Extension appended to cold single-link blobs compressed at rest with zstd.
const COMPRESSED_BLOB_SUFFIX: &str = ".zst";

/// Zstandard compression level used for cold local blobs (matches S3 L2 so
/// compressed local blobs can be uploaded directly without re-compression).
const LOCAL_ZSTD_LEVEL: i32 = crate::s3::ZSTD_LEVEL;

/// Maximum Zstandard decoder window log for local compressed blobs (32 MiB).
const MAX_LOCAL_ZSTD_WINDOW_LOG: u32 = crate::s3::MAX_BLOB_ZSTD_WINDOW_LOG;

/// Minimum raw size for cold compression: tiny blobs occupy a single block
/// anyway and gain nothing from zstd framing.
const MIN_COMPRESS_BLOB_BYTES: u64 = 4096;

/// Minimum byte savings required to keep a compressed blob over raw.
const MIN_COMPRESS_SAVINGS_BYTES: u64 = 1024;

/// Maximum raw blob size eligible for cold compression (512 MiB, matching
/// [`crate::s3::MAX_BLOB_DECOMPRESSED`]).
const MAX_COMPRESS_BLOB_BYTES: u64 = crate::s3::MAX_BLOB_DECOMPRESSED as u64;

/// Hard upper bound on decompressed bytes when reading/verifying a local
/// `.zst` blob whose uncompressed size is not specified (1 GiB).
const MAX_LOCAL_BLOB_DECOMPRESSED: u64 = 1 << 30;

/// How long a raw unshared blob (and every unit referencing it) must remain
/// untouched before `gc` compresses it at rest.
pub const COLD_BLOB_AGE: Duration = Duration::from_secs(24 * 3600);

/// Default LRU disk budget for workspace incremental session packs in
/// `v2/incr-packs/` (384 MiB). Set `store.incr_max_size = "0"` or
/// `FORGE_STORE_INCR_MAX_SIZE=0` to disable incremental pack caching.
pub const DEFAULT_INCR_MAX_BYTES: u64 = 384 << 20;

/// Solid V2 packs have a smaller decode limit than block-based V3 packs.
const MAX_INCREMENTAL_SESSION_BYTES: u64 = 256 << 20;
pub(crate) const MAX_INCREMENTAL_RAW_BYTES: u64 = chunks::RAW_LIMIT;

/// Maximum number of files permitted inside one `FINCR002` incremental pack.
pub const MAX_INCR_FILES: u32 = 4096;

/// Maximum byte length of a relative subpath inside a `FINCR002` pack.
const MAX_INCR_NAME_LEN: usize = 4096;

/// Fast zstd compression level used for workspace incremental session packs.
pub const INCR_ZSTD_LEVEL: i32 = 1;

/// Magic header for deterministic solid-zstd workspace incremental packs.
const INCR_PACK_MAGIC: [u8; 8] = *b"FINCR002";

/// Minimum interval between opportunistic inline incremental LRU sweeps.
const INCR_GC_INTERVAL: Duration = Duration::from_secs(30);

/// Per-pack compressed size cap derived from `incr_max_bytes` so one mega-crate
/// cannot thrash the entire incremental LRU pool.
pub fn max_incremental_pack_bytes(incr_max_bytes: u64) -> u64 {
    if incr_max_bytes == 0 {
        return 0;
    }
    (incr_max_bytes / 4).clamp(16 << 20, 128 << 20)
}

/// Target byte count for incremental LRU eviction (85% watermark).
pub fn incr_gc_target(max_bytes: u64) -> u64 {
    ((max_bytes as u128 * 85) / 100) as u64
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum BlobEntry<'a> {
    Raw(&'a str),
    Compressed(&'a str),
}

impl<'a> BlobEntry<'a> {
    fn sha(self) -> &'a str {
        match self {
            BlobEntry::Raw(sha) | BlobEntry::Compressed(sha) => sha,
        }
    }
}

fn parse_blob_entry_name(name: &str) -> Option<BlobEntry<'_>> {
    if valid_blob_id(name) {
        return Some(BlobEntry::Raw(name));
    }
    if let Some(sha) = name.strip_suffix(COMPRESSED_BLOB_SUFFIX)
        && valid_blob_id(sha)
    {
        return Some(BlobEntry::Compressed(sha));
    }
    None
}

// Short dep-info templates and diagnostics travel in the unit manifest. The
// digest covers the original bytes just as it does for a separate blob.
const MAX_INLINE: usize = 256 << 10;
const MAX_INLINE_HEX: usize = 32 << 10;

pub(crate) fn inline_parts(reference: &str) -> Option<(&str, &str)> {
    let (sha, hex) = reference.strip_prefix("lz4:")?.split_once(':')?;
    // The payload is hex: [`decode_inline`] can read nothing else. Checking it
    // here keeps `Manifest::parse` from accepting a reference every read then
    // fails on, which would stay a permanent miss instead of a damaged entry.
    (valid_blob_id(sha) && (8..=MAX_INLINE_HEX).contains(&hex.len())
        && hex.len().is_multiple_of(2) && hex.bytes().all(|b| b.is_ascii_hexdigit()))
        .then_some((sha, hex))
}

pub(crate) fn valid_replay(reference: &str) -> bool {
    valid_blob_id(reference) || inline_parts(reference).is_some()
}

const BLOB_TRANSITION_ATTEMPTS: usize = 3;

/// Returns `true` when `err` indicates that a blob representation is absent or
/// (when `allow_delete_pending` is true, i.e. on Windows NTFS) in
/// `STATUS_DELETE_PENDING` while a concurrent `gc` compression or promotion
/// unlinks it after publishing the alternate representation (`<sha>` <->
/// `<sha>.zst`).
///
/// NTFS reports `ERROR_ACCESS_DENIED` (`PermissionDenied`, OS error 5) when
/// opening a path that has been unlinked while another reader still holds an
/// open handle. Callers falling through on this predicate must preserve any
/// non-`NotFound` error if all retries and both representations fail.
fn is_missing_or_delete_pending(err: &io::Error, allow_delete_pending: bool) -> bool {
    err.kind() == io::ErrorKind::NotFound
        || (allow_delete_pending && err.kind() == io::ErrorKind::PermissionDenied)
}

fn is_missing_or_win_delete_pending(err: &io::Error) -> bool {
    is_missing_or_delete_pending(err, cfg!(windows))
}

/// Whether a failed [`Store::promote_compressed_blob`] still leaves the hit
/// servable by streaming straight from `<sha>.zst`, as a busy `gc` does: the
/// store could not write `v2/tmp/`, `gc.lock` or the raw blob. Corrupt data
/// is not one of these: it must fail the restore so the unit is rebuilt.
fn promotion_failure_can_stream(err: &io::Error) -> bool {
    matches!(
        err.kind(),
        io::ErrorKind::PermissionDenied
            | io::ErrorKind::ReadOnlyFilesystem
            | io::ErrorKind::StorageFull
            | io::ErrorKind::QuotaExceeded
    )
}

/// Combines retryable raw/`.zst` lookup errors from a single attempt,
/// preserving any non-`NotFound` error (such as Windows `PermissionDenied`)
/// over `NotFound` so genuine access errors are never overwritten with
/// `NotFound`.
fn merge_retryable_blob_err(slot: &mut Option<io::Error>, err: io::Error) {
    if slot.as_ref().is_none_or(|prev| prev.kind() == io::ErrorKind::NotFound) {
        *slot = Some(err);
    }
}

fn backoff_blob_retry(last_err: Option<&io::Error>, allow_delete_pending: bool) {
    if allow_delete_pending && last_err.is_some_and(|e| e.kind() == io::ErrorKind::PermissionDenied) {
        std::thread::sleep(Duration::from_millis(1));
    } else {
        std::thread::yield_now();
    }
}

/// Tries `try_raw` then `try_zst` across concurrent `<sha>` <-> `<sha>.zst`
/// transitions.
///
/// On Windows (`allow_delete_pending == true`), `PermissionDenied` on one
/// representation falls through to the alternate representation (and retries)
/// to tolerate NTFS `STATUS_DELETE_PENDING`. If every attempt fails, any
/// non-`NotFound` error from the final pass is preserved rather than being
/// overwritten by `NotFound`.
///
/// On Unix (`allow_delete_pending == false`), only `NotFound` falls through or
/// retries; `PermissionDenied` fails immediately on the first attempt.
fn retry_raw_or_compressed<T>(
    mut try_raw: impl FnMut() -> io::Result<T>,
    mut try_zst: impl FnMut() -> io::Result<T>,
    allow_delete_pending: bool,
) -> io::Result<T> {
    let mut last_err = None;
    for attempt in 0..BLOB_TRANSITION_ATTEMPTS {
        let mut iter_err = None;
        match try_raw() {
            Ok(val) => return Ok(val),
            Err(e) if is_missing_or_delete_pending(&e, allow_delete_pending) => {
                merge_retryable_blob_err(&mut iter_err, e);
            }
            Err(e) => return Err(e),
        }
        match try_zst() {
            Ok(val) => return Ok(val),
            Err(e) if is_missing_or_delete_pending(&e, allow_delete_pending) => {
                merge_retryable_blob_err(&mut iter_err, e);
            }
            Err(e) => return Err(e),
        }
        last_err = iter_err;
        if attempt + 1 < BLOB_TRANSITION_ATTEMPTS {
            backoff_blob_retry(last_err.as_ref(), allow_delete_pending);
        }
    }
    Err(last_err.unwrap_or_else(|| io::Error::new(io::ErrorKind::NotFound, "blob not found")))
}

/// Renames a directory whose files were just written, with `rename`. Windows
/// may refuse for a moment, while a virus scanner or an indexer has one of them
/// open (rust-lang/rust#86929): on `PermissionDenied`, and while `retry` says
/// so, it is tried three more times, 50 ms apart.
fn retry_denied(retry: impl Fn() -> bool, mut rename: impl FnMut() -> io::Result<()>) -> io::Result<()> {
    for _ in 0..3 {
        match rename() {
            Err(e) if e.kind() == io::ErrorKind::PermissionDenied && retry() => std::thread::sleep(Duration::from_millis(50)),
            done => return done,
        }
    }
    rename()
}

/// Checks whether a raw `<sha>` blob is genuinely live (not a Windows NTFS
/// delete-pending directory entry whose metadata is still visible via
/// `FindFirstFileW` while `CreateFileW` fails with `ERROR_ACCESS_DENIED`).
fn raw_blob_live(raw: &Path, expected_size: Option<u64>) -> bool {
    let md = if cfg!(windows) {
        open_regular(raw).and_then(|f| f.metadata())
    } else {
        fs::symlink_metadata(raw)
    };
    md.is_ok_and(|md| md.is_file() && expected_size.is_none_or(|sz| md.len() == sz))
}

fn store_file_metadata(path: &Path, size: Option<u64>) -> io::Result<fs::Metadata> {
    let md = fs::symlink_metadata(path)?;
    if !md.is_file() {
        return Err(io::Error::new(io::ErrorKind::InvalidData, "not a regular store file"));
    }
    if size.is_some_and(|size| size != md.len()) {
        return Err(io::Error::new(io::ErrorKind::InvalidData, "store file truncated or incorrect size"));
    }
    Ok(md)
}

fn read_verified(path: &Path, sha: &str, size: Option<u64>, bytes: &mut Vec<u8>) -> io::Result<fs::File> {
    let md = store_file_metadata(path, size)?;
    read_verified_file(path, sha, md.len(), bytes)
}

fn read_verified_file(path: &Path, sha: &str, size: u64, bytes: &mut Vec<u8>) -> io::Result<fs::File> {
    let mut file = open_regular(path)?;
    if file.metadata()?.len() != size {
        return Err(io::Error::new(io::ErrorKind::InvalidData, "store file truncated or incorrect size"));
    }
    verify_file_contents(&mut file, sha, size, bytes)?;
    Ok(file)
}

const STREAM_BUF_SIZE: usize = 64 * 1024;

fn verify_file_stream(file: &mut fs::File, sha: &str, size: u64, buf: &mut Vec<u8>) -> io::Result<()> {
    buf.resize(STREAM_BUF_SIZE, 0);
    let mut hasher = blake3::Hasher::new();
    let mut total: u64 = 0;
    loop {
        let n = file.read(buf)?;
        if n == 0 {
            break;
        }
        total = total.saturating_add(n as u64);
        if total > size {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "stored blob does not match its hash"));
        }
        hasher.update(&buf[..n]);
    }
    if total != size || hasher.finalize().to_hex().as_str() != sha {
        return Err(io::Error::new(io::ErrorKind::InvalidData, "stored blob does not match its hash"));
    }
    Ok(())
}

/// Streams `from` into `to` while computing BLAKE3 in a single pass, verifying
/// both exact length and digest before returning `Ok(())`.
fn copy_and_verify(
    from: &mut fs::File,
    to: &mut fs::File,
    sha: &str,
    size: u64,
    buf: &mut Vec<u8>,
) -> io::Result<()> {
    buf.resize(STREAM_BUF_SIZE, 0);
    let mut hasher = blake3::Hasher::new();
    let mut total: u64 = 0;
    loop {
        let n = from.read(buf)?;
        if n == 0 {
            break;
        }
        total = total.saturating_add(n as u64);
        if total > size {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "stored blob does not match its hash"));
        }
        hasher.update(&buf[..n]);
        to.write_all(&buf[..n])?;
    }
    if total != size || hasher.finalize().to_hex().as_str() != sha {
        return Err(io::Error::new(io::ErrorKind::InvalidData, "stored blob does not match its hash"));
    }
    Ok(())
}

fn verify_file_contents(file: &mut fs::File, sha: &str, size: u64, bytes: &mut Vec<u8>) -> io::Result<()> {
    bytes.clear();
    let len = usize::try_from(size).map_err(io::Error::other)?;
    bytes.try_reserve_exact(len).map_err(io::Error::other)?;
    // The size is known. Limit the read in case the inode grew in the meantime.
    file.take(size.saturating_add(1)).read_to_end(bytes)?;
    if bytes.len() != len || !hash::matches(bytes, sha) {
        return Err(io::Error::new(io::ErrorKind::InvalidData, "stored blob does not match its hash"));
    }
    Ok(())
}

/// Manifests are small text files; anything over this is not one.
const MAX_MANIFEST: u64 = 64 << 20;

fn read_manifest_text(path: &Path) -> io::Result<String> {
    let mut text = String::new();
    open_regular(path)?.take(MAX_MANIFEST).read_to_string(&mut text)?;
    Ok(text)
}

/// Tracks whether an underlying reader failed with an OS I/O error so zstd
/// framing/corruption errors can be distinguished from transient/OS read errors
/// (and mapped strictly to [`io::ErrorKind::InvalidData`] for quarantine).
struct TrackReadError<R> {
    inner: R,
    io_err: Option<io::Error>,
}

impl<R> TrackReadError<R> {
    fn new(inner: R) -> Self {
        Self { inner, io_err: None }
    }
}

impl<R: Read> Read for TrackReadError<R> {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        match self.inner.read(buf) {
            Ok(n) => Ok(n),
            Err(e) => {
                let kind = e.kind();
                let msg = e.to_string();
                self.io_err = Some(e);
                Err(io::Error::new(kind, msg))
            }
        }
    }
}

/// Streams a Zstandard-compressed blob from `reader`, enforces `window_log_max`
/// and `max_uncompressed` (or `expected_size`), computes BLAKE3 over the
/// decompressed bytes, invokes `on_chunk` for each decompressed slice, and
/// verifies exact length and digest. Returns the verified uncompressed size.
fn decompress_and_verify<R: Read>(
    reader: R,
    sha: &str,
    expected_size: Option<u64>,
    max_uncompressed: u64,
    buf: &mut Vec<u8>,
    mut on_chunk: impl FnMut(&[u8]) -> io::Result<()>,
) -> io::Result<u64> {
    let cap = expected_size.map_or(max_uncompressed, |sz| sz.min(max_uncompressed));
    if expected_size.is_some_and(|sz| sz > max_uncompressed) {
        return Err(io::Error::new(io::ErrorKind::InvalidData, "compressed blob exceeds maximum size"));
    }
    let mut decoder = zstd::stream::read::Decoder::with_buffer(io::BufReader::new(TrackReadError::new(reader)))
        .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, format!("corrupt compressed blob: {e}")))?;
    decoder
        .window_log_max(MAX_LOCAL_ZSTD_WINDOW_LOG)
        .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, format!("invalid zstd window limit: {e}")))?;
    buf.resize(STREAM_BUF_SIZE, 0);
    let mut hasher = blake3::Hasher::new();
    let mut total: u64 = 0;
    loop {
        let n = match decoder.read(buf) {
            Ok(n) => n,
            Err(e) => {
                if let Some(io_err) = decoder.get_mut().get_mut().io_err.take() {
                    return Err(io_err);
                }
                return Err(io::Error::new(io::ErrorKind::InvalidData, format!("corrupt compressed blob: {e}")));
            }
        };
        if n == 0 {
            break;
        }
        total = total.saturating_add(n as u64);
        if total > cap {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "compressed blob exceeds expected size"));
        }
        hasher.update(&buf[..n]);
        on_chunk(&buf[..n])?;
    }
    if expected_size.is_some_and(|sz| total != sz) || hasher.finalize().to_hex().as_str() != sha {
        return Err(io::Error::new(io::ErrorKind::InvalidData, "stored blob does not match its hash"));
    }
    Ok(total)
}

/// Opens a compressed `.zst` store blob without following symlinks and verifies
/// its zstd framing, size cap, and decompressed BLAKE3 digest in streaming
/// constant memory. Returns the verified uncompressed byte length.
fn verify_compressed_blob(
    path: &Path,
    sha: &str,
    expected_size: Option<u64>,
    buf: &mut Vec<u8>,
) -> io::Result<u64> {
    let file = open_regular(path)?;
    if file.metadata()?.len() == 0 {
        return Err(io::Error::new(io::ErrorKind::InvalidData, "empty compressed blob"));
    }
    decompress_and_verify(file, sha, expected_size, MAX_LOCAL_BLOB_DECOMPRESSED, buf, |_| Ok(()))
}

/// Returns the uncompressed byte length of a `.zst` store blob in O(1) by
/// reading the zstd frame header's pledged content size (at most 18 bytes),
/// falling back to streaming decompression only when the header omits it.
fn compressed_blob_size(path: &Path, sha: &str) -> io::Result<u64> {
    let mut file = open_regular(path)?;
    if file.metadata()?.len() == 0 {
        return Err(io::Error::new(io::ErrorKind::InvalidData, "empty compressed blob"));
    }
    let mut hdr = [0u8; 18];
    let mut filled = 0;
    while filled < hdr.len() {
        let n = file.read(&mut hdr[filled..])?;
        if n == 0 {
            break;
        }
        filled += n;
    }
    match zstd::zstd_safe::get_frame_content_size(&hdr[..filled]) {
        Ok(Some(size)) if size <= MAX_LOCAL_BLOB_DECOMPRESSED => Ok(size),
        Ok(Some(_)) => Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "compressed blob exceeds maximum size",
        )),
        Ok(None) => {
            file.seek(io::SeekFrom::Start(0))?;
            decompress_and_verify(
                file,
                sha,
                None,
                MAX_LOCAL_BLOB_DECOMPRESSED,
                &mut Vec::new(),
                |_| Ok(()),
            )
        }
        Err(_) => Err(io::Error::new(io::ErrorKind::InvalidData, "corrupt compressed blob header")),
    }
}

/// RAII drop guard removing a temporary file unless explicitly disarmed after
/// atomic publication.
struct TempFileGuard {
    path: PathBuf,
    armed: bool,
}

impl TempFileGuard {
    fn new(path: PathBuf) -> Self {
        Self { path, armed: true }
    }

    fn disarm(&mut self) {
        self.armed = false;
    }
}

impl Drop for TempFileGuard {
    fn drop(&mut self) {
        if self.armed {
            let _ = fs::remove_file(&self.path);
        }
    }
}

/// Reads and BLAKE3-verifies the uncompressed bytes of a `.zst` store blob.
fn read_verified_compressed_bytes(path: &Path, sha: &str, expected_size: Option<u64>) -> io::Result<Vec<u8>> {
    let file = open_regular(path)?;
    if file.metadata()?.len() == 0 {
        return Err(io::Error::new(io::ErrorKind::InvalidData, "empty compressed blob"));
    }
    let mut out = Vec::new();
    if let Some(sz) = expected_size
        && let Ok(cap) = usize::try_from(sz)
    {
        out.try_reserve_exact(cap).map_err(io::Error::other)?;
    }
    let mut scratch = Vec::new();
    decompress_and_verify(file, sha, expected_size, MAX_LOCAL_BLOB_DECOMPRESSED, &mut scratch, |chunk| {
        out.extend_from_slice(chunk);
        Ok(())
    })?;
    Ok(out)
}

/// Streams `from` through a zstd encoder into `to` while computing BLAKE3 over
/// the raw bytes, verifying exact `expected_size` and `sha` before flushing.
/// Returns the compressed byte length written to `to`.
fn compress_and_verify(
    from: &mut fs::File,
    to: fs::File,
    sha: &str,
    expected_size: u64,
    buf: &mut Vec<u8>,
) -> io::Result<(fs::File, u64)> {
    let mut encoder = zstd::stream::write::Encoder::new(io::BufWriter::new(to), LOCAL_ZSTD_LEVEL)?;
    encoder.set_pledged_src_size(Some(expected_size))?;
    buf.resize(STREAM_BUF_SIZE, 0);
    let mut hasher = blake3::Hasher::new();
    let mut total: u64 = 0;
    loop {
        let n = from.read(buf)?;
        if n == 0 {
            break;
        }
        total = total.saturating_add(n as u64);
        if total > expected_size {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "stored blob does not match its hash"));
        }
        hasher.update(&buf[..n]);
        encoder.write_all(&buf[..n])?;
    }
    if total != expected_size || hasher.finalize().to_hex().as_str() != sha {
        return Err(io::Error::new(io::ErrorKind::InvalidData, "stored blob does not match its hash"));
    }
    let mut writer = encoder.finish()?;
    writer.flush()?;
    let to = writer.into_inner().map_err(io::IntoInnerError::into_error)?;
    let compressed_len = to.metadata()?.len();
    Ok((to, compressed_len))
}

fn verified_bytes(path: &Path, sha: &str) -> io::Result<Vec<u8>> {
    let mut bytes = Vec::new();
    read_verified(path, sha, None, &mut bytes)?;
    Ok(bytes)
}

/// Decodes and verifies an inline (`lz4:<sha>:<hex>`) replay reference.
pub(crate) fn decode_inline(sha: &str, hex: &str) -> io::Result<Vec<u8>> {
    let invalid = || io::Error::new(io::ErrorKind::InvalidData, "invalid inline store data");
    let digit = |b| match b {
        b'0'..=b'9' => Ok(b - b'0'),
        b'a'..=b'f' => Ok(b - b'a' + 10),
        b'A'..=b'F' => Ok(b - b'A' + 10),
        _ => Err(invalid()),
    };
    let mut packed = Vec::with_capacity(hex.len() / 2);
    for &[high, low] in hex.as_bytes().as_chunks::<2>().0 {
        packed.push((digit(high)? << 4) | digit(low)?);
    }
    let (size, block) = lz4_flex::block::uncompressed_size(&packed).map_err(|_| invalid())?;
    if size > MAX_INLINE || size > block.len().saturating_mul(255) {
        return Err(invalid());
    }
    let bytes = lz4_flex::block::decompress(block, size).map_err(|_| invalid())?;
    if bytes.len() != size || !hash::matches(&bytes, sha) {
        return Err(invalid());
    }
    Ok(bytes)
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Output {
    /// Path relative to rustc's `--out-dir`.
    pub rel: String,
    pub sha: String,
    pub size: u64,
    pub exec: bool,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct IncrementalFile {
    /// Relative path inside `<crate_dir>/<session_dir>`.
    pub name: String,
    pub sha: String,
    pub size: u64,
}

/// Metadata shared by solid and chunked incremental session packs.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct IncrementalPack {
    /// BLAKE3 hex digest of the deterministic uncompressed `FINCR002` stream.
    pub sha: String,
    /// Compressed bytes of this pack’s distinct objects when it was stored.
    /// Repairing a V3 block can change its length. Collectors use the files.
    pub compressed_bytes: u64,
    /// Sum of uncompressed file payload bytes inside the pack.
    pub raw_bytes: u64,
    /// Number of files stored inside the pack.
    pub file_count: u32,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum IncrementalPayload {
    /// Legacy `forge-incr\t1`: individual per-file blobs in `v2/blobs/`.
    V1(Vec<IncrementalFile>),
    /// Solid `forge-incr\t2`: single solid-zstd pack in `v2/incr-packs/`.
    V2(IncrementalPack),
    /// Ordered BLAKE3 block IDs. Compressed bytes count distinct blocks.
    V3(IncrementalPack, Vec<String>),
}

/// A portable finalized rustc incremental compilation session stored in
/// `v2/incr/<ab>/<k1>/<k2>`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct IncrementalSession {
    /// Crate-specific directory under `<incremental_dir>` (e.g. `foo-1r88w697il4xo`).
    pub crate_dir: String,
    /// Finalized session directory name (e.g. `s-<ts>-<id>-<hash>`).
    pub session_dir: String,
    /// Legacy blobs, a solid pack or an ordered block list.
    pub payload: IncrementalPayload,
}

/// A compressed `FINCR002` pack staged in `<store>/v2/tmp/` outside all locks,
/// ready to publish under non-blocking shared `v2/incr.lock`. Removed
/// automatically on drop if not published.
pub struct StagedIncrementalPack {
    data: StagedData,
    pub crate_dir: String,
    pub session_dir: String,
    pub pack: IncrementalPack,
}

enum PackFormat<'a> {
    Auto(&'a str),
    #[cfg(test)]
    Forced(bool),
}

enum StagedData {
    Solid(TempFileGuard),
    Chunked(chunks::Staged),
}

/// Why [`Store::stage_incremental_pack`] makes no pack of a session.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PackRefusal {
    /// A file names a forbidden path.
    Leak,
    /// Over the limits on a session's files and bytes, or on a pack's bytes.
    TooLarge,
    /// A file cannot be read, changed meanwhile, or has a name no pack takes.
    Unusable,
}

const INCR_RECORD_HEADER_V1: &str = "forge-incr\t1";
const INCR_RECORD_HEADER_V2: &str = "forge-incr\t2";
const INCR_RECORD_HEADER_V3: &str = "forge-incr\t3";

// Even MAX_BLOCKS IDs and the two directory names fit comfortably. Legacy V1
// records can contain many paths, so keep their existing manifest limit.
const MAX_CHUNK_RECORD: u64 = 256 << 10;

fn read_incremental_text(path: &Path) -> io::Result<String> {
    let mut reader = io::BufReader::new(open_regular(path)?);
    let limit = if reader
        .fill_buf()?
        .starts_with(INCR_RECORD_HEADER_V3.as_bytes())
    {
        MAX_CHUNK_RECORD
    } else {
        MAX_MANIFEST
    };
    let mut text = String::new();
    reader.take(limit + 1).read_to_string(&mut text)?;
    if text.len() as u64 > limit {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "oversized incremental record",
        ));
    }
    Ok(text)
}

fn valid_incr_rel_path(name: &str) -> bool {
    if name.len() > MAX_INCR_NAME_LEN || !valid_rel_subpath(name) {
        return false;
    }
    name.split('/').all(|comp| !comp.ends_with(".lock") && !comp.ends_with("-working"))
}

impl IncrementalSession {
    pub fn is_valid(&self) -> bool {
        if !valid_single_component(&self.crate_dir)
            || !valid_single_component(&self.session_dir)
            || !is_finalized_session_name(&self.session_dir)
        {
            return false;
        }
        match &self.payload {
            IncrementalPayload::V1(files) => {
                if files.is_empty() {
                    return false;
                }
                let mut seen = std::collections::HashSet::with_capacity(files.len());
                files.iter().all(|f| {
                    valid_blob_id(&f.sha)
                        && valid_incr_rel_path(&f.name)
                        && seen.insert(f.name.as_str())
                })
            }
            IncrementalPayload::V3(pack, ids) => {
                valid_blob_id(&pack.sha)
                    && self.crate_dir.len() <= MAX_INCR_NAME_LEN
                    && self.session_dir.len() <= MAX_INCR_NAME_LEN
                    && (1..=chunks::MAX_COMPRESSED).contains(&pack.compressed_bytes)
                    && pack.raw_bytes <= chunks::RAW_LIMIT
                    && (1..=MAX_INCR_FILES).contains(&pack.file_count)
                    && (1..=chunks::MAX_BLOCKS).contains(&ids.len())
                    && ids.iter().all(|id| valid_blob_id(id))
            }
            IncrementalPayload::V2(pack) => {
                valid_blob_id(&pack.sha)
                    && pack.compressed_bytes > 0
                    && pack.raw_bytes <= MAX_INCREMENTAL_SESSION_BYTES
                    && pack.file_count > 0
                    && pack.file_count <= MAX_INCR_FILES
            }
        }
    }

    pub fn to_text(&self) -> String {
        match &self.payload {
            IncrementalPayload::V1(files) => {
                let mut s = String::with_capacity(256 + files.len() * 100);
                writeln!(s, "{INCR_RECORD_HEADER_V1}").unwrap();
                writeln!(s, "crate-dir\t{}", esc(&self.crate_dir)).unwrap();
                writeln!(s, "session-dir\t{}", esc(&self.session_dir)).unwrap();
                for f in files {
                    writeln!(s, "file\t{}\t{}\t{}", f.sha, f.size, esc(&f.name)).unwrap();
                }
                writeln!(s, "end").unwrap();
                s
            }
            IncrementalPayload::V2(pack) | IncrementalPayload::V3(pack, _) => {
                let mut s = String::with_capacity(256);
                let header = match self.payload {
                    IncrementalPayload::V3(..) => INCR_RECORD_HEADER_V3,
                    _ => INCR_RECORD_HEADER_V2,
                };
                writeln!(s, "{header}").unwrap();
                writeln!(s, "crate-dir\t{}", esc(&self.crate_dir)).unwrap();
                writeln!(s, "session-dir\t{}", esc(&self.session_dir)).unwrap();
                writeln!(
                    s,
                    "pack\t{}\t{}\t{}\t{}",
                    pack.sha, pack.compressed_bytes, pack.raw_bytes, pack.file_count
                )
                .unwrap();
                if let IncrementalPayload::V3(_, ids) = &self.payload {
                    for id in ids {
                        writeln!(s, "chunk\t{id}").unwrap();
                    }
                }
                writeln!(s, "end").unwrap();
                s
            }
        }
    }

    pub fn parse(text: &str) -> Option<Self> {
        let mut lines = text.lines();
        let header = lines.next()?;
        let chunked = header == INCR_RECORD_HEADER_V3;
        let packed = match header {
            INCR_RECORD_HEADER_V1 => false,
            INCR_RECORD_HEADER_V2 | INCR_RECORD_HEADER_V3 => true,
            _ => return None,
        };
        let mut ids = Vec::new();
        let mut crate_dir: Option<String> = None;
        let mut session_dir: Option<String> = None;
        let mut files: Vec<IncrementalFile> = Vec::new();
        let mut pack: Option<IncrementalPack> = None;
        let mut seen = std::collections::HashSet::new();
        let mut ended = false;
        for line in lines {
            if ended {
                return None;
            }
            let mut fields = line.split('\t');
            match fields.next()? {
                "crate-dir" => {
                    if crate_dir.is_some() {
                        return None;
                    }
                    let dir = unesc(fields.next()?);
                    if !valid_single_component(&dir) {
                        return None;
                    }
                    crate_dir = Some(dir);
                }
                "session-dir" => {
                    if session_dir.is_some() {
                        return None;
                    }
                    let dir = unesc(fields.next()?);
                    if !valid_single_component(&dir) || !is_finalized_session_name(&dir) {
                        return None;
                    }
                    session_dir = Some(dir);
                }
                "file" if !packed => {
                    let sha = fields.next()?.to_string();
                    let size = fields.next()?.parse().ok()?;
                    let name = unesc(fields.next()?);
                    if !valid_blob_id(&sha)
                        || !valid_incr_rel_path(&name)
                        || !seen.insert(name.clone())
                    {
                        return None;
                    }
                    files.push(IncrementalFile { name, sha, size });
                }
                "chunk" if chunked && pack.is_some() => {
                    let id = fields.next()?;
                    if ids.len() >= chunks::MAX_BLOCKS || !valid_blob_id(id) {
                        return None;
                    }
                    ids.push(id.to_owned());
                }
                "pack" if packed => {
                    if pack.is_some() {
                        return None;
                    }
                    let sha = fields.next()?.to_string();
                    let compressed_bytes: u64 = fields.next()?.parse().ok()?;
                    let raw_bytes: u64 = fields.next()?.parse().ok()?;
                    let file_count: u32 = fields.next()?.parse().ok()?;
                    pack = Some(IncrementalPack {
                        sha,
                        compressed_bytes,
                        raw_bytes,
                        file_count,
                    });
                }
                "end" => ended = true,
                _ => return None,
            }
            if fields.next().is_some() {
                return None;
            }
        }
        if !ended {
            return None;
        }
        let payload = if chunked {
            IncrementalPayload::V3(pack?, ids)
        } else if packed {
            IncrementalPayload::V2(pack?)
        } else {
            if files.is_empty() {
                return None;
            }
            return Some(Self {
                crate_dir: crate_dir?,
                session_dir: session_dir?,
                payload: IncrementalPayload::V1(files),
            });
        };
        let session = Self {
            crate_dir: crate_dir?,
            session_dir: session_dir?,
            payload,
        };
        session.is_valid().then_some(session)
    }

    /// Returns `v2/blobs/` digests referenced by legacy V1 records (empty for packs).
    pub fn into_blob_ids(self) -> Vec<String> {
        match self.payload {
            IncrementalPayload::V1(files) => files.into_iter().map(|f| f.sha).collect(),
            IncrementalPayload::V2(_) | IncrementalPayload::V3(..) => Vec::new(),
        }
    }

    /// The digest of a single solid pack, when present.
    pub fn pack_sha(&self) -> Option<&str> {
        match &self.payload {
            IncrementalPayload::V2(pack) => Some(&pack.sha),
            _ => None,
        }
    }

    /// Physical object names. A repeated block has one reference per session.
    fn pack_names(&self) -> Vec<String> {
        if let Some(sha) = self.pack_sha() {
            return vec![format!("{sha}{COMPRESSED_BLOB_SUFFIX}")];
        }
        let IncrementalPayload::V3(_, ids) = &self.payload else {
            return Vec::new();
        };
        let mut names: Vec<_> = ids
            .iter()
            .map(|id| format!("{id}{}", chunks::SUFFIX))
            .collect();
        names.sort_unstable();
        names.dedup();
        names
    }
}

fn pack_name(path: &Path) -> Option<String> {
    let name = path.file_name()?.to_str()?;
    let id = name
        .strip_suffix(COMPRESSED_BLOB_SUFFIX)
        .or_else(|| name.strip_suffix(chunks::SUFFIX))?;
    (valid_blob_id(id) && path.parent()?.file_name()? == &id[..2]).then(|| name.to_owned())
}

/// Reference counts are per record, and sizes come from the physical store.
#[derive(Default)]
struct PackRefs(HashMap<String, (usize, u64)>);

impl PackRefs {
    fn add(&mut self, names: &[String], disk: &HashMap<String, (PathBuf, u64)>) {
        for name in names {
            self.0.entry(name.clone()).or_insert((0, disk[name].1)).0 += 1;
        }
    }

    fn bytes(&self) -> u64 {
        self.0.values().map(|(_, size)| size).sum()
    }

    fn release(&mut self, names: &[String]) -> u64 {
        let mut freed = 0;
        for name in names {
            let (count, size) = self.0.get_mut(name).unwrap();
            *count -= 1;
            if *count == 0 {
                freed += *size;
            }
        }
        freed
    }
}

enum PackSink<'a> {
    VerifyOnly,
    ExtractTo(&'a Path),
}

/// Maximum framing in addition to the format-specific raw payload limit.
const MAX_INCR_FRAMING: u64 = (MAX_INCR_FILES as u64) * (MAX_INCR_NAME_LEN as u64 + 16) + 64;

struct HashingLimitedReader<R> {
    inner: R,
    hasher: blake3::Hasher,
    total_read: u64,
    limit: u64,
}

impl<R: Read> HashingLimitedReader<R> {
    fn new(inner: R, limit: u64) -> Self {
        Self {
            inner,
            hasher: blake3::Hasher::new(),
            total_read: 0,
            limit,
        }
    }

    fn read_exact_checked(&mut self, mut buf: &mut [u8]) -> io::Result<()> {
        while !buf.is_empty() {
            let n = self.read(buf)?;
            if n == 0 {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "unexpected EOF in incremental pack",
                ));
            }
            buf = &mut buf[n..];
        }
        Ok(())
    }
}

impl<R: Read> Read for HashingLimitedReader<R> {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        let n = self.inner.read(buf)?;
        if n > 0 {
            self.total_read = self.total_read.saturating_add(n as u64);
            if self.total_read > self.limit {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "incremental pack exceeds maximum decompressed stream size",
                ));
            }
            self.hasher.update(&buf[..n]);
        }
        Ok(n)
    }
}

/// Streams a `FINCR002` `.zst` pack through zstd + BLAKE3, enforcing window
/// limits, file-count cap, raw byte cap, canonical sorted relative paths,
/// strict EOF, and exact BLAKE3 match.
fn decode_incremental_pack_stream(
    file: fs::File,
    expected_sha: &str,
    expected_raw_bytes: Option<u64>,
    expected_file_count: Option<u32>,
    sink: PackSink<'_>,
) -> io::Result<(u64, u32)> {
    if !valid_blob_id(expected_sha) {
        return Err(io::Error::new(io::ErrorKind::InvalidInput, "invalid incremental pack hash"));
    }
    if expected_raw_bytes.is_some_and(|r| r > MAX_INCREMENTAL_SESSION_BYTES) {
        return Err(io::Error::new(io::ErrorKind::InvalidData, "incremental pack exceeds maximum session size"));
    }
    if expected_file_count.is_some_and(|c| c == 0 || c > MAX_INCR_FILES) {
        return Err(io::Error::new(io::ErrorKind::InvalidData, "incremental pack exceeds maximum file count"));
    }
    if file.metadata()?.len() == 0 {
        return Err(io::Error::new(io::ErrorKind::InvalidData, "empty incremental pack"));
    }
    let mut decoder = zstd::stream::read::Decoder::with_buffer(io::BufReader::new(TrackReadError::new(file)))
        .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, format!("corrupt incremental pack: {e}")))?;
    decoder
        .window_log_max(MAX_LOCAL_ZSTD_WINDOW_LOG)
        .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, format!("invalid zstd window limit: {e}")))?;

    struct SolidReader<'a>(
        zstd::stream::read::Decoder<'a, io::BufReader<TrackReadError<fs::File>>>,
    );

    impl Read for SolidReader<'_> {
        fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
            self.0.read(buf).map_err(|e| {
                self.0.get_mut().get_mut().io_err.take().unwrap_or_else(|| {
                    io::Error::new(
                        io::ErrorKind::InvalidData,
                        format!("corrupt incremental pack: {e}"),
                    )
                })
            })
        }
    }
    extract_incremental_stream(
        SolidReader(decoder),
        expected_sha,
        expected_raw_bytes,
        expected_file_count,
        MAX_INCREMENTAL_SESSION_BYTES,
        sink,
    )
}

fn extract_incremental_stream(
    input: impl Read,
    expected_sha: &str,
    expected_raw_bytes: Option<u64>,
    expected_file_count: Option<u32>,
    raw_limit: u64,
    sink: PackSink<'_>,
) -> io::Result<(u64, u32)> {
    let mut reader = HashingLimitedReader::new(input, raw_limit + MAX_INCR_FRAMING);
    let mut magic = [0u8; 8];
    reader.read_exact_checked(&mut magic)?;
    if magic != INCR_PACK_MAGIC {
        return Err(io::Error::new(io::ErrorKind::InvalidData, "bad incremental pack magic"));
    }

    let mut count_buf = [0u8; 4];
    reader.read_exact_checked(&mut count_buf)?;
    let file_count = u32::from_le_bytes(count_buf);
    if file_count == 0 || file_count > MAX_INCR_FILES {
        return Err(io::Error::new(io::ErrorKind::InvalidData, "invalid incremental pack file count"));
    }
    if expected_file_count.is_some_and(|c| c != file_count) {
        return Err(io::Error::new(io::ErrorKind::InvalidData, "incremental pack file count mismatch"));
    }

    let mut prev_name: Option<String> = None;
    let mut total_raw: u64 = 0;
    let mut buf = vec![0u8; STREAM_BUF_SIZE];

    for _ in 0..file_count {
        let mut name_len_buf = [0u8; 2];
        reader.read_exact_checked(&mut name_len_buf)?;
        let name_len = u16::from_le_bytes(name_len_buf) as usize;
        if name_len == 0 || name_len > MAX_INCR_NAME_LEN {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "invalid incremental pack filename length"));
        }
        let mut name_bytes = vec![0u8; name_len];
        reader.read_exact_checked(&mut name_bytes)?;
        let name = String::from_utf8(name_bytes)
            .map_err(|_| io::Error::new(io::ErrorKind::InvalidData, "non-UTF-8 incremental pack filename"))?;
        if !valid_incr_rel_path(&name) {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "invalid incremental pack subpath"));
        }
        if let Some(prev) = &prev_name
            && name.as_str() <= prev.as_str()
        {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "incremental pack entries are unsorted or duplicated",
            ));
        }

        let mut data_len_buf = [0u8; 8];
        reader.read_exact_checked(&mut data_len_buf)?;
        let data_len = u64::from_le_bytes(data_len_buf);
        total_raw = total_raw
            .checked_add(data_len)
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "incremental pack size overflow"))?;
        if total_raw > raw_limit
            || expected_raw_bytes.is_some_and(|r| total_raw > r)
        {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "incremental pack exceeds maximum session size",
            ));
        }

        let mut out_file = match sink {
            PackSink::VerifyOnly => None,
            PackSink::ExtractTo(dir) => {
                let dest = dir.join(&name);
                if let Some(parent) = dest.parent() {
                    fs::create_dir_all(parent)?;
                }
                let mut opts = fs::File::options();
                opts.write(true).create_new(true);
                #[cfg(unix)]
                std::os::unix::fs::OpenOptionsExt::mode(&mut opts, 0o644);
                Some(io::BufWriter::new(opts.open(&dest)?))
            }
        };

        let mut remaining = data_len;
        while remaining > 0 {
            let chunk = remaining.min(buf.len() as u64) as usize;
            let n = match reader.read(&mut buf[..chunk]) {
                Ok(0) => {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        "truncated file payload in incremental pack",
                    ));
                }
                Ok(n) => n,
                Err(e) => return Err(e),
            };
            if let Some(w) = out_file.as_mut() {
                w.write_all(&buf[..n])?;
            }
            remaining -= n as u64;
        }
        if let Some(mut w) = out_file {
            w.flush()?;
        }
        prev_name = Some(name);
    }

    // Strict EOF check: reject any trailing bytes after the declared entries.
    let mut trailing = [0u8; 1];
    match reader.read(&mut trailing) {
        Ok(0) => {}
        Ok(_) => {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "trailing bytes after incremental pack entries",
            ));
        }
        Err(e) => return Err(e),
    }

    if expected_raw_bytes.is_some_and(|r| total_raw != r) {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "incremental pack raw byte count mismatch",
        ));
    }
    if reader.hasher.finalize().to_hex().as_str() != expected_sha {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "incremental pack does not match its BLAKE3 digest",
        ));
    }
    Ok((total_raw, file_count))
}

fn verify_incremental_pack(
    path: &Path,
    sha: &str,
    expected_compressed: Option<u64>,
    expected_raw: Option<u64>,
    expected_files: Option<u32>,
) -> io::Result<(u64, u64, u32)> {
    let file = open_regular(path)?;
    let compressed_len = file.metadata()?.len();
    if compressed_len == 0 {
        return Err(io::Error::new(io::ErrorKind::InvalidData, "empty incremental pack"));
    }
    if expected_compressed.is_some_and(|c| c != compressed_len) {
        return Err(io::Error::new(io::ErrorKind::InvalidData, "incremental pack compressed size mismatch"));
    }
    let (raw_bytes, file_count) =
        decode_incremental_pack_stream(file, sha, expected_raw, expected_files, PackSink::VerifyOnly)?;
    Ok((compressed_len, raw_bytes, file_count))
}

pub(crate) fn is_finalized_session_name(name: &str) -> bool {
    name.starts_with("s-") && !name.ends_with(".lock") && !name.ends_with("-working")
}

/// Derives rustc's sibling lockfile name (`s-<ts>-<id>.lock`) for a finalized
/// session directory (`s-<ts>-<id>-<hash>`).
pub(crate) fn incremental_session_lock_name(session_dir: &str) -> Option<String> {
    if !is_finalized_session_name(session_dir) {
        return None;
    }
    let (prefix, hash) = session_dir.rsplit_once('-')?;
    (!hash.is_empty() && prefix.starts_with("s-") && prefix[2..].contains('-'))
        .then(|| format!("{prefix}.lock"))
}

/// Returns true if `crate_dir` already contains at least one finalized rustc
/// incremental session directory (`s-<ts>-<id>-<hash>/`).
pub(crate) fn has_finalized_incremental_session(crate_dir: &Path) -> bool {
    let Ok(rd) = fs::read_dir(crate_dir) else { return false };
    rd.flatten().any(|entry| {
        entry.file_type().is_ok_and(|t| t.is_dir())
            && entry.file_name().to_str().is_some_and(is_finalized_session_name)
    })
}

/// Best-effort cleanup of stale Forge temporary directories (e.g.
/// `.forge-fresh-*` or `.forge-incr-tmp-*` left behind by SIGKILL/Ctrl-C)
/// strictly older than `max_age`. Never follows symlinks.
pub(crate) fn cleanup_stale_temp_dirs(parent: &Path, prefix: &str, max_age: Duration) {
    let Ok(rd) = fs::read_dir(parent) else { return };
    let now = SystemTime::now();
    for entry in rd.flatten() {
        let Some(name) = entry.file_name().into_string().ok() else { continue };
        if !name.starts_with(prefix) {
            continue;
        }
        let path = entry.path();
        let Ok(md) = fs::symlink_metadata(&path) else { continue };
        if !md.is_dir() {
            continue;
        }
        let Ok(mtime) = md.modified() else { continue };
        if now.duration_since(mtime).is_ok_and(|age| age >= max_age) {
            let _ = fs::remove_dir_all(&path);
        }
    }
}

pub(crate) fn valid_single_component(s: &str) -> bool {
    if s.is_empty() || s.contains(['/', '\\']) {
        return false;
    }
    let mut comps = Path::new(s).components();
    matches!(comps.next(), Some(Component::Normal(_))) && comps.next().is_none()
}

fn valid_rel_subpath(s: &str) -> bool {
    if s.is_empty() || s.contains('\\') {
        return false;
    }
    let mut any = false;
    for c in Path::new(s).components() {
        if !matches!(c, Component::Normal(_)) {
            return false;
        }
        any = true;
    }
    any
}

/// What one compiled unit read and what it produced.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Manifest {
    pub crate_name: String,
    pub created: u64,
    pub compile_ms: u64,
    /// The unit links something no crate is built on (a binary, test
    /// harness, example, benchmark, `cdylib` or `staticlib`), which
    /// `--max-size` evicts before the libraries builds reuse. Written as a
    /// `final-link` line only when set, so a library's manifest reads the
    /// same as before the mark existed, and one without it (every older
    /// manifest) is a library.
    pub final_link: bool,
    /// Source files rustc read (from its dep-info) and their hashes.
    pub inputs: Vec<(String, String)>,
    /// Environment variables rustc read (`env!`), `None` when unset.
    pub env: Vec<(String, Option<String>)>,
    pub outputs: Vec<Output>,
    /// Dep-info file name and the blob holding its path-independent text.
    pub depinfo: Option<(String, String)>,
    /// Blobs holding rustc's stderr (path-independent) and stdout.
    pub stderr: String,
    pub stdout: String,
}

impl Manifest {
    pub fn to_text(&self) -> String {
        let mut s = String::from("forge-manifest\t2\n");
        writeln!(s, "crate\t{}", esc(&self.crate_name)).unwrap();
        writeln!(s, "created\t{}\nms\t{}", self.created, self.compile_ms).unwrap();
        if self.final_link {
            s.push_str("final-link\n");
        }
        for (path, sha) in &self.inputs {
            writeln!(s, "in\t{sha}\t{}", esc(path)).unwrap();
        }
        for (name, value) in &self.env {
            match value {
                Some(v) => {
                    // Older writers could mistake a literal backslash-n or
                    // backslash-r for a line break when reading rustc dep-info.
                    let kind = if v.contains(['\r', '\n']) { "env-multiline" } else { "env" };
                    writeln!(s, "{kind}\t{}\t{}", esc(name), esc(v)).unwrap();
                }
                None => writeln!(s, "unset\t{}", esc(name)).unwrap(),
            }
        }
        for o in &self.outputs {
            writeln!(s, "out\t{}\t{}\t{}\t{}", o.sha, o.size, o.exec as u8, esc(&o.rel)).unwrap();
        }
        if let Some((name, sha)) = &self.depinfo {
            writeln!(s, "dep\t{sha}\t{}", esc(name)).unwrap();
        }
        writeln!(s, "stderr\t{}\nstdout\t{}\nend", self.stderr, self.stdout).unwrap();
        s
    }

    /// `None` for anything that is not a complete, well-formed manifest.
    pub fn parse(text: &str) -> Option<Manifest> {
        let mut m = Manifest::default();
        let mut lines = text.lines();
        if lines.next()? != "forge-manifest\t2" {
            return None;
        }
        let mut ended = false;
        for line in lines {
            let mut fields = line.split('\t');
            match fields.next()? {
                "crate" => m.crate_name = unesc(fields.next()?),
                "created" => m.created = fields.next()?.parse().ok()?,
                "ms" => m.compile_ms = fields.next()?.parse().ok()?,
                "final-link" => m.final_link = true,
                "in" => {
                    let sha = fields.next()?;
                    m.inputs.push((unesc(fields.next()?), sha.to_string()));
                }
                kind @ ("env" | "env-multiline") => {
                    let name = unesc(fields.next()?);
                    let value = unesc(fields.next()?);
                    if kind == "env" && value.contains(['\r', '\n']) {
                        return None;
                    }
                    m.env.push((name, Some(value)));
                }
                "unset" => m.env.push((unesc(fields.next()?), None)),
                "out" => {
                    let sha = fields.next()?.to_string();
                    let size = fields.next()?.parse().ok()?;
                    let exec = match fields.next()? {
                        "0" => false,
                        "1" => true,
                        _ => return None,
                    };
                    m.outputs.push(Output { sha, size, exec, rel: unesc(fields.next()?) });
                }
                "dep" => {
                    let sha = fields.next()?;
                    m.depinfo = Some((unesc(fields.next()?), sha.to_string()));
                }
                "stderr" => m.stderr = fields.next()?.to_string(),
                "stdout" => m.stdout = fields.next()?.to_string(),
                "end" => ended = true,
                _ => return None,
            }
            if fields.next().is_some() {
                return None;
            }
        }
        (ended && m.outputs.iter().all(|o| valid_blob_id(&o.sha))
            && valid_replay(&m.stderr) && (m.stdout.is_empty() || valid_replay(&m.stdout))
            && m.depinfo.as_ref().is_none_or(|(_, sha)| valid_replay(sha)))
            .then_some(m)
    }

    fn into_blob_ids(self) -> Vec<String> {
        self.outputs.into_iter().map(|o| o.sha)
            .chain(self.depinfo.map(|d| d.1).into_iter().chain([self.stderr, self.stdout]).filter(|s| valid_blob_id(s)))
            .collect()
    }
}

/// File bytes paired with their BLAKE3 hex digest.
///
/// The only constructor hashes `bytes` itself, so the digest and bytes
/// cannot diverge.
pub struct HashedBytes {
    bytes: Vec<u8>,
    sha: String,
}

impl HashedBytes {
    pub fn new(bytes: Vec<u8>) -> Self {
        let sha = hash::hex_of(&bytes);
        Self { bytes, sha }
    }

    pub fn bytes(&self) -> &[u8] {
        &self.bytes
    }

    pub fn sha(&self) -> &str {
        &self.sha
    }

    pub fn len(&self) -> usize {
        self.bytes.len()
    }

    pub fn into_bytes(self) -> Vec<u8> {
        self.bytes
    }
}

const INFLIGHT_WAIT_MIN_BACKOFF: Duration = Duration::from_millis(2);
const INFLIGHT_WAIT_MAX_BACKOFF: Duration = Duration::from_millis(50);
const INFLIGHT_STOPPED_CHECK_INTERVAL: Duration = Duration::from_millis(250);
const INFLIGHT_STOPPED_GRACE: Duration = Duration::from_millis(500);
const INFLIGHT_MAX_WAIT: Duration = Duration::from_secs(120);

/// Terminal outcome recorded in the single-flight lock file by the leader
/// before releasing its exclusive lock.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum InflightOutcome {
    /// Leader finished and stored a cross-checkout shareable unit.
    Shared,
    /// Leader finished, but the unit could not be shared across checkouts
    /// (e.g. checkout-specific path leak or skipped store write).
    Unshareable,
    /// Leader compilation failed.
    Failed,
}

impl InflightOutcome {
    fn as_str(self) -> &'static str {
        match self {
            Self::Shared => "shared",
            Self::Unshareable => "unshareable",
            Self::Failed => "failed",
        }
    }
}

/// Result returned by [`InflightWaiter::wait`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WaitResult {
    /// Leader completed normally with a recorded terminal outcome.
    Finished(InflightOutcome),
    /// Leader released the lock without recording a terminal outcome
    /// (crashed or was killed).
    LeaderCrashed,
    /// Leader is stopped (`^Z` / `SIGSTOP`) past the grace window, or the
    /// safety wait timeout expired; caller should compile locally.
    TimedOutOrStopped,
}

fn write_inflight_state(file: &mut fs::File, pid: u32, state: &str) {
    let text = format!("pid={pid}\nstate={state}\n");
    let _ = file.rewind();
    let _ = file.write_all(text.as_bytes());
    let _ = file.set_len(text.len() as u64);
    let _ = file.flush();
}

fn parse_inflight_meta(text: &str) -> (Option<u32>, Option<InflightOutcome>) {
    let mut pid = None;
    let mut outcome = None;
    for line in text.lines() {
        if let Some(v) = line.strip_prefix("pid=") {
            pid = v.trim().parse::<u32>().ok().filter(|&p| p > 0);
        } else if let Some(v) = line.strip_prefix("state=") {
            outcome = match v.trim() {
                "shared" => Some(InflightOutcome::Shared),
                "unshareable" => Some(InflightOutcome::Unshareable),
                "failed" => Some(InflightOutcome::Failed),
                _ => None,
            };
        }
    }
    (pid, outcome)
}

fn read_inflight_meta(file: &mut fs::File) -> (Option<u32>, Option<InflightOutcome>) {
    if file.rewind().is_err() {
        return (None, None);
    }
    let mut text = String::new();
    if Read::by_ref(file).take(256).read_to_string(&mut text).is_err() {
        return (None, None);
    }
    parse_inflight_meta(&text)
}

/// Exclusive lock held by the single-flight leader compiling a unit (`k1`).
///
/// Dropping this guard releases the lock without unlinking the lock file so
/// concurrent waiters sharing the inode wake up cleanly without the POSIX
/// `flock` unlink race. Idle lock files are swept by [`Store::gc`].
#[derive(Debug)]
pub struct InflightGuard {
    file: fs::File,
    pid: u32,
}

impl InflightGuard {
    /// Records the leader's terminal outcome in the lock file and releases the
    /// exclusive lock so waiters wake up knowing whether to restore or compile
    /// concurrently without re-electing a leader.
    pub fn finish(mut self, outcome: InflightOutcome) {
        write_inflight_state(&mut self.file, self.pid, outcome.as_str());
        drop(self);
    }
}

impl Drop for InflightGuard {
    fn drop(&mut self) {
        let _ = self.file.unlock();
    }
}

/// Handle held by a single-flight waiter when another process is currently
/// compiling unit `k1`.
#[derive(Debug)]
pub struct InflightWaiter {
    file: fs::File,
}

impl InflightWaiter {
    /// Polls with non-blocking `try_lock_shared()` and bounded exponential
    /// backoff until the leader releases its exclusive lock, bailing out
    /// cleanly if the leader process is stopped (`^Z`) or the safety timeout
    /// expires.
    pub fn wait(self) -> io::Result<WaitResult> {
        self.wait_with_timeouts(
            INFLIGHT_MAX_WAIT,
            INFLIGHT_STOPPED_CHECK_INTERVAL,
            INFLIGHT_STOPPED_GRACE,
        )
    }

    pub(crate) fn wait_with_timeouts(
        mut self,
        max_wait: Duration,
        stopped_check_interval: Duration,
        stopped_grace: Duration,
    ) -> io::Result<WaitResult> {
        let started = Instant::now();
        let mut last_check = started;
        let mut stopped_since: Option<Instant> = None;
        let mut pause = INFLIGHT_WAIT_MIN_BACKOFF;
        loop {
            match self.file.try_lock_shared() {
                Ok(()) => {
                    let (_, outcome) = read_inflight_meta(&mut self.file);
                    let _ = self.file.unlock();
                    return Ok(match outcome {
                        Some(o) => WaitResult::Finished(o),
                        None => WaitResult::LeaderCrashed,
                    });
                }
                Err(fs::TryLockError::WouldBlock) => {}
                Err(fs::TryLockError::Error(e)) => return Err(e),
            }
            if started.elapsed() >= max_wait {
                return Ok(WaitResult::TimedOutOrStopped);
            }
            if last_check.elapsed() >= stopped_check_interval {
                last_check = Instant::now();
                let (pid, _) = read_inflight_meta(&mut self.file);
                let leader_stopped = pid.is_some_and(|p| crate::scheduler::stopped(&[p]));
                if leader_stopped {
                    let since = *stopped_since.get_or_insert_with(Instant::now);
                    if since.elapsed() >= stopped_grace {
                        return Ok(WaitResult::TimedOutOrStopped);
                    }
                } else {
                    stopped_since = None;
                }
            }
            let remaining = max_wait.saturating_sub(started.elapsed());
            if remaining.is_zero() {
                return Ok(WaitResult::TimedOutOrStopped);
            }
            std::thread::sleep(pause.min(remaining));
            pause = (pause * 2).min(INFLIGHT_WAIT_MAX_BACKOFF);
        }
    }
}

/// Outcome of [`Store::try_inflight_lock`].
#[derive(Debug)]
pub enum InflightLock {
    /// This process acquired the exclusive lock and should compile the unit.
    Leader(InflightGuard),
    /// Another process holds the exclusive lock; wait and re-check the store.
    Waiter(InflightWaiter),
}

pub struct Store {
    root: PathBuf,
    /// `FORGE_STORE_VERIFY=1`: see [`Store::on_read_failure`].
    verify_reads: bool,
    /// Set if any read on this `Store` saw `InvalidData`, so a fallback
    /// recompile re-verifies existing blobs in [`Store::share_existing`] and
    /// heals same-size corruption even when `verify_reads` is off.
    saw_invalid_data: AtomicBool,
    /// Whether an `EXDEV` clone failure should record a session note suggesting
    /// `forge store config set --project`. Disabled for the C/C++ native cache.
    note_exdev: bool,
    /// At most one `exdev` line per `Store` instance.
    exdev_logged: AtomicBool,
    /// The store's volume: its serial number and whether it can share
    /// blocks between files (see [`Store::clone_into`]).
    #[cfg(windows)]
    store_volume: std::sync::OnceLock<Option<(u32, bool)>>,
    /// The volumes of the build directories seen so far.
    #[cfg(windows)]
    project_volumes: std::sync::Mutex<Vec<(PathBuf, block_clone::Volume)>>,
    /// Whether a store that cannot share blocks has looked at the volume
    /// of a build directory yet.
    #[cfg(windows)]
    project_volume_checked: AtomicBool,
}

pub(super) struct StagedOutput {
    tmp: PathBuf,
    dest: PathBuf,
    method: Method,
    published: bool,
    #[cfg(unix)]
    verified_metadata: Option<fs::Metadata>,
    /// Held since before the bytes were verified. Never for a copy: what is
    /// verified then is what was read from the store, not the new file.
    #[cfg(target_os = "linux")]
    lease: Option<ReadLease>,
    #[cfg(windows)]
    verified_identity: Option<FileIdentity>,
}

#[cfg(unix)]
fn same_file_version(a: &fs::Metadata, b: &fs::Metadata) -> bool {
    a.dev() == b.dev() && a.ino() == b.ino() && a.len() == b.len()
        && a.mtime() == b.mtime() && a.mtime_nsec() == b.mtime_nsec()
        && a.ctime() == b.ctime() && a.ctime_nsec() == b.ctime_nsec()
}

/// Checks whether a verified read-only hardlinked staging file still refers to
/// the same unmodified inode.
///
/// Unlike [`same_file_version`], this ignores `st_ctime`, because POSIX
/// `link(2)` and `unlink(2)` on any other worktree's hardlink to the same
/// store blob legitimately advance `st_ctime` on the shared inode.
#[cfg(unix)]
fn same_readonly_hardlink(a: &fs::Metadata, b: &fs::Metadata) -> bool {
    let a_mode = a.permissions().mode() & 0o7777;
    let b_mode = b.permissions().mode() & 0o7777;
    a.dev() == b.dev()
        && a.ino() == b.ino()
        && a.len() == b.len()
        && a.uid() == b.uid()
        && a.gid() == b.gid()
        && a.mtime() == b.mtime()
        && a.mtime_nsec() == b.mtime_nsec()
        && b.is_file()
        && a_mode == b_mode
        && (b_mode == 0o444 || b_mode == 0o555)
}

/// A lock on a file of the store, released when this is dropped.
///
/// Released, not left to the close: the lock belongs to the open file, and a
/// child forked by any thread shares that file until its `exec` closes the
/// descriptor. Closing ours alone leaves the lock held until then, and
/// whoever asks next without waiting finds the file busy: a collection that
/// does nothing, a unit that is not stored.
#[derive(Debug)]
pub struct FileLock(fs::File);

impl std::ops::Deref for FileLock {
    type Target = fs::File;

    fn deref(&self) -> &fs::File {
        &self.0
    }
}

impl Drop for FileLock {
    fn drop(&mut self) {
        let _ = self.0.unlock();
    }
}

/// Acquires an exclusive `flock` on a store blob with a bounded wait.
///
/// Any process holding a read-only descriptor to a hardlink of the blob (or a
/// suspended `forge` process) could otherwise stall restores indefinitely. On
/// timeout - or on filesystems that reject `LOCK_EX` on `O_RDONLY` descriptors
/// (such as Linux NFS or illumos/Solaris) - returns `None` so the caller
/// safely falls back to copying.
#[cfg(unix)]
fn try_lock_blob_bounded(file: fs::File, timeout: Duration) -> Option<FileLock> {
    try_lock_bounded(file, timeout).ok().flatten()
}

/// Try once even for a zero timeout. Only contention is retryable.
pub(crate) fn try_lock_bounded(file: fs::File, timeout: Duration) -> io::Result<Option<FileLock>> {
    try_lock_bounded_with(file, timeout, std::thread::sleep)
}

/// [`try_lock_bounded`], waiting between attempts with `sleep`.
fn try_lock_bounded_with(file: fs::File, timeout: Duration, mut sleep: impl FnMut(Duration)) -> io::Result<Option<FileLock>> {
    let started = Instant::now();
    let mut backoff = Duration::from_millis(1);
    loop {
        match file.try_lock() {
            Ok(()) => return Ok(Some(FileLock(file))),
            Err(fs::TryLockError::WouldBlock) => {}
            Err(fs::TryLockError::Error(e)) => return Err(e),
        }
        let remaining = timeout.saturating_sub(started.elapsed());
        if remaining.is_zero() {
            return Ok(None);
        }
        sleep(backoff.min(remaining));
        backoff = (backoff * 2).min(Duration::from_millis(20));
        // Check the deadline again before retrying: a wait that overran it,
        // such as a process suspended while it slept, must not lock late.
        if started.elapsed() >= timeout {
            return Ok(None);
        }
    }
}

impl StagedOutput {
    /// The private file, before its publication.
    #[cfg(target_os = "macos")]
    pub(crate) fn path(&self) -> &Path {
        &self.tmp
    }

    #[cfg(unix)]
    pub(crate) fn method(&self) -> Method {
        self.method
    }

    #[cfg(unix)]
    pub(crate) fn verified_mtime(&self) -> Option<SystemTime> {
        self.verified_metadata.as_ref()?.modified().ok()
    }

    /// Sets `mtime` on a freshly copied private staging file before
    /// publication, refreshing its verified metadata snapshot.
    #[cfg(unix)]
    pub(crate) fn set_copied_mtime(&mut self, mtime: SystemTime) -> io::Result<()> {
        if self.method != Method::Copy {
            return Ok(());
        }
        let mut opts = fs::File::options();
        opts.write(true);
        std::os::unix::fs::OpenOptionsExt::custom_flags(&mut opts, libc::O_NOFOLLOW);
        let file = opts.open(&self.tmp)?;
        let current = file.metadata()?;
        if !current.is_file() || current.nlink() != 1 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "staged output changed before setting mtime",
            ));
        }
        if let Some(verified) = &self.verified_metadata
            && !same_file_version(verified, &current)
        {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "staged output changed before setting mtime",
            ));
        }
        file.set_times(fs::FileTimes::new().set_modified(mtime))?;
        self.verified_metadata = Some(file.metadata()?);
        Ok(())
    }

    #[cfg(any(unix, test))]
    pub fn publish(self) -> io::Result<(PathBuf, Method)> {
        let (dest, method, _) = self.publish_with_metadata()?;
        Ok((dest, method))
    }

    pub fn publish_with_metadata(mut self) -> io::Result<(PathBuf, Method, Option<fs::Metadata>)> {
        #[cfg(unix)]
        let md = if let Some(verified) = self.verified_metadata.take()
            && let Ok(current) = fs::symlink_metadata(&self.tmp)
        {
            if self.method == Method::Hardlink {
                if !same_readonly_hardlink(&verified, &current) {
                    return Err(io::Error::new(io::ErrorKind::InvalidData, "staged output changed before publication"));
                }
                same_file_version(&verified, &current).then_some(verified)
            } else {
                if !same_file_version(&verified, &current) {
                    return Err(io::Error::new(io::ErrorKind::InvalidData, "staged output changed before publication"));
                }
                Some(verified)
            }
        } else {
            None
        };
        #[cfg(windows)]
        if let Some(verified) = self.verified_identity.take()
            && FileIdentity::from_path(&self.tmp) != Some(verified)
        {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "staged output changed before publication"));
        }
        #[cfg(not(unix))]
        let md = None;
        fs::rename(&self.tmp, &self.dest)?;
        self.published = true;
        Ok((std::mem::take(&mut self.dest), self.method, md))
    }

    /// [`Self::publish_with_identity`], for a record next to the file.
    pub(crate) fn publish_with_stamp(self) -> io::Result<(PathBuf, Method, Option<String>)> {
        let (dest, method, id) = self.publish_proven()?;
        #[cfg(target_os = "linux")]
        let stamp = id.map(|(id, proven)| if proven { id.proven_stamp() } else { id.stamp_string() });
        #[cfg(not(target_os = "linux"))]
        let stamp = id.map(|(id, _)| id.stamp_string());
        Ok((dest, method, stamp))
    }

    /// Publishes, and returns the identity of the verified bytes. Where
    /// nothing proves that the published file has them, it is the one of the
    /// file before its rename, which a renamed file no longer has on Linux.
    #[cfg_attr(not(unix), allow(dead_code))]
    pub(crate) fn publish_with_identity(self) -> io::Result<(PathBuf, Method, Option<FileIdentity>)> {
        let (dest, method, id) = self.publish_proven()?;
        Ok((dest, method, id.map(|(id, _)| id)))
    }

    /// The identity, and whether it was proven for the published file.
    #[cfg_attr(not(any(windows, target_os = "linux")), allow(unused_mut))]
    #[allow(clippy::type_complexity)]
    fn publish_proven(mut self) -> io::Result<(PathBuf, Method, Option<(FileIdentity, bool)>)> {
        #[cfg(unix)]
        {
            #[cfg(target_os = "linux")]
            let lease = self.lease.take();
            let (dest, method, md) = self.publish_with_metadata()?;
            // The rename changed the `ctime`: the verified identity is not the
            // one of the published file, and would never be found again.
            #[cfg(target_os = "linux")]
            if let Some(id) = lease.zip(md.as_ref()).and_then(|(lease, md)| lease.identity(md)) {
                return Ok((dest, method, Some((id, true))));
            }
            let id = md.as_ref().and_then(FileIdentity::from_metadata);
            Ok((dest, method, id.map(|id| (id, false))))
        }
        #[cfg(windows)]
        {
            let verified = self.verified_identity.take();
            if let Some(verified) = verified
                && FileIdentity::from_path(&self.tmp) != Some(verified)
            {
                return Err(io::Error::new(io::ErrorKind::InvalidData, "staged output changed before publication"));
            }
            fs::rename(&self.tmp, &self.dest)?;
            self.published = true;
            let dest = std::mem::take(&mut self.dest);
            // NTFS rename updates ChangeTime without altering file content or LastWriteTime.
            // Accept the post-rename identity only if it still refers to the exact verified
            // file (`dev` + `ino`) with matching length and modification time.
            let identity = verified.and_then(|v| {
                FileIdentity::from_path(&dest).filter(|now| {
                    now.same_file(&v)
                        && now.len == v.len
                        && now.mtime == v.mtime
                        && now.mtime_nsec == v.mtime_nsec
                })
            });
            Ok((dest, self.method, identity.map(|id| (id, false))))
        }
        #[cfg(not(any(unix, windows)))]
        {
            let (dest, method, _) = self.publish_with_metadata()?;
            Ok((dest, method, None))
        }
    }
}

impl Drop for StagedOutput {
    fn drop(&mut self) {
        if !self.published {
            let _ = fs::remove_file(&self.tmp);
        }
    }
}

static TMP_COUNTER: AtomicU64 = AtomicU64::new(0);

/// Where the active store path came from.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum StoreSource {
    Env,
    ProjectConfig(PathBuf),
    GlobalConfig,
    Default,
}

impl StoreSource {
    pub fn label(&self) -> String {
        match self {
            StoreSource::Env => "env FORGE_STORE".to_string(),
            StoreSource::ProjectConfig(dir) => format!("project config ({})", dir.display()),
            StoreSource::GlobalConfig => "global config".to_string(),
            StoreSource::Default => "default".to_string(),
        }
    }
}

/// The resolved build store root and where it came from.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ResolvedStore {
    pub path: PathBuf,
    pub source: StoreSource,
}

/// Persistent store configuration stored strictly in `$FORGE_HOME/config.toml`.
///
/// Repo-local or ancestor `.forge/config.toml` files are intentionally never
/// read: an untrusted checkout or shared directory must never redirect the
/// store to an attacker-controlled directory.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct StoreConfig {
    pub path: Option<String>,
    pub projects: BTreeMap<String, String>,
    /// `store.max_size`: after a build, a store above this many bytes is
    /// collected in the background to 90% of it (see [`Store::auto_gc`]).
    pub max_size: Option<u64>,
    /// `store.incr_max_size`: maximum bytes kept in `v2/incr-packs/`
    /// (default: [`DEFAULT_INCR_MAX_BYTES`]; `0` disables incremental pack caching).
    pub incr_max_size: Option<u64>,
    /// `[store.s3]`: optional S3-compatible remote L2 build cache settings.
    pub s3: Option<crate::s3::S3StoreConfig>,
    /// Parse error from `[store.s3]`, kept isolated so `[store]` (`path`,
    /// `projects`, `max_size`, `incr_max_size`) remains active even if `[store.s3]` is invalid.
    pub s3_error: Option<String>,
    /// `[build] linker`: optional default linker mode (`auto`, `wild`, `mold`, `lld`, `system`).
    pub build_linker: Option<String>,
    /// Parse error from `[build]`, kept isolated so `[store]` remains active
    /// even if `[build]` is invalid.
    pub build_error: Option<String>,
}

/// Where the effective `incr_max_size` budget came from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum IncrMaxSizeSource {
    Env,
    Config,
    Default,
}

impl IncrMaxSizeSource {
    pub fn label(self) -> &'static str {
        match self {
            Self::Env => "env FORGE_STORE_INCR_MAX_SIZE",
            Self::Config => "config",
            Self::Default => "default",
        }
    }
}

/// Resolves the effective incremental pack LRU budget (in bytes) and its source.
/// Precedence: `FORGE_STORE_INCR_MAX_SIZE` > trusted `config.toml` (`store.incr_max_size`) > [`DEFAULT_INCR_MAX_BYTES`].
pub fn resolve_incr_max_size_with(home: &Path, env_val: Option<&str>) -> (u64, IncrMaxSizeSource) {
    if let Some(v) = env_val.map(str::trim).filter(|s| !s.is_empty())
        && let Some(bytes) = parse_size(v)
    {
        return (bytes, IncrMaxSizeSource::Env);
    }
    if let Ok(Some((_, cfg))) = load_trusted_config_strict(home)
        && let Some(bytes) = cfg.incr_max_size
    {
        return (bytes, IncrMaxSizeSource::Config);
    }
    (DEFAULT_INCR_MAX_BYTES, IncrMaxSizeSource::Default)
}

/// Resolves the effective incremental pack LRU budget (in bytes) from the
/// current environment and trusted `$FORGE_HOME/config.toml`.
pub fn resolve_incr_max_size(home: &Path) -> u64 {
    let env_val = std::env::var("FORGE_STORE_INCR_MAX_SIZE").ok();
    resolve_incr_max_size_with(home, env_val.as_deref()).0
}

/// Resolves both the effective incremental pack LRU budget and its source.
pub fn resolve_incr_max_size_with_source(home: &Path) -> (u64, IncrMaxSizeSource) {
    let env_val = std::env::var("FORGE_STORE_INCR_MAX_SIZE").ok();
    resolve_incr_max_size_with(home, env_val.as_deref())
}

/// `N[K|M|G]` (decimal units, fractions allowed) in bytes.
pub fn parse_size(s: &str) -> Option<u64> {
    let s = s.trim();
    let (num, mult) = match s.chars().last()?.to_ascii_uppercase() {
        'K' => (&s[..s.len() - 1], 1_000),
        'M' => (&s[..s.len() - 1], 1_000_000),
        'G' => (&s[..s.len() - 1], 1_000_000_000),
        _ => (s, 1),
    };
    if let Ok(n) = num.parse::<u64>() {
        return n.checked_mul(mult);
    }
    let bytes = num.parse::<f64>().ok()? * mult as f64;
    (!bytes.is_sign_negative() && bytes < u64::MAX as f64).then_some(bytes as u64)
}

/// The shortest exact [`parse_size`] spelling of `bytes`.
pub fn format_size(bytes: u64) -> String {
    match [(1_000_000_000, 'G'), (1_000_000, 'M'), (1_000, 'K')].into_iter().find(|(unit, _)| bytes >= *unit && bytes.is_multiple_of(*unit)) {
        Some((unit, suffix)) => format!("{}{suffix}", bytes / unit),
        None => bytes.to_string(),
    }
}

/// Maximum size accepted for `$FORGE_HOME/config.toml` (1 MiB).
const MAX_CONFIG_BYTES: u64 = 1 << 20;

/// Path to the only configuration file Forge reads for store overrides.
pub fn config_path(home: &Path) -> PathBuf {
    home.join("config.toml")
}

fn escape_toml_basic_string(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for ch in s.chars() {
        match ch {
            '\\' => out.push_str("\\\\"),
            '"' => out.push_str("\\\""),
            '\u{0008}' => out.push_str("\\b"),
            '\t' => out.push_str("\\t"),
            '\n' => out.push_str("\\n"),
            '\u{000C}' => out.push_str("\\f"),
            '\r' => out.push_str("\\r"),
            c if (c as u32) < 0x20 || c == '\u{007F}' => {
                let _ = write!(out, "\\u{:04X}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

fn parse_max_size(item: &toml_edit::Item) -> Result<u64, String> {
    let bytes = match (item.as_str(), item.as_integer()) {
        (Some(text), _) => parse_size(text),
        (_, Some(n)) => u64::try_from(n).ok(),
        _ => None,
    };
    bytes.filter(|&bytes| bytes > 0).ok_or_else(|| {
        "`store.max_size` must be a size above 0 such as \"8G\", \"500M\" or a number of bytes".to_string()
    })
}

impl StoreConfig {
    pub fn parse(text: &str) -> Result<StoreConfig, String> {
        let doc = toml_edit::Document::parse(text).map_err(|e| format!("invalid TOML: {e}"))?;
        let mut cfg = StoreConfig::default();
        if let Some(build_item) = doc.get("build") {
            match build_item.as_table_like() {
                Some(build_table) => {
                    if let Some(linker_item) = build_table.get("linker") {
                        match linker_item.as_str() {
                            Some(linker) => {
                                let trimmed = linker.trim();
                                if !trimmed.is_empty() {
                                    cfg.build_linker = Some(trimmed.to_string());
                                }
                            }
                            None => {
                                cfg.build_error = Some("`build.linker` must be a string".to_string());
                            }
                        }
                    }
                }
                None => {
                    cfg.build_error = Some("`[build]` must be a table".to_string());
                }
            }
        }
        let Some(store_item) = doc.get("store") else {
            return Ok(cfg);
        };
        let Some(store_table) = store_item.as_table_like() else {
            return Err("`[store]` must be a table".to_string());
        };
        if let Some(path_item) = store_table.get("path") {
            let Some(path) = path_item.as_str() else {
                return Err("`store.path` must be a string".to_string());
            };
            if !path.trim().is_empty() {
                cfg.path = Some(path.to_string());
            }
        }
        if let Some(projects_item) = store_table.get("projects") {
            let Some(projects_table) = projects_item.as_table_like() else {
                return Err("`[store.projects]` must be a table".to_string());
            };
            for (k, v) in projects_table.iter() {
                let Some(val) = v.as_str() else {
                    return Err(format!("`store.projects.{k}` must be a string"));
                };
                if !k.trim().is_empty() && !val.trim().is_empty() {
                    cfg.projects.insert(k.to_string(), val.to_string());
                }
            }
        }
        if let Some(item) = store_table.get("max_size") {
            cfg.max_size = Some(parse_max_size(item)?);
        }
        if let Some(item) = store_table.get("incr_max_size") {
            let bytes = match (item.as_str(), item.as_integer()) {
                (Some(text), _) => parse_size(text),
                (_, Some(n)) => u64::try_from(n).ok(),
                _ => None,
            };
            match bytes {
                Some(bytes) => cfg.incr_max_size = Some(bytes),
                None => return Err("`store.incr_max_size` must be a size such as \"384M\", \"1G\", \"0\" or a number of bytes".to_string()),
            }
        }
        if let Some(s3_item) = store_table.get("s3") {
            match s3_item.as_table_like() {
                Some(s3_table) => match crate::s3::S3StoreConfig::parse_table(s3_table) {
                    Ok(s3_cfg) => {
                        if !s3_cfg.is_empty() {
                            cfg.s3 = Some(s3_cfg);
                        }
                    }
                    Err(err) => {
                        cfg.s3_error = Some(err);
                    }
                },
                None => {
                    cfg.s3_error = Some("`[store.s3]` must be a table".to_string());
                }
            }
        }
        Ok(cfg)
    }

    pub fn to_toml(&self) -> String {
        let mut out = String::new();
        if self.path.is_some() || self.max_size.is_some() || self.incr_max_size.is_some() {
            out.push_str("[store]\n");
        }
        if let Some(path) = &self.path {
            let _ = writeln!(out, "path = {}", escape_toml_basic_string(path));
        }
        if let Some(bytes) = self.max_size {
            let _ = writeln!(out, "max_size = \"{}\"", format_size(bytes));
        }
        if let Some(bytes) = self.incr_max_size {
            let _ = writeln!(out, "incr_max_size = \"{}\"", format_size(bytes));
        }
        if !self.projects.is_empty() {
            if !out.is_empty() {
                out.push('\n');
            }
            out.push_str("[store.projects]\n");
            for (dir, path) in &self.projects {
                let _ = writeln!(
                    out,
                    "{} = {}",
                    escape_toml_basic_string(dir),
                    escape_toml_basic_string(path)
                );
            }
        }
        if let Some(s3) = &self.s3 {
            s3.write_toml(&mut out, escape_toml_basic_string);
        }
        if let Some(linker) = &self.build_linker {
            if !out.is_empty() {
                out.push('\n');
            }
            out.push_str("[build]\n");
            let _ = writeln!(out, "linker = {}", escape_toml_basic_string(linker));
        }
        out
    }
}

/// Opens and reads `$FORGE_HOME/config.toml` if it exists, verifying on Unix
/// that its parent directory (`$FORGE_HOME`) is owned by `geteuid()` and not
/// writable by other users (by everyone, or by a group other than root's or
/// this user's private group: see `trust.rs`), and that `config.toml` is a
/// regular file (opened with `O_NOFOLLOW | O_NONBLOCK`), has `nlink() == 1`
/// (not hardlinked), is owned by `geteuid()`, and is not writable by other
/// users either.
pub fn read_trusted_config(path: &Path) -> Result<Option<String>, String> {
    #[cfg(unix)]
    return read_trusted_config_for(path, crate::trust::Writers::current());
    #[cfg(not(unix))]
    read_trusted_config_for(path)
}

/// [`read_trusted_config`] by the rules of `writers`.
fn read_trusted_config_for(path: &Path, #[cfg(unix)] writers: &crate::trust::Writers) -> Result<Option<String>, String> {
    let mut options = fs::File::options();
    options.read(true);
    #[cfg(unix)]
    std::os::unix::fs::OpenOptionsExt::custom_flags(&mut options, libc::O_NONBLOCK | libc::O_NOFOLLOW);
    let mut file = match options.open(path) {
        Ok(file) => file,
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(None),
        #[cfg(unix)]
        Err(e) if e.raw_os_error() == Some(libc::ELOOP) => {
            return Err(format!("ignoring {}: symbolic link is not allowed", path.display()));
        }
        Err(e) => return Err(format!("cannot read {}: {e}", path.display())),
    };
    #[cfg(not(unix))]
    if fs::symlink_metadata(path).is_ok_and(|md| md.file_type().is_symlink()) {
        return Err(format!("ignoring {}: symbolic link is not allowed", path.display()));
    }
    let md = file.metadata().map_err(|e| format!("cannot inspect {}: {e}", path.display()))?;
    if !md.is_file() {
        return Err(format!("ignoring {}: not a regular file", path.display()));
    }
    #[cfg(unix)]
    {
        let euid = writers.euid;
        let parent = path.parent().filter(|p| !p.as_os_str().is_empty()).unwrap_or_else(|| Path::new("."));
        let dir_md = fs::metadata(parent).map_err(|e| format!("cannot inspect {}: {e}", parent.display()))?;
        if dir_md.uid() != euid {
            return Err(format!(
                "ignoring {}: directory {} is owned by uid {}, expected uid {euid}",
                path.display(),
                parent.display(),
                dir_md.uid()
            ));
        }
        let dir_mode = dir_md.mode() & 0o7777;
        if writers.others_can_write(dir_mode, dir_md.gid()) {
            return Err(format!(
                "ignoring {}: directory {} is group- or world-writable (mode {:04o}; fix with `chmod 700 {}`)",
                path.display(),
                parent.display(),
                dir_mode,
                parent.display()
            ));
        }
        if md.uid() != euid {
            return Err(format!(
                "ignoring {}: owned by uid {}, expected uid {euid}",
                path.display(),
                md.uid()
            ));
        }
        if md.nlink() != 1 {
            return Err(format!(
                "ignoring {}: hard links are not allowed (link count {})",
                path.display(),
                md.nlink()
            ));
        }
        let mode = md.mode() & 0o7777;
        if writers.others_can_write(mode, md.gid()) {
            return Err(format!(
                "ignoring {}: group- or world-writable (mode {:04o}; fix with `chmod 600 {}`)",
                path.display(),
                mode,
                path.display()
            ));
        }
        use std::os::fd::AsRawFd;
        let fd = file.as_raw_fd();
        // SAFETY: `fd` is open for the lifetime of `file`.
        let flags = unsafe { libc::fcntl(fd, libc::F_GETFL) };
        if flags < 0 || unsafe { libc::fcntl(fd, libc::F_SETFL, flags & !libc::O_NONBLOCK) } < 0 {
            return Err(format!("cannot read {}: {}", path.display(), io::Error::last_os_error()));
        }
    }
    let mut bytes = Vec::new();
    (&mut file)
        .take(MAX_CONFIG_BYTES + 1)
        .read_to_end(&mut bytes)
        .map_err(|e| format!("cannot read {}: {e}", path.display()))?;
    if bytes.len() as u64 > MAX_CONFIG_BYTES {
        return Err(format!("ignoring {}: exceeds {} bytes", path.display(), MAX_CONFIG_BYTES));
    }
    let text = String::from_utf8(bytes)
        .map_err(|_| format!("ignoring {}: file is not valid UTF-8", path.display()))?;
    Ok(Some(text))
}

/// Loads and validates `$FORGE_HOME/config.toml`, returning both the raw text
/// and parsed [`StoreConfig`]. Returns `Ok(None)` when the file does not exist.
/// Ignores `config.toml` when `home` is a relative path (e.g. `FORGE_HOME=.forge`)
/// so a relative `FORGE_HOME` can never pick up a repo-local `./.forge/config.toml`.
pub fn load_trusted_config_strict(home: &Path) -> Result<Option<(String, StoreConfig)>, String> {
    let Some(text) = load_trusted_config_text(home)? else {
        return Ok(None);
    };
    let cfg = StoreConfig::parse(&text).map_err(|e| format!("ignoring {}: {e}", config_path(home).display()))?;
    Ok(Some((text, cfg)))
}

/// Loads only `store.max_size` from `$FORGE_HOME/config.toml`, even if
/// unrelated `[store]` keys such as `incr_max_size` are invalid. Returns `Err`
/// if the file may have one that cannot be known, and `Ok(None)` if it has none.
#[cfg(unix)]
pub fn load_trusted_max_size(home: &Path) -> Result<Option<u64>, String> {
    let Some(text) = load_trusted_config_text(home)? else {
        return Ok(None);
    };
    let ignoring = |e: String| format!("ignoring {}: {e}", config_path(home).display());
    let doc = toml_edit::Document::parse(&text).map_err(|e| ignoring(format!("invalid TOML: {e}")))?;
    let Some(store) = doc.get("store") else {
        return Ok(None);
    };
    let store = store.as_table_like().ok_or_else(|| ignoring("`[store]` must be a table".to_string()))?;
    store.get("max_size").map(parse_max_size).transpose().map_err(ignoring)
}

fn load_trusted_config_text(home: &Path) -> Result<Option<String>, String> {
    let path = config_path(home);
    if !home.is_absolute() {
        return match fs::symlink_metadata(&path) {
            Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(None),
            _ => Err(format!(
                "ignoring {}: FORGE_HOME ({}) must be an absolute path",
                path.display(),
                home.display()
            )),
        };
    }
    read_trusted_config(&path)
}

/// Loads only `[store.s3]` from `$FORGE_HOME/config.toml` when the file is
/// trusted and explicitly defines `[store.s3]`.
///
/// Returns `Ok(None)` when `home` is relative, `config.toml` is missing or
/// untrusted (e.g. bad permissions), the file fails top-level TOML parsing, or
/// `[store.s3]` is absent (even if unrelated `[store]` keys such as `max_size`
/// are invalid). Returns `Err` only when `[store.s3]` IS present and invalid.
pub fn load_trusted_s3_config(home: &Path) -> Result<Option<crate::s3::S3StoreConfig>, String> {
    if !home.is_absolute() {
        return Ok(None);
    }
    let path = config_path(home);
    let Ok(Some(text)) = read_trusted_config(&path) else {
        return Ok(None);
    };
    let Ok(doc) = toml_edit::Document::parse(&text) else {
        return Ok(None);
    };
    let Some(s3_item) = doc
        .get("store")
        .and_then(|s| s.as_table_like())
        .and_then(|t| t.get("s3"))
    else {
        return Ok(None);
    };
    match s3_item.as_table_like() {
        Some(s3_table) => {
            let s3_cfg = crate::s3::S3StoreConfig::parse_table(s3_table)?;
            Ok((!s3_cfg.is_empty()).then_some(s3_cfg))
        }
        None => Err("`[store.s3]` must be a table".to_string()),
    }
}

/// Loads only `[build] linker` from `$FORGE_HOME/config.toml` when the file is
/// trusted and explicitly defines `[build] linker`.
///
/// Returns `Ok(None)` when `home` is relative, `config.toml` is missing or
/// untrusted, the file fails top-level TOML parsing, or `[build] linker` is
/// absent (even if unrelated `[store]` keys are invalid). Returns `Err` only
/// when `[build]` or `build.linker` is present with an invalid type.
pub fn load_trusted_build_linker(home: &Path) -> Result<Option<String>, String> {
    if !home.is_absolute() {
        return Ok(None);
    }
    let path = config_path(home);
    let Ok(Some(text)) = read_trusted_config(&path) else {
        return Ok(None);
    };
    let Ok(doc) = toml_edit::Document::parse(&text) else {
        return Ok(None);
    };
    let Some(build_item) = doc.get("build") else {
        return Ok(None);
    };
    let Some(build_table) = build_item.as_table_like() else {
        return Err("`[build]` must be a table".to_string());
    };
    let Some(linker_item) = build_table.get("linker") else {
        return Ok(None);
    };
    let Some(linker) = linker_item.as_str() else {
        return Err("`build.linker` must be a string".to_string());
    };
    let trimmed = linker.trim();
    Ok((!trimmed.is_empty()).then(|| trimmed.to_string()))
}

/// Writes `$FORGE_HOME/config.toml` atomically (`0600` temp file in
/// `$FORGE_HOME` + rename), creating `$FORGE_HOME` as `0700` if absent,
/// tightening an existing group- or world-writable `$FORGE_HOME` owned by the
/// current user to `0700` on Unix, and verifying that the written config passes
/// [`load_trusted_config_strict`].
pub fn save_store_config(home: &Path, cfg: &StoreConfig) -> io::Result<()> {
    create_private_dir_all(home)?;
    #[cfg(unix)]
    {
        // SAFETY: `geteuid` has no preconditions and cannot fail.
        let euid = unsafe { libc::geteuid() };
        let md = fs::symlink_metadata(home)?;
        let dir_md = if md.file_type().is_symlink() {
            if md.uid() != euid {
                return Err(io::Error::new(
                    io::ErrorKind::PermissionDenied,
                    format!(
                        "directory {} is owned by uid {}, expected uid {euid} (fix ownership and run `chmod 700 {}`)",
                        home.display(),
                        md.uid(),
                        home.display()
                    ),
                ));
            }
            fs::metadata(home)?
        } else {
            md
        };
        if dir_md.uid() != euid {
            return Err(io::Error::new(
                io::ErrorKind::PermissionDenied,
                format!(
                    "directory {} is owned by uid {}, expected uid {euid} (fix ownership and run `chmod 700 {}`)",
                    home.display(),
                    dir_md.uid(),
                    home.display()
                ),
            ));
        }
        let mode = dir_md.mode() & 0o7777;
        if mode & 0o022 != 0 {
            fs::set_permissions(home, fs::Permissions::from_mode(0o700)).map_err(|e| {
                io::Error::new(
                    e.kind(),
                    format!(
                        "directory {} is group- or world-writable (mode {:04o}) and could not be tightened to 0700: {e} (fix with `chmod 700 {}`)",
                        home.display(),
                        mode,
                        home.display()
                    ),
                )
            })?;
        }
    }
    let dest = config_path(home);
    let text = cfg.to_toml();
    let (tmp, mut file) = loop {
        let candidate = temp_sibling(&dest);
        match create_private_file(&candidate) {
            Ok(file) => break (candidate, file),
            Err(e) if e.kind() == io::ErrorKind::AlreadyExists => continue,
            Err(e) => return Err(e),
        }
    };
    let result = file
        .write_all(text.as_bytes())
        .and_then(|()| {
            drop(file);
            fs::rename(&tmp, &dest)
        });
    if result.is_err() {
        let _ = fs::remove_file(&tmp);
    }
    result?;
    load_trusted_config_strict(home).map_err(io::Error::other)?;
    Ok(())
}

fn expand_tilde(raw: &str) -> PathBuf {
    if raw == "~" {
        return std::env::home_dir().unwrap_or_else(|| PathBuf::from(raw));
    }
    #[cfg(windows)]
    let rest = raw.strip_prefix("~/").or_else(|| raw.strip_prefix("~\\"));
    #[cfg(not(windows))]
    let rest = raw.strip_prefix("~/");
    if let Some(rest) = rest
        && let Some(home) = std::env::home_dir()
    {
        return home.join(rest);
    }
    PathBuf::from(raw)
}

fn normalize_lexical(path: &Path) -> PathBuf {
    let mut out = PathBuf::new();
    for comp in path.components() {
        match comp {
            Component::CurDir => {}
            Component::ParentDir => {
                if !matches!(out.components().next_back(), None | Some(Component::RootDir | Component::Prefix(_) | Component::ParentDir)) {
                    out.pop();
                } else if !out.is_absolute() {
                    out.push(comp);
                }
            }
            other => out.push(other),
        }
    }
    out
}

/// Canonicalizes `path` if it exists; otherwise canonicalizes its deepest
/// existing ancestor and appends the remaining normalized components.
pub(crate) fn canonicalize_existing_prefix(path: &Path) -> PathBuf {
    if let Ok(canon) = fs::canonicalize(path) {
        return canon;
    }
    let mut tail = Vec::new();
    let mut cur = path;
    loop {
        if let Ok(canon) = fs::canonicalize(cur) {
            let mut out = canon;
            for comp in tail.into_iter().rev() {
                match comp {
                    Component::CurDir => {}
                    Component::ParentDir => {
                        out.pop();
                    }
                    Component::Normal(part) => out.push(part),
                    _ => {}
                }
            }
            return out;
        }
        match cur.components().next_back() {
            Some(comp @ (Component::Normal(_) | Component::CurDir | Component::ParentDir)) => {
                tail.push(comp);
                match cur.parent() {
                    Some(parent) if !parent.as_os_str().is_empty() => cur = parent,
                    _ => break,
                }
            }
            _ => break,
        }
    }
    normalize_lexical(path)
}

/// Expands `~/`, resolves relative paths against `cwd`, and canonicalizes the
/// deepest existing prefix. Used by `forge store config set` / `unset`.
pub(crate) fn resolve_cli_path(raw: &str, cwd: &Path) -> PathBuf {
    let expanded = expand_tilde(raw);
    let abs = if expanded.is_absolute() { expanded } else { cwd.join(expanded) };
    canonicalize_existing_prefix(&abs)
}

/// Resolves a store path stored in `$FORGE_HOME/config.toml`: expands `~/`
/// and resolves relative paths against `home`.
fn resolve_config_path(raw: &str, home: &Path) -> PathBuf {
    let expanded = expand_tilde(raw);
    let full = if expanded.is_absolute() { expanded } else { home.join(expanded) };
    normalize_lexical(&full)
}

/// Canonicalizes a project key from `[store.projects]` in `$FORGE_HOME/config.toml`.
pub(crate) fn canonicalize_project_key(raw: &str, home: &Path) -> PathBuf {
    let expanded = expand_tilde(raw);
    let full = if expanded.is_absolute() { expanded } else { home.join(expanded) };
    canonicalize_existing_prefix(&full)
}

/// Resolves the active store root from an already-loaded [`StoreConfig`].
///
/// Project keys in `[store.projects]` are compared lexically by
/// [`Path::components`] after `~/` expansion with zero per-project `realpath`
/// syscalls (`forge store config set --project` canonicalizes keys on write).
pub fn resolve_from_config(home: &Path, cwd: &Path, cfg: &StoreConfig) -> ResolvedStore {
    if !cfg.projects.is_empty() {
        let cwd_canon = canonicalize_existing_prefix(cwd);
        let cwd_lex = std::path::absolute(cwd)
            .map_or_else(|_| normalize_lexical(cwd), |p| normalize_lexical(&p));
        let mut best: Option<(usize, usize, PathBuf, &str)> = None;
        for (proj, store_val) in &cfg.projects {
            let key = resolve_config_path(proj, home);
            if cwd_canon.starts_with(&key) || cwd_lex.starts_with(&key) {
                let comps = key.components().count();
                let len = key.as_os_str().len();
                let better = best.as_ref().is_none_or(|(bc, bl, _, _)| (comps, len) > (*bc, *bl));
                if better {
                    best = Some((comps, len, key, store_val.as_str()));
                }
            }
        }
        if let Some((_, _, matched_dir, store_val)) = best {
            return ResolvedStore {
                path: resolve_config_path(store_val, home),
                source: StoreSource::ProjectConfig(matched_dir),
            };
        }
    }
    if let Some(path) = &cfg.path {
        return ResolvedStore {
            path: resolve_config_path(path, home),
            source: StoreSource::GlobalConfig,
        };
    }
    ResolvedStore { path: home.join("store"), source: StoreSource::Default }
}

/// Resolves the active store root for `cwd` using `home` and `env_store`:
/// 1. Non-empty `FORGE_STORE`
/// 2. Longest directory prefix match in `[store.projects]` (keys are matched
///    lexically as written after `~/` expansion; `forge store config set --project`
///    canonicalizes keys when writing them)
/// 3. `[store] path` in `$FORGE_HOME/config.toml`
/// 4. Default `$FORGE_HOME/store`
pub fn resolve_root_with_env(home: &Path, cwd: &Path, env_store: Option<&OsStr>) -> ResolvedStore {
    if let Some(s) = env_store.filter(|s| !s.is_empty()) {
        return ResolvedStore { path: PathBuf::from(s), source: StoreSource::Env };
    }
    match load_trusted_config_strict(home) {
        Ok(Some((_, cfg))) => resolve_from_config(home, cwd, &cfg),
        Ok(None) => ResolvedStore { path: home.join("store"), source: StoreSource::Default },
        Err(why) => {
            eprintln!("forge: warning: {why}; falling back to default store");
            ResolvedStore { path: home.join("store"), source: StoreSource::Default }
        }
    }
}

/// Returns `true` on Unix when `a` and `b` reside on different filesystems
/// (`st_dev` mismatch), walking each path up to its nearest existing ancestor.
/// On Linux, two that clone into each other count as one whatever their
/// `st_dev`s: they are subvolumes of the same btrfs. So do two directories on
/// btrfs where that cannot be tried, as nothing says they are apart. Not in
/// `hardlink` mode, though: a hard link never leaves its subvolume.
#[cfg(unix)]
pub fn different_filesystems(a: &Path, b: &Path) -> bool {
    let dev = |path: &Path| nearest_existing(path).map(|(_, dev)| dev);
    let differ = matches!((dev(a), dev(b)), (Some(da), Some(db)) if da != db);
    #[cfg(target_os = "linux")]
    let differ = differ && !(link_mode() == LinkMode::Auto && can_reflink(a, b).unwrap_or_else(|| on_btrfs(a) && on_btrfs(b)));
    differ
}

/// Returns `true` on Windows when `a` and `b` are on different volumes and
/// `b`'s can share blocks between files (a Dev Drive): only there would
/// moving the store next to `b` let builds clone instead of copy.
#[cfg(windows)]
pub fn different_filesystems(a: &Path, b: &Path) -> bool {
    matches!(
        (block_clone::path_volume(a), block_clone::path_volume(b)),
        (Some((va, _)), Some((vb, true))) if va != vb
    )
}

#[cfg(not(any(unix, windows)))]
pub fn different_filesystems(_a: &Path, _b: &Path) -> bool {
    false
}

pub(crate) fn temp_sibling(path: &Path) -> PathBuf {
    let n = TMP_COUNTER.fetch_add(1, Ordering::Relaxed);
    path.with_file_name(format!(".forge-tmp-{}-{n}", std::process::id()))
}

/// Try the operation on the existing directory first. Creating directories
/// eagerly costs a syscall even when all the parents already exist.
pub(super) fn with_parent<T>(path: &Path, mut op: impl FnMut() -> io::Result<T>) -> io::Result<T> {
    match op() {
        Err(e) if e.kind() == io::ErrorKind::NotFound && let Some(parent) = path.parent() => {
            fs::create_dir_all(parent)?;
            op()
        }
        result => result,
    }
}

/// [`with_parent`] for a path of Forge's own under `$FORGE_HOME`: the
/// missing directories, `$FORGE_HOME` included, are created private to
/// their owner ([`create_private_dir_all`]).
pub(crate) fn with_private_parent<T>(path: &Path, mut op: impl FnMut() -> io::Result<T>) -> io::Result<T> {
    match op() {
        Err(e) if e.kind() == io::ErrorKind::NotFound && let Some(parent) = path.parent() => {
            create_private_dir_all(parent)?;
            op()
        }
        result => result,
    }
}

impl Store {
    pub fn resolve_root(cwd: &Path) -> ResolvedStore {
        resolve_root_with_env(&forge_home(), cwd, std::env::var_os("FORGE_STORE").as_deref())
    }

    pub fn resolve_default() -> ResolvedStore {
        Self::resolve_root(&std::env::current_dir().unwrap_or_default())
    }

    pub fn default_root() -> PathBuf {
        Self::resolve_default().path
    }

    fn store_dir(&self) -> &Path {
        self.root.parent().unwrap_or(&self.root)
    }

    /// Clones `src` to the new file `dst`, one of them in the store and the
    /// other in the directory of `project`, the build's side.
    #[cfg(unix)]
    fn clone_into(&self, src: &Path, dst: &Path, _project: &Path) -> io::Result<()> {
        if link_mode() == LinkMode::Copy {
            return Err(io::ErrorKind::Unsupported.into());
        }
        match path_dev(src).zip(dst.parent().and_then(path_dev)) {
            Some((src_dev, dst_dev)) => clone_between(src_dev, dst_dev, || clone_file(src, dst)),
            None => clone_file(src, dst),
        }
    }

    #[cfg(not(any(unix, windows)))]
    fn clone_into(&self, src: &Path, dst: &Path, _project: &Path) -> io::Result<()> {
        clone_file(src, dst)
    }

    /// Windows decides from the two volumes, each looked up once, so that a
    /// clone that cannot work costs no file created and removed again: the
    /// store's must share blocks, and the project's must be the same one.
    /// A project on a volume that shares blocks but is another one fails
    /// like a clone across devices, and the build then says to move the
    /// store; a store that cannot clone says so at most once.
    #[cfg(windows)]
    fn clone_into(&self, src: &Path, dst: &Path, project: &Path) -> io::Result<()> {
        if link_mode() == LinkMode::Copy {
            return Err(io::ErrorKind::Unsupported.into());
        }
        let dir = project.parent().unwrap_or(project);
        let other_device = || io::Error::from_raw_os_error(block_clone::ERROR_NOT_SAME_DEVICE);
        match *self.store_volume.get_or_init(|| block_clone::path_volume(&self.root)) {
            Some((store, true)) => match self.project_volume(dir) {
                Some((serial, true)) if serial == store => clone_file(src, dst),
                Some((_, true)) => Err(other_device()),
                _ => Err(io::ErrorKind::Unsupported.into()),
            },
            // The usual Dev Drive setup: projects on the Dev Drive, the
            // store in the user's profile on the system drive.
            _ if !self.project_volume_checked.swap(true, Ordering::Relaxed)
                && block_clone::path_volume(dir).is_some_and(|(_, shares)| shares) => Err(other_device()),
            _ => Err(io::ErrorKind::Unsupported.into()),
        }
    }

    /// [`block_clone::path_volume`] of a build directory, remembered: a
    /// wrapper writes the outputs of one unit, nearly always to one place.
    #[cfg(windows)]
    fn project_volume(&self, dir: &Path) -> Option<(u32, bool)> {
        let mut seen = self.project_volumes.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some((_, volume)) = seen.iter().find(|(known, _)| known == dir) {
            return *volume;
        }
        let volume = block_clone::path_volume(dir);
        seen.push((dir.to_path_buf(), volume));
        volume
    }

    /// Records a single `exdev\t<store_path>` entry in `__FORGE_SESSION` when a
    /// Rust store clone fails with `EXDEV`. The front-end prints the hint once
    /// after the build (gated on `!parsed.quiet && !run`), keeping wrapper stderr clean
    /// so Cargo never caches and replays the note on no-op builds.
    fn note_cross_device(&self) {
        if !self.note_exdev || self.exdev_logged.swap(true, Ordering::Relaxed) {
            return;
        }
        let Some(session) = std::env::var_os("__FORGE_SESSION") else { return };
        let path = self.store_dir().to_string_lossy().replace(['\t', '\r', '\n'], " ");
        if let Ok(mut f) = fs::File::options().create(!cfg!(windows)).append(true).open(session) {
            let _ = f.write_all(format!("exdev\t{path}\n").as_bytes());
        }
    }

    /// Disables cross-device session notes on this `Store` (used for the C/C++
    /// native object cache, which is not moved by `forge store config set --project`).
    #[cfg(unix)]
    pub fn without_exdev_note(mut self) -> Self {
        self.note_exdev = false;
        self
    }

    pub fn open(root: &Path) -> io::Result<Store> {
        let store = Self::new(root);
        for d in ["blobs", "units", "tmp"] {
            let dir = store.root.join(d);
            store.check_dirs(&dir)?;
            create_private_dir_all(&dir)?;
            store.check_dirs(&dir)?;
        }
        Ok(store)
    }

    /// Fails when `dir` or a directory between it and the store's `v2` (that
    /// one included) is not a real directory. A symbolic link to a directory
    /// there (`v2`, `blobs/ab`, `units/ab/<K1>`, `tmp`, `quarantine`...)
    /// would lead reads and writes out of the store, so every store path is
    /// checked before it is used. Missing directories are fine: the store
    /// creates them private when it needs them. The configured root itself
    /// may be a link (a store on another volume).
    fn check_dirs(&self, dir: &Path) -> io::Result<()> {
        let rel = dir.strip_prefix(&self.root).map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "path outside the store"))?;
        let mut current = self.root.clone();
        for part in std::iter::once(None).chain(rel.components().map(Some)) {
            match part {
                None => {}
                Some(std::path::Component::Normal(name)) => current.push(name),
                Some(_) => return Err(io::Error::new(io::ErrorKind::InvalidInput, "path outside the store")),
            }
            match fs::symlink_metadata(&current) {
                Ok(md) if md.is_dir() => {}
                Ok(_) => {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        format!("{} is not a directory of the store (a symbolic link?)", current.display()),
                    ));
                }
                Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(()),
                Err(e) => return Err(e),
            }
        }
        Ok(())
    }

    /// [`Store::check_dirs`] for the directory that holds `path`.
    fn check_parent(&self, path: &Path) -> io::Result<()> {
        self.check_dirs(path.parent().unwrap_or(&self.root))
    }

    /// [`with_parent`] for a path of this store: missing directories are
    /// created private to their owner, and the parents are checked before
    /// the operation and again once missing ones are created.
    fn with_store_parent<T>(&self, path: &Path, mut op: impl FnMut() -> io::Result<T>) -> io::Result<T> {
        self.check_parent(path)?;
        match op() {
            Err(e) if e.kind() == io::ErrorKind::NotFound && let Some(parent) = path.parent() => {
                create_private_dir_all(parent)?;
                self.check_parent(path)?;
                op()
            }
            result => result,
        }
    }

    /// The wrapper can read a store without creating its layout. Writers
    /// create only the directories they need, even on the first build.
    pub fn new(root: &Path) -> Store {
        Store {
            root: root.join(STORE_VERSION),
            verify_reads: verify_on_read(),
            saw_invalid_data: AtomicBool::new(false),
            note_exdev: true,
            exdev_logged: AtomicBool::new(false),
            #[cfg(windows)]
            store_volume: std::sync::OnceLock::new(),
            #[cfg(windows)]
            project_volumes: std::sync::Mutex::new(Vec::new()),
            #[cfg(windows)]
            project_volume_checked: AtomicBool::new(false),
        }
    }

    /// Whether keeping already-hashed output bytes in memory is likely to avoid
    /// a second full-file read/hash during [`Store::ingest_hashed_file`].
    ///
    /// On clone-capable filesystems such as macOS APFS (same device),
    /// `ingest_hashed_file` clones the on-disk file instead of writing the
    /// buffer, so holding large buffers in memory is unnecessary. Linux asks
    /// the filesystems (`can_reflink`), which spares the ingest that follows
    /// a first clone that cannot work.
    pub fn prefers_buffered_ingest(&self, out_dir: &Path) -> bool {
        #[cfg(target_os = "linux")]
        if link_mode() == LinkMode::Auto {
            return can_reflink(out_dir, &self.root) != Some(true);
        }
        if link_mode() == LinkMode::Copy || different_filesystems(&self.root, out_dir) {
            return true;
        }
        #[cfg(unix)]
        if let Some((sd, td)) = path_dev(&self.root).zip(path_dev(out_dir))
            && reflink_cache::get(sd, td) == Some(false)
        {
            return true;
        }
        !cfg!(target_os = "macos")
    }

    /// Where the Forge plugin keeps the objects of whole programs, by the
    /// key of what the step read (the wrapper tells it; see `gc`).
    pub fn lto_dir(&self) -> PathBuf {
        self.root.join("lto")
    }

    /// Held shared by a writer from the first file it adds for a unit until
    /// the unit's manifest is in place, and exclusively by [`Store::gc`]:
    /// while `gc` holds it, a file no manifest names belongs to no build.
    /// Never waits: `None` while a `gc` holds it, and the writer then stores
    /// nothing, so a build never stalls on a collection.
    pub fn write_lock(&self) -> io::Result<Option<FileLock>> {
        self.lock(false, false)
    }

    /// `None` when `wait` is false and another process holds the lock in a
    /// mode that excludes this one.
    fn lock(&self, exclusive: bool, wait: bool) -> io::Result<Option<FileLock>> {
        self.lock_control("gc.lock", exclusive, wait)
    }

    /// Dedicated lock guarding `v2/incr/` and `v2/incr-packs/` independently of
    /// `v2/gc.lock`. Whenever both locks are needed, `gc.lock` MUST always be
    /// acquired before `incr.lock` (never reversed).
    fn incr_lock(&self, exclusive: bool, wait: bool) -> io::Result<Option<FileLock>> {
        self.lock_control("incr.lock", exclusive, wait)
    }

    fn lock_control(&self, name: &str, exclusive: bool, wait: bool) -> io::Result<Option<FileLock>> {
        let file = self.open_control_file(name)?;
        let locked = match (exclusive, wait) {
            (true, true) => file.lock(),
            (false, true) => file.lock_shared(),
            (true, false) => match file.try_lock() {
                Err(fs::TryLockError::WouldBlock) => return Ok(None),
                result => result.map_err(io::Error::from),
            },
            (false, false) => match file.try_lock_shared() {
                Err(fs::TryLockError::WouldBlock) => return Ok(None),
                result => result.map_err(io::Error::from),
            },
        };
        locked.map(|()| Some(FileLock(file)))
    }

    fn try_incr_lock_shared_bounded(&self, timeout: Duration) -> io::Result<Option<FileLock>> {
        let file = self.open_control_file("incr.lock")?;
        let deadline = Instant::now() + timeout;
        let mut delay = Duration::from_millis(2);
        loop {
            match file.try_lock_shared() {
                Ok(()) => return Ok(Some(FileLock(file))),
                Err(fs::TryLockError::WouldBlock) => {
                    let now = Instant::now();
                    if now >= deadline {
                        return Ok(None);
                    }
                    std::thread::sleep(delay.min(deadline - now));
                    delay = (delay * 2).min(Duration::from_millis(25));
                }
                Err(fs::TryLockError::Error(e)) => return Err(e),
            }
        }
    }

    /// The regular file `name` at the top of the store (`gc.lock`,
    /// `gc.auto`), created if missing.
    fn open_control_file(&self, name: &str) -> io::Result<fs::File> {
        self.open_private_file(&self.root.join(name), Create::IfMissing, &format!("the store's {name}"))
    }

    /// Path to the cross-worktree single-flight lock file for unit `k1`.
    pub fn inflight_lock_path(&self, k1: &str) -> PathBuf {
        let shard = k1.get(..2).filter(|_| valid_blob_id(k1)).unwrap_or("invalid");
        self.root.join("inflight").join(shard).join(format!("{k1}.lock"))
    }

    /// Opens for reading and writing the regular file at `path` in the store
    /// (`what` in errors), created private as `create` says: never through a
    /// link or a reparse point, nor into a FIFO.
    fn open_private_file(&self, path: &Path, create: Create, what: &str) -> io::Result<fs::File> {
        self.open_private_file_with(path, create, false, what)
    }

    /// [`Store::open_private_file`], with every write at the end of the
    /// file when `append`.
    fn open_private_file_with(&self, path: &Path, create: Create, append: bool, what: &str) -> io::Result<fs::File> {
        let mut options = fs::File::options();
        options.read(true).write(true).append(append);
        match create {
            Create::No => {}
            Create::IfMissing => {
                options.create(true);
            }
            Create::New => {
                options.create_new(true);
            }
        }
        #[cfg(unix)]
        {
            // A FIFO planted here must not hang the open: it fails the check
            // below. (`flock` blocks or not by its own flag, not this one.)
            use std::os::unix::fs::OpenOptionsExt;
            options.mode(0o600).custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK);
        }
        #[cfg(windows)]
        {
            use std::os::windows::fs::OpenOptionsExt;
            const FILE_FLAG_OPEN_REPARSE_POINT: u32 = 0x0020_0000;
            options.custom_flags(FILE_FLAG_OPEN_REPARSE_POINT);
        }
        let file = if create != Create::No {
            self.with_store_parent(path, || options.open(path))
        } else {
            self.check_parent(path)?;
            options.open(path)
        };
        #[cfg(unix)]
        let file = file.map_err(|e| {
            if e.raw_os_error() == Some(libc::ELOOP) {
                return io::Error::new(io::ErrorKind::InvalidData, format!("{what} is a symbolic link"));
            }
            e
        });
        let file = file?;
        let md = file.metadata()?;
        #[cfg(windows)]
        {
            use std::os::windows::fs::MetadataExt;
            const FILE_ATTRIBUTE_REPARSE_POINT: u32 = 0x0400;
            if (md.file_attributes() & FILE_ATTRIBUTE_REPARSE_POINT) != 0 {
                return Err(io::Error::new(io::ErrorKind::InvalidData, format!("{what} is a reparse point")));
            }
        }
        if !md.is_file() {
            return Err(io::Error::new(io::ErrorKind::InvalidData, format!("{what} is not a regular file")));
        }
        Ok(file)
    }

    /// Attempts to acquire the cross-worktree single-flight lock for unit `k1`.
    ///
    /// Returns [`InflightLock::Leader`] if this process acquired the exclusive
    /// lock, or [`InflightLock::Waiter`] if another worktree is already
    /// compiling `k1`. Must be called BEFORE acquiring scheduler slots so
    /// waiters never hold CPU or memory slots while waiting on a leader.
    pub fn try_inflight_lock(&self, k1: &str) -> io::Result<InflightLock> {
        if !valid_blob_id(k1) {
            return Err(io::Error::new(io::ErrorKind::InvalidInput, "bad store key"));
        }
        let path = self.inflight_lock_path(k1);
        for _ in 0..3 {
            let file = self.open_private_file(&path, Create::IfMissing, "in-flight lock")?;
            match file.try_lock() {
                Ok(()) => {
                    // Verify our locked fd still refers to the live path on disk
                    // in case a concurrent `Store::gc` unlinked it right between
                    // `open` and `try_lock`.
                    #[cfg(unix)]
                    let still_linked = {
                        let fd_md = file.metadata()?;
                        fs::symlink_metadata(&path)
                            .is_ok_and(|p_md| p_md.dev() == fd_md.dev() && p_md.ino() == fd_md.ino())
                    };
                    #[cfg(not(unix))]
                    let still_linked = true;
                    if !still_linked {
                        let _ = file.unlock();
                        continue;
                    }
                    let mut file = file;
                    let pid = std::process::id();
                    write_inflight_state(&mut file, pid, "running");
                    return Ok(InflightLock::Leader(InflightGuard { file, pid }));
                }
                Err(fs::TryLockError::WouldBlock) => {
                    return Ok(InflightLock::Waiter(InflightWaiter { file }));
                }
                Err(fs::TryLockError::Error(e)) => return Err(e),
            }
        }
        Err(io::Error::new(io::ErrorKind::WouldBlock, "in-flight lock file rotated concurrently"))
    }

    /// Sweeps idle single-flight lock files in `v2/inflight/` without disturbing
    /// locks currently held by active compilations.
    fn sweep_inflight(&self) {
        let inflight = self.root.join("inflight");
        if self.check_dirs(&inflight).is_err() || fs::symlink_metadata(&inflight).is_err() {
            return;
        }
        for shard in root_entries(&inflight).into_iter().filter(is_directory) {
            let shard_path = shard.path();
            if self.check_dirs(&shard_path).is_err() {
                continue;
            }
            for entry in read_dir_entries(&shard_path) {
                let path = entry.path();
                if !entry.file_type().is_ok_and(|t| t.is_file()) {
                    continue;
                }
                let Ok(file) = self.open_private_file(&path, Create::No, "in-flight lock") else {
                    continue;
                };
                if file.try_lock().is_ok() {
                    #[cfg(unix)]
                    {
                        let _ = fs::remove_file(&path);
                        let _ = file.unlock();
                    }
                    #[cfg(not(unix))]
                    {
                        let _ = file.unlock();
                        drop(file);
                        let _ = fs::remove_file(&path);
                    }
                }
            }
            let _ = fs::remove_dir(&shard_path);
        }
        let _ = fs::remove_dir(&inflight);
    }

    /// Where the backend reports on one rustc invocation (`unit-<id>.report`,
    /// see `wrapper::UnitReport`), in a staging directory that exists, is
    /// private when this creates it, and is no symbolic link. `gc` leaves
    /// recent reports to their builds and removes what a crashed wrapper
    /// left.
    pub fn unit_report_path(&self, id: &str) -> io::Result<PathBuf> {
        let path = self.root.join("tmp").join(format!("unit-{id}.report"));
        self.check_parent(&path)?;
        create_private_dir_all(path.parent().unwrap_or(&self.root))?;
        self.check_parent(&path)?;
        Ok(path)
    }

    fn tmp_path(&self) -> PathBuf {
        let n = TMP_COUNTER.fetch_add(1, Ordering::Relaxed);
        self.root.join("tmp").join(format!("{}-{n}", std::process::id()))
    }

    /// Writes a file where every blob and unit is staged, and removes it.
    /// The file is this call's own: never one that was there before.
    pub fn check_writable(&self) -> io::Result<()> {
        loop {
            let nanos = SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_nanos());
            let n = TMP_COUNTER.fetch_add(1, Ordering::Relaxed);
            let probe = self.root.join("tmp").join(format!("probe-{}-{nanos}-{n}", std::process::id()));
            self.check_parent(&probe)?;
            match create_private_file(&probe) {
                Ok(mut file) => {
                    let written = file.write_all(b"forge");
                    drop(file);
                    // (`forge gc` may have been there first.)
                    let removed = fs::remove_file(&probe).or_else(|e| if e.kind() == io::ErrorKind::NotFound { Ok(()) } else { Err(e) });
                    return written.and(removed);
                }
                Err(e) if e.kind() == io::ErrorKind::AlreadyExists => {}
                Err(e) => return Err(e),
            }
        }
    }

    /// Where the blob `sha` lives. Callers check [`valid_blob_id`] first;
    /// an invalid name maps to a path no valid blob can have.
    pub fn blob_path(&self, sha: &str) -> PathBuf {
        let shard = sha.get(..2).filter(|_| valid_blob_id(sha)).unwrap_or("invalid");
        self.root.join("blobs").join(shard).join(sha)
    }

    /// Where a cold zstd-compressed blob `sha` lives (`<sha>.zst`, keyed by the
    /// raw content BLAKE3 digest).
    pub fn compressed_blob_path(&self, sha: &str) -> PathBuf {
        let shard = sha.get(..2).filter(|_| valid_blob_id(sha)).unwrap_or("invalid");
        self.root.join("blobs").join(shard).join(format!("{sha}{COMPRESSED_BLOB_SUFFIX}"))
    }

    /// Where a solid-zstd workspace incremental session pack `sha` lives
    /// (`v2/incr-packs/<ab>/<sha>.zst`).
    pub fn incr_pack_path(&self, sha: &str) -> PathBuf {
        let shard = sha.get(..2).filter(|_| valid_blob_id(sha)).unwrap_or("invalid");
        self.root
            .join("incr-packs")
            .join(shard)
            .join(format!("{sha}{COMPRESSED_BLOB_SUFFIX}"))
    }

    /// Where damaged or tampered entries are moved to (see [`Store::verify`]).
    pub fn quarantine_dir(&self) -> PathBuf {
        self.root.join("quarantine")
    }

    /// Moves `path` (a file, or a whole directory) out of the store's live
    /// layout and into its quarantine, under a fresh name. Builds never read
    /// from the quarantine, and `forge store gc` removes it by age.
    pub fn quarantine(&self, path: &Path) -> io::Result<PathBuf> {
        // Neither where the entry is nor where it goes may lead out of the
        // store (the entry itself may be a link: `rename` moves the link).
        self.check_parent(path)?;
        let name = path.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
        loop {
            let nanos = SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_nanos());
            let n = TMP_COUNTER.fetch_add(1, Ordering::Relaxed);
            let dest = self.quarantine_dir().join(format!("{name}.{nanos}-{}-{n}", std::process::id()));
            self.check_parent(&dest)?;
            if fs::symlink_metadata(&dest).is_ok() {
                continue;
            }
            return self.with_store_parent(&dest, || fs::rename(path, &dest)).map(|()| dest);
        }
    }

    /// Called when reading the blob `sha` failed. With `FORGE_STORE_VERIFY=1`,
    /// a blob whose own bytes do not match its name is quarantined.
    fn on_read_failure(&self, sha: &str, error: &io::Error) {
        if error.kind() != io::ErrorKind::InvalidData {
            return;
        }
        self.saw_invalid_data.store(true, Ordering::Relaxed);
        if !self.verify_reads || !valid_blob_id(sha) {
            return;
        }
        let blob = self.blob_path(sha);
        if self.check_parent(&blob).is_err() {
            return;
        }
        match verified_bytes(&blob, sha) {
            Err(e) if e.kind() == io::ErrorKind::InvalidData => {
                if let Ok(dest) = self.quarantine(&blob) {
                    eprintln!("forge: store: blob {sha} failed verification; quarantined at {}", dest.display());
                }
                return;
            }
            Ok(_) => return,
            Err(_) => {}
        }
        let zst = self.compressed_blob_path(sha);
        let zst_damaged = match verify_compressed_blob(&zst, sha, None, &mut Vec::new()) {
            Err(e) => e.kind() == io::ErrorKind::InvalidData,
            Ok(_) => false,
        };
        if zst_damaged && let Ok(dest) = self.quarantine(&zst) {
            eprintln!("forge: store: blob {sha}{COMPRESSED_BLOB_SUFFIX} failed verification; quarantined at {}", dest.display());
        }
    }

    /// Adds `file`, whose content hash is `sha`, to the store.
    #[cfg_attr(not(test), allow(dead_code))]
    pub fn ingest_file(&self, file: &Path, sha: &str) -> io::Result<Method> {
        self.ingest_file_inner(file, sha, None, IngestPolicy::NoHardlink, None)
    }

    /// Like [`Store::ingest_file`], with an explicit [`IngestPolicy`] and
    /// optional pre-hash metadata for race-checked hard-link-back on
    /// non-reflink filesystems.
    pub fn ingest_file_with_policy(
        &self,
        file: &Path,
        sha: &str,
        policy: IngestPolicy,
        expected_md: Option<&fs::Metadata>,
    ) -> io::Result<Method> {
        self.ingest_file_inner(file, sha, None, policy, expected_md)
    }

    /// Adds `file`, whose already-hashed bytes are in `data`, to the store.
    ///
    /// When the filesystem supports copy-on-write clones, the on-disk file is
    /// still cloned and verified so the output and store share blocks. When
    /// cloning is unavailable, `data` is written directly to a private staging
    /// file and published without re-reading or re-hashing `file`.
    #[cfg_attr(not(any(unix, test)), allow(dead_code))]
    pub fn ingest_hashed_file(&self, file: &Path, data: &HashedBytes) -> io::Result<Method> {
        self.ingest_file_inner(file, data.sha(), Some(data.bytes()), IngestPolicy::NoHardlink, None)
    }

    /// Like [`Store::ingest_hashed_file`], with an explicit [`IngestPolicy`]
    /// and optional pre-hash metadata for race-checked hard-link-back on
    /// non-reflink filesystems.
    pub fn ingest_hashed_file_with_policy(
        &self,
        file: &Path,
        data: &HashedBytes,
        policy: IngestPolicy,
        expected_md: Option<&fs::Metadata>,
    ) -> io::Result<Method> {
        self.ingest_file_inner(file, data.sha(), Some(data.bytes()), policy, expected_md)
    }

    fn ingest_file_inner(
        &self,
        file: &Path,
        sha: &str,
        verified_data: Option<&[u8]>,
        policy: IngestPolicy,
        expected_md: Option<&fs::Metadata>,
    ) -> io::Result<Method> {
        if !valid_blob_id(sha) {
            return Err(io::Error::other("bad blob name"));
        }
        let blob = self.blob_path(sha);
        self.check_parent(&blob)?;
        let expected_len = verified_data.map(|d| d.len() as u64);
        if let Ok(method) = self.share_existing(file, &blob, sha, expected_len, policy, expected_md) {
            return Ok(method);
        }
        let tmp = self.tmp_path();
        // Two worktrees can produce the same bytes at once. Keep the first
        // blob so their outputs can share one set of blocks.
        let result = (|| {
            let mode = link_mode();
            let try_clone = if cfg!(unix) {
                mode == LinkMode::Auto
            } else {
                mode != LinkMode::Copy
            };
            let mut cloned = false;
            if try_clone && fs::symlink_metadata(file).is_ok_and(|md| md.is_file()) {
                match self.with_store_parent(&tmp, || self.clone_into(file, &tmp, file)) {
                    Ok(()) => cloned = true,
                    Err(e) if is_exdev(&e) => self.note_cross_device(),
                    Err(_) => {}
                }
            }
            if !cloned {
                #[cfg(unix)]
                if let Some(method) = self.try_relink_new_output(file, &blob, &tmp, sha, expected_len, policy, expected_md) {
                    return Ok(method);
                }
            }
            let (method, needs_verify) = if cloned {
                (Method::Clone, true)
            } else {
                match verified_data {
                    Some(data) => self.with_store_parent(&tmp, || {
                        let mut out = create_private_file(&tmp)?;
                        if let Err(e) = out.write_all(data) {
                            drop(out);
                            let _ = fs::remove_file(&tmp);
                            return Err(e);
                        }
                        Ok((Method::Copy, false))
                    })?,
                    None => {
                        self.with_store_parent(&tmp, || copy_new(file, &tmp))?;
                        (Method::Copy, true)
                    }
                }
            };
            // If `tmp` came from the on-disk `file`, `file` may have changed
            // since `sha` was computed: never publish a blob whose bytes don't
            // match its name. Bytes written directly from `HashedBytes` were
            // already hashed from that exact buffer.
            if needs_verify {
                verified_bytes(&tmp, sha)?;
            }
            if let Err(e) = self.with_store_parent(&blob, || fs::hard_link(&tmp, &blob)) {
                if e.kind() == io::ErrorKind::AlreadyExists
                    && let Ok(existing) = self.share_existing(file, &blob, sha, expected_len, policy, expected_md)
                {
                    return Ok(existing);
                }
                // Filesystems without hard links, or an existing damaged blob.
                fs::rename(&tmp, &blob)?;
            }
            Ok(method)
        })();
        let _ = fs::remove_file(&tmp);
        if result.is_ok() {
            let _ = fs::remove_file(self.compressed_blob_path(sha));
        }
        result
    }

    fn share_existing(
        &self,
        file: &Path,
        blob: &Path,
        sha: &str,
        expected_len: Option<u64>,
        policy: IngestPolicy,
        expected_md: Option<&fs::Metadata>,
    ) -> io::Result<Method> {
        self.check_parent(blob)?;
        let src = fs::symlink_metadata(blob)?;
        if !src.is_file() {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "not a regular store file"));
        }
        let expected_len = expected_len.or_else(|| fs::metadata(file).ok().filter(|md| md.is_file()).map(|md| md.len()));
        if expected_len.is_some_and(|len| src.len() != len) {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "store file truncated or incorrect size"));
        }
        #[cfg(any(target_os = "macos", target_os = "linux"))]
        let shared = if link_mode() == LinkMode::Auto {
            match self.reclone_output(file, blob, sha, &src) {
                Ok(()) => true,
                Err(e) if e.kind() == io::ErrorKind::InvalidData => {
                    self.saw_invalid_data.store(true, Ordering::Relaxed);
                    return Err(e);
                }
                Err(_) => false,
            }
        } else {
            false
        };
        #[cfg(not(any(target_os = "macos", target_os = "linux")))]
        let shared = {
            let _ = file;
            false
        };
        if shared {
            return Ok(Method::Clone);
        }
        #[cfg(unix)]
        match self.relink_output(file, blob, sha, &src, policy, expected_md) {
            Ok(true) => return Ok(Method::Hardlink),
            Ok(false) => {}
            Err(e) if e.kind() == io::ErrorKind::InvalidData => {
                self.saw_invalid_data.store(true, Ordering::Relaxed);
                return Err(e);
            }
            Err(_) => {}
        }
        #[cfg(not(unix))]
        let _ = (policy, expected_md);
        if self.verify_reads || self.saw_invalid_data.load(Ordering::Relaxed) {
            read_verified_file(blob, sha, src.len(), &mut Vec::new())?;
        } else {
            // Reads still verify every hit before publishing into `target/`.
            // Avoid re-reading and re-hashing an already-committed immutable
            // blob on copy-only filesystems unless strict verification is on
            // or a prior read failure on this store signaled corruption.
            let file = open_regular(blob)?;
            if file.metadata()?.len() != src.len() {
                return Err(io::Error::new(io::ErrorKind::InvalidData, "store file truncated or incorrect size"));
            }
        }
        Ok(Method::Copy)
    }

    /// Case A hard-link-back on ingest: when the store does not yet hold `blob`
    /// and reflinks are unsupported on this filesystem (e.g. Linux `ext4`),
    /// take `file` directly into the store by enforcing `0444` (or `0555` for
    /// eligible build-script executables and proc-macro shared libraries) and
    /// hardlinking it into `blob` (keeping `file`'s original `mtime` intact).
    ///
    /// Fail-safe: any precondition failure or error restores `file`'s mode and
    /// returns `None` so the caller falls back cleanly to the copy path.
    #[cfg(unix)]
    #[allow(clippy::too_many_arguments)]
    fn try_relink_new_output(
        &self,
        file: &Path,
        blob: &Path,
        tmp: &Path,
        sha: &str,
        expected_len: Option<u64>,
        policy: IngestPolicy,
        expected_md: Option<&fs::Metadata>,
    ) -> Option<Method> {
        let mode = link_mode();
        if mode == LinkMode::Copy {
            return None;
        }
        let (desired_mode, want_exec) = match policy {
            IngestPolicy::NoHardlink => return None,
            IngestPolicy::AllowSharedHardlink | IngestPolicy::ExclusiveHardlinkOnly => {
                if !hardlink_eligible_path(file) {
                    return None;
                }
                (0o444u32, false)
            }
            IngestPolicy::AllowSharedExecHardlink(_) => {
                if mode != LinkMode::Hardlink || !hardlink_exec_eligible_path(file) {
                    return None;
                }
                (0o555u32, true)
            }
        };
        if running_as_root() {
            return None;
        }
        let mut f = open_regular(file).ok()?;
        let md = f.metadata().ok()?;
        let src_mode = md.permissions().mode() & 0o7777;
        let src_exec = (src_mode & 0o111) != 0;
        if !md.is_file()
            || md.len() == 0
            || expected_len.is_some_and(|len| md.len() != len)
            || md.nlink() != 1
            || src_exec != want_exec
            || (src_mode & 0o7000) != 0
            || !no_file_flags(&md)
        {
            return None;
        }
        if let Some(exp) = expected_md
            && !same_file_version(&md, exp)
        {
            return None;
        }
        let path_md = fs::symlink_metadata(file).ok()?;
        if !path_md.is_file() || !same_file_version(&md, &path_md) {
            return None;
        }
        let store_dev = path_dev(&self.root)?;
        if md.dev() != store_dev {
            return None;
        }
        if mode == LinkMode::Auto && reflink_cache::get(md.dev(), store_dev) != Some(false) {
            return None;
        }

        let orig_mode = src_mode & 0o777;
        if orig_mode != desired_mode
            && f.set_permissions(fs::Permissions::from_mode(desired_mode)).is_err()
        {
            return None;
        }
        let restore_perms = |f: &fs::File| {
            if orig_mode != desired_mode {
                let _ = f.set_permissions(fs::Permissions::from_mode(orig_mode));
            }
        };

        let after_chmod = match f.metadata() {
            Ok(m) => m,
            Err(_) => {
                restore_perms(&f);
                return None;
            }
        };
        if after_chmod.dev() != md.dev()
            || after_chmod.ino() != md.ino()
            || after_chmod.len() != md.len()
            || after_chmod.mtime() != md.mtime()
            || after_chmod.mtime_nsec() != md.mtime_nsec()
            || after_chmod.nlink() != 1
            || (after_chmod.permissions().mode() & 0o7777) != desired_mode
        {
            restore_perms(&f);
            return None;
        }
        if verify_file_stream(&mut f, sha, md.len(), &mut Vec::new()).is_err() {
            restore_perms(&f);
            return None;
        }
        let after_verify = match f.metadata() {
            Ok(m) => m,
            Err(_) => {
                restore_perms(&f);
                return None;
            }
        };
        if !same_readonly_hardlink(&after_chmod, &after_verify) {
            restore_perms(&f);
            return None;
        }

        // Stage a hardlink into `v2/tmp/` first and confirm `file` was not
        // swapped to another inode between `open_regular` and `hard_link`.
        if self.with_store_parent(tmp, || fs::hard_link(file, tmp)).is_err() {
            let _ = fs::remove_file(tmp);
            restore_perms(&f);
            return None;
        }
        let tmp_ok = fs::symlink_metadata(tmp).is_ok_and(|tmd| {
            tmd.is_file()
                && tmd.dev() == md.dev()
                && tmd.ino() == md.ino()
                && tmd.len() == md.len()
                && tmd.mtime() == md.mtime()
                && tmd.mtime_nsec() == md.mtime_nsec()
                && (tmd.permissions().mode() & 0o7777) == desired_mode
        });
        if !tmp_ok {
            let _ = fs::remove_file(tmp);
            restore_perms(&f);
            return None;
        }

        match self.with_store_parent(blob, || fs::hard_link(tmp, blob)) {
            Ok(()) => {
                let _ = fs::remove_file(tmp);
                Some(Method::Hardlink)
            }
            Err(e) if e.kind() == io::ErrorKind::AlreadyExists => {
                let _ = fs::remove_file(tmp);
                restore_perms(&f);
                let refreshed = f.metadata().ok();
                drop(f);
                self.share_existing(file, blob, sha, expected_len, policy, refreshed.as_ref()).ok()
            }
            Err(_) => {
                let _ = fs::remove_file(tmp);
                restore_perms(&f);
                None
            }
        }
    }

    /// Case B hard-link-back on ingest: when `blob` already exists in the store
    /// and reflinks are unsupported on this filesystem (e.g. Linux `ext4`),
    /// atomically replace `file` with a verified read-only (`0444` or `0555`)
    /// hardlink to `blob` via sibling temp hardlink + rename, without ever
    /// mutating `blob`'s `mtime`.
    #[cfg(unix)]
    fn relink_output(
        &self,
        file: &Path,
        blob: &Path,
        sha: &str,
        src: &fs::Metadata,
        policy: IngestPolicy,
        expected_md: Option<&fs::Metadata>,
    ) -> io::Result<bool> {
        let mode = link_mode();
        if mode == LinkMode::Copy {
            return Ok(false);
        }
        let (desired_mode, want_exec) = match policy {
            IngestPolicy::NoHardlink => return Ok(false),
            IngestPolicy::AllowSharedHardlink | IngestPolicy::ExclusiveHardlinkOnly => {
                if !hardlink_eligible_path(file) {
                    return Ok(false);
                }
                (0o444u32, false)
            }
            IngestPolicy::AllowSharedExecHardlink(_) => {
                if mode != LinkMode::Hardlink || !hardlink_exec_eligible_path(file) {
                    return Ok(false);
                }
                (0o555u32, true)
            }
        };
        if running_as_root() || src.len() == 0 {
            return Ok(false);
        }
        let Ok(md) = fs::symlink_metadata(file) else {
            return Ok(false);
        };
        let src_mode = md.permissions().mode() & 0o7777;
        let src_exec = (src_mode & 0o111) != 0;
        if !md.is_file()
            || md.len() != src.len()
            || md.dev() != src.dev()
            || md.uid() != src.uid()
            || md.gid() != src.gid()
            || src_exec != want_exec
            || (src_mode & 0o7000) != 0
            || !no_file_flags(&md)
            || !no_file_flags(src)
        {
            return Ok(false);
        }
        if mode == LinkMode::Auto && reflink_cache::get(src.dev(), md.dev()) != Some(false) {
            return Ok(false);
        }
        if let Some(exp) = expected_md
            && !same_file_version(&md, exp)
        {
            return Ok(false);
        }
        // Already sharing the exact read-only store inode.
        if md.ino() == src.ino() {
            if (src.permissions().mode() & 0o7777) != desired_mode {
                return Ok(false);
            }
            if self.verify_reads || self.saw_invalid_data.load(Ordering::Relaxed) {
                let mut f = open_regular(blob)?;
                verify_file_stream(&mut f, sha, src.len(), &mut Vec::new())?;
            }
            return Ok(true);
        }
        // Never replace an output file that is already hardlinked elsewhere.
        if md.nlink() != 1 {
            return Ok(false);
        }

        let Some(blob_file) = try_lock_blob_bounded(open_regular(blob)?, Duration::from_secs(2)) else {
            return Ok(false);
        };
        let bmd = blob_file.metadata()?;
        if !bmd.is_file() || bmd.len() != md.len() {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "store file truncated or incorrect size"));
        }
        if bmd.dev() != md.dev() || bmd.nlink() == 0 {
            return Ok(false);
        }
        let Ok(blob_path_md) = fs::symlink_metadata(blob) else {
            return Ok(false);
        };
        if blob_path_md.dev() != bmd.dev() || blob_path_md.ino() != bmd.ino() {
            return Ok(false);
        }
        let cur_mode = bmd.permissions().mode() & 0o7777;
        // Preserve Cargo freshness without ever bumping `mtime` on the existing
        // blob: safe when the unit writes a fresh `.rmeta`
        // (`AllowSharedHardlink`), when the existing blob satisfies `min_mtime`
        // (`AllowSharedExecHardlink`), or when the existing blob is already at
        // least as new as `file` (`ExclusiveHardlinkOnly`).
        match policy {
            IngestPolicy::AllowSharedHardlink => {}
            IngestPolicy::AllowSharedExecHardlink(min_mtime) => {
                if bmd.modified().ok().is_none_or(|bm| bm < min_mtime) {
                    return Ok(false);
                }
            }
            IngestPolicy::ExclusiveHardlinkOnly => {
                let fresh_enough = bmd
                    .modified()
                    .ok()
                    .zip(md.modified().ok())
                    .is_some_and(|(bm, fm)| bm >= fm);
                if !fresh_enough {
                    return Ok(false);
                }
            }
            IngestPolicy::NoHardlink => return Ok(false),
        }
        if bmd.nlink() > 1 {
            if cur_mode != desired_mode {
                return Ok(false);
            }
        } else if cur_mode != desired_mode
            && ((cur_mode & 0o7000) != 0
                || blob_file.set_permissions(fs::Permissions::from_mode(desired_mode)).is_err())
        {
            return Ok(false);
        }

        let tmp = loop {
            let candidate = temp_sibling(file);
            if candidate == file {
                continue;
            }
            match fs::hard_link(blob, &candidate) {
                Ok(()) => break candidate,
                Err(e) if e.kind() == io::ErrorKind::AlreadyExists => continue,
                Err(_) => return Ok(false),
            }
        };
        drop(blob_file);

        let result = (|| -> io::Result<bool> {
            let mut tmp_file = open_regular(&tmp)?;
            let before = tmp_file.metadata()?;
            if before.dev() != bmd.dev()
                || before.ino() != bmd.ino()
                || before.len() != md.len()
                || (before.permissions().mode() & 0o7777) != desired_mode
            {
                return Ok(false);
            }
            // A damaged store entry must never replace a successful compiler output.
            verify_file_stream(&mut tmp_file, sha, md.len(), &mut Vec::new())?;
            let after = tmp_file.metadata()?;
            if !same_readonly_hardlink(&before, &after) {
                return Err(io::Error::new(io::ErrorKind::InvalidData, "store blob changed during verification"));
            }
            drop(tmp_file);
            let Ok(current) = fs::symlink_metadata(file) else {
                return Ok(false);
            };
            if !same_file_version(&md, &current) || current.nlink() != md.nlink() {
                return Ok(false);
            }
            match fs::rename(&tmp, file) {
                Ok(()) => Ok(true),
                Err(_) => Ok(false),
            }
        })();
        if !matches!(result, Ok(true)) {
            let _ = fs::remove_file(&tmp);
        }
        result
    }

    #[cfg(any(target_os = "macos", target_os = "linux"))]
    fn reclone_output(&self, file: &Path, blob: &Path, sha: &str, src: &fs::Metadata) -> io::Result<()> {
        use std::os::unix::fs::MetadataExt;

        if link_mode() == LinkMode::Copy {
            return Err(io::ErrorKind::Unsupported.into());
        }
        let md = fs::symlink_metadata(file)?;
        if !md.is_file() || md.len() != src.len() || !may_clone_between(src.dev(), md.dev())
            || md.nlink() != 1 || md.uid() != src.uid() || md.gid() != src.gid()
            || !no_file_flags(&md) || !no_file_flags(src)
            || !can_replace_clone(file) || !can_replace_clone(blob)
        {
            return Err(io::Error::other("file cannot be safely replaced with a clone"));
        }
        // The clone is renamed over `file`, and no rename leaves a btrfs
        // subvolume: from the store's to another, start beside `file`.
        let tmp = if md.dev() == src.dev() {
            let tmp = self.tmp_path();
            self.with_store_parent(&tmp, || self.clone_into(blob, &tmp, file))?;
            tmp
        } else {
            let tmp = temp_sibling(file);
            self.clone_into(blob, &tmp, file)?;
            tmp
        };
        let result = (|| {
            // A damaged store entry must never replace a successful compiler
            // output. Verify the temporary clone before publishing it.
            let clone = read_verified(&tmp, sha, Some(md.len()), &mut Vec::new())?;
            let cloned = clone.metadata()?;
            if cloned.uid() != md.uid() || cloned.gid() != md.gid()
                || !no_file_flags(&cloned) || !can_replace_clone(&tmp)
            {
                return Err(io::Error::other("clone metadata differs"));
            }
            clone.set_permissions(md.permissions())?;
            clone.set_times(fs::FileTimes::new().set_accessed(md.accessed()?).set_modified(md.modified()?))?;
            let current = fs::symlink_metadata(file)?;
            if (current.ino(), current.ctime(), current.ctime_nsec(), current.nlink()) !=
                (md.ino(), md.ctime(), md.ctime_nsec(), md.nlink())
            {
                return Err(io::Error::other("compiler output changed"));
            }
            fs::rename(&tmp, file)
        })();
        if result.is_err() {
            let _ = fs::remove_file(&tmp);
        }
        result
    }

    pub fn ingest_bytes(&self, data: &[u8]) -> io::Result<String> {
        let sha = hash::hex_of(data);
        self.ingest_bytes_at(&sha, data)?;
        Ok(sha)
    }

    /// Creates a private temporary file in `v2/tmp/` for streaming a remote L2
    /// blob directly to disk before publishing it via [`Store::publish_staged_blob`].
    pub fn create_staged_blob(&self) -> io::Result<(PathBuf, fs::File)> {
        let tmp = self.tmp_path();
        let file = self.with_store_parent(&tmp, || create_private_file(&tmp))?;
        Ok((tmp, file))
    }

    /// Atomically publishes an already BLAKE3-verified staged file from
    /// `v2/tmp/` into `v2/blobs/<aa>/<sha>`. Removes `staged_path` on error.
    pub fn publish_staged_blob(&self, sha: &str, staged_path: &Path) -> io::Result<()> {
        if !valid_blob_id(sha) {
            let _ = fs::remove_file(staged_path);
            return Err(io::Error::new(io::ErrorKind::InvalidInput, "bad blob name"));
        }
        let blob = self.blob_path(sha);
        if let Err(e) = self.check_parent(&blob) {
            let _ = fs::remove_file(staged_path);
            return Err(e);
        }
        let result = self.with_store_parent(&blob, || fs::rename(staged_path, &blob));
        if result.is_err() {
            let _ = fs::remove_file(staged_path);
        } else {
            let _ = fs::remove_file(self.compressed_blob_path(sha));
        }
        result
    }

    fn ingest_bytes_at(&self, sha: &str, data: &[u8]) -> io::Result<()> {
        let blob = self.blob_path(sha);
        self.check_parent(&blob)?;
        let present = fs::symlink_metadata(&blob).is_ok_and(|md| md.is_file() && md.len() == data.len() as u64)
            && open_regular(&blob).and_then(|mut f| {
                let mut existing = Vec::with_capacity(data.len());
                f.read_to_end(&mut existing).map(|_| existing)
            }).is_ok_and(|existing| existing == data);
        if !present {
            self.write_file(&blob, data)?;
            let _ = fs::remove_file(self.compressed_blob_path(sha));
        }
        Ok(())
    }

    /// Fast check whether blob `sha` is already present in local L1 (raw or
    /// cold zstd-compressed regular file, matching `expected_size` if given,
    /// and verified if `verify_reads`).
    pub fn has_blob(&self, sha: &str, expected_size: Option<u64>) -> bool {
        if !valid_blob_id(sha) {
            return false;
        }
        let blob = self.blob_path(sha);
        if self.check_parent(&blob).is_err() {
            return false;
        }
        let zst = self.compressed_blob_path(sha);
        let verify = self.verify_reads || self.saw_invalid_data.load(Ordering::Relaxed);
        let check_raw = || -> io::Result<()> {
            let md = fs::symlink_metadata(&blob)?;
            if !md.is_file() || expected_size.is_some_and(|sz| md.len() != sz) {
                return Err(io::Error::new(io::ErrorKind::InvalidData, "blob metadata mismatch"));
            }
            if verify {
                verified_bytes(&blob, sha)?;
            }
            Ok(())
        };
        let check_zst = || -> io::Result<()> {
            let md = fs::symlink_metadata(&zst)?;
            if !md.is_file() || md.len() == 0 {
                return Err(io::Error::new(io::ErrorKind::InvalidData, "compressed blob metadata mismatch"));
            }
            if verify {
                verify_compressed_blob(&zst, sha, expected_size, &mut Vec::new())?;
            }
            Ok(())
        };
        retry_raw_or_compressed(check_raw, check_zst, cfg!(windows)).is_ok()
    }

    /// Returns the uncompressed byte length of blob `sha` in local L1 if it
    /// exists as a raw or compressed regular file.
    pub fn blob_size(&self, sha: &str) -> Option<u64> {
        if !valid_blob_id(sha) {
            return None;
        }
        let blob = self.blob_path(sha);
        if self.check_parent(&blob).is_err() {
            return None;
        }
        let zst = self.compressed_blob_path(sha);
        retry_raw_or_compressed(
            || {
                let md = fs::symlink_metadata(&blob)?;
                if md.is_file() {
                    Ok(md.len())
                } else {
                    Err(io::Error::new(io::ErrorKind::InvalidData, "not a regular store file"))
                }
            },
            || compressed_blob_size(&zst, sha),
            cfg!(windows),
        )
        .ok()
    }

    pub fn ingest_replay(&self, bytes: &[u8]) -> io::Result<String> {
        if bytes.len() <= MAX_INLINE {
            let packed = lz4_flex::block::compress_prepend_size(bytes);
            if packed.len() <= MAX_INLINE_HEX / 2 {
                return Ok(format!("lz4:{}:{}", hash::hex_of(bytes), hash::hex(&packed)));
            }
        }
        self.ingest_bytes(bytes)
    }

    pub fn read_replay(&self, reference: &str) -> io::Result<Vec<u8>> {
        let Some((sha, hex)) = inline_parts(reference) else {
            return self.read_blob(reference);
        };
        decode_inline(sha, hex)
    }

    pub fn read_blob(&self, sha: &str) -> io::Result<Vec<u8>> {
        if !valid_blob_id(sha) {
            return Err(io::Error::other("bad blob name"));
        }
        let blob = self.blob_path(sha);
        self.check_parent(&blob)?;
        let zst = self.compressed_blob_path(sha);
        let err = match retry_raw_or_compressed(
            || verified_bytes(&blob, sha),
            || read_verified_compressed_bytes(&zst, sha, None),
            cfg!(windows),
        ) {
            Ok(data) => return Ok(data),
            Err(e) => e,
        };
        if err.kind() != io::ErrorKind::NotFound {
            self.on_read_failure(sha, &err);
        }
        Err(err)
    }

    /// If blob `sha` is stored locally only as a compressed `.zst` file (no raw
    /// blob present), reads the raw `.zst` frame (capped at `max_compressed`),
    /// verifies its zstd framing, `max_decompressed` cap, window log, and
    /// decompressed BLAKE3 digest against `sha`, and returns the compressed
    /// bytes so callers such as S3 upload can transmit them without
    /// re-compressing.
    pub fn read_verified_compressed_blob(
        &self,
        sha: &str,
        max_decompressed: usize,
        max_compressed: u64,
    ) -> io::Result<Option<Vec<u8>>> {
        if !valid_blob_id(sha) {
            return Err(io::Error::other("bad blob name"));
        }
        let raw = self.blob_path(sha);
        self.check_parent(&raw)?;
        let raw_present = if cfg!(windows) {
            raw_blob_live(&raw, None)
        } else {
            fs::symlink_metadata(&raw).is_ok()
        };
        if raw_present {
            return Ok(None);
        }
        let zst = self.compressed_blob_path(sha);
        let file = match open_regular(&zst) {
            Ok(f) => f,
            Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(None),
            Err(e) if is_missing_or_win_delete_pending(&e) && raw_blob_live(&raw, None) => {
                return Ok(None);
            }
            Err(e) => {
                self.on_read_failure(sha, &e);
                return Err(e);
            }
        };
        let len = file.metadata()?.len();
        if len == 0 || len > max_compressed {
            let err = io::Error::new(
                io::ErrorKind::InvalidData,
                if len == 0 { "empty compressed blob" } else { "compressed blob exceeds cap" },
            );
            self.on_read_failure(sha, &err);
            return Err(err);
        }
        let mut compressed = Vec::new();
        let cap = usize::try_from(len).map_err(io::Error::other)?;
        compressed.try_reserve_exact(cap).map_err(io::Error::other)?;
        file.take(max_compressed.saturating_add(1)).read_to_end(&mut compressed)?;
        if compressed.len() as u64 > max_compressed {
            let err = io::Error::new(io::ErrorKind::InvalidData, "compressed blob exceeds cap");
            self.on_read_failure(sha, &err);
            return Err(err);
        }
        let mut scratch = Vec::new();
        decompress_and_verify(
            io::Cursor::new(&compressed),
            sha,
            None,
            max_decompressed as u64,
            &mut scratch,
            |_| Ok(()),
        )
        .inspect_err(|e| self.on_read_failure(sha, e))?;
        Ok(Some(compressed))
    }

    /// Transparently promotes a cold `<sha>.zst` blob back to raw `<sha>` on
    /// cache hit so subsequent restores immediately resume zero-copy hardlink
    /// or reflink sharing.
    fn promote_compressed_blob(&self, sha: &str, expected_size: Option<u64>) -> io::Result<PromoteResult> {
        if !valid_blob_id(sha) {
            return Err(io::Error::other("bad blob name"));
        }
        let raw = self.blob_path(sha);
        let zst = self.compressed_blob_path(sha);
        self.check_parent(&zst)?;
        let mut saw_zst = false;
        let mut last_zst_err = None;
        for attempt in 0..BLOB_TRANSITION_ATTEMPTS {
            match fs::symlink_metadata(&zst) {
                Ok(md) if md.is_file() => {
                    saw_zst = true;
                    break;
                }
                Ok(_) => return Err(io::Error::new(io::ErrorKind::InvalidData, "not a regular store file")),
                Err(e) if is_missing_or_win_delete_pending(&e) => {
                    if raw_blob_live(&raw, None) {
                        return Ok(PromoteResult::Promoted);
                    }
                    last_zst_err = Some(e);
                    if attempt + 1 < BLOB_TRANSITION_ATTEMPTS {
                        backoff_blob_retry(last_zst_err.as_ref(), cfg!(windows));
                    }
                }
                Err(e) => return Err(e),
            }
        }
        if !saw_zst {
            if let Some(e) = last_zst_err
                && e.kind() != io::ErrorKind::NotFound
            {
                return Err(e);
            }
            return Ok(PromoteResult::NotFound);
        }
        // Hold shared `gc.lock` while publishing raw and unlinking `.zst` so
        // promotion never collides with an active `Store::gc`. If `gc` holds
        // the exclusive lock, leave `v2/blobs/` untouched and let the caller
        // stream-decompress directly to its staging file without stalling.
        let Some(_lock) = self.write_lock()? else {
            return Ok(PromoteResult::GcBusy);
        };
        if raw_blob_live(&raw, expected_size) {
            let _ = fs::remove_file(&zst);
            return Ok(PromoteResult::Promoted);
        }
        let zst_file = match open_regular(&zst) {
            Ok(f) => f,
            Err(e) if is_missing_or_win_delete_pending(&e) => {
                if raw_blob_live(&raw, None) {
                    return Ok(PromoteResult::Promoted);
                }
                if e.kind() != io::ErrorKind::NotFound {
                    return Err(e);
                }
                return Ok(PromoteResult::NotFound);
            }
            Err(e) => return Err(e),
        };
        if zst_file.metadata()?.len() == 0 {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "empty compressed blob"));
        }
        let tmp = self.tmp_path();
        let tmp_file = self.with_store_parent(&tmp, || create_private_file(&tmp))?;
        let mut scratch = Vec::new();
        let decode_res = (|| -> io::Result<()> {
            let mut writer = io::BufWriter::new(tmp_file);
            decompress_and_verify(
                zst_file,
                sha,
                expected_size,
                MAX_LOCAL_BLOB_DECOMPRESSED,
                &mut scratch,
                |chunk| writer.write_all(chunk),
            )?;
            writer.flush()
        })();
        if let Err(e) = decode_res {
            let _ = fs::remove_file(&tmp);
            return Err(e);
        }
        // Publish via `hard_link` first so two concurrent promoters keep the
        // first published inode (allowing both worktrees to share a hardlink).
        let publish_res = match self.with_store_parent(&raw, || fs::hard_link(&tmp, &raw)) {
            Ok(()) => Ok(()),
            Err(e) if e.kind() == io::ErrorKind::AlreadyExists => {
                if raw_blob_live(&raw, expected_size) {
                    Ok(())
                } else {
                    self.with_store_parent(&raw, || fs::rename(&tmp, &raw))
                }
            }
            Err(_) => self.with_store_parent(&raw, || fs::rename(&tmp, &raw)),
        };
        let _ = fs::remove_file(&tmp);
        if let Err(e) = &publish_res
            && cfg!(windows)
            && e.kind() == io::ErrorKind::PermissionDenied
        {
            // On Windows NTFS, `raw` can still be in `STATUS_DELETE_PENDING`
            // while another reader holds an open handle on the just-compressed
            // raw file, causing `hard_link`/`rename` onto `raw` to fail with
            // `ERROR_ACCESS_DENIED`. Leave `<sha>.zst` intact and let the
            // caller stream directly from `<sha>.zst`.
            return Ok(PromoteResult::GcBusy);
        }
        publish_res?;
        let _ = fs::remove_file(&zst);
        Ok(PromoteResult::Promoted)
    }

    /// Prepare a fresh, verified file beside its destination. The caller
    /// can validate all the outputs of a unit before publishing any of them.
    #[cfg(test)]
    pub fn stage_output(&self, output: &Output, dest: PathBuf, bytes: &mut Vec<u8>) -> io::Result<StagedOutput> {
        self.stage_output_with_policy(output, dest, bytes, RestorePolicy::AllowSharedHardlink, None)
    }

    /// Like [`Store::stage_output`], with an explicit [`RestorePolicy`] and an
    /// optional minimum `mtime` required for Cargo freshness when hardlinking
    /// an already-shared blob (`nlink > 1`).
    pub fn stage_output_with_policy(
        &self,
        output: &Output,
        dest: PathBuf,
        bytes: &mut Vec<u8>,
        policy: RestorePolicy,
        min_mtime: Option<SystemTime>,
    ) -> io::Result<StagedOutput> {
        if !valid_blob_id(&output.sha) {
            return Err(io::Error::other("bad blob name"));
        }
        self.stage_verified_with_policy(output, dest, bytes, policy, min_mtime)
            .inspect_err(|e| self.on_read_failure(&output.sha, e))
    }

    /// Restores a cached portable incremental session into
    /// `<incremental_dir>/<crate_dir>/<session_dir>/`, verifying every file or
    /// pack via BLAKE3 before publishing atomically (`0644`, never hardlinked).
    ///
    /// Returns `Ok(false)` without modifying anything if `<crate_dir>` already
    /// contains a finalized session directory (never clobbers an active local
    /// incremental session).
    pub fn restore_incremental_session(
        &self,
        session: &IncrementalSession,
        incremental_dir: &Path,
    ) -> io::Result<bool> {
        if !session.is_valid() {
            return Err(io::Error::new(io::ErrorKind::InvalidInput, "invalid incremental session"));
        }
        let crate_path = incremental_dir.join(&session.crate_dir);
        if has_finalized_incremental_session(&crate_path) {
            return Ok(false);
        }
        fs::create_dir_all(&crate_path)?;
        if has_finalized_incremental_session(&crate_path) {
            return Ok(false);
        }
        cleanup_stale_temp_dirs(&crate_path, ".forge-incr-tmp-", Duration::from_secs(3600));

        struct StagingDir {
            path: PathBuf,
            published: bool,
        }
        impl Drop for StagingDir {
            fn drop(&mut self) {
                if !self.published {
                    let _ = fs::remove_dir_all(&self.path);
                }
            }
        }

        let staging_path = loop {
            let n = TMP_COUNTER.fetch_add(1, Ordering::Relaxed);
            let candidate = crate_path.join(format!(".forge-incr-tmp-{}-{n}", std::process::id()));
            match fs::create_dir(&candidate) {
                Ok(()) => break candidate,
                Err(e) if e.kind() == io::ErrorKind::AlreadyExists => continue,
                Err(e) => return Err(e),
            }
        };
        let mut staging = StagingDir { path: staging_path, published: false };

        match &session.payload {
            IncrementalPayload::V1(files) => {
                let restore_one = |f: &IncrementalFile, scratch: &mut Vec<u8>| -> io::Result<()> {
                    if !valid_incr_rel_path(&f.name) {
                        return Err(io::Error::new(io::ErrorKind::InvalidInput, "invalid incremental file name"));
                    }
                    let out = Output { rel: f.name.clone(), sha: f.sha.clone(), size: f.size, exec: false };
                    let dest = staging.path.join(&f.name);
                    let staged = self.stage_output_with_policy(&out, dest, scratch, RestorePolicy::NoHardlink, None)?;
                    staged.publish_with_metadata()?;
                    Ok(())
                };

                let total_bytes = files.iter().fold(0u64, |acc, f| acc.saturating_add(f.size));
                if files.len() >= 4 && total_bytes >= 256 * 1024 {
                    let next = std::sync::atomic::AtomicUsize::new(0);
                    let err: std::sync::Mutex<Option<io::Error>> = std::sync::Mutex::new(None);
                    let workers = files.len().min(4);
                    std::thread::scope(|s| {
                        for _ in 0..workers {
                            s.spawn(|| {
                                let mut scratch = Vec::new();
                                loop {
                                    if err.lock().unwrap_or_else(std::sync::PoisonError::into_inner).is_some() {
                                        break;
                                    }
                                    let k = next.fetch_add(1, Ordering::Relaxed);
                                    let Some(f) = files.get(k) else { break };
                                    if let Err(e) = restore_one(f, &mut scratch) {
                                        let mut slot = err.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
                                        if slot.is_none() {
                                            *slot = Some(e);
                                        }
                                        break;
                                    }
                                }
                            });
                        }
                    });
                    if let Some(e) = err.into_inner().unwrap_or_else(std::sync::PoisonError::into_inner) {
                        return Err(e);
                    }
                } else {
                    let mut scratch = Vec::new();
                    for f in files {
                        restore_one(f, &mut scratch)?;
                    }
                }
            }
            IncrementalPayload::V3(pack, ids) => {
                let Some(_incr_lock) = self.try_incr_lock_shared_bounded(Duration::from_secs(2))? else {
                    return Ok(false);
                };
                chunks::decode(self, pack, ids, PackSink::ExtractTo(&staging.path))?;
            }
            IncrementalPayload::V2(pack) => {
                // Hold shared `v2/incr.lock` across open + streaming decode so
                // concurrent `gc_incremental` cannot unlink the pack on Windows
                // (STATUS_DELETE_PENDING) or race a rebuild.
                let Some(_incr_lock) = self.try_incr_lock_shared_bounded(Duration::from_secs(2))? else {
                    return Ok(false);
                };
                let pack_path = self.incr_pack_path(&pack.sha);
                self.check_parent(&pack_path)?;
                let file = open_regular(&pack_path)?;
                if file.metadata()?.len() != pack.compressed_bytes {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        "incremental pack compressed size mismatch",
                    ));
                }
                decode_incremental_pack_stream(
                    file,
                    &pack.sha,
                    Some(pack.raw_bytes),
                    Some(pack.file_count),
                    PackSink::ExtractTo(&staging.path),
                )?;
            }
        }

        // Re-check right before publishing so a concurrent build's session wins.
        if has_finalized_incremental_session(&crate_path) {
            return Ok(false);
        }
        // Create rustc's sibling lockfile (`s-<ts>-<id>.lock`) before publishing
        // the session directory so rustc can open and lock it without ENOENT.
        if let Some(lock_name) = incremental_session_lock_name(&session.session_dir) {
            let lock_path = crate_path.join(lock_name);
            let mut opts = fs::File::options();
            opts.write(true).create_new(true);
            #[cfg(unix)]
            std::os::unix::fs::OpenOptionsExt::mode(&mut opts, 0o644);
            match opts.open(&lock_path) {
                Ok(_) => {}
                Err(e) if e.kind() == io::ErrorKind::AlreadyExists => {}
                Err(e) => return Err(e),
            }
        }
        let final_dir = crate_path.join(&session.session_dir);
        #[cfg(any(target_os = "linux", target_os = "macos"))]
        crate::cache_disk::record_install(&staging.path, &final_dir);
        match retry_denied(|| cfg!(windows) && !final_dir.exists(), || fs::rename(&staging.path, &final_dir)) {
            Ok(()) => {
                staging.published = true;
                Ok(true)
            }
            Err(e) if e.kind() == io::ErrorKind::AlreadyExists || final_dir.exists() => Ok(false),
            Err(e) => Err(e),
        }
    }

    /// Streams blob `sha` into `to` (copying raw `<sha>` or decompressing
    /// `<sha>.zst`) while verifying exact `expected_size` and BLAKE3 digest.
    /// Retries across concurrent raw <-> `.zst` transitions so compression or
    /// promotion unlinking one representation right after publishing the other
    /// never surfaces a spurious `NotFound`.
    fn stream_blob_to_file(
        &self,
        blob: &Path,
        sha: &str,
        expected_size: u64,
        to: &mut fs::File,
        bytes: &mut Vec<u8>,
    ) -> io::Result<()> {
        let zst = self.compressed_blob_path(sha);
        enum OpenedBlob {
            Raw(fs::File),
            Compressed(fs::File),
        }
        match retry_raw_or_compressed(
            || open_regular(blob).map(OpenedBlob::Raw),
            || open_regular(&zst).map(OpenedBlob::Compressed),
            cfg!(windows),
        )? {
            OpenedBlob::Raw(mut from) => {
                if from.metadata()?.len() != expected_size {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        "store file truncated or incorrect size",
                    ));
                }
                copy_and_verify(&mut from, to, sha, expected_size, bytes)
            }
            OpenedBlob::Compressed(zst_file) => {
                if zst_file.metadata()?.len() == 0 {
                    return Err(io::Error::new(io::ErrorKind::InvalidData, "empty compressed blob"));
                }
                let mut writer = io::BufWriter::new(&mut *to);
                decompress_and_verify(
                    zst_file,
                    sha,
                    Some(expected_size),
                    MAX_LOCAL_BLOB_DECOMPRESSED,
                    bytes,
                    |chunk| writer.write_all(chunk),
                )?;
                writer.flush()
            }
        }
    }

    #[cfg(unix)]
    #[allow(clippy::too_many_arguments)]
    fn try_stage_hardlink(
        &self,
        blob: &Path,
        output: &Output,
        dest: &Path,
        target_dev: u64,
        desired_mode: u32,
        allow_shared_blob: bool,
        enforce_min_mtime: bool,
        min_mtime: Option<SystemTime>,
        bytes: &mut Vec<u8>,
    ) -> io::Result<Option<StagedOutput>> {
        let blob_file = match open_regular(blob) {
            Ok(file) => file,
            Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(None),
            Err(e) => return Err(e),
        };
        // Serialize the exclusive-blob (`nlink == 1`) mtime/mode transition
        // and `hard_link` against concurrent restores of the same blob so
        // `touch_file_now` never mutates `mtime` on an already-shared inode,
        // `ExclusiveHardlinkOnly` never shares a concurrently claimed blob,
        // and no caller links a still-writable blob before `0444`/`0555` is set.
        // Bounded wait ensures a stalled peer or NFS/illumos `EBADF` safely
        // falls back to copy instead of hanging.
        let Some(blob_file) = try_lock_blob_bounded(blob_file, Duration::from_secs(2)) else {
            return Ok(None);
        };
        let md = blob_file.metadata()?;
        if !md.is_file() || md.len() != output.size {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "store file truncated or incorrect size"));
        }
        if md.dev() != target_dev || md.nlink() == 0 {
            return Ok(None);
        }
        let Ok(path_md) = fs::symlink_metadata(blob) else {
            return Ok(None);
        };
        if path_md.dev() != md.dev() || path_md.ino() != md.ino() {
            return Ok(None);
        }
        let cur_mode = md.permissions().mode() & 0o7777;
        if md.nlink() > 1 {
            // Only reuse an already-shared inode (`nlink > 1`) when allowed by
            // policy and the inode already carries the exact read-only mode
            // (`0444` or `0555`). Never mutate permissions or `mtime` on a
            // shared inode.
            if !allow_shared_blob || cur_mode != desired_mode {
                return Ok(None);
            }
            // For units without a `.rmeta` sidecar (build scripts and
            // proc-macros), Cargo compares `--extern` dependency mtimes against
            // this output's `mtime`: only reuse the shared blob when its
            // `mtime` is at least as new as every dependency.
            if enforce_min_mtime
                && min_mtime.is_some_and(|min| md.modified().ok().is_none_or(|bm| bm < min))
            {
                return Ok(None);
            }
        } else {
            // Exclusive blob (`nlink == 1`): nobody else shares this inode yet.
            // Refresh `mtime` and enforce read-only `0444`/`0555` mode BEFORE
            // `hard_link` so Cargo sees a fresh output and no non-root consumer
            // can truncate-in-place.
            if (cur_mode & 0o7000) != 0 || touch_file_now(&blob_file).is_err() {
                return Ok(None);
            }
            if cur_mode != desired_mode
                && blob_file.set_permissions(fs::Permissions::from_mode(desired_mode)).is_err()
            {
                return Ok(None);
            }
        }
        let tmp = loop {
            let tmp = temp_sibling(dest);
            if tmp == dest { continue; }
            match with_parent(&tmp, || fs::hard_link(blob, &tmp)) {
                Ok(()) => break tmp,
                Err(e) if e.kind() == io::ErrorKind::AlreadyExists => continue,
                Err(_) => return Ok(None),
            }
        };
        drop(blob_file);
        let mut staged = StagedOutput {
            tmp,
            dest: dest.to_path_buf(),
            method: Method::Hardlink,
            published: false,
            verified_metadata: None,
            #[cfg(target_os = "linux")]
            lease: None,
        };
        let mut file = open_regular(&staged.tmp)?;
        let before = file.metadata()?;
        let linked_mode = before.permissions().mode() & 0o7777;
        // Guard against a concurrent blob swap or mode race.
        if before.dev() != md.dev()
            || before.ino() != md.ino()
            || linked_mode != desired_mode
        {
            return Ok(None);
        }
        #[cfg(target_os = "linux")]
        {
            staged.lease = ReadLease::take(&file);
        }
        verify_file_stream(&mut file, &output.sha, output.size, bytes)?;
        let after = file.metadata()?;
        if before.len() != output.size || !same_readonly_hardlink(&before, &after) {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "staged output changed during verification"));
        }
        staged.verified_metadata = Some(before);
        Ok(Some(staged))
    }

    #[cfg(unix)]
    fn stage_verified_with_policy(
        &self,
        output: &Output,
        dest: PathBuf,
        bytes: &mut Vec<u8>,
        policy: RestorePolicy,
        min_mtime: Option<SystemTime>,
    ) -> io::Result<StagedOutput> {
        let blob = self.blob_path(&output.sha);
        self.check_parent(&blob)?;
        let blob_md = match store_file_metadata(&blob, Some(output.size)) {
            Ok(md) => Some(md),
            Err(e) if e.kind() == io::ErrorKind::NotFound => {
                match self.promote_compressed_blob(&output.sha, Some(output.size)) {
                    Ok(PromoteResult::Promoted) => match store_file_metadata(&blob, Some(output.size)) {
                        Ok(md) => Some(md),
                        Err(e) if e.kind() == io::ErrorKind::NotFound => None,
                        Err(e) => return Err(e),
                    },
                    Ok(PromoteResult::GcBusy) => None,
                    Err(promote_err) if promotion_failure_can_stream(&promote_err) => None,
                    Ok(PromoteResult::NotFound) => return Err(e),
                    Err(promote_err) => return Err(promote_err),
                }
            }
            Err(e) => return Err(e),
        };
        if let Some(blob_md) = blob_md {
            let blob_dev = blob_md.dev();
            let mode = link_mode();

            let parent = dest.parent().filter(|p| !p.as_os_str().is_empty()).unwrap_or_else(|| Path::new("."));
            let target_dev = match fs::metadata(parent) {
                Ok(md) => md.dev(),
                Err(e) if e.kind() == io::ErrorKind::NotFound => {
                    fs::create_dir_all(parent)?;
                    fs::metadata(parent)?.dev()
                }
                Err(e) => return Err(e),
            };
            let same_fs = blob_dev == target_dev;
            let try_reflink = mode == LinkMode::Auto && may_clone_between(blob_dev, target_dev);
            if !same_fs && !try_reflink && mode != LinkMode::Copy {
                self.note_cross_device();
            }

            // 1. In `auto` mode, try copy-on-write reflink first (cached per
            //    `(store_dev, target_dev)` so non-reflink mounts such as ext4, and
            //    on Linux different filesystems, skip failing `FICLONE` ioctls
            //    after the first one).
            if try_reflink {
                let cloned_tmp = loop {
                    let tmp = temp_sibling(&dest);
                    if tmp == dest { continue; }
                    match with_parent(&tmp, || self.clone_into(&blob, &tmp, &dest)) {
                        Ok(()) => break Some(tmp),
                        Err(e) if e.kind() == io::ErrorKind::AlreadyExists => continue,
                        Err(e) if is_exdev(&e) => {
                            self.note_cross_device();
                            break None;
                        }
                        Err(_) => break None,
                    }
                };
                if let Some(tmp) = cloned_tmp {
                    let mut staged = StagedOutput {
                        tmp,
                        dest,
                        method: Method::Clone,
                        published: false,
                        verified_metadata: None,
                        #[cfg(target_os = "linux")]
                        lease: None,
                    };
                    store_file_metadata(&staged.tmp, Some(output.size))?;
                    let mut file = open_regular(&staged.tmp)?;
                    file.set_permissions(fs::Permissions::from_mode(if output.exec { 0o755 } else { 0o644 }))?;
                    touch_file_now(&file)?;
                    // Snapshot the descriptor before reading so its stamp cannot
                    // pick up timestamps from a later write to the verified bytes.
                    #[cfg(target_os = "linux")]
                    {
                        staged.lease = ReadLease::take(&file);
                    }
                    let before = file.metadata().ok();
                    verify_file_stream(&mut file, &output.sha, output.size, bytes)?;
                    if let (Some(before), Ok(after)) = (before, file.metadata()) {
                        if before.len() != output.size || !same_file_version(&before, &after) {
                            return Err(io::Error::new(io::ErrorKind::InvalidData, "staged output changed during verification"));
                        }
                        staged.verified_metadata = Some(before);
                    }
                    return Ok(staged);
                }
            }

            // 2. Safe read-only (`0444` or opt-in `0555`) hardlink on the same
            //    filesystem (non-reflink `auto` fallback when non-root, or explicit
            //    `FORGE_STORE_LINK_MODE=hardlink`).
            //    Strict allowlist:
            //    - `0444` (`auto` and `hardlink`): non-empty, non-executable
            //      `.rlib` and IR sidecar files
            //    - `0555` (`hardlink` ONLY): non-empty, executable build-script
            //      binaries and proc-macro shared libraries (`.so`/`.dylib`)
            //    In `auto` mode, skip hardlinking as root (`euid == 0`) because root
            //    bypasses read-only permissions and could truncate shared blobs.
            let hardlink_spec = match policy {
                RestorePolicy::NoHardlink => None,
                RestorePolicy::AllowSharedHardlink if !output.exec && hardlink_eligible_path(&dest) => {
                    Some((0o444u32, true, false))
                }
                RestorePolicy::ExclusiveHardlinkOnly if !output.exec && hardlink_eligible_path(&dest) => {
                    Some((0o444u32, false, false))
                }
                RestorePolicy::AllowSharedExecHardlink
                    if mode == LinkMode::Hardlink && output.exec && hardlink_exec_eligible_path(&dest) =>
                {
                    Some((0o555u32, true, true))
                }
                _ => None,
            };
            let allow_hardlink = match mode {
                LinkMode::Hardlink => true,
                LinkMode::Auto => !running_as_root(),
                LinkMode::Copy => false,
            };
            if allow_hardlink
                && same_fs
                && output.size > 0
                && let Some((desired_mode, allow_shared_blob, enforce_min_mtime)) = hardlink_spec
                && let Some(staged) = self.try_stage_hardlink(
                    &blob,
                    output,
                    &dest,
                    target_dev,
                    desired_mode,
                    allow_shared_blob,
                    enforce_min_mtime,
                    min_mtime,
                    bytes,
                )?
            {
                return Ok(staged);
            }
        }

        // 3. Single-pass stream copy (or direct zstd decompress when `gc` holds
        //    the exclusive lock or promotion could not write the store) +
        //    BLAKE3 verify fallback.
        let copy_mode = if output.exec { 0o755 } else { 0o644 };
        let (tmp, mut to) = loop {
            let tmp = temp_sibling(&dest);
            if tmp == dest { continue; }
            match with_parent(&tmp, || {
                let mut opts = fs::File::options();
                opts.write(true).create_new(true);
                std::os::unix::fs::OpenOptionsExt::mode(&mut opts, copy_mode);
                opts.open(&tmp)
            }) {
                Ok(file) => break (tmp, file),
                Err(e) if e.kind() == io::ErrorKind::AlreadyExists => continue,
                Err(e) => return Err(e),
            }
        };
        let mut staged = StagedOutput {
            tmp,
            dest,
            method: Method::Copy,
            published: false,
            verified_metadata: None,
            #[cfg(target_os = "linux")]
            lease: None,
        };
        self.stream_blob_to_file(&blob, &output.sha, output.size, &mut to, bytes)?;
        to.set_permissions(fs::Permissions::from_mode(copy_mode))?;
        touch_file_now(&to)?;
        let md = to.metadata()?;
        if md.len() != output.size {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "staged output changed during verification"));
        }
        staged.verified_metadata = Some(md);
        Ok(staged)
    }

    #[cfg(not(unix))]
    fn stage_verified_with_policy(
        &self,
        output: &Output,
        dest: PathBuf,
        bytes: &mut Vec<u8>,
        _policy: RestorePolicy,
        _min_mtime: Option<SystemTime>,
    ) -> io::Result<StagedOutput> {
        let blob = self.blob_path(&output.sha);
        self.check_parent(&blob)?;
        let have_raw = match store_file_metadata(&blob, Some(output.size)) {
            Ok(_) => true,
            Err(e) if is_missing_or_win_delete_pending(&e) => {
                match self.promote_compressed_blob(&output.sha, Some(output.size)) {
                    Ok(PromoteResult::Promoted) => match store_file_metadata(&blob, Some(output.size)) {
                        Ok(_) => true,
                        Err(e) if is_missing_or_win_delete_pending(&e) => false,
                        Err(e) => return Err(e),
                    },
                    Ok(PromoteResult::GcBusy) => false,
                    Err(promote_err) if promotion_failure_can_stream(&promote_err) => false,
                    Ok(PromoteResult::NotFound) => return Err(e),
                    Err(promote_err) => return Err(promote_err),
                }
            }
            Err(e) => return Err(e),
        };
        let (tmp, new_file) = loop {
            let tmp = temp_sibling(&dest);
            if tmp == dest { continue; }
            if have_raw {
                match with_parent(&tmp, || self.clone_into(&blob, &tmp, &dest)) {
                    Ok(()) => break (tmp, None),
                    Err(e) if e.kind() == io::ErrorKind::AlreadyExists => continue,
                    Err(e) if is_exdev(&e) => self.note_cross_device(),
                    Err(_) => {}
                }
            }
            match with_parent(&tmp, || fs::File::create_new(&tmp)) {
                Ok(file) => break (tmp, Some(file)),
                Err(e) if e.kind() == io::ErrorKind::AlreadyExists => continue,
                Err(e) => return Err(e),
            }
        };
        let method = if new_file.is_some() { Method::Copy } else { Method::Clone };
        #[cfg_attr(not(windows), allow(unused_mut))]
        let mut staged = StagedOutput {
            tmp,
            dest,
            method,
            published: false,
            #[cfg(windows)]
            verified_identity: None,
        };
        if let Some(mut to) = new_file {
            // Stream-copy (or direct zstd decompress when `gc` holds the
            // exclusive lock or promotion could not write the store) and
            // verify BLAKE3 in a single pass directly into
            // the newly created temporary file (including `.exe` and `.dll` on
            // Windows) so non-cloned restores avoid a double read and never
            // publish unverified bytes.
            self.stream_blob_to_file(&blob, &output.sha, output.size, &mut to, bytes)?;
            #[cfg(windows)]
            {
                touch_file_now(&to)?;
                drop(to);
                staged.verified_identity = FileIdentity::from_path(&staged.tmp).filter(|id| id.len == output.size);
            }
        } else {
            let mut file = open_regular(&staged.tmp)?;
            if file.metadata()?.len() != output.size {
                return Err(io::Error::new(io::ErrorKind::InvalidData, "store file truncated or incorrect size"));
            }
            #[cfg(windows)]
            let before_id = FileIdentity::from_file(&file);
            verify_file_stream(&mut file, &output.sha, output.size, bytes)?;
            drop(file);
            #[cfg(windows)]
            {
                let f = fs::File::options().read(true).write(true).open(&staged.tmp)?;
                if before_id.is_some() && FileIdentity::from_file(&f) != before_id {
                    return Err(io::Error::new(io::ErrorKind::InvalidData, "staged output changed during verification"));
                }
                touch_file_now(&f)?;
                drop(f);
                staged.verified_identity = FileIdentity::from_path(&staged.tmp).filter(|id| id.len == output.size);
            }
        }
        Ok(staged)
    }

    fn unit_dir(&self, k1: &str) -> PathBuf {
        let shard = k1.get(..2).filter(|_| valid_blob_id(k1)).unwrap_or("invalid");
        self.root.join("units").join(shard).join(k1)
    }

    pub fn unit_manifest_path(&self, k1: &str, k2: &str) -> PathBuf {
        self.unit_dir(k1).join(k2)
    }

    /// Read one manifest at a time so a hit stops I/O on older source revisions.
    /// Only regular files with a valid key as their name are manifests.
    pub fn manifests(&self, k1: &str) -> impl Iterator<Item = (PathBuf, Manifest)> {
        let dir = valid_blob_id(k1).then(|| self.unit_dir(k1)).filter(|dir| self.check_dirs(dir).is_ok());
        dir.and_then(|dir| fs::read_dir(dir).ok()).into_iter().flatten().filter_map(|entry| {
            let entry = entry.ok()?;
            if !entry.file_name().to_str().is_some_and(valid_blob_id) || !entry.file_type().ok()?.is_file() {
                return None;
            }
            let path = entry.path();
            let manifest = Manifest::parse(&read_manifest_text(&path).ok()?)?;
            Some((path, manifest))
        })
    }

    /// Where the key records of `package`'s units are.
    fn keys_dir(&self, package: &str) -> PathBuf {
        self.root.join("keys").join(hash::hex_of(package.as_bytes()))
    }

    /// Records what went into the key `k1` of a stored unit of `package`
    /// (see `explain.rs`).
    pub fn write_key_record(&self, package: &str, k1: &str, text: &str) -> io::Result<()> {
        if !valid_blob_id(k1) {
            return Err(io::Error::new(io::ErrorKind::InvalidInput, "bad store key"));
        }
        self.write_file(&self.keys_dir(package).join(k1), text.as_bytes())
    }

    /// Whether the unit of `package` stored under `k1` has a key record: a
    /// regular file, in directories of the store (not through a link).
    pub fn has_key_record(&self, package: &str, k1: &str) -> bool {
        let dir = self.keys_dir(package);
        valid_blob_id(k1) && self.check_dirs(&dir).is_ok() && fs::symlink_metadata(dir.join(k1)).is_ok_and(|md| md.is_file())
    }

    /// The newest key records of `package` (at most `limit`): each unit
    /// key, when it was recorded, and the record.
    pub fn key_records(&self, package: &str, limit: usize) -> Vec<(String, SystemTime, String)> {
        let dir = self.keys_dir(package);
        if self.check_dirs(&dir).is_err() {
            return Vec::new();
        }
        let mut found: Vec<(String, SystemTime)> = read_dir_entries(&dir)
            .into_iter()
            .filter(|e| e.file_type().is_ok_and(|t| t.is_file()))
            .filter_map(|e| Some((e.file_name().into_string().ok().filter(|n| valid_blob_id(n))?, e.metadata().ok()?.modified().ok()?)))
            .collect();
        found.sort_by_key(|(_, time)| std::cmp::Reverse(*time));
        found.truncate(limit);
        found.into_iter().filter_map(|(k1, time)| Some((k1.clone(), time, read_manifest_text(&dir.join(&k1)).ok()?))).collect()
    }

    pub fn write_manifest(&self, k1: &str, k2: &str, m: &Manifest) -> io::Result<()> {
        if !valid_blob_id(k1) || !valid_blob_id(k2) {
            return Err(io::Error::new(io::ErrorKind::InvalidInput, "bad store key"));
        }
        self.write_file(&self.unit_dir(k1).join(k2), m.to_text().as_bytes())
    }

    #[cfg(unix)]
    fn direct_path(&self, key: &str) -> PathBuf {
        let shard = key.get(..2).filter(|_| valid_blob_id(key)).unwrap_or("invalid");
        self.root.join("direct").join(shard).join(key)
    }

    /// Reads a direct-mode manifest if it is a regular file within the store
    /// and does not exceed `max_bytes`.
    #[cfg(unix)]
    pub(crate) fn read_direct(&self, key: &str, max_bytes: usize) -> Option<String> {
        if !valid_blob_id(key) {
            return None;
        }
        let path = self.direct_path(key);
        let dir = path.parent()?;
        self.check_dirs(dir).ok()?;
        let md = fs::symlink_metadata(&path).ok()?;
        if !md.is_file() || md.len() > max_bytes as u64 {
            return None;
        }
        let mut file = open_regular(&path).ok()?;
        let mut buf = Vec::with_capacity(md.len().min(max_bytes as u64) as usize);
        let mut limited = (&mut file).take((max_bytes as u64).saturating_add(1));
        limited.read_to_end(&mut buf).ok()?;
        if buf.len() > max_bytes {
            return None;
        }
        String::from_utf8(buf).ok()
    }

    /// Atomically writes a direct-mode manifest under `v2/direct/<ab>/<key>`.
    #[cfg(unix)]
    pub(crate) fn write_direct(&self, key: &str, text: &str) -> io::Result<()> {
        if !valid_blob_id(key) {
            return Err(io::Error::new(io::ErrorKind::InvalidInput, "bad store key"));
        }
        self.write_file(&self.direct_path(key), text.as_bytes())
    }

    fn incr_dir(&self, k1: &str) -> PathBuf {
        let shard = k1.get(..2).filter(|_| valid_blob_id(k1)).unwrap_or("invalid");
        self.root.join("incr").join(shard).join(k1)
    }

    pub fn incr_path(&self, k1: &str, k2: &str) -> PathBuf {
        self.incr_dir(k1).join(k2)
    }

    /// Compresses and BLAKE3-hashes a finalized workspace incremental session
    /// into `<store>/v2/tmp/` completely OUTSIDE all locks.
    ///
    /// Returns a [`PackRefusal`] (and deletes the temporary file) if any file
    /// leaks a forbidden path (`has_leak`), exceeds size/file-count caps,
    /// changes size concurrently, or compresses larger than `max_pack_bytes`.
    /// A session projected to end far above that is refused before encoding.
    #[allow(clippy::too_many_arguments)]
    pub fn stage_incremental_pack(
        &self,
        k1: &str,
        crate_dir: &str,
        session_dir: &str,
        files: &[(String, PathBuf, u64)],
        max_pack_bytes: u64,
        max_needle_len: usize,
        has_leak: impl Fn(&[u8]) -> bool,
    ) -> io::Result<Result<StagedIncrementalPack, PackRefusal>> {
        let limits = (max_pack_bytes, PackFormat::Auto(k1));
        match self.stage_pack(
            crate_dir,
            session_dir,
            files,
            limits,
            max_needle_len,
            has_leak,
        ) {
            Err(e) if e.kind() == io::ErrorKind::FileTooLarge => Ok(Err(PackRefusal::TooLarge)),
            result => result,
        }
    }

    fn stage_pack(
        &self,
        crate_dir: &str,
        session_dir: &str,
        files: &[(String, PathBuf, u64)],
        (max_pack_bytes, format): (u64, PackFormat<'_>),
        max_needle_len: usize,
        has_leak: impl Fn(&[u8]) -> bool,
    ) -> io::Result<Result<StagedIncrementalPack, PackRefusal>> {
        if max_pack_bytes == 0
            || !valid_single_component(crate_dir)
            || !valid_single_component(session_dir)
            || !is_finalized_session_name(session_dir)
            || files.is_empty()
        {
            return Ok(Err(PackRefusal::Unusable));
        }
        if files.len() > MAX_INCR_FILES as usize {
            return Ok(Err(PackRefusal::TooLarge));
        }

        let mut sorted: Vec<(&str, &Path, u64)> = Vec::with_capacity(files.len());
        let mut raw_bytes: u64 = 0;
        let mut stream_bytes: u64 = 8 + 4;
        for (rel, path, size) in files {
            if !valid_incr_rel_path(rel) || rel.len() > u16::MAX as usize {
                return Ok(Err(PackRefusal::Unusable));
            }
            let Some(next_raw) = raw_bytes.checked_add(*size) else {
                return Ok(Err(PackRefusal::TooLarge));
            };
            if next_raw > chunks::RAW_LIMIT {
                return Ok(Err(PackRefusal::TooLarge));
            }
            raw_bytes = next_raw;
            let entry_overhead = 2u64
                .saturating_add(rel.len() as u64)
                .saturating_add(8);
            let Some(next_stream) = stream_bytes
                .checked_add(entry_overhead)
                .and_then(|s| s.checked_add(*size))
            else {
                return Ok(Err(PackRefusal::TooLarge));
            };
            stream_bytes = next_stream;
            sorted.push((rel.as_str(), path.as_path(), *size));
        }
        sorted.sort_unstable_by(|a, b| a.0.cmp(b.0));
        if sorted.windows(2).any(|w| w[0].0 == w[1].0) {
            return Ok(Err(PackRefusal::Unusable));
        }

        let chunked = match format {
            PackFormat::Auto(_) if chunks::far_over_budget(&sorted, raw_bytes, max_pack_bytes) => {
                return Ok(Err(PackRefusal::TooLarge));
            }
            PackFormat::Auto(k1) => chunks::select(self, k1, raw_bytes, &sorted),
            #[cfg(test)]
            PackFormat::Forced(chunked) => chunked,
        };
        if !chunked && raw_bytes > MAX_INCREMENTAL_SESSION_BYTES {
            return Ok(Err(PackRefusal::TooLarge));
        }

        enum Encoder<'a> {
            Solid(
                zstd::stream::write::Encoder<'static, io::BufWriter<fs::File>>,
                TempFileGuard,
            ),
            Chunked(chunks::Encoder<'a>),
        }
        let mut encoder = if chunked {
            Encoder::Chunked(chunks::Encoder::new(self, max_pack_bytes))
        } else {
            let tmp = self.tmp_path();
            let file = self.with_store_parent(&tmp, || create_private_file(&tmp))?;
            let guard = TempFileGuard::new(tmp);
            let mut writer =
                zstd::stream::write::Encoder::new(io::BufWriter::new(file), INCR_ZSTD_LEVEL)?;
            writer.set_pledged_src_size(Some(stream_bytes))?;
            Encoder::Solid(writer, guard)
        };
        let mut hasher = blake3::Hasher::new();
        let mut write_both = |encoder: &mut Encoder<'_>, bytes: &[u8]| -> io::Result<()> {
            hasher.update(bytes);
            match encoder {
                Encoder::Solid(writer, _) => writer.write_all(bytes),
                Encoder::Chunked(writer) => writer.push(bytes),
            }
        };

        write_both(&mut encoder, &INCR_PACK_MAGIC)?;
        write_both(&mut encoder, &(sorted.len() as u32).to_le_bytes())?;

        const CHUNK: usize = 256 * 1024;
        let overlap = max_needle_len.saturating_sub(1);
        let Some(buf_len) = overlap.checked_add(CHUNK).filter(|&n| n <= 2 * CHUNK) else {
            return Ok(Err(PackRefusal::Unusable));
        };
        let mut buf = vec![0u8; buf_len];

        for &(rel, path, expected_size) in &sorted {
            write_both(&mut encoder, &(rel.len() as u16).to_le_bytes())?;
            write_both(&mut encoder, rel.as_bytes())?;
            write_both(&mut encoder, &expected_size.to_le_bytes())?;
            if let Encoder::Chunked(writer) = &mut encoder {
                writer.start_payload(expected_size)?;
            }

            let mut src = match open_regular(path) {
                Ok(f) => f,
                Err(_) => return Ok(Err(PackRefusal::Unusable)),
            };
            // Large files take longer to scan. Refuse an in-place rewrite
            // even when the file's length happens to stay the same.
            let before = FileIdentity::from_file(&src);
            let mut read_total: u64 = 0;
            let mut carry: usize = 0;
            loop {
                let n = src.read(&mut buf[carry..carry + CHUNK])?;
                if n == 0 {
                    break;
                }
                let filled = carry + n;
                if has_leak(&buf[..filled]) {
                    return Ok(Err(PackRefusal::Leak));
                }
                read_total = read_total.saturating_add(n as u64);
                if read_total > expected_size {
                    return Ok(Err(PackRefusal::Unusable));
                }
                write_both(&mut encoder, &buf[carry..filled])?;
                let next_carry = filled.min(overlap);
                buf.copy_within(filled - next_carry..filled, 0);
                carry = next_carry;
            }
            if read_total != expected_size || (before.is_some() && FileIdentity::from_file(&src) != before) {
                return Ok(Err(PackRefusal::Unusable));
            }
        }

        let (data, compressed_bytes) = match encoder {
            Encoder::Solid(encoder, guard) => {
                let mut writer = encoder.finish()?;
                writer.flush()?;
                (StagedData::Solid(guard), writer.get_ref().metadata()?.len())
            }
            Encoder::Chunked(encoder) => {
                let staged = encoder.finish()?;
                let bytes = staged.bytes;
                (StagedData::Chunked(staged), bytes)
            }
        };
        if compressed_bytes == 0 || compressed_bytes > max_pack_bytes {
            return Ok(Err(PackRefusal::TooLarge));
        }

        let sha = hasher.finalize().to_hex().to_string();
        Ok(Ok(StagedIncrementalPack {
            data,
            crate_dir: crate_dir.to_owned(),
            session_dir: session_dir.to_owned(),
            pack: IncrementalPack {
                sha,
                compressed_bytes,
                raw_bytes,
                file_count: sorted.len() as u32,
            },
        }))
    }

    /// Publishes a pre-compressed [`StagedIncrementalPack`] into
    /// `v2/incr-packs/` and then `v2/incr/<ab>/<k1>/<k2>` under a
    /// non-blocking shared `v2/incr.lock`.
    ///
    /// Returns `Ok(false)` without stalling if incremental GC currently holds
    /// exclusive `v2/incr.lock`.
    pub fn write_incremental_pack(
        &self,
        k1: &str,
        k2: &str,
        mut staged: StagedIncrementalPack,
    ) -> io::Result<bool> {
        if !valid_blob_id(k1) || !valid_blob_id(k2) {
            return Err(io::Error::new(io::ErrorKind::InvalidInput, "bad incremental store key"));
        }
        let Some(mut lock) = self.incr_lock(false, false)? else {
            return Ok(false);
        };
        // A successful probe is only a hint. A specific shard can reject
        // links too, or hold a block we may neither read nor replace.
        // Rebuild from the scanned bytes outside incr.lock.
        let payload = match staged.data {
            StagedData::Chunked(data) => match data.publish(self, &mut staged.pack)? {
                Some(ids) => IncrementalPayload::V3(staged.pack, ids),
                None => {
                    drop(lock);
                    let tmp = data.solid(self, &mut staged.pack)?;
                    let Some(reacquired) = self.incr_lock(false, false)? else {
                        return Ok(false);
                    };
                    lock = reacquired;
                    self.publish_solid(tmp, staged.pack)?
                }
            },
            StagedData::Solid(tmp) => self.publish_solid(tmp, staged.pack)?,
        };
        let session = IncrementalSession {
            crate_dir: staged.crate_dir,
            session_dir: staged.session_dir,
            payload,
        };
        self.write_incremental(k1, k2, &session)?;
        drop(lock);
        Ok(true)
    }

    fn publish_solid(
        &self,
        mut tmp: TempFileGuard,
        pack: IncrementalPack,
    ) -> io::Result<IncrementalPayload> {
        let pack_dest = self.incr_pack_path(&pack.sha);
        match self.with_store_parent(&pack_dest, || fs::hard_link(&tmp.path, &pack_dest)) {
            Ok(()) => {}
            Err(e) if e.kind() == io::ErrorKind::AlreadyExists => {
                // Content-addressed dedup: keep an existing non-empty regular
                // pack without touching it (avoids Windows sharing conflicts).
                if !fs::symlink_metadata(&pack_dest).is_ok_and(|md| md.is_file() && md.len() > 0) {
                    self.with_store_parent(&pack_dest, || fs::rename(&tmp.path, &pack_dest))?;
                    tmp.disarm();
                }
            }
            Err(_) => {
                self.with_store_parent(&pack_dest, || fs::rename(&tmp.path, &pack_dest))?;
                tmp.disarm();
            }
        }
        Ok(IncrementalPayload::V2(pack))
    }

    pub fn write_incremental(&self, k1: &str, k2: &str, session: &IncrementalSession) -> io::Result<()> {
        if !valid_blob_id(k1) || !valid_blob_id(k2) || !session.is_valid() {
            return Err(io::Error::new(io::ErrorKind::InvalidInput, "bad incremental store record"));
        }
        self.write_file(&self.incr_dir(k1).join(k2), session.to_text().as_bytes())
    }

    pub fn read_incremental(&self, k1: &str, k2: &str) -> Option<IncrementalSession> {
        if !valid_blob_id(k1) || !valid_blob_id(k2) {
            return None;
        }
        let dir = self.incr_dir(k1);
        self.check_dirs(&dir).ok()?;
        let text = read_incremental_text(&dir.join(k2)).ok()?;
        IncrementalSession::parse(&text)
    }

    /// Lightweight peek used on store hits: verifies a `v2/incr/<ab>/<k1>/<k2>`
    /// record (V1, V2 or V3) exists safely (`O_NOFOLLOW`)
    /// and reads its `crate-dir` name with zero pack or blob I/O.
    pub fn peek_incremental_crate_dir(&self, k1: &str, k2: &str) -> Option<String> {
        if !valid_blob_id(k1) || !valid_blob_id(k2) {
            return None;
        }
        let dir = self.incr_dir(k1);
        self.check_dirs(&dir).ok()?;
        let file = open_regular(&dir.join(k2)).ok()?;
        let mut reader = io::BufReader::new(file.take(4096));
        let mut line1 = String::new();
        reader.read_line(&mut line1).ok()?;
        let header = line1.trim_end_matches(['\r', '\n']);
        if !matches!(
            header,
            INCR_RECORD_HEADER_V1 | INCR_RECORD_HEADER_V2 | INCR_RECORD_HEADER_V3
        ) {
            return None;
        }
        let mut line2 = String::new();
        reader.read_line(&mut line2).ok()?;
        let rest = line2.trim_end_matches(['\r', '\n']).strip_prefix("crate-dir\t")?;
        if rest.contains('\t') {
            return None;
        }
        let crate_dir = unesc(rest);
        valid_single_component(&crate_dir).then_some(crate_dir)
    }

    /// Appends `data` to the file `path` of the store, created private to its
    /// owner if missing, in private directories of the store created as
    /// needed: never through a symbolic link, nor into a FIFO.
    pub(crate) fn append_private(&self, path: &Path, data: &[u8]) -> io::Result<()> {
        self.open_private_file_with(path, Create::IfMissing, true, "a log of the store")?.write_all(data)
    }

    /// Writes `data` to a fresh private temporary file, then renames it over
    /// `dest`: readers see the old file or the whole new one. Missing
    /// directories of the store are created private, and whatever was at
    /// `dest`, a symbolic link included, is replaced, never written through.
    pub(crate) fn write_file(&self, dest: &Path, data: &[u8]) -> io::Result<()> {
        let tmp = self.tmp_path();
        let result = self.with_store_parent(&tmp, || create_private_file(&tmp))
            .and_then(|mut file| file.write_all(data))
            .and_then(|()| self.with_store_parent(dest, || fs::rename(&tmp, dest)));
        if result.is_err() {
            let _ = fs::remove_file(&tmp);
        }
        result
    }

    /// Marks a manifest as just used (`gc` prunes by this time).
    pub fn touch(&self, manifest: &Path) {
        if self.check_parent(manifest).is_err() {
            return;
        }
        let mut options = fs::File::options();
        options.write(true);
        // A FIFO planted here must not hang the open: it fails the check below.
        #[cfg(unix)]
        std::os::unix::fs::OpenOptionsExt::custom_flags(&mut options, libc::O_NOFOLLOW | libc::O_NONBLOCK);
        let _ = options.open(manifest).and_then(|f| {
            if !f.metadata()?.is_file() {
                return Err(io::Error::new(io::ErrorKind::InvalidData, "not a regular store file"));
            }
            f.set_modified(SystemTime::now())
        });
    }

    pub fn log_stat(&self, kind: &str, bytes: u64, ms: u64, method: Method) {
        let line = format!("{kind}\t{bytes}\t{ms}\t{}\n", method.name());
        let mut options = fs::File::options();
        options.create(true).append(true);
        #[cfg(unix)]
        {
            std::os::unix::fs::OpenOptionsExt::mode(&mut options, 0o600);
            std::os::unix::fs::OpenOptionsExt::custom_flags(&mut options, libc::O_NOFOLLOW | libc::O_NONBLOCK);
        }
        if self.check_dirs(&self.root).is_err() {
            return;
        }
        if let Ok(mut f) = options.open(self.root.join("stats.log")) {
            // A FIFO or device planted here must neither hang the open nor
            // absorb the line: the stats log is a regular file or nothing.
            if !f.metadata().is_ok_and(|md| md.is_file()) {
                return;
            }
            let _ = f.write_all(line.as_bytes());
        }
    }

    fn manifest_entries(&self) -> impl Iterator<Item = fs::DirEntry> {
        shard_entries(&self.root.join("units")).flat_map(child_entries)
    }

    /// Every manifest (path, size, mtime), or the first error listing a
    /// directory of `units/` or reading a manifest's metadata: a collection
    /// that missed units would take the files they name for unreferenced
    /// ones and remove them.
    fn all_manifest_entries(&self) -> io::Result<Vec<(PathBuf, u64, SystemTime)>> {
        let list = |dir: &Path| match list_dir(dir) {
            Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(Vec::new()),
            listed => listed.map_err(|e| io::Error::new(e.kind(), format!("cannot list {}: {e}", dir.display()))),
        };
        let units = self.root.join("units");
        if !fs::symlink_metadata(&units).is_ok_and(|md| md.is_dir()) {
            return Ok(Vec::new());
        }
        let mut manifests = Vec::new();
        for shard in list(&units)?.into_iter().filter(is_directory) {
            for unit in list(&shard.path())?.into_iter().filter(is_directory) {
                for entry in list(&unit.path())? {
                    let path = entry.path();
                    match fs::metadata(&path) {
                        Ok(md) if md.is_file() => manifests.push((path, md.len(), md.modified().unwrap_or(UNIX_EPOCH))),
                        Ok(_) => {}
                        Err(e) if e.kind() == io::ErrorKind::NotFound => {}
                        Err(e) => return Err(io::Error::new(e.kind(), format!("cannot read {}: {e}", path.display()))),
                    }
                }
            }
        }
        Ok(manifests)
    }

    fn incr_entries(&self) -> impl Iterator<Item = fs::DirEntry> {
        shard_entries(&self.root.join("incr")).flat_map(child_entries)
    }

    fn incr_pack_entries(&self) -> impl Iterator<Item = fs::DirEntry> {
        shard_entries(&self.root.join("incr-packs"))
    }

    /// The key records of every package (`keys/<blake3(package)>/<K1>`).
    fn key_entries(&self) -> impl Iterator<Item = fs::DirEntry> {
        shard_entries(&self.root.join("keys"))
    }

    fn all_blobs(&self) -> impl Iterator<Item = fs::DirEntry> {
        shard_entries(&self.root.join("blobs"))
    }

    fn lto_objects(&self) -> impl Iterator<Item = fs::DirEntry> {
        shard_entries(&self.lto_dir())
            .filter(|entry| entry.path().extension().is_some_and(|ext| ext == "o" || ext == "bodies" || ext == "codegen" || ext == "early" || ext == "pruned" || ext == "library" || ext == "local" || ext == "linked-drop"))
    }

    /// Audits the whole store: every blob is rehashed against its name and
    /// every manifest is parsed and checked against the blobs it names.
    /// Entries that fail (and anything that does not belong in the layout,
    /// such as a symbolic link) are moved to the quarantine unless `dry_run`.
    /// Whole-program objects (`lto/`) carry no digest and are not checked.
    pub fn verify(&self, dry_run: bool) -> VerifyReport {
        let mut report = VerifyReport::default();
        let mut flag = |report: &mut VerifyReport, path: &Path, why: &str| {
            let action = if dry_run {
                "found".to_string()
            } else {
                match self.quarantine(path) {
                    Ok(_) => {
                        report.quarantined += 1;
                        "quarantined".to_string()
                    }
                    // Removed by a concurrent `gc` (or another verify) since
                    // it was listed: nothing is left to move.
                    Err(e) if e.kind() == io::ErrorKind::NotFound
                        && fs::symlink_metadata(path).is_err_and(|e| e.kind() == io::ErrorKind::NotFound) =>
                    {
                        report.vanished += 1;
                        "already gone".to_string()
                    }
                    Err(e) => {
                        report.not_moved += 1;
                        format!("cannot quarantine: {e}")
                    }
                }
            };
            report.problems.push(format!("{}: {why} ({action})", path.display()));
        };
        // What cannot be read cannot be vouched for: it is a problem, not a
        // clean result, and it stays where it is.
        let unreadable = |report: &mut VerifyReport, path: &Path, e: &io::Error| {
            report.not_moved += 1;
            report.problems.push(format!("{}: cannot be read: {e}", path.display()));
        };
        if let Err(e) = self.check_dirs(&self.root) {
            unreadable(&mut report, &self.root, &e);
            return report;
        }
        let mut good: HashMap<String, u64> = HashMap::new();
        let mut bytes = Vec::new();
        for (shard, entries) in self.shards("blobs", &mut report, &mut flag, &unreadable) {
            for entry in entries {
                let path = entry.path();
                let name = entry.file_name().into_string().unwrap_or_default();
                let Some(parsed) = parse_blob_entry_name(&name) else {
                    flag(&mut report, &path, "not a blob name");
                    continue;
                };
                if !parsed.sha().starts_with(&shard) {
                    flag(&mut report, &path, "not a blob name");
                    continue;
                }
                if !entry.file_type().is_ok_and(|t| t.is_file()) {
                    flag(&mut report, &path, "not a regular file");
                    continue;
                }
                let res = match parsed {
                    BlobEntry::Raw(sha) => read_verified(&path, sha, None, &mut bytes).map(|_| bytes.len() as u64),
                    BlobEntry::Compressed(sha) => verify_compressed_blob(&path, sha, None, &mut bytes),
                };
                match res {
                    Ok(uncompressed_len) => {
                        report.blobs_ok += 1;
                        good.entry(parsed.sha().to_owned()).or_insert(uncompressed_len);
                    }
                    // Removed by a concurrent `gc` since it was listed.
                    Err(e) if e.kind() == io::ErrorKind::NotFound => {}
                    Err(_) => {
                        report.blobs_bad += 1;
                        flag(&mut report, &path, "content does not match its BLAKE3 digest");
                    }
                }
            }
        }
        // Not `read_blob`: an audit with `--dry-run` must not quarantine.
        let verified_blob_size = |sha: &str| -> Option<u64> {
            if let Some(&sz) = good.get(sha) {
                return Some(sz);
            }
            if !valid_blob_id(sha) {
                return None;
            }
            if let Ok(raw) = verified_bytes(&self.blob_path(sha), sha) {
                return Some(raw.len() as u64);
            }
            verify_compressed_blob(&self.compressed_blob_path(sha), sha, None, &mut Vec::new()).ok()
        };
        let mut live_units = std::collections::HashSet::new();
        for (shard, entries) in self.shards("units", &mut report, &mut flag, &unreadable) {
            for unit in entries {
                let dir = unit.path();
                let k1 = unit.file_name().into_string().unwrap_or_default();
                if !valid_blob_id(&k1) || !k1.starts_with(&shard) || !unit.file_type().is_ok_and(|t| t.is_dir()) {
                    flag(&mut report, &dir, "not a unit directory");
                    continue;
                }
                let entries = match list_dir(&dir) {
                    Ok(entries) => entries,
                    Err(e) if e.kind() == io::ErrorKind::NotFound => continue,
                    Err(e) => {
                        unreadable(&mut report, &dir, &e);
                        continue;
                    }
                };
                for entry in entries {
                    let path = entry.path();
                    let k2 = entry.file_name().into_string().unwrap_or_default();
                    if !valid_blob_id(&k2) || !entry.file_type().is_ok_and(|t| t.is_file()) {
                        flag(&mut report, &path, "not a manifest");
                        continue;
                    }
                    let text = match read_manifest_text(&path) {
                        Ok(text) => text,
                        Err(e) if e.kind() == io::ErrorKind::NotFound => continue,
                        Err(e) => {
                            report.units_bad += 1;
                            flag(&mut report, &path, &format!("unreadable manifest: {e}"));
                            continue;
                        }
                    };
                    let Some(m) = Manifest::parse(&text) else {
                        report.units_bad += 1;
                        flag(&mut report, &path, "malformed manifest");
                        continue;
                    };
                    let replay_ok = |r: &str| r.is_empty() || match inline_parts(r) {
                        Some((sha, hex)) => decode_inline(sha, hex).is_ok(),
                        None => verified_blob_size(r).is_some(),
                    };
                    let broken = m.outputs.iter().find(|o| verified_blob_size(&o.sha) != Some(o.size)).map(|o| format!("output {} is missing or damaged", o.rel))
                        .or_else(|| (!replay_ok(&m.stderr) || !replay_ok(&m.stdout)).then(|| "diagnostics are missing or damaged".into()))
                        .or_else(|| m.depinfo.as_ref().filter(|(_, r)| !replay_ok(r)).map(|_| "dep-info is missing or damaged".into()));
                    match broken {
                        Some(why) => {
                            report.units_bad += 1;
                            flag(&mut report, &path, &why);
                        }
                        None => {
                            report.units_ok += 1;
                            live_units.insert((k1.clone(), k2));
                        }
                    }
                }
            }
        }
        // A mutating audit must not quarantine a replacement installed
        // between verification and rename. Read-only audits create no locks.
        let _audit = if !dry_run && is_real_dir(&self.root.join("incr-packs")) {
            match self.incr_lock(true, true) {
                Ok(lock) => lock,
                Err(e) => {
                    unreadable(&mut report, &self.root.join("incr.lock"), &e);
                    return report;
                }
            }
        } else {
            None
        };
        // Audit `v2/incr-packs/<ab>/<sha>.zst` via streaming zstd + BLAKE3
        // decode independently so damaged packs quarantine ONLY themselves and
        // their `v2/incr/` records, leaving compiled units intact.
        let mut good_packs: HashMap<String, (u64, u64, u32)> = HashMap::new();
        let mut chunk_auditor = chunks::Auditor::default();
        for (shard, entries) in self.shards("incr-packs", &mut report, &mut flag, &unreadable) {
            for entry in entries {
                let path = entry.path();
                let name = entry.file_name().into_string().unwrap_or_default();
                if let Some(id) = name.strip_suffix(chunks::SUFFIX) {
                    if !valid_blob_id(id) || !id.starts_with(&shard) {
                        flag(&mut report, &path, "invalid incremental chunk name");
                        continue;
                    }
                    match chunk_auditor.audit_entry(&entry, id) {
                        Ok(()) => {}
                        Err(e) if e.kind() == io::ErrorKind::InvalidData => {
                            flag(&mut report, &path, "invalid incremental chunk");
                        }
                        Err(e) => unreadable(&mut report, &path, &e),
                    }
                    continue;
                }
                let Some(sha) = name.strip_suffix(COMPRESSED_BLOB_SUFFIX) else {
                    flag(&mut report, &path, "not an incremental pack name");
                    continue;
                };
                if !valid_blob_id(sha) || !sha.starts_with(&shard) {
                    flag(&mut report, &path, "not an incremental pack name");
                    continue;
                }
                if !entry.file_type().is_ok_and(|t| t.is_file()) {
                    flag(&mut report, &path, "not a regular file");
                    continue;
                }
                match verify_incremental_pack(&path, sha, None, None, None) {
                    Ok(meta) => {
                        good_packs.insert(sha.to_owned(), meta);
                    }
                    Err(e) if e.kind() == io::ErrorKind::NotFound => {}
                    Err(_) => {
                        flag(&mut report, &path, "incremental pack is corrupt or does not match its BLAKE3 digest");
                    }
                }
            }
        }
        // Audit optional `v2/incr/<ab>/<k1>/<k2>` records independently so a
        // missing or damaged optional incremental blob/pack quarantines ONLY
        // the incremental record, leaving the compiled unit in `v2/units/` intact.
        for (shard, entries) in self.shards("incr", &mut report, &mut flag, &unreadable) {
            for unit in entries {
                let dir = unit.path();
                let k1 = unit.file_name().into_string().unwrap_or_default();
                if !valid_blob_id(&k1) || !k1.starts_with(&shard) || !unit.file_type().is_ok_and(|t| t.is_dir()) {
                    flag(&mut report, &dir, "not an incremental unit directory");
                    continue;
                }
                let entries = match list_dir(&dir) {
                    Ok(entries) => entries,
                    Err(e) if e.kind() == io::ErrorKind::NotFound => continue,
                    Err(e) => {
                        unreadable(&mut report, &dir, &e);
                        continue;
                    }
                };
                for entry in entries {
                    let path = entry.path();
                    let k2 = entry.file_name().into_string().unwrap_or_default();
                    if !valid_blob_id(&k2) || !entry.file_type().is_ok_and(|t| t.is_file()) {
                        flag(&mut report, &path, "not an incremental record");
                        continue;
                    }
                    let text = match read_incremental_text(&path) {
                        Ok(text) => text,
                        Err(e) if e.kind() == io::ErrorKind::NotFound => continue,
                        Err(e) => {
                            flag(&mut report, &path, &format!("unreadable incremental record: {e}"));
                            continue;
                        }
                    };
                    let Some(inc) = IncrementalSession::parse(&text) else {
                        flag(&mut report, &path, "malformed incremental record");
                        continue;
                    };
                    if !live_units.contains(&(k1.clone(), k2)) {
                        flag(&mut report, &path, "incremental record has no matching unit manifest");
                        continue;
                    }
                    match &inc.payload {
                        IncrementalPayload::V1(files) => {
                            if let Some(f) = files.iter().find(|f| verified_blob_size(&f.sha) != Some(f.size)) {
                                flag(&mut report, &path, &format!("incremental file {} is missing or damaged", f.name));
                            }
                        }
                        IncrementalPayload::V3(pack, ids) => {
                            if let Err(e) = chunks::decode(self, pack, ids, PackSink::VerifyOnly) {
                                match e.kind() {
                                    io::ErrorKind::NotFound if fs::symlink_metadata(&path).is_err_and(|e| e.kind() == io::ErrorKind::NotFound) => {}
                                    io::ErrorKind::InvalidData | io::ErrorKind::NotFound => {
                                        flag(&mut report, &path, "missing or damaged incremental chunks");
                                    }
                                    _ => unreadable(&mut report, &path, &e),
                                }
                            }
                        }
                        IncrementalPayload::V2(pack) => {
                            let expected = (pack.compressed_bytes, pack.raw_bytes, pack.file_count);
                            let ok = good_packs.get(&pack.sha).copied() == Some(expected)
                                || verify_incremental_pack(
                                    &self.incr_pack_path(&pack.sha),
                                    &pack.sha,
                                    Some(pack.compressed_bytes),
                                    Some(pack.raw_bytes),
                                    Some(pack.file_count),
                                )
                                .is_ok();
                            if !ok {
                                flag(
                                    &mut report,
                                    &path,
                                    &format!("incremental pack {} is missing or damaged", pack.sha),
                                );
                            }
                        }
                    }
                }
            }
        }
        report
    }

    /// The shards (`ab/`) of `kind`, with their entries. Anything else in
    /// the directory, a link to a directory included, is flagged, and a
    /// directory that cannot be listed is reported rather than skipped.
    fn shards(
        &self,
        kind: &str,
        report: &mut VerifyReport,
        flag: &mut impl FnMut(&mut VerifyReport, &Path, &str),
        unreadable: &impl Fn(&mut VerifyReport, &Path, &io::Error),
    ) -> Vec<(String, Vec<fs::DirEntry>)> {
        let mut found = Vec::new();
        let dir = self.root.join(kind);
        match fs::symlink_metadata(&dir) {
            Ok(md) if md.is_dir() => {}
            Ok(_) => {
                flag(report, &dir, "unexpected entry in the store");
                return found;
            }
            Err(e) if e.kind() == io::ErrorKind::NotFound => return found,
            Err(e) => {
                unreadable(report, &dir, &e);
                return found;
            }
        }
        let shards = match list_dir(&dir) {
            Ok(shards) => shards,
            Err(e) => {
                unreadable(report, &dir, &e);
                return found;
            }
        };
        for shard in shards {
            let name = shard.file_name().into_string().unwrap_or_default();
            let hex = name.len() == 2 && name.bytes().all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b));
            if !hex || !is_directory(&shard) {
                flag(report, &shard.path(), "unexpected entry in the store");
                continue;
            }
            match list_dir(&shard.path()) {
                Ok(entries) => found.push((name, entries)),
                // Removed by a concurrent `gc` since it was listed.
                Err(e) if e.kind() == io::ErrorKind::NotFound => {}
                Err(e) => unreadable(report, &shard.path(), &e),
            }
        }
        found
    }

    /// `v2/stats.log`'s text, read as a regular file: a link, a FIFO or a
    /// device planted there is no log, and must not hang the read.
    fn read_stats_log(&self) -> Option<String> {
        let mut text = String::new();
        open_regular(&self.root.join("stats.log")).ok()?.read_to_string(&mut text).ok()?;
        Some(text)
    }

    pub fn status(&self) -> Status {
        let mut st = Status::default();
        if self.check_dirs(&self.root).is_err() {
            return st;
        }
        for len in self.manifest_entries().filter_map(|e| entry_size(&e)) {
            st.units += 1;
            st.manifest_bytes += len;
        }
        for len in self.key_entries().filter_map(|e| record_size(&e)) {
            st.manifest_bytes += len;
        }
        for len in shard_entries(&self.root.join("direct")).filter_map(|e| record_size(&e)) {
            st.manifest_bytes += len;
        }
        for len in self.incr_entries().filter_map(|e| entry_size(&e)) {
            st.incr_sessions += 1;
            st.manifest_bytes += len;
        }
        for len in self.incr_pack_entries().filter_map(|e| entry_size(&e)) {
            st.incr_bytes += len;
        }
        for entry in shard_entries(&self.root.join("test-verdicts")) {
            let Some(len) = record_size(&entry) else { continue };
            let name = entry.file_name();
            let Some(name_str) = name.to_str() else { continue };
            if name_str.ends_with(".verdict") {
                st.test_verdicts += 1;
                st.test_verdict_bytes += len;
            } else if name_str.ends_with(".list") {
                st.test_verdict_bytes += len;
            }
        }
        // Not followed: a quarantined entry may be a link.
        for entry in root_entries(&self.quarantine_dir()) {
            if let Ok(md) = fs::symlink_metadata(entry.path())
                && md.is_file()
            {
                st.quarantine_bytes += md.len();
            }
        }
        for entry in self.all_blobs() {
            let Some(len) = entry_size(&entry) else { continue };
            st.blobs += 1;
            st.blob_bytes += len;
            if entry
                .file_name()
                .to_str()
                .and_then(parse_blob_entry_name)
                .is_some_and(|e| matches!(e, BlobEntry::Compressed(_)))
            {
                st.compressed_blobs += 1;
                st.compressed_blob_bytes += len;
            }
        }
        for len in self.lto_objects().filter_map(|e| entry_size(&e)) {
            st.blobs += 1;
            st.blob_bytes += len;
        }
        st.legacy_bytes = legacy_v1_bytes(&self.legacy_dir());
        if let Some(text) = self.read_stats_log() {
            for line in text.lines() {
                let f: Vec<&str> = line.split('\t').collect();
                if f.len() != 4 {
                    continue;
                }
                let (bytes, ms) = (f[1].parse::<u64>().unwrap_or(0), f[2].parse::<u64>().unwrap_or(0));
                match f[0] {
                    "hit" => {
                        st.hits += 1;
                        st.hit_ms += ms;
                        match f[3] {
                            "clone" => st.hit_bytes_cloned += bytes,
                            "hardlink" => st.hit_bytes_hardlinked += bytes,
                            _ => st.hit_bytes_copied += bytes,
                        }
                    }
                    "put" => {
                        st.puts += 1;
                        if f[3] == "clone" || f[3] == "hardlink" {
                            st.put_bytes_cloned += bytes;
                        }
                    }
                    "s3-hit" => {
                        st.s3_hits += 1;
                        st.s3_hit_bytes += bytes;
                    }
                    "s3-miss" => {
                        st.s3_misses += 1;
                    }
                    "s3-put" => {
                        st.s3_puts += 1;
                        st.s3_put_bytes += bytes;
                    }
                    "s3-err" => {
                        st.s3_errors += 1;
                    }
                    crate::wrapper::BACKEND_REUSE_EVENT => {
                        st.backend_reuses += 1;
                    }
                    _ => {}
                }
            }
        }
        st
    }

    /// Prunes unit manifests by age / total size, then deletes the blobs no
    /// remaining manifest refers to, however new: it holds the store's lock
    /// (see [`Store::write_lock`]), so none is a running build's yet. Waits
    /// for the units being stored.
    ///
    /// Above `max_bytes`, final links ([`Manifest::final_link`]) go first,
    /// least recently used first, then the other units, whole-program
    /// objects and quarantined files in one least-recently-used order.
    #[cfg_attr(not(test), allow(dead_code))]
    pub fn gc(&self, opts: &GcOpts) -> io::Result<GcReport> {
        match self.collect(opts, None, None, false)? {
            CollectOutcome::Done(report) => Ok(report),
            CollectOutcome::Busy(_) => unreachable!("blocking gc waits for the lock"),
        }
    }

    /// [`Store::gc`] with an explicit incremental pack budget (`incr_max_bytes`).
    pub fn gc_with_incr_budget(&self, opts: &GcOpts, incr_max_bytes: u64) -> io::Result<GcReport> {
        match self.collect(opts, Some(incr_max_bytes), None, false)? {
            CollectOutcome::Done(report) => Ok(report),
            CollectOutcome::Busy(_) => unreachable!("blocking gc waits for the lock"),
        }
    }

    /// Bound the time waiting for this store's lock, not the collection itself.
    #[cfg_attr(not(test), allow(dead_code))]
    pub fn gc_with_lock_timeout(&self, opts: &GcOpts, timeout: Duration) -> io::Result<GcReport> {
        self.gc_with_lock_timeout_and_incr(opts, None, timeout)
    }

    /// [`Store::gc_with_lock_timeout`] with an explicit incremental pack budget.
    pub fn gc_with_lock_timeout_and_incr(
        &self,
        opts: &GcOpts,
        incr_max_bytes: Option<u64>,
        timeout: Duration,
    ) -> io::Result<GcReport> {
        match self.collect(opts, incr_max_bytes, Some(timeout), false)? {
            CollectOutcome::Done(report) => Ok(report),
            CollectOutcome::Busy(lock_name) => Err(if timeout.is_zero() {
                io::Error::new(io::ErrorKind::WouldBlock, format!("{lock_name} is busy"))
            } else {
                io::Error::new(io::ErrorKind::TimedOut, format!("timed out after {timeout:?} waiting for {lock_name}"))
            }),
        }
    }

    /// [`Store::gc`], or `None` at once while a build is storing a unit or
    /// another `gc` runs.
    #[cfg(test)]
    pub fn try_gc(&self, opts: &GcOpts) -> io::Result<Option<GcReport>> {
        match self.collect(opts, None, Some(Duration::ZERO), false)? {
            CollectOutcome::Done(report) => Ok(Some(report)),
            CollectOutcome::Busy(_) => Ok(None),
        }
    }

    /// Whether an opportunistic incremental LRU sweep is due (`v2/incr.gc`
    /// missing or older than 30 seconds) and there are incremental directories
    /// to inspect.
    pub fn incr_gc_due(&self) -> bool {
        if fs::symlink_metadata(self.root.join("incr-packs")).is_err()
            && fs::symlink_metadata(self.root.join("incr")).is_err()
        {
            return false;
        }
        let stamp = fs::symlink_metadata(self.root.join("incr.gc"))
            .and_then(|md| md.modified())
            .ok();
        stamp
            .and_then(|t| SystemTime::now().duration_since(t).ok())
            .is_none_or(|age| age >= INCR_GC_INTERVAL)
    }

    /// Opportunistically enforces `max_bytes` on `v2/incr-packs/` when
    /// `v2/incr.gc` is missing or older than 30 seconds. Non-blocking.
    pub fn maybe_gc_incremental(&self, max_bytes: u64) {
        if !self.incr_gc_due() {
            return;
        }
        let _ = self.gc_incremental(max_bytes);
    }

    /// Dedicated incremental-only LRU garbage collection.
    ///
    /// Acquires ONLY non-blocking exclusive `v2/incr.lock` (never touches
    /// `v2/gc.lock`, `v2/units/`, or `v2/blobs/`). If total unique referenced
    /// pack bytes in `v2/incr-packs/` exceed `max_bytes`, evicts oldest
    /// `v2/incr/` records by mtime down to the 85% watermark
    /// (`incr_gc_target(max_bytes)`), then deletes unreferenced packs, chunks
    /// and empty shard directories.
    ///
    /// Returns `Ok(None)` immediately if another process holds `v2/incr.lock`.
    pub fn gc_incremental(&self, max_bytes: u64) -> io::Result<Option<IncrGcReport>> {
        if self.check_dirs(&self.root).is_err() {
            return Ok(Some(IncrGcReport::default()));
        }
        if fs::symlink_metadata(&self.root).is_err_and(|e| e.kind() == io::ErrorKind::NotFound) {
            return Ok(Some(IncrGcReport::default()));
        }
        if fs::symlink_metadata(self.root.join("incr-packs")).is_err()
            && fs::symlink_metadata(self.root.join("incr")).is_err()
        {
            return Ok(Some(IncrGcReport::default()));
        }
        let Some(_incr_lock) = self.incr_lock(true, false)? else {
            return Ok(None);
        };
        let mut report = IncrGcReport::default();

        // Inventory packs currently on disk in `v2/incr-packs/`.
        let mut pack_disk: HashMap<String, (PathBuf, u64)> = HashMap::new();
        for (path, len, _) in self.incr_pack_entries().filter_map(cache_file) {
            if let Some(name) = pack_name(&path) {
                pack_disk.insert(name, (path, len));
            }
        }

        // Scan `v2/incr/` records.
        struct Rec {
            path: PathBuf,
            len: u64,
            mtime: SystemTime,
            names: Vec<String>,
        }
        let mut packed_records: Vec<Rec> = Vec::new();
        let mut v1_kept: u64 = 0;
        for (path, len, mtime) in self.incr_entries().filter_map(cache_file) {
            let Some(inc) = read_incremental_text(&path).ok().and_then(|s| IncrementalSession::parse(&s)) else {
                if fs::remove_file(&path).is_ok() {
                    report.sessions_removed += 1;
                    report.bytes_freed += len;
                }
                continue;
            };
            match &inc.payload {
                IncrementalPayload::V2(_) | IncrementalPayload::V3(..) => {
                    let names = inc.pack_names();
                    if names.iter().all(|id| pack_disk.contains_key(id)) {
                        packed_records.push(Rec {
                            path,
                            len,
                            mtime,
                            names,
                        });
                    } else if fs::remove_file(&path).is_ok() {
                        report.sessions_removed += 1;
                        report.bytes_freed += len;
                    }
                }
                IncrementalPayload::V1(_) => {
                    if max_bytes == 0 {
                        if fs::remove_file(&path).is_ok() {
                            report.sessions_removed += 1;
                            report.bytes_freed += len;
                        }
                    } else {
                        v1_kept += 1;
                    }
                }
            }
        }

        // Compute unique referenced pack bytes.
        let mut pack_refs = PackRefs::default();
        for rec in &packed_records {
            pack_refs.add(&rec.names, &pack_disk);
        }
        let mut total_pack_bytes = pack_refs.bytes();

        let kept_records = if total_pack_bytes > max_bytes {
            let target = incr_gc_target(max_bytes);
            packed_records.sort_by(|a, b| a.mtime.cmp(&b.mtime).then_with(|| a.path.cmp(&b.path)));
            let mut kept = Vec::with_capacity(packed_records.len());
            let mut iter = packed_records.into_iter();
            for rec in iter.by_ref() {
                if total_pack_bytes <= target {
                    kept.push(rec);
                    break;
                }
                if fs::remove_file(&rec.path).is_ok() {
                    report.sessions_removed += 1;
                    report.bytes_freed += rec.len;
                    total_pack_bytes = total_pack_bytes.saturating_sub(pack_refs.release(&rec.names));
                } else {
                    kept.push(rec);
                }
            }
            kept.extend(iter);
            kept
        } else {
            packed_records
        };

        let live_packs: std::collections::HashSet<&str> = kept_records
            .iter()
            .flat_map(|r| r.names.iter().map(String::as_str))
            .collect();
        for (name, (path, sz)) in pack_disk {
            if live_packs.contains(name.as_str()) {
                report.bytes_left += sz;
            } else if fs::remove_file(&path).is_ok() {
                report.packs_removed += 1;
                report.bytes_freed += sz;
            } else {
                report.bytes_left += sz;
            }
        }
        report.sessions_kept = kept_records.len() as u64 + v1_kept;

        // Prune empty unit and shard directories under `v2/incr/` and `v2/incr-packs/`.
        for unit in shard_entries(&self.root.join("incr")).filter(is_directory) {
            let _ = fs::remove_dir(unit.path());
        }
        for shard in root_entries(&self.root.join("incr")).into_iter().filter(is_directory) {
            let _ = fs::remove_dir(shard.path());
        }
        for shard in root_entries(&self.root.join("incr-packs")).into_iter().filter(is_directory) {
            let _ = fs::remove_dir(shard.path());
        }

        // Stamp `v2/incr.gc` mtime so opportunistic inline sweeps throttle for 30s.
        if let Ok(stamp) = self.open_control_file("incr.gc") {
            let _ = touch_file_now(&stamp);
        }

        Ok(Some(report))
    }

    /// Where an older Forge kept this store: the legacy `v1/` beside `v2/`,
    /// which no build of this one reads or writes.
    fn legacy_dir(&self) -> PathBuf {
        self.root.with_file_name(LEGACY_STORE_VERSION)
    }

    /// When the last automatic collection of this store started (`gc.auto`).
    fn auto_gc_time(&self) -> Option<SystemTime> {
        fs::symlink_metadata(self.root.join("gc.auto")).and_then(|md| md.modified()).ok()
    }

    /// Whether no automatic collection started within [`AUTO_GC_INTERVAL`]
    /// (by the time of `gc.auto`). A time ahead of the clock does not count.
    /// Never for a store not created yet: it has nothing to collect, and
    /// gets no `gc.auto` to say so.
    pub fn auto_gc_due(&self) -> bool {
        if fs::symlink_metadata(&self.root).is_err_and(|e| e.kind() == io::ErrorKind::NotFound) {
            return false;
        }
        self.auto_gc_time().and_then(|t| SystemTime::now().duration_since(t).ok()).is_none_or(|age| age >= AUTO_GC_INTERVAL)
    }

    /// Opens `gc.auto`, creating it if missing; `true` when this call did.
    fn open_auto_gc_stamp(&self) -> io::Result<(fs::File, bool)> {
        let (path, what) = (self.root.join("gc.auto"), "the store's gc.auto");
        for _ in 0..3 {
            match self.open_private_file(&path, Create::No, what) {
                Err(e) if e.kind() == io::ErrorKind::NotFound => {}
                opened => return opened.map(|file| (file, false)),
            }
            match self.open_private_file(&path, Create::New, what) {
                // Created by another collection meanwhile: open that one.
                Err(e) if e.kind() == io::ErrorKind::AlreadyExists => {}
                created => return created.map(|file| (file, true)),
            }
        }
        Err(io::Error::new(io::ErrorKind::WouldBlock, "gc.auto was created and removed concurrently"))
    }

    /// What a build starts in the background with `store.max_size` set: at
    /// most once per [`AUTO_GC_INTERVAL`], and when the store is above `max`,
    /// collects it down to [`auto_gc_target`] without waiting for the lock.
    /// Reclaims the legacy `v1/` beside it either way (see `gc_legacy_v1`).
    #[cfg_attr(not(test), allow(dead_code))]
    pub fn auto_gc(&self, max: u64) -> io::Result<AutoGc> {
        self.auto_gc_with_incr(max, None)
    }

    /// [`Store::auto_gc`], also applying an explicit incremental pack LRU budget.
    pub fn auto_gc_with_incr(&self, max: u64, incr_max_bytes: Option<u64>) -> io::Result<AutoGc> {
        // Within any budget, and nothing to create the layout for.
        if fs::symlink_metadata(&self.root).is_err_and(|e| e.kind() == io::ErrorKind::NotFound) {
            gc_legacy_v1(&self.legacy_dir(), SystemTime::now(), &mut GcReport::default());
            return Ok(AutoGc::WithinBudget);
        }
        if !self.auto_gc_due() {
            return Ok(AutoGc::NotDue);
        }
        // Held to the end: of two builds that found it due together, one
        // collects and owns the time; the other leaves it alone. Checked
        // again once held: the other may have stamped it meanwhile (one
        // this call created has no time yet).
        let (stamp, created) = self.open_auto_gc_stamp()?;
        match stamp.try_lock() {
            Ok(()) => {}
            Err(fs::TryLockError::WouldBlock) => return Ok(AutoGc::NotDue),
            Err(fs::TryLockError::Error(e)) => return Err(e),
        }
        let stamp = FileLock(stamp);
        if !created && !self.auto_gc_due() {
            return Ok(AutoGc::NotDue);
        }
        // Stamped before the walk: builds that finish meanwhile start none.
        stamp.set_modified(SystemTime::now())?;
        if self.status().bytes() <= max {
            gc_legacy_v1(&self.legacy_dir(), SystemTime::now(), &mut GcReport::default());
            return Ok(AutoGc::WithinBudget);
        }
        let opts = GcOpts { older_than: None, max_bytes: Some(auto_gc_target(max)), all: false };
        match self.collect(&opts, incr_max_bytes, Some(Duration::ZERO), true)? {
            CollectOutcome::Done(_) => Ok(AutoGc::Collected),
            CollectOutcome::Busy(_) => {
                // Due again, with a time every filesystem can record.
                stamp.set_modified(SystemTime::now().checked_sub(AUTO_GC_INTERVAL).unwrap_or(UNIX_EPOCH))?;
                Ok(AutoGc::Busy)
            }
        }
    }

    /// Compresses a single cold, unshared raw blob `<sha>` to `<sha>.zst`
    /// without holding the exclusive `gc.lock` during heavy zstd CPU/IO.
    ///
    /// Stream-compresses and BLAKE3-verifies the raw blob into a private
    /// temporary file outside `gc.lock`, then briefly acquires a non-blocking
    /// exclusive `gc.lock` (plus a non-blocking per-blob `flock` on Unix) only
    /// to re-verify inode identity, `nlink == 1`, cold `mtime`, and CoW
    /// sharing before atomically renaming `<tmp>` to `<sha>.zst` and unlinking
    /// `<sha>`. If any build holds shared `gc.lock` or any condition changed,
    /// the RAII guard deletes the temporary file and the blob is skipped so
    /// active builds are never blocked.
    fn compress_cold_blob(
        &self,
        sha: &str,
        raw_path: &Path,
        raw_len: u64,
        now: SystemTime,
        cold_age: Duration,
        buf: &mut Vec<u8>,
    ) -> io::Result<Option<(PathBuf, u64)>> {
        if !valid_blob_id(sha)
            || !(MIN_COMPRESS_BLOB_BYTES..=MAX_COMPRESS_BLOB_BYTES).contains(&raw_len)
        {
            return Ok(None);
        }
        let zst_path = self.compressed_blob_path(sha);
        if self.check_parent(&zst_path).is_err() || fs::symlink_metadata(&zst_path).is_ok() {
            return Ok(None);
        }
        let mut blob_file = match open_regular(raw_path) {
            Ok(f) => f,
            Err(_) => return Ok(None),
        };
        let md = match blob_file.metadata() {
            Ok(md) => md,
            Err(_) => return Ok(None),
        };
        if !md.is_file() || md.len() != raw_len {
            return Ok(None);
        }
        let blob_mtime = md.modified().unwrap_or(UNIX_EPOCH);
        if !now.duration_since(blob_mtime).is_ok_and(|age| age >= cold_age) {
            return Ok(None);
        }
        #[cfg(unix)]
        let (orig_dev, orig_ino, priv_bytes) = {
            if md.nlink() != 1 {
                return Ok(None);
            }
            let Ok(path_md) = fs::symlink_metadata(raw_path) else {
                return Ok(None);
            };
            if path_md.dev() != md.dev() || path_md.ino() != md.ino() {
                return Ok(None);
            }
            let allocated = md.blocks().saturating_mul(512);
            let priv_bytes = private_size(raw_path);
            if let Some(p) = priv_bytes
                && (p == 0 || (allocated > 0 && p < allocated))
            {
                return Ok(None);
            }
            (md.dev(), md.ino(), priv_bytes)
        };
        #[cfg(not(unix))]
        let priv_bytes: Option<u64> = None;

        let mut tmp_guard = TempFileGuard::new(self.tmp_path());
        let tmp_file = match self.with_store_parent(&tmp_guard.path, || create_private_file(&tmp_guard.path)) {
            Ok(f) => f,
            Err(_) => return Ok(None),
        };
        let (tmp_file, zst_len) = match compress_and_verify(&mut blob_file, tmp_file, sha, raw_len, buf) {
            Ok(res) => res,
            Err(_) => return Ok(None),
        };
        // Release the read handle before taking any lock or unlinking on Windows.
        drop(blob_file);

        let baseline = priv_bytes.map_or(raw_len, |p| raw_len.min(p));
        if zst_len == 0
            || zst_len.saturating_add(MIN_COMPRESS_SAVINGS_BYTES) > baseline
            || zst_len.saturating_mul(10) > baseline.saturating_mul(9)
        {
            return Ok(None);
        }
        let _ = tmp_file.set_modified(blob_mtime);
        drop(tmp_file);

        // Briefly acquire exclusive `gc.lock` non-blocking to commit only the
        // atomic rename + unlink. If a build currently holds shared `gc.lock`,
        // drop the temp file via `TempFileGuard` and skip so builds never stall.
        let Some(_gc_lock) = self.lock(true, false)? else {
            return Ok(None);
        };
        if fs::symlink_metadata(&zst_path).is_ok() {
            return Ok(None);
        }
        let commit_file = match open_regular(raw_path) {
            Ok(f) => f,
            Err(_) => return Ok(None),
        };
        #[cfg(unix)]
        let commit_file = {
            // Never race a concurrent reader inside `try_stage_hardlink`.
            if commit_file.try_lock().is_err() {
                return Ok(None);
            }
            FileLock(commit_file)
        };
        let cur_md = match commit_file.metadata() {
            Ok(md) => md,
            Err(_) => return Ok(None),
        };
        if !cur_md.is_file() || cur_md.len() != raw_len {
            return Ok(None);
        }
        let cur_mtime = cur_md.modified().unwrap_or(UNIX_EPOCH);
        if !now.duration_since(cur_mtime).is_ok_and(|age| age >= cold_age) {
            return Ok(None);
        }
        #[cfg(unix)]
        {
            if cur_md.nlink() != 1 || cur_md.dev() != orig_dev || cur_md.ino() != orig_ino {
                return Ok(None);
            }
            let Ok(path_md) = fs::symlink_metadata(raw_path) else {
                return Ok(None);
            };
            if path_md.dev() != orig_dev || path_md.ino() != orig_ino {
                return Ok(None);
            }
            let allocated = cur_md.blocks().saturating_mul(512);
            if let Some(p) = private_size(raw_path)
                && (p == 0 || (allocated > 0 && p < allocated))
            {
                return Ok(None);
            }
        }

        if self.with_store_parent(&zst_path, || fs::rename(&tmp_guard.path, &zst_path)).is_err() {
            return Ok(None);
        }
        tmp_guard.disarm();

        #[cfg(unix)]
        {
            let still_unshared = commit_file.metadata().is_ok_and(|cur| {
                cur.is_file() && cur.nlink() == 1 && cur.dev() == orig_dev && cur.ino() == orig_ino
            }) && fs::symlink_metadata(raw_path).is_ok_and(|cur| {
                cur.dev() == orig_dev && cur.ino() == orig_ino
            });
            if !still_unshared || fs::remove_file(raw_path).is_err() {
                let _ = fs::remove_file(&zst_path);
                return Ok(None);
            }
        }
        #[cfg(not(unix))]
        {
            drop(commit_file);
            if fs::remove_file(raw_path).is_err() {
                let _ = fs::remove_file(&zst_path);
                return Ok(None);
            }
        }
        Ok(Some((zst_path, zst_len)))
    }

    /// Scans for cold, unshared raw blobs and compresses them outside the
    /// exclusive `gc.lock` (each candidate acquires exclusive `gc.lock` only
    /// briefly via non-blocking `try_lock` for its atomic rename + unlink).
    fn compress_cold_blobs_unlocked(
        &self,
        opts: &GcOpts,
        now: SystemTime,
        compress_stop_at_budget: bool,
        report: &mut GcReport,
    ) -> io::Result<()> {
        let unit_incr_path = |unit_path: &Path| -> Option<PathBuf> {
            let k2 = unit_path.file_name()?.to_str()?;
            let k1 = unit_path.parent()?.file_name()?.to_str()?;
            (valid_blob_id(k1) && valid_blob_id(k2)).then(|| self.incr_path(k1, k2))
        };
        let unit_key = |unit_path: &Path| {
            unit_path
                .parent()?
                .file_name()?
                .to_str()
                .filter(|k1| valid_blob_id(k1))
                .map(str::to_owned)
        };
        let mut blob_last_used: HashMap<String, SystemTime> = HashMap::new();
        let mut live_keys: std::collections::HashSet<String> = std::collections::HashSet::new();
        let mut non_blob_bytes: u64 = 0;

        for (path, len, mtime) in self.manifest_entries().filter_map(cache_file) {
            let age = now.duration_since(mtime).unwrap_or(Duration::ZERO);
            if opts.older_than.is_some_and(|limit| age >= limit) {
                continue;
            }
            let Some(m) = read_manifest_text(&path).ok().and_then(|s| Manifest::parse(&s)) else {
                continue;
            };
            let mut blobs = m.into_blob_ids();
            if compress_stop_at_budget {
                non_blob_bytes = non_blob_bytes.saturating_add(len);
                if let Some(k1) = unit_key(&path) {
                    live_keys.insert(k1);
                }
            }
            if let Some(ip) = unit_incr_path(&path)
                && let Ok(md) = fs::symlink_metadata(&ip)
                && md.is_file()
                && let Some(inc) = read_incremental_text(&ip).ok().and_then(|s| IncrementalSession::parse(&s))
            {
                blobs.extend(inc.into_blob_ids());
                if compress_stop_at_budget {
                    non_blob_bytes = non_blob_bytes.saturating_add(md.len());
                }
            }
            for sha in blobs {
                blob_last_used
                    .entry(sha)
                    .and_modify(|t| {
                        if mtime > *t {
                            *t = mtime;
                        }
                    })
                    .or_insert(mtime);
            }
        }
        if blob_last_used.is_empty() {
            return Ok(());
        }

        if compress_stop_at_budget {
            for (_, len, mtime) in self.lto_objects().filter_map(cache_file) {
                let age = now.duration_since(mtime).unwrap_or(Duration::ZERO);
                if !opts.older_than.is_some_and(|limit| age >= limit) {
                    non_blob_bytes = non_blob_bytes.saturating_add(len);
                }
            }
            for entry in root_entries(&self.quarantine_dir()).into_iter().chain(shard_entries(&self.root.join("test-verdicts"))) {
                let Ok(md) = fs::symlink_metadata(entry.path()) else { continue };
                if !md.is_file() {
                    continue;
                }
                let mtime = md.modified().unwrap_or(UNIX_EPOCH);
                if !opts.older_than.is_some_and(|limit| now.duration_since(mtime).unwrap_or(Duration::ZERO) >= limit) {
                    non_blob_bytes = non_blob_bytes.saturating_add(md.len());
                }
            }
            for record in self.key_entries() {
                if let (Ok(k1), Some(len)) = (record.file_name().into_string(), record_size(&record))
                    && live_keys.contains(&k1)
                {
                    non_blob_bytes = non_blob_bytes.saturating_add(len);
                }
            }
        }

        #[derive(Default)]
        struct ScanBlob {
            raw: Option<(PathBuf, u64, SystemTime)>,
            zst_len: Option<u64>,
        }
        let mut scanned: HashMap<String, ScanBlob> = HashMap::new();
        for (path, len, mtime) in self.all_blobs().filter_map(cache_file) {
            let parsed = path
                .file_name()
                .and_then(|n| n.to_str())
                .and_then(parse_blob_entry_name)
                .map(|entry| match entry {
                    BlobEntry::Raw(sha) => (false, sha.to_owned()),
                    BlobEntry::Compressed(sha) => (true, sha.to_owned()),
                });
            match parsed {
                Some((false, sha)) if blob_last_used.contains_key(&sha) => {
                    scanned.entry(sha).or_default().raw = Some((path, len, mtime));
                }
                Some((true, sha)) if blob_last_used.contains_key(&sha) => {
                    scanned.entry(sha).or_default().zst_len = Some(len);
                }
                _ => {}
            }
        }

        let mut current_total = if compress_stop_at_budget {
            let blob_total: u64 = scanned
                .values()
                .map(|e| e.raw.as_ref().map_or_else(|| e.zst_len.unwrap_or(0), |r| r.1))
                .sum();
            blob_total.saturating_add(non_blob_bytes)
        } else {
            u64::MAX
        };
        if compress_stop_at_budget && opts.max_bytes.is_some_and(|max| current_total <= max) {
            return Ok(());
        }

        let mut candidates: Vec<(SystemTime, String, PathBuf, u64)> = scanned
            .into_iter()
            .filter_map(|(sha, entry)| {
                let (path, len, blob_mtime) = entry.raw?;
                if entry.zst_len.is_some()
                    || !(MIN_COMPRESS_BLOB_BYTES..=MAX_COMPRESS_BLOB_BYTES).contains(&len)
                {
                    return None;
                }
                let last_used = blob_last_used.get(&sha).copied().unwrap_or(blob_mtime);
                if !now.duration_since(last_used).is_ok_and(|age| age >= COLD_BLOB_AGE)
                    || !now.duration_since(blob_mtime).is_ok_and(|age| age >= COLD_BLOB_AGE)
                {
                    return None;
                }
                Some((last_used, sha, path, len))
            })
            .collect();
        candidates.sort_by_key(|(last_used, _, _, _)| *last_used);

        let mut scratch = Vec::new();
        for (_, sha, path, raw_len) in candidates {
            if compress_stop_at_budget && opts.max_bytes.is_some_and(|max| current_total <= max) {
                break;
            }
            if let Some((_, zst_len)) =
                self.compress_cold_blob(&sha, &path, raw_len, now, COLD_BLOB_AGE, &mut scratch)?
            {
                let saved = raw_len.saturating_sub(zst_len);
                report.blobs_compressed += 1;
                report.bytes_compressed_saved += saved;
                current_total = current_total.saturating_sub(saved);
            }
        }
        Ok(())
    }

    fn gc_lock(&self, timeout: Option<Duration>) -> io::Result<Option<FileLock>> {
        let Some(timeout) = timeout else { return self.lock(true, true) };
        try_lock_bounded(self.open_control_file("gc.lock")?, timeout)
    }

    fn incr_gc_lock(&self, timeout: Option<Duration>) -> io::Result<Option<FileLock>> {
        let Some(timeout) = timeout else { return self.incr_lock(true, true) };
        try_lock_bounded(self.open_control_file("incr.lock")?, timeout)
    }

    fn collect(
        &self,
        opts: &GcOpts,
        incr_max_bytes: Option<u64>,
        mut lock_timeout: Option<Duration>,
        compress_stop_at_budget: bool,
    ) -> io::Result<CollectOutcome> {
        let now = SystemTime::now();
        let mut report = GcReport::default();
        // Never sweep through a `v2` that leads somewhere else.
        self.check_dirs(&self.root)?;
        // No build of this Forge uses `v1/`, so its lock does not guard it:
        // reclaimed whatever the options, even when this collection finds
        // the lock held or `v2/` not created yet.
        gc_legacy_v1(&self.legacy_dir(), now, &mut report);
        if fs::symlink_metadata(&self.root).is_err_and(|e| e.kind() == io::ErrorKind::NotFound) {
            return Ok(CollectOutcome::Done(report));
        }
        // Compress cold, unshared raw blobs BEFORE acquiring exclusive
        // `gc.lock` for sweep/eviction, so shrinking cold blobs can keep units
        // in cache under `max_bytes` without holding `gc.lock` across heavy
        // zstd compression. Skip when deleting everything (`--all` or
        // `--max-size 0`).
        if !opts.all && opts.max_bytes != Some(0) {
            // Share the wait budget between the probe and the sweep. Do not
            // hold the lock during compression or count that work as waiting.
            if let Some(timeout) = lock_timeout {
                let started = Instant::now();
                if self.gc_lock(lock_timeout)?.is_none() {
                    return Ok(CollectOutcome::Busy("gc.lock"));
                }
                lock_timeout = Some(timeout.saturating_sub(started.elapsed()));
            }
            self.compress_cold_blobs_unlocked(opts, now, compress_stop_at_budget, &mut report)?;
        }
        // Fixed lock order: `v2/gc.lock` -> `v2/incr.lock` (never reversed).
        let gc_started = Instant::now();
        let Some(_lock) = self.gc_lock(lock_timeout)? else { return Ok(CollectOutcome::Busy("gc.lock")) };
        let incr_timeout = lock_timeout.map(|t| t.saturating_sub(gc_started.elapsed()));
        let Some(_incr_lock) = self.incr_gc_lock(incr_timeout)? else { return Ok(CollectOutcome::Busy("incr.lock")) };
        let unit_incr_path = |unit_path: &Path| -> Option<PathBuf> {
            let k2 = unit_path.file_name()?.to_str()?;
            let k1 = unit_path.parent()?.file_name()?.to_str()?;
            (valid_blob_id(k1) && valid_blob_id(k2)).then(|| self.incr_path(k1, k2))
        };
        // The key a unit is stored under: its key record's name.
        let unit_key = |unit_path: &Path| unit_path.parent()?.file_name()?.to_str().filter(|k1| valid_blob_id(k1)).map(str::to_owned);
        let remove_unit_incr = |unit_path: &Path, report: &mut GcReport| {
            if let Some(ip) = unit_incr_path(unit_path)
                && let Ok(md) = fs::symlink_metadata(&ip)
                && md.is_file()
                && fs::remove_file(&ip).is_ok()
            {
                report.bytes_freed += md.len();
            }
        };
        struct KeptIncr {
            path: PathBuf,
            len: u64,
            mtime: SystemTime,
            names: Vec<String>,
        }
        struct KeptUnit {
            path: PathBuf,
            mtime: SystemTime,
            final_link: bool,
            len: u64,
            incr: Option<KeptIncr>,
            blobs: Vec<String>,
        }
        let mut kept: Vec<KeptUnit> = Vec::new();
        for (path, len, mtime) in self.all_manifest_entries()? {
            let age = now.duration_since(mtime).unwrap_or(Duration::ZERO);
            let expired = opts.all || opts.older_than.is_some_and(|limit| age >= limit);
            // A successfully evicted unit has no live references to trace.
            if expired && fs::remove_file(&path).is_ok() {
                report.units_removed += 1;
                report.bytes_freed += len;
                remove_unit_incr(&path, &mut report);
                continue;
            }
            if let Some(m) = read_manifest_text(&path).ok().and_then(|s| Manifest::parse(&s)) {
                let final_link = m.final_link;
                let mut blobs = m.into_blob_ids();
                let mut incr = None;
                if let Some(ip) = unit_incr_path(&path) {
                    match fs::symlink_metadata(&ip) {
                        Ok(md) if md.is_file() => {
                            let ilen = md.len();
                            let imtime = md.modified().unwrap_or(UNIX_EPOCH);
                            if let Some(inc) = read_incremental_text(&ip).ok().and_then(|s| IncrementalSession::parse(&s)) {
                                let names = inc.pack_names();
                                blobs.extend(inc.into_blob_ids());
                                report.bytes_left += ilen;
                                incr = Some(KeptIncr { path: ip, len: ilen, mtime: imtime, names });
                            } else {
                                match fs::remove_file(&ip) {
                                    Ok(()) => report.bytes_freed += ilen,
                                    // Gone since it was listed.
                                    Err(e) if e.kind() == io::ErrorKind::NotFound => {}
                                    // Left there: the files it names may still be in use.
                                    Err(e) => {
                                        return Err(io::Error::new(
                                            e.kind(),
                                            format!("cannot read or remove the incremental record {}: {e}", ip.display()),
                                        ));
                                    }
                                }
                            }
                        }
                        Ok(_) => {}
                        Err(e) if e.kind() == io::ErrorKind::NotFound => {}
                        Err(e) => {
                            return Err(io::Error::new(
                                e.kind(),
                                format!("cannot read the incremental record {}: {e}", ip.display()),
                            ));
                        }
                    }
                }
                kept.push(KeptUnit { path, mtime, final_link, len, incr, blobs });
                report.bytes_left += len;
            } else {
                match fs::remove_file(&path) {
                    Ok(()) => {
                        report.units_removed += 1;
                        report.bytes_freed += len;
                        remove_unit_incr(&path, &mut report);
                    }
                    // Gone since it was listed.
                    Err(e) if e.kind() == io::ErrorKind::NotFound => {}
                    // Left there: the files it names may still be in use, and
                    // an unreadable manifest does not say which ones. Sweeping
                    // them as unreferenced would leave it naming gone blobs.
                    Err(e) => {
                        return Err(io::Error::new(
                            e.kind(),
                            format!("cannot read or remove the manifest {}: {e}", path.display()),
                        ));
                    }
                }
            }
        }
        // Whole-program objects (`true`), and quarantined files: evicted by
        // age, and under `max_bytes` in the same LRU order as units.
        let mut objects = Vec::new();
        for (path, len, mtime) in self.lto_objects().filter_map(cache_file) {
            let age = now.duration_since(mtime).unwrap_or(Duration::ZERO);
            if (opts.all || opts.older_than.is_some_and(|limit| age >= limit)) && fs::remove_file(&path).is_ok() {
                report.blobs_removed += 1;
                report.bytes_freed += len;
            } else {
                report.bytes_left += len;
                objects.push((path, len, mtime, true));
            }
        }
        // Quarantined entries are kept for inspection, as long as old units.
        // (Never followed: one may be a link.)
        for entry in root_entries(&self.quarantine_dir()) {
            let path = entry.path();
            let Ok(md) = fs::symlink_metadata(&path) else { continue };
            let mtime = md.modified().unwrap_or(UNIX_EPOCH);
            let len = if md.is_file() { md.len() } else { 0 };
            if opts.all || opts.older_than.is_some_and(|limit| now.duration_since(mtime).unwrap_or(Duration::ZERO) >= limit) {
                let removed = if md.is_dir() { fs::remove_dir_all(&path) } else { fs::remove_file(&path) };
                if removed.is_ok() {
                    report.bytes_freed += len;
                    continue;
                }
            }
            if md.is_file() {
                report.bytes_left += len;
                objects.push((path, len, mtime, false));
            }
        }
        // Test verdict cache entries (`v2/test-verdicts/`): evicted by age,
        // `--all`, and under `max_bytes` in LRU order alongside units.
        for entry in shard_entries(&self.root.join("test-verdicts")) {
            let path = entry.path();
            let Ok(md) = fs::symlink_metadata(&path) else { continue };
            if !md.is_file() {
                continue;
            }
            let mtime = md.modified().unwrap_or(UNIX_EPOCH);
            let len = md.len();
            let age = now.duration_since(mtime).unwrap_or(Duration::ZERO);
            if (opts.all || opts.older_than.is_some_and(|limit| age >= limit)) && fs::remove_file(&path).is_ok() {
                report.bytes_freed += len;
            } else {
                report.bytes_left += len;
                objects.push((path, len, mtime, false));
            }
        }
        // Inventory `v2/incr-packs/` on disk and drop packs already unreferenced
        // by any surviving unit's `v2/incr/` record.
        let referenced_packs: std::collections::HashSet<&str> = kept
            .iter()
            .filter_map(|u| u.incr.as_ref())
            .flat_map(|i| i.names.iter().map(String::as_str))
            .collect();
        let mut incr_pack_map: HashMap<String, (PathBuf, u64)> = HashMap::new();
        for (path, len, _) in self.incr_pack_entries().filter_map(cache_file) {
            match pack_name(&path) {
                Some(name) if referenced_packs.contains(name.as_str()) => {
                    incr_pack_map.insert(name, (path, len));
                }
                _ => {
                    if fs::remove_file(&path).is_ok() {
                        report.bytes_freed += len;
                    } else {
                        report.bytes_left += len;
                    }
                }
            }
        }
        drop(referenced_packs);
        // Remove any surviving `v2/incr/` record with a missing pack or chunk.
        for unit in &mut kept {
            if let Some(inc) = &unit.incr
                && inc.names.iter().any(|id| !incr_pack_map.contains_key(id))
            {
                if fs::remove_file(&inc.path).is_ok() {
                    report.bytes_left = report.bytes_left.saturating_sub(inc.len);
                    report.bytes_freed += inc.len;
                }
                unit.incr = None;
            }
        }
        // Enforce `incr_max_bytes` LRU eviction on incremental packs BEFORE
        // considering compiled unit eviction.
        let mut pack_refs = PackRefs::default();
        for inc in kept.iter().filter_map(|u| u.incr.as_ref()) {
            pack_refs.add(&inc.names, &incr_pack_map);
        }
        let mut total_pack_bytes = pack_refs.bytes();
        let incr_cap = if opts.all || opts.max_bytes == Some(0) {
            0
        } else {
            incr_max_bytes.unwrap_or(DEFAULT_INCR_MAX_BYTES)
        };
        if total_pack_bytes > incr_cap {
            let target = incr_gc_target(incr_cap);
            let mut pack_order: Vec<(usize, SystemTime, PathBuf)> = kept
                .iter()
                .enumerate()
                .filter_map(|(idx, u)| {
                    let inc = u.incr.as_ref()?;
                    (!inc.names.is_empty()).then(|| (idx, inc.mtime, inc.path.clone()))
                })
                .collect();
            pack_order.sort_by(|a, b| a.1.cmp(&b.1).then_with(|| a.2.cmp(&b.2)));
            for (idx, _, _) in pack_order {
                if total_pack_bytes <= target {
                    break;
                }
                if let Some(inc) = kept[idx].incr.take() {
                    if fs::remove_file(&inc.path).is_ok() {
                        report.bytes_left = report.bytes_left.saturating_sub(inc.len);
                        report.bytes_freed += inc.len;
                        total_pack_bytes = total_pack_bytes.saturating_sub(pack_refs.release(&inc.names));
                    } else {
                        kept[idx].incr = Some(inc);
                    }
                }
            }
        }
        // Inventory blobs on disk, sweep blobs already unreferenced by any
        // surviving unit, and deduplicate any dual `(raw, .zst)` pairs before
        // evaluating `max_bytes`.
        #[derive(Default)]
        struct BlobDiskEntry {
            raw: Option<(PathBuf, u64)>,
            zst: Option<(PathBuf, u64)>,
        }
        impl BlobDiskEntry {
            fn total_bytes(&self) -> u64 {
                self.raw.as_ref().map_or(0, |r| r.1) + self.zst.as_ref().map_or(0, |z| z.1)
            }
        }
        let referenced_blobs: std::collections::HashSet<&str> = kept
            .iter()
            .flat_map(|unit| unit.blobs.iter().map(String::as_str))
            .collect();
        let mut blob_map: HashMap<String, BlobDiskEntry> = HashMap::new();
        for (path, len, _) in self.all_blobs().filter_map(cache_file) {
            let parsed = path
                .file_name()
                .and_then(|n| n.to_str())
                .and_then(parse_blob_entry_name)
                .map(|entry| match entry {
                    BlobEntry::Raw(sha) => (false, sha.to_owned()),
                    BlobEntry::Compressed(sha) => (true, sha.to_owned()),
                });
            match parsed {
                Some((false, sha)) if referenced_blobs.contains(sha.as_str()) => {
                    blob_map.entry(sha).or_default().raw = Some((path, len));
                }
                Some((true, sha)) if referenced_blobs.contains(sha.as_str()) => {
                    blob_map.entry(sha).or_default().zst = Some((path, len));
                }
                _ => {
                    if fs::remove_file(&path).is_ok() {
                        report.blobs_removed += 1;
                        report.bytes_freed += len;
                    } else {
                        report.bytes_left += len;
                    }
                }
            }
        }
        drop(referenced_blobs);
        // If both `<sha>` and `<sha>.zst` exist for a live blob (e.g. from an
        // interrupted transition), remove the redundant `.zst` first.
        for entry in blob_map.values_mut() {
            if entry.raw.is_some()
                && let Some((zst_path, zst_len)) = entry.zst.as_ref()
                && fs::remove_file(zst_path).is_ok()
            {
                report.blobs_removed += 1;
                report.bytes_freed += *zst_len;
                entry.zst = None;
            }
        }
        // Key records (`explain.rs`) are shared by the units of their key,
        // like blobs: they go with the last of them.
        let mut records: HashMap<String, u64> = HashMap::new();
        if opts.max_bytes.is_some() {
            for record in self.key_entries() {
                if let (Ok(k1), Some(len)) = (record.file_name().into_string(), record_size(&record)) {
                    *records.entry(k1).or_default() += len;
                }
            }
        }
        if let Some(max) = opts.max_bytes {
            // Evict optional incremental packs first when `store.max_size`
            // is tight so compiled libraries and binaries stay cached as long
            // as possible, then evict final links, then other units and
            // whole-program objects in LRU order.
            let mut refs: HashMap<String, (u64, u64)> = HashMap::new();
            let record_ref = |k1: &str| format!("keys/{k1}");
            for unit in &kept {
                for sha in &unit.blobs {
                    let size = blob_map.get(sha).map_or(0, BlobDiskEntry::total_bytes);
                    refs.entry(sha.clone()).or_insert((0, size)).0 += 1;
                }
                if let Some(k1) = unit_key(&unit.path)
                    && let Some(&len) = records.get(&k1)
                {
                    refs.entry(record_ref(&k1)).or_insert((0, len)).0 += 1;
                }
            }
            let mut total = refs.values().map(|r| r.1).sum::<u64>() + total_pack_bytes + report.bytes_left;
            if total > max {
                let mut pack_order: Vec<(usize, SystemTime, PathBuf)> = kept
                    .iter()
                    .enumerate()
                    .filter_map(|(idx, u)| {
                        let inc = u.incr.as_ref()?;
                        (!inc.names.is_empty()).then(|| (idx, inc.mtime, inc.path.clone()))
                    })
                    .collect();
                pack_order.sort_by(|a, b| a.1.cmp(&b.1).then_with(|| a.2.cmp(&b.2)));
                for (idx, _, _) in pack_order {
                    if total <= max {
                        break;
                    }
                    if let Some(inc) = kept[idx].incr.take() {
                        if fs::remove_file(&inc.path).is_ok() {
                            total = total.saturating_sub(inc.len);
                            report.bytes_left = report.bytes_left.saturating_sub(inc.len);
                            report.bytes_freed += inc.len;
                            total = total.saturating_sub(pack_refs.release(&inc.names));
                        } else {
                            kept[idx].incr = Some(inc);
                        }
                    }
                }
            }
            objects.sort_by_key(|entry| entry.2);
            kept.sort_by_key(|entry| (!entry.final_link, entry.mtime));
            let mut objects = objects.into_iter().peekable();
            let mut units = std::mem::take(&mut kept).into_iter().peekable();
            while total > max {
                if objects.peek().is_some_and(|object| units.peek().is_none_or(|unit| !unit.final_link && object.2 <= unit.mtime)) {
                    let (path, len, _, is_object) = objects.next().unwrap();
                    if fs::remove_file(&path).is_ok() {
                        total -= len;
                        report.bytes_left -= len;
                        report.blobs_removed += u64::from(is_object);
                        report.bytes_freed += len;
                    }
                    continue;
                }
                let Some(unit) = units.next() else { break };
                if fs::remove_file(&unit.path).is_err() {
                    kept.push(unit);
                    continue;
                }
                total -= unit.len;
                report.bytes_left -= unit.len;
                report.bytes_freed += unit.len;
                if let Some(inc) = unit.incr
                    && fs::remove_file(&inc.path).is_ok()
                {
                    total = total.saturating_sub(inc.len);
                    report.bytes_left = report.bytes_left.saturating_sub(inc.len);
                    report.bytes_freed += inc.len;
                    total = total.saturating_sub(pack_refs.release(&inc.names));
                }
                let record = unit_key(&unit.path).map(|k1| record_ref(&k1)).filter(|id| refs.contains_key(id));
                for sha in unit.blobs.into_iter().chain(record) {
                    let r = refs.get_mut(&sha).unwrap();
                    r.0 -= 1;
                    if r.0 == 0 {
                        total -= r.1;
                    }
                }
                report.units_removed += 1;
            }
            kept.extend(units);
        }
        report.units_kept = kept.len() as u64;
        // Sweep any orphan `v2/incr/` records whose parent unit no longer exists.
        let live_incr: std::collections::HashSet<&Path> = kept
            .iter()
            .filter_map(|u| u.incr.as_ref().map(|i| i.path.as_path()))
            .collect();
        for (path, len, _) in self.incr_entries().filter_map(cache_file) {
            if !live_incr.contains(path.as_path()) && fs::remove_file(&path).is_ok() {
                report.bytes_freed += len;
            }
        }
        // Sweep any orphan pack or chunk files no longer referenced by a live record.
        let live_packs: std::collections::HashSet<&str> = kept
            .iter()
            .filter_map(|u| u.incr.as_ref())
            .flat_map(|i| i.names.iter().map(String::as_str))
            .collect();
        for (name, (path, len)) in incr_pack_map {
            if live_packs.contains(name.as_str()) {
                report.bytes_left += len;
            } else if fs::remove_file(&path).is_ok() {
                report.bytes_freed += len;
            } else {
                report.bytes_left += len;
            }
        }
        let live: std::collections::HashSet<&str> = kept.iter().flat_map(|u| u.blobs.iter().map(String::as_str)).collect();
        for (sha, entry) in blob_map {
            let is_live = live.contains(sha.as_str());
            let files = entry.raw.into_iter().chain(entry.zst);
            for (path, len) in files {
                if is_live {
                    report.bytes_left += len;
                } else if fs::remove_file(&path).is_ok() {
                    report.blobs_removed += 1;
                    report.bytes_freed += len;
                } else {
                    report.bytes_left += len;
                }
            }
        }
        // Empty directories and leftovers of interrupted builds.
        for unit in shard_entries(&self.root.join("units")).filter(is_directory) {
            let _ = fs::remove_dir(unit.path());
        }
        for unit in shard_entries(&self.root.join("incr")).filter(is_directory) {
            let _ = fs::remove_dir(unit.path());
        }
        for shard in root_entries(&self.root.join("incr")).into_iter().filter(is_directory) {
            let _ = fs::remove_dir(shard.path());
        }
        for shard in root_entries(&self.root.join("incr-packs")).into_iter().filter(is_directory) {
            let _ = fs::remove_dir(shard.path());
        }
        // A key record lives as long as a unit stored under its key.
        let live_keys: std::collections::HashSet<String> = kept.iter().filter_map(|u| unit_key(&u.path)).collect();
        for package in root_entries(&self.root.join("keys")).into_iter().filter(is_directory) {
            for record in read_dir_entries(&package.path()) {
                let name = record.file_name().into_string().unwrap_or_default();
                let len = record_size(&record).unwrap_or(0);
                if live_keys.contains(&name) {
                    report.bytes_left += len;
                } else if fs::remove_file(record.path()).is_ok() {
                    report.bytes_freed += len;
                } else {
                    report.bytes_left += len;
                }
            }
            let _ = fs::remove_dir(package.path());
        }
        // Native direct-mode manifests live as long as at least one referenced unit key exists.
        for shard in root_entries(&self.root.join("direct")).into_iter().filter(is_directory) {
            for record in read_dir_entries(&shard.path()) {
                let path = record.path();
                let len = record_size(&record).unwrap_or(0);
                let keep = !opts.all
                    && record.file_type().is_ok_and(|t| t.is_file())
                    && read_manifest_text(&path).ok().is_some_and(|text| {
                        text.lines().any(|line| line.strip_prefix("obj\t").is_some_and(|k| live_keys.contains(k)))
                    });
                if keep {
                    report.bytes_left += len;
                } else if fs::remove_file(&path).is_ok() {
                    report.bytes_freed += len;
                } else {
                    report.bytes_left += len;
                }
            }
            let _ = fs::remove_dir(shard.path());
        }
        for entry in root_entries(&self.root.join("tmp")) {
            // A build in progress still needs its unit report.
            if is_recent_unit_report(&entry, now) {
                continue;
            }
            let _ = fs::remove_file(entry.path());
        }
        // Clean up LTO hints and temporary files by age.
        for dir in root_entries(&self.lto_dir()).into_iter().filter(is_directory) {
            let dir = dir.path();
            for entry in read_dir_entries(&dir) {
                let path = entry.path();
                if path.extension().is_some_and(|ext| ext == "o") {
                    continue;
                }
                let age = fs::metadata(&path).and_then(|m| m.modified()).map_or(Duration::ZERO, |t| now.duration_since(t).unwrap_or(Duration::ZERO));
                if opts.all || opts.older_than.is_some_and(|limit| age >= limit) {
                    let len = fs::metadata(&path).map_or(0, |m| m.len());
                    if fs::remove_file(&path).is_ok() {
                        report.bytes_freed += len;
                    }
                }
            }
            let _ = fs::remove_dir(&dir);
        }
        for shard in root_entries(&self.root.join("test-verdicts")).into_iter().filter(is_directory) {
            let _ = fs::remove_dir(shard.path());
        }
        self.sweep_inflight();
        if opts.all {
            let _ = fs::remove_dir(self.quarantine_dir());
            let _ = fs::remove_dir(self.root.join("direct"));
            let _ = fs::remove_dir(self.root.join("incr"));
            let _ = fs::remove_dir(self.root.join("incr-packs"));
            let _ = fs::remove_dir(self.root.join("test-verdicts"));
            let _ = fs::remove_file(self.root.join("incr.gc"));
            let _ = fs::remove_dir_all(self.root.join("llvm-only"));
            let _ = fs::remove_file(self.root.join("stats.log"));
        }
        Ok(CollectOutcome::Done(report))
    }
}

const LEGACY_V1_DIRS: &[&str] = &["blobs", "units", "tmp", "lto", "quarantine", "llvm-only", "eager"];
const LEGACY_V1_MARKERS: &[&str] = &["blobs", "units"];
const LEGACY_V1_STATS_LOG: &str = "stats.log";
const MAX_LEGACY_DEPTH: usize = 16;
/// How long a legacy `v1/` entry is kept after it last changed, whatever
/// the `gc` options: an older Forge still running may be writing it.
const LEGACY_V1_GRACE: Duration = Duration::from_secs(60 * 60);

/// Whether a legacy `v1/` entry last modified at `mtime` is past
/// [`LEGACY_V1_GRACE`]. A time ahead of the clock is not.
fn legacy_v1_expired(mtime: Option<SystemTime>, now: SystemTime) -> bool {
    mtime.and_then(|t| now.duration_since(t).ok()).is_some_and(|age| age >= LEGACY_V1_GRACE)
}

fn is_real_dir(path: &Path) -> bool {
    fs::symlink_metadata(path).is_ok_and(|md| md.is_dir())
}

/// Whether `legacy` is Forge's `v1/` layout: a real directory with a real
/// `blobs/` or `units/` directory in it.
fn is_legacy_v1(legacy: &Path) -> bool {
    is_real_dir(legacy) && LEGACY_V1_MARKERS.iter().any(|marker| is_real_dir(&legacy.join(marker)))
}

/// The bytes in the regular files of Forge's legacy `v1/` layout at
/// `legacy`: its known directories and `stats.log`. Links and junctions are
/// neither followed nor counted.
fn legacy_v1_bytes(legacy: &Path) -> u64 {
    fn regular_bytes(path: &Path, depth: usize) -> u64 {
        let Ok(md) = fs::symlink_metadata(path) else { return 0 };
        if md.is_file() {
            return md.len();
        }
        if !md.is_dir() || depth > MAX_LEGACY_DEPTH {
            return 0;
        }
        read_dir_entries(path).iter().map(|entry| regular_bytes(&entry.path(), depth + 1)).sum()
    }
    if !is_legacy_v1(legacy) {
        return 0;
    }
    LEGACY_V1_DIRS.iter().chain([&LEGACY_V1_STATS_LOG]).map(|name| regular_bytes(&legacy.join(name), 1)).sum()
}

/// Removes what Forge's legacy `v1/` layout at `legacy` holds (its known
/// directories and `stats.log`), every file and link that has not changed
/// for [`LEGACY_V1_GRACE`], then the directories left empty, `legacy`
/// included. Never follows a link or a junction: one is removed itself.
#[cfg(unix)]
fn gc_legacy_v1(legacy: &Path, now: SystemTime, report: &mut GcReport) {
    use std::ffi::{CStr, CString};
    use std::os::fd::{AsRawFd, FromRawFd, IntoRawFd, OwnedFd};
    use std::os::unix::ffi::OsStrExt;

    fn open_dir_nofollow(path: &Path) -> Option<OwnedFd> {
        let cpath = CString::new(path.as_os_str().as_bytes()).ok()?;
        let flags = libc::O_RDONLY | libc::O_DIRECTORY | libc::O_NOFOLLOW | libc::O_CLOEXEC;
        // SAFETY: `cpath` is a valid NUL-terminated path.
        let fd = unsafe { libc::open(cpath.as_ptr(), flags) };
        if fd < 0 {
            return None;
        }
        // SAFETY: `fd` is a newly opened valid file descriptor.
        Some(unsafe { OwnedFd::from_raw_fd(fd) })
    }

    fn openat_dir_nofollow(dirfd: libc::c_int, name: &CStr) -> Option<OwnedFd> {
        let flags = libc::O_RDONLY | libc::O_DIRECTORY | libc::O_NOFOLLOW | libc::O_CLOEXEC;
        // SAFETY: `dirfd` is an open directory fd and `name` is NUL-terminated.
        let fd = unsafe { libc::openat(dirfd, name.as_ptr(), flags) };
        if fd < 0 {
            return None;
        }
        // SAFETY: `fd` is a newly opened valid file descriptor.
        Some(unsafe { OwnedFd::from_raw_fd(fd) })
    }

    fn fstatat_nofollow(dirfd: libc::c_int, name: &CStr) -> Option<libc::stat> {
        let mut st = std::mem::MaybeUninit::<libc::stat>::uninit();
        // SAFETY: `dirfd` is open, `name` is NUL-terminated, `st` is valid for writes.
        let rc = unsafe { libc::fstatat(dirfd, name.as_ptr(), st.as_mut_ptr(), libc::AT_SYMLINK_NOFOLLOW) };
        if rc != 0 {
            return None;
        }
        // SAFETY: `fstatat` initialized `st` on success.
        Some(unsafe { st.assume_init() })
    }

    fn stat_mtime(st: &libc::stat) -> Option<SystemTime> {
        let secs = u64::try_from(st.st_mtime).ok()?;
        let nanos = u32::try_from(st.st_mtime_nsec).ok()?;
        Some(UNIX_EPOCH + Duration::new(secs, nanos))
    }

    fn stat_size(st: &libc::stat) -> u64 {
        u64::try_from(st.st_size).unwrap_or(0)
    }

    /// Sweeps the entry `name` of the directory `dfd`: a directory is swept
    /// and then removed if empty; anything else is removed once expired.
    fn sweep_entry(dfd: libc::c_int, name: &CStr, now: SystemTime, depth: usize, report: &mut GcReport) {
        let Some(st) = fstatat_nofollow(dfd, name) else { return };
        let kind = st.st_mode & libc::S_IFMT;
        if kind == libc::S_IFDIR {
            if let Some(child_fd) = openat_dir_nofollow(dfd, name) {
                sweep_dirfd(child_fd, now, depth + 1, report);
                // SAFETY: `dfd` is open and `name` is NUL-terminated.
                unsafe { libc::unlinkat(dfd, name.as_ptr(), libc::AT_REMOVEDIR) };
            }
        } else if legacy_v1_expired(stat_mtime(&st), now)
            // SAFETY: `dfd` is open and `name` is NUL-terminated.
            && unsafe { libc::unlinkat(dfd, name.as_ptr(), 0) } == 0
            && kind == libc::S_IFREG
        {
            report.bytes_freed += stat_size(&st);
        }
    }

    fn sweep_dirfd(fd: OwnedFd, now: SystemTime, depth: usize, report: &mut GcReport) {
        if depth > MAX_LEGACY_DEPTH {
            return;
        }
        let raw = fd.into_raw_fd();
        // SAFETY: `raw` is a valid open directory fd; `fdopendir` takes ownership on success.
        let dir = unsafe { libc::fdopendir(raw) };
        if dir.is_null() {
            // SAFETY: `fdopendir` failed, so we still own `raw` and must close it.
            unsafe { libc::close(raw) };
            return;
        }
        struct DirGuard(*mut libc::DIR);
        impl Drop for DirGuard {
            fn drop(&mut self) {
                // SAFETY: `self.0` is a valid `DIR*` from `fdopendir`.
                unsafe { libc::closedir(self.0) };
            }
        }
        let guard = DirGuard(dir);
        // SAFETY: `guard.0` is a valid `DIR*`.
        let dfd = unsafe { libc::dirfd(guard.0) };
        if dfd < 0 {
            return;
        }

        // Collect entry names before mutating the directory.
        let mut names = Vec::new();
        loop {
            // SAFETY: `guard.0` is a valid `DIR*` used exclusively on this thread.
            let ent = unsafe { libc::readdir(guard.0) };
            if ent.is_null() {
                break;
            }
            // SAFETY: `d_name` is a NUL-terminated C string inside `dirent`.
            let name = unsafe { CStr::from_ptr((*ent).d_name.as_ptr()) };
            if matches!(name.to_bytes(), b"." | b"..") {
                continue;
            }
            names.push(name.to_owned());
        }

        for name in names {
            sweep_entry(dfd, &name, now, depth, report);
        }
    }

    // Open `<root>/v1` without following a symlink; skip if missing, not a dir, or a symlink.
    let Some(v1_fd) = open_dir_nofollow(legacy) else {
        return;
    };
    let dfd = v1_fd.as_raw_fd();

    // Only touch `<root>/v1` if it actually has Forge's `blobs/` or `units/` as a real directory.
    let is_forge_v1 = LEGACY_V1_MARKERS.iter().any(|&marker| {
        CString::new(marker)
            .ok()
            .and_then(|c| fstatat_nofollow(dfd, &c))
            .is_some_and(|st| (st.st_mode & libc::S_IFMT) == libc::S_IFDIR)
    });
    if !is_forge_v1 {
        return;
    }

    // Only operate on Forge's known `v1` entries.
    for &name in LEGACY_V1_DIRS.iter().chain([&LEGACY_V1_STATS_LOG]) {
        let Ok(name) = CString::new(name) else { continue };
        sweep_entry(dfd, &name, now, 0, report);
    }

    drop(v1_fd);
    // Remove `<root>/v1` only if empty.
    let _ = fs::remove_dir(legacy);
}

/// The [`gc_legacy_v1`] of Unix, with paths: `symlink_metadata` reports a
/// junction as a link, never as a directory.
#[cfg(not(unix))]
fn gc_legacy_v1(legacy: &Path, now: SystemTime, report: &mut GcReport) {
    fn sweep_entry(path: &Path, now: SystemTime, depth: usize, report: &mut GcReport) {
        let Ok(md) = fs::symlink_metadata(path) else { return };
        if md.is_dir() {
            if depth < MAX_LEGACY_DEPTH {
                for entry in read_dir_entries(path) {
                    sweep_entry(&entry.path(), now, depth + 1, report);
                }
            }
            let _ = fs::remove_dir(path);
        } else if legacy_v1_expired(md.modified().ok(), now) {
            if md.is_file() {
                if fs::remove_file(path).is_ok() {
                    report.bytes_freed += md.len();
                }
            } else {
                // A link to a file or a directory, or a junction: the link goes.
                let _ = fs::remove_file(path).or_else(|_| fs::remove_dir(path));
            }
        }
    }

    if !is_legacy_v1(legacy) {
        return;
    }
    for name in LEGACY_V1_DIRS.iter().chain([&LEGACY_V1_STATS_LOG]) {
        sweep_entry(&legacy.join(name), now, 0, report);
    }
    let _ = fs::remove_dir(legacy);
}

fn read_dir_entries(dir: &Path) -> Vec<fs::DirEntry> {
    fs::read_dir(dir).map(|rd| rd.flatten().collect()).unwrap_or_default()
}

/// The entries of `dir`, or the first error met listing them.
fn list_dir(dir: &Path) -> io::Result<Vec<fs::DirEntry>> {
    fs::read_dir(dir)?.collect()
}

// The configured store is the root. Its inventory and GC must not descend
// through directory links (including Windows junctions) inside the store.
fn root_entries(dir: &Path) -> Vec<fs::DirEntry> {
    if fs::symlink_metadata(dir).is_ok_and(|m| m.is_dir()) {
        read_dir_entries(dir)
    } else {
        Vec::new()
    }
}

fn is_directory(entry: &fs::DirEntry) -> bool {
    entry.file_type().is_ok_and(|t| t.is_dir())
}

/// How long `gc` leaves a unit report in `tmp` to the build that made it.
const UNIT_REPORT_GRACE: Duration = Duration::from_secs(60 * 60);

/// A `unit-<id>.report` file of `tmp` changed less than
/// [`UNIT_REPORT_GRACE`] ago: its rustc may still be running.
fn is_recent_unit_report(entry: &fs::DirEntry, now: SystemTime) -> bool {
    let name = entry.file_name();
    let Some(name) = name.to_str() else { return false };
    name.starts_with("unit-")
        && name.ends_with(".report")
        && entry.metadata().is_ok_and(|md| md.is_file() && md.modified().is_ok_and(|t| now.duration_since(t).unwrap_or(Duration::ZERO) < UNIT_REPORT_GRACE))
}

fn child_entries(entry: fs::DirEntry) -> Vec<fs::DirEntry> {
    if is_directory(&entry) { read_dir_entries(&entry.path()) } else { Vec::new() }
}

fn shard_entries(root: &Path) -> impl Iterator<Item = fs::DirEntry> + use<> {
    root_entries(root).into_iter().flat_map(child_entries)
}

// On Windows the directory enumeration already supplies regular file sizes.
// Preserve the existing accounting for links. Eviction reads live timestamps.
fn entry_size(entry: &fs::DirEntry) -> Option<u64> {
    let md = entry.metadata().ok()?;
    let md = if md.is_symlink() { fs::metadata(entry.path()).ok()? } else { md };
    md.is_file().then_some(md.len())
}

/// The size of a key record: a regular file. A link is never followed: it
/// is not a record, whatever it points to.
fn record_size(entry: &fs::DirEntry) -> Option<u64> {
    let md = entry.metadata().ok()?;
    md.is_file().then_some(md.len())
}

fn cache_file(entry: fs::DirEntry) -> Option<(PathBuf, u64, SystemTime)> {
    let path = entry.path();
    let md = fs::metadata(&path).ok()?;
    md.is_file().then(|| (path, md.len(), md.modified().unwrap_or(UNIX_EPOCH)))
}

pub fn forge_home() -> PathBuf {
    if let Some(h) = std::env::var_os("FORGE_HOME") {
        return PathBuf::from(h);
    }
    std::env::home_dir().unwrap_or_else(std::env::temp_dir).join(".forge")
}

#[derive(Default, Debug)]
pub struct Status {
    pub units: u64,
    /// Unit manifests, and the incremental records stored with them.
    pub manifest_bytes: u64,
    pub blobs: u64,
    pub blob_bytes: u64,
    /// Cold unshared blobs stored compressed at rest (`<blake3>.zst`), included
    /// in `blobs` and `blob_bytes`.
    pub compressed_blobs: u64,
    pub compressed_blob_bytes: u64,
    /// Cached workspace incremental sessions (`v2/incr/`) and zstd pack
    /// bytes (`v2/incr-packs/`).
    pub incr_sessions: u64,
    pub incr_bytes: u64,
    /// Cached passing test verdicts (`v2/test-verdicts/`).
    pub test_verdicts: u64,
    pub test_verdict_bytes: u64,
    /// What verification moved to `quarantine/` (see [`Store::quarantine`]).
    pub quarantine_bytes: u64,
    /// Files of an older Forge's `v1/` layout beside `v2/`, which `gc`
    /// reclaims whatever the budget: not in [`Status::bytes`].
    pub legacy_bytes: u64,
    pub hits: u64,
    pub hit_bytes_cloned: u64,
    pub hit_bytes_hardlinked: u64,
    pub hit_bytes_copied: u64,
    pub hit_ms: u64,
    pub puts: u64,
    pub put_bytes_cloned: u64,
    pub s3_hits: u64,
    pub s3_hit_bytes: u64,
    pub s3_misses: u64,
    pub s3_puts: u64,
    pub s3_put_bytes: u64,
    pub s3_errors: u64,
    /// Compiled units whose optimized code came from the backend's records
    /// (not counted in `hits`).
    pub backend_reuses: u64,
}

impl Status {
    /// What `gc --max-size` (and `store.max_size`) holds to its budget.
    pub fn bytes(&self) -> u64 {
        self.manifest_bytes + self.blob_bytes + self.incr_bytes + self.quarantine_bytes + self.test_verdict_bytes
    }
}

/// Summary of a dedicated incremental LRU collection ([`Store::gc_incremental`]).
#[derive(Default, Debug, Clone, Copy, PartialEq, Eq)]
pub struct IncrGcReport {
    pub sessions_removed: u64,
    pub sessions_kept: u64,
    pub packs_removed: u64,
    pub bytes_freed: u64,
    pub bytes_left: u64,
}

/// The least time between two automatic collections of a store (see
/// [`Store::auto_gc`]): back-to-back builds (`forge build && forge test`)
/// neither walk the store again nor take its lock from the next one.
pub const AUTO_GC_INTERVAL: Duration = Duration::from_secs(5 * 60);

/// What an automatic collection brings a store above `store.max_size` down
/// to: 90% of it, so the builds that follow store their units without
/// pushing it over again at once.
pub fn auto_gc_target(max: u64) -> u64 {
    max - max / 10
}

/// Outcome of [`Store::collect`].
enum CollectOutcome {
    Done(GcReport),
    Busy(&'static str),
}

/// Outcome of [`Store::promote_compressed_blob`].
#[derive(Clone, Copy, PartialEq, Eq)]
enum PromoteResult {
    /// Raw `<sha>` is now present on disk.
    Promoted,
    /// `<sha>.zst` exists, but `gc` currently holds the exclusive store lock.
    GcBusy,
    /// Neither `<sha>` nor `<sha>.zst` exists.
    NotFound,
}

/// Whether [`Store::open_private_file`] creates the file.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Create {
    No,
    IfMissing,
    /// Fails with `AlreadyExists` when it is there.
    New,
}

/// What [`Store::auto_gc`] did.
#[derive(Debug, PartialEq, Eq)]
pub enum AutoGc {
    /// One started less than [`AUTO_GC_INTERVAL`] ago.
    NotDue,
    /// The store is within `store.max_size`.
    WithinBudget,
    /// A build was storing a unit, or another `gc` ran: the next build tries again.
    Busy,
    /// Brought down to [`auto_gc_target`].
    Collected,
}

pub struct GcOpts {
    pub older_than: Option<Duration>,
    pub max_bytes: Option<u64>,
    pub all: bool,
}

/// What [`Store::verify`] found.
#[derive(Default, Debug)]
pub struct VerifyReport {
    pub blobs_ok: u64,
    pub blobs_bad: u64,
    pub units_ok: u64,
    pub units_bad: u64,
    /// Problems moved to the quarantine.
    pub quarantined: u64,
    /// Problems that were gone (removed concurrently) before they could be moved.
    pub vanished: u64,
    /// Problems left in place: entries that could not be read or moved.
    pub not_moved: u64,

    /// One line per damaged, tampered or unexpected entry.
    pub problems: Vec<String>,
}

#[derive(Default, Debug)]
pub struct GcReport {
    pub units_removed: u64,
    pub units_kept: u64,
    pub blobs_removed: u64,
    pub blobs_compressed: u64,
    pub bytes_freed: u64,
    pub bytes_compressed_saved: u64,
    /// Logical bytes in manifests, ordinary blobs (raw and compressed),
    /// whole-program objects and quarantined files after collection.
    pub bytes_left: u64,
}

pub fn human(bytes: u64) -> String {
    let b = bytes as f64;
    // The unit follows what is printed (one decimal in kB and MB): a size
    // that would read as a full "1000.0" of one unit is the next one, so
    // 999_999 bytes is "1.0 MB", not "1000.0 kB".
    let prints_full_unit = |v: f64| format!("{v:.1}") == "1000.0";
    if b >= 1e9 || prints_full_unit(b / 1e6) {
        format!("{:.2} GB", b / 1e9)
    } else if b >= 1e6 || prints_full_unit(b / 1e3) {
        format!("{:.1} MB", b / 1e6)
    } else if b >= 1e3 {
        format!("{:.1} kB", b / 1e3)
    } else {
        format!("{bytes} B")
    }
}

#[cfg(test)]
pub(crate) fn test_dir(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("forge-tool-test-{}-{name}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    dir
}

/// A [`test_dir`] on another filesystem than those, or none if this
/// system has no other to write to.
#[cfg(all(test, target_os = "linux"))]
pub(crate) fn test_dir_elsewhere(name: &str) -> Option<PathBuf> {
    let shm = Path::new("/dev/shm");
    if fs::metadata(shm).ok()?.dev() == fs::metadata(std::env::temp_dir()).ok()?.dev() {
        return None;
    }
    let dir = shm.join(format!("forge-tool-test-{}-{name}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).ok()?;
    Some(dir)
}

/// A [`test_dir`] next to the test executable: on a disk, where [`test_dir`]
/// often is in memory.
#[cfg(all(test, target_os = "linux"))]
pub(crate) fn test_dir_on_disk(name: &str) -> PathBuf {
    let exe = std::env::current_exe().unwrap();
    let dir = exe.parent().unwrap().join(format!("forge-tool-test-{}-{name}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    dir
}

/// Two new subvolumes of one btrfs filesystem, in a [`test_dir`]. None if
/// those are on another one: set `TMPDIR` to a btrfs to run such a test.
#[cfg(all(test, target_os = "linux"))]
pub(crate) fn test_subvolumes(name: &str) -> Option<[PathBuf; 2]> {
    use std::os::fd::AsRawFd;
    /// `struct btrfs_ioctl_vol_args`.
    #[repr(C)]
    struct VolArgs {
        fd: i64,
        name: [u8; 4088],
    }
    const BTRFS_IOC_SUBVOL_CREATE: u32 = 0x5000_940E;
    let dir = test_dir(name);
    let parent = fs::File::open(&dir).unwrap();
    let created = ["one", "two"].map(|name| {
        let mut args = VolArgs { fd: 0, name: [0; 4088] };
        args.name[..name.len()].copy_from_slice(name.as_bytes());
        // SAFETY: `args` is what the request reads, and its name ends in a NUL.
        let result = unsafe { libc::ioctl(parent.as_raw_fd(), BTRFS_IOC_SUBVOL_CREATE as libc::Ioctl, &raw const args) };
        (result == 0).then(|| dir.join(name))
    });
    match created {
        [Some(one), Some(two)] => Some([one, two]),
        _ => {
            let _ = fs::remove_dir_all(&dir);
            None
        }
    }
}

/// From now on files of `from` clone into `to` for this process, or do not,
/// whatever their filesystems say: `test_dir`s are rarely on a btrfs.
#[cfg(all(test, target_os = "linux"))]
pub(crate) fn assume_reflinks(from: &Path, to: &Path, supported: bool) {
    let ((_, from), (_, to)) = nearest_existing(from).zip(nearest_existing(to)).unwrap();
    reflink_cache::set(from, to, supported);
}

#[cfg(test)]
mod tests {
    use super::*;

    fn materialize(store: &Store, sha: &str, dest: &Path, exec: bool) -> io::Result<Method> {
        let size = fs::metadata(store.blob_path(sha))?.len();
        let output = Output { rel: String::new(), sha: sha.to_owned(), size, exec };
        store.stage_output(&output, dest.to_owned(), &mut Vec::new())?.publish().map(|(_, method)| method)
    }

    fn put(store: &Store, dir: &Path, k1: &str, k2: &str, name: &str, content: &[u8]) -> Manifest {
        let file = dir.join(name);
        fs::write(&file, content).unwrap();
        let sha = hash::hex_of(content);
        store.ingest_file(&file, &sha).unwrap();
        let m = Manifest {
            crate_name: name.to_string(),
            created: now_secs(),
            compile_ms: 12,
            final_link: false,
            inputs: vec![("src/a b.rs".into(), hash::hex_of(b"x"))],
            env: vec![("A".into(), Some("tab\there\\n".into())), ("B".into(), None)],
            outputs: vec![Output { rel: name.to_string(), sha, size: content.len() as u64, exec: false }],
            depinfo: None,
            stderr: store.ingest_bytes(b"warning\n").unwrap(),
            stdout: String::new(),
        };
        store.write_manifest(k1, k2, &m).unwrap();
        m
    }

    #[test]
    fn manifest_round_trips() {
        let dir = test_dir("manifest");
        let store = Store::open(&dir.join("store")).unwrap();
        let m = put(&store, &dir, &"a".repeat(64), &"b".repeat(64), "libx.rlib", b"hello");
        assert_eq!(Manifest::parse(&m.to_text()), Some(m.clone()));
        let mut multiline = m.clone();
        multiline.env.push(("STAMP".into(), Some("part\\\nend".into())));
        let current = multiline.to_text();
        assert_eq!(Manifest::parse(&current), Some(multiline));
        assert!(Manifest::parse(&current.replace("env-multiline\t", "env\t")).is_none());
        assert_eq!(store.manifests(&"a".repeat(64)).collect::<Vec<_>>(), vec![(store.unit_dir(&"a".repeat(64)).join("b".repeat(64)), m.clone())]);
        // A truncated manifest (interrupted write) is not a manifest.
        let text = m.to_text();
        assert_eq!(Manifest::parse(&text[..text.len() - 5]), None);
        assert_eq!(Manifest::parse(""), None);
        let invalid = format!("aé{}", "0".repeat(61));
        assert_eq!(invalid.len(), 64);
        assert!(Manifest::parse(&text.replace(&m.outputs[0].sha, &invalid)).is_none());
        assert!(Manifest::parse(&text.replace(&m.stderr, &"/".repeat(64))).is_none());
        assert!(Manifest::parse(&text.replace("stdout\t\n", "stdout\tnot-a-digest\n")).is_none());
        // A replay reference is a blob name or inline hex: one no decoder can
        // read is not a manifest either.
        let inline = store.ingest_replay(b"warning\n").unwrap();
        assert!(Manifest::parse(&text.replace(&m.stderr, &inline)).is_some());
        for bad in ["zzzzzzzz", "0123abcg", "aaaa:aaa"] {
            let broken = text.replace(&m.stderr, &format!("lz4:{}:{bad}", "d".repeat(64)));
            assert_eq!(Manifest::parse(&broken), None, "{bad}");
        }
        let _ = fs::remove_dir_all(&dir);
    }

    /// Only a final link's manifest carries the mark, so a library's reads as
    /// it did before the mark, and one without it, as every older forge wrote
    /// them, is a library, whatever it holds.
    #[test]
    fn only_final_links_are_marked_and_older_manifests_are_libraries() {
        let (sha, stderr) = (hash::hex_of(b"program"), "c".repeat(64));
        let older = format!(
            "forge-manifest\t2\ncrate\tapp\ncreated\t7\nms\t12\nin\t{sha}\tsrc/main.rs\nout\t{sha}\t7\t1\tapp-0123\nstderr\t{stderr}\nstdout\t\nend\n"
        );
        let parsed = Manifest::parse(&older).unwrap();
        assert!(!parsed.final_link);
        assert_eq!(parsed.to_text(), older);
        let marked = Manifest { final_link: true, ..parsed };
        let text = marked.to_text();
        assert_eq!(text, older.replace("ms\t12\n", "ms\t12\nfinal-link\n"));
        assert_eq!(Manifest::parse(&text), Some(marked));
        assert!(Manifest::parse(&text.replace("final-link\n", "final-link\t1\n")).is_none());
    }

    #[test]
    fn store_keys_and_blob_names_must_be_blake3_hex() {
        let dir = test_dir("store-keys");
        let store = Store::open(&dir.join("store")).unwrap();
        let m = put(&store, &dir, &"a".repeat(64), &"b".repeat(64), "lib", b"bytes");
        let k = "c".repeat(64);
        for bad in ["", "a", "..", "../../../../etc/passwd", "ab/../../x", &"A".repeat(64), &format!("{}/", "a".repeat(63))] {
            assert_eq!(store.write_manifest(bad, &k, &m).unwrap_err().kind(), io::ErrorKind::InvalidInput, "{bad:?}");
            assert_eq!(store.write_manifest(&k, bad, &m).unwrap_err().kind(), io::ErrorKind::InvalidInput, "{bad:?}");
            assert!(store.manifests(bad).next().is_none());
            assert!(store.read_blob(bad).is_err());
            assert!(store.ingest_file(&dir.join("lib"), bad).is_err());
            // Never a path out of the store's shards, and never a panic.
            assert!(store.blob_path(bad).starts_with(store.root.join("blobs/invalid")));
        }
        assert!(!dir.join("etc").exists() && !dir.join("x").exists());

        // A file that no longer matches the hash it was ingested under (it
        // changed after hashing) is refused, not stored under that name.
        let stale = hash::hex_of(b"before");
        fs::write(dir.join("changed"), b"after").unwrap();
        assert_eq!(store.ingest_file(&dir.join("changed"), &stale).unwrap_err().kind(), io::ErrorKind::InvalidData);
        assert!(!store.blob_path(&stale).exists());
        fs::remove_dir_all(dir).unwrap();
    }

    #[cfg(unix)]
    #[test]
    fn store_directories_and_files_are_private() {
        let dir = test_dir("store-private");
        let mode = |p: &Path| fs::symlink_metadata(p).unwrap().permissions().mode() & 0o777;
        // An existing (shared) parent keeps its mode.
        fs::set_permissions(&dir, fs::Permissions::from_mode(0o755)).unwrap();
        let root = dir.join("home/store");
        let store = Store::open(&root).unwrap();
        assert_eq!(mode(&dir), 0o755);
        for d in [dir.join("home"), root.clone(), root.join("v2"), root.join("v2/blobs"), root.join("v2/units"), root.join("v2/tmp")] {
            assert_eq!(mode(&d), 0o700, "{}", d.display());
        }
        let m = put(&store, &dir, &"a".repeat(64), &"b".repeat(64), "lib", b"bytes");
        let manifest = store.unit_dir(&"a".repeat(64)).join("b".repeat(64));
        assert_eq!(mode(&manifest), 0o600);
        assert_eq!(mode(manifest.parent().unwrap()), 0o700);
        assert_eq!(mode(store.blob_path(&m.outputs[0].sha).parent().unwrap()), 0o700);
        store.log_stat("hit", 1, 1, Method::Copy);
        assert_eq!(mode(&root.join("v2/stats.log")), 0o600);
        fs::remove_dir_all(dir).unwrap();
    }

    #[cfg(unix)]
    #[test]
    fn store_entries_that_are_links_are_not_followed() {
        let dir = test_dir("store-links");
        let store = Store::open(&dir.join("store")).unwrap();
        let k1 = "a".repeat(64);
        let m = put(&store, &dir, &k1, &"b".repeat(64), "lib", b"real bytes");
        let sha = &m.outputs[0].sha;
        // A link to a file with the right contents is still not a blob.
        let elsewhere = dir.join("elsewhere");
        fs::write(&elsewhere, b"real bytes").unwrap();
        let blob = store.blob_path(sha);
        fs::remove_file(&blob).unwrap();
        std::os::unix::fs::symlink(&elsewhere, &blob).unwrap();
        assert_eq!(store.read_blob(sha).unwrap_err().kind(), io::ErrorKind::InvalidData);
        assert!(materialize(&store, sha, &dir.join("out"), false).is_err());
        assert!(!dir.join("out").exists());
        // Writing never goes through a link either: the blob is replaced.
        store.ingest_file(&dir.join("lib"), sha).unwrap();
        assert!(fs::symlink_metadata(&blob).unwrap().is_file());
        assert_eq!(fs::read(&elsewhere).unwrap(), b"real bytes");
        // A manifest that is a link is not read.
        let manifest = store.unit_dir(&k1).join("c".repeat(64));
        let planted = dir.join("planted");
        fs::write(&planted, m.to_text()).unwrap();
        std::os::unix::fs::symlink(&planted, &manifest).unwrap();
        assert_eq!(store.manifests(&k1).count(), 1);
        // A temporary path squatted by a link makes the write fail, not follow it.
        let victim = dir.join("victim");
        fs::write(&victim, b"keep").unwrap();
        let squatted = dir.join("squatted");
        std::os::unix::fs::symlink(&victim, &squatted).unwrap();
        assert_eq!(copy_new(&elsewhere, &squatted).unwrap_err().kind(), io::ErrorKind::AlreadyExists);
        assert_eq!(create_private_file(&squatted).unwrap_err().kind(), io::ErrorKind::AlreadyExists);
        assert_eq!(fs::read(&victim).unwrap(), b"keep");
        fs::remove_dir_all(dir).unwrap();
    }

    /// Every directory of the layout is checked: a shard, a unit directory,
    /// `tmp`, the quarantine or `v1` itself that is a link never leads a
    /// read, a write or a move out of the store.
    #[cfg(unix)]
    #[test]
    fn store_directories_that_are_links_are_not_followed() {
        use std::os::unix::fs::symlink;
        let dir = test_dir("store-dir-links");
        let store = Store::open(&dir.join("store")).unwrap();
        let k1 = "a".repeat(64);
        let m = put(&store, &dir, &k1, &"b".repeat(64), "lib", b"real bytes");
        let sha = m.outputs[0].sha.clone();
        let outside = dir.join("outside");
        fs::create_dir(&outside).unwrap();
        let empty = |d: &Path| fs::read_dir(d).unwrap().count() == 0;
        // Swaps the store directory `d` for a link to a copy of it outside.
        let relink = |d: &Path, name: &str| -> PathBuf {
            let moved = outside.join(name);
            fs::rename(d, &moved).unwrap();
            symlink(&moved, d).unwrap();
            moved
        };

        // A blob shard.
        let shard = store.blob_path(&sha).parent().unwrap().to_path_buf();
        let moved = relink(&shard, "blob-shard");
        assert_eq!(store.read_blob(&sha).unwrap_err().kind(), io::ErrorKind::InvalidData);
        let output = Output { rel: String::new(), sha: sha.clone(), size: 10, exec: false };
        assert!(store.stage_output(&output, dir.join("out"), &mut Vec::new()).is_err());
        assert!(!dir.join("out").exists());
        assert!(store.ingest_file(&dir.join("lib"), &sha).is_err());
        let before = fs::read_dir(&moved).unwrap().count();
        // A new blob whose shard is a link is not written through it.
        let other_shard = store.blob_path(&hash::hex_of(b"other")).parent().unwrap().to_path_buf();
        if other_shard != shard {
            fs::create_dir(&other_shard).unwrap();
            let moved_other = relink(&other_shard, "other-shard");
            assert!(store.ingest_bytes(b"other").is_err());
            assert!(empty(&moved_other));
        }
        assert_eq!(fs::read_dir(&moved).unwrap().count(), before);

        // A unit shard and a unit directory.
        let unit = store.unit_dir(&k1);
        let unit_shard = unit.parent().unwrap().to_path_buf();
        let moved = relink(&unit_shard, "unit-shard");
        assert_eq!(store.manifests(&k1).count(), 0);
        assert!(store.write_manifest(&k1, &"c".repeat(64), &m).is_err());
        assert!(!moved.join(&k1).join("c".repeat(64)).exists());
        fs::remove_file(&unit_shard).unwrap();
        fs::create_dir(&unit_shard).unwrap();
        symlink(moved.join(&k1), &unit).unwrap();
        assert_eq!(store.manifests(&k1).count(), 0);
        assert!(store.write_manifest(&k1, &"c".repeat(64), &m).is_err());

        // The staging directory.
        let tmp = relink(&store.root.join("tmp"), "tmp");
        assert!(store.ingest_bytes(b"staged elsewhere?").is_err());
        assert!(store.check_writable().is_err());
        assert!(empty(&tmp));

        // The quarantine: nothing is moved into it, and verify says so.
        let quarantine = outside.join("quarantine");
        fs::create_dir(&quarantine).unwrap();
        symlink(&quarantine, store.quarantine_dir()).unwrap();
        let stray = store.root.join("blobs/zz");
        fs::create_dir(&stray).unwrap();
        assert!(store.quarantine(&stray).is_err());
        let report = store.verify(false);
        assert_eq!(report.quarantined, 0, "{:?}", report.problems);
        assert!(report.not_moved > 0, "{:?}", report.problems);
        assert!(stray.exists() && empty(&quarantine));

        // `v2` itself.
        let other_root = dir.join("store2");
        fs::create_dir(&other_root).unwrap();
        symlink(&store.root, other_root.join("v2")).unwrap();
        let linked = Store::new(&other_root);
        assert!(linked.read_blob(&sha).is_err());
        assert_eq!(linked.manifests(&k1).count(), 0);
        let report = linked.verify(true);
        assert!(report.problems.iter().any(|p| p.contains("not a directory of the store")), "{:?}", report.problems);
        fs::remove_dir_all(dir).unwrap();
    }

    /// A FIFO where a blob belongs neither hangs a restore nor a copy.
    #[cfg(unix)]
    #[test]
    fn a_fifo_in_a_blob_slot_does_not_hang() {
        use std::os::unix::ffi::OsStrExt as _;
        use std::sync::mpsc;
        let dir = test_dir("store-fifo");
        let store = Store::open(&dir.join("store")).unwrap();
        let sha = store.ingest_bytes(b"fifo test").unwrap();
        let blob = store.blob_path(&sha);
        fs::remove_file(&blob).unwrap();
        let lock = store.root.join("gc.lock");
        for fifo in [&blob, &lock] {
            let c = std::ffi::CString::new(fifo.as_os_str().as_bytes()).unwrap();
            // SAFETY: `c` is a valid NUL-terminated path.
            assert_eq!(unsafe { libc::mkfifo(c.as_ptr(), 0o600) }, 0);
        }
        let (tx, rx) = mpsc::channel();
        let (out, copy) = (dir.join("out"), dir.join("copy"));
        let worker = {
            let (root, blob, out, copy) = (dir.join("store"), blob.clone(), out.clone(), copy.clone());
            std::thread::spawn(move || {
                let store = Store::new(&root);
                let output = Output { rel: String::new(), sha, size: 9, exec: false };
                let staged = store.stage_output(&output, out, &mut Vec::new()).map(drop);
                let opened = open_regular(&blob).map(drop);
                let copied = copy_new(&blob, &copy).map(drop);
                let locked = store.write_lock().map(drop);
                tx.send((staged.is_err(), opened.unwrap_err().kind(), copied.unwrap_err().kind(), locked.unwrap_err().kind())).unwrap();
            })
        };
        let result = rx.recv_timeout(Duration::from_secs(10));
        if result.is_err() {
            // Unblock the stuck open before failing.
            for fifo in [&blob, &lock] {
                let _ = std::os::unix::fs::OpenOptionsExt::custom_flags(fs::File::options().write(true), libc::O_NONBLOCK).open(fifo);
            }
            panic!("reading a FIFO in the store hung");
        }
        worker.join().unwrap();
        let invalid = io::ErrorKind::InvalidData;
        assert_eq!(result.unwrap(), (true, invalid, invalid, invalid));
        assert!(!out.exists() && !copy.exists());
        fs::remove_dir_all(dir).unwrap();
    }

    /// A FIFO where a manifest belongs does not hang `touch`.
    #[cfg(unix)]
    #[test]
    fn a_fifo_at_a_manifest_does_not_hang() {
        use std::os::unix::ffi::OsStrExt as _;
        use std::sync::mpsc;
        let dir = test_dir("store-touch-fifo");
        let store = Store::open(&dir.join("store")).unwrap();
        let manifest = store.unit_dir(&"a".repeat(64)).join("b".repeat(64));
        fs::create_dir_all(manifest.parent().unwrap()).unwrap();
        let c = std::ffi::CString::new(manifest.as_os_str().as_bytes()).unwrap();
        // SAFETY: `c` is a valid NUL-terminated path.
        assert_eq!(unsafe { libc::mkfifo(c.as_ptr(), 0o600) }, 0);
        let (tx, rx) = mpsc::channel();
        let worker = {
            let (root, manifest) = (dir.join("store"), manifest.clone());
            std::thread::spawn(move || {
                Store::new(&root).touch(&manifest);
                tx.send(()).unwrap();
            })
        };
        let result = rx.recv_timeout(Duration::from_secs(10));
        if result.is_err() {
            // Unblock the stuck open before failing.
            let _reader = std::os::unix::fs::OpenOptionsExt::custom_flags(fs::File::options().read(true), libc::O_NONBLOCK).open(&manifest);
            let _ = rx.recv_timeout(Duration::from_secs(10));
            panic!("touching a FIFO in the store hung");
        }
        worker.join().unwrap();
        // A regular manifest is still touched.
        let regular = store.unit_dir(&"c".repeat(64)).join("d".repeat(64));
        fs::create_dir_all(regular.parent().unwrap()).unwrap();
        fs::write(&regular, b"manifest").unwrap();
        fs::File::options().write(true).open(&regular).unwrap().set_modified(UNIX_EPOCH).unwrap();
        store.touch(&regular);
        assert!(fs::metadata(&regular).unwrap().modified().unwrap() > UNIX_EPOCH);
        fs::remove_dir_all(dir).unwrap();
    }

    /// A FIFO where the stats log belongs neither hangs a build logging a
    /// hit nor `forge store status`.
    #[cfg(unix)]
    #[test]
    fn a_fifo_at_the_stats_log_does_not_hang() {
        use std::os::unix::ffi::OsStrExt as _;
        use std::sync::mpsc;
        let dir = test_dir("store-stats-fifo");
        let store = Store::open(&dir.join("store")).unwrap();
        let stats = store.root.join("stats.log");
        let c = std::ffi::CString::new(stats.as_os_str().as_bytes()).unwrap();
        // SAFETY: `c` is a valid NUL-terminated path.
        assert_eq!(unsafe { libc::mkfifo(c.as_ptr(), 0o600) }, 0);
        let (tx, rx) = mpsc::channel();
        let worker = {
            let root = dir.join("store");
            std::thread::spawn(move || {
                let store = Store::new(&root);
                store.log_stat("hit", 1, 1, Method::Copy);
                let status = store.status();
                tx.send((status.hits, status.blobs)).unwrap();
            })
        };
        let result = rx.recv_timeout(Duration::from_secs(10));
        if let Err(mpsc::RecvTimeoutError::Timeout) = result {
            // Hold both ends so whichever open is blocked returns, then fail.
            let open = |read: bool| {
                let mut options = fs::File::options();
                options.read(read).write(!read);
                std::os::unix::fs::OpenOptionsExt::custom_flags(&mut options, libc::O_NONBLOCK);
                options.open(&stats).ok()
            };
            let (reader, writer) = (open(true), open(false));
            let _ = rx.recv_timeout(Duration::from_secs(10));
            drop((reader, writer));
            panic!("a FIFO at stats.log hung");
        }
        worker.join().unwrap();
        assert_eq!(result.unwrap(), (0, 0));
        fs::remove_dir_all(dir).unwrap();
    }

    /// A directory verify cannot list is a problem, never a clean result.
    #[cfg(unix)]
    #[test]
    fn verify_reports_directories_it_cannot_read() {
        let dir = test_dir("store-verify-unreadable");
        let store = Store::open(&dir.join("store")).unwrap();
        let m = put(&store, &dir, &"a".repeat(64), &"b".repeat(64), "lib", b"bytes");
        let shard = store.blob_path(&m.outputs[0].sha).parent().unwrap().to_path_buf();
        fs::set_permissions(&shard, fs::Permissions::from_mode(0o000)).unwrap();
        if fs::read_dir(&shard).is_ok() {
            // Root reads it anyway: nothing to test.
            fs::set_permissions(&shard, fs::Permissions::from_mode(0o700)).unwrap();
            fs::remove_dir_all(dir).unwrap();
            return;
        }
        for dry_run in [true, false] {
            let report = store.verify(dry_run);
            assert!(report.problems.iter().any(|p| p.contains("cannot be read")), "{:?}", report.problems);
            assert_eq!(report.not_moved, 1, "{:?}", report.problems);
            // The shard stays (its unit, whose output cannot be read, does not).
            assert!(shard.exists());
        }
        fs::set_permissions(&shard, fs::Permissions::from_mode(0o700)).unwrap();
        assert!(store.verify(true).problems.is_empty());
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn verify_finds_and_quarantines_damaged_and_tampered_entries() {
        let dir = test_dir("store-verify");
        let store = Store::open(&dir.join("store")).unwrap();
        let good = put(&store, &dir, &"a".repeat(64), &"1".repeat(64), "good", b"good output");
        let bad = put(&store, &dir, &"b".repeat(64), &"2".repeat(64), "bad", b"bad output");
        put(&store, &dir, &"c".repeat(64), &"3".repeat(64), "garbled", b"garbled output");
        let clean = store.verify(true);
        assert!(clean.problems.is_empty(), "{:?}", clean.problems);
        assert_eq!((clean.blobs_ok, clean.units_ok), (4, 3));

        // Same-size tampering, a garbled manifest, and things that do not belong.
        let blob = store.blob_path(&bad.outputs[0].sha);
        fs::write(&blob, b"BAD OUTPUT").unwrap();
        let garbled = store.unit_dir(&"c".repeat(64)).join("3".repeat(64));
        fs::write(&garbled, "forge-manifest\t2\nout\tnope\n").unwrap();
        let stray = store.root.join("blobs/zz");
        fs::create_dir_all(&stray).unwrap();
        let misplaced = store.blob_path(&good.outputs[0].sha).with_file_name("f".repeat(64));
        fs::write(&misplaced, b"x").unwrap();
        #[cfg(unix)]
        std::os::unix::fs::symlink(dir.join("good"), store.root.join("units/ee")).unwrap();

        let dry = store.verify(true);
        assert_eq!((dry.blobs_bad, dry.units_bad, dry.quarantined), (1, 2, 0), "{:?}", dry.problems);
        assert_eq!(dry.problems.len(), if cfg!(unix) { 6 } else { 5 }, "{:?}", dry.problems);
        assert!(blob.exists() && garbled.exists() && stray.exists());

        let fixed = store.verify(false);
        assert_eq!(fixed.quarantined as usize, fixed.problems.len());
        assert_eq!(fixed.problems.len(), dry.problems.len(), "{:?}", fixed.problems);
        assert!(!blob.exists() && !garbled.exists() && !stray.exists() && !misplaced.exists());
        assert!(store.manifests(&"b".repeat(64)).next().is_none(), "the unit of a damaged blob is a miss now");
        assert_eq!(store.read_blob(&good.outputs[0].sha).unwrap(), b"good output");
        assert_eq!(store.manifests(&"a".repeat(64)).count(), 1);
        let after = store.verify(true);
        assert!(after.problems.is_empty(), "{:?}", after.problems);
        assert_eq!(fs::read_dir(store.quarantine_dir()).unwrap().count(), fixed.problems.len());

        // The next build stores the unit again, and gc empties the quarantine.
        put(&store, &dir, &"b".repeat(64), &"2".repeat(64), "bad", b"bad output");
        assert_eq!(store.read_blob(&bad.outputs[0].sha).unwrap(), b"bad output");
        let opts = GcOpts { older_than: None, max_bytes: None, all: true };
        store.gc(&opts).unwrap();
        assert!(!store.quarantine_dir().exists());
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn verify_on_read_quarantines_a_damaged_blob() {
        let dir = test_dir("store-verify-on-read");
        let mut store = Store::open(&dir.join("store")).unwrap();
        let sha = store.ingest_bytes(b"cached artifact").unwrap();
        let blob = store.blob_path(&sha);
        fs::write(&blob, b"cached artifacT").unwrap();
        // Off by default: the damaged blob is left for the next build to replace.
        store.verify_reads = false;
        assert!(store.read_blob(&sha).is_err());
        assert!(blob.exists());
        store.verify_reads = true;
        assert!(materialize(&store, &sha, &dir.join("out"), false).is_err());
        assert!(!blob.exists() && !dir.join("out").exists());
        assert_eq!(fs::read_dir(store.quarantine_dir()).unwrap().count(), 1);
        // A blob that is fine is never quarantined, even if the read fails.
        let sha = store.ingest_bytes(b"fine").unwrap();
        let output = Output { rel: String::new(), sha: sha.clone(), size: 99, exec: false };
        assert!(store.stage_output(&output, dir.join("out"), &mut Vec::new()).is_err());
        assert_eq!(store.read_blob(&sha).unwrap(), b"fine");
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn manifest_escaping_preserves_the_existing_wire_format() {
        let chars = "path/é\\n\n\t\rname";
        assert_eq!(esc(chars), "path/é\\\\n\\n\\t\\rname");
        assert_eq!(unesc(&esc(chars)), chars);
        assert!(matches!(esc("src/lib.rs"), Cow::Borrowed(_)));
    }

    #[test]
    fn materialize_restores_content_and_never_aliases_the_store() {
        let dir = test_dir("materialize");
        let store = Store::open(&dir.join("store")).unwrap();
        let m = put(&store, &dir, &"a".repeat(64), &"b".repeat(64), "libx.rlib", b"compiled bytes");
        let dest = dir.join("project/target/deps/libx.rlib");
        fs::create_dir_all(dest.parent().unwrap()).unwrap();
        fs::write(&dest, b"stale").unwrap();
        let before = SystemTime::now() - Duration::from_secs(2);
        let method = materialize(&store, &m.outputs[0].sha, &dest, true).unwrap();
        assert_ne!(method, Method::Hardlink, "executable outputs are never hardlinked");
        assert_eq!(fs::read(&dest).unwrap(), b"compiled bytes");
        let md = fs::metadata(&dest).unwrap();
        assert!(md.modified().unwrap() >= before, "materialized files must look freshly built");
        #[cfg(unix)]
        assert_eq!(md.permissions().mode() & 0o111, 0o111);
        // Writing to the project's file must not change the stored blob.
        fs::write(&dest, b"overwritten by the project").unwrap();
        assert_eq!(store.read_blob(&m.outputs[0].sha).unwrap(), b"compiled bytes");
        // And the other way round: the ingested source file is independent too.
        fs::write(dir.join("libx.rlib"), b"changed").unwrap();
        assert_eq!(store.read_blob(&m.outputs[0].sha).unwrap(), b"compiled bytes");
        // A missing blob is an error, not an empty file.
        assert!(materialize(&store, &"0".repeat(64), &dir.join("nope"), false).is_err());
        assert!(!dir.join("nope").exists());
        let _ = fs::remove_dir_all(&dir);
    }

    #[cfg(unix)]
    #[test]
    fn restore_stamps_only_the_verified_staged_version() {
        let dir = test_dir("restore-staged-version");
        let store = Store::open(&dir.join("store")).unwrap();
        // Use `.rmeta` so the staged file is always writable (copied/cloned) on
        // every filesystem, allowing in-place tamper simulation.
        let dest = dir.join("artifact.rmeta");
        let sha = store.ingest_bytes(b"original").unwrap();
        let output = Output { rel: "artifact.rmeta".into(), sha, size: 8, exec: false };
        let stage = || store.stage_output(&output, dest.clone(), &mut Vec::new()).unwrap();

        let staged = stage();
        let before = fs::metadata(&staged.tmp).unwrap();
        let (_, _, verified) = staged.publish_with_metadata().unwrap();
        let verified = verified.unwrap();
        assert!(same_file_version(&before, &verified));
        fs::write(&dest, b"modified").unwrap();
        fs::File::open(&dest).unwrap().set_modified(UNIX_EPOCH + Duration::from_secs(60)).unwrap();
        assert!(!same_file_version(&verified, &fs::metadata(&dest).unwrap()));

        #[cfg_attr(not(target_os = "linux"), allow(unused_mut))]
        let mut staged = stage();
        // The write would wait for the lease, and break it.
        #[cfg(target_os = "linux")]
        drop(staged.lease.take());
        fs::write(&staged.tmp, b"modified").unwrap();
        fs::File::open(&staged.tmp).unwrap().set_modified(UNIX_EPOCH + Duration::from_secs(60)).unwrap();
        fs::write(&dest, b"previous").unwrap();
        assert_eq!(staged.publish_with_metadata().unwrap_err().kind(), io::ErrorKind::InvalidData);
        assert_eq!(fs::read(&dest).unwrap(), b"previous");
        fs::remove_dir_all(dir).unwrap();
    }

    /// A store in each place whose stamps are exact, by how it restores.
    #[cfg(target_os = "linux")]
    fn exact_places(name: &str) -> Vec<PathBuf> {
        let (exact, others): (Vec<_>, Vec<_>) =
            [test_dir(name), test_dir_on_disk(name)].into_iter().partition(|dir| {
                fs::write(dir.join("probe"), b"x").unwrap();
                let probe = fs::File::open(dir.join("probe")).unwrap();
                FileIdentity::from_file(&probe).unwrap().exact(&probe)
            });
        for dir in others {
            eprintln!("skipped: no multigrain timestamps in {}", dir.display());
            fs::remove_dir_all(dir).unwrap();
        }
        exact
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn a_published_output_has_the_stamp_it_was_published_with() {
        for dir in exact_places("published-identity") {
            let store = Store::open(&dir.join("store")).unwrap();
            let sha = store.ingest_bytes(b"original").unwrap();
            for (name, exec) in [("a.rmeta", false), ("a.rlib", false), ("a.so", true)] {
                let dest = dir.join(name);
                let output = Output { rel: name.into(), sha: sha.clone(), size: 8, exec };
                let staged = store.stage_output(&output, dest.clone(), &mut Vec::new()).unwrap();
                let (_, method, stamp) = staged.publish_with_stamp().unwrap();
                let holds = || FileIdentity::from_path(&dest).unwrap().holds(stamp.as_deref().unwrap(), SystemTime::now());
                assert!(holds(), "{name} by {} in {}", method.name(), dir.display());
                // Nobody waits for the lease once the file is published.
                let started = Instant::now();
                if method != Method::Hardlink {
                    fs::write(&dest, b"modified").unwrap();
                    fs::File::open(&dest).unwrap().set_modified(UNIX_EPOCH + Duration::from_secs(60)).unwrap();
                    assert!(!holds());
                }
                assert!(started.elapsed() < Duration::from_secs(5));
            }
            fs::remove_dir_all(dir).unwrap();
        }
    }

    /// The `ctime` of a rename hides an earlier change, and a date can be put
    /// back: only the lease knows that the file was opened for writing.
    #[cfg(target_os = "linux")]
    #[test]
    fn a_staged_output_opened_for_writing_gets_no_lasting_stamp() {
        for dir in exact_places("staged-writer") {
            let store = Store::open(&dir.join("store")).unwrap();
            let sha = store.ingest_bytes(b"original").unwrap();
            let dest = dir.join("a.rmeta");
            let output = Output { rel: "a.rmeta".into(), sha, size: 8, exec: false };
            let staged = store.stage_output(&output, dest.clone(), &mut Vec::new()).unwrap();
            let mut writing = fs::File::options();
            std::os::unix::fs::OpenOptionsExt::custom_flags(writing.write(true), libc::O_NONBLOCK);
            let refused = writing.open(&staged.tmp).unwrap_err();
            assert_eq!(refused.kind(), io::ErrorKind::WouldBlock);
            let (_, _, stamp) = staged.publish_with_stamp().unwrap();
            let id = FileIdentity::from_path(&dest).unwrap();
            assert!(!id.holds(&stamp.unwrap(), SystemTime::now() + Duration::from_secs(60)));

            // Nor does a file somebody already writes to get a lease.
            let writer = fs::File::options().write(true).open(&dest).unwrap();
            let reader = open_regular(&dest).unwrap();
            assert!(ReadLease::take(&reader).is_none());
            drop(writer);
            assert!(ReadLease::take(&reader).is_some());
            // An open for reading can empty the file under the lease.
            let old = reader.metadata().unwrap();
            let lease = ReadLease::take(&reader).unwrap();
            assert!(lease.identity(&old).is_some());
            // SAFETY: the path ends in a NUL, and the descriptor is closed.
            unsafe {
                let path = std::ffi::CString::new(dest.as_os_str().as_bytes()).unwrap();
                libc::close(libc::open(path.as_ptr(), libc::O_RDONLY | libc::O_TRUNC));
            }
            assert_eq!(fs::metadata(&dest).unwrap().len(), 0);
            reader.set_modified(old.modified().unwrap()).unwrap();
            assert_eq!(lease.identity(&old), None);
            drop(lease);

            // Nobody read a copy again after it was written.
            let elsewhere = test_dir("staged-copy");
            let store = Store::open(&elsewhere.join("store")).unwrap();
            store.ingest_bytes(b"original").unwrap();
            let staged = store.stage_output(&output, dest.clone(), &mut Vec::new()).unwrap();
            if staged.method == Method::Copy {
                let (_, _, stamp) = staged.publish_with_stamp().unwrap();
                assert!(!stamp.unwrap().ends_with(PROVEN));
            }
            fs::remove_dir_all(elsewhere).unwrap();
            fs::remove_dir_all(dir).unwrap();
        }
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn exact_identities_show_every_change_within_a_tick() {
        for dir in exact_places("exact-identity") {
            let path = dir.join("file");
            fs::write(&path, b"original").unwrap();
            let file = fs::File::options().write(true).open(&path).unwrap();
            let mut seen = FileIdentity::from_path(&path).unwrap();
            for i in 0..2000u32 {
                std::os::unix::fs::FileExt::write_all_at(&file, &i.to_le_bytes(), 0).unwrap();
                file.set_modified(UNIX_EPOCH + Duration::new(seen.mtime as u64, seen.mtime_nsec as u32)).unwrap();
                let now = FileIdentity::from_path(&path).unwrap();
                assert_eq!((now.len, now.mtime, now.mtime_nsec), (seen.len, seen.mtime, seen.mtime_nsec));
                assert_ne!(now, seen, "change {i} in {}", dir.display());
                seen = now;
            }
            fs::remove_dir_all(dir).unwrap();
        }
        // Only a proven stamp holds before the file has settled.
        let now = SystemTime::now().duration_since(UNIX_EPOCH).unwrap();
        let (secs, nsec) = (now.as_secs() as i64, i64::from(now.subsec_nanos().max(1)));
        let fresh = FileIdentity { dev: 1, ino: 1, len: 1, mtime: 1, mtime_nsec: 0, ctime: secs, ctime_nsec: nsec };
        let at = UNIX_EPOCH + now;
        assert!(fresh.holds(&fresh.proven_stamp(), at) && !fresh.holds(&fresh.stamp_string(), at));
        assert!(fresh.holds(&fresh.stamp_string(), at + Duration::from_secs(3)));
        for other in [
            FileIdentity { dev: 2, ..fresh },
            FileIdentity { ino: 2, ..fresh },
            FileIdentity { len: 2, ..fresh },
            FileIdentity { mtime: 2, ..fresh },
            FileIdentity { mtime_nsec: 2, ..fresh },
            FileIdentity { ctime: secs - 9, ..fresh },
            FileIdentity { ctime_nsec: nsec - 1, ..fresh },
        ] {
            assert!(!other.holds(&fresh.proven_stamp(), at), "{other:?}");
        }
        // Whole seconds say nothing, whatever the filesystem.
        let whole = FileIdentity { dev: 1, ino: 1, len: 1, mtime: 1, mtime_nsec: 0, ctime: 1, ctime_nsec: 0 };
        assert!(!whole.exact(&fs::File::open("/").unwrap()));
        // Nor does a file in memory, which can change through a mapping.
        if let Ok(shm) = fs::File::open("/dev/shm") {
            assert!(!fresh.exact(&shm));
        }
        for (release, answer) in [("6.13.0", true), ("7.2.5-3-omarchy", true), ("6.100-rc1", true), ("10.0", true), ("6.12.9", false), ("5.15.167.4-microsoft-standard-WSL2", false), ("6", false), ("", false)] {
            assert_eq!(multigrain::since_6_13(release), answer, "{release}");
        }
    }

    #[test]
    fn restore_supports_long_paths_and_full_length_artifact_names() {
        let dir = test_dir("long-restore");
        let deep = dir.join("project".repeat(15)).join("worktree".repeat(16));
        let store = Store::open(&deep.join("store")).unwrap();
        let bytes = b"compiled artifact";
        let sha = store.ingest_bytes(bytes).unwrap();
        for suffix in [".rlib", ".exe"] {
            let name = "x".repeat(255 - suffix.len()) + suffix;
            let dest = deep.join("target/release/deps").join(name);
            materialize(&store, &sha, &dest, true).unwrap();
            assert_eq!(fs::read(&dest).unwrap(), bytes);
        }
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn damaged_blob_is_not_published_and_can_be_rebuilt() {
        let dir = test_dir("damaged-blob");
        let store = Store::open(&dir.join("store")).unwrap();
        let bytes = b"correct output";
        let sha = store.ingest_bytes(bytes).unwrap();
        let dest = dir.join("artifact");
        fs::write(&dest, bytes).unwrap();
        for damage in [&b"wrong contents"[..], b"short"] {
            fs::write(store.blob_path(&sha), damage).unwrap();
            assert!(store.read_blob(&sha).is_err());
            assert!(materialize(&store, &sha, &dest, false).is_err());
            assert_eq!(fs::read(&dest).unwrap(), bytes);
            store.ingest_file(&dest, &sha).unwrap();
            assert_eq!(store.read_blob(&sha).unwrap(), bytes);
        }
        fs::write(store.blob_path(&sha), b"wrong contents").unwrap();
        assert_eq!(store.ingest_bytes(bytes).unwrap(), sha);
        assert_eq!(store.read_blob(&sha).unwrap(), bytes);
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn replay_data_round_trips_inline_and_in_legacy_blobs() {
        let dir = test_dir("inline-replay");
        let store = Store::open(&dir.join("store")).unwrap();
        let mut m = put(&store, &dir, &"a".repeat(64), &"1".repeat(64), "out", b"artifact");
        // Old manifests and oversized streams still reference separate blobs.
        assert_eq!(store.read_replay(&m.stderr).unwrap(), b"warning\n");
        let text = "/path/to/src/lib.rs: /path/to/src/module.rs\n".repeat(1024);
        m.depinfo = Some(("crate.d".into(), store.ingest_replay(text.as_bytes()).unwrap()));
        m.stderr = store.ingest_replay(b"").unwrap();
        m.stdout = store.ingest_replay(b"binary\0stdout\xff").unwrap();
        assert_eq!(Manifest::parse(&m.to_text()), Some(m.clone()));
        assert_eq!(m.clone().into_blob_ids(), [m.outputs[0].sha.clone()]);
        let reference = &m.depinfo.as_ref().unwrap().1;
        assert_eq!(store.read_replay(reference).unwrap(), text.as_bytes());
        assert_eq!(store.read_replay(&m.stderr).unwrap(), b"");
        assert_eq!(store.read_replay(&m.stdout).unwrap(), b"binary\0stdout\xff");
        let (sha, hex) = inline_parts(reference).unwrap();
        assert_eq!(store.read_replay(&format!("lz4:{sha}:{}", hex.to_ascii_uppercase())).unwrap(), text.as_bytes());
        for bad in [format!("lz4:{sha}:ffffffff00"), format!("lz4:{sha}:zzzzzzzz"), format!("lz4:{sha}:+1{}", &hex[2..]),
                    format!("lz4:{}:{hex}", "0".repeat(64))] {
            assert!(store.read_replay(&bad).is_err());
        }
        let large = vec![b'x'; MAX_INLINE + 1];
        let external = store.ingest_replay(&large).unwrap();
        assert!(valid_blob_id(&external));
        assert_eq!(store.read_replay(&external).unwrap(), large);
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn identical_outputs_are_stored_once() {
        let dir = test_dir("dedup");
        let store = Store::open(&dir.join("store")).unwrap();
        put(&store, &dir, &"a".repeat(64), &"1".repeat(64), "one", b"same");
        put(&store, &dir, &"b".repeat(64), &"2".repeat(64), "two", b"same");
        let st = store.status();
        assert_eq!((st.units, st.blobs), (2, 2), "one output blob + one stderr blob");
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn concurrent_writers_can_initialize_a_store_lazily() {
        let dir = test_dir("concurrent-store");
        let root = dir.join("store");
        let reader = Store::new(&root);
        let k1 = "a".repeat(64);
        assert!(reader.manifests(&k1).next().is_none());
        assert!(!root.exists());

        let barrier = std::sync::Barrier::new(4);
        std::thread::scope(|scope| {
            for i in 0..4 {
                let (root, dir, k1, barrier) = (&root, &dir, &k1, &barrier);
                scope.spawn(move || {
                    let store = Store::new(root);
                    barrier.wait();
                    put(&store, dir, k1, &format!("{i:x}").repeat(64), &format!("output-{i}"), b"same artifact");
                });
            }
        });
        let manifests: Vec<_> = reader.manifests(&k1).collect();
        assert_eq!(manifests.len(), 4);
        for (_, m) in manifests {
            assert_eq!(reader.read_blob(&m.outputs[0].sha).unwrap(), b"same artifact");
            assert_eq!(reader.read_replay(&m.stderr).unwrap(), b"warning\n");
        }
        assert_eq!(reader.status().blobs, 2);
        assert!(fs::read_dir(root.join("v2/tmp")).unwrap().next().is_none());
        fs::remove_dir_all(dir).unwrap();
    }

    #[cfg(target_os = "linux")]
    fn fs_type(path: &Path) -> u32 {
        let c = CString::new(path.as_os_str().as_bytes()).unwrap();
        // SAFETY: `statfs` is plain data and the path is NUL-terminated.
        let mut st: libc::statfs = unsafe { std::mem::zeroed() };
        assert_eq!(unsafe { libc::statfs(c.as_ptr(), &mut st) }, 0);
        st.f_type as u32
    }

    #[cfg(target_os = "linux")]
    const BTRFS: u32 = 0x9123_683E;
    #[cfg(target_os = "linux")]
    const TMPFS: u32 = 0x0102_1994;

    /// Whether files in `dir` must clone (btrfs) or must copy (tmpfs, or clones turned off).
    #[cfg(target_os = "linux")]
    fn expect_clone(dir: &Path) -> Option<bool> {
        if std::env::var_os("FORGE_STORE_NO_CLONE").is_some() {
            return Some(false);
        }
        match fs_type(dir) {
            BTRFS => Some(true),
            TMPFS => Some(false),
            _ => None,
        }
    }

    #[cfg(target_os = "linux")]
    fn noise(len: usize, seed: u64) -> Vec<u8> {
        let mut x = seed | 1;
        (0..len).map(|_| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            x as u8
        }).collect()
    }

    #[cfg(target_os = "linux")]
    fn allocated(path: &Path) -> u64 {
        fs::symlink_metadata(path).unwrap().blocks() * 512
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn linux_clone_or_copy_clones_where_the_filesystem_can() {
        let dir = test_dir("linux-clone");
        let (src, dst) = (dir.join("src"), dir.join("dst"));
        let bytes = noise(256 * 1024, 1);
        fs::write(&src, &bytes).unwrap();
        fs::set_permissions(&src, fs::Permissions::from_mode(0o640)).unwrap();
        fs::File::options().write(true).open(&src).unwrap().set_modified(SystemTime::now() - Duration::from_secs(3600)).unwrap();
        let method = clone_or_copy(&src, &dst).unwrap();
        if let Some(clone) = expect_clone(&dir) {
            assert_eq!(method, if clone { Method::Clone } else { Method::Copy });
        }
        assert_eq!(fs::read(&dst).unwrap(), bytes);
        assert_eq!(fs::metadata(&dst).unwrap().permissions().mode() & 0o777, 0o640);
        if method == Method::Clone {
            assert_eq!(fs::metadata(&dst).unwrap().modified().unwrap(), fs::metadata(&src).unwrap().modified().unwrap());
        }
        if method == Method::Clone && fs_type(&dir) == BTRFS {
            assert_eq!(private_size(&dst), Some(0));
            assert_eq!(private_size(&src), Some(0));
        }
        fs::write(&dst, b"edited").unwrap();
        assert_eq!(fs::read(&src).unwrap(), bytes);

        // A clone never replaces or removes an entry that is already there.
        fs::write(&dst, b"keep").unwrap();
        let refused = clone_file(&src, &dst).unwrap_err().kind();
        if std::env::var_os("FORGE_STORE_NO_CLONE").is_none() {
            assert_eq!(refused, io::ErrorKind::AlreadyExists);
        }
        assert_eq!(fs::read(&dst).unwrap(), b"keep");
        assert!(clone_or_copy(&src, &dst).is_err());
        assert_eq!(fs::read(&dst).unwrap(), b"keep");
        let _ = fs::remove_dir_all(&dir);
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn linux_clone_never_follows_links_or_opens_fifos() {
        let dir = test_dir("linux-clone-links");
        let (target, link, dst) = (dir.join("target"), dir.join("link"), dir.join("dst"));
        fs::write(&target, b"target bytes").unwrap();
        std::os::unix::fs::symlink(&target, &link).unwrap();
        assert!(clone_file(&link, &dst).is_err());
        assert!(fs::symlink_metadata(&dst).is_err(), "a failed clone leaves nothing behind");
        assert_eq!(clone_or_copy(&link, &dst).unwrap(), Method::Copy);
        assert!(fs::symlink_metadata(&dst).unwrap().is_file());
        assert_eq!(fs::read(&dst).unwrap(), b"target bytes");

        let fifo = dir.join("fifo");
        let c = CString::new(fifo.as_os_str().as_bytes()).unwrap();
        assert_eq!(unsafe { libc::mkfifo(c.as_ptr(), 0o600) }, 0);
        assert!(clone_file(&fifo, &dir.join("from-fifo")).is_err());
        assert!(fs::symlink_metadata(dir.join("from-fifo")).is_err());
        assert_eq!(private_size(&fifo), None);
        assert_eq!(private_size(&link), None);
        let _ = fs::remove_dir_all(&dir);
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn linux_failed_clones_fall_back_without_leftovers() {
        let shm = Path::new("/dev/shm");
        if !shm.is_dir() || fs_type(shm) != TMPFS {
            return;
        }
        let dir = test_dir("linux-clone-fallback");
        let other = shm.join(format!("forge-tool-test-{}-clone-fallback", std::process::id()));
        let _ = fs::remove_dir_all(&other);
        fs::create_dir_all(&other).unwrap();
        let bytes = noise(64 * 1024, 2);
        let (src, shm_src) = (dir.join("src"), other.join("src"));
        fs::write(&src, &bytes).unwrap();
        fs::write(&shm_src, &bytes).unwrap();
        // Across filesystems (EXDEV), and within one that cannot clone.
        for (from, to) in [(&src, other.join("dst")), (&shm_src, other.join("dst2"))] {
            assert!(clone_file(from, &to).is_err());
            assert!(fs::symlink_metadata(&to).is_err(), "{} was left behind", to.display());
            assert_eq!(clone_or_copy(from, &to).unwrap(), Method::Copy);
            assert_eq!(fs::read(&to).unwrap(), bytes);
        }
        assert_eq!(private_size(&shm_src), None);

        // The store on tmpfs ingests by copy, hardlinks `.rlib` outputs on the
        // same filesystem (0444 when non-root), and copies `.rmeta` and other
        // artifacts (0644/0755) without stray files.
        let store = Store::open(&other.join("store")).unwrap();
        let sha = hash::hex_of(&bytes);
        assert_eq!(store.ingest_file(&shm_src, &sha).unwrap(), Method::Copy);
        let expect_rlib = match link_mode() {
            LinkMode::Hardlink => Method::Hardlink,
            LinkMode::Auto if !running_as_root() => Method::Hardlink,
            _ => Method::Copy,
        };
        assert_eq!(materialize(&store, &sha, &other.join("restored.rlib"), false).unwrap(), expect_rlib);
        assert_eq!(fs::read(other.join("restored.rlib")).unwrap(), bytes);
        assert_eq!(materialize(&store, &sha, &other.join("restored.rmeta"), false).unwrap(), Method::Copy);
        assert_eq!(fs::read(other.join("restored.rmeta")).unwrap(), bytes);
        assert_eq!(materialize(&store, &sha, &other.join("restored_bin"), true).unwrap(), Method::Copy);
        assert_eq!(fs::read(other.join("restored_bin")).unwrap(), bytes);
        assert!(fs::read_dir(other.join("store/v2/tmp")).unwrap().next().is_none());
        let _ = fs::remove_dir_all(&other);
        let _ = fs::remove_dir_all(&dir);
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn linux_no_clone_env_forces_copies() {
        const NAME: &str = "store::tests::linux_no_clone_env_forces_copies";
        if std::env::var_os("FORGE_STORE_NO_CLONE").is_none() {
            // The variable is process-wide: set it only in a child test run.
            let out = std::process::Command::new(std::env::current_exe().unwrap())
                .args([NAME, "--exact", "--test-threads=1"])
                .env("FORGE_STORE_NO_CLONE", "1")
                .output()
                .unwrap();
            let stdout = String::from_utf8_lossy(&out.stdout);
            assert!(out.status.success() && stdout.contains("1 passed"), "{stdout}{}", String::from_utf8_lossy(&out.stderr));
            return;
        }
        let dir = test_dir("linux-no-clone");
        let bytes = noise(64 * 1024, 3);
        let (src, dst) = (dir.join("src"), dir.join("dst"));
        fs::write(&src, &bytes).unwrap();
        assert_eq!(clone_file(&src, &dst).unwrap_err().kind(), io::ErrorKind::Unsupported);
        assert!(fs::symlink_metadata(&dst).is_err());
        assert_eq!(clone_or_copy(&src, &dst).unwrap(), Method::Copy);
        let store = Store::open(&dir.join("store")).unwrap();
        let sha = hash::hex_of(&bytes);
        assert_eq!(store.ingest_file(&src, &sha).unwrap(), Method::Copy);
        assert_eq!(store.ingest_file(&dst, &sha).unwrap(), Method::Copy);
        assert_eq!(materialize(&store, &sha, &dir.join("restored"), false).unwrap(), Method::Copy);
        let _ = fs::remove_dir_all(&dir);
    }

    /// A file's blocks are its own while a descriptor that wrote it is
    /// still open somewhere, as it is in a child forked before the close,
    /// until that child's `exec`. APFS has not allocated them yet, and
    /// reports none of them as private.
    #[cfg(target_os = "macos")]
    #[test]
    fn macos_private_size_counts_blocks_not_allocated_yet() {
        let dir = test_dir("macos-private-pending");
        let (file, clone) = (dir.join("file"), dir.join("clone"));
        let mut writer = fs::File::create(&file).unwrap();
        writer.write_all(&[7; 65536]).unwrap();
        let forked = writer.try_clone().unwrap();
        drop(writer);
        let allocated = fs::metadata(&file).unwrap().blocks() * 512;
        assert!(allocated >= 65536);
        assert_eq!(private_size(&file), Some(allocated));
        // Blocks shared with a clone are still nobody's own.
        if clone_file(&file, &clone).is_ok() {
            assert_eq!(private_size(&file), Some(0));
            assert_eq!(private_size(&clone), Some(0));
        }
        drop(forked);
        let _ = fs::remove_dir_all(&dir);
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn linux_private_size_counts_only_exclusive_blocks() {
        let dir = test_dir("linux-private-size");
        let empty = dir.join("empty");
        fs::File::create(&empty).unwrap();
        assert_eq!(private_size(&empty), Some(0));

        // Fresh files may not be written back yet: they are still exclusive.
        let (fresh, packed) = (dir.join("fresh"), dir.join("packed"));
        fs::write(&fresh, noise(512 * 1024, 4)).unwrap();
        fs::write(&packed, vec![b'a'; 1024 * 1024]).unwrap();
        for file in [&fresh, &packed] {
            match private_size(file) {
                Some(bytes) => {
                    assert!(bytes > 0, "{} reported no private bytes", file.display());
                    assert_eq!(bytes, allocated(file));
                }
                None => assert_ne!(fs_type(&dir), BTRFS),
            }
        }
        if fs_type(&dir) == TMPFS {
            assert_eq!(private_size(&fresh), None);
        }
        if fs_type(&dir) != BTRFS || std::env::var_os("FORGE_STORE_NO_CLONE").is_some() {
            let _ = fs::remove_dir_all(&dir);
            return;
        }
        let clone = dir.join("clone");
        clone_file(&fresh, &clone).unwrap();
        assert_eq!(private_size(&clone), Some(0));
        assert_eq!(private_size(&fresh), Some(0));

        // Rewriting part of a clone in place gives it some blocks of its own.
        let mut f = fs::File::options().write(true).open(&clone).unwrap();
        f.write_all(&noise(128 * 1024, 5)).unwrap();
        drop(f);
        let partial = private_size(&clone).unwrap();
        assert!(partial > 0 && partial < allocated(&clone), "{partial} of {}", allocated(&clone));
        let packed_clone = dir.join("packed-clone");
        clone_file(&packed, &packed_clone).unwrap();
        assert_eq!(private_size(&packed_clone), Some(0));
        let _ = fs::remove_dir_all(&dir);
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn linux_reclone_shares_plain_outputs_only() {
        let dir = test_dir("linux-reclone");
        let store = Store::open(&dir.join("store")).unwrap();
        let bytes = noise(256 * 1024, 6);
        let sha = hash::hex_of(&bytes);
        let [first, second, tagged, linked] = ["first", "second", "tagged", "linked"].map(|n| dir.join(n));
        for file in [&first, &second, &tagged, &linked] {
            fs::write(file, &bytes).unwrap();
        }
        let method = store.ingest_file(&first, &sha).unwrap();
        if let Some(clone) = expect_clone(&dir) {
            assert_eq!(method, if clone { Method::Clone } else { Method::Copy });
        }
        let ino = |p: &Path| fs::symlink_metadata(p).unwrap().ino();
        if method == Method::Copy {
            let before = ino(&second);
            assert_eq!(store.ingest_file(&second, &sha).unwrap(), Method::Copy);
            assert_eq!(ino(&second), before);
            let _ = fs::remove_dir_all(&dir);
            return;
        }
        let before = ino(&second);
        assert_eq!(store.ingest_file(&second, &sha).unwrap(), Method::Clone);
        assert_ne!(ino(&second), before, "the output was replaced by a clone of the blob");
        assert_eq!(fs::read(&second).unwrap(), bytes);
        if fs_type(&dir) == BTRFS {
            assert_eq!(private_size(&second), Some(0));
        }

        // Extended attributes (ACLs, labels, user data) belong to the output.
        let c = CString::new(tagged.as_os_str().as_bytes()).unwrap();
        // SAFETY: NUL-terminated name and path, and a valid value buffer.
        let set = unsafe { libc::lsetxattr(c.as_ptr(), c"user.forge-test".as_ptr(), b"1".as_ptr().cast(), 1, 0) };
        if set == 0 {
            assert!(!can_replace_clone(&tagged));
            let before = ino(&tagged);
            assert_eq!(store.ingest_file(&tagged, &sha).unwrap(), Method::Copy);
            assert_eq!(ino(&tagged), before);
        }

        // A file with another name is shared with that name: never replace it.
        fs::hard_link(&linked, dir.join("linked-too")).unwrap();
        let before = ino(&linked);
        assert_eq!(store.ingest_file(&linked, &sha).unwrap(), Method::Copy);
        assert_eq!(ino(&linked), before);
        assert!(fs::read_dir(dir.join("store/v2/tmp")).unwrap().next().is_none());
        let _ = fs::remove_dir_all(&dir);
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn linux_stage_output_clones_and_sets_permissions() {
        let dir = test_dir("linux-stage");
        let store = Store::open(&dir.join("store")).unwrap();
        for (idx, (name, exec)) in [("bin", true), ("lib.rlib", false), ("lib.rmeta", false)].into_iter().enumerate() {
            let bytes = noise(256 * 1024, 7 + idx as u64);
            let sha = hash::hex_of(&bytes);
            let src = dir.join(format!("built-{idx}"));
            fs::write(&src, &bytes).unwrap();
            store.ingest_file(&src, &sha).unwrap();
            let dest = dir.join("target").join(name);
            fs::create_dir_all(dest.parent().unwrap()).unwrap();
            let method = materialize(&store, &sha, &dest, exec).unwrap();
            let is_rlib = name.ends_with(".rlib") && !exec;
            let expect_hardlink = match link_mode() {
                LinkMode::Hardlink => is_rlib,
                LinkMode::Auto => is_rlib && !running_as_root(),
                LinkMode::Copy => false,
            };
            if let Some(clone) = expect_clone(&dir) {
                let expected = if clone {
                    Method::Clone
                } else if expect_hardlink {
                    Method::Hardlink
                } else {
                    Method::Copy
                };
                assert_eq!(method, expected, "{name}");
            }
            assert_eq!(fs::read(&dest).unwrap(), bytes);
            let expected_mode = match (method, exec) {
                (Method::Hardlink, _) => 0o444,
                (_, true) => 0o755,
                (_, false) => 0o644,
            };
            assert_eq!(fs::metadata(&dest).unwrap().permissions().mode() & 0o777, expected_mode, "{name}");
            if method == Method::Clone && fs_type(&dir) == BTRFS {
                assert_eq!(private_size(&dest), Some(0));
            }
        }
        let _ = fs::remove_dir_all(&dir);
    }

    #[cfg(unix)]
    #[test]
    fn hardlink_restore_allowlists_only_nonempty_rlibs_with_readonly_mode() {
        const NAME: &str = "store::tests::hardlink_restore_allowlists_only_nonempty_rlibs_with_readonly_mode";
        if std::env::var("FORGE_STORE_LINK_MODE").ok().as_deref() != Some("hardlink") {
            let out = std::process::Command::new(std::env::current_exe().unwrap())
                .args([NAME, "--exact", "--test-threads=1"])
                .env("FORGE_STORE_LINK_MODE", "hardlink")
                .env_remove("FORGE_STORE_NO_CLONE")
                .output()
                .unwrap();
            let stdout = String::from_utf8_lossy(&out.stdout);
            assert!(out.status.success() && stdout.contains("1 passed"), "{stdout}{}", String::from_utf8_lossy(&out.stderr));
            return;
        }
        let dir = test_dir("hardlink-restore");
        let store = Store::open(&dir.join("store")).unwrap();
        let target = dir.join("target/debug/deps");
        fs::create_dir_all(&target).unwrap();

        // 1. Non-exec `.rlib` and IR sidecars -> 0444 hardlink sharing blob inode.
        let rlib_bytes = b"rlib payload bytes for hardlink test";
        let rlib_sha = store.ingest_bytes(rlib_bytes).unwrap();
        let rlib_dest = target.join("libfoo.rlib");
        assert_eq!(materialize(&store, &rlib_sha, &rlib_dest, false).unwrap(), Method::Hardlink);
        let rlib_md = fs::symlink_metadata(&rlib_dest).unwrap();
        let blob_md = fs::symlink_metadata(store.blob_path(&rlib_sha)).unwrap();
        assert_eq!(rlib_md.ino(), blob_md.ino());
        assert_eq!(rlib_md.nlink(), 2);
        assert_eq!(rlib_md.permissions().mode() & 0o777, 0o444);
        assert_eq!(blob_md.permissions().mode() & 0o777, 0o444);

        let sidecar_bytes = |ext: &str| format!("{ext} sidecar payload bytes for hardlink test").into_bytes();
        for ext in IR_EXTENSIONS {
            let lto_sha = store.ingest_bytes(&sidecar_bytes(ext)).unwrap();
            let lto_dest = target.join(format!("libfoo.{ext}"));
            assert_eq!(materialize(&store, &lto_sha, &lto_dest, false).unwrap(), Method::Hardlink);
            let lto_md = fs::symlink_metadata(&lto_dest).unwrap();
            let lto_blob_md = fs::symlink_metadata(store.blob_path(&lto_sha)).unwrap();
            assert_eq!(lto_md.ino(), lto_blob_md.ino());
            assert_eq!(lto_md.nlink(), 2);
            assert_eq!(lto_md.permissions().mode() & 0o777, 0o444);
            assert_eq!(lto_blob_md.permissions().mode() & 0o777, 0o444);
        }

        // 2. Shared-blob guard (`nlink > 1`): `AllowSharedHardlink` shares the
        //    `0444` inode across worktrees, while `ExclusiveHardlinkOnly` (used
        //    when a unit does not write a fresh `.rmeta`) falls back to Copy.
        let rlib_out = Output { rel: "libfoo.rlib".into(), sha: rlib_sha.clone(), size: rlib_bytes.len() as u64, exec: false };
        let shared_dest = target.join("libfoo_wt3.rlib");
        let (_, shared_method) = store
            .stage_output_with_policy(&rlib_out, shared_dest.clone(), &mut Vec::new(), RestorePolicy::AllowSharedHardlink, None)
            .unwrap()
            .publish()
            .unwrap();
        assert_eq!(shared_method, Method::Hardlink);
        assert_eq!(fs::symlink_metadata(&shared_dest).unwrap().nlink(), 3);

        let excl_dest = target.join("libfoo_no_rmeta.rlib");
        let (_, excl_method) = store
            .stage_output_with_policy(&rlib_out, excl_dest.clone(), &mut Vec::new(), RestorePolicy::ExclusiveHardlinkOnly, None)
            .unwrap()
            .publish()
            .unwrap();
        assert_eq!(excl_method, Method::Copy);
        assert_eq!(fs::symlink_metadata(&excl_dest).unwrap().nlink(), 1);
        assert_eq!(fs::symlink_metadata(&excl_dest).unwrap().permissions().mode() & 0o777, 0o644);

        // 3. Strict `.rlib`-only allowlist: binaries, shared libraries, staticlibs,
        //    debug/IR/object files, `.rmeta`, `.d`, and exec `.rlib`s are NEVER hardlinked.
        let non_rlib_cases = [
            ("my_bin", true, 0o755),
            ("build_script_build", true, 0o755),
            ("libproc.so", true, 0o755),
            ("libproc.dylib", true, 0o755),
            ("proc.dll", false, 0o644),
            ("libstatic.a", false, 0o644),
            ("unit.dwo", false, 0o644),
            ("unit.ll", false, 0o644),
            ("unit.s", false, 0o644),
            ("unit.bc", false, 0o644),
            ("libfoo.rmeta", false, 0o644),
            ("foo.d", false, 0o644),
            ("native.o", false, 0o644),
            ("exec_not_rlib.rlib", true, 0o755),
        ];
        for (name, exec, expected_mode) in non_rlib_cases {
            let dest = target.join(name);
            assert_eq!(materialize(&store, &rlib_sha, &dest, exec).unwrap(), Method::Copy, "{name}");
            let md = fs::symlink_metadata(&dest).unwrap();
            assert_eq!(md.nlink(), 1, "{name}");
            assert_eq!(md.permissions().mode() & 0o777, expected_mode, "{name}");
            assert_ne!(md.ino(), blob_md.ino(), "{name}");
        }
        // The shared `.rlib` blob's permissions remain untouched (`0444`).
        assert_eq!(fs::symlink_metadata(store.blob_path(&rlib_sha)).unwrap().permissions().mode() & 0o777, 0o444);

        // 4. Empty (`size == 0`) `.rlib` artifacts are NEVER hardlinked.
        let empty_sha = store.ingest_bytes(b"").unwrap();
        let empty_dest = target.join("empty.rlib");
        assert_eq!(materialize(&store, &empty_sha, &empty_dest, false).unwrap(), Method::Copy);
        assert_eq!(fs::symlink_metadata(&empty_dest).unwrap().nlink(), 1);
        assert_eq!(fs::symlink_metadata(&empty_dest).unwrap().permissions().mode() & 0o777, 0o644);

        // 5. `store.verify`, `store.gc`, and `rm -rf target` all work cleanly on `0444` blobs.
        let report = store.verify(false);
        assert!(report.problems.is_empty(), "{:?}", report.problems);
        assert_eq!(report.blobs_ok, 4);
        let gc = store.gc(&GcOpts { older_than: None, max_bytes: None, all: true }).unwrap();
        assert_eq!(gc.blobs_removed, 4);
        assert!(!store.blob_path(&rlib_sha).exists());
        // Hardlinked targets remain intact after GC unlinks the store copy.
        assert_eq!(fs::read(&rlib_dest).unwrap(), rlib_bytes);
        for ext in IR_EXTENSIONS {
            assert_eq!(fs::read(target.join(format!("libfoo.{ext}"))).unwrap(), sidecar_bytes(ext));
        }
        assert_eq!(fs::read(&shared_dest).unwrap(), rlib_bytes);
        fs::remove_dir_all(&target).unwrap();
        assert!(!target.exists());
        let _ = fs::remove_dir_all(&dir);
    }

    #[cfg(unix)]
    #[test]
    fn relink_ingest_hardlinks_eligible_rlib_and_forge_lto_preserving_mtime() {
        const NAME: &str = "store::tests::relink_ingest_hardlinks_eligible_rlib_and_forge_lto_preserving_mtime";
        if std::env::var_os("FORGE_TEST_SIMULATE_NON_REFLINK").is_none() {
            let out = std::process::Command::new(std::env::current_exe().unwrap())
                .args([NAME, "--exact", "--test-threads=1"])
                .env("FORGE_TEST_SIMULATE_NON_REFLINK", "1")
                .env_remove("FORGE_STORE_LINK_MODE")
                .env_remove("FORGE_STORE_NO_CLONE")
                .output()
                .unwrap();
            let stdout = String::from_utf8_lossy(&out.stdout);
            assert!(out.status.success() && stdout.contains("1 passed"), "{stdout}{}", String::from_utf8_lossy(&out.stderr));
            return;
        }
        if running_as_root() {
            return;
        }
        let dir = test_dir("relink-ingest-eligible");
        let store = Store::open(&dir.join("store")).unwrap();
        let dev = fs::metadata(&dir).unwrap().dev();
        // Simulate a non-reflink filesystem (e.g. ext4) in `LinkMode::Auto`.
        reflink_cache::set(dev, dev, false);

        let wt1 = dir.join("wt1/target/release/deps");
        fs::create_dir_all(&wt1).unwrap();
        let past_mtime = SystemTime::now() - Duration::from_secs(120);

        // 1. Eligible `.rlib` (via `ingest_hashed_file_with_policy`): links
        //    directly into store with mode 0444 and original mtime intact.
        let rlib_bytes = b"compiled rlib payload for ext4 relink test".to_vec();
        let rlib_hashed = HashedBytes::new(rlib_bytes.clone());
        let rlib_path = wt1.join("libalpha.rlib");
        fs::write(&rlib_path, &rlib_bytes).unwrap();
        fs::File::options().write(true).open(&rlib_path).unwrap().set_modified(past_mtime).unwrap();
        let rlib_pre_md = fs::symlink_metadata(&rlib_path).unwrap();
        let rlib_orig_mtime = rlib_pre_md.modified().unwrap();

        let method = store
            .ingest_hashed_file_with_policy(
                &rlib_path,
                &rlib_hashed,
                IngestPolicy::AllowSharedHardlink,
                Some(&rlib_pre_md),
            )
            .unwrap();
        assert_eq!(method, Method::Hardlink);
        let rlib_post_md = fs::symlink_metadata(&rlib_path).unwrap();
        let rlib_blob_md = fs::symlink_metadata(store.blob_path(rlib_hashed.sha())).unwrap();
        assert_eq!((rlib_post_md.dev(), rlib_post_md.ino()), (rlib_blob_md.dev(), rlib_blob_md.ino()));
        assert_eq!(rlib_post_md.ino(), rlib_pre_md.ino());
        assert_eq!(rlib_post_md.nlink(), 2);
        assert_eq!(rlib_post_md.permissions().mode() & 0o777, 0o444);
        assert_eq!(rlib_blob_md.permissions().mode() & 0o777, 0o444);
        assert_eq!(rlib_post_md.modified().unwrap(), rlib_orig_mtime);
        assert_eq!(rlib_blob_md.modified().unwrap(), rlib_orig_mtime);

        // 2. Eligible `.forge-lto` (via `ingest_file_with_policy`): links
        //    directly into store with mode 0444 and original mtime intact.
        let lto_bytes = b"forge-lto 7 wire sidecar payload for ext4 relink test";
        let lto_sha = hash::hex_of(lto_bytes);
        let lto_path = wt1.join("libalpha.forge-lto");
        fs::write(&lto_path, lto_bytes).unwrap();
        fs::File::options().write(true).open(&lto_path).unwrap().set_modified(past_mtime).unwrap();
        let lto_pre_md = fs::symlink_metadata(&lto_path).unwrap();
        let lto_orig_mtime = lto_pre_md.modified().unwrap();

        let method = store
            .ingest_file_with_policy(&lto_path, &lto_sha, IngestPolicy::AllowSharedHardlink, Some(&lto_pre_md))
            .unwrap();
        assert_eq!(method, Method::Hardlink);
        let lto_post_md = fs::symlink_metadata(&lto_path).unwrap();
        let lto_blob_md = fs::symlink_metadata(store.blob_path(&lto_sha)).unwrap();
        assert_eq!((lto_post_md.dev(), lto_post_md.ino()), (lto_blob_md.dev(), lto_blob_md.ino()));
        assert_eq!(lto_post_md.nlink(), 2);
        assert_eq!(lto_post_md.permissions().mode() & 0o777, 0o444);
        assert_eq!(lto_post_md.modified().unwrap(), lto_orig_mtime);

        // 3. Race guard: if the file changed after hashing, abort link-back
        //    without chmodding the file and fall back cleanly to Copy.
        let race_bytes = b"original bytes before concurrent edit".to_vec();
        let race_hashed = HashedBytes::new(race_bytes.clone());
        let race_path = wt1.join("librace.rlib");
        fs::write(&race_path, &race_bytes).unwrap();
        fs::set_permissions(&race_path, fs::Permissions::from_mode(0o644)).unwrap();
        let race_pre_md = fs::symlink_metadata(&race_path).unwrap();
        fs::write(&race_path, b"modified after hashing with different length").unwrap();

        let race_method = store
            .ingest_hashed_file_with_policy(
                &race_path,
                &race_hashed,
                IngestPolicy::AllowSharedHardlink,
                Some(&race_pre_md),
            )
            .unwrap();
        assert_eq!(race_method, Method::Copy);
        let race_post_md = fs::symlink_metadata(&race_path).unwrap();
        let race_blob_md = fs::symlink_metadata(store.blob_path(race_hashed.sha())).unwrap();
        assert_ne!(race_post_md.ino(), race_blob_md.ino());
        assert_eq!(race_post_md.nlink(), 1);
        assert_eq!(race_post_md.permissions().mode() & 0o777, 0o644);
        assert_eq!(store.read_blob(race_hashed.sha()).unwrap(), race_bytes);

        // 4. `.rmeta`, executable files (even `.rlib` with +x), and empty files
        //    are never linked back.
        let rmeta_bytes = b"metadata bytes".to_vec();
        let rmeta_hashed = HashedBytes::new(rmeta_bytes.clone());
        let rmeta_path = wt1.join("libalpha.rmeta");
        fs::write(&rmeta_path, &rmeta_bytes).unwrap();
        let rmeta_pre_md = fs::symlink_metadata(&rmeta_path).unwrap();
        assert_eq!(
            store
                .ingest_hashed_file_with_policy(&rmeta_path, &rmeta_hashed, IngestPolicy::AllowSharedHardlink, Some(&rmeta_pre_md))
                .unwrap(),
            Method::Copy
        );
        assert_eq!(fs::symlink_metadata(&rmeta_path).unwrap().nlink(), 1);

        let exec_bytes = b"executable rlib bytes".to_vec();
        let exec_hashed = HashedBytes::new(exec_bytes.clone());
        let exec_path = wt1.join("libexec.rlib");
        fs::write(&exec_path, &exec_bytes).unwrap();
        fs::set_permissions(&exec_path, fs::Permissions::from_mode(0o755)).unwrap();
        let exec_pre_md = fs::symlink_metadata(&exec_path).unwrap();
        assert_eq!(
            store
                .ingest_hashed_file_with_policy(&exec_path, &exec_hashed, IngestPolicy::AllowSharedHardlink, Some(&exec_pre_md))
                .unwrap(),
            Method::Copy
        );
        assert_eq!(fs::symlink_metadata(&exec_path).unwrap().nlink(), 1);
        assert_eq!(fs::symlink_metadata(&exec_path).unwrap().permissions().mode() & 0o777, 0o755);

        let report = store.verify(false);
        assert!(report.problems.is_empty(), "{:?}", report.problems);
        let _ = fs::remove_dir_all(&dir);
    }

    #[cfg(unix)]
    #[test]
    fn relink_ingest_two_worktrees_share_inode_without_mutating_mtime() {
        const NAME: &str = "store::tests::relink_ingest_two_worktrees_share_inode_without_mutating_mtime";
        if std::env::var("FORGE_STORE_LINK_MODE").ok().as_deref() != Some("hardlink") {
            let out = std::process::Command::new(std::env::current_exe().unwrap())
                .args([NAME, "--exact", "--test-threads=1"])
                .env("FORGE_STORE_LINK_MODE", "hardlink")
                .env_remove("FORGE_STORE_NO_CLONE")
                .output()
                .unwrap();
            let stdout = String::from_utf8_lossy(&out.stdout);
            assert!(out.status.success() && stdout.contains("1 passed"), "{stdout}{}", String::from_utf8_lossy(&out.stderr));
            return;
        }
        if running_as_root() {
            return;
        }
        let dir = test_dir("relink-ingest-case-b");
        let store = Store::open(&dir.join("store")).unwrap();
        let payload = b"identical rlib produced by two worktrees".to_vec();
        let hashed = HashedBytes::new(payload.clone());
        let old_mtime = SystemTime::now() - Duration::from_secs(600);

        // Worktree 1 creates the blob via Case A.
        let wt1_file = dir.join("wt1/libshared.rlib");
        fs::create_dir_all(wt1_file.parent().unwrap()).unwrap();
        fs::write(&wt1_file, &payload).unwrap();
        fs::File::options().write(true).open(&wt1_file).unwrap().set_modified(old_mtime).unwrap();
        let wt1_pre = fs::symlink_metadata(&wt1_file).unwrap();
        let expected_mtime = wt1_pre.modified().unwrap();
        assert_eq!(
            store
                .ingest_hashed_file_with_policy(&wt1_file, &hashed, IngestPolicy::AllowSharedHardlink, Some(&wt1_pre))
                .unwrap(),
            Method::Hardlink
        );

        // Worktree 2 produces identical bytes with a newer mtime -> Case B
        // atomically replaces wt2's file with a hardlink to the shared blob
        // without mutating the shared blob's mtime.
        let wt2_file = dir.join("wt2/libshared.rlib");
        fs::create_dir_all(wt2_file.parent().unwrap()).unwrap();
        fs::write(&wt2_file, &payload).unwrap();
        let wt2_pre = fs::symlink_metadata(&wt2_file).unwrap();
        assert_eq!(
            store
                .ingest_hashed_file_with_policy(&wt2_file, &hashed, IngestPolicy::AllowSharedHardlink, Some(&wt2_pre))
                .unwrap(),
            Method::Hardlink
        );
        let blob_md = fs::symlink_metadata(store.blob_path(hashed.sha())).unwrap();
        let wt1_md = fs::symlink_metadata(&wt1_file).unwrap();
        let wt2_md = fs::symlink_metadata(&wt2_file).unwrap();
        assert_eq!((wt1_md.dev(), wt1_md.ino()), (blob_md.dev(), blob_md.ino()));
        assert_eq!((wt2_md.dev(), wt2_md.ino()), (blob_md.dev(), blob_md.ino()));
        assert_eq!(blob_md.nlink(), 3);
        assert_eq!(blob_md.permissions().mode() & 0o777, 0o444);
        assert_eq!(blob_md.modified().unwrap(), expected_mtime, "Case B must never mutate shared blob mtime");

        // ExclusiveHardlinkOnly must not replace a newer worktree file with an
        // older shared blob (nor bump the shared blob's mtime).
        let wt3_file = dir.join("wt3/libshared.rlib");
        fs::create_dir_all(wt3_file.parent().unwrap()).unwrap();
        fs::write(&wt3_file, &payload).unwrap();
        let wt3_pre = fs::symlink_metadata(&wt3_file).unwrap();
        assert_eq!(
            store
                .ingest_hashed_file_with_policy(&wt3_file, &hashed, IngestPolicy::ExclusiveHardlinkOnly, Some(&wt3_pre))
                .unwrap(),
            Method::Copy
        );
        assert_eq!(fs::symlink_metadata(&wt3_file).unwrap().nlink(), 1);
        assert_eq!(fs::symlink_metadata(store.blob_path(hashed.sha())).unwrap().modified().unwrap(), expected_mtime);

        // Damaged store blob in Case B must never replace a valid worktree output.
        let blob_path = store.blob_path(hashed.sha());
        fs::remove_file(&blob_path).unwrap();
        let mut corrupt = payload.clone();
        corrupt[0] ^= 0xFF;
        fs::write(&blob_path, &corrupt).unwrap();
        fs::set_permissions(&blob_path, fs::Permissions::from_mode(0o444)).unwrap();

        let wt4_file = dir.join("wt4/libshared.rlib");
        fs::create_dir_all(wt4_file.parent().unwrap()).unwrap();
        fs::write(&wt4_file, &payload).unwrap();
        let wt4_pre = fs::symlink_metadata(&wt4_file).unwrap();
        store
            .ingest_hashed_file_with_policy(&wt4_file, &hashed, IngestPolicy::AllowSharedHardlink, Some(&wt4_pre))
            .unwrap();
        assert_eq!(fs::read(&wt4_file).unwrap(), payload);
        assert_eq!(store.read_blob(hashed.sha()).unwrap(), payload);

        let _ = fs::remove_dir_all(&dir);
    }

    #[cfg(unix)]
    #[test]
    fn try_stage_hardlink_reuses_older_shared_rlib_and_forge_lto_when_allow_shared() {
        const NAME: &str = "store::tests::try_stage_hardlink_reuses_older_shared_rlib_and_forge_lto_when_allow_shared";
        if std::env::var("FORGE_STORE_LINK_MODE").ok().as_deref() != Some("hardlink") {
            let out = std::process::Command::new(std::env::current_exe().unwrap())
                .args([NAME, "--exact", "--test-threads=1"])
                .env("FORGE_STORE_LINK_MODE", "hardlink")
                .env_remove("FORGE_STORE_NO_CLONE")
                .output()
                .unwrap();
            let stdout = String::from_utf8_lossy(&out.stdout);
            assert!(out.status.success() && stdout.contains("1 passed"), "{stdout}{}", String::from_utf8_lossy(&out.stderr));
            return;
        }
        if running_as_root() {
            return;
        }
        let dir = test_dir("hardlink-late-wt3");
        let store = Store::open(&dir.join("store")).unwrap();
        let old_mtime = SystemTime::now() - Duration::from_secs(3600);

        for (name, payload) in [
            ("libdep.rlib", b"older shared rlib bytes from wt1".as_slice()),
            ("libdep.forge-lto", b"older shared forge-lto bytes from wt1".as_slice()),
        ] {
            let wt1_path = dir.join("wt1").join(name);
            fs::create_dir_all(wt1_path.parent().unwrap()).unwrap();
            fs::write(&wt1_path, payload).unwrap();
            fs::File::options().write(true).open(&wt1_path).unwrap().set_modified(old_mtime).unwrap();
            let wt1_pre = fs::symlink_metadata(&wt1_path).unwrap();
            let orig_mtime = wt1_pre.modified().unwrap();
            let hashed = HashedBytes::new(payload.to_vec());
            assert_eq!(
                store
                    .ingest_hashed_file_with_policy(&wt1_path, &hashed, IngestPolicy::AllowSharedHardlink, Some(&wt1_pre))
                    .unwrap(),
                Method::Hardlink
            );

            // Simulate late checkout `wt3` with a much newer `min_mtime`.
            let out = Output {
                rel: name.into(),
                sha: hashed.sha().to_owned(),
                size: payload.len() as u64,
                exec: false,
            };
            let wt3_dest = dir.join("wt3").join(name);
            fs::create_dir_all(wt3_dest.parent().unwrap()).unwrap();
            let (_, method) = store
                .stage_output_with_policy(
                    &out,
                    wt3_dest.clone(),
                    &mut Vec::new(),
                    RestorePolicy::AllowSharedHardlink,
                    Some(SystemTime::now()),
                )
                .unwrap()
                .publish()
                .unwrap();
            assert_eq!(method, Method::Hardlink, "{name} should hardlink for late checkout wt3");
            let wt1_md = fs::symlink_metadata(&wt1_path).unwrap();
            let wt3_md = fs::symlink_metadata(&wt3_dest).unwrap();
            let blob_md = fs::symlink_metadata(store.blob_path(hashed.sha())).unwrap();
            assert_eq!((wt3_md.dev(), wt3_md.ino()), (blob_md.dev(), blob_md.ino()));
            assert_eq!((wt1_md.dev(), wt1_md.ino()), (blob_md.dev(), blob_md.ino()));
            assert_eq!(blob_md.nlink(), 3);
            assert_eq!(blob_md.permissions().mode() & 0o777, 0o444);
            assert_eq!(blob_md.modified().unwrap(), orig_mtime, "must never bump mtime on shared blob");

            // ExclusiveHardlinkOnly still falls back to Copy for nlink > 1.
            let excl_dest = dir.join("wt4_excl").join(name);
            fs::create_dir_all(excl_dest.parent().unwrap()).unwrap();
            let (_, excl_method) = store
                .stage_output_with_policy(
                    &out,
                    excl_dest.clone(),
                    &mut Vec::new(),
                    RestorePolicy::ExclusiveHardlinkOnly,
                    Some(SystemTime::now()),
                )
                .unwrap()
                .publish()
                .unwrap();
            assert_eq!(excl_method, Method::Copy, "{name} should copy under ExclusiveHardlinkOnly");
            assert_eq!(fs::symlink_metadata(&excl_dest).unwrap().nlink(), 1);
            assert_eq!(fs::symlink_metadata(&excl_dest).unwrap().permissions().mode() & 0o777, 0o644);
        }

        let _ = fs::remove_dir_all(&dir);
    }

    #[cfg(unix)]
    #[test]
    fn concurrent_hardlink_restores_tolerate_shared_inode_ctime_updates() {
        const NAME: &str = "store::tests::concurrent_hardlink_restores_tolerate_shared_inode_ctime_updates";
        if std::env::var("FORGE_STORE_LINK_MODE").ok().as_deref() != Some("hardlink") {
            let out = std::process::Command::new(std::env::current_exe().unwrap())
                .args([NAME, "--exact", "--test-threads=1"])
                .env("FORGE_STORE_LINK_MODE", "hardlink")
                .env_remove("FORGE_STORE_NO_CLONE")
                .output()
                .unwrap();
            let stdout = String::from_utf8_lossy(&out.stdout);
            assert!(out.status.success() && stdout.contains("1 passed"), "{stdout}{}", String::from_utf8_lossy(&out.stderr));
            return;
        }
        let dir = test_dir("hardlink-concurrent");
        let store = Store::open(&dir.join("store")).unwrap();
        let target = dir.join("targets");
        fs::create_dir_all(&target).unwrap();

        // 1. Concurrent `AllowSharedHardlink` restores on a freshly ingested
        //    blob (`nlink == 1`, `0600`) must all succeed via hardlink without
        //    failing `same_file_version` when peer links advance `st_ctime`.
        let threads = 8;
        for round in 0..16 {
            let mut payload = vec![(round as u8).wrapping_mul(37); 512 * 1024 + round];
            payload[0] = round as u8;
            let sha = store.ingest_bytes(&payload).unwrap();
            let output = Output { rel: format!("libshared_{round}.rlib"), sha: sha.clone(), size: payload.len() as u64, exec: false };
            let barrier = std::sync::Barrier::new(threads);
            let results: Vec<Method> = std::thread::scope(|s| {
                let mut handles = Vec::with_capacity(threads);
                for t in 0..threads {
                    let barrier = &barrier;
                    let store = &store;
                    let output = &output;
                    let dest = target.join(format!("r{round}_wt{t}.rlib"));
                    handles.push(s.spawn(move || {
                        barrier.wait();
                        let staged = store
                            .stage_output_with_policy(output, dest, &mut Vec::new(), RestorePolicy::AllowSharedHardlink, None)
                            .unwrap();
                        let (_, method, _) = staged.publish_with_metadata().unwrap();
                        method
                    }));
                }
                handles.into_iter().map(|h| h.join().unwrap()).collect()
            });
            assert!(results.iter().all(|&m| m == Method::Hardlink), "round {round}: expected all hardlinks, got {results:?}");
            let blob_md = fs::symlink_metadata(store.blob_path(&sha)).unwrap();
            assert_eq!(blob_md.nlink(), (threads + 1) as u64);
            assert_eq!(blob_md.permissions().mode() & 0o777, 0o444);
        }

        // 2. Concurrent `ExclusiveHardlinkOnly` restores on a fresh blob must
        //    allow at most one hardlink and cleanly copy-fallback the rest.
        let excl_threads = 4;
        for round in 0..8 {
            let payload = vec![0xA0u8.wrapping_add(round as u8); 64 * 1024 + round];
            let sha = store.ingest_bytes(&payload).unwrap();
            let output = Output { rel: format!("libexcl_{round}.rlib"), sha: sha.clone(), size: payload.len() as u64, exec: false };
            let barrier = std::sync::Barrier::new(excl_threads);
            let results: Vec<Method> = std::thread::scope(|s| {
                let mut handles = Vec::with_capacity(excl_threads);
                for t in 0..excl_threads {
                    let barrier = &barrier;
                    let store = &store;
                    let output = &output;
                    let dest = target.join(format!("e{round}_wt{t}.rlib"));
                    handles.push(s.spawn(move || {
                        barrier.wait();
                        let staged = store
                            .stage_output_with_policy(output, dest, &mut Vec::new(), RestorePolicy::ExclusiveHardlinkOnly, None)
                            .unwrap();
                        let (_, method, _) = staged.publish_with_metadata().unwrap();
                        method
                    }));
                }
                handles.into_iter().map(|h| h.join().unwrap()).collect()
            });
            let hardlinks = results.iter().filter(|&&m| m == Method::Hardlink).count();
            let copies = results.iter().filter(|&&m| m == Method::Copy).count();
            assert_eq!(hardlinks, 1, "round {round}: expected exactly 1 exclusive hardlink, got {results:?}");
            assert_eq!(copies, excl_threads - 1, "round {round}: expected remaining copies, got {results:?}");
            assert_eq!(fs::symlink_metadata(store.blob_path(&sha)).unwrap().nlink(), 2);
        }

        // 3. Publication still rejects tampering (e.g. swapping a staged hardlink
        //    or making it writable) before rename.
        let payload = b"readonly hardlink tamper check";
        let sha = store.ingest_bytes(payload).unwrap();
        let output = Output { rel: "libtamper.rlib".into(), sha, size: payload.len() as u64, exec: false };
        let dest = target.join("libtamper.rlib");
        let staged = store
            .stage_output_with_policy(&output, dest.clone(), &mut Vec::new(), RestorePolicy::AllowSharedHardlink, None)
            .unwrap();
        assert_eq!(staged.method, Method::Hardlink);
        fs::remove_file(&staged.tmp).unwrap();
        fs::write(&staged.tmp, b"replaced payload").unwrap();
        assert_eq!(staged.publish_with_metadata().unwrap_err().kind(), io::ErrorKind::InvalidData);
        assert!(!dest.exists());

        let _ = fs::remove_dir_all(&dir);
    }

    #[cfg(unix)]
    #[test]
    fn exec_hardlink_ingest_and_restore_shares_0555_blobs_and_enforces_mtime_and_allowlist() {
        const NAME: &str = "store::tests::exec_hardlink_ingest_and_restore_shares_0555_blobs_and_enforces_mtime_and_allowlist";
        if std::env::var("FORGE_STORE_LINK_MODE").ok().as_deref() != Some("hardlink") {
            let out = std::process::Command::new(std::env::current_exe().unwrap())
                .args([NAME, "--exact", "--test-threads=1"])
                .env("FORGE_STORE_LINK_MODE", "hardlink")
                .env_remove("FORGE_STORE_NO_CLONE")
                .output()
                .unwrap();
            let stdout = String::from_utf8_lossy(&out.stdout);
            assert!(out.status.success() && stdout.contains("1 passed"), "{stdout}{}", String::from_utf8_lossy(&out.stderr));
            return;
        }
        if running_as_root() {
            return;
        }
        let dir = test_dir("exec-hardlink-0555");
        let store = Store::open(&dir.join("store")).unwrap();
        let old_mtime = SystemTime::now() - Duration::from_secs(300);

        // 1. Build-script executable and proc-macro shared libraries (`.so` and `.dylib`):
        //    Case A ingest sets 0555 preserving mtime; restore shares 0555 when
        //    `min_mtime <= blob_mtime` and falls back to 0755 Copy when `min_mtime > blob_mtime`;
        //    Case B ingest shares 0555 when `min_mtime <= blob_mtime` and falls back to Copy otherwise.
        for (name, payload) in [
            ("build_script_build", b"#!/bin/sh\nexit 0\n# build script payload".as_slice()),
            ("build_script_custom-1234abcd", b"#!/bin/sh\nexit 0\n# custom build script".as_slice()),
            ("libmy_macro-abcd.so", b"\x7fELFproc-macro-linux-so-payload".as_slice()),
            ("libmy_macro-abcd.dylib", b"\xcf\xfa\xed\xfeproc-macro-macos-dylib-payload".as_slice()),
        ] {
            let wt1_file = dir.join("wt1").join(name);
            fs::create_dir_all(wt1_file.parent().unwrap()).unwrap();
            fs::write(&wt1_file, payload).unwrap();
            fs::set_permissions(&wt1_file, fs::Permissions::from_mode(0o755)).unwrap();
            fs::File::options().write(true).open(&wt1_file).unwrap().set_modified(old_mtime).unwrap();
            let wt1_pre = fs::symlink_metadata(&wt1_file).unwrap();
            let orig_mtime = wt1_pre.modified().unwrap();
            let hashed = HashedBytes::new(payload.to_vec());

            assert_eq!(
                store
                    .ingest_hashed_file_with_policy(
                        &wt1_file,
                        &hashed,
                        IngestPolicy::AllowSharedExecHardlink(orig_mtime),
                        Some(&wt1_pre),
                    )
                    .unwrap(),
                Method::Hardlink,
                "{name} Case A ingest should hardlink"
            );
            let blob_md = fs::symlink_metadata(store.blob_path(hashed.sha())).unwrap();
            let wt1_md = fs::symlink_metadata(&wt1_file).unwrap();
            assert_eq!((wt1_md.dev(), wt1_md.ino()), (blob_md.dev(), blob_md.ino()), "{name}");
            assert_eq!(blob_md.nlink(), 2, "{name}");
            assert_eq!(blob_md.permissions().mode() & 0o777, 0o555, "{name}");
            assert_eq!(blob_md.modified().unwrap(), orig_mtime, "{name}");

            let out = Output {
                rel: name.into(),
                sha: hashed.sha().to_owned(),
                size: payload.len() as u64,
                exec: true,
            };

            // Restore with min_mtime <= orig_mtime -> Hardlink (0555, nlink=3, mtime preserved).
            let wt2_dest = dir.join("wt2").join(name);
            fs::create_dir_all(wt2_dest.parent().unwrap()).unwrap();
            let (_, m2) = store
                .stage_output_with_policy(
                    &out,
                    wt2_dest.clone(),
                    &mut Vec::new(),
                    RestorePolicy::AllowSharedExecHardlink,
                    Some(orig_mtime),
                )
                .unwrap()
                .publish()
                .unwrap();
            assert_eq!(m2, Method::Hardlink, "{name} restore with min_mtime <= blob_mtime");
            let wt2_md = fs::symlink_metadata(&wt2_dest).unwrap();
            assert_eq!((wt2_md.dev(), wt2_md.ino()), (blob_md.dev(), blob_md.ino()), "{name}");
            assert_eq!(wt2_md.nlink(), 3, "{name}");
            assert_eq!(wt2_md.permissions().mode() & 0o777, 0o555, "{name}");
            assert_eq!(wt2_md.modified().unwrap(), orig_mtime, "{name}");

            // Restore with min_mtime > orig_mtime -> Copy (0755, nlink=1, shared blob untouched).
            let wt3_dest = dir.join("wt3_newer_dep").join(name);
            fs::create_dir_all(wt3_dest.parent().unwrap()).unwrap();
            let (_, m3) = store
                .stage_output_with_policy(
                    &out,
                    wt3_dest.clone(),
                    &mut Vec::new(),
                    RestorePolicy::AllowSharedExecHardlink,
                    Some(SystemTime::now()),
                )
                .unwrap()
                .publish()
                .unwrap();
            assert_eq!(m3, Method::Copy, "{name} restore with min_mtime > blob_mtime must fall back to Copy");
            let wt3_md = fs::symlink_metadata(&wt3_dest).unwrap();
            assert_eq!(wt3_md.nlink(), 1, "{name}");
            assert_eq!(wt3_md.permissions().mode() & 0o777, 0o755, "{name}");
            assert_eq!(fs::symlink_metadata(store.blob_path(hashed.sha())).unwrap().modified().unwrap(), orig_mtime);

            // Case B ingest with min_mtime <= orig_mtime -> Hardlink (0555, nlink=4, mtime preserved).
            let wt4_file = dir.join("wt4_case_b").join(name);
            fs::create_dir_all(wt4_file.parent().unwrap()).unwrap();
            fs::write(&wt4_file, payload).unwrap();
            fs::set_permissions(&wt4_file, fs::Permissions::from_mode(0o755)).unwrap();
            let wt4_pre = fs::symlink_metadata(&wt4_file).unwrap();
            assert_eq!(
                store
                    .ingest_hashed_file_with_policy(
                        &wt4_file,
                        &hashed,
                        IngestPolicy::AllowSharedExecHardlink(orig_mtime),
                        Some(&wt4_pre),
                    )
                    .unwrap(),
                Method::Hardlink,
                "{name} Case B ingest should hardlink"
            );
            let wt4_md = fs::symlink_metadata(&wt4_file).unwrap();
            assert_eq!((wt4_md.dev(), wt4_md.ino()), (blob_md.dev(), blob_md.ino()), "{name}");
            assert_eq!(wt4_md.nlink(), 4, "{name}");
            assert_eq!(wt4_md.permissions().mode() & 0o777, 0o555, "{name}");
            assert_eq!(wt4_md.modified().unwrap(), orig_mtime, "{name}");

            // Case B ingest with min_mtime > orig_mtime -> Copy (nlink=1).
            let wt5_file = dir.join("wt5_case_b_newer").join(name);
            fs::create_dir_all(wt5_file.parent().unwrap()).unwrap();
            fs::write(&wt5_file, payload).unwrap();
            fs::set_permissions(&wt5_file, fs::Permissions::from_mode(0o755)).unwrap();
            let wt5_pre = fs::symlink_metadata(&wt5_file).unwrap();
            assert_eq!(
                store
                    .ingest_hashed_file_with_policy(
                        &wt5_file,
                        &hashed,
                        IngestPolicy::AllowSharedExecHardlink(SystemTime::now()),
                        Some(&wt5_pre),
                    )
                    .unwrap(),
                Method::Copy,
                "{name} Case B ingest with newer min_mtime must stay copied"
            );
            assert_eq!(fs::symlink_metadata(&wt5_file).unwrap().nlink(), 1, "{name}");
        }

        // 2. Defense-in-depth: final user binaries and non-exec files are never
        //    hardlinked even if a caller passes `AllowSharedExecHardlink`.
        let bin_bytes = b"final user binary payload".to_vec();
        let bin_hashed = HashedBytes::new(bin_bytes.clone());
        let bin_path = dir.join("wt1/rg");
        fs::write(&bin_path, &bin_bytes).unwrap();
        fs::set_permissions(&bin_path, fs::Permissions::from_mode(0o755)).unwrap();
        let bin_pre = fs::symlink_metadata(&bin_path).unwrap();
        assert_eq!(
            store
                .ingest_hashed_file_with_policy(&bin_path, &bin_hashed, IngestPolicy::AllowSharedExecHardlink(old_mtime), Some(&bin_pre))
                .unwrap(),
            Method::Copy
        );
        assert_eq!(fs::symlink_metadata(&bin_path).unwrap().nlink(), 1);
        let bin_out = Output { rel: "rg".into(), sha: bin_hashed.sha().to_owned(), size: bin_bytes.len() as u64, exec: true };
        let bin_dest = dir.join("wt2/rg");
        let (_, bin_method) = store
            .stage_output_with_policy(&bin_out, bin_dest.clone(), &mut Vec::new(), RestorePolicy::AllowSharedExecHardlink, None)
            .unwrap()
            .publish()
            .unwrap();
        assert_eq!(bin_method, Method::Copy);
        assert_eq!(fs::symlink_metadata(&bin_dest).unwrap().nlink(), 1);
        assert_eq!(fs::symlink_metadata(&bin_dest).unwrap().permissions().mode() & 0o777, 0o755);

        // 3. Mode isolation: a 0444 shared `.rlib` blob is never hardlinked as a
        //    0555 `.so`, and a 0555 shared `build_script_build` blob is never
        //    hardlinked as a 0444 `.rlib`.
        let shared_rlib_bytes = b"shared rlib payload for mode isolation".to_vec();
        let shared_rlib_hashed = HashedBytes::new(shared_rlib_bytes.clone());
        let rlib_src = dir.join("wt1/libiso.rlib");
        fs::write(&rlib_src, &shared_rlib_bytes).unwrap();
        let rlib_pre = fs::symlink_metadata(&rlib_src).unwrap();
        assert_eq!(
            store
                .ingest_hashed_file_with_policy(&rlib_src, &shared_rlib_hashed, IngestPolicy::AllowSharedHardlink, Some(&rlib_pre))
                .unwrap(),
            Method::Hardlink
        );
        let as_so_out = Output {
            rel: "libiso.so".into(),
            sha: shared_rlib_hashed.sha().to_owned(),
            size: shared_rlib_bytes.len() as u64,
            exec: true,
        };
        let as_so_dest = dir.join("wt2/libiso.so");
        let (_, as_so_method) = store
            .stage_output_with_policy(&as_so_out, as_so_dest.clone(), &mut Vec::new(), RestorePolicy::AllowSharedExecHardlink, None)
            .unwrap()
            .publish()
            .unwrap();
        assert_eq!(as_so_method, Method::Copy);
        assert_eq!(fs::symlink_metadata(&as_so_dest).unwrap().permissions().mode() & 0o777, 0o755);
        assert_eq!(fs::symlink_metadata(store.blob_path(shared_rlib_hashed.sha())).unwrap().permissions().mode() & 0o777, 0o444);

        let bs_sha = hash::hex_of(b"#!/bin/sh\nexit 0\n# build script payload");
        let as_rlib_out = Output {
            rel: "libbs.rlib".into(),
            sha: bs_sha.clone(),
            size: b"#!/bin/sh\nexit 0\n# build script payload".len() as u64,
            exec: false,
        };
        let as_rlib_dest = dir.join("wt2/libbs.rlib");
        let (_, as_rlib_method) = store
            .stage_output_with_policy(&as_rlib_out, as_rlib_dest.clone(), &mut Vec::new(), RestorePolicy::AllowSharedHardlink, None)
            .unwrap()
            .publish()
            .unwrap();
        assert_eq!(as_rlib_method, Method::Copy);
        assert_eq!(fs::symlink_metadata(&as_rlib_dest).unwrap().permissions().mode() & 0o777, 0o644);
        assert_eq!(fs::symlink_metadata(store.blob_path(&bs_sha)).unwrap().permissions().mode() & 0o777, 0o555);

        // 4. `store.verify` accepts both `0444` and `0555` blobs with zero problems.
        let report = store.verify(false);
        assert!(report.problems.is_empty(), "{:?}", report.problems);
        assert_eq!(report.blobs_bad, 0);
        assert!(report.blobs_ok >= 6);

        let _ = fs::remove_dir_all(&dir);
    }

    #[cfg(unix)]
    #[test]
    fn auto_mode_does_not_hardlink_exec_outputs_on_non_reflink_fs() {
        const NAME: &str = "store::tests::auto_mode_does_not_hardlink_exec_outputs_on_non_reflink_fs";
        if std::env::var_os("FORGE_TEST_SIMULATE_NON_REFLINK_AUTO_EXEC").is_none() {
            let out = std::process::Command::new(std::env::current_exe().unwrap())
                .args([NAME, "--exact", "--test-threads=1"])
                .env("FORGE_TEST_SIMULATE_NON_REFLINK_AUTO_EXEC", "1")
                .env("FORGE_STORE_LINK_MODE", "auto")
                .env_remove("FORGE_STORE_NO_CLONE")
                .output()
                .unwrap();
            let stdout = String::from_utf8_lossy(&out.stdout);
            assert!(out.status.success() && stdout.contains("1 passed"), "{stdout}{}", String::from_utf8_lossy(&out.stderr));
            return;
        }
        if running_as_root() {
            return;
        }
        let dir = test_dir("auto-no-exec-hardlink");
        let store = Store::open(&dir.join("store")).unwrap();
        let dev = fs::metadata(&dir).unwrap().dev();
        reflink_cache::set(dev, dev, false);
        let old_mtime = SystemTime::now() - Duration::from_secs(300);

        // `.rlib` still gets 0444-hardlinked in `auto` mode on non-reflink filesystems.
        let rlib_bytes = b"rlib payload still hardlinks in auto mode".to_vec();
        let rlib_hashed = HashedBytes::new(rlib_bytes.clone());
        let rlib_src = dir.join("wt1/libauto.rlib");
        fs::create_dir_all(rlib_src.parent().unwrap()).unwrap();
        fs::write(&rlib_src, &rlib_bytes).unwrap();
        let rlib_pre = fs::symlink_metadata(&rlib_src).unwrap();
        assert_eq!(
            store
                .ingest_hashed_file_with_policy(&rlib_src, &rlib_hashed, IngestPolicy::AllowSharedHardlink, Some(&rlib_pre))
                .unwrap(),
            Method::Hardlink
        );
        assert_eq!(fs::symlink_metadata(&rlib_src).unwrap().permissions().mode() & 0o777, 0o444);

        // Build-scripts and proc-macro libraries MUST stay copied (`0755`, `nlink == 1`)
        // in `auto` mode on both Case A ingest, restore, and Case B ingest.
        for (name, payload) in [
            ("build_script_build", b"#!/bin/sh\nexit 0\n# auto build script".as_slice()),
            ("libmy_macro-abcd.so", b"\x7fELFauto-proc-macro-so".as_slice()),
            ("libmy_macro-abcd.dylib", b"\xcf\xfa\xed\xfeauto-proc-macro-dylib".as_slice()),
        ] {
            let wt1_file = dir.join("wt1").join(name);
            fs::write(&wt1_file, payload).unwrap();
            fs::set_permissions(&wt1_file, fs::Permissions::from_mode(0o755)).unwrap();
            fs::File::options().write(true).open(&wt1_file).unwrap().set_modified(old_mtime).unwrap();
            let wt1_pre = fs::symlink_metadata(&wt1_file).unwrap();
            let hashed = HashedBytes::new(payload.to_vec());

            assert_eq!(
                store
                    .ingest_hashed_file_with_policy(
                        &wt1_file,
                        &hashed,
                        IngestPolicy::AllowSharedExecHardlink(old_mtime),
                        Some(&wt1_pre),
                    )
                    .unwrap(),
                Method::Copy,
                "{name} Case A ingest must stay Copy in auto mode"
            );
            let wt1_md = fs::symlink_metadata(&wt1_file).unwrap();
            assert_eq!(wt1_md.nlink(), 1, "{name}");
            assert_eq!(wt1_md.permissions().mode() & 0o777, 0o755, "{name}");

            let out = Output {
                rel: name.into(),
                sha: hashed.sha().to_owned(),
                size: payload.len() as u64,
                exec: true,
            };
            let wt2_dest = dir.join("wt2").join(name);
            fs::create_dir_all(wt2_dest.parent().unwrap()).unwrap();
            let (_, restore_method) = store
                .stage_output_with_policy(
                    &out,
                    wt2_dest.clone(),
                    &mut Vec::new(),
                    RestorePolicy::AllowSharedExecHardlink,
                    Some(old_mtime),
                )
                .unwrap()
                .publish()
                .unwrap();
            assert_eq!(restore_method, Method::Copy, "{name} restore must stay Copy in auto mode");
            let wt2_md = fs::symlink_metadata(&wt2_dest).unwrap();
            assert_eq!(wt2_md.nlink(), 1, "{name}");
            assert_eq!(wt2_md.permissions().mode() & 0o777, 0o755, "{name}");

            let wt3_file = dir.join("wt3").join(name);
            fs::create_dir_all(wt3_file.parent().unwrap()).unwrap();
            fs::write(&wt3_file, payload).unwrap();
            fs::set_permissions(&wt3_file, fs::Permissions::from_mode(0o755)).unwrap();
            let wt3_pre = fs::symlink_metadata(&wt3_file).unwrap();
            assert_eq!(
                store
                    .ingest_hashed_file_with_policy(
                        &wt3_file,
                        &hashed,
                        IngestPolicy::AllowSharedExecHardlink(old_mtime),
                        Some(&wt3_pre),
                    )
                    .unwrap(),
                Method::Copy,
                "{name} Case B ingest must stay Copy in auto mode"
            );
            let wt3_md = fs::symlink_metadata(&wt3_file).unwrap();
            assert_eq!(wt3_md.nlink(), 1, "{name}");
            assert_eq!(wt3_md.permissions().mode() & 0o777, 0o755, "{name}");
        }

        let _ = fs::remove_dir_all(&dir);
    }

    #[cfg(unix)]
    #[test]
    fn reflink_cache_does_not_cache_per_file_einval() {
        assert!(reflink_cache::is_unsupported_error(&io::Error::from_raw_os_error(libc::EOPNOTSUPP)));
        assert!(reflink_cache::is_unsupported_error(&io::Error::from_raw_os_error(libc::ENOSYS)));
        assert!(!reflink_cache::is_unsupported_error(&io::Error::from_raw_os_error(libc::EINVAL)));
        assert!(!reflink_cache::is_unsupported_error(&io::Error::from_raw_os_error(libc::EEXIST)));
    }

    #[cfg(unix)]
    #[test]
    fn link_mode_copy_forces_single_pass_copy_and_rejects_corrupted_blob() {
        const NAME: &str = "store::tests::link_mode_copy_forces_single_pass_copy_and_rejects_corrupted_blob";
        if std::env::var("FORGE_STORE_LINK_MODE").ok().as_deref() != Some("copy") {
            let out = std::process::Command::new(std::env::current_exe().unwrap())
                .args([NAME, "--exact", "--test-threads=1"])
                .env("FORGE_STORE_LINK_MODE", "copy")
                .env_remove("FORGE_STORE_NO_CLONE")
                .output()
                .unwrap();
            let stdout = String::from_utf8_lossy(&out.stdout);
            assert!(out.status.success() && stdout.contains("1 passed"), "{stdout}{}", String::from_utf8_lossy(&out.stderr));
            return;
        }
        let dir = test_dir("link-mode-copy");
        let store = Store::open(&dir.join("store")).unwrap();
        let bytes = vec![0x5Au8; 256 * 1024 + 17];
        let sha = store.ingest_bytes(&bytes).unwrap();
        let dest = dir.join("target/libbig.rlib");
        fs::create_dir_all(dest.parent().unwrap()).unwrap();
        let before = SystemTime::now() - Duration::from_secs(2);
        assert_eq!(materialize(&store, &sha, &dest, false).unwrap(), Method::Copy);
        let md = fs::symlink_metadata(&dest).unwrap();
        assert_eq!(md.nlink(), 1);
        assert_eq!(md.permissions().mode() & 0o777, 0o644);
        assert!(md.modified().unwrap() >= before);
        assert_eq!(fs::read(&dest).unwrap(), bytes);

        // Corrupt one byte in the middle of the multi-chunk blob and verify
        // single-pass copy rejects it without overwriting `dest` or leaking temps.
        let mut corrupted = bytes.clone();
        corrupted[130_000] ^= 0xFF;
        fs::write(store.blob_path(&sha), &corrupted).unwrap();
        let output = Output { rel: "libbig.rlib".into(), sha: sha.clone(), size: bytes.len() as u64, exec: false };
        assert_eq!(
            store.stage_output(&output, dest.clone(), &mut Vec::new()).err().map(|e| e.kind()),
            Some(io::ErrorKind::InvalidData)
        );
        assert_eq!(fs::read(&dest).unwrap(), bytes);
        assert_eq!(fs::read_dir(dest.parent().unwrap()).unwrap().count(), 1, "no temp sibling left behind");
        let _ = fs::remove_dir_all(&dir);
    }

    #[cfg(any(target_os = "macos", target_os = "linux"))]
    #[test]
    fn independent_outputs_share_the_existing_blob() {
        let dir = test_dir("reclone");
        let store = Store::open(&dir.join("store")).unwrap();
        let bytes = vec![b'a'; 64 * 1024];
        let sha = hash::hex_of(&bytes);
        let first = dir.join("first");
        let second = dir.join("second");
        fs::write(&first, &bytes).unwrap();
        fs::write(&second, &bytes).unwrap();
        let expected_mode = fs::Permissions::from_mode(0o750);
        fs::set_permissions(&second, expected_mode.clone()).unwrap();
        let time = fs::metadata(&second).unwrap().modified().unwrap();
        if store.ingest_file(&first, &sha).unwrap() == Method::Clone {
            // macOS may attach provenance metadata even to a newly created
            // file. Ingesting the first file can clone it into the store,
            // but replacing an existing output must preserve such metadata.
            let inode = std::os::unix::fs::MetadataExt::ino(&fs::metadata(&second).unwrap());
            let plain = can_replace_clone(&second) && can_replace_clone(&store.blob_path(&sha));
            let method = store.ingest_file(&second, &sha).unwrap();
            assert_eq!(method, if plain { Method::Clone } else { Method::Copy });
            let metadata = fs::metadata(&second).unwrap();
            assert_eq!(metadata.permissions().mode() & 0o777, expected_mode.mode());
            assert_eq!(metadata.modified().unwrap(), time);
            if plain && let Some(bytes) = private_size(&second) {
                assert_eq!(bytes, 0);
            }
            if !plain {
                assert_eq!(std::os::unix::fs::MetadataExt::ino(&metadata), inode);
            }
            // In either case, a caller may write to its own file.
            fs::write(&second, b"edited").unwrap();
            assert_eq!(fs::read(&first).unwrap(), bytes);

            // Even same-sized corruption cannot overwrite a fresh output.
            fs::write(store.blob_path(&sha), vec![b'b'; bytes.len()]).unwrap();
            fs::write(&second, &bytes).unwrap();
            store.ingest_file(&second, &sha).unwrap();
            assert_eq!(fs::read(&second).unwrap(), bytes);
        }
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn inventory_counts_each_real_shard_once() {
        let dir = test_dir("shard-inventory");
        let store = Store::open(&dir.join("store")).unwrap();
        let sha = store.ingest_bytes(b"one blob").unwrap();
        let shard = store.blob_path(&sha).parent().unwrap().to_owned();
        let alias = shard.with_file_name("alias");
        #[cfg(unix)]
        std::os::unix::fs::symlink(&shard, &alias).unwrap();
        #[cfg(windows)]
        assert!(std::process::Command::new("cmd").args(["/d", "/c", "mklink", "/j"])
            .arg(&alias).arg(&shard).status().unwrap().success());
        assert_eq!(store.status().blobs, 1);
        assert!(root_entries(&alias).is_empty());
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn ingest_hashed_file_publishes_and_heals_damaged_blobs() {
        let dir = test_dir("ingest-hashed");
        let mut store = Store::open(&dir.join("store")).unwrap();
        store.verify_reads = false;
        let payload = b"compiled artifact bytes".to_vec();
        let hashed = HashedBytes::new(payload.clone());
        let src = dir.join("out.rlib");
        fs::write(&src, &payload).unwrap();

        // First ingest stores the bytes.
        store.ingest_hashed_file(&src, &hashed).unwrap();
        let blob = store.blob_path(hashed.sha());
        assert_eq!(store.read_blob(hashed.sha()).unwrap(), payload);

        // Truncated blob is always detected by size mismatch and healed.
        fs::write(&blob, b"short").unwrap();
        store.ingest_hashed_file(&src, &hashed).unwrap();
        assert_eq!(store.read_blob(hashed.sha()).unwrap(), payload);

        // Same-size corruption: a failed read sets `saw_invalid_data`, so the
        // fallback recompile re-verifies and heals the blob even with verify_reads off.
        fs::write(&blob, b"COMPILED ARTIFACT BYTES").unwrap();
        assert_eq!(store.read_blob(hashed.sha()).unwrap_err().kind(), io::ErrorKind::InvalidData);
        assert!(blob.exists(), "verify_reads=false leaves the blob for rebuild to replace");
        store.ingest_hashed_file(&src, &hashed).unwrap();
        assert_eq!(store.read_blob(hashed.sha()).unwrap(), payload);

        // With verify_reads=true (FORGE_STORE_VERIFY=1), same-size corruption is
        // healed on ingest even without a prior read failure on this Store instance.
        let mut strict = Store::open(&dir.join("store")).unwrap();
        strict.verify_reads = true;
        fs::write(&blob, b"COMPILED ARTIFACT BYTES").unwrap();
        strict.ingest_hashed_file(&src, &hashed).unwrap();
        assert_eq!(strict.read_blob(hashed.sha()).unwrap(), payload);

        fs::remove_dir_all(dir).unwrap();
    }

    /// Writes `bytes` to `path`, last modified `age` ago.
    fn write_aged(path: &Path, bytes: &[u8], age: Duration) -> PathBuf {
        fs::create_dir_all(path.parent().unwrap()).unwrap();
        fs::write(path, bytes).unwrap();
        fs::File::options().write(true).open(path).unwrap().set_modified(SystemTime::now() - age).unwrap();
        path.to_path_buf()
    }

    const HOURS_2: Duration = Duration::from_secs(2 * 3600);

    /// The legacy `v1/` beside `v2/` is no build's: `gc` reclaims what has
    /// not changed within [`LEGACY_V1_GRACE`] whatever its options (the
    /// default 30 days included), keeps what has (an older Forge may be
    /// writing it), `--all` included, and removes the directories it empties.
    #[test]
    fn gc_reclaims_legacy_v1_past_its_grace_whatever_the_options() {
        let dir = test_dir("gc-legacy-v1");
        let root = dir.join("store");
        let store = Store::open(&root).unwrap();
        let old = [
            write_aged(&root.join("v1/blobs/ab/old"), b"old blob", HOURS_2),
            write_aged(&root.join("v1/units/ef/key1/key2"), b"old manifest", HOURS_2),
            write_aged(&root.join("v1/stats.log"), b"hit 1\n", HOURS_2),
        ];
        let old_len = (b"old blob".len() + b"old manifest".len() + b"hit 1\n".len()) as u64;
        let fresh = write_aged(&root.join("v1/blobs/cd/fresh"), b"fresh blob", Duration::from_secs(60));
        let fresh_len = b"fresh blob".len() as u64;
        let st = store.status();
        assert_eq!(st.legacy_bytes, old_len + fresh_len);
        assert_eq!(st.bytes(), 0, "legacy v1 is outside the store's budget");

        let r = store.gc(&GcOpts { older_than: Some(Duration::from_secs(30 * 86400)), max_bytes: None, all: false }).unwrap();
        assert!(old.iter().all(|p| !p.exists()), "legacy v1 past its grace must go, however recent");
        assert!(fresh.exists());
        assert_eq!(r.bytes_freed, old_len);
        assert!(!root.join("v1/units").exists() && !root.join("v1/blobs/ab").exists(), "emptied directories must go");
        assert_eq!(store.status().legacy_bytes, fresh_len);

        let all = GcOpts { older_than: None, max_bytes: None, all: true };
        assert_eq!(store.gc(&all).unwrap().bytes_freed, 0);
        assert!(fresh.exists(), "--all must keep what an older Forge may be writing");

        write_aged(&fresh, b"fresh blob", LEGACY_V1_GRACE);
        let r = store.gc(&GcOpts { older_than: None, max_bytes: None, all: false }).unwrap();
        assert_eq!(r.bytes_freed, fresh_len);
        assert!(!root.join("v1").exists(), "an emptied v1 must go");
        assert!(root.join("v2").is_dir());
        assert_eq!(store.status().legacy_bytes, 0);

        // Also when `v2/` has not been created yet (e.g. `Store::new`).
        let legacy_only = dir.join("legacy-only");
        write_aged(&legacy_only.join("v1/blobs/ab/old"), b"legacy only bytes", HOURS_2);
        let r = Store::new(&legacy_only).gc(&GcOpts { older_than: Some(Duration::from_secs(30 * 86400)), max_bytes: None, all: false }).unwrap();
        assert_eq!(r.bytes_freed, b"legacy only bytes".len() as u64);
        assert!(!legacy_only.join("v1").exists());
        assert!(!legacy_only.join("v2").exists());

        // Nonexistent store returns an empty report without creating anything.
        let missing = dir.join("missing");
        let empty = Store::new(&missing).gc(&GcOpts { older_than: None, max_bytes: None, all: true }).unwrap();
        assert_eq!((empty.units_removed, empty.blobs_removed, empty.bytes_freed), (0, 0, 0));
        assert!(!missing.exists());

        // A non-directory `v2` fails cleanly.
        let bad_v2 = dir.join("bad-v2");
        fs::create_dir_all(&bad_v2).unwrap();
        fs::write(bad_v2.join("v2"), b"not a dir").unwrap();
        assert!(Store::new(&bad_v2).gc(&GcOpts { older_than: None, max_bytes: None, all: false }).is_err());

        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn gc_preserves_unrelated_files_under_v1() {
        let dir = test_dir("gc-legacy-v1-unrelated");
        let root = dir.join("store");
        let store = Store::open(&root).unwrap();
        let all = GcOpts { older_than: None, max_bytes: None, all: true };

        // 1. A user-owned `<root>/v1/` with no Forge `blobs/` or `units/` is never touched.
        let note = write_aged(&root.join("v1/notes/deep/important.txt"), b"do not delete", HOURS_2);
        assert_eq!(store.status().legacy_bytes, 0);
        assert_eq!(store.gc(&all).unwrap().bytes_freed, 0);
        assert!(note.exists(), "unrelated v1/ file must survive gc --all");

        // 2. Even when `<root>/v1/` IS a Forge v1 store (`v1/blobs/` exists),
        // unknown directories/files under `v1/` are neither counted nor
        // removed, while Forge's own `v1/blobs/` is cleaned.
        write_aged(&root.join("v1/blobs/ab/old"), b"forge old blob", HOURS_2);
        assert_eq!(store.status().legacy_bytes, b"forge old blob".len() as u64);
        assert_eq!(store.gc(&all).unwrap().bytes_freed, b"forge old blob".len() as u64);
        assert!(!root.join("v1/blobs").exists(), "Forge v1/blobs should be removed");
        assert_eq!(fs::read(&note).unwrap(), b"do not delete");

        fs::remove_dir_all(dir).unwrap();
    }

    /// Backdates `link` itself, never what it points to.
    #[cfg(unix)]
    fn backdate_link(link: &Path, age: Duration) {
        use std::os::unix::ffi::OsStrExt;
        let secs = (SystemTime::now() - age).duration_since(UNIX_EPOCH).unwrap().as_secs();
        let at = libc::timespec { tv_sec: libc::time_t::try_from(secs).unwrap(), tv_nsec: 0 };
        let path = std::ffi::CString::new(link.as_os_str().as_bytes()).unwrap();
        // SAFETY: `path` is NUL-terminated and `[at, at]` is the two-entry array `utimensat` reads.
        let rc = unsafe { libc::utimensat(libc::AT_FDCWD, path.as_ptr(), [at, at].as_ptr(), libc::AT_SYMLINK_NOFOLLOW) };
        assert_eq!(rc, 0, "{}", io::Error::last_os_error());
    }

    #[cfg(unix)]
    #[test]
    fn gc_never_follows_symlinks_in_legacy_v1() {
        let dir = test_dir("gc-legacy-v1-symlinks");
        let root = dir.join("store");
        let store = Store::open(&root).unwrap();
        let ancient = SystemTime::now() - Duration::from_secs(60 * 86400);

        // 1. Symlinked `<root>/v1 -> outside` (even with `outside/blobs/...`).
        let outside_v1 = dir.join("outside-v1");
        let victim1 = outside_v1.join("blobs/ab/keep");
        fs::create_dir_all(victim1.parent().unwrap()).unwrap();
        fs::write(&victim1, b"precious-v1").unwrap();
        fs::File::options().write(true).open(&victim1).unwrap().set_modified(ancient).unwrap();
        std::os::unix::fs::symlink(&outside_v1, root.join("v1")).unwrap();
        backdate_link(&root.join("v1"), HOURS_2);
        assert_eq!(store.status().legacy_bytes, 0, "a symlinked v1 is not counted");

        store.gc(&GcOpts {
            older_than: Some(Duration::from_secs(30 * 86400)),
            max_bytes: None,
            all: false,
        }).unwrap();
        assert!(victim1.exists(), "30-day gc must never follow a symlinked v1");
        store.gc(&GcOpts {
            older_than: None,
            max_bytes: None,
            all: true,
        }).unwrap();
        assert!(victim1.exists(), "gc --all must never follow a symlinked v1");
        fs::remove_file(root.join("v1")).unwrap();

        // 2. Real `<root>/v1` with symlinked `<root>/v1/blobs -> outside` and no `v1/units`.
        let outside_blobs = dir.join("outside-blobs");
        let victim2 = outside_blobs.join("ab/keep");
        fs::create_dir_all(victim2.parent().unwrap()).unwrap();
        fs::write(&victim2, b"precious-blobs").unwrap();
        fs::File::options().write(true).open(&victim2).unwrap().set_modified(ancient).unwrap();
        fs::create_dir_all(root.join("v1")).unwrap();
        std::os::unix::fs::symlink(&outside_blobs, root.join("v1/blobs")).unwrap();

        store.gc(&GcOpts {
            older_than: None,
            max_bytes: None,
            all: true,
        }).unwrap();
        assert!(victim2.exists(), "gc must never treat symlinked v1/blobs as a Forge store");
        fs::remove_file(root.join("v1/blobs")).unwrap();

        // 3. Real Forge `<root>/v1/blobs` containing a symlinked shard `v1/blobs/ab -> outside`.
        let outside_shard = dir.join("outside-shard");
        let victim3 = outside_shard.join("keep");
        fs::create_dir_all(&outside_shard).unwrap();
        fs::write(&victim3, b"precious-shard").unwrap();
        fs::File::options().write(true).open(&victim3).unwrap().set_modified(ancient).unwrap();
        fs::create_dir_all(root.join("v1/blobs")).unwrap();
        let shard_link = root.join("v1/blobs/ab");
        std::os::unix::fs::symlink(&outside_shard, &shard_link).unwrap();
        assert_eq!(store.status().legacy_bytes, 0, "a symlinked shard is not counted");

        let all = GcOpts { older_than: None, max_bytes: None, all: true };
        store.gc(&all).unwrap();
        assert!(fs::symlink_metadata(&shard_link).is_ok(), "a link within the grace must stay");
        assert!(victim3.exists(), "gc --all must never delete files through symlinked v1/blobs/ab");
        // Past the grace, the link itself goes, never what it points to.
        backdate_link(&shard_link, HOURS_2);
        store.gc(&all).unwrap();
        assert!(fs::symlink_metadata(&shard_link).is_err() && !root.join("v1").exists());
        assert_eq!(fs::read(&victim3).unwrap(), b"precious-shard");

        fs::remove_dir_all(dir).unwrap();
    }

    /// The collection after builds reclaims legacy `v1/` past its grace
    /// whether the store is within its budget, busy, or has no `v2/` yet (a
    /// C/C++ object cache only an older Forge filled).
    #[test]
    fn auto_gc_reclaims_legacy_v1_whatever_the_budget() {
        let dir = test_dir("gc-auto-legacy-v1");
        let root = dir.join("store");
        let store = Store::open(&root).unwrap();
        let old = write_aged(&root.join("v1/blobs/ab/old"), b"old", HOURS_2);
        let fresh = write_aged(&root.join("v1/blobs/cd/fresh"), b"fresh", Duration::ZERO);
        assert_eq!(store.auto_gc(u64::MAX).unwrap(), AutoGc::WithinBudget);
        assert!(!old.exists() && fresh.exists());

        // A build storing a unit holds off `v2/`'s collection, not `v1/`'s.
        write_aged(&fresh, b"fresh", HOURS_2);
        let _writer = store.write_lock().unwrap().unwrap();
        assert!(store.try_gc(&GcOpts { older_than: None, max_bytes: Some(0), all: false }).unwrap().is_none());
        assert!(!root.join("v1").exists());

        let cache = dir.join("native-cache");
        let cached = write_aged(&cache.join("v1/units/ab/k1/k2"), b"old", HOURS_2);
        assert_eq!(Store::new(&cache).auto_gc(u64::MAX).unwrap(), AutoGc::WithinBudget);
        assert!(!cached.exists() && !cache.join("v1").exists() && !cache.join("v2").exists());
        let _ = fs::remove_dir_all(&dir);
    }

    /// A unit directory `gc` cannot list hides units whose files are still
    /// in use: the collection fails instead of removing them as unreferenced.
    #[cfg(unix)]
    #[test]
    fn gc_removes_nothing_when_it_cannot_list_every_unit() {
        use std::os::unix::fs::PermissionsExt;
        if running_as_root() {
            return; // Permissions do not stop root.
        }
        let dir = test_dir("gc-unlisted-units");
        let store = Store::open(&dir.join("store")).unwrap();
        let unit = put(&store, &dir, &"a".repeat(64), &"1".repeat(64), "kept", b"still used");
        let sha = &unit.outputs[0].sha;
        let opts = GcOpts { older_than: Some(Duration::from_secs(30 * 86400)), max_bytes: None, all: false };
        let k1_dir = store.unit_dir(&"a".repeat(64));
        // Unreadable (`0o000`), or listed but not searchable (`0o400`: the
        // names are there, the manifests' metadata is not).
        let dirs = [store.root.join("units"), k1_dir.parent().unwrap().to_path_buf(), k1_dir.clone()];
        for (unlisted, mode) in dirs.iter().map(|d| (d, 0o000)).chain([(&k1_dir, 0o400)]) {
            fs::set_permissions(unlisted, fs::Permissions::from_mode(mode)).unwrap();
            let gc = store.gc(&opts);
            fs::set_permissions(unlisted, fs::Permissions::from_mode(0o700)).unwrap();
            let err = gc.expect_err("gc must fail when it cannot see every unit");
            assert!(err.to_string().contains(&unlisted.display().to_string()), "{err}");
            assert_eq!(store.read_blob(sha).unwrap(), b"still used", "{} at {mode:o}", unlisted.display());
        }
        let r = store.gc(&opts).unwrap();
        assert_eq!((r.units_kept, r.blobs_removed), (1, 0));
        assert_eq!(store.read_blob(sha).unwrap(), b"still used");
        let _ = fs::remove_dir_all(&dir);
    }

    /// A unit whose manifest can be neither read nor removed is not a
    /// collection's to sweep: the files it names may still be in use, and
    /// an unreadable manifest does not say which ones.
    #[cfg(unix)]
    #[test]
    fn gc_fails_instead_of_removing_the_files_of_an_unreadable_manifest() {
        use std::os::unix::fs::PermissionsExt;
        if running_as_root() {
            return; // Permissions do not stop root.
        }
        let dir = test_dir("gc-unreadable-manifest");
        let store = Store::open(&dir.join("store")).unwrap();
        let unit = put(&store, &dir, &"a".repeat(64), &"1".repeat(64), "kept", b"still used");
        let sha = unit.outputs[0].sha.clone();
        let manifest = store.unit_dir(&"a".repeat(64)).join("1".repeat(64));
        let unit_dir = manifest.parent().unwrap().to_path_buf();
        let set = |path: &Path, mode: u32| fs::set_permissions(path, fs::Permissions::from_mode(mode)).unwrap();
        set(&manifest, 0o000);
        set(&unit_dir, 0o500);
        let opts = GcOpts { older_than: None, max_bytes: None, all: false };
        let gc = store.gc(&opts);
        set(&unit_dir, 0o700);
        set(&manifest, 0o600);
        let err = gc.expect_err("a collection must not sweep a unit it cannot read");
        assert!(err.to_string().contains(&manifest.display().to_string()), "{err}");
        assert_eq!(store.read_blob(&sha).unwrap(), b"still used", "the unit's files are still in use");
        // Readable again, `--all` takes the unit and its files.
        let r = store.gc(&GcOpts { all: true, ..opts }).unwrap();
        assert_eq!((r.units_removed, r.blobs_removed), (1, 2));
        assert!(store.read_blob(&sha).is_err());
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn gc_prunes_old_units_and_only_unreferenced_blobs() {
        let dir = test_dir("gc");
        let store = Store::open(&dir.join("store")).unwrap();
        let old = put(&store, &dir, &"a".repeat(64), &"1".repeat(64), "old", b"old output");
        let new = put(&store, &dir, &"b".repeat(64), &"2".repeat(64), "new", b"new output");
        let shared = put(&store, &dir, &"c".repeat(64), &"3".repeat(64), "old2", b"new output");
        let ancient = SystemTime::now() - Duration::from_secs(90 * 86400);
        for k in ["a", "c"] {
            let path = store.unit_dir(&k.repeat(64)).join((if k == "a" { "1" } else { "3" }).repeat(64));
            fs::File::options().write(true).open(path).unwrap().set_modified(ancient).unwrap();
        }
        let opts = GcOpts { older_than: Some(Duration::from_secs(30 * 86400)), max_bytes: None, all: false };
        let r = store.gc(&opts).unwrap();
        assert_eq!((r.units_removed, r.units_kept), (2, 1));
        assert_eq!(r.blobs_removed, 1, "only the blob no live unit refers to");
        assert!(store.read_blob(&old.outputs[0].sha).is_err());
        assert_eq!(store.read_blob(&new.outputs[0].sha).unwrap(), b"new output");
        assert_eq!(shared.outputs[0].sha, new.outputs[0].sha);
        assert!(store.manifests(&"a".repeat(64)).next().is_none());
        assert_eq!(store.manifests(&"b".repeat(64)).count(), 1);
        // Nothing to do the second time.
        let r = store.gc(&opts).unwrap();
        assert_eq!((r.units_removed, r.blobs_removed), (0, 0));
        // A size limit evicts least recently used units first.
        put(&store, &dir, &"d".repeat(64), &"4".repeat(64), "big", &[7u8; 4096]);
        store.touch(&store.unit_dir(&"d".repeat(64)).join("4".repeat(64)));
        let budget = 4096 + 8 + fs::metadata(store.unit_dir(&"d".repeat(64)).join("4".repeat(64))).unwrap().len();
        let r = store.gc(&GcOpts { older_than: None, max_bytes: Some(budget), all: false }).unwrap();
        assert_eq!((r.units_removed, r.units_kept), (1, 1));
        assert!(store.read_blob(&new.outputs[0].sha).is_err());
        // A file no unit names goes however new it is.
        let orphan = store.ingest_bytes(b"orphan").unwrap();
        let r = store.gc(&GcOpts { older_than: None, max_bytes: None, all: false }).unwrap();
        assert_eq!(r.blobs_removed, 1);
        let status = store.status();
        assert_eq!(r.bytes_left, status.bytes());
        assert!(store.read_blob(&orphan).is_err());
        let r = store.gc(&GcOpts { older_than: None, max_bytes: None, all: true }).unwrap();
        assert_eq!(r.units_kept, 0);
        assert_eq!(r.bytes_left, 0);
        assert_eq!(store.status().blobs, 0);
        let _ = fs::remove_dir_all(&dir);
    }

    /// `max_size` bounds what `verify` quarantined too: quarantined files go
    /// in the units' LRU order, and a quarantined link is not followed.
    #[cfg(unix)]
    #[test]
    fn quarantine_shares_the_size_budget() {
        let dir = test_dir("gc-quarantine");
        let store = Store::open(&dir.join("store")).unwrap();
        let (old, new) = ("a".repeat(64), "b".repeat(64));
        put(&store, &dir, &old, &"1".repeat(64), "old", &[1; 300]);
        put(&store, &dir, &new, &"2".repeat(64), "new", &[2; 300]);
        fs::create_dir_all(store.quarantine_dir()).unwrap();
        let quarantined = store.quarantine_dir().join("blob.1");
        fs::write(&quarantined, [0; 500]).unwrap();
        let outside = dir.join("outside");
        fs::write(&outside, [0; 10_000]).unwrap();
        std::os::unix::fs::symlink(&outside, store.quarantine_dir().join("link.2")).unwrap();
        let now = SystemTime::now();
        let (old_unit, new_unit) = (store.unit_dir(&old).join("1".repeat(64)), store.unit_dir(&new).join("2".repeat(64)));
        for (path, seconds_ago) in [(&quarantined, 30), (&old_unit, 20), (&new_unit, 10)] {
            fs::File::options().write(true).open(path).unwrap().set_modified(now - Duration::from_secs(seconds_ago)).unwrap();
        }
        let manifests = fs::metadata(&old_unit).unwrap().len() + fs::metadata(&new_unit).unwrap().len();
        let st = store.status();
        assert_eq!((st.manifest_bytes, st.quarantine_bytes), (manifests, 500));
        assert_eq!(st.bytes(), manifests + 300 + 300 + 8 + 500);

        // Under the budget, all of it is counted as left.
        let r = store.gc(&GcOpts { older_than: None, max_bytes: None, all: false }).unwrap();
        assert_eq!(r.bytes_left, st.bytes());

        // The newest unit fits; the quarantined file, older, goes first (not
        // counted as a blob), then the old unit and its output.
        let budget = fs::metadata(&new_unit).unwrap().len() + 300 + 8;
        let r = store.gc(&GcOpts { older_than: None, max_bytes: Some(budget), all: false }).unwrap();
        assert_eq!((r.units_removed, r.units_kept, r.blobs_removed, r.bytes_left), (1, 1, 1, budget));
        assert_eq!(store.status().bytes(), budget);
        assert!(!quarantined.exists() && outside.exists());
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn key_records_live_as_long_as_their_units() {
        let dir = test_dir("key-records");
        let store = Store::open(&dir.join("store")).unwrap();
        let (live, gone) = ("a".repeat(64), "b".repeat(64));
        put(&store, &dir, &live, &"1".repeat(64), "live", b"live output");
        store.write_key_record("serde", &live, "live record").unwrap();
        store.write_key_record("serde", &gone, "orphan record").unwrap();
        store.write_key_record("syn", &gone, "other package").unwrap();
        assert!(store.write_key_record("serde", "../escape", "x").is_err());
        let texts = |package| store.key_records(package, 10).into_iter().map(|(_, _, text)| text).collect::<std::collections::BTreeSet<_>>();
        assert_eq!(texts("serde"), ["live record".to_owned(), "orphan record".to_owned()].into());
        assert_eq!(store.key_records("serde", 1).len(), 1);
        // A record is not a manifest: `verify` does not see them, and
        // `status` counts their bytes, not units.
        assert_eq!((store.status().units, store.verify(true).problems.len()), (1, 0));
        // `gc` drops the records of units that are gone, and the packages
        // left without any.
        let keep = GcOpts { older_than: None, max_bytes: None, all: false };
        store.gc(&keep).unwrap();
        assert_eq!(texts("serde"), ["live record".to_owned()].into());
        assert!(texts("syn").is_empty() && !store.keys_dir("syn").exists());
        store.gc(&GcOpts { all: true, ..keep }).unwrap();
        assert!(texts("serde").is_empty());
        let _ = fs::remove_dir_all(&dir);
    }

    /// Under `store.max_size`, key records count like the rest of the
    /// store, quarantined files included: the collection after builds
    /// reaches its target by evicting units with their records, in the same
    /// LRU order as quarantined files, and leaves no record without its unit.
    #[test]
    fn key_records_count_toward_the_collection_after_builds() {
        let dir = test_dir("gc-auto-keys");
        let store = Store::open(&dir.join("store")).unwrap();
        let now = SystemTime::now();
        let age = |path: &Path, minutes: u64| fs::File::options().write(true).open(path).unwrap().set_modified(now - Duration::from_secs(60 * minutes)).unwrap();
        // Unit `n`, last used `100 - n` minutes ago, its record most of its size.
        let units: Vec<PathBuf> = (0..10u64)
            .map(|n| {
                let k1 = format!("{n:064x}");
                put(&store, &dir, &k1, &"1".repeat(64), &format!("unit{n}"), &[n as u8; 100]);
                store.write_key_record("serde", &k1, &"r".repeat(2000)).unwrap();
                let manifest = store.unit_dir(&k1).join("1".repeat(64));
                age(&manifest, 100 - n);
                manifest
            })
            .collect();
        // Older than every unit: the first to go.
        fs::create_dir_all(store.quarantine_dir()).unwrap();
        let quarantined = store.quarantine_dir().join("damaged");
        fs::write(&quarantined, [0; 500]).unwrap();
        age(&quarantined, 200);
        let st = store.status();
        assert_eq!((st.units, st.quarantine_bytes), (10, 500));
        assert!(st.manifest_bytes > 10 * 2000);

        let max = st.bytes() - 1;
        let target = auto_gc_target(max);
        assert_eq!(store.auto_gc(max).unwrap(), AutoGc::Collected);
        let after = store.status().bytes();
        assert!(after <= target, "{after} bytes left over a target of {target}");
        assert!(!quarantined.exists());
        let gone = units.iter().take_while(|m| !m.exists()).count();
        assert!(gone > 0 && units[gone..].iter().all(|m| m.exists()), "evicted out of LRU order");
        let mut recorded: Vec<String> = store.key_records("serde", usize::MAX).into_iter().map(|(k1, _, _)| k1).collect();
        recorded.sort();
        let stored: Vec<String> = (gone as u64..10).map(|n| format!("{n:064x}")).collect();
        assert_eq!(recorded, stored);
        let _ = fs::remove_dir_all(&dir);
    }

    /// A key record is a regular file in directories of the store: a link
    /// or a directory in its place, or a linked directory on its way, is
    /// no record, and a link is neither followed nor counted.
    #[cfg(unix)]
    #[test]
    fn key_records_are_files_in_the_store_never_links() {
        let dir = test_dir("key-record-links");
        let store = Store::open(&dir.join("store")).unwrap();
        let (file, link, folder) = ("a".repeat(64), "b".repeat(64), "c".repeat(64));
        assert!(!store.has_key_record("serde", &file));
        store.write_key_record("serde", &file, "record").unwrap();
        assert!(store.has_key_record("serde", &file));
        assert!(!store.has_key_record("serde", "../escape"));
        let outside = dir.join("outside");
        fs::write(&outside, [0; 10_000]).unwrap();
        std::os::unix::fs::symlink(&outside, store.keys_dir("serde").join(&link)).unwrap();
        fs::create_dir(store.keys_dir("serde").join(&folder)).unwrap();
        assert!(!store.has_key_record("serde", &link) && !store.has_key_record("serde", &folder));
        assert_eq!(store.status().manifest_bytes, "record".len() as u64);
        // A package directory that is a link: nothing in it is a record.
        std::os::unix::fs::symlink(store.keys_dir("serde"), store.keys_dir("syn")).unwrap();
        assert!(!store.has_key_record("syn", &file));
        assert!(store.key_records("syn", 10).is_empty());
        // `gc` removes the link (no unit is stored under its name), not what
        // it points to.
        store.gc(&GcOpts { older_than: None, max_bytes: None, all: false }).unwrap();
        assert!(outside.exists() && !store.keys_dir("serde").join(&link).exists());
        let _ = fs::remove_dir_all(&dir);
    }

    /// Key records count in `status` and `gc --max-size` like the manifests
    /// they describe: shared by the units of their key, like a blob, a
    /// record goes with the last of them, and the budget holds for all.
    #[test]
    fn key_records_share_the_size_budget_with_their_units() {
        let dir = test_dir("gc-keys");
        let store = Store::open(&dir.join("store")).unwrap();
        let (old, new) = ("a".repeat(64), "b".repeat(64));
        let units = [(&old, "1".repeat(64), 1u8, 30), (&old, "2".repeat(64), 2, 20), (&new, "3".repeat(64), 3, 10)];
        let now = SystemTime::now();
        let mut manifest = Vec::new();
        for (k1, k2, byte, seconds_ago) in &units {
            put(&store, &dir, k1, k2, &format!("out{byte}"), &[*byte; 300]);
            let path = store.unit_dir(k1).join(k2);
            fs::File::options().write(true).open(&path).unwrap().set_modified(now - Duration::from_secs(*seconds_ago)).unwrap();
            manifest.push(fs::metadata(&path).unwrap().len());
        }
        store.write_key_record("serde", &old, &"o".repeat(1000)).unwrap();
        store.write_key_record("serde", &new, &"n".repeat(1000)).unwrap();
        let st = store.status();
        assert_eq!(st.manifest_bytes, manifest.iter().sum::<u64>() + 2000);
        // Three outputs, and the diagnostics all of them share.
        assert_eq!(st.blob_bytes, 3 * 300 + 8);
        let total = st.manifest_bytes + st.blob_bytes;

        // Within the budget, all of it is left.
        let r = store.gc(&GcOpts { older_than: None, max_bytes: None, all: false }).unwrap();
        assert_eq!(r.bytes_left, total);

        // The oldest unit goes alone: the other unit of its key keeps the record.
        let budget = total - manifest[0] - 300;
        let r = store.gc(&GcOpts { older_than: None, max_bytes: Some(budget), all: false }).unwrap();
        assert_eq!((r.units_removed, r.units_kept, r.bytes_left), (1, 2, budget));
        assert_eq!(store.key_records("serde", 10).len(), 2);

        // The last unit of a key takes its record along.
        let budget = manifest[2] + 1000 + 300 + 8;
        let r = store.gc(&GcOpts { older_than: None, max_bytes: Some(budget), all: false }).unwrap();
        assert_eq!((r.units_removed, r.units_kept, r.bytes_left), (1, 1, budget));
        let st = store.status();
        assert_eq!(st.manifest_bytes + st.blob_bytes, budget);
        let left = store.key_records("serde", 10).into_iter().map(|(k1, _, _)| k1).collect::<Vec<_>>();
        assert_eq!(left, [new]);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn lto_objects_share_the_size_budget_with_units() {
        let dir = test_dir("gc-lto");
        let store = Store::open(&dir.join("store")).unwrap();
        let unit = put(&store, &dir, &"a".repeat(64), &"1".repeat(64), "lib", &[7; 64]);
        let unit_path = store.unit_dir(&"a".repeat(64)).join("1".repeat(64));
        let objects = store.lto_dir().join("deps-key");
        fs::create_dir_all(&objects).unwrap();
        let old = objects.join("old.pruned");
        let library = objects.join("cache.library");
        let local = objects.join("cache.local");
        let recent = objects.join("recent.o");
        fs::write(&old, [0; 150]).unwrap();
        fs::write(&library, [0; 12]).unwrap();
        fs::write(&local, [0; 6]).unwrap();
        fs::write(&recent, [0; 40]).unwrap();
        let now = SystemTime::now();
        for (path, seconds_ago) in [(&local, 45), (&library, 40), (&old, 30), (&unit_path, 20), (&recent, 10)] {
            fs::File::options().write(true).open(path).unwrap()
                .set_modified(now - Duration::from_secs(seconds_ago)).unwrap();
        }

        // Status includes objects and ordinary blobs, including diagnostics.
        assert_eq!(store.status().blob_bytes, 64 + 8 + 150 + 12 + 6 + 40);
        let budget = 112 + fs::metadata(&unit_path).unwrap().len();
        let mut opts = GcOpts { older_than: None, max_bytes: Some(budget), all: false };
        let report = store.gc(&opts).unwrap();
        assert_eq!((report.units_removed, report.blobs_removed, report.bytes_freed), (0, 3, 168));
        assert_eq!(report.bytes_left, budget);
        assert!(store.read_blob(&unit.outputs[0].sha).is_ok());
        assert!(!old.exists() && !local.exists());
        assert!(recent.exists());
        assert_eq!(store.status().blob_bytes, 112);

        opts.max_bytes = Some(40);
        let report = store.gc(&opts).unwrap();
        assert_eq!((report.units_removed, report.blobs_removed), (1, 2));
        assert_eq!(report.bytes_left, 40);
        assert_eq!(store.status().blob_bytes, 40);
        assert!(recent.exists());
        let _ = fs::remove_dir_all(&dir);
    }

    /// `forge store gc --max-size 8G` before each build: each run evicts
    /// units, and the files only they named, minutes old, used to stay
    /// outside the size budget (47 GB left over an 8 GB cap).
    #[test]
    fn max_size_also_bounds_files_earlier_evictions_left() {
        let dir = test_dir("gc-max-size-orphans");
        let store = Store::open(&dir.join("store")).unwrap();
        let evicted = put(&store, &dir, &"a".repeat(64), &"1".repeat(64), "evicted", &[1; 4096]);
        put(&store, &dir, &"b".repeat(64), &"2".repeat(64), "kept", &[2; 64]);
        fs::remove_file(store.unit_dir(&"a".repeat(64)).join("1".repeat(64))).unwrap();
        let live = store.status();
        let budget = 64 + 8 + live.manifest_bytes;
        assert!(live.bytes() > budget);

        let r = store.gc(&GcOpts { older_than: None, max_bytes: Some(budget), all: false }).unwrap();
        assert_eq!((r.units_removed, r.units_kept, r.blobs_removed, r.bytes_freed), (0, 1, 1, 4096));
        assert_eq!(r.bytes_left, budget);
        let after = store.status();
        assert_eq!(after.bytes(), budget);
        assert!(store.read_blob(&evicted.outputs[0].sha).is_err());
        let _ = fs::remove_dir_all(&dir);
    }

    /// Above `--max-size`, binaries and test harnesses go before the
    /// libraries builds reuse, however recently each was used, and each
    /// group goes least recently used first, the libraries with whole-program
    /// objects and quarantined files. A manifest without the mark (as older
    /// forge wrote them) is a library.
    #[test]
    fn max_size_evicts_final_links_before_libraries() {
        let dir = test_dir("gc-final-links-first");
        let store = Store::open(&dir.join("store")).unwrap();
        let k2 = "1".repeat(64);
        let unit = |k1: &str| store.unit_dir(&k1.repeat(64)).join(&k2);
        let final_link = |k1: &str, name: &str, content: &[u8]| {
            let mut m = put(&store, &dir, &k1.repeat(64), &k2, name, content);
            m.final_link = true;
            store.write_manifest(&k1.repeat(64), &k2, &m).unwrap();
            m
        };
        let older_blob = store.ingest_bytes(&[3; 300]).unwrap();
        let stderr = store.ingest_bytes(b"warning\n").unwrap();
        let older = format!("forge-manifest\t2\ncrate\tolder\ncreated\t1\nms\t5\nout\t{older_blob}\t300\t0\tlibolder.rlib\nstderr\t{stderr}\nstdout\t\nend\n");
        store.write_file(&unit("a"), older.as_bytes()).unwrap();
        put(&store, &dir, &"b".repeat(64), &k2, "lib", &[4; 200]);
        let bin = final_link("c", "bin", &[5; 1000]);
        let test = final_link("d", "test", &[6; 700]);
        let objects = store.lto_dir().join("deps-key");
        fs::create_dir_all(&objects).unwrap();
        let object = objects.join("whole.o");
        fs::write(&object, [0; 30]).unwrap();
        fs::create_dir_all(store.quarantine_dir()).unwrap();
        let quarantined = store.quarantine_dir().join("blob.1");
        fs::write(&quarantined, [0; 40]).unwrap();
        let now = SystemTime::now();
        for (path, seconds_ago) in [(quarantined.clone(), 300), (object.clone(), 200), (unit("a"), 100), (unit("b"), 50), (unit("c"), 40), (unit("d"), 10)] {
            fs::File::options().write(true).open(path).unwrap().set_modified(now - Duration::from_secs(seconds_ago)).unwrap();
        }
        let size = |path: PathBuf| fs::metadata(path).unwrap().len();
        let on_disk = || store.status().bytes();
        let gc = |max| store.gc(&GcOpts { older_than: None, max_bytes: Some(max), all: false }).unwrap();
        let alive = |k1: &str| unit(k1).exists();
        let total = on_disk();
        let libraries = size(unit("a")) + 300 + size(unit("b")) + 200 + 8 + 30 + 40;
        assert_eq!(total, libraries + size(unit("c")) + 1000 + size(unit("d")) + 700);

        // One byte over: the least recently used final link goes, though
        // both libraries, the object and the quarantined file are older.
        let bin_bytes = size(unit("c")) + 1000;
        let r = gc(total - 1);
        assert_eq!((r.units_removed, r.blobs_removed, r.bytes_left), (1, 1, total - bin_bytes));
        assert!(!alive("c") && alive("d") && alive("a") && alive("b") && object.exists() && quarantined.exists());
        assert!(store.read_blob(&bin.outputs[0].sha).is_err());
        // Down to the libraries: the other final link goes, though used
        // more recently than any of them.
        let r = gc(libraries);
        assert_eq!((r.units_removed, r.blobs_removed, r.bytes_left), (1, 1, libraries));
        assert!(!alive("d") && alive("a") && alive("b") && object.exists() && quarantined.exists());
        assert!(store.read_blob(&test.outputs[0].sha).is_err());
        assert_eq!(on_disk(), libraries);
        // Then libraries, whole-program objects and quarantined files in one
        // LRU order: the quarantined file (not a store file), the object,
        // then the unmarked library, older than the other.
        let r = gc(libraries - 1);
        assert_eq!((r.units_removed, r.blobs_removed, r.bytes_left), (0, 0, libraries - 40));
        assert!(!quarantined.exists() && object.exists());
        let r = gc(libraries - 41);
        assert_eq!((r.units_removed, r.blobs_removed, r.bytes_left), (0, 1, libraries - 70));
        assert!(!object.exists() && alive("a") && alive("b"));
        let older_bytes = size(unit("a")) + 300;
        let r = gc(libraries - 71);
        assert_eq!((r.units_removed, r.blobs_removed, r.bytes_left), (1, 1, libraries - 70 - older_bytes));
        assert!(!alive("a") && alive("b"));
        assert!(store.read_blob(&older_blob).is_err() && store.read_blob(&stderr).is_ok());
        assert_eq!(on_disk(), r.bytes_left);
        let _ = fs::remove_dir_all(&dir);
    }

    /// A final link evicted for `--max-size` takes its incremental session
    /// record and files with it; a library's stays with the library.
    #[test]
    fn max_size_evicts_a_final_link_s_incremental_session_with_it() {
        let dir = test_dir("gc-final-link-incr");
        let store = Store::open(&dir.join("store")).unwrap();
        let (lib_k1, bin_k1, k2) = ("a".repeat(64), "b".repeat(64), "1".repeat(64));
        let session = |name: &str, bytes: &[u8]| IncrementalSession {
            crate_dir: format!("{name}-1abc"),
            session_dir: "s-1000-2000-abcdef".into(),
            payload: IncrementalPayload::V1(vec![IncrementalFile {
                name: "dep-graph.bin".into(),
                sha: store.ingest_bytes(bytes).unwrap(),
                size: bytes.len() as u64,
            }]),
        };
        put(&store, &dir, &lib_k1, &k2, "lib", &[1; 100]);
        let lib_session = session("lib", &[2; 100]);
        store.write_incremental(&lib_k1, &k2, &lib_session).unwrap();
        let mut bin = put(&store, &dir, &bin_k1, &k2, "bin", &[3; 100]);
        bin.final_link = true;
        store.write_manifest(&bin_k1, &k2, &bin).unwrap();
        let bin_session = session("bin", &[4; 500]);
        store.write_incremental(&bin_k1, &k2, &bin_session).unwrap();
        // The library is the least recently used.
        let now = SystemTime::now();
        for (k1, seconds_ago) in [(&lib_k1, 100), (&bin_k1, 10)] {
            fs::File::options().write(true).open(store.unit_dir(k1).join(&k2)).unwrap()
                .set_modified(now - Duration::from_secs(seconds_ago)).unwrap();
        }
        let on_disk = || {
            let status = store.status();
            status.manifest_bytes + status.blob_bytes
        };
        let total = on_disk();

        let r = store.gc(&GcOpts { older_than: None, max_bytes: Some(total - 1), all: false }).unwrap();
        assert_eq!((r.units_removed, r.units_kept, r.blobs_removed), (1, 1, 2));
        assert!(!store.unit_dir(&bin_k1).join(&k2).exists() && !store.incr_path(&bin_k1, &k2).exists());
        fn first_sha(s: &IncrementalSession) -> &str {
            match &s.payload {
                IncrementalPayload::V1(files) => files[0].sha.as_str(),
                IncrementalPayload::V2(_) | IncrementalPayload::V3(..) => unreachable!(),
            }
        }
        assert!(store.read_blob(first_sha(&bin_session)).is_err());
        assert_eq!(store.read_incremental(&lib_k1, &k2), Some(lib_session.clone()));
        assert!(store.read_blob(first_sha(&lib_session)).is_ok());
        assert_eq!(on_disk(), r.bytes_left);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn gc_waits_for_a_unit_being_stored() {
        let dir = test_dir("gc-write-lock");
        let root = dir.join("store");
        let store = Store::open(&root).unwrap();
        let lock = store.write_lock().unwrap().unwrap();
        let sha = store.ingest_bytes(b"output of a running build").unwrap();
        let (done, finished) = std::sync::mpsc::channel();
        let gc = std::thread::spawn(move || {
            let r = Store::new(&root).gc(&GcOpts { older_than: None, max_bytes: Some(0), all: false }).unwrap();
            done.send(()).unwrap();
            r
        });
        assert!(finished.recv_timeout(Duration::from_millis(300)).is_err(), "gc ran while a unit was being stored");
        let m = Manifest {
            crate_name: "unit".into(),
            outputs: vec![Output { rel: "lib".into(), sha: sha.clone(), size: 25, exec: false }],
            stderr: store.ingest_replay(b"").unwrap(),
            ..Manifest::default()
        };
        store.write_manifest(&"a".repeat(64), &"1".repeat(64), &m).unwrap();
        drop(lock);
        // The unit is complete when gc looks: a whole unit to evict, never a
        // manifest whose file is gone.
        let r = gc.join().unwrap();
        assert_eq!((r.units_removed, r.blobs_removed), (1, 1));
        assert!(store.manifests(&"a".repeat(64)).next().is_none());
        let _ = fs::remove_dir_all(&dir);
    }

    /// An incremental record a collection cannot read may name blobs that
    /// are still in use. It is not a collection's to sweep.
    #[cfg(unix)]
    #[test]
    fn gc_fails_instead_of_sweeping_blobs_of_an_unreadable_incremental_record() {
        use std::os::unix::fs::PermissionsExt;
        if running_as_root() {
            return; // Permissions do not stop root.
        }
        let dir = test_dir("gc-unreadable-incr");
        let store = Store::open(&dir.join("store")).unwrap();
        let (k1, k2) = ("a".repeat(64), "1".repeat(64));
        put(&store, &dir, &k1, &k2, "kept", b"still used");
        let content = b"incremental object";
        let sha = store.ingest_bytes(content).unwrap();
        let session = IncrementalSession {
            crate_dir: "foo-1abc".into(),
            session_dir: "s-1000-2000-abcdef".into(),
            payload: IncrementalPayload::V1(vec![IncrementalFile {
                name: "dep-graph.bin".into(),
                sha: sha.clone(),
                size: content.len() as u64,
            }]),
        };
        store.write_incremental(&k1, &k2, &session).unwrap();
        let incr_dir = store.incr_path(&k1, &k2).parent().unwrap().to_path_buf();
        let set = |mode: u32| fs::set_permissions(&incr_dir, fs::Permissions::from_mode(mode)).unwrap();
        set(0o000);
        let gc = store.gc(&GcOpts { older_than: None, max_bytes: None, all: false });
        set(0o700);
        let err = gc.expect_err("a collection must not sweep an incremental record it cannot read");
        assert!(err.to_string().contains(&incr_dir.display().to_string()), "{err}");
        assert_eq!(store.read_blob(&sha).unwrap(), content, "the record's files are still in use");
        assert_eq!(store.read_incremental(&k1, &k2), Some(session));
        let _ = fs::remove_dir_all(&dir);
    }

    /// A wait that overruns the deadline (a process suspended while it
    /// sleeps) gives up, even if the lock is free by the time it resumes.
    #[test]
    fn bounded_lock_gives_up_after_a_wait_past_the_deadline() {
        let dir = test_dir("lock-deadline");
        let path = dir.join("gc.lock");
        let open = || fs::File::options().read(true).write(true).create(true).truncate(false).open(&path).unwrap();
        let reader = open();
        reader.lock_shared().unwrap();
        let mut reader = Some(reader);
        let timeout = Duration::from_millis(200);
        let mut waits = 0;
        let lock = try_lock_bounded_with(open(), timeout, |_| {
            waits += 1;
            drop(reader.take());
            std::thread::sleep(timeout * 2);
        });
        assert!(lock.unwrap().is_none(), "took the lock after the deadline");
        assert_eq!(waits, 1);
        assert!(open().try_lock().is_ok(), "the lock was free when the wait ended");
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn manual_gc_lock_timeout_only_bounds_waiting_for_a_writer() {
        let dir = test_dir("gc-lock-timeout");
        let root = dir.join("store");
        let store = Store::open(&root).unwrap();
        let writer = store.write_lock().unwrap().unwrap();
        const OPTS: GcOpts = GcOpts { older_than: None, max_bytes: Some(0), all: false };
        let (send, recv) = std::sync::mpsc::channel();
        let gc = std::thread::spawn(move || {
            let store = Store::new(&root);
            for timeout in [Duration::ZERO, Duration::from_millis(100), Duration::from_secs(5)] {
                let started = Instant::now();
                let result = store.gc_with_lock_timeout(&OPTS, timeout);
                send.send((result, started.elapsed())).unwrap();
            }
        });
        let (busy, _) = recv.recv_timeout(Duration::from_secs(2)).unwrap();
        assert_eq!(busy.unwrap_err().kind(), io::ErrorKind::WouldBlock);
        let (expired, elapsed) = recv.recv_timeout(Duration::from_secs(2)).unwrap();
        assert_eq!(expired.unwrap_err().kind(), io::ErrorKind::TimedOut);
        assert!(elapsed >= Duration::from_millis(100));
        assert!(matches!(recv.recv_timeout(Duration::from_millis(100)), Err(std::sync::mpsc::RecvTimeoutError::Timeout)));
        drop(writer);
        let (released, _) = recv.recv_timeout(Duration::from_secs(2)).unwrap();
        released.unwrap();
        gc.join().unwrap();
        assert!(store.gc_with_lock_timeout(&OPTS, Duration::ZERO).is_ok());
        let _ = fs::remove_dir_all(&dir);
    }

    /// What a build stores and what `store.max_size` collects in the
    /// background never wait for each other: whoever comes second gives up.
    #[test]
    fn writers_and_try_gc_never_wait_for_each_other() {
        let dir = test_dir("gc-try-lock");
        let store = Store::open(&dir.join("store")).unwrap();
        put(&store, &dir, &"a".repeat(64), &"1".repeat(64), "unit", &[1; 4096]);
        let opts = GcOpts { older_than: None, max_bytes: Some(0), all: false };
        let quick = |started: std::time::Instant| assert!(started.elapsed() < Duration::from_secs(2), "waited {:?}", started.elapsed());

        let writer = store.write_lock().unwrap().expect("no gc runs");
        let started = std::time::Instant::now();
        assert!(store.try_gc(&opts).unwrap().is_none(), "collected while a unit was being stored");
        quick(started);
        assert_eq!(store.manifests(&"a".repeat(64)).count(), 1);
        assert!(store.write_lock().unwrap().is_some(), "writers share the lock");
        drop(writer);

        let gc = store.lock(true, true).unwrap().unwrap();
        let started = std::time::Instant::now();
        assert!(store.write_lock().unwrap().is_none(), "a writer got the lock during a gc");
        assert!(store.try_gc(&opts).unwrap().is_none(), "two collections at once");
        quick(started);
        drop(gc);

        let r = store.try_gc(&opts).unwrap().expect("nobody holds the lock");
        assert_eq!((r.units_removed, r.bytes_left), (1, 0));
        let _ = fs::remove_dir_all(&dir);
    }

    /// A lock is free as soon as its holder lets go of it, whoever else
    /// still has its open file: a child forked meanwhile by another thread
    /// has it until its `exec`, as the clones have it here.
    #[cfg(unix)]
    #[test]
    fn a_released_lock_is_free_while_its_open_file_is_shared() {
        let dir = test_dir("gc-lock-shared-file");
        let store = Store::open(&dir.join("store")).unwrap();
        put(&store, &dir, &"a".repeat(64), &"1".repeat(64), "unit", &[1; 4096]);

        let gc = store.lock(true, true).unwrap().unwrap();
        let forked = gc.try_clone().unwrap();
        assert!(store.write_lock().unwrap().is_none());
        drop(gc);
        let writer = store.write_lock().unwrap().expect("the lock of a collection outlived it");
        drop(forked);

        let forked = writer.try_clone().unwrap();
        drop(writer);
        let opts = GcOpts { older_than: None, max_bytes: Some(0), all: false };
        assert_eq!(store.try_gc(&opts).unwrap().expect("the lock of a writer outlived it").units_removed, 1);
        drop(forked);

        // `gc.auto`, whose lock an automatic collection holds to its end.
        assert_eq!(store.auto_gc(u64::MAX).unwrap(), AutoGc::WithinBudget);
        let stamp = store.open_auto_gc_stamp().unwrap().0;
        stamp.try_lock().unwrap();
        let (forked, stamp) = (stamp.try_clone().unwrap(), FileLock(stamp));
        auto_gc_started(&store, SystemTime::now() - AUTO_GC_INTERVAL);
        assert_eq!(store.auto_gc(u64::MAX).unwrap(), AutoGc::NotDue);
        drop(stamp);
        assert_eq!(store.auto_gc(u64::MAX).unwrap(), AutoGc::WithinBudget);
        drop(forked);
        let _ = fs::remove_dir_all(&dir);
    }

    /// Builds storing units while `store.max_size` collections run: every
    /// unit left is whole, and the store ends within its budget.
    #[test]
    fn collections_during_writes_leave_only_complete_units() {
        let dir = test_dir("gc-concurrent");
        let root = dir.join("store");
        Store::open(&root).unwrap();
        let budget = 64 * 1024;
        let stop = std::sync::Arc::new(AtomicBool::new(false));
        let writers: Vec<_> = (0..4u64)
            .map(|w| {
                let (root, dir) = (root.clone(), dir.clone());
                std::thread::spawn(move || {
                    let store = Store::new(&root);
                    let (mut stored, mut skipped) = (0u32, 0u32);
                    for i in 0..u64::MAX {
                        if stored == 30 {
                            break;
                        }
                        // The wrapper's order: lock, files, manifest, unlock.
                        let Some(_lock) = store.write_lock().unwrap() else {
                            skipped += 1;
                            std::thread::yield_now();
                            continue;
                        };
                        let content: Vec<u8> = (0..4096 + i).map(|b| (b * 31 + w * 7 + i) as u8).collect();
                        let file = dir.join(format!("out-{w}-{i}"));
                        fs::write(&file, &content).unwrap();
                        let sha = hash::hex_of(&content);
                        store.ingest_file(&file, &sha).unwrap();
                        let m = Manifest {
                            crate_name: format!("c{w}"),
                            outputs: vec![Output { rel: format!("lib{w}-{i}.rlib"), sha, size: content.len() as u64, exec: false }],
                            stderr: store.ingest_replay(b"").unwrap(),
                            ..Manifest::default()
                        };
                        let key = |n: u64| format!("{:064x}", n);
                        store.write_manifest(&key(w * 1000 + i + 1), &key(1), &m).unwrap();
                        stored += 1;
                    }
                    (stored, skipped)
                })
            })
            .collect();
        let collector = {
            let (root, stop) = (root.clone(), stop.clone());
            std::thread::spawn(move || {
                let store = Store::new(&root);
                let opts = GcOpts { older_than: None, max_bytes: Some(budget), all: false };
                let mut collected = 0;
                while !stop.load(Ordering::Relaxed) || collected == 0 {
                    collected += store.try_gc(&opts).unwrap().is_some() as u32;
                    std::thread::sleep(Duration::from_millis(1));
                }
                collected
            })
        };
        let stored: u32 = writers.into_iter().map(|w| w.join().unwrap().0).sum();
        stop.store(true, Ordering::Relaxed);
        collector.join().unwrap();
        assert_eq!(stored, 4 * 30);

        let store = Store::new(&root);
        let r = store.gc(&GcOpts { older_than: None, max_bytes: Some(budget), all: false }).unwrap();
        assert!(r.bytes_left <= budget, "{} bytes left over a budget of {budget}", r.bytes_left);
        let audit = store.verify(true);
        assert!(audit.problems.is_empty(), "{:?}", audit.problems);
        assert_eq!(audit.units_ok, r.units_kept);
        assert!(r.units_kept > 0);
        let _ = fs::remove_dir_all(&dir);
    }

    /// Records that the last automatic collection of `store` started `at`.
    fn auto_gc_started(store: &Store, at: SystemTime) {
        fs::File::options().write(true).open(store.root.join("gc.auto")).unwrap().set_modified(at).unwrap();
    }

    /// `store.max_size` after builds collects in `gc --max-size` order: final
    /// links first, least recently used first, then libraries and
    /// quarantined files in one LRU order, stopping as soon as the store is
    /// at or under 90% of the budget.
    #[test]
    fn auto_gc_evicts_final_links_before_libraries_down_to_ninety_percent() {
        let dir = test_dir("gc-auto-final-links");
        let store = Store::open(&dir.join("store")).unwrap();
        let now = SystemTime::now();
        let k2 = "1".repeat(64);
        // Unit `n`, last used `minutes_ago`: its manifest and what it takes
        // in the store (manifest and its own output; the diagnostics blob is
        // shared by all).
        let unit = |n: u64, final_link: bool, minutes_ago: u64| {
            let k1 = format!("{n:064x}");
            let mut m = put(&store, &dir, &k1, &k2, &format!("unit{n:02}"), &[n as u8; 1000]);
            if final_link {
                m.final_link = true;
                store.write_manifest(&k1, &k2, &m).unwrap();
            }
            let manifest = store.unit_dir(&k1).join(&k2);
            fs::File::options().write(true).open(&manifest).unwrap().set_modified(now - Duration::from_secs(60 * minutes_ago)).unwrap();
            let bytes = fs::metadata(&manifest).unwrap().len() + 1000;
            (manifest, bytes)
        };
        let libraries: Vec<(PathBuf, u64)> = (0..12).map(|n| unit(n, false, 200 - n)).collect();
        let finals: Vec<(PathBuf, u64)> = (12..16).map(|n| unit(n, true, 30 - n)).collect();
        fs::create_dir_all(store.quarantine_dir()).unwrap();
        let quarantined = store.quarantine_dir().join("blob.1");
        fs::write(&quarantined, [0; 1000]).unwrap();
        fs::File::options().write(true).open(&quarantined).unwrap().set_modified(now - Duration::from_secs(60 * 300)).unwrap();
        // How many of `entries` (in eviction order) go to bring `total` to `target`.
        let evicted = |entries: &[u64], total: u64, target: u64| {
            let mut left = total;
            let n = entries.iter().take_while(|&&bytes| {
                let over = left > target;
                if over {
                    left -= bytes;
                }
                over
            }).count();
            (n, left)
        };

        // One byte over: only final links go, though every library and the
        // quarantined file are older, and no more than reach the target.
        let total = store.status().bytes();
        let max = total - 1;
        let target = auto_gc_target(max);
        let final_bytes: Vec<u64> = finals.iter().map(|f| f.1).collect();
        let (gone, left) = evicted(&final_bytes, total, target);
        assert!((2..finals.len()).contains(&gone), "{gone} final links to evict");
        assert_eq!(store.auto_gc(max).unwrap(), AutoGc::Collected);
        assert_eq!(store.status().bytes(), left);
        assert!(left <= target && left + final_bytes[gone - 1] > target);
        assert!(finals[..gone].iter().all(|f| !f.0.exists()) && finals[gone..].iter().all(|f| f.0.exists()));
        assert!(libraries.iter().all(|l| l.0.exists()) && quarantined.exists());

        // A budget only the libraries fit: the other final links go, then
        // the quarantined file and the oldest libraries, down to 90%.
        auto_gc_started(&store, now - AUTO_GC_INTERVAL);
        let max = 1000 + 8 + libraries.iter().map(|l| l.1).sum::<u64>();
        let target = auto_gc_target(max);
        let order: Vec<u64> = final_bytes[gone..].iter().copied().chain([1000]).chain(libraries.iter().map(|l| l.1)).collect();
        let (n, left) = evicted(&order, store.status().bytes(), target);
        let libraries_gone = n - (finals.len() - gone) - 1;
        assert!((1..libraries.len()).contains(&libraries_gone), "{libraries_gone} libraries to evict");
        assert_eq!(store.auto_gc(max).unwrap(), AutoGc::Collected);
        assert_eq!(store.status().bytes(), left);
        assert!(left <= target);
        assert!(finals.iter().all(|f| !f.0.exists()) && !quarantined.exists());
        assert!(libraries[..libraries_gone].iter().all(|l| !l.0.exists()) && libraries[libraries_gone..].iter().all(|l| l.0.exists()));
        let _ = fs::remove_dir_all(&dir);
    }

    /// `store.max_size` after builds: a store just over it goes down to 90%
    /// of it, so the units the next builds store fit without another
    /// collection; and within `AUTO_GC_INTERVAL` of one, a build neither
    /// walks the store nor takes its lock, however large it is.
    #[test]
    fn auto_gc_collects_to_ninety_percent_once_per_interval() {
        let dir = test_dir("gc-auto");
        let store = Store::open(&dir.join("store")).unwrap();
        let now = SystemTime::now();
        // Unit `n`, last used `100 - n` minutes ago: the higher, the newer.
        let unit = |n: u64| {
            let k1 = format!("{n:064x}");
            put(&store, &dir, &k1, &"1".repeat(64), &format!("unit{n:02}"), &[n as u8; 1000]);
            let manifest = store.unit_dir(&k1).join("1".repeat(64));
            fs::File::options().write(true).open(&manifest).unwrap().set_modified(now - Duration::from_secs(60 * (100 - n))).unwrap();
            manifest
        };
        let units: Vec<PathBuf> = (0..20).map(unit).collect();
        let max = store.status().bytes() - 1;
        let target = auto_gc_target(max);
        assert_eq!(target, max - max / 10);

        // One byte over: the least recently used ~10% go, not one unit.
        assert!(store.auto_gc_due());
        assert_eq!(store.auto_gc(max).unwrap(), AutoGc::Collected);
        let after = store.status().bytes();
        assert!(after <= target, "{after} bytes left over a target of {target}");
        let gone = units.iter().take_while(|m| !m.exists()).count();
        assert!(units[gone..].iter().all(|m| m.exists()), "evicted out of LRU order");
        assert!((2..=3).contains(&gone), "{gone} of 20 units evicted");

        // The next build (`forge test` after `forge build`) stores a unit:
        // it fits, and once due again the collection takes no lock (a writer
        // holding it would make it `Busy`) and evicts nothing.
        let stored = unit(20);
        assert!(store.status().bytes() <= max);
        auto_gc_started(&store, now - AUTO_GC_INTERVAL);
        let writer = store.write_lock().unwrap().unwrap();
        assert_eq!(store.auto_gc(max).unwrap(), AutoGc::WithinBudget);
        drop(writer);
        assert!(stored.exists() && !store.auto_gc_due());

        // Within the interval, a store over its budget waits for the next one.
        let newest: Vec<PathBuf> = (21..24).map(unit).collect();
        assert!(store.status().bytes() > max);
        assert_eq!(store.auto_gc(max).unwrap(), AutoGc::NotDue);
        assert!(units[gone..].iter().chain(&newest).all(|m| m.exists()));

        // A collection that finds a build storing a unit leaves it to the next build.
        auto_gc_started(&store, now - AUTO_GC_INTERVAL);
        let writer = store.write_lock().unwrap().unwrap();
        assert_eq!(store.auto_gc(max).unwrap(), AutoGc::Busy);
        drop(writer);
        assert!(store.auto_gc_due());
        assert_eq!(store.auto_gc(max).unwrap(), AutoGc::Collected);
        assert!(store.status().bytes() <= target && newest.iter().all(|m| m.exists()));

        // A time ahead of the clock does not put collections off.
        auto_gc_started(&store, now + Duration::from_secs(86_400));
        assert!(store.auto_gc_due());
        // A store not created yet is left so, and starts no collection.
        let missing = Store::new(&dir.join("missing"));
        assert!(!missing.auto_gc_due());
        assert_eq!(missing.auto_gc(1).unwrap(), AutoGc::WithinBudget);
        assert!(!dir.join("missing").exists() && !missing.auto_gc_due());
        fs::create_dir_all(dir.join("no-v2")).unwrap();
        assert!(!Store::new(&dir.join("no-v2")).auto_gc_due());
        let _ = fs::remove_dir_all(&dir);
    }

    /// Two builds finishing together both find the store due: the second
    /// collection to start leaves `gc.auto` to the first (which holds the
    /// store's lock while it collects) instead of finding that lock taken
    /// and resetting the first one's time.
    #[test]
    fn a_concurrent_auto_gc_leaves_the_time_to_the_first() {
        let dir = test_dir("gc-auto-race");
        let store = Store::open(&dir.join("store")).unwrap();
        let unit = store.unit_dir(&"a".repeat(64)).join("1".repeat(64));
        put(&store, &dir, &"a".repeat(64), &"1".repeat(64), "unit", &[1; 4096]);
        let stamp_time = || fs::metadata(store.root.join("gc.auto")).unwrap().modified().unwrap();

        // Only the call that creates `gc.auto` may take it as never stamped.
        let (first, created) = store.open_auto_gc_stamp().unwrap();
        assert!(created);
        assert!(!store.open_auto_gc_stamp().unwrap().1);

        // The first, between its own check and its stamp: both still due.
        first.set_modified(SystemTime::now() - 2 * AUTO_GC_INTERVAL).unwrap();
        first.try_lock().unwrap();
        let old = stamp_time();
        let collecting = store.lock(true, true).unwrap().unwrap();
        assert!(store.auto_gc_due());
        assert_eq!(store.auto_gc(1).unwrap(), AutoGc::NotDue);
        assert_eq!(stamp_time(), old, "the second collection changed the time");

        // The first stamps and finishes: its time stands.
        first.set_modified(SystemTime::now()).unwrap();
        let new = stamp_time();
        drop((collecting, first));
        assert_eq!(store.auto_gc(1).unwrap(), AutoGc::NotDue);
        assert_eq!(stamp_time(), new);
        assert!(unit.exists());
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn store_config_max_size_round_trips_and_validates() {
        for (text, bytes) in [("\"8G\"", 8_000_000_000), ("\"500m\"", 500_000_000), ("\"1.5G\"", 1_500_000_000), ("4096", 4096)] {
            let cfg = StoreConfig::parse(&format!("[store]\nmax_size = {text}\n")).unwrap();
            assert_eq!(cfg.max_size, Some(bytes), "{text}");
            assert_eq!(StoreConfig::parse(&cfg.to_toml()).unwrap(), cfg, "{text}");
        }
        assert_eq!(StoreConfig { max_size: Some(8_000_000_000), ..StoreConfig::default() }.to_toml(), "[store]\nmax_size = \"8G\"\n");
        let both = StoreConfig { path: Some("/s".into()), max_size: Some(1_234), ..StoreConfig::default() };
        assert_eq!(StoreConfig::parse(&both.to_toml()).unwrap(), both);
        for bad in ["\"0\"", "0", "-5", "\"lots\"", "\"-1G\"", "true", "[1]"] {
            assert!(StoreConfig::parse(&format!("[store]\nmax_size = {bad}\n")).is_err(), "{bad}");
        }
        for bytes in [1, 999, 1_000, 1_500, 2_000_000, 7_000_000_000, 1_234_567_890] {
            assert_eq!(parse_size(&format_size(bytes)), Some(bytes));
        }
    }

    #[test]
    fn a_decimal_size_that_rounds_to_a_full_unit_takes_the_next() {
        assert_eq!(human(999), "999 B");
        assert_eq!(human(1_000), "1.0 kB");
        assert_eq!(human(999_949), "999.9 kB");
        assert_eq!(human(999_999), "1.0 MB");
        assert_eq!(human(999_999_999), "1.00 GB");
    }

    #[test]
    fn store_config_toml_round_trips_and_validates() {
        assert_eq!(StoreConfig::parse("").unwrap(), StoreConfig::default());
        assert_eq!(StoreConfig::parse("# comment only\n").unwrap(), StoreConfig::default());

        let mut cfg = StoreConfig { path: Some("/mnt/nvme/forge store".into()), ..StoreConfig::default() };
        cfg.projects.insert("/path/with \"quotes\" and \\slash".into(), "/stores/weird \"store\"".into());
        cfg.projects.insert("/work/café/repo".into(), "~/stores/café".into());
        let toml = cfg.to_toml();
        assert_eq!(StoreConfig::parse(&toml).unwrap(), cfg);

        // Inline table syntax is also accepted.
        let inline = StoreConfig::parse("[store]\npath = \"/g\"\nprojects = { \"/p\" = \"/ps\" }\n").unwrap();
        assert_eq!(inline.path.as_deref(), Some("/g"));
        assert_eq!(inline.projects.get("/p").map(String::as_str), Some("/ps"));

        // Invalid TOML or wrong value types fail cleanly.
        assert!(StoreConfig::parse("[store\npath = 1").is_err());
        assert!(StoreConfig::parse("store = \"nope\"\n").is_err());
        assert!(StoreConfig::parse("[store]\npath = 123\n").is_err());
        assert!(StoreConfig::parse("[store]\nprojects = \"nope\"\n").is_err());
        assert!(StoreConfig::parse("[store.projects]\n\"/a\" = 42\n").is_err());
    }

    #[test]
    fn store_root_precedence_and_longest_prefix() {
        let dir = test_dir("store-config-precedence");
        let home = dir.join("forge-home");
        let projects = dir.join("projects");
        let repo = projects.join("repo");
        let nested = repo.join("crates/app");
        let sibling = projects.join("repo2");
        let outside = dir.join("outside");
        for d in [&nested, &sibling, &outside] {
            fs::create_dir_all(d).unwrap();
        }

        // 4. Default when no config file exists.
        let resolved = resolve_root_with_env(&home, &nested, None);
        assert_eq!(resolved, ResolvedStore { path: home.join("store"), source: StoreSource::Default });

        // Empty FORGE_STORE falls through to config/default.
        let resolved = resolve_root_with_env(&home, &nested, Some(OsStr::new("")));
        assert_eq!(resolved, ResolvedStore { path: home.join("store"), source: StoreSource::Default });

        // 3. Global [store] path (relative path resolves relative to $FORGE_HOME).
        let mut cfg = StoreConfig { path: Some("custom-global".into()), ..StoreConfig::default() };
        save_store_config(&home, &cfg).unwrap();
        let resolved = resolve_root_with_env(&home, &outside, None);
        assert_eq!(resolved, ResolvedStore { path: home.join("custom-global"), source: StoreSource::GlobalConfig });

        // 2. [store.projects] longest directory prefix wins by Path::components(),
        //    with zero per-project realpath syscalls.
        let projects_canon = fs::canonicalize(&projects).unwrap();
        let repo_canon = fs::canonicalize(&repo).unwrap();
        cfg.projects.insert(
            projects_canon.to_str().unwrap().to_owned(),
            dir.join("store-projects").to_str().unwrap().to_owned(),
        );
        cfg.projects.insert(
            repo_canon.to_str().unwrap().to_owned(),
            dir.join("store-repo").to_str().unwrap().to_owned(),
        );
        // Nonexistent project entries must match lexically without failing or
        // relying on filesystem canonicalization.
        cfg.projects.insert(
            "/nonexistent/a/b/".into(),
            dir.join("store-nonexistent").to_str().unwrap().to_owned(),
        );
        save_store_config(&home, &cfg).unwrap();

        let r_nested = resolve_root_with_env(&home, &nested, None);
        assert_eq!(r_nested.path, dir.join("store-repo"));
        assert_eq!(r_nested.source, StoreSource::ProjectConfig(repo_canon.clone()));

        // `repo2` must NOT match `repo`; it falls back to `projects`.
        let r_sibling = resolve_root_with_env(&home, &sibling, None);
        assert_eq!(r_sibling.path, dir.join("store-projects"));
        assert_eq!(r_sibling.source, StoreSource::ProjectConfig(projects_canon));

        // Nonexistent path matches lexically by components, respecting boundaries.
        // `home.join` keeps a rooted path as is on Unix and gives it `home`'s
        // drive on Windows, as the resolver does for the key. A bare rooted
        // project path would take the current directory's drive instead.
        // Intentional rooted joins: inherit `home`'s drive on Windows while staying rooted on Unix.
        #[allow(clippy::join_absolute_paths)]
        {
            let r_nonexistent = resolve_root_with_env(&home, &home.join("/nonexistent/a/b/sub"), None);
            assert_eq!(r_nonexistent.path, dir.join("store-nonexistent"));
            assert_eq!(r_nonexistent.source, StoreSource::ProjectConfig(home.join("/nonexistent/a/b")));
            let r_nonexistent_sibling = resolve_root_with_env(&home, &home.join("/nonexistent/a/b2"), None);
            assert_eq!(r_nonexistent_sibling.path, home.join("custom-global"));
            assert_eq!(r_nonexistent_sibling.source, StoreSource::GlobalConfig);
        }

        // Outside `projects` falls back to global [store] path.
        let r_outside = resolve_root_with_env(&home, &outside, None);
        assert_eq!(r_outside.path, home.join("custom-global"));
        assert_eq!(r_outside.source, StoreSource::GlobalConfig);

        // 1. Non-empty FORGE_STORE beats project config.
        let r_env = resolve_root_with_env(&home, &nested, Some(OsStr::new("/override/from/env")));
        assert_eq!(r_env, ResolvedStore { path: PathBuf::from("/override/from/env"), source: StoreSource::Env });

        // Leading `~/` expands relative to user home dir for both [store] path
        // and [store.projects] keys.
        if let Some(user_home) = std::env::home_dir() {
            cfg.path = Some("~/my-forge-store".into());
            cfg.projects.insert("~/forge-tilde-proj/sub/..".into(), "~/forge-tilde-store".into());
            save_store_config(&home, &cfg).unwrap();
            let r_tilde = resolve_root_with_env(&home, &outside, None);
            assert_eq!(r_tilde.path, user_home.join("my-forge-store"));
            assert_eq!(r_tilde.source, StoreSource::GlobalConfig);

            let r_tilde_proj = resolve_root_with_env(&home, &user_home.join("forge-tilde-proj/crates/app"), None);
            assert_eq!(r_tilde_proj.path, user_home.join("forge-tilde-store"));
            assert_eq!(r_tilde_proj.source, StoreSource::ProjectConfig(user_home.join("forge-tilde-proj")));
        }

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn repo_local_and_ancestor_forge_config_are_ignored() {
        let dir = test_dir("store-ignore-local");
        let home = dir.join("forge-home");
        let parent = dir.join("parent");
        let repo = parent.join("repo");
        fs::create_dir_all(parent.join(".forge")).unwrap();
        fs::create_dir_all(repo.join(".forge")).unwrap();
        let evil = "[store]\npath = \"/attacker/store\"\n";
        fs::write(parent.join(".forge/config.toml"), evil).unwrap();
        fs::write(repo.join(".forge/config.toml"), evil).unwrap();

        let resolved = resolve_root_with_env(&home, &repo, None);
        assert_eq!(resolved, ResolvedStore { path: home.join("store"), source: StoreSource::Default });
        let _ = fs::remove_dir_all(&dir);
    }

    #[cfg(unix)]
    #[test]
    fn unix_config_security_checks_and_atomic_write() {
        let dir = test_dir("store-config-security");
        let home = dir.join("forge-home");
        let project = dir.join("project");
        fs::create_dir_all(&project).unwrap();

        let cfg = StoreConfig { path: Some(dir.join("good-store").to_str().unwrap().to_owned()), ..StoreConfig::default() };
        save_store_config(&home, &cfg).unwrap();
        let file = config_path(&home);
        assert_eq!(fs::symlink_metadata(&home).unwrap().permissions().mode() & 0o777, 0o700);
        assert_eq!(fs::symlink_metadata(&file).unwrap().permissions().mode() & 0o777, 0o600);
        assert_eq!(resolve_root_with_env(&home, &project, None).source, StoreSource::GlobalConfig);

        // 0644 is NOT group/world-writable -> accepted.
        fs::set_permissions(&file, fs::Permissions::from_mode(0o644)).unwrap();
        assert_eq!(resolve_root_with_env(&home, &project, None).source, StoreSource::GlobalConfig);

        // Group- or world-writable modes on config.toml are refused safely,
        // unless only the user's private group can write. (No group is
        // trusted for the refusals: the test's group may be gid 0, as root
        // or on macOS under `/tmp`, which may write.)
        let euid = unsafe { libc::geteuid() };
        let gid = fs::metadata(&file).unwrap().gid();
        let no_group = crate::trust::Writers { groups: Vec::new(), ..crate::trust::Writers::strict(euid) };
        let private = crate::trust::Writers { groups: vec![0, gid], ..no_group.clone() };
        for bad_mode in [0o664, 0o666, 0o620, 0o602, 0o622] {
            fs::set_permissions(&file, fs::Permissions::from_mode(bad_mode)).unwrap();
            assert!(read_trusted_config_for(&file, &no_group).is_err(), "mode {:04o} must be rejected", bad_mode);
            assert_eq!(read_trusted_config_for(&file, &private).is_ok(), bad_mode & 0o002 == 0, "mode {bad_mode:04o}");
            if bad_mode & 0o002 != 0 {
                let fallback = resolve_root_with_env(&home, &project, None);
                assert_eq!(fallback, ResolvedStore { path: home.join("store"), source: StoreSource::Default });
            }
        }
        fs::set_permissions(&file, fs::Permissions::from_mode(0o600)).unwrap();

        // Hardlinked config.toml (nlink != 1) is refused safely.
        let hardlink = dir.join("config-hardlink.toml");
        fs::hard_link(&file, &hardlink).unwrap();
        assert!(read_trusted_config(&file).unwrap_err().contains("hard links"));
        assert_eq!(
            resolve_root_with_env(&home, &project, None),
            ResolvedStore { path: home.join("store"), source: StoreSource::Default }
        );
        fs::remove_file(&hardlink).unwrap();
        assert_eq!(resolve_root_with_env(&home, &project, None).source, StoreSource::GlobalConfig);

        // Group- or world-writable $FORGE_HOME directory (e.g. 0777, 0775) is
        // refused safely, unless only the user's private group can write.
        for bad_dir_mode in [0o777, 0o775, 0o720, 0o702] {
            fs::set_permissions(&home, fs::Permissions::from_mode(bad_dir_mode)).unwrap();
            let err = read_trusted_config_for(&file, &no_group).unwrap_err();
            assert!(err.contains("group- or world-writable"), "dir mode {:04o}: {err}", bad_dir_mode);
            assert_eq!(read_trusted_config_for(&file, &private).is_ok(), bad_dir_mode & 0o002 == 0, "dir mode {bad_dir_mode:04o}");
            if bad_dir_mode & 0o002 != 0 {
                assert_eq!(
                    resolve_root_with_env(&home, &project, None),
                    ResolvedStore { path: home.join("store"), source: StoreSource::Default }
                );
            }
        }
        fs::set_permissions(&home, fs::Permissions::from_mode(0o700)).unwrap();
        assert_eq!(resolve_root_with_env(&home, &project, None).source, StoreSource::GlobalConfig);

        // Symlinked config.toml is refused even when the target is 0600.
        let target = dir.join("real.toml");
        fs::write(&target, cfg.to_toml()).unwrap();
        fs::set_permissions(&target, fs::Permissions::from_mode(0o600)).unwrap();
        fs::remove_file(&file).unwrap();
        std::os::unix::fs::symlink(&target, &file).unwrap();
        assert!(read_trusted_config(&file).unwrap_err().contains("symbolic link"));
        assert_eq!(
            resolve_root_with_env(&home, &project, None),
            ResolvedStore { path: home.join("store"), source: StoreSource::Default }
        );

        // A directory at config.toml is refused.
        fs::remove_file(&file).unwrap();
        fs::create_dir(&file).unwrap();
        assert!(read_trusted_config(&file).unwrap_err().contains("not a regular file"));
        assert_eq!(
            resolve_root_with_env(&home, &project, None),
            ResolvedStore { path: home.join("store"), source: StoreSource::Default }
        );

        let _ = fs::remove_dir_all(&dir);
    }

    #[cfg(unix)]
    #[test]
    fn save_store_config_tightens_group_writable_home_to_0700() {
        let dir = test_dir("store-config-tighten-home");
        let home = dir.join("forge-home");
        let project = dir.join("project");
        fs::create_dir_all(&home).unwrap();
        fs::create_dir_all(&project).unwrap();
        // Simulate `mkdir -p ~/.forge` under Ubuntu/Fedora default umask 002.
        fs::set_permissions(&home, fs::Permissions::from_mode(0o775)).unwrap();
        assert_eq!(fs::symlink_metadata(&home).unwrap().permissions().mode() & 0o777, 0o775);

        let store_path = dir.join("custom-store");
        let cfg = StoreConfig { path: Some(store_path.to_str().unwrap().to_owned()), ..StoreConfig::default() };
        save_store_config(&home, &cfg).unwrap();

        assert_eq!(fs::symlink_metadata(&home).unwrap().permissions().mode() & 0o777, 0o700);
        assert_eq!(fs::symlink_metadata(config_path(&home)).unwrap().permissions().mode() & 0o777, 0o600);
        let (_, reloaded) = load_trusted_config_strict(&home).unwrap().expect("config should reload");
        assert_eq!(reloaded, cfg);
        assert_eq!(
            resolve_root_with_env(&home, &project, None),
            ResolvedStore { path: store_path, source: StoreSource::GlobalConfig }
        );

        let _ = fs::remove_dir_all(&dir);
    }

    /// A fresh directory on a volume that shares blocks between files
    /// (a Dev Drive), named by `FORGE_TEST_BLOCK_CLONE_DIR`. The tests that
    /// need one pass without checking anything where it is unset.
    #[cfg(windows)]
    fn block_clone_dir(name: &str) -> Option<PathBuf> {
        let root = PathBuf::from(std::env::var_os("FORGE_TEST_BLOCK_CLONE_DIR")?);
        let dir = root.join(format!("forge-tool-test-{}-{name}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        assert!(block_clone::path_volume(&dir).is_some_and(|(_, shares)| shares), "{} cannot share blocks", dir.display());
        Some(dir)
    }

    #[cfg(windows)]
    fn pattern(len: usize, seed: u64) -> Vec<u8> {
        let mut x = seed | 1;
        (0..len).map(|_| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            x as u8
        }).collect()
    }

    /// Runs the calling test again in a child process with `env` set; the
    /// variables are process-wide.
    #[cfg(windows)]
    fn rerun_with(name: &str, env: &[(&str, &std::ffi::OsStr)]) {
        let mut cmd = std::process::Command::new(std::env::current_exe().unwrap());
        cmd.args([name, "--exact", "--test-threads=1"]);
        for (key, value) in env {
            cmd.env(key, value);
        }
        let out = cmd.output().unwrap();
        let stdout = String::from_utf8_lossy(&out.stdout);
        assert!(out.status.success() && stdout.contains("1 passed"), "{stdout}{}", String::from_utf8_lossy(&out.stderr));
    }

    #[cfg(windows)]
    #[test]
    fn windows_volumes_without_shared_blocks_copy() {
        let dir = test_dir("win-no-block-clone");
        if block_clone::path_volume(&dir).is_none_or(|(_, shares)| shares) {
            return;
        }
        let bytes = pattern(64 * 1024 + 5, 1);
        let (src, dst) = (dir.join("src"), dir.join("dst"));
        fs::write(&src, &bytes).unwrap();
        assert_eq!(clone_file(&src, &dst).unwrap_err().kind(), io::ErrorKind::Unsupported);
        assert!(fs::symlink_metadata(&dst).is_err(), "a failed clone leaves nothing behind");
        assert_eq!(clone_or_copy_with(&src, &dst, || clone_file(&src, &dst), || panic!("not across volumes")).unwrap(), Method::Copy);
        assert_eq!(fs::read(&dst).unwrap(), bytes);

        let store = Store::open(&dir.join("store")).unwrap();
        let sha = hash::hex_of(&bytes);
        assert_eq!(store.ingest_file(&src, &sha).unwrap(), Method::Copy);
        for name in ["libx.rlib", "x.dll"] {
            assert_eq!(materialize(&store, &sha, &dir.join(name), false).unwrap(), Method::Copy);
            assert_eq!(fs::read(dir.join(name)).unwrap(), bytes);
        }
        assert!(!different_filesystems(&dir.join("store"), &dir.join("target/nonexistent")));
        let _ = fs::remove_dir_all(&dir);
    }

    #[cfg(windows)]
    #[test]
    fn windows_block_clone_shares_extents_and_keeps_files_apart() {
        let Some(dir) = block_clone_dir("win-block-clone") else { return };
        let modified = SystemTime::now() - Duration::from_secs(3600);
        // Empty, under one cluster, whole clusters, a partial last cluster,
        // and more than one request's worth would need 1 GiB: not here.
        for (i, len) in [0, 1, 4096, 3 * 4096 + 123, 5 * 1024 * 1024 + 7].into_iter().enumerate() {
            let bytes = pattern(len, i as u64 + 2);
            let (src, dst) = (dir.join(format!("src{i}")), dir.join(format!("dst{i}")));
            fs::write(&src, &bytes).unwrap();
            fs::File::options().write(true).open(&src).unwrap().set_modified(modified).unwrap();
            clone_file(&src, &dst).unwrap();
            assert_eq!(fs::read(&dst).unwrap(), bytes, "{len} bytes");
            assert_eq!(fs::metadata(&dst).unwrap().modified().unwrap(), fs::metadata(&src).unwrap().modified().unwrap());
            if len > 0 {
                // Writing to the clone leaves the original alone.
                let mut edited = bytes.clone();
                edited[len / 2] ^= 0xff;
                fs::File::options().write(true).open(&dst).unwrap().write_all(&edited).unwrap();
                assert_eq!(fs::read(&src).unwrap(), bytes);
                assert_eq!(fs::read(&dst).unwrap(), edited);
            }
        }

        // The clone points at the source's clusters (reference count 2).
        let (big, shared) = (dir.join("big"), dir.join("shared"));
        fs::write(&big, pattern(4 * 1024 * 1024, 9)).unwrap();
        clone_file(&big, &shared).unwrap();
        if let Ok(out) = std::process::Command::new("fsutil").args(["file", "queryExtentsAndRefCounts"]).arg(&shared).output()
            && out.status.success()
        {
            let text = String::from_utf8_lossy(&out.stdout);
            assert!(text.contains("Ref: 0x2"), "{text}");
        }

        // The read-only attribute comes along.
        let ro = dir.join("ro");
        fs::write(&ro, b"read only").unwrap();
        let mut perms = fs::metadata(&ro).unwrap().permissions();
        perms.set_readonly(true);
        fs::set_permissions(&ro, perms).unwrap();
        clone_file(&ro, &dir.join("ro-clone")).unwrap();
        assert!(fs::metadata(dir.join("ro-clone")).unwrap().permissions().readonly());

        // Never replaces an entry, never clones a directory or a link.
        let keep = dir.join("keep");
        fs::write(&keep, b"keep").unwrap();
        assert_eq!(clone_file(&big, &keep).unwrap_err().kind(), io::ErrorKind::AlreadyExists);
        assert_eq!(fs::read(&keep).unwrap(), b"keep");
        assert!(clone_file(&dir, &dir.join("from-dir")).is_err());
        assert!(fs::symlink_metadata(dir.join("from-dir")).is_err());
        let link = dir.join("link");
        if std::os::windows::fs::symlink_file(&big, &link).is_ok() {
            assert!(clone_file(&link, &dir.join("from-link")).is_err());
            assert!(fs::symlink_metadata(dir.join("from-link")).is_err(), "a failed clone leaves nothing behind");
        }

        for path in [&ro, &dir.join("ro-clone")] {
            let mut perms = fs::metadata(path).unwrap().permissions();
            #[allow(clippy::permissions_set_readonly_false)]
            perms.set_readonly(false);
            fs::set_permissions(path, perms).unwrap();
        }
        let _ = fs::remove_dir_all(&dir);
    }

    #[cfg(windows)]
    #[test]
    fn windows_store_on_a_dev_drive_clones_in_and_out() {
        let Some(dir) = block_clone_dir("win-store-clone") else { return };
        let store = Store::open(&dir.join("store")).unwrap();
        let bytes = pattern(256 * 1024 + 9, 11);
        let sha = hash::hex_of(&bytes);
        let out = dir.join("target/debug/deps/libx.rlib");
        fs::create_dir_all(out.parent().unwrap()).unwrap();
        fs::write(&out, &bytes).unwrap();
        let expect = if std::env::var_os("FORGE_STORE_NO_CLONE").is_some() { Method::Copy } else { Method::Clone };
        assert_eq!(store.ingest_file(&out, &sha).unwrap(), expect);
        let before = SystemTime::now() - Duration::from_secs(2);
        // Executables and DLLs too: a clone is a native copy of the blob.
        for name in ["libx.rlib", "x.exe", "x.dll"] {
            let dest = dir.join("restored").join(name);
            fs::create_dir_all(dest.parent().unwrap()).unwrap();
            assert_eq!(materialize(&store, &sha, &dest, false).unwrap(), expect, "{name}");
            assert_eq!(fs::read(&dest).unwrap(), bytes);
            assert!(fs::metadata(&dest).unwrap().modified().unwrap() >= before, "materialized files must look freshly built");
            fs::write(&dest, b"edited").unwrap();
        }
        assert_eq!(fs::read(store.blob_path(&sha)).unwrap(), bytes, "restored files never alias the store");

        // A build on a volume that cannot share blocks copies, both ways.
        let elsewhere = test_dir("win-store-clone-ntfs");
        if block_clone::path_volume(&elsewhere).is_some_and(|(_, shares)| !shares) {
            let other = pattern(70_000, 12);
            fs::write(elsewhere.join("liby.rlib"), &other).unwrap();
            assert_eq!(store.ingest_file(&elsewhere.join("liby.rlib"), &hash::hex_of(&other)).unwrap(), Method::Copy);
            assert_eq!(materialize(&store, &sha, &elsewhere.join("x.dll"), false).unwrap(), Method::Copy);
            assert_eq!(fs::read(elsewhere.join("x.dll")).unwrap(), bytes);
        }
        let _ = fs::remove_dir_all(&elsewhere);
        let _ = fs::remove_dir_all(&dir);
    }

    #[cfg(windows)]
    #[test]
    fn windows_no_clone_env_forces_copies_on_a_dev_drive() {
        const NAME: &str = "store::tests::windows_no_clone_env_forces_copies_on_a_dev_drive";
        if std::env::var_os("FORGE_TEST_BLOCK_CLONE_DIR").is_none() {
            return;
        }
        if std::env::var_os("FORGE_STORE_NO_CLONE").is_none() {
            return rerun_with(NAME, &[("FORGE_STORE_NO_CLONE", "1".as_ref())]);
        }
        let dir = block_clone_dir("win-no-clone").unwrap();
        let (src, dst) = (dir.join("src"), dir.join("dst"));
        fs::write(&src, b"bytes").unwrap();
        assert_eq!(clone_file(&src, &dst).unwrap_err().kind(), io::ErrorKind::Unsupported);
        assert!(fs::symlink_metadata(&dst).is_err());
        let _ = fs::remove_dir_all(&dir);
    }

    #[cfg(windows)]
    #[test]
    fn windows_store_off_the_dev_drive_says_so_once() {
        const NAME: &str = "store::tests::windows_store_off_the_dev_drive_says_so_once";
        let Some(project) = block_clone_dir("win-store-elsewhere") else { return };
        let dir = test_dir("win-store-elsewhere");
        if block_clone::path_volume(&dir).is_none_or(|(_, shares)| shares) {
            return;
        }
        let Some(session) = std::env::var_os("__FORGE_SESSION") else {
            let session = dir.join("session");
            fs::write(&session, "").unwrap();
            rerun_with(NAME, &[("__FORGE_SESSION", session.as_os_str())]);
            // One line, naming the child's store.
            let log = fs::read_to_string(&session).unwrap();
            assert!(log.starts_with("exdev\t") && log.ends_with("-win-store-elsewhere\\store\n") && log.lines().count() == 1, "{log}");
            let _ = fs::remove_dir_all(&dir);
            let _ = fs::remove_dir_all(&project);
            return;
        };
        assert!(different_filesystems(&dir.join("store"), &project.join("target")));
        assert!(!different_filesystems(&project.join("store"), &dir.join("target")));
        assert!(!different_filesystems(&project.join("store"), &project.join("target")));
        let store = Store::open(&dir.join("store")).unwrap();
        for i in 0..3u8 {
            let file = project.join(format!("out{i}"));
            fs::write(&file, [i; 100]).unwrap();
            assert_eq!(store.ingest_file(&file, &hash::hex_of(&[i; 100])).unwrap(), Method::Copy);
        }
        let _ = session;
        let _ = fs::remove_dir_all(&project);
        let _ = fs::remove_dir_all(&dir);
    }

    #[cfg(unix)]
    #[test]
    fn a_clone_attempt_answers_for_its_two_devices() {
        use io::ErrorKind::{CrossesDevices, InvalidInput, Unsupported};
        // Whether the clone ran, and what came of it. No file is on these
        // devices: no other test asks about them.
        let clone = |src_dev: u64, dst_dev: u64, outcome: Result<(), i32>| {
            let mut ran = false;
            let result = clone_between(u64::MAX - src_dev, u64::MAX - dst_dev, || {
                ran = true;
                outcome.map_err(io::Error::from_raw_os_error)
            });
            (ran, result.map_err(|e| e.kind()))
        };
        // A filesystem without reflinks is asked once.
        assert_eq!(clone(1, 1, Err(libc::EOPNOTSUPP)), (true, Err(Unsupported)));
        assert_eq!(clone(1, 1, Ok(())), (false, Err(Unsupported)));
        // One file that cannot be cloned (`nodatacow` on btrfs), or one
        // mount that cannot (before Linux 5.18), says nothing of the others.
        assert_eq!(clone(2, 2, Err(libc::EINVAL)), (true, Err(InvalidInput)));
        assert_eq!(clone(2, 2, Err(libc::EXDEV)), (true, Err(CrossesDevices)));
        assert_eq!(clone(2, 2, Ok(())), (true, Ok(())));

        if !cfg!(target_os = "linux") {
            assert_eq!(clone(3, 4, Ok(())), (false, Err(CrossesDevices)));
            assert_eq!(reflink_cache::get(u64::MAX - 3, u64::MAX - 4), None);
            return;
        }
        // Two subvolumes of one btrfs.
        assert_eq!(clone(3, 4, Ok(())), (true, Ok(())));
        assert_eq!(clone(3, 4, Err(libc::EINVAL)), (true, Err(InvalidInput)));
        assert_eq!(clone(3, 4, Ok(())), (true, Ok(())));
        // Two filesystems: asked once as well, and the first answer reads
        // as the later ones do.
        for (src_dev, dst_dev, errno) in [(5, 6, libc::EXDEV), (7, 8, libc::EOPNOTSUPP)] {
            assert_eq!(clone(src_dev, dst_dev, Err(errno)), (true, Err(CrossesDevices)));
            assert_eq!(clone(src_dev, dst_dev, Ok(())), (false, Err(CrossesDevices)));
            // The way back has an answer of its own.
            assert_eq!(clone(dst_dev, src_dev, Ok(())), (true, Ok(())));
        }
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn linux_a_reflink_probe_agrees_with_a_clone_and_leaves_nothing() {
        let dir = test_dir("linux-reflink-probe");
        let (src, dst) = (dir.join("src"), dir.join("dst"));
        fs::write(&src, noise(4096, 4)).unwrap();
        // A filesystem without O_TMPFILE cannot answer the probe.
        if link_mode() != LinkMode::Copy
            && let Some(supported) = can_reflink(&dir, &dir.join("missing/target"))
        {
            assert_eq!(supported, clone_file(&src, &dst).is_ok());
        }
        let _ = fs::remove_file(&dst);
        assert_eq!(fs::read_dir(&dir).unwrap().count(), 1);

        // Nothing can be created in `/proc`, and that is no answer.
        let proc = Path::new("/proc");
        if let (Ok(proc_md), Ok(md)) = (fs::metadata(proc), fs::metadata(&dir))
            && proc_md.dev() != md.dev()
        {
            assert_eq!((can_reflink(proc, &dir), can_reflink(&dir, proc)), (None, None));
            assert_eq!(reflink_cache::get(proc_md.dev(), md.dev()), None);
            assert_eq!(reflink_cache::get(md.dev(), proc_md.dev()), None);
        }
        let _ = fs::remove_dir_all(&dir);
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn linux_only_a_refused_clone_means_no_reflinks() {
        let answer = |errno: i32| reflink_answer(&Err(io::Error::from_raw_os_error(errno)));
        assert_eq!(reflink_answer(&Ok(())), Some(true));
        for errno in [libc::EXDEV, libc::EOPNOTSUPP, libc::ENOSYS, libc::ENOTTY] {
            assert_eq!(answer(errno), Some(false), "{}", io::Error::from_raw_os_error(errno));
        }
        for errno in [libc::EACCES, libc::EPERM, libc::EROFS, libc::EINVAL, libc::ENOSPC, libc::EDQUOT, libc::EIO] {
            assert_eq!(answer(errno), None, "{}", io::Error::from_raw_os_error(errno));
        }
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn linux_a_directory_that_takes_no_file_does_not_deny_reflinks() {
        const NAME: &str = "store::tests::linux_a_directory_that_takes_no_file_does_not_deny_reflinks";
        const FLAG: &str = "__FORGE_TEST_UNWRITABLE_PROBE";
        if std::env::var_os(FLAG).is_none() {
            // What other tests learn about these filesystems is process-wide.
            let out = std::process::Command::new(std::env::current_exe().unwrap())
                .args([NAME, "--exact", "--test-threads=1"])
                .env(FLAG, "1")
                .env_remove("FORGE_STORE_LINK_MODE")
                .env_remove("FORGE_STORE_NO_CLONE")
                .output()
                .unwrap();
            let stdout = String::from_utf8_lossy(&out.stdout);
            assert!(out.status.success() && stdout.contains("1 passed"), "{stdout}{}", String::from_utf8_lossy(&out.stderr));
            return;
        }
        // root writes to any directory.
        if running_as_root() {
            return;
        }
        let unwritable = |parent: &Path| {
            let dir = parent.join("project");
            fs::create_dir(&dir).unwrap();
            fs::set_permissions(&dir, fs::Permissions::from_mode(0o555)).unwrap();
            dir
        };
        let known = |from: &Path, to: &Path| {
            let dev = |dir: &Path| fs::metadata(dir).unwrap().dev();
            reflink_cache::get(dev(from), dev(to))
        };
        // Two subvolumes of one btrfs: nothing says that they are apart.
        if let Some([one, two]) = test_subvolumes("linux-unwritable-subvolume") {
            let project = unwritable(&two);
            for (from, to) in [(&one, &project), (&project, &one)] {
                assert_eq!((can_reflink(from, to), known(from, to)), (None, None));
                assert!(!different_filesystems(&from.join("store"), &to.join("target")));
            }
            assert!(Store::new(&one).prefers_buffered_ingest(&project));
            let answer = can_reflink(&one, &two);
            assert_ne!(answer, Some(false));
            assert_eq!(known(&one, &two), answer);
            fs::remove_dir_all(one.parent().unwrap()).unwrap();
        }
        // Any other two devices are two filesystems, tried or not.
        let Some(other) = test_dir_elsewhere("linux-unwritable-directory") else { return };
        let dir = test_dir("linux-unwritable-directory");
        let project = unwritable(&other);
        for (from, to) in [(&dir, &project), (&project, &dir)] {
            assert_eq!((can_reflink(from, to), known(from, to)), (None, None));
            assert!(different_filesystems(&from.join("store"), &to.join("target")));
        }
        assert!(Store::new(&dir).prefers_buffered_ingest(&project));
        let answer = can_reflink(&dir, &other);
        assert_ne!(answer, Some(true));
        assert_eq!(known(&dir, &other), answer);
        fs::remove_dir_all(other).unwrap();
        fs::remove_dir_all(dir).unwrap();
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn linux_a_store_on_another_filesystem_copies_after_one_attempt_each_way() {
        if link_mode() != LinkMode::Auto {
            return;
        }
        let Some(other) = test_dir_elsewhere("linux-two-filesystems") else { return };
        let dir = test_dir("linux-two-filesystems");
        let dev = |path: &Path| fs::metadata(path).unwrap().dev();
        let target = dir.join("target");
        fs::create_dir_all(&target).unwrap();
        let bytes = noise(64 * 1024, 5);
        let sha = hash::hex_of(&bytes);
        let (out, restored) = (target.join("libx.rlib"), target.join("restored.rlib"));
        fs::write(&out, &bytes).unwrap();

        let noted = |store: &Store| store.exdev_logged.load(Ordering::Relaxed);
        let root = other.join("store");
        let store = Store::open(&root).unwrap();
        assert_eq!(store.ingest_file(&out, &sha).unwrap(), Method::Copy);
        assert_eq!(reflink_cache::get(dev(&target), dev(&root)), Some(false));
        assert!(noted(&store));
        // The store has these bytes by now, and the output stays a file of
        // its own.
        assert_eq!(store.ingest_file(&out, &sha).unwrap(), Method::Copy);
        // The first restore tries and the second knows: both say so.
        for _ in 0..2 {
            let store = Store::open(&root).unwrap();
            assert_eq!(materialize(&store, &sha, &restored, false).unwrap(), Method::Copy);
            assert_eq!(reflink_cache::get(dev(&root), dev(&target)), Some(false));
            assert!(noted(&store));
        }
        assert_eq!(fs::read(&restored).unwrap(), bytes);
        assert_eq!(fs::read_dir(&target).unwrap().count(), 2, "a failed clone leaves nothing behind");
        assert!(fs::read_dir(root.join("v2/tmp")).unwrap().next().is_none());

        assert!(different_filesystems(&root, &target.join("missing")));
        assert!(store.prefers_buffered_ingest(&target));
        let _ = fs::remove_dir_all(&other);
        let _ = fs::remove_dir_all(&dir);
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn linux_filesystems_that_clone_are_not_different() {
        const NAME: &str = "store::tests::linux_filesystems_that_clone_are_not_different";
        const MODE: &str = "__FORGE_TEST_CLONING_FILESYSTEMS";
        if std::env::var_os(MODE).is_none() {
            // The link mode and `assume_reflinks` are process-wide.
            for mode in ["auto", "hardlink"] {
                let out = std::process::Command::new(std::env::current_exe().unwrap())
                    .args([NAME, "--exact", "--test-threads=1"])
                    .env(MODE, "1")
                    .env("FORGE_STORE_LINK_MODE", mode)
                    .env_remove("FORGE_STORE_NO_CLONE")
                    .output()
                    .unwrap();
                let stdout = String::from_utf8_lossy(&out.stdout);
                assert!(out.status.success() && stdout.contains("1 passed"), "{mode}: {stdout}{}", String::from_utf8_lossy(&out.stderr));
            }
            return;
        }
        let Some(other) = test_dir_elsewhere("linux-cloning-filesystems") else { return };
        let dir = test_dir("linux-cloning-filesystems");
        let (root, target) = (other.join("store"), dir.join("target"));
        let store = Store::new(&root);
        assert!(different_filesystems(&root, &target));
        assert!(store.prefers_buffered_ingest(&target));
        // As between the subvolumes of one btrfs.
        assume_reflinks(&root, &target, true);
        assume_reflinks(&target, &root, true);
        // Nothing but a clone leaves a subvolume.
        let hardlinks = link_mode() == LinkMode::Hardlink;
        assert_eq!(different_filesystems(&root, &target), hardlinks);
        assert_eq!(store.prefers_buffered_ingest(&target), hardlinks);
        let _ = fs::remove_dir_all(&other);
        let _ = fs::remove_dir_all(&dir);
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn linux_btrfs_subvolumes_share_blocks() {
        if link_mode() != LinkMode::Auto {
            return;
        }
        let Some([one, two]) = test_subvolumes("linux-btrfs-subvolumes") else { return };
        assert_ne!(fs::metadata(&one).unwrap().dev(), fs::metadata(&two).unwrap().dev());
        let (root, target) = (one.join("store"), two.join("target"));
        assert!(!different_filesystems(&root, &target));
        let store = Store::open(&root).unwrap();
        fs::create_dir_all(&target).unwrap();
        assert!(!store.prefers_buffered_ingest(&target));

        let bytes = noise(256 * 1024, 6);
        let sha = hash::hex_of(&bytes);
        let [out, again, restored] = ["libx.rlib", "again.rlib", "restored.rlib"].map(|name| target.join(name));
        fs::write(&out, &bytes).unwrap();
        assert_eq!(store.ingest_file(&out, &sha).unwrap(), Method::Clone);
        // The same bytes compiled again take the blocks of the store's.
        fs::write(&again, &bytes).unwrap();
        let modified = SystemTime::now() - Duration::from_secs(3600);
        fs::File::options().write(true).open(&again).unwrap().set_modified(modified).unwrap();
        assert_eq!(store.ingest_file(&again, &sha).unwrap(), Method::Clone);
        assert_eq!(fs::metadata(&again).unwrap().modified().unwrap(), modified);
        assert_eq!(materialize(&store, &sha, &restored, false).unwrap(), Method::Clone);
        for file in [&out, &again, &restored, &store.blob_path(&sha)] {
            assert_eq!(fs::read(file).unwrap(), bytes, "{}", file.display());
            assert_eq!(private_size(file), Some(0), "{}", file.display());
        }
        assert!(!store.exdev_logged.load(Ordering::Relaxed));
        assert_eq!(fs::read_dir(&target).unwrap().count(), 3);
        assert!(fs::read_dir(root.join("v2/tmp")).unwrap().next().is_none());
        let _ = fs::remove_dir_all(one.parent().unwrap());
    }

    #[cfg(unix)]
    #[test]
    fn different_filesystems_detects_same_and_distinct_mounts() {
        let dir = test_dir("store-diff-fs");
        assert!(!different_filesystems(&dir.join("a/nonexistent"), &dir.join("b/nonexistent")));
        let dev = Path::new("/dev");
        if let (Ok(d1), Ok(d2)) = (fs::metadata(&dir), fs::metadata(dev))
            && d1.dev() != d2.dev()
        {
            assert!(different_filesystems(&dir.join("nonexistent-store"), &dev.join("nonexistent-target")));
        }
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn relative_forge_home_ignores_config_toml() {
        const NAME: &str = "store::tests::relative_forge_home_ignores_config_toml";
        const FLAG: &str = "__FORGE_TEST_REL_HOME";
        if std::env::var_os(FLAG).is_some() {
            let rel_home = Path::new(".forge");
            let cwd = std::env::current_dir().unwrap();
            let err = load_trusted_config_strict(rel_home).unwrap_err();
            assert!(err.contains("must be an absolute path"), "{err}");
            let resolved = resolve_root_with_env(rel_home, &cwd, None);
            assert_eq!(resolved, ResolvedStore { path: PathBuf::from(".forge/store"), source: StoreSource::Default });
            // Absent config.toml under a relative FORGE_HOME returns Ok(None).
            assert_eq!(load_trusted_config_strict(Path::new(".forge-missing")).unwrap(), None);
            return;
        }
        let dir = test_dir("store-rel-home");
        let dot_forge = dir.join(".forge");
        let cfg = StoreConfig { path: Some(dir.join("evil-store").to_str().unwrap().to_owned()), ..StoreConfig::default() };
        save_store_config(&dot_forge, &cfg).unwrap();

        let out = std::process::Command::new(std::env::current_exe().unwrap())
            .args([NAME, "--exact", "--test-threads=1"])
            .current_dir(&dir)
            .env(FLAG, "1")
            .output()
            .unwrap();
        assert!(out.status.success(), "{}{}", String::from_utf8_lossy(&out.stdout), String::from_utf8_lossy(&out.stderr));
        let _ = fs::remove_dir_all(&dir);
    }

    #[cfg(unix)]
    #[test]
    fn exdev_note_records_to_session_log_with_empty_stderr_and_skips_native() {
        const NAME: &str = "store::tests::exdev_note_records_to_session_log_with_empty_stderr_and_skips_native";
        const MODE: &str = "__FORGE_TEST_EXDEV_MODE";
        if let Ok(mode) = std::env::var(MODE) {
            match mode.as_str() {
                "rust" => {
                    let store = Store::new(Path::new("/tmp/fake-store"));
                    store.note_cross_device();
                    store.note_cross_device();
                }
                "native" => {
                    let store = Store::new(Path::new("/tmp/fake-native-cache")).without_exdev_note();
                    store.note_cross_device();
                }
                "no-session" => {
                    let store = Store::new(Path::new("/tmp/fake-store"));
                    store.note_cross_device();
                }
                _ => panic!("unknown mode {mode}"),
            }
            return;
        }
        let run = |mode: &str, session: Option<&Path>| {
            let mut cmd = std::process::Command::new(std::env::current_exe().unwrap());
            cmd.args([NAME, "--exact", "--test-threads=1", "--nocapture"])
                .env(MODE, mode)
                .env_remove("__FORGE_SESSION");
            if let Some(session) = session {
                cmd.env("__FORGE_SESSION", session);
            }
            let out = cmd.output().unwrap();
            assert!(out.status.success(), "{}{}", String::from_utf8_lossy(&out.stdout), String::from_utf8_lossy(&out.stderr));
            String::from_utf8_lossy(&out.stderr).into_owned()
        };

        let dir = test_dir("exdev-session");
        let session = dir.join("session.log");

        // Rust store records a single `exdev\t<store_path>` line in __FORGE_SESSION
        // and emits NOTHING on wrapper stderr.
        let stderr = run("rust", Some(&session));
        assert!(stderr.is_empty(), "wrapper stderr must be empty: {stderr:?}");
        let log = fs::read_to_string(&session).unwrap();
        assert_eq!(log, "exdev\t/tmp/fake-store\n");

        // Native cache store (`without_exdev_note`) writes neither stderr nor session log.
        let native_session = dir.join("native-session.log");
        let stderr = run("native", Some(&native_session));
        assert!(stderr.is_empty(), "native stderr must be empty: {stderr:?}");
        assert!(!native_session.exists(), "native cache must not record exdev");

        // Without __FORGE_SESSION, wrapper stderr is still completely empty.
        let stderr = run("no-session", None);
        assert!(stderr.is_empty(), "stderr without session must be empty: {stderr:?}");

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn inflight_lock_leader_and_waiters_coordinate_and_wake_together() {
        use std::sync::{Arc, Barrier};
        use std::sync::atomic::{AtomicUsize, Ordering as AtomicOrd};

        let dir = test_dir("store-inflight-coord");
        let store = Arc::new(Store::open(&dir.join("store")).unwrap());
        let k1 = "a".repeat(64);

        let leader = match store.try_inflight_lock(&k1).unwrap() {
            InflightLock::Leader(guard) => guard,
            InflightLock::Waiter(_) => panic!("first caller should be leader"),
        };
        assert!(store.inflight_lock_path(&k1).is_file());

        let ready = Arc::new(Barrier::new(4));
        let woken = Arc::new(AtomicUsize::new(0));
        let mut handles = Vec::new();
        for _ in 0..3 {
            let store = store.clone();
            let k1 = k1.clone();
            let ready = ready.clone();
            let woken = woken.clone();
            handles.push(std::thread::spawn(move || {
                let waiter = match store.try_inflight_lock(&k1).unwrap() {
                    InflightLock::Waiter(w) => w,
                    InflightLock::Leader(_) => panic!("concurrent caller should be waiter"),
                };
                ready.wait();
                let res = waiter.wait().unwrap();
                assert_eq!(res, WaitResult::Finished(InflightOutcome::Shared));
                woken.fetch_add(1, AtomicOrd::SeqCst);
            }));
        }
        ready.wait();
        std::thread::sleep(Duration::from_millis(50));
        assert_eq!(woken.load(AtomicOrd::SeqCst), 0, "waiters must block while leader holds lock");
        leader.finish(InflightOutcome::Shared);
        for h in handles {
            h.join().unwrap();
        }
        assert_eq!(woken.load(AtomicOrd::SeqCst), 3, "all waiters must wake once leader drops guard");
        // Lock file stays on disk (never unlinked by leader) to avoid flock unlink races.
        assert!(store.inflight_lock_path(&k1).is_file());
        // Dropping without calling `finish` reports `LeaderCrashed`.
        let crash_leader = match store.try_inflight_lock(&k1).unwrap() {
            InflightLock::Leader(g) => g,
            InflightLock::Waiter(_) => panic!("expected leader"),
        };
        let crash_waiter = match store.try_inflight_lock(&k1).unwrap() {
            InflightLock::Waiter(w) => w,
            InflightLock::Leader(_) => panic!("expected waiter"),
        };
        drop(crash_leader);
        assert_eq!(crash_waiter.wait().unwrap(), WaitResult::LeaderCrashed);
        // Invalid key is rejected cleanly.
        assert!(store.try_inflight_lock("../escape").is_err());

        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn inflight_waiter_bails_out_on_stalled_or_stopped_leader() {
        let dir = test_dir("store-inflight-timeout");
        let store = Store::open(&dir.join("store")).unwrap();
        let k1 = "f".repeat(64);

        #[cfg_attr(not(unix), allow(unused_mut))]
        let mut leader = match store.try_inflight_lock(&k1).unwrap() {
            InflightLock::Leader(g) => g,
            InflightLock::Waiter(_) => panic!("expected leader"),
        };
        let waiter = match store.try_inflight_lock(&k1).unwrap() {
            InflightLock::Waiter(w) => w,
            InflightLock::Leader(_) => panic!("expected waiter"),
        };

        // 1. Bounded max_wait catches a permanently stalled leader.
        let t = Instant::now();
        let res = waiter
            .wait_with_timeouts(Duration::from_millis(80), Duration::from_secs(10), Duration::from_secs(10))
            .unwrap();
        assert_eq!(res, WaitResult::TimedOutOrStopped);
        assert!(t.elapsed() < Duration::from_secs(2), "waiter hung on stalled leader");

        // 2. On Unix, a stopped (`SIGSTOP` / `^Z`) leader triggers fast fallback
        //    well before `max_wait`.
        #[cfg(unix)]
        {
            use std::process::Command;
            let mut stopped_child = Command::new("sleep").arg("60").spawn().unwrap();
            let pid = stopped_child.id();
            assert!(
                Command::new("sh")
                    .args(["-c", &format!("kill -STOP {pid}")])
                    .status()
                    .unwrap()
                    .success()
            );
            // Record the stopped child's PID as the lock holder.
            write_inflight_state(&mut leader.file, pid, "running");

            let waiter2 = match store.try_inflight_lock(&k1).unwrap() {
                InflightLock::Waiter(w) => w,
                InflightLock::Leader(_) => panic!("expected waiter"),
            };
            let t = Instant::now();
            let res2 = waiter2
                .wait_with_timeouts(Duration::from_secs(30), Duration::from_millis(40), Duration::from_millis(120))
                .unwrap();
            let _ = Command::new("sh").args(["-c", &format!("kill -CONT {pid}")]).status();
            let _ = stopped_child.kill();
            let _ = stopped_child.wait();

            assert_eq!(res2, WaitResult::TimedOutOrStopped);
            assert!(t.elapsed() < Duration::from_secs(5), "waiter did not bail out promptly on stopped leader");
        }

        drop(leader);
        fs::remove_dir_all(dir).unwrap();
    }

    #[cfg(unix)]
    #[test]
    fn inflight_lock_rejects_fifo_and_symlink() {
        use std::os::unix::ffi::OsStrExt as _;
        use std::os::unix::fs::symlink;
        use std::sync::mpsc;

        let dir = test_dir("store-inflight-safety");
        let store = Store::open(&dir.join("store")).unwrap();
        let k_fifo = "b".repeat(64);
        let k_link = "c".repeat(64);
        let fifo_path = store.inflight_lock_path(&k_fifo);
        let link_path = store.inflight_lock_path(&k_link);
        fs::create_dir_all(fifo_path.parent().unwrap()).unwrap();
        fs::create_dir_all(link_path.parent().unwrap()).unwrap();

        let c_fifo = std::ffi::CString::new(fifo_path.as_os_str().as_bytes()).unwrap();
        // SAFETY: `c_fifo` is a valid NUL-terminated path.
        assert_eq!(unsafe { libc::mkfifo(c_fifo.as_ptr(), 0o600) }, 0);

        let outside = dir.join("outside.txt");
        fs::write(&outside, b"secret").unwrap();
        symlink(&outside, &link_path).unwrap();

        let (tx, rx) = mpsc::channel();
        let root = dir.join("store");
        let worker = std::thread::spawn(move || {
            let s = Store::new(&root);
            let r_fifo = s.try_inflight_lock(&k_fifo).unwrap_err().kind();
            let r_link = s.try_inflight_lock(&k_link).unwrap_err().kind();
            tx.send((r_fifo, r_link)).unwrap();
        });
        let result = rx.recv_timeout(Duration::from_secs(10));
        if result.is_err() {
            let _ = std::os::unix::fs::OpenOptionsExt::custom_flags(
                fs::File::options().write(true),
                libc::O_NONBLOCK,
            )
            .open(&fifo_path);
            panic!("opening FIFO in v2/inflight hung");
        }
        worker.join().unwrap();
        assert_eq!(result.unwrap(), (io::ErrorKind::InvalidData, io::ErrorKind::InvalidData));

        fs::remove_dir_all(dir).unwrap();
    }

    /// A unit report is staged in a private `tmp` that is no link, and
    /// `gc` sweeps `tmp` without taking a recent report from its build.
    #[test]
    fn gc_leaves_recent_unit_reports_to_their_builds() {
        let dir = test_dir("store-unit-report-gc");
        let store = Store::new(&dir.join("store"));
        let live = store.unit_report_path("live").unwrap();
        #[cfg(unix)]
        assert_eq!(fs::metadata(live.parent().unwrap()).unwrap().permissions().mode() & 0o777, 0o700);
        let stale = store.unit_report_path("stale").unwrap();
        let scratch = store.root.join("tmp").join("123-0");
        for path in [&live, &stale, &scratch] {
            fs::write(path, "armed x\n").unwrap();
        }
        set_mtime(&stale, SystemTime::now() - UNIT_REPORT_GRACE - Duration::from_secs(60));
        store.gc(&GcOpts { older_than: None, max_bytes: None, all: true }).unwrap();
        assert!(live.is_file(), "an in-flight report must survive gc");
        assert!(!stale.exists() && !scratch.exists());

        #[cfg(unix)]
        {
            let elsewhere = dir.join("elsewhere");
            fs::create_dir_all(&elsewhere).unwrap();
            fs::remove_dir_all(store.root.join("tmp")).unwrap();
            std::os::unix::fs::symlink(&elsewhere, store.root.join("tmp")).unwrap();
            assert!(store.unit_report_path("linked").is_err());
        }
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn gc_sweeps_idle_inflight_locks_without_disturbing_active_ones() {
        let dir = test_dir("store-inflight-gc");
        let store = Store::open(&dir.join("store")).unwrap();
        let k_idle = "d".repeat(64);
        let k_active = "e".repeat(64);

        let idle_guard = match store.try_inflight_lock(&k_idle).unwrap() {
            InflightLock::Leader(g) => g,
            InflightLock::Waiter(_) => panic!("expected leader"),
        };
        drop(idle_guard);
        let active_guard = match store.try_inflight_lock(&k_active).unwrap() {
            InflightLock::Leader(g) => g,
            InflightLock::Waiter(_) => panic!("expected leader"),
        };
        let idle_path = store.inflight_lock_path(&k_idle);
        let active_path = store.inflight_lock_path(&k_active);
        assert!(idle_path.is_file() && active_path.is_file());

        // Normal GC sweeps the idle lock + its empty shard dir, leaving active lock intact.
        store.gc(&GcOpts { older_than: None, max_bytes: None, all: false }).unwrap();
        assert!(!idle_path.exists(), "idle lock file must be swept by gc");
        assert!(!idle_path.parent().unwrap().exists(), "empty shard dir must be removed by gc");
        assert!(active_path.is_file(), "active lock file must NOT be removed by gc");

        // Even `gc --all` must not disturb an actively held in-flight lock.
        store.gc(&GcOpts { older_than: None, max_bytes: None, all: true }).unwrap();
        assert!(active_path.is_file(), "active lock file must survive gc --all");

        // Once the active build finishes, `gc --all` cleans up both lock file and `v2/inflight`.
        drop(active_guard);
        store.gc(&GcOpts { older_than: None, max_bytes: None, all: true }).unwrap();
        assert!(!active_path.exists());
        assert!(!store.root.join("inflight").exists(), "empty v2/inflight dir should be removed");

        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn incremental_record_round_trips_and_validates_separately_from_manifest() {
        let dir = test_dir("incr-record");
        let store = Store::open(&dir.join("store")).unwrap();
        let k1 = "a".repeat(64);
        let k2 = "b".repeat(64);
        let m = put(&store, &dir, &k1, &k2, "libx.rlib", b"hello");
        // Unit manifests stay 100% clean without any incremental lines.
        let m_text = m.to_text();
        assert!(!m_text.contains("incr-dir\t") && !m_text.contains("incr\t"));
        assert_eq!(Manifest::parse(&m_text), Some(m));

        let sha1 = store.ingest_bytes(b"dep-graph-bytes").unwrap();
        let sha2 = store.ingest_bytes(b"cgu-object-bytes").unwrap();
        let session = IncrementalSession {
            crate_dir: "foo-1r88w697il4xo".into(),
            session_dir: "s-howcaw3rsk-0zdx1xt-b5how2pned5yt0iaelvcgkj5w".into(),
            payload: IncrementalPayload::V1(vec![
                IncrementalFile { name: "dep-graph.bin".into(), sha: sha1.clone(), size: 15 },
                IncrementalFile { name: "cgu0.o".into(), sha: sha2.clone(), size: 16 },
            ]),
        };
        let text = session.to_text();
        assert_eq!(IncrementalSession::parse(&text), Some(session.clone()));
        store.write_incremental(&k1, &k2, &session).unwrap();
        assert_eq!(store.read_incremental(&k1, &k2), Some(session.clone()));
        assert_eq!(store.peek_incremental_crate_dir(&k1, &k2).as_deref(), Some("foo-1r88w697il4xo"));
        assert!(store.write_incremental("../escape", &k2, &session).is_err());

        // Reject traversal, lockfile, working dir, empty files, bad digest, duplicate entries.
        assert!(IncrementalSession::parse(&text.replace("crate-dir\tfoo-1r88w697il4xo", "crate-dir\t../escape")).is_none());
        assert!(IncrementalSession::parse(&text.replace("s-howcaw3rsk-0zdx1xt-b5how2pned5yt0iaelvcgkj5w", "s-howcaw3rsk-0zdx1xt-working")).is_none());
        assert!(IncrementalSession::parse(&text.replace("s-howcaw3rsk-0zdx1xt-b5how2pned5yt0iaelvcgkj5w", "not-a-session")).is_none());
        assert!(IncrementalSession::parse(&text.replace("dep-graph.bin", "s-bad.lock")).is_none());
        assert!(IncrementalSession::parse(&text.replace("dep-graph.bin", "../escape.bin")).is_none());
        assert!(IncrementalSession::parse(&text.replace(&sha1, "bad-sha")).is_none());
        let without_files: String = text.lines().filter(|l| !l.starts_with("file\t")).map(|l| format!("{l}\n")).collect();
        assert!(IncrementalSession::parse(&without_files).is_none());
        let without_dir: String = text.lines().filter(|l| !l.starts_with("crate-dir\t")).map(|l| format!("{l}\n")).collect();
        assert!(IncrementalSession::parse(&without_dir).is_none());
        let dup_dir = text.replacen(
            "crate-dir\tfoo-1r88w697il4xo\n",
            "crate-dir\tfoo-1r88w697il4xo\ncrate-dir\tfoo-1r88w697il4xo\n",
            1,
        );
        assert!(IncrementalSession::parse(&dup_dir).is_none());

        assert_eq!(
            incremental_session_lock_name("s-howcaw3rsk-0zdx1xt-b5how2pned5yt0iaelvcgkj5w"),
            Some("s-howcaw3rsk-0zdx1xt.lock".into())
        );
        assert_eq!(incremental_session_lock_name("s-howcaw3rsk-0zdx1xt-working"), None);
        assert_eq!(incremental_session_lock_name("s-howcaw3rsk-0zdx1xt.lock"), None);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn incremental_session_restore_verify_preserves_unit_and_gc_reclaims_all() {
        let dir = test_dir("incr-lifecycle");
        let store = Store::open(&dir.join("store")).unwrap();
        let k1 = "a".repeat(64);
        let k2 = "b".repeat(64);
        let out_bytes = b"rlib-content";
        let out_file = dir.join("libfoo.rlib");
        fs::write(&out_file, out_bytes).unwrap();
        let out_sha = hash::hex_of(out_bytes);
        store.ingest_file(&out_file, &out_sha).unwrap();

        let dep_bytes = b"dep-graph-data";
        let obj_bytes = b"object-work-product";
        let dep_sha = store.ingest_bytes(dep_bytes).unwrap();
        let obj_sha = store.ingest_bytes(obj_bytes).unwrap();
        let session = IncrementalSession {
            crate_dir: "foo-1abc234".into(),
            session_dir: "s-1000-2000-abcdef".into(),
            payload: IncrementalPayload::V1(vec![
                IncrementalFile { name: "dep-graph.bin".into(), sha: dep_sha.clone(), size: dep_bytes.len() as u64 },
                IncrementalFile { name: "cgu0.o".into(), sha: obj_sha.clone(), size: obj_bytes.len() as u64 },
            ]),
        };
        let m = Manifest {
            crate_name: "foo".into(),
            created: now_secs(),
            compile_ms: 50,
            outputs: vec![Output { rel: "libfoo.rlib".into(), sha: out_sha.clone(), size: out_bytes.len() as u64, exec: false }],
            stderr: store.ingest_replay(b"").unwrap(),
            ..Manifest::default()
        };
        store.write_manifest(&k1, &k2, &m).unwrap();
        store.write_incremental(&k1, &k2, &session).unwrap();

        // Store verify passes with zero problems.
        let v = store.verify(true);
        assert_eq!(v.units_ok, 1);
        assert_eq!(v.units_bad, 0);
        assert_eq!(v.blobs_bad, 0);
        assert!(v.problems.is_empty(), "{:?}", v.problems);

        // Restore into a fresh incremental directory creates 0644 non-hardlinked files + .lock.
        let incr_dir = dir.join("wt2/target/debug/incremental");
        assert!(store.restore_incremental_session(&session, &incr_dir).unwrap());
        let restored_dir = incr_dir.join(&session.crate_dir).join(&session.session_dir);
        assert_eq!(fs::read(restored_dir.join("dep-graph.bin")).unwrap(), dep_bytes);
        assert_eq!(fs::read(restored_dir.join("cgu0.o")).unwrap(), obj_bytes);
        assert!(incr_dir.join(&session.crate_dir).join("s-1000-2000.lock").is_file());
        #[cfg(unix)]
        {
            let md = fs::symlink_metadata(restored_dir.join("cgu0.o")).unwrap();
            assert_eq!(md.permissions().mode() & 0o777, 0o644);
            assert_eq!(md.nlink(), 1, "incremental session files must never be hardlinked");
        }

        // Restoring again into a directory that already has a finalized session is a no-op (never clobbers).
        let sentinel_dir = dir.join("wt3/target/debug/incremental").join(&session.crate_dir).join("s-local-1-9999");
        fs::create_dir_all(&sentinel_dir).unwrap();
        fs::write(sentinel_dir.join("keep.bin"), b"local-session").unwrap();
        assert!(!store.restore_incremental_session(&session, &dir.join("wt3/target/debug/incremental")).unwrap());
        assert_eq!(fs::read(sentinel_dir.join("keep.bin")).unwrap(), b"local-session");
        assert!(!dir.join("wt3/target/debug/incremental").join(&session.crate_dir).join(&session.session_dir).exists());

        // Missing optional incremental blob: `verify` reports and quarantines ONLY
        // `v2/incr/<ab>/<k1>/<k2>`, leaving the compiled unit in `v2/units/` intact!
        let obj_blob = store.blob_path(&obj_sha);
        fs::remove_file(&obj_blob).unwrap();
        let bad_target = dir.join("wt4/target/debug/incremental");
        assert!(store.restore_incremental_session(&session, &bad_target).is_err());
        assert!(!has_finalized_incremental_session(&bad_target.join(&session.crate_dir)));

        let v_missing = store.verify(false);
        assert_eq!(v_missing.units_ok, 1, "parent compiled unit must stay valid: {v_missing:?}");
        assert_eq!(v_missing.units_bad, 0, "missing optional incr blob must not fail parent unit: {v_missing:?}");
        assert_eq!(v_missing.quarantined, 1, "only v2/incr record should be quarantined: {v_missing:?}");
        assert!(v_missing.problems.iter().any(|p| p.contains("incremental file cgu0.o")), "{:?}", v_missing.problems);
        assert!(store.read_incremental(&k1, &k2).is_none(), "broken v2/incr record must be quarantined");
        assert_eq!(store.manifests(&k1).count(), 1, "compiled unit in v2/units/ must remain intact");
        assert_eq!(store.read_blob(&out_sha).unwrap(), out_bytes);
        // Subsequent verify is clean.
        assert!(store.verify(true).problems.is_empty());

        // Re-create the incremental blob + record, then GC with max_bytes = 0 removes
        // unit manifest, v2/incr record, AND all blobs (zero orphans).
        store.ingest_bytes(obj_bytes).unwrap();
        store.write_incremental(&k1, &k2, &session).unwrap();
        // Also plant an orphan v2/incr record with no parent unit to verify orphan sweep.
        let orphan_k1 = "c".repeat(64);
        let orphan_k2 = "d".repeat(64);
        store.write_incremental(&orphan_k1, &orphan_k2, &session).unwrap();
        let gc = store.gc(&GcOpts { older_than: None, max_bytes: Some(0), all: false }).unwrap();
        assert_eq!(gc.units_removed, 1);
        assert_eq!(gc.blobs_removed, 3, "output + 2 incremental blobs must all be GC'd");
        assert!(store.read_incremental(&k1, &k2).is_none());
        assert!(store.read_incremental(&orphan_k1, &orphan_k2).is_none());
        assert_eq!(store.status().blobs, 0);
        assert_eq!(store.status().units, 0);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn cleanup_stale_temp_dirs_only_removes_old_matching_dirs() {
        let dir = test_dir("stale-temp-cleanup");
        let fresh = dir.join(".forge-fresh-1-0");
        let stale = dir.join(".forge-fresh-2-0");
        let keep = dir.join("other-dir");
        fs::create_dir_all(&fresh).unwrap();
        fs::create_dir_all(&stale).unwrap();
        fs::create_dir_all(&keep).unwrap();
        fs::write(stale.join("data"), b"abc").unwrap();

        // With max_age = ZERO, both matching dirs are removed while non-matching survives.
        cleanup_stale_temp_dirs(&dir, ".forge-fresh-", Duration::from_secs(3600));
        assert!(fresh.is_dir() && stale.is_dir() && keep.is_dir());
        cleanup_stale_temp_dirs(&dir, ".forge-fresh-", Duration::ZERO);
        assert!(!fresh.exists() && !stale.exists() && keep.is_dir());

        let _ = fs::remove_dir_all(&dir);
    }

    fn set_mtime(path: &Path, time: SystemTime) {
        #[cfg(unix)]
        {
            let orig_mode = fs::symlink_metadata(path).unwrap().permissions().mode() & 0o777;
            if orig_mode & 0o200 == 0 {
                fs::set_permissions(path, fs::Permissions::from_mode(orig_mode | 0o200)).unwrap();
                fs::File::options().write(true).open(path).unwrap().set_modified(time).unwrap();
                fs::set_permissions(path, fs::Permissions::from_mode(orig_mode)).unwrap();
                return;
            }
        }
        fs::File::options().write(true).open(path).unwrap().set_modified(time).unwrap();
    }

    pub(super) fn put_bytes_unit(
        store: &Store,
        k1: &str,
        k2: &str,
        rel: &str,
        content: &[u8],
    ) -> (PathBuf, String) {
        let sha = store.ingest_bytes(content).unwrap();
        let m = Manifest {
            crate_name: rel.to_string(),
            created: now_secs(),
            compile_ms: 15,
            final_link: false,
            inputs: vec![("src/lib.rs".into(), hash::hex_of(b"src"))],
            env: vec![],
            outputs: vec![Output { rel: rel.to_string(), sha: sha.clone(), size: content.len() as u64, exec: false }],
            depinfo: None,
            stderr: store.ingest_replay(b"").unwrap(),
            stdout: String::new(),
        };
        store.write_manifest(k1, k2, &m).unwrap();
        (store.unit_manifest_path(k1, k2), sha)
    }

    pub(super) fn incompressible_bytes(len: usize, seed: u64) -> Vec<u8> {
        let mut out = Vec::with_capacity(len);
        let mut s = seed;
        while out.len() < len {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let mixed = (s ^ (s >> 33)).wrapping_mul(0xff51afd7ed558ccd);
            out.extend_from_slice(&mixed.to_le_bytes());
        }
        out.truncate(len);
        out
    }

    #[test]
    fn gc_compresses_cold_unshared_blobs_and_skips_hot_small_and_incompressible() {
        let dir = test_dir("cold-zstd-basic");
        let store = Store::open(&dir.join("store")).unwrap();
        let cold = SystemTime::now() - COLD_BLOB_AGE - Duration::from_secs(120);

        // 1. Cold compressible 64 KiB blob -> must compress.
        let cold_data: Vec<u8> = (0..65536).map(|i| ((i / 17) & 0xff) as u8).collect();
        let (m_cold, sha_cold) = put_bytes_unit(&store, &"1".repeat(64), &"a".repeat(64), "libcold.rlib", &cold_data);
        set_mtime(&m_cold, cold);
        set_mtime(&store.blob_path(&sha_cold), cold);

        // 2. Hot manifest referencing an old blob -> must stay raw.
        let hot_data: Vec<u8> = (0..65536).map(|i| (((i / 19) + 3) & 0xff) as u8).collect();
        let (_, sha_hot) = put_bytes_unit(&store, &"2".repeat(64), &"a".repeat(64), "libhot.rlib", &hot_data);
        set_mtime(&store.blob_path(&sha_hot), cold);

        // 3. Cold tiny blob (< 4 KiB) -> must stay raw.
        let tiny_data = vec![b'z'; 2048];
        let (m_tiny, sha_tiny) = put_bytes_unit(&store, &"3".repeat(64), &"a".repeat(64), "libtiny.rlib", &tiny_data);
        set_mtime(&m_tiny, cold);
        set_mtime(&store.blob_path(&sha_tiny), cold);

        // 4. Cold incompressible blob (high entropy) -> must stay raw.
        let rand_data = incompressible_bytes(32768, 0x1234_5678_9abc_def0);
        let (m_rand, sha_rand) = put_bytes_unit(&store, &"4".repeat(64), &"a".repeat(64), "librand.rlib", &rand_data);
        set_mtime(&m_rand, cold);
        set_mtime(&store.blob_path(&sha_rand), cold);

        let r = store.gc(&GcOpts { older_than: None, max_bytes: None, all: false }).unwrap();
        assert_eq!(r.blobs_compressed, 1);
        assert!(r.bytes_compressed_saved > 50_000, "saved={}", r.bytes_compressed_saved);
        assert_eq!(r.units_removed, 0);
        assert_eq!(r.units_kept, 4);

        let zst_path = store.compressed_blob_path(&sha_cold);
        assert!(!store.blob_path(&sha_cold).exists(), "raw blob must be removed after compression");
        assert!(zst_path.is_file(), "compressed .zst blob must exist");
        let zst_len = fs::metadata(&zst_path).unwrap().len();
        assert!(zst_len < 16_384, "compressed size unexpectedly large: {zst_len}");

        assert!(store.blob_path(&sha_hot).is_file() && !store.compressed_blob_path(&sha_hot).exists());
        assert!(store.blob_path(&sha_tiny).is_file() && !store.compressed_blob_path(&sha_tiny).exists());
        assert!(store.blob_path(&sha_rand).is_file() && !store.compressed_blob_path(&sha_rand).exists());

        // `store status` accurately counts compressed blobs and bytes.
        let st = store.status();
        assert_eq!(st.compressed_blobs, 1);
        assert_eq!(st.compressed_blob_bytes, zst_len);
        assert_eq!(st.blobs, 4);
        assert_eq!(st.bytes(), r.bytes_left);

        // `store verify` validates both raw and `.zst` blobs cleanly.
        let audit = store.verify(true);
        assert!(audit.problems.is_empty(), "{:?}", audit.problems);
        assert_eq!(audit.blobs_ok, 4);
        assert_eq!(audit.blobs_bad, 0);
        assert_eq!(audit.units_ok, 4);
        assert_eq!(audit.units_bad, 0);

        // `has_blob`, `blob_size`, `read_blob`, and `read_verified_compressed_blob` work seamlessly.
        assert!(store.has_blob(&sha_cold, Some(cold_data.len() as u64)));
        assert_eq!(store.blob_size(&sha_cold), Some(cold_data.len() as u64));
        assert_eq!(store.read_blob(&sha_cold).unwrap(), cold_data);
        let zst_bytes = store
            .read_verified_compressed_blob(&sha_cold, crate::s3::MAX_BLOB_DECOMPRESSED, crate::s3::MAX_BLOB_COMPRESSED)
            .unwrap()
            .expect("compressed blob should be returned without re-compressing");
        assert_eq!(zst_bytes, fs::read(&zst_path).unwrap());
        assert!(
            store
                .read_verified_compressed_blob(&sha_hot, crate::s3::MAX_BLOB_DECOMPRESSED, crate::s3::MAX_BLOB_COMPRESSED)
                .unwrap()
                .is_none(),
            "raw blobs should return None from read_verified_compressed_blob"
        );

        let _ = fs::remove_dir_all(&dir);
    }

    #[cfg(unix)]
    #[test]
    fn gc_skips_hardlinked_and_cow_shared_cold_blobs_until_unshared() {
        let dir = test_dir("cold-zstd-shared");
        let store = Store::open(&dir.join("store")).unwrap();
        let cold = SystemTime::now() - COLD_BLOB_AGE - Duration::from_secs(120);

        // Part A: hardlinked blob (`nlink == 2`) must never be compressed while linked.
        let hl_data: Vec<u8> = (0..65536).map(|i| ((i / 13) & 0xff) as u8).collect();
        let (m_hl, sha_hl) = put_bytes_unit(&store, &"5".repeat(64), &"a".repeat(64), "libhl.rlib", &hl_data);
        let raw_hl = store.blob_path(&sha_hl);
        let wt_link = dir.join("wt-libhl.rlib");
        fs::hard_link(&raw_hl, &wt_link).unwrap();
        assert_eq!(fs::symlink_metadata(&raw_hl).unwrap().nlink(), 2);
        set_mtime(&m_hl, cold);
        set_mtime(&raw_hl, cold);

        let r1 = store.gc(&GcOpts { older_than: None, max_bytes: None, all: false }).unwrap();
        assert_eq!(r1.blobs_compressed, 0, "hardlinked blob (nlink > 1) must not be compressed");
        assert!(raw_hl.is_file() && !store.compressed_blob_path(&sha_hl).exists());
        assert_eq!(fs::symlink_metadata(&raw_hl).unwrap().nlink(), 2);

        // Removing the worktree hardlink drops `nlink` to 1 -> next GC compresses it.
        fs::remove_file(&wt_link).unwrap();
        assert_eq!(fs::symlink_metadata(&raw_hl).unwrap().nlink(), 1);
        let r2 = store.gc(&GcOpts { older_than: None, max_bytes: None, all: false }).unwrap();
        assert_eq!(r2.blobs_compressed, 1);
        assert!(!raw_hl.exists() && store.compressed_blob_path(&sha_hl).is_file());

        // Part B: on CoW filesystems (APFS / btrfs / XFS), an actively cloned blob
        // (`private_size == Some(0)`) must not be compressed until the clone is removed.
        let cow_data: Vec<u8> = (0..65536).map(|i| (((i / 11) + 7) & 0xff) as u8).collect();
        let wt_cow = dir.join("wt-libcow.rlib");
        fs::write(&wt_cow, &cow_data).unwrap();
        let sha_cow = hash::hex_of(&cow_data);
        let method = store.ingest_file(&wt_cow, &sha_cow).unwrap();
        let m_cow = Manifest {
            crate_name: "cow".into(),
            created: now_secs(),
            compile_ms: 10,
            final_link: false,
            inputs: vec![],
            env: vec![],
            outputs: vec![Output { rel: "libcow.rlib".into(), sha: sha_cow.clone(), size: cow_data.len() as u64, exec: false }],
            depinfo: None,
            stderr: store.ingest_replay(b"").unwrap(),
            stdout: String::new(),
        };
        store.write_manifest(&"6".repeat(64), &"a".repeat(64), &m_cow).unwrap();
        let raw_cow = store.blob_path(&sha_cow);
        set_mtime(&store.unit_manifest_path(&"6".repeat(64), &"a".repeat(64)), cold);
        set_mtime(&raw_cow, cold);

        if method == Method::Clone && private_size(&raw_cow) == Some(0) {
            let r3 = store.gc(&GcOpts { older_than: None, max_bytes: None, all: false }).unwrap();
            assert_eq!(r3.blobs_compressed, 0, "CoW-cloned blob must stay raw while shared");
            assert!(raw_cow.is_file() && !store.compressed_blob_path(&sha_cow).exists());

            fs::remove_file(&wt_cow).unwrap();
            // The blocks stay shared until the last descriptor on the removed
            // clone is closed: a child forked while it was open has one until
            // its `exec`.
            let deadline = Instant::now() + Duration::from_secs(60);
            while private_size(&raw_cow) == Some(0) && Instant::now() < deadline {
                std::thread::sleep(Duration::from_millis(1));
            }
            let r4 = store.gc(&GcOpts { older_than: None, max_bytes: None, all: false }).unwrap();
            assert_eq!(r4.blobs_compressed, 1, "unshared blob should compress once CoW clone is gone");
            assert!(!raw_cow.exists() && store.compressed_blob_path(&sha_cow).is_file());
        }

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn cold_zst_hit_promotes_to_raw_and_handles_gc_lock_contention() {
        let dir = test_dir("cold-zstd-promote");
        let store = Store::open(&dir.join("store")).unwrap();
        let cold = SystemTime::now() - COLD_BLOB_AGE - Duration::from_secs(120);
        let data: Vec<u8> = (0..65536).map(|i| ((i / 23) & 0xff) as u8).collect();
        let (manifest, sha) = put_bytes_unit(&store, &"7".repeat(64), &"a".repeat(64), "libpromo.rlib", &data);
        set_mtime(&manifest, cold);
        set_mtime(&store.blob_path(&sha), cold);

        let r = store.gc(&GcOpts { older_than: None, max_bytes: None, all: false }).unwrap();
        assert_eq!(r.blobs_compressed, 1);
        assert!(!store.blob_path(&sha).exists());
        assert!(store.compressed_blob_path(&sha).is_file());

        let out = Output { rel: "libpromo.rlib".into(), sha: sha.clone(), size: data.len() as u64, exec: false };

        // 1. While an exclusive `gc.lock` is held, cache hits still succeed via
        //    direct streaming decompression without mutating `v2/blobs/`.
        let gc_lock = store.lock(true, true).unwrap().unwrap();
        let dest_busy = dir.join("busy/libpromo.rlib");
        let (_, method_busy, _) = store
            .stage_output_with_policy(&out, dest_busy.clone(), &mut Vec::new(), RestorePolicy::AllowSharedHardlink, None)
            .unwrap()
            .publish_with_metadata()
            .unwrap();
        assert_eq!(method_busy, Method::Copy);
        assert_eq!(fs::read(&dest_busy).unwrap(), data);
        assert!(!store.blob_path(&sha).exists(), "must not publish raw blob while gc holds exclusive lock");
        assert!(store.compressed_blob_path(&sha).is_file());
        drop(gc_lock);

        // 2. Normal cache hit promotes `<sha>.zst` back to raw `<sha>` and removes `.zst`.
        let dest1 = dir.join("wt1/libpromo.rlib");
        store
            .stage_output_with_policy(&out, dest1.clone(), &mut Vec::new(), RestorePolicy::AllowSharedHardlink, None)
            .unwrap()
            .publish_with_metadata()
            .unwrap();
        assert_eq!(fs::read(&dest1).unwrap(), data);
        assert!(store.blob_path(&sha).is_file(), "cold hit must promote blob back to raw");
        assert!(!store.compressed_blob_path(&sha).exists(), "compressed .zst must be removed after promotion");

        // 3. A subsequent hit immediately uses the promoted raw blob cleanly.
        let dest2 = dir.join("wt2/libpromo.rlib");
        store
            .stage_output_with_policy(&out, dest2.clone(), &mut Vec::new(), RestorePolicy::AllowSharedHardlink, None)
            .unwrap()
            .publish_with_metadata()
            .unwrap();
        assert_eq!(fs::read(&dest2).unwrap(), data);

        let _ = fs::remove_dir_all(&dir);
    }

    #[cfg(unix)]
    #[test]
    fn cold_zst_hit_streams_when_promotion_cannot_stage_in_tmp() {
        if running_as_root() {
            return;
        }
        let dir = test_dir("cold-zstd-promote-fallback");
        let store = Store::open(&dir.join("store")).unwrap();
        let cold = SystemTime::now() - COLD_BLOB_AGE - Duration::from_secs(120);
        let data: Vec<u8> = (0..65536).map(|i| ((i / 29) & 0xff) as u8).collect();
        let (manifest, sha) = put_bytes_unit(&store, &"6".repeat(64), &"a".repeat(64), "libfallback.rlib", &data);
        set_mtime(&manifest, cold);
        set_mtime(&store.blob_path(&sha), cold);
        assert_eq!(store.gc(&GcOpts { older_than: None, max_bytes: None, all: false }).unwrap().blobs_compressed, 1);
        assert!(store.compressed_blob_path(&sha).is_file());

        // Stands in for a full disk or an unwritable `v2/tmp/`: promotion
        // cannot stage the decompressed blob, but the hit is still servable
        // straight from `<sha>.zst`.
        let tmp_dir = store.root.join("tmp");
        let tmp_mode = fs::metadata(&tmp_dir).unwrap().permissions().mode();
        fs::set_permissions(&tmp_dir, fs::Permissions::from_mode(0o555)).unwrap();
        let out = Output { rel: "libfallback.rlib".into(), sha: sha.clone(), size: data.len() as u64, exec: false };
        let dest = dir.join("wt/libfallback.rlib");
        let res = store
            .stage_output_with_policy(&out, dest.clone(), &mut Vec::new(), RestorePolicy::AllowSharedHardlink, None)
            .and_then(StagedOutput::publish_with_metadata);
        fs::set_permissions(&tmp_dir, fs::Permissions::from_mode(tmp_mode)).unwrap();

        let (_, method, _) = res.expect("a failed promotion must fall back to streaming from .zst");
        assert_eq!(method, Method::Copy);
        assert_eq!(fs::read(&dest).unwrap(), data);
        assert!(!store.blob_path(&sha).exists());
        assert!(store.compressed_blob_path(&sha).is_file(), "the .zst must stay when promotion fails");

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn verify_and_read_quarantine_corrupt_zst_and_reject_zip_bomb() {
        let dir = test_dir("cold-zstd-corrupt");
        let mut store = Store::open(&dir.join("store")).unwrap();
        let cold = SystemTime::now() - COLD_BLOB_AGE - Duration::from_secs(120);
        let data: Vec<u8> = (0..65536).map(|i| ((i / 7) & 0xff) as u8).collect();
        let (manifest, sha) = put_bytes_unit(&store, &"8".repeat(64), &"a".repeat(64), "libbad.rlib", &data);
        set_mtime(&manifest, cold);
        set_mtime(&store.blob_path(&sha), cold);

        assert_eq!(store.gc(&GcOpts { older_than: None, max_bytes: None, all: false }).unwrap().blobs_compressed, 1);
        let zst = store.compressed_blob_path(&sha);
        assert!(zst.is_file());

        // Case A: Corrupt the `.zst` frame -> `verify --dry-run` flags both blob & unit.
        let orig_zst = fs::read(&zst).unwrap();
        let mut tampered = orig_zst.clone();
        let mid = tampered.len() / 2;
        tampered[mid] ^= 0xff;
        fs::write(&zst, &tampered).unwrap();

        let dry = store.verify(true);
        assert_eq!(dry.blobs_bad, 1);
        assert_eq!(dry.units_bad, 1);
        assert!(zst.is_file(), "dry-run must not move files");

        // `FORGE_STORE_VERIFY=1` (`verify_reads = true`) quarantines corrupt `.zst` on read.
        store.verify_reads = true;
        let out = Output { rel: "libbad.rlib".into(), sha: sha.clone(), size: data.len() as u64, exec: false };
        let err = store
            .stage_output_with_policy(&out, dir.join("out/libbad.rlib"), &mut Vec::new(), RestorePolicy::NoHardlink, None)
            .err()
            .expect("corrupt .zst must fail restore");
        assert_eq!(err.kind(), io::ErrorKind::InvalidData);
        assert!(!zst.exists(), "verify_reads must quarantine corrupt .zst");

        // Case B: Zip bomb (2 MiB of zeros compressed to < 200 bytes) planted under a small expected output.
        let bomb_sha = hash::hex_of(b"tiny");
        let bomb_zst = store.compressed_blob_path(&bomb_sha);
        fs::create_dir_all(bomb_zst.parent().unwrap()).unwrap();
        let bomb = crate::s3::compress_zstd(&vec![0u8; 2 << 20]).unwrap();
        fs::write(&bomb_zst, &bomb).unwrap();
        let bomb_out = Output { rel: "tiny.rlib".into(), sha: bomb_sha.clone(), size: 4, exec: false };
        let err = store
            .stage_output_with_policy(&bomb_out, dir.join("out/tiny.rlib"), &mut Vec::new(), RestorePolicy::NoHardlink, None)
            .err()
            .expect("zip bomb must be rejected by size cap");
        assert_eq!(err.kind(), io::ErrorKind::InvalidData);
        assert!(!bomb_zst.exists(), "verify_reads must quarantine zip bomb .zst");

        // Case C: Unexpected `.zst` names (`double .zst`, wrong shard) are quarantined by `verify`.
        let bad_name = store.root.join("blobs/88").join(format!("{sha}.zst.zst"));
        fs::create_dir_all(bad_name.parent().unwrap()).unwrap();
        fs::write(&bad_name, &orig_zst).unwrap();
        let live = store.verify(false);
        assert!(!bad_name.exists(), "malformed .zst name must be quarantined");
        assert!(live.quarantined >= 1);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn auto_gc_counts_live_verdicts_before_stopping_compression() {
        let dir = test_dir("cold-zstd-verdicts");
        let store = Store::open(&dir.join("store")).unwrap();
        let cold = SystemTime::now() - COLD_BLOB_AGE - Duration::from_secs(120);
        let (manifest, sha) = put_bytes_unit(&store, &"1".repeat(64), &"2".repeat(64), "lib.rlib", &[7; 128 * 1024]);
        set_mtime(&manifest, cold);
        set_mtime(&store.blob_path(&sha), cold);
        let verdict = store.root.join("test-verdicts/ab").join(format!("ab{}.verdict", "0".repeat(62)));
        fs::create_dir_all(verdict.parent().unwrap()).unwrap();
        fs::write(&verdict, [1; 64 * 1024]).unwrap();

        // An expired verdict will already be gone at the size pass.
        let now = SystemTime::now();
        set_mtime(&verdict, now - 3 * COLD_BLOB_AGE);
        let opts = GcOpts { older_than: Some(2 * COLD_BLOB_AGE), max_bytes: Some(150 * 1024), all: false };
        let mut report = GcReport::default();
        store.compress_cold_blobs_unlocked(&opts, now, true, &mut report).unwrap();
        assert_eq!(report.blobs_compressed, 0);
        set_mtime(&verdict, now);

        // The raw blob fits by itself. With the verdict, it must be
        // compressed before the LRU pass to avoid dropping the older unit.
        assert_eq!(store.auto_gc(160 * 1024).unwrap(), AutoGc::Collected);
        assert!(store.compressed_blob_path(&sha).is_file());
        assert!(manifest.is_file() && verdict.is_file());
        assert!(store.status().bytes() <= auto_gc_target(160 * 1024));
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn gc_compresses_before_max_size_eviction_and_evicts_zst_when_over_budget() {
        let dir = test_dir("cold-zstd-budget");
        let store = Store::open(&dir.join("store")).unwrap();
        let now = SystemTime::now();

        // 4 cold units, each with a 128 KiB highly compressible blob (~512 KiB raw total, ~1 KiB each compressed).
        let mut shas = Vec::new();
        for i in 0..4u8 {
            let mut data = vec![i.wrapping_add(1); 128 * 1024];
            data[0] = i;
            let k1 = format!("{:064x}", i as u64 + 10);
            let k2 = "a".repeat(64);
            let (m, sha) = put_bytes_unit(&store, &k1, &k2, &format!("libu{i}.rlib"), &data);
            let age = COLD_BLOB_AGE + Duration::from_secs(60 * (10 - u64::from(i)));
            set_mtime(&m, now - age);
            set_mtime(&store.blob_path(&sha), now - age);
            shas.push(sha);
        }

        // 1. `auto_gc` with max = 380 KiB (target = 342 KiB): compressing just the
        //    2 oldest cold blobs drops total below 342 KiB without evicting ANY unit
        //    and leaves the 2 newer cold blobs raw!
        assert_eq!(store.auto_gc(380 * 1024).unwrap(), AutoGc::Collected);
        let st_after_auto = store.status();
        assert_eq!(st_after_auto.units, 4, "compression must avoid evicting live units");
        assert!(st_after_auto.bytes() <= auto_gc_target(380 * 1024));
        assert!(st_after_auto.compressed_blobs >= 2 && st_after_auto.compressed_blobs < 4);
        assert!(store.compressed_blob_path(&shas[0]).is_file(), "oldest cold blob compressed first");

        // 2. Manual `gc --max-size 32000` compresses the remaining cold blobs and keeps all 4 units!
        let r = store.gc(&GcOpts { older_than: None, max_bytes: Some(32_000), all: false }).unwrap();
        assert_eq!(r.units_removed, 0);
        assert_eq!(r.units_kept, 4);
        assert!(r.bytes_left <= 32_000);
        for sha in &shas {
            assert!(store.compressed_blob_path(sha).is_file());
        }

        // 3. Tight `max_bytes` below compressed total evicts compressed units + their `.zst` blobs.
        let r2 = store.gc(&GcOpts { older_than: None, max_bytes: Some(500), all: false }).unwrap();
        assert!(r2.units_removed >= 1);
        assert!(r2.blobs_removed >= 1);
        assert!(r2.bytes_left <= 500);
        assert!(store.verify(true).problems.is_empty());

        // 4. `gc --all` removes remaining `.zst` blobs cleanly.
        let r3 = store.gc(&GcOpts { older_than: None, max_bytes: None, all: true }).unwrap();
        assert_eq!(r3.units_kept, 0);
        assert_eq!(store.status().blobs, 0);
        assert_eq!(store.status().compressed_blobs, 0);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn blob_size_reads_zstd_frame_header_and_falls_back_when_unknown() {
        let dir = test_dir("cold-zstd-blob-size");
        let store = Store::open(&dir.join("store")).unwrap();
        let cold = SystemTime::now() - COLD_BLOB_AGE - Duration::from_secs(120);

        // 1. Cold blob compressed by `gc` embeds pledged content size in the zstd frame header.
        let data: Vec<u8> = (0..98_304).map(|i| ((i / 19) & 0xff) as u8).collect();
        let (manifest, sha) = put_bytes_unit(&store, &"9".repeat(64), &"a".repeat(64), "libsize.rlib", &data);
        set_mtime(&manifest, cold);
        set_mtime(&store.blob_path(&sha), cold);

        let r = store.gc(&GcOpts { older_than: None, max_bytes: None, all: false }).unwrap();
        assert_eq!(r.blobs_compressed, 1);
        let zst = store.compressed_blob_path(&sha);
        assert!(!store.blob_path(&sha).exists());
        assert!(zst.is_file());
        assert_eq!(store.blob_size(&sha), Some(data.len() as u64));

        // 2. Corrupting the tail well past the 18-byte frame header leaves the O(1) header
        //    size lookup intact, proving `blob_size()` does not decompress the payload.
        let orig_zst = fs::read(&zst).unwrap();
        assert!(orig_zst.len() > 32);
        let mut tail_corrupt = orig_zst.clone();
        let last = tail_corrupt.len() - 1;
        tail_corrupt[last] ^= 0xff;
        tail_corrupt[last - 1] ^= 0xff;
        fs::write(&zst, &tail_corrupt).unwrap();
        assert_eq!(store.blob_size(&sha), Some(data.len() as u64));
        assert_eq!(store.read_blob(&sha).unwrap_err().kind(), io::ErrorKind::InvalidData);
        fs::write(&zst, &orig_zst).unwrap();

        // 3. A `.zst` frame written without pledged content size falls back cleanly to
        //    streaming decompression and still returns the exact uncompressed length.
        let fallback_data: Vec<u8> = (0..16_384).map(|i| ((i / 5) & 0xff) as u8).collect();
        let fallback_sha = hash::hex_of(&fallback_data);
        let fallback_zst = store.compressed_blob_path(&fallback_sha);
        fs::create_dir_all(fallback_zst.parent().unwrap()).unwrap();
        let mut encoded = Vec::new();
        {
            let mut enc = zstd::stream::write::Encoder::new(&mut encoded, LOCAL_ZSTD_LEVEL).unwrap();
            enc.write_all(&fallback_data).unwrap();
            enc.finish().unwrap();
        }
        assert_eq!(zstd::zstd_safe::get_frame_content_size(&encoded[..encoded.len().min(18)]).unwrap(), None);
        fs::write(&fallback_zst, &encoded).unwrap();
        assert_eq!(store.blob_size(&fallback_sha), Some(fallback_data.len() as u64));

        // 4. Garbage header bytes return `None`.
        let bad_sha = hash::hex_of(b"corrupt-header");
        let bad_zst = store.compressed_blob_path(&bad_sha);
        fs::create_dir_all(bad_zst.parent().unwrap()).unwrap();
        fs::write(&bad_zst, b"not-a-zstd-frame-header-bytes").unwrap();
        assert_eq!(store.blob_size(&bad_sha), None);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn gc_compression_and_concurrent_restore_race_zero_not_found() {
        #[cfg(unix)]
        const NAME: &str = "store::tests::gc_compression_and_concurrent_restore_race_zero_not_found";
        let run_stress = |tag: &str| {
            let dir = test_dir(tag);
            let root = dir.join("store");
            let store = Store::open(&root).unwrap();
            let cold = SystemTime::now() - COLD_BLOB_AGE - Duration::from_secs(120);

            let mut items = Vec::new();
            for idx in 0..4u8 {
                let data: Vec<u8> = (0..65_536)
                    .map(|i| (((i / 17) + usize::from(idx) * 3) & 0xff) as u8)
                    .collect();
                let k1 = format!("{:064x}", 0x200 + u64::from(idx));
                let k2 = "1".repeat(64);
                let name = format!("librace{idx}.rlib");
                let (manifest, sha) = put_bytes_unit(&store, &k1, &k2, &name, &data);
                set_mtime(&manifest, cold);
                set_mtime(&store.blob_path(&sha), cold);
                let out = Output {
                    rel: name,
                    sha: sha.clone(),
                    size: data.len() as u64,
                    exec: false,
                };
                items.push((manifest, sha, out, data));
            }

            let stop = std::sync::Arc::new(AtomicBool::new(false));
            let compressions = std::sync::Arc::new(AtomicU64::new(0));
            let gc_handle = {
                let root = root.clone();
                let targets: Vec<(PathBuf, PathBuf)> = items
                    .iter()
                    .map(|(m, sha, _, _)| (m.clone(), store.blob_path(sha)))
                    .collect();
                let stop = stop.clone();
                let compressions = compressions.clone();
                std::thread::spawn(move || {
                    let store = Store::new(&root);
                    let opts = GcOpts { older_than: None, max_bytes: None, all: false };
                    let age_manifest = |p: &Path| {
                        #[cfg(unix)]
                        let opened = fs::File::open(p);
                        #[cfg(not(unix))]
                        let opened = fs::File::options().write(true).open(p);
                        if let Ok(f) = opened {
                            let _ = f.set_modified(cold);
                        }
                    };
                    let age_raw = |p: &Path| {
                        // Only backdate an unshared raw blob (`nlink == 1`) under its
                        // per-blob lock so we simulate 24h passing without mutating
                        // `mtime` on an actively hardlinked inode mid-verification.
                        #[cfg(unix)]
                        if let Ok(f) = fs::File::open(p)
                            && f.try_lock().is_ok()
                            && f.metadata().is_ok_and(|md| md.nlink() == 1)
                        {
                            let _ = f.set_modified(cold);
                            let _ = f.unlock();
                        }
                        #[cfg(not(unix))]
                        if let Ok(f) = fs::File::options().write(true).open(p) {
                            let _ = f.set_modified(cold);
                        }
                    };
                    while !stop.load(Ordering::Acquire) {
                        for (manifest, raw) in &targets {
                            age_manifest(manifest);
                            age_raw(raw);
                        }
                        let r = store.gc(&opts).unwrap();
                        if r.blobs_compressed > 0 {
                            compressions.fetch_add(r.blobs_compressed, Ordering::Relaxed);
                        }
                        std::thread::yield_now();
                    }
                })
            };

            // Restores run until GC has compressed blobs under them, not for a
            // fixed count, which a starved GC thread can outlast.
            const MIN_RACE_COMPRESSIONS: u64 = 4;
            let iters = 300usize;
            let deadline = Instant::now() + Duration::from_secs(60);
            let racing = move |i: usize, compressions: &AtomicU64| {
                let n = compressions.load(Ordering::Relaxed);
                assert!(Instant::now() < deadline, "GC compressed {n} blobs in 60s of racing restores");
                i < iters || n < MIN_RACE_COMPRESSIONS
            };
            // A hardlink restore of an unshared blob refreshes its mtime and
            // links it, so GC rightly skips that blob if the restore lands
            // between GC's scan and its commit. On a fast filesystem reader1
            // touches every blob within one GC pass, so restore the last blob
            // by copy only: GC then always has a blob it can compress.
            let copy_only = items.len() - 1;
            let reader1 = {
                let root = root.clone();
                let dir = dir.clone();
                let compressions = compressions.clone();
                let items: Vec<(Output, Vec<u8>, RestorePolicy)> = items
                    .iter()
                    .enumerate()
                    .map(|(idx, (_, _, out, data))| {
                        let policy = if idx == copy_only {
                            RestorePolicy::NoHardlink
                        } else {
                            RestorePolicy::AllowSharedHardlink
                        };
                        (out.clone(), data.clone(), policy)
                    })
                    .collect();
                std::thread::spawn(move || {
                    let store = Store::new(&root);
                    let mut scratch = Vec::new();
                    for i in (0..).take_while(|&i| racing(i, &compressions)) {
                        let (out, data, policy) = &items[i % items.len()];
                        let dest = dir.join(format!("r1-{i}/{}", out.rel));
                        let staged = store
                            .stage_output_with_policy(
                                out,
                                dest.clone(),
                                &mut scratch,
                                *policy,
                                None,
                            )
                            .unwrap_or_else(|e| panic!("reader1 iter {i} failed: {e} (kind={:?})", e.kind()));
                        staged.publish_with_metadata().unwrap();
                        assert_eq!(fs::read(&dest).unwrap(), *data);
                        // Unshare immediately so GC can compress the blob again on subsequent rounds.
                        let _ = fs::remove_file(&dest);
                    }
                })
            };
            let reader2 = {
                let root = root.clone();
                let dir = dir.clone();
                let compressions = compressions.clone();
                let items: Vec<(String, Output, Vec<u8>)> = items
                    .iter()
                    .map(|(_, sha, out, data)| (sha.clone(), out.clone(), data.clone()))
                    .collect();
                std::thread::spawn(move || {
                    let store = Store::new(&root);
                    let mut scratch = Vec::new();
                    for i in (0..).take_while(|&i| racing(i, &compressions)) {
                        let (sha, out, data) = &items[i % items.len()];
                        let dest = dir.join(format!("r2-{i}/{}", out.rel));
                        let staged = store
                            .stage_output_with_policy(
                                out,
                                dest.clone(),
                                &mut scratch,
                                RestorePolicy::NoHardlink,
                                None,
                            )
                            .unwrap_or_else(|e| panic!("reader2 iter {i} failed: {e} (kind={:?})", e.kind()));
                        staged.publish_with_metadata().unwrap();
                        assert_eq!(fs::read(&dest).unwrap(), *data);
                        let _ = fs::remove_file(&dest);

                        let read_back = store
                            .read_blob(sha)
                            .unwrap_or_else(|e| panic!("read_blob iter {i} failed: {e} (kind={:?})", e.kind()));
                        assert_eq!(read_back, *data);
                        assert_eq!(store.blob_size(sha), Some(data.len() as u64));
                    }
                })
            };

            reader1.join().unwrap();
            reader2.join().unwrap();
            stop.store(true, Ordering::Release);
            gc_handle.join().unwrap();

            for (manifest, _, _, _) in &items {
                assert!(manifest.is_file(), "valid unit manifest must remain intact");
            }
            assert!(
                compressions.load(Ordering::Relaxed) >= MIN_RACE_COMPRESSIONS,
                "expected GC to compress cold blobs during race stress"
            );
            let audit = store.verify(true);
            assert!(audit.problems.is_empty(), "{:?}", audit.problems);
            let _ = fs::remove_dir_all(&dir);
        };

        // Run under the current process's link mode (default `auto`, or `hardlink` when re-exec'd).
        run_stress("cold-zstd-race");

        #[cfg(unix)]
        if std::env::var("FORGE_STORE_LINK_MODE").ok().as_deref() != Some("hardlink") {
            let out = std::process::Command::new(std::env::current_exe().unwrap())
                .args([NAME, "--exact", "--test-threads=1"])
                .env("FORGE_STORE_LINK_MODE", "hardlink")
                .env_remove("FORGE_STORE_NO_CLONE")
                .output()
                .unwrap();
            let stdout = String::from_utf8_lossy(&out.stdout);
            assert!(
                out.status.success() && stdout.contains("1 passed"),
                "{stdout}{}",
                String::from_utf8_lossy(&out.stderr)
            );
        }
    }

    #[test]
    fn gc_compression_does_not_hold_exclusive_lock_during_zstd_work() {
        let dir = test_dir("cold-zstd-lockfree");
        let root = dir.join("store");
        let store = Store::open(&root).unwrap();
        let cold = SystemTime::now() - COLD_BLOB_AGE - Duration::from_secs(120);

        // 10 cold compressible 4 MiB blobs (40 MiB total) with structured,
        // non-trivial patterns so zstd compression takes noticeable CPU time
        // while still saving > 50%.
        let blob_len = 4 * 1024 * 1024usize;
        for idx in 0..10u8 {
            let mut data = Vec::with_capacity(blob_len);
            let mut s: u64 = 0x9e37_79b9_7f4a_7c15 ^ u64::from(idx).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            // Build a 16 KiB pseudo-random block repeated with small per-block perturbations
            // so zstd does non-trivial match finding while still achieving > 50% compression.
            let mut base = Vec::with_capacity(16 * 1024);
            while base.len() < 16 * 1024 {
                s = s.wrapping_add(0x9e37_79b9_7f4a_7c15);
                let mixed = (s ^ (s >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
                base.extend_from_slice(&mixed.to_le_bytes());
            }
            for chunk_idx in 0..(blob_len / base.len()) {
                let start = data.len();
                data.extend_from_slice(&base);
                // Slightly perturb a few bytes per 16 KiB chunk so it isn't trivial RLE.
                data[start] ^= (chunk_idx & 0xff) as u8;
                data[start + 123] ^= ((chunk_idx >> 4) & 0xff) as u8;
                data[start + 4096] ^= idx;
            }
            let k1 = format!("{:064x}", 0x100 + u64::from(idx));
            let k2 = "c".repeat(64);
            let (m, sha) = put_bytes_unit(&store, &k1, &k2, &format!("libbig{idx}.rlib"), &data);
            set_mtime(&m, cold);
            set_mtime(&store.blob_path(&sha), cold);
        }

        let started = std::sync::Arc::new(AtomicBool::new(false));
        let done = std::sync::Arc::new(AtomicBool::new(false));
        let gc_handle = {
            let root = root.clone();
            let started = started.clone();
            let done = done.clone();
            std::thread::spawn(move || {
                let store = Store::new(&root);
                started.store(true, Ordering::Release);
                let r = store.gc(&GcOpts { older_than: None, max_bytes: None, all: false }).unwrap();
                done.store(true, Ordering::Release);
                r
            })
        };

        while !started.load(Ordering::Acquire) {
            std::thread::yield_now();
        }
        // A temporary file while this lock is held: the collection is
        // compressing a blob, and does not have the exclusive lock.
        let tmp = root.join("v2/tmp");
        let mut during_compression = 0u64;
        while !done.load(Ordering::Acquire) {
            if let Some(lock) = store.write_lock().unwrap() {
                if fs::read_dir(&tmp).is_ok_and(|mut entries| entries.next().is_some()) {
                    during_compression += 1;
                }
                drop(lock);
            }
            std::thread::sleep(Duration::from_millis(1));
        }
        let report = gc_handle.join().unwrap();

        assert!(
            report.blobs_compressed >= 1,
            "expected multi-MB cold blobs to compress, got {:?}",
            report
        );
        // Once is enough: on a busy machine this thread gets few turns while
        // the collection runs.
        assert!(during_compression >= 1, "expected write_lock() to succeed during multi-MB zstd compression");
        assert!(
            fs::read_dir(root.join("v2/tmp")).unwrap().next().is_none(),
            "no stray temp files may remain in v2/tmp"
        );
        let audit = store.verify(true);
        assert!(audit.problems.is_empty(), "{:?}", audit.problems);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_denied_rename_is_tried_again_only_while_it_may_pass() {
        let tries = |denied: usize, kind: io::ErrorKind, retry: bool| {
            let mut tries = 0;
            let done = retry_denied(
                || retry,
                || {
                    tries += 1;
                    if tries > denied { Ok(()) } else { Err(kind.into()) }
                },
            );
            (tries, done.map_err(|e| e.kind()))
        };
        let denied = io::ErrorKind::PermissionDenied;
        assert_eq!(tries(0, denied, true), (1, Ok(())));
        assert_eq!(tries(3, denied, true), (4, Ok(())));
        assert_eq!(tries(9, denied, true), (4, Err(denied)));
        assert_eq!(tries(9, denied, false), (1, Err(denied)));
        assert_eq!(tries(9, io::ErrorKind::AlreadyExists, true), (1, Err(io::ErrorKind::AlreadyExists)));
    }

    #[test]
    fn raw_or_compressed_fallback_handles_win_delete_pending_and_preserves_permission_denied() {
        let not_found = || io::Error::new(io::ErrorKind::NotFound, "missing");
        let perm_denied = || io::Error::new(io::ErrorKind::PermissionDenied, "access denied");
        let invalid_data = || io::Error::new(io::ErrorKind::InvalidData, "corrupt");

        assert!(is_missing_or_delete_pending(&not_found(), false));
        assert!(is_missing_or_delete_pending(&not_found(), true));
        assert!(!is_missing_or_delete_pending(&perm_denied(), false));
        assert!(is_missing_or_delete_pending(&perm_denied(), true));
        assert!(!is_missing_or_delete_pending(&invalid_data(), false));
        assert!(!is_missing_or_delete_pending(&invalid_data(), true));
        assert_eq!(is_missing_or_win_delete_pending(&perm_denied()), cfg!(windows));

        // Windows mode: raw `PermissionDenied` (NTFS delete-pending) falls through to `.zst`
        // immediately on attempt 0 without retrying.
        let (mut raw_calls, mut zst_calls) = (0usize, 0usize);
        let res = retry_raw_or_compressed(
            || {
                raw_calls += 1;
                Err(perm_denied())
            },
            || {
                zst_calls += 1;
                Ok("from-zst")
            },
            true,
        );
        assert_eq!(res.unwrap(), "from-zst");
        assert_eq!((raw_calls, zst_calls), (1, 1));

        // Windows mode: raw `NotFound` then `.zst` `PermissionDenied` (delete-pending during
        // promotion) retries and succeeds when raw becomes readable.
        let (mut raw_calls, mut zst_calls) = (0usize, 0usize);
        let res = retry_raw_or_compressed(
            || {
                raw_calls += 1;
                if raw_calls == 1 { Err(not_found()) } else { Ok("from-raw") }
            },
            || {
                zst_calls += 1;
                Err(perm_denied())
            },
            true,
        );
        assert_eq!(res.unwrap(), "from-raw");
        assert_eq!((raw_calls, zst_calls), (2, 1));

        // Windows mode soundness: genuine `PermissionDenied` on raw with missing `.zst`
        // MUST preserve `PermissionDenied` (never overwritten by `NotFound`).
        let (mut raw_calls, mut zst_calls) = (0usize, 0usize);
        let err = retry_raw_or_compressed::<()>(
            || {
                raw_calls += 1;
                Err(perm_denied())
            },
            || {
                zst_calls += 1;
                Err(not_found())
            },
            true,
        )
        .unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::PermissionDenied);
        assert_eq!((raw_calls, zst_calls), (BLOB_TRANSITION_ATTEMPTS, BLOB_TRANSITION_ATTEMPTS));

        // Windows mode soundness: missing raw with genuine `PermissionDenied` on `.zst`
        // MUST preserve `PermissionDenied`.
        let err = retry_raw_or_compressed::<()>(|| Err(not_found()), || Err(perm_denied()), true).unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::PermissionDenied);

        // Windows mode soundness: non-retryable corruption on `.zst` fails immediately.
        let (mut raw_calls, mut zst_calls) = (0usize, 0usize);
        let err = retry_raw_or_compressed::<()>(
            || {
                raw_calls += 1;
                Err(perm_denied())
            },
            || {
                zst_calls += 1;
                Err(invalid_data())
            },
            true,
        )
        .unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::InvalidData);
        assert_eq!((raw_calls, zst_calls), (1, 1));

        // Windows mode: transient delete-pending on raw that completes deletion into `NotFound`
        // on subsequent retries surfaces `NotFound`.
        let mut raw_calls = 0usize;
        let err = retry_raw_or_compressed::<()>(
            || {
                raw_calls += 1;
                if raw_calls == 1 { Err(perm_denied()) } else { Err(not_found()) }
            },
            || Err(not_found()),
            true,
        )
        .unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::NotFound);

        // Unix mode: genuine `PermissionDenied` on raw fails immediately without falling
        // through to `.zst` or retrying.
        let (mut raw_calls, mut zst_calls) = (0usize, 0usize);
        let err = retry_raw_or_compressed(
            || {
                raw_calls += 1;
                Err(perm_denied())
            },
            || {
                zst_calls += 1;
                Ok("should-not-fallback-on-unix")
            },
            false,
        )
        .unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::PermissionDenied);
        assert_eq!((raw_calls, zst_calls), (1, 0));

        // Unix mode: `NotFound` on raw and `PermissionDenied` on `.zst` fails immediately.
        let (mut raw_calls, mut zst_calls) = (0usize, 0usize);
        let err = retry_raw_or_compressed::<()>(
            || {
                raw_calls += 1;
                Err(not_found())
            },
            || {
                zst_calls += 1;
                Err(perm_denied())
            },
            false,
        )
        .unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::PermissionDenied);
        assert_eq!((raw_calls, zst_calls), (1, 1));

        // Unix end-to-end check: unreadable raw blob surfaces `PermissionDenied` immediately.
        #[cfg(unix)]
        if !running_as_root() {
            let dir = test_dir("blob-perm-denied-unix");
            let store = Store::open(&dir.join("store")).unwrap();
            let sha = store.ingest_bytes(b"permission-check-payload").unwrap();
            let raw = store.blob_path(&sha);
            fs::set_permissions(&raw, fs::Permissions::from_mode(0o000)).unwrap();
            let err = store.read_blob(&sha).unwrap_err();
            fs::set_permissions(&raw, fs::Permissions::from_mode(0o600)).unwrap();
            assert_eq!(err.kind(), io::ErrorKind::PermissionDenied);
            let _ = fs::remove_dir_all(&dir);
        }
    }

    /// Helper to encode raw bytes into a valid zstd frame for malformed-pack tests.
    fn zstd_compress_raw(raw: &[u8]) -> Vec<u8> {
        let mut enc = zstd::stream::write::Encoder::new(Vec::new(), INCR_ZSTD_LEVEL).unwrap();
        enc.write_all(raw).unwrap();
        enc.finish().unwrap()
    }

    #[test]
    fn fincr002_pack_round_trip_corruption_caps_and_v1_compat() {
        let dir = test_dir("fincr002-pack");
        let store = Store::open(&dir.join("store")).unwrap();
        let src = dir.join("src");
        fs::create_dir_all(src.join("nested")).unwrap();
        let dep_data = b"dep-graph-content-repeated-".repeat(256);
        let obj_data = b"object-code-payload-".repeat(512);
        let sub_data = b"nested-file-data";
        let f_dep = src.join("dep-graph.bin");
        let f_obj = src.join("cgu0.o");
        let f_sub = src.join("nested/work-products.bin");
        fs::write(&f_dep, &dep_data).unwrap();
        fs::write(&f_obj, &obj_data).unwrap();
        fs::write(&f_sub, sub_data).unwrap();

        let files = vec![
            ("nested/work-products.bin".to_string(), f_sub.clone(), sub_data.len() as u64),
            ("dep-graph.bin".to_string(), f_dep.clone(), dep_data.len() as u64),
            ("cgu0.o".to_string(), f_obj.clone(), obj_data.len() as u64),
        ];

        // 1. Deterministic solid-zstd staging outside all locks + publish under shared incr.lock.
        let k1 = "1".repeat(64);
        let k2 = "2".repeat(64);
        put(&store, &dir, &k1, &k2, "demo", b"compiled-rlib-bytes");
        let staged = store
            .stage_incremental_pack(
                &k1,
                "demo-1abc",
                "s-1000-2000-abcdef",
                &files,
                max_incremental_pack_bytes(DEFAULT_INCR_MAX_BYTES),
                0,
                |_| false,
            )
            .unwrap()
            .unwrap();
        assert_eq!(staged.pack.file_count, 3);
        let expected_raw = (dep_data.len() + obj_data.len() + sub_data.len()) as u64;
        assert_eq!(staged.pack.raw_bytes, expected_raw);
        assert!(
            staged.pack.compressed_bytes < expected_raw,
            "solid zstd must compress repetitive session data ({} vs {})",
            staged.pack.compressed_bytes,
            expected_raw
        );
        let pack_sha = staged.pack.sha.clone();
        let pack_meta = staged.pack.clone();

        // Identical files in different input order hash to the exact same pack_sha.
        let reversed: Vec<_> = files.iter().rev().cloned().collect();
        let staged_dup = store
            .stage_incremental_pack(
                &k1,
                "demo-1abc",
                "s-1000-2000-abcdef",
                &reversed,
                max_incremental_pack_bytes(DEFAULT_INCR_MAX_BYTES),
                0,
                |_| false,
            )
            .unwrap()
            .unwrap();
        assert_eq!(staged_dup.pack.sha, pack_sha);
        drop(staged_dup);

        // Publish under shared incr.lock.
        assert!(store.write_incremental_pack(&k1, &k2, staged).unwrap());
        assert!(store.incr_pack_path(&pack_sha).is_file());
        // Verify record format is `forge-incr\t2`.
        let rec_text = fs::read_to_string(store.incr_path(&k1, &k2)).unwrap();
        assert!(rec_text.starts_with("forge-incr\t2\n"), "{rec_text}");
        assert!(rec_text.contains(&format!("pack\t{pack_sha}\t")), "{rec_text}");

        // O(1) peek accepts both V2 and V1.
        assert_eq!(store.peek_incremental_crate_dir(&k1, &k2).as_deref(), Some("demo-1abc"));
        let session = store.read_incremental(&k1, &k2).unwrap();
        assert_eq!(session.payload, IncrementalPayload::V2(pack_meta.clone()));
        assert!(session.clone().into_blob_ids().is_empty());

        // Restore into a fresh incremental directory and verify files, mode 0644, nlink == 1, .lock.
        let incr_dir = dir.join("wt2/incremental");
        assert!(store.restore_incremental_session(&session, &incr_dir).unwrap());
        let restored = incr_dir.join("demo-1abc/s-1000-2000-abcdef");
        assert_eq!(fs::read(restored.join("dep-graph.bin")).unwrap(), dep_data);
        assert_eq!(fs::read(restored.join("cgu0.o")).unwrap(), obj_data);
        assert_eq!(fs::read(restored.join("nested/work-products.bin")).unwrap(), sub_data);
        assert!(incr_dir.join("demo-1abc/s-1000-2000.lock").is_file());
        #[cfg(unix)]
        {
            let md = fs::symlink_metadata(restored.join("cgu0.o")).unwrap();
            assert_eq!(md.permissions().mode() & 0o777, 0o644);
            assert_eq!(md.nlink(), 1);
        }

        // Verify passes cleanly on V2 pack.
        let v = store.verify(true);
        assert_eq!((v.units_ok, v.units_bad, v.problems.len()), (1, 0, 0), "{v:?}");

        // Status tracks incr_sessions and incr_bytes accurately.
        let st = store.status();
        assert_eq!(st.incr_sessions, 1);
        assert_eq!(st.incr_bytes, pack_meta.compressed_bytes);

        // 2. Non-blocking write_incremental_pack skips silently when exclusive incr.lock is held.
        let excl = store.incr_lock(true, true).unwrap().unwrap();
        let staged_blocked = store
            .stage_incremental_pack(&k1, "demo-1abc", "s-1000-2000-abcdef", &files, 16 << 20, 0, |_| false)
            .unwrap()
            .unwrap();
        let StagedData::Solid(tmp) = &staged_blocked.data else {
            panic!()
        };
        let blocked_tmp = tmp.path.clone();
        assert!(!store.write_incremental_pack(&k1, &k2, staged_blocked).unwrap());
        assert!(!blocked_tmp.exists(), "skipped pack temp file must be cleaned up on drop");
        // While exclusive incr.lock is held, collect reports incr.lock (not gc.lock) as busy.
        let noop_opts = GcOpts { older_than: None, max_bytes: None, all: false };
        let busy_err = store
            .gc_with_lock_timeout_and_incr(&noop_opts, None, Duration::ZERO)
            .unwrap_err();
        assert_eq!(busy_err.kind(), io::ErrorKind::WouldBlock);
        assert_eq!(busy_err.to_string(), "incr.lock is busy");
        let timeout_err = store
            .gc_with_lock_timeout_and_incr(&noop_opts, None, Duration::from_millis(10))
            .unwrap_err();
        assert_eq!(timeout_err.kind(), io::ErrorKind::TimedOut);
        assert!(timeout_err.to_string().contains("incr.lock"), "{timeout_err}");
        drop(excl);

        // 3. Per-pack cap rejection cleans up temp file and says so.
        let refusal = store
            .stage_incremental_pack(&k1, "demo-1abc", "s-1000-2000-abcdef", &files, 1, 0, |_| {
                false
            })
            .unwrap()
            .err();
        assert_eq!(refusal, Some(PackRefusal::TooLarge));

        // 4. Leak detection across 256 KiB chunk boundaries rejects staging,
        //    including needles longer than 4096 bytes (e.g. long Windows/UTF-16 paths).
        let big_file = src.join("big.bin");
        let mut big_bytes = vec![b'x'; 260 * 1024];
        let marker = b"/leaked/checkout/path";
        big_bytes[256 * 1024 - 7..256 * 1024 - 7 + marker.len()].copy_from_slice(marker);
        fs::write(&big_file, &big_bytes).unwrap();
        assert_eq!(
            store
                .stage_incremental_pack(
                    &k1,
                    "demo-1abc",
                    "s-1000-2000-abcdef",
                    &[("big.bin".into(), big_file.clone(), big_bytes.len() as u64)],
                    16 << 20,
                    marker.len(),
                    |chunk| chunk.windows(marker.len()).any(|w| w == marker),
                )
                .unwrap()
                .err(),
            Some(PackRefusal::Leak)
        );
        let mut long_marker = vec![b'A'; 5000];
        long_marker[0] = b'<';
        long_marker[4999] = b'>';
        let mut long_bytes = vec![b'x'; 264 * 1024];
        let start = 256 * 1024 - 4500;
        long_bytes[start..start + long_marker.len()].copy_from_slice(&long_marker);
        fs::write(&big_file, &long_bytes).unwrap();
        assert_eq!(
            store
                .stage_incremental_pack(
                    &k1,
                    "demo-1abc",
                    "s-1000-2000-abcdef",
                    &[("big.bin".into(), big_file, long_bytes.len() as u64)],
                    16 << 20,
                    long_marker.len(),
                    |chunk| chunk.windows(long_marker.len()).any(|w| w == long_marker.as_slice()),
                )
                .unwrap()
                .err(),
            Some(PackRefusal::Leak)
        );

        // 5. BLAKE3 mismatch, corrupt zstd, bad magic, file-count cap, size cap,
        //    invalid subpath, duplicate/unsorted names, and trailing bytes are all rejected
        //    and leave zero staging dirs behind.
        let test_bad_pack = |label: &str, zst_bytes: &[u8], claimed_sha: &str, raw_len: u64, count: u32| {
            let p = store.incr_pack_path(claimed_sha);
            fs::create_dir_all(p.parent().unwrap()).unwrap();
            fs::write(&p, zst_bytes).unwrap();
            let bad_sess = IncrementalSession {
                crate_dir: format!("bad-{label}"),
                session_dir: "s-1000-2000-abcdef".into(),
                payload: IncrementalPayload::V2(IncrementalPack {
                    sha: claimed_sha.into(),
                    compressed_bytes: zst_bytes.len() as u64,
                    raw_bytes: raw_len,
                    file_count: count,
                }),
            };
            let target = dir.join(format!("bad-out-{label}"));
            let res = store.restore_incremental_session(&bad_sess, &target);
            assert!(res.is_err(), "{label}: expected error, got {res:?}");
            let crate_dir_path = target.join(format!("bad-{label}"));
            assert!(!has_finalized_incremental_session(&crate_dir_path), "{label}: must not publish session");
            let leftover_tmps = fs::read_dir(&crate_dir_path)
                .into_iter()
                .flatten()
                .flatten()
                .filter(|e| e.file_name().to_string_lossy().starts_with(".forge-incr-tmp-"))
                .count();
            assert_eq!(leftover_tmps, 0, "{label}: temp staging dir leaked");
            let _ = fs::remove_file(&p);
        };

        // 5a. BLAKE3 mismatch on valid pack bytes.
        let valid_zst = fs::read(store.incr_pack_path(&pack_sha)).unwrap();
        test_bad_pack("sha-mismatch", &valid_zst, &"f".repeat(64), expected_raw, 3);

        // 5b. Corrupt zstd framing.
        test_bad_pack("corrupt-zstd", b"not-a-valid-zstd-frame", &"e".repeat(64), 10, 1);

        // 5c. Bad magic.
        let mut raw = Vec::new();
        raw.extend_from_slice(b"BADMAGIC");
        raw.extend_from_slice(&1u32.to_le_bytes());
        let bad_magic_sha = hash::hex_of(&raw);
        test_bad_pack("bad-magic", &zstd_compress_raw(&raw), &bad_magic_sha, 0, 1);

        // 5d. Invalid subpath (`../escape`, `.lock`, `-working`).
        for (tag, bad_name) in [("traversal", "../escape.bin"), ("lock", "foo.lock"), ("working", "s-1-working/a")] {
            let mut raw = Vec::new();
            raw.extend_from_slice(&INCR_PACK_MAGIC);
            raw.extend_from_slice(&1u32.to_le_bytes());
            raw.extend_from_slice(&(bad_name.len() as u16).to_le_bytes());
            raw.extend_from_slice(bad_name.as_bytes());
            raw.extend_from_slice(&1u64.to_le_bytes());
            raw.push(b'a');
            let sha = hash::hex_of(&raw);
            test_bad_pack(tag, &zstd_compress_raw(&raw), &sha, 1, 1);
        }

        // 5e. Duplicate / unsorted filenames.
        let mut dup_raw = Vec::new();
        dup_raw.extend_from_slice(&INCR_PACK_MAGIC);
        dup_raw.extend_from_slice(&2u32.to_le_bytes());
        for name in ["a.bin", "a.bin"] {
            dup_raw.extend_from_slice(&(name.len() as u16).to_le_bytes());
            dup_raw.extend_from_slice(name.as_bytes());
            dup_raw.extend_from_slice(&1u64.to_le_bytes());
            dup_raw.push(b'x');
        }
        let dup_sha = hash::hex_of(&dup_raw);
        test_bad_pack("dup-name", &zstd_compress_raw(&dup_raw), &dup_sha, 2, 2);

        // 5f. Trailing bytes after declared entries.
        let mut trail_raw = Vec::new();
        trail_raw.extend_from_slice(&INCR_PACK_MAGIC);
        trail_raw.extend_from_slice(&1u32.to_le_bytes());
        trail_raw.extend_from_slice(&(5u16).to_le_bytes());
        trail_raw.extend_from_slice(b"a.bin");
        trail_raw.extend_from_slice(&1u64.to_le_bytes());
        trail_raw.push(b'x');
        trail_raw.push(b'!'); // extra trailing byte
        let trail_sha = hash::hex_of(&trail_raw);
        test_bad_pack("trailing", &zstd_compress_raw(&trail_raw), &trail_sha, 1, 1);

        // 5g. File-count cap & raw-size cap in stream + record parser.
        let mut huge_count_raw = Vec::new();
        huge_count_raw.extend_from_slice(&INCR_PACK_MAGIC);
        huge_count_raw.extend_from_slice(&(MAX_INCR_FILES + 1).to_le_bytes());
        let huge_count_sha = hash::hex_of(&huge_count_raw);
        let huge_zst = zstd_compress_raw(&huge_count_raw);
        let huge_path = dir.join("huge-count.zst");
        fs::write(&huge_path, &huge_zst).unwrap();
        assert!(verify_incremental_pack(&huge_path, &huge_count_sha, None, None, None).is_err());

        let mut bomb_raw = Vec::new();
        bomb_raw.extend_from_slice(&INCR_PACK_MAGIC);
        bomb_raw.extend_from_slice(&1u32.to_le_bytes());
        bomb_raw.extend_from_slice(&(5u16).to_le_bytes());
        bomb_raw.extend_from_slice(b"a.bin");
        bomb_raw.extend_from_slice(&(MAX_INCREMENTAL_SESSION_BYTES + 1).to_le_bytes());
        let bomb_sha = hash::hex_of(&bomb_raw);
        let bomb_zst = zstd_compress_raw(&bomb_raw);
        let bomb_path = dir.join("bomb.zst");
        fs::write(&bomb_path, &bomb_zst).unwrap();
        assert!(verify_incremental_pack(&bomb_path, &bomb_sha, None, None, None).is_err());

        // 5h. Parser rejects over-cap V2 records.
        assert!(IncrementalSession::parse(&format!(
            "forge-incr\t2\ncrate-dir\tx\nsession-dir\ts-1-2-abc\npack\t{pack_sha}\t10\t{}\t1\nend\n",
            MAX_INCREMENTAL_SESSION_BYTES + 1
        )).is_none());
        assert!(IncrementalSession::parse(&format!(
            "forge-incr\t2\ncrate-dir\tx\nsession-dir\ts-1-2-abc\npack\t{pack_sha}\t10\t10\t{}\nend\n",
            MAX_INCR_FILES + 1
        )).is_none());
        assert!(IncrementalSession::parse(&format!(
            "forge-incr\t2\ncrate-dir\tx\nsession-dir\ts-1-2-abc\npack\t{pack_sha}\t0\t10\t1\nend\n"
        )).is_none());

        // 6. Legacy V1 backward compatibility alongside V2.
        let v1_k1 = "3".repeat(64);
        put(&store, &dir, &v1_k1, &k2, "legacy", b"legacy-rlib");
        let v1_blob = store.ingest_bytes(b"v1-dep-graph").unwrap();
        let v1_sess = IncrementalSession {
            crate_dir: "legacy-1abc".into(),
            session_dir: "s-1000-2000-abcdef".into(),
            payload: IncrementalPayload::V1(vec![IncrementalFile {
                name: "dep-graph.bin".into(),
                sha: v1_blob,
                size: 12,
            }]),
        };
        store.write_incremental(&v1_k1, &k2, &v1_sess).unwrap();
        assert_eq!(store.peek_incremental_crate_dir(&v1_k1, &k2).as_deref(), Some("legacy-1abc"));
        assert_eq!(store.read_incremental(&v1_k1, &k2), Some(v1_sess.clone()));
        let v1_out = dir.join("wt-v1/incremental");
        assert!(store.restore_incremental_session(&v1_sess, &v1_out).unwrap());
        assert_eq!(fs::read(v1_out.join("legacy-1abc/s-1000-2000-abcdef/dep-graph.bin")).unwrap(), b"v1-dep-graph");

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn gc_incremental_lru_85_percent_watermark_and_units_untouched() {
        let dir = test_dir("gc-incr-lru");
        let store = Store::open(&dir.join("store")).unwrap();
        let k2 = "9".repeat(64);

        // Generate 4 incompressible-ish sessions (~16 KiB each compressed) so sizes are predictable.
        let make_unit_with_pack = |idx: u8| -> (String, String, u64) {
            let k1 = format!("{:02x}", idx + 0x10).repeat(32);
            put(&store, &dir, &k1, &k2, &format!("crate{idx}"), &vec![idx + 1; 4096]);
            let mut payload = Vec::with_capacity(20_000);
            let mut state: u64 = 0x9e37_79b9_7f4a_7c15u64.wrapping_mul((idx as u64) + 1);
            for _ in 0..(20_000 / 8) {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                payload.extend_from_slice(&state.to_le_bytes());
            }
            let f = dir.join(format!("sess-{idx}.bin"));
            fs::write(&f, &payload).unwrap();
            let staged = store
                .stage_incremental_pack(
                    &k1,
                    &format!("crate{idx}-1abc"),
                    "s-1000-2000-abcdef",
                    &[("dep-graph.bin".into(), f, payload.len() as u64)],
                    16 << 20,
                    0,
                    |_| false,
                )
                .unwrap()
                .unwrap();
            let pack_sha = staged.pack.sha.clone();
            let pack_len = staged.pack.compressed_bytes;
            assert!(store.write_incremental_pack(&k1, &k2, staged).unwrap());
            (k1, pack_sha, pack_len)
        };

        let entries: Vec<_> = (0..4).map(make_unit_with_pack).collect();
        let now = SystemTime::now();
        // Set mtimes: 0 oldest (-400s), 1 (-300s), 2 (-200s), 3 newest (-100s).
        for (i, (k1, _, _)) in entries.iter().enumerate() {
            let when = now - Duration::from_secs(((4 - i) * 100) as u64);
            fs::File::options()
                .write(true)
                .open(store.incr_path(k1, &k2))
                .unwrap()
                .set_modified(when)
                .unwrap();
        }
        // Touch entry 0 to simulate HIT/Edit 1 LRU refresh: entry 0 is now newest,
        // so eviction order must be: 1 (oldest), then 2, preserving 3 and 0.
        store.touch(&store.incr_path(&entries[0].0, &k2));

        // Plant an orphan pack in `v2/incr-packs/`.
        let orphan_sha = "c".repeat(64);
        let orphan_path = store.incr_pack_path(&orphan_sha);
        fs::create_dir_all(orphan_path.parent().unwrap()).unwrap();
        fs::write(&orphan_path, b"orphan-pack").unwrap();

        let pack_sz = entries[0].2;
        // Budget fits ~2.5 packs; 85% watermark (~2.125 packs) evicts 2 oldest packs (entries 1 and 2)
        // and leaves the 2 hottest packs (entries 0 and 3).
        let budget = pack_sz * 2 + pack_sz / 2;
        let report = store.gc_incremental(budget).unwrap().unwrap();
        assert_eq!(report.sessions_removed, 2, "{report:?}");
        assert_eq!(report.sessions_kept, 2, "{report:?}");
        assert_eq!(report.packs_removed, 3, "2 evicted packs + 1 orphan pack: {report:?}");
        assert!(report.bytes_left <= incr_gc_target(budget), "{report:?} vs target {}", incr_gc_target(budget));
        assert!(!orphan_path.exists());

        // Entries 1 and 2 evicted; hot entries 0 and 3 preserved.
        assert!(store.read_incremental(&entries[0].0, &k2).is_some());
        assert!(store.read_incremental(&entries[3].0, &k2).is_some());
        assert!(store.read_incremental(&entries[1].0, &k2).is_none());
        assert!(store.read_incremental(&entries[2].0, &k2).is_none());
        assert!(store.incr_pack_path(&entries[0].1).is_file());
        assert!(store.incr_pack_path(&entries[3].1).is_file());
        assert!(!store.incr_pack_path(&entries[1].1).exists());
        assert!(!store.incr_pack_path(&entries[2].1).exists());

        // CRITICAL: ALL 4 compiled units in `v2/units/` and their blobs in `v2/blobs/` are 100% untouched!
        assert_eq!(store.status().units, 4);
        for (k1, _, _) in &entries {
            assert_eq!(store.manifests(k1).count(), 1, "unit {k1} must never be evicted by gc_incremental");
        }
        assert!(store.verify(true).problems.is_empty());

        // Now test full `Store::gc` under a tight `max_bytes`: optional V2 packs
        // MUST be shed BEFORE evicting compiled units in `v2/units/`.
        let st_before = store.status();
        let tight_budget = st_before.bytes() - st_before.incr_bytes;
        let gc = store
            .gc(&GcOpts { older_than: None, max_bytes: Some(tight_budget), all: false })
            .unwrap();
        assert_eq!(gc.units_removed, 0, "packs must be shed before evicting compiled units: {gc:?}");
        assert_eq!(gc.units_kept, 4);
        assert_eq!(store.status().incr_sessions, 0);
        assert_eq!(store.status().incr_bytes, 0);
        assert_eq!(store.status().bytes(), gc.bytes_left);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn gc_incremental_and_collect_preserve_shared_pack_until_all_records_evicted() {
        let dir = test_dir("gc-incr-shared-pack");
        let store = Store::open(&dir.join("store")).unwrap();
        let k2 = "9".repeat(64);
        let k1_a = "a1".repeat(32);
        let k1_b = "b2".repeat(32);
        let k1_c = "c3".repeat(32);

        let make_payload = |seed: u64| -> Vec<u8> {
            let mut payload = Vec::with_capacity(20_000);
            let mut state: u64 = 0x9e37_79b9_7f4a_7c15u64.wrapping_mul(seed);
            for _ in 0..(20_000 / 8) {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                payload.extend_from_slice(&state.to_le_bytes());
            }
            payload
        };

        let shared_payload = make_payload(1);
        let other_payload = make_payload(2);
        let shared_src = dir.join("shared.bin");
        let other_src = dir.join("other.bin");
        fs::write(&shared_src, &shared_payload).unwrap();
        fs::write(&other_src, &other_payload).unwrap();

        put(&store, &dir, &k1_a, &k2, "crate_a", b"unit-a");
        put(&store, &dir, &k1_b, &k2, "crate_b", b"unit-b");
        put(&store, &dir, &k1_c, &k2, "crate_c", b"unit-c");

        let stage = |name: &str, src: &Path, len: u64| {
            store
                .stage_incremental_pack(
                    &k1_a,
                    name,
                    "s-1000-2000-abcdef",
                    &[("dep-graph.bin".into(), src.to_path_buf(), len)],
                    16 << 20,
                    0,
                    |_| false,
                )
                .unwrap()
                .unwrap()
        };

        let s_a = stage("cratea-1abc", &shared_src, shared_payload.len() as u64);
        let s_b = stage("crateb-1abc", &shared_src, shared_payload.len() as u64);
        let s_c = stage("cratec-1abc", &other_src, other_payload.len() as u64);
        assert_eq!(s_a.pack.sha, s_b.pack.sha);
        assert_ne!(s_a.pack.sha, s_c.pack.sha);
        let shared_sha = s_a.pack.sha.clone();
        let other_sha = s_c.pack.sha.clone();
        let shared_sz = s_a.pack.compressed_bytes;
        let other_sz = s_c.pack.compressed_bytes;

        assert!(store.write_incremental_pack(&k1_a, &k2, s_a).unwrap());
        assert!(store.write_incremental_pack(&k1_b, &k2, s_b).unwrap());
        assert!(store.write_incremental_pack(&k1_c, &k2, s_c).unwrap());

        let now = SystemTime::now();
        let set_mtime = |k1: &str, age_secs: u64| {
            fs::File::options()
                .write(true)
                .open(store.incr_path(k1, &k2))
                .unwrap()
                .set_modified(now - Duration::from_secs(age_secs))
                .unwrap();
        };
        // Eviction order: k1_a (shared, oldest), k1_c (other), k1_b (shared, newest).
        set_mtime(&k1_a, 300);
        set_mtime(&k1_c, 200);
        set_mtime(&k1_b, 100);

        // Budget above shared_sz (with 85% target > shared_sz) evicts k1_a and k1_c,
        // leaving k1_b referencing shared_sha: shared pack must NOT be deleted.
        let budget = shared_sz + other_sz / 2;
        assert!(incr_gc_target(budget) >= shared_sz);
        let report = store.gc_incremental(budget).unwrap().unwrap();
        assert_eq!(report.sessions_removed, 2, "{report:?}");
        assert_eq!(report.sessions_kept, 1, "{report:?}");
        assert_eq!(report.packs_removed, 1, "only other_sha should be removed: {report:?}");
        assert!(store.read_incremental(&k1_a, &k2).is_none());
        assert!(store.read_incremental(&k1_c, &k2).is_none());
        assert!(store.read_incremental(&k1_b, &k2).is_some());
        assert!(!store.incr_pack_path(&other_sha).exists());
        assert!(store.incr_pack_path(&shared_sha).is_file(), "shared pack must survive while k1_b still references it");

        // Evicting the second (final) record deletes the shared pack.
        let report2 = store.gc_incremental(0).unwrap().unwrap();
        assert_eq!(report2.sessions_removed, 1, "{report2:?}");
        assert_eq!(report2.sessions_kept, 0, "{report2:?}");
        assert_eq!(report2.packs_removed, 1, "{report2:?}");
        assert!(store.read_incremental(&k1_b, &k2).is_none());
        assert!(!store.incr_pack_path(&shared_sha).exists(), "shared pack must be deleted once both records are evicted");

        // Also verify full `Store::gc` (`collect`) preserves a shared pack when only 1 of 2 records is evicted.
        let s_a2 = stage("cratea-1abc", &shared_src, shared_payload.len() as u64);
        let s_b2 = stage("crateb-1abc", &shared_src, shared_payload.len() as u64);
        assert!(store.write_incremental_pack(&k1_a, &k2, s_a2).unwrap());
        assert!(store.write_incremental_pack(&k1_b, &k2, s_b2).unwrap());
        let (unit_a_manifest, _) = store.manifests(&k1_a).next().unwrap();
        fs::File::options()
            .write(true)
            .open(&unit_a_manifest)
            .unwrap()
            .set_modified(now - Duration::from_secs(7200))
            .unwrap();
        let gc1 = store
            .gc(&GcOpts { older_than: Some(Duration::from_secs(3600)), max_bytes: None, all: false })
            .unwrap();
        assert_eq!(gc1.units_removed, 1);
        assert!(store.read_incremental(&k1_a, &k2).is_none());
        assert!(store.read_incremental(&k1_b, &k2).is_some());
        assert!(store.incr_pack_path(&shared_sha).is_file(), "shared pack must survive collect when k1_b remains");

        let gc2 = store
            .gc(&GcOpts { older_than: None, max_bytes: None, all: true })
            .unwrap();
        assert_eq!(gc2.units_removed, 2);
        assert!(store.read_incremental(&k1_b, &k2).is_none());
        assert!(!store.incr_pack_path(&shared_sha).exists());

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn store_config_incr_max_size_parsing_serialization_and_precedence() {
        let dir = test_dir("incr-max-size-cfg");
        let home = dir.join("home");
        fs::create_dir_all(&home).unwrap();
        #[cfg(unix)]
        fs::set_permissions(&home, fs::Permissions::from_mode(0o700)).unwrap();

        // Default when unset.
        assert_eq!(resolve_incr_max_size_with(&home, None), (DEFAULT_INCR_MAX_BYTES, IncrMaxSizeSource::Default));

        // TOML parse & round-trip (including 0 to disable).
        let cfg = StoreConfig::parse("[store]\nincr_max_size = \"512M\"\n").unwrap();
        assert_eq!(cfg.incr_max_size, Some(512_000_000));
        assert_eq!(StoreConfig::parse(&cfg.to_toml()).unwrap(), cfg);

        let cfg_zero = StoreConfig::parse("[store]\nincr_max_size = \"0\"\n").unwrap();
        assert_eq!(cfg_zero.incr_max_size, Some(0));
        assert_eq!(StoreConfig::parse(&cfg_zero.to_toml()).unwrap(), cfg_zero);
        assert_eq!(StoreConfig::parse("[store]\nincr_max_size = 0\n").unwrap().incr_max_size, Some(0));
        assert!(StoreConfig::parse("[store]\nincr_max_size = \"bogus\"\n").is_err());

        // Save config and verify precedence: env > config > default.
        save_store_config(&home, &cfg).unwrap();
        assert_eq!(resolve_incr_max_size_with(&home, None), (512_000_000, IncrMaxSizeSource::Config));
        assert_eq!(resolve_incr_max_size_with(&home, Some("128M")), (128_000_000, IncrMaxSizeSource::Env));
        assert_eq!(resolve_incr_max_size_with(&home, Some("0")), (0, IncrMaxSizeSource::Env));

        // Per-pack cap helper clamps to [16 MiB, 128 MiB] and returns 0 when disabled.
        assert_eq!(max_incremental_pack_bytes(0), 0);
        assert_eq!(max_incremental_pack_bytes(1_000_000), 16 << 20);
        assert_eq!(max_incremental_pack_bytes(DEFAULT_INCR_MAX_BYTES), 96 << 20);
        assert_eq!(max_incremental_pack_bytes(4 << 30), 128 << 20);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn file_identity_tracks_hardlinks_and_mtime_preserving_rewrites() {
        let dir = test_dir("file-identity");
        let a = dir.join("a.bin");
        let copy = dir.join("copy.bin");
        let link = dir.join("link.bin");
        fs::write(&a, b"first-content").unwrap();
        fs::write(&copy, b"first-content").unwrap();
        fs::hard_link(&a, &link).unwrap();

        let id_a = FileIdentity::from_path(&a).unwrap();
        let id_file = FileIdentity::from_file(&fs::File::open(&a).unwrap()).unwrap();
        let id_copy = FileIdentity::from_path(&copy).unwrap();
        let id_link = FileIdentity::from_path(&link).unwrap();
        assert_eq!(id_a, id_file);
        assert!(id_a.same_file(&id_link));
        assert!(!id_a.same_file(&id_copy));
        assert!(id_a.settled(SystemTime::now() + Duration::from_secs(3)));

        // Rewriting with the same length while restoring the original mtime
        // must still change the identity (Unix st_ctime / Windows ChangeTime).
        let old_mtime = fs::metadata(&a).unwrap().modified().unwrap();
        std::thread::sleep(Duration::from_millis(25));
        let mut f = fs::File::options().write(true).truncate(true).open(&a).unwrap();
        f.write_all(b"other-content").unwrap();
        f.set_modified(old_mtime).unwrap();
        drop(f);

        let id_after = FileIdentity::from_path(&a).unwrap();
        assert!(id_a.same_file(&id_after));
        assert_eq!(id_a.len, id_after.len);
        assert_ne!(id_a, id_after, "mtime-preserving rewrite must change file identity");

        let sub = dir.join("sub");
        fs::create_dir(&sub).unwrap();
        assert_eq!(FileIdentity::dir_from_path(&sub), DirIdentity::Dir(FileIdentity::from_path(&sub)));
        assert_eq!(FileIdentity::dir_from_path(&a), DirIdentity::NotDir);
        assert_eq!(FileIdentity::dir_from_path(&dir.join("missing")), DirIdentity::NotFound);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn build_linker_config_parses_round_trips_and_isolates_errors() {
        let cfg = StoreConfig::parse("[build]\nlinker = \"auto\"\n").unwrap();
        assert_eq!(cfg.build_linker.as_deref(), Some("auto"));
        assert_eq!(cfg.build_error, None);
        assert_eq!(cfg.path, None);
        assert_eq!(StoreConfig::parse(&cfg.to_toml()).unwrap(), cfg);

        let combined = StoreConfig::parse("[store]\nmax_size = \"4G\"\n\n[build]\nlinker = \"wild\"\n").unwrap();
        assert_eq!(combined.max_size, Some(4_000_000_000));
        assert_eq!(combined.build_linker.as_deref(), Some("wild"));
        assert_eq!(StoreConfig::parse(&combined.to_toml()).unwrap(), combined);

        let bad_type = StoreConfig::parse("[store]\npath = \"/ok\"\n[build]\nlinker = 123\n").unwrap();
        assert_eq!(bad_type.path.as_deref(), Some("/ok"));
        assert_eq!(bad_type.build_linker, None);
        assert!(bad_type.build_error.is_some());

        let bad_table = StoreConfig::parse("build = \"nope\"\n[store]\npath = \"/ok\"\n").unwrap();
        assert_eq!(bad_table.path.as_deref(), Some("/ok"));
        assert!(bad_table.build_error.is_some());

        let home = test_dir("build-linker-config");
        save_store_config(&home, &combined).unwrap();
        assert_eq!(load_trusted_build_linker(&home).unwrap().as_deref(), Some("wild"));
        assert_eq!(load_trusted_build_linker(Path::new(".relative")).unwrap(), None);
        let _ = fs::remove_dir_all(&home);
    }
}
