//! How many threads this process may use, and the worker pools that stay
//! within it.
//!
//! The backend usually runs in one of many rustc processes. A pool with a
//! thread per core in each of them is cores x rustcs threads, so every pool
//! of the backend goes through [`run`], which only uses the threads
//! the process was given:
//!
//! * under a FIFO jobserver (`CARGO_MAKEFLAGS=--jobserver-auth=fifo:...`:
//!   what `forge` gives each rustc, and GNU make 4.4), one thread per token
//!   besides the calling thread. Workers join as tokens become available and
//!   give them back when they are done;
//! * under the pipe jobserver plain cargo makes (`--jobserver-auth=R,W`), the
//!   same, with the tokens read by a helper thread (see `Pipe`): the pipe
//!   is shared with cargo and the other rustcs, so its descriptors stay
//!   blocking, and only the helper ever waits on them, never past the end of
//!   a pool. With
//!   `FORGE_NO_JOBSERVER_THREADS=1`, the calling thread only, as before;
//! * under a Windows named-semaphore jobserver (`--jobserver-auth=<name>`),
//!   the same, using non-blocking waits on the semaphore (see `Semaphore`)
//!   and releasing each token on drop. With `FORGE_NO_JOBSERVER_THREADS=1`,
//!   the calling thread only;
//! * under any other jobserver, the calling thread only;
//! * without a jobserver, every core, shared by all the pools of the process.
//!
//! `FORGE_CODEGEN_THREADS=<n>` is the limit where there can be extra threads:
//! under a FIFO, pipe, or Windows semaphore jobserver, they still need tokens,
//! and under any other one there are none to be had, whatever the variable says.
//!
//! What is compiled does not depend on any of this.

use std::any::Any;
use std::collections::VecDeque;
use std::fs::File;
use std::io::{Read, Write};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock};
use std::thread::JoinHandle;
use std::time::Duration;

/// Fallback polling interval when no event-driven token notification is available
/// (for example Windows named-semaphore jobservers).
const POLL: Duration = Duration::from_millis(3);

/// Event notification channel shared by a [`Budget`], its permits, jobserver
/// helpers, and active [`RunSync`] scopes so waiting growers wake immediately
/// when a permit or token becomes available or when a run finishes.
struct Avail {
    generation: AtomicU64,
    waiters: AtomicUsize,
    lock: Mutex<()>,
    cv: Condvar,
}

impl Avail {
    fn new() -> Arc<Self> {
        Arc::new(Self {
            generation: AtomicU64::new(0),
            waiters: AtomicUsize::new(0),
            lock: Mutex::new(()),
            cv: Condvar::new(),
        })
    }

    #[inline]
    fn current(&self) -> u64 {
        self.generation.load(Ordering::Acquire)
    }

    /// Signals waiting growers that a permit or jobserver token may now be
    /// available (or that the budget surrendered/closed).
    #[inline]
    fn notify(&self) {
        self.generation.fetch_add(1, Ordering::SeqCst);
        if self.waiters.load(Ordering::SeqCst) != 0 {
            let _g = self.lock.lock().unwrap_or_else(|e| e.into_inner());
            self.cv.notify_all();
        }
    }

    /// Wakes waiting growers after a [`RunSync::finished`] flag transitions to true.
    #[inline]
    fn wake_finished(&self) {
        if self.waiters.load(Ordering::SeqCst) != 0 {
            let _g = self.lock.lock().unwrap_or_else(|e| e.into_inner());
            self.cv.notify_all();
        }
    }

    /// Blocks until `generation` advances past `seen_gen`, `sync.finished`
    /// becomes true, or the optional `timeout` elapses.
    fn wait(&self, seen_gen: u64, sync: &RunSync, timeout: Option<Duration>) {
        self.waiters.fetch_add(1, Ordering::SeqCst);
        let mut g = self.lock.lock().unwrap_or_else(|e| e.into_inner());
        while self.generation.load(Ordering::SeqCst) == seen_gen && !sync.finished.load(Ordering::SeqCst) {
            if let Some(dur) = timeout {
                let (ng, res) = self.cv.wait_timeout(g, dur).unwrap_or_else(|e| e.into_inner());
                g = ng;
                if res.timed_out() {
                    break;
                }
            } else {
                g = self.cv.wait(g).unwrap_or_else(|e| e.into_inner());
            }
        }
        drop(g);
        self.waiters.fetch_sub(1, Ordering::SeqCst);
    }
}

/// Event-driven watcher for a Unix FIFO jobserver.
///
/// The watcher never reads token bytes from the FIFO itself (preserving token
/// ownership and immediate surrender); it only waits in `poll(2)` when a grower
/// explicitly arms it after observing an empty FIFO, disarms on `POLLIN`, and
/// wakes waiting growers through [`Avail`].
#[cfg(any(target_vendor = "apple", target_os = "linux", target_os = "android"))]
struct FifoWatcher {
    shared: Arc<FifoWatcherShared>,
    handle: Mutex<Option<JoinHandle<()>>>,
}

#[cfg(any(target_vendor = "apple", target_os = "linux", target_os = "android"))]
struct FifoWatcherShared {
    fifo: Arc<File>,
    wake_read: std::os::fd::OwnedFd,
    wake_write: std::os::fd::OwnedFd,
    armed: AtomicBool,
    closing: AtomicBool,
    avail: Arc<Avail>,
}

#[cfg(any(target_vendor = "apple", target_os = "linux", target_os = "android"))]
impl FifoWatcherShared {
    fn poke(&self) {
        use std::os::fd::AsRawFd;
        let byte = 1u8;
        // SAFETY: writing one byte from a live local variable to an owned
        // non-blocking pipe descriptor.
        let _ = unsafe { libc::write(self.wake_write.as_raw_fd(), (&raw const byte).cast(), 1) };
    }

    fn run(&self) {
        use std::os::fd::AsRawFd;
        let fifo_fd = self.fifo.as_raw_fd();
        let wake_fd = self.wake_read.as_raw_fd();
        let mut drain = [0u8; 64];
        loop {
            if self.closing.load(Ordering::Acquire) {
                return;
            }
            loop {
                // SAFETY: reading into a live stack buffer from an owned
                // non-blocking pipe descriptor.
                let n = unsafe { libc::read(wake_fd, drain.as_mut_ptr().cast(), drain.len()) };
                if n <= 0 {
                    break;
                }
            }
            if self.closing.load(Ordering::Acquire) {
                return;
            }
            let watch_fifo = self.armed.load(Ordering::SeqCst);
            let mut fds = [
                libc::pollfd { fd: wake_fd, events: libc::POLLIN, revents: 0 },
                libc::pollfd { fd: fifo_fd, events: libc::POLLIN, revents: 0 },
            ];
            let nfds = if watch_fifo { 2 } else { 1 };
            // SAFETY: `fds` contains `nfds` valid `pollfd` entries.
            let rc = unsafe { libc::poll(fds.as_mut_ptr(), nfds, -1) };
            if rc < 0 {
                if std::io::Error::last_os_error().kind() == std::io::ErrorKind::Interrupted {
                    continue;
                }
                return;
            }
            if watch_fifo && fds[1].revents != 0 {
                self.armed.store(false, Ordering::SeqCst);
                self.avail.notify();
                if fds[1].revents & (libc::POLLERR | libc::POLLNVAL) != 0 {
                    return;
                }
            }
        }
    }
}

#[cfg(any(target_vendor = "apple", target_os = "linux", target_os = "android"))]
impl FifoWatcher {
    fn new(fifo: Arc<File>, avail: Arc<Avail>) -> Option<Self> {
        use std::os::fd::{AsRawFd, FromRawFd, OwnedFd};
        let mut fds = [0; 2];
        // SAFETY: `fds` is a valid 2-element array; on success both descriptors
        // are immediately wrapped in `OwnedFd`.
        let (wake_read, wake_write) = unsafe {
            if libc::pipe(fds.as_mut_ptr()) != 0 {
                return None;
            }
            (OwnedFd::from_raw_fd(fds[0]), OwnedFd::from_raw_fd(fds[1]))
        };
        for fd in [&wake_read, &wake_write] {
            // SAFETY: setting CLOEXEC and NONBLOCK on descriptors owned by this struct.
            unsafe {
                if libc::fcntl(fd.as_raw_fd(), libc::F_SETFD, libc::FD_CLOEXEC) != 0 {
                    return None;
                }
                let flags = libc::fcntl(fd.as_raw_fd(), libc::F_GETFL);
                if flags < 0 || libc::fcntl(fd.as_raw_fd(), libc::F_SETFL, flags | libc::O_NONBLOCK) != 0 {
                    return None;
                }
            }
        }
        Some(Self {
            shared: Arc::new(FifoWatcherShared {
                fifo,
                wake_read,
                wake_write,
                armed: AtomicBool::new(false),
                closing: AtomicBool::new(false),
                avail,
            }),
            handle: Mutex::new(None),
        })
    }

    fn arm(&self) -> bool {
        if self.shared.closing.load(Ordering::Acquire) {
            return false;
        }
        {
            let mut slot = self.handle.lock().unwrap_or_else(|e| e.into_inner());
            if slot.is_none() {
                if self.shared.closing.load(Ordering::Acquire) {
                    return false;
                }
                let shared = self.shared.clone();
                match std::thread::Builder::new().name("forge-fifo-watch".into()).spawn(move || shared.run()) {
                    Ok(h) => *slot = Some(h),
                    Err(_) => return false,
                }
            }
        }
        if !self.shared.armed.swap(true, Ordering::SeqCst) {
            self.shared.poke();
        }
        true
    }

    fn close(&self) {
        self.shared.closing.store(true, Ordering::Release);
        self.shared.poke();
        let handle = self.handle.lock().unwrap_or_else(|e| e.into_inner()).take();
        if let Some(h) = handle {
            let _ = h.join();
        }
    }
}

#[cfg(any(target_vendor = "apple", target_os = "linux", target_os = "android"))]
impl Drop for FifoWatcher {
    fn drop(&mut self) {
        self.close();
    }
}

#[cfg(not(any(target_vendor = "apple", target_os = "linux", target_os = "android")))]
enum FifoWatcher {}

#[cfg(not(any(target_vendor = "apple", target_os = "linux", target_os = "android")))]
impl FifoWatcher {
    fn new(_: Arc<File>, _: Arc<Avail>) -> Option<Self> {
        None
    }
    fn arm(&self) -> bool {
        match *self {}
    }
    fn close(&self) {
        match *self {}
    }
}

#[derive(Debug, PartialEq, Eq)]
struct Config {
    /// The most threads one pool uses.
    cap: usize,
    /// The same when the jobserver cannot be opened.
    without_fifo: usize,
    fifo: Option<PathBuf>,
    /// The descriptors of an inherited pipe jobserver: (read, write). They
    /// are not this process's own: [`Pipe::open`] duplicates them.
    pipe: Option<(i32, i32)>,
    /// The name of an inherited Windows named-semaphore jobserver.
    semaphore: Option<String>,
}

fn configure(var: impl Fn(&str) -> Option<String>, cores: usize) -> Config {
    configure_for(var, cores, cfg!(windows))
}

fn configure_for(var: impl Fn(&str) -> Option<String>, cores: usize, windows: bool) -> Config {
    let explicit = var("FORGE_CODEGEN_THREADS").and_then(|v| v.trim().parse().ok()).filter(|&n: &usize| n > 0);
    // The variables jobserver clients read, in their order.
    let flags = ["CARGO_MAKEFLAGS", "MAKEFLAGS", "MFLAGS"].iter().find_map(|name| var(name));
    let auth = flags.as_deref().and_then(|flags| {
        // (As in make, the last one wins.)
        flags.split_whitespace().rev().find_map(|f| f.strip_prefix("--jobserver-auth=").or_else(|| f.strip_prefix("--jobserver-fds=")))
    });
    let shared = auth.is_some() || var("CARGO_MAKEFLAGS").is_some();
    // Under a jobserver no token can be taken from, an extra thread would be
    // one `make -j` does not know of.
    let without_fifo = if auth.is_some() { 1 } else { explicit.unwrap_or(if shared { 1 } else { cores }) };
    // The A/B switch back to one thread on a pipe or Windows semaphore.
    let jobserver_threads = var("FORGE_NO_JOBSERVER_THREADS").is_none_or(|v| v.trim() == "0");
    let pipe = auth.filter(|_| jobserver_threads).and_then(|a| {
        let (read, write) = a.split_once(',')?;
        Some((read.trim().parse().ok().filter(|&fd: &i32| fd >= 0)?, write.trim().parse().ok().filter(|&fd: &i32| fd >= 0)?))
    });
    let semaphore = if windows {
        auth.filter(|_| jobserver_threads)
            .filter(|a| !a.is_empty() && !a.starts_with("fifo:") && !a.contains(',') && !a.contains('\0'))
            .map(str::to_owned)
    } else {
        None
    };
    match auth.and_then(|a| a.strip_prefix("fifo:")) {
        Some(path) => Config { cap: explicit.unwrap_or(cores), without_fifo, fifo: Some(path.into()), pipe: None, semaphore: None },
        None if pipe.is_some() => Config { cap: explicit.unwrap_or(cores), without_fifo, fifo: None, pipe, semaphore: None },
        None if semaphore.is_some() => Config { cap: explicit.unwrap_or(cores), without_fifo, fifo: None, pipe: None, semaphore },
        None => Config { cap: without_fifo, without_fifo, fifo: None, pipe: None, semaphore: None },
    }
}

/// The open file description is this process's own, unlike that of an
/// inherited pipe: not blocking here does not change it for the others.
#[cfg(any(target_vendor = "apple", target_os = "linux", target_os = "android"))]
fn open_fifo(path: &std::path::Path) -> Option<File> {
    use std::os::unix::fs::{FileTypeExt, OpenOptionsExt};
    let file = File::options().read(true).write(true).custom_flags(libc::O_NONBLOCK).open(path).ok()?;
    file.metadata().is_ok_and(|m| m.file_type().is_fifo()).then_some(file)
}

#[cfg(not(any(target_vendor = "apple", target_os = "linux", target_os = "android")))]
fn open_fifo(_: &std::path::Path) -> Option<File> {
    None
}

/// A pipe jobserver shared with cargo and the other rustcs.
///
/// Its open file description is inherited: making it non-blocking here would
/// make it non-blocking for cargo and every sibling too, so it stays as it
/// is, and only a helper thread reads it. A read can still wait for a byte
/// after `poll` said there was one (a sibling can take that one first), and
/// a byte it takes is a token this process must give back before it ends. So:
///
/// * the helper reads only while a pool wants a thread ([`Pipe::want`]) and
///   the process has room for one more: the tokens of the process (`ready`
///   and `taken`) never exceed the extra threads it may run, whatever the
///   number of pools;
/// * when the last pool stops wanting, it does not return before the helper
///   is out of its read: it interrupts the read with `SIGUSR1` (as the
///   `jobserver` crate rustc uses does: in rustc, its handler, which does not
///   restart reads, is already there) until the helper is back, with or
///   without a token, and that token is back in the pipe;
/// * tokens are written back without the lock held.
///
/// Between pools no read is pending and every token is back, so a process
/// that ends once its pools are done keeps none. The calling thread of a pool
/// has the token of the process and never waits for one.
#[cfg(any(target_vendor = "apple", target_os = "linux", target_os = "android"))]
struct Pipe {
    shared: std::sync::Arc<PipeShared>,
}

#[cfg(any(target_vendor = "apple", target_os = "linux", target_os = "android"))]
struct PipeShared {
    /// This process's own duplicates of the inherited descriptors.
    read: std::os::fd::OwnedFd,
    write: std::os::fd::OwnedFd,
    /// The most tokens the process holds at once: its extra threads.
    room: usize,
    state: Mutex<PipeState>,
    changed: Condvar,
    avail: Arc<Avail>,
}

#[cfg(any(target_vendor = "apple", target_os = "linux", target_os = "android"))]
#[derive(Default)]
struct PipeState {
    /// The pools that want more threads.
    wanted: usize,
    /// Tokens read and not taken yet: at most `wanted`.
    ready: Vec<u8>,
    /// Tokens taken from `ready` and not given back yet.
    taken: usize,
    /// The helper is in a read, or has a token it is giving back.
    busy: bool,
    helper: Option<JoinHandle<()>>,
    /// The helper must end: the `Pipe` is dropped.
    closing: bool,
    /// The pipe broke: no helper reads it any more.
    closed: bool,
}

/// How often a pool that ends interrupts the helper's read again, in case
/// the signal came just before the read.
#[cfg(any(target_vendor = "apple", target_os = "linux", target_os = "android"))]
const INTERRUPT_EVERY: Duration = Duration::from_micros(200);

#[cfg(any(target_vendor = "apple", target_os = "linux", target_os = "android"))]
enum Got {
    Token(u8),
    Interrupted,
    Closed,
}

/// Whether the handler of `SIGUSR1` now interrupts a read and stays: not the
/// default (which ends the process), not ignored, and neither restarting
/// reads nor reset to the default once it ran (`SA_RESETHAND`: the next
/// signal would end the process). `None` when there is none yet; else the
/// handler too.
///
/// macOS does not report `SA_RESETHAND` (`sigaction` leaves it out of
/// `sa_flags`), so there a handler that passes may still reset itself: see
/// [`interrupts`] for how that is never relied on.
#[cfg(any(target_vendor = "apple", target_os = "linux", target_os = "android"))]
fn handler() -> Option<(libc::sighandler_t, bool)> {
    // SAFETY: `sigaction` only reports into a live structure.
    unsafe {
        let mut cur: libc::sigaction = std::mem::zeroed();
        if libc::sigaction(libc::SIGUSR1, std::ptr::null(), &mut cur) != 0 {
            return Some((libc::SIG_IGN, false));
        }
        match cur.sa_sigaction {
            libc::SIG_DFL => None,
            libc::SIG_IGN => Some((libc::SIG_IGN, false)),
            action => Some((action, cur.sa_flags & (libc::SA_RESTART | libc::SA_RESETHAND) == 0)),
        }
    }
}

/// The handler of `SIGUSR1` that [`interrupts`] accepted (installed, or
/// found and trusted); `SIG_DFL` until then. A signal is only ever sent to
/// it: one installed since may reset itself even where `sigaction` does not
/// tell (macOS).
#[cfg(any(target_vendor = "apple", target_os = "linux", target_os = "android"))]
static ACCEPTED: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(libc::SIG_DFL);

/// Whether a `SIGUSR1` now goes to the handler [`interrupts`] accepted, and
/// that handler still interrupts a read and stays.
#[cfg(any(target_vendor = "apple", target_os = "linux", target_os = "android"))]
fn accepted() -> bool {
    matches!(handler(), Some((action, true)) if action != libc::SIG_DFL && action == ACCEPTED.load(Ordering::SeqCst))
}

/// Set by [`trust_existing_sigusr1`].
#[cfg(any(target_vendor = "apple", target_os = "linux", target_os = "android"))]
static TRUSTED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Tells this crate that a `SIGUSR1` handler already installed in this
/// process (or installed later by the host, before the first pool) interrupts
/// reads and never resets itself, like the one of the `jobserver` crate that
/// rustc installs. Call it before the first pool.
///
/// Only macOS needs it: there `sigaction` does not report `SA_RESETHAND`, so
/// a handler this crate did not install is not used without it (the pipe
/// jobserver then gives no extra thread) rather than risk a second signal to
/// a handler that reset itself, which would end the process. Elsewhere the
/// flags are checked and this does nothing.
pub fn trust_existing_sigusr1() {
    #[cfg(any(target_vendor = "apple", target_os = "linux", target_os = "android"))]
    TRUSTED.store(true, Ordering::SeqCst);
}

/// Whether `SIGUSR1` interrupts the helper's read: with no handler yet, this
/// installs one that does nothing and does not restart reads (the one of the
/// `jobserver` crate is the same); one that is ignored, restarts reads or
/// resets itself cannot be used, and then there is no helper. On macOS,
/// where a handler that resets itself cannot be told apart, one this did not
/// install is used only after [`trust_existing_sigusr1`]: otherwise no
/// `SIGUSR1` is ever sent.
#[cfg(any(target_vendor = "apple", target_os = "linux", target_os = "android"))]
fn interrupts() -> bool {
    extern "C" fn nothing(_: libc::c_int) {}
    static INTERRUPTS: OnceLock<bool> = OnceLock::new();
    // SAFETY: `sigaction` with live structures; the handler does nothing.
    *INTERRUPTS.get_or_init(|| {
        let (action, usable) = handler().unwrap_or_else(|| unsafe {
            let mut new: libc::sigaction = std::mem::zeroed();
            new.sa_sigaction = nothing as extern "C" fn(libc::c_int) as libc::sighandler_t;
            libc::sigemptyset(&mut new.sa_mask);
            let installed = libc::sigaction(libc::SIGUSR1, &new, std::ptr::null_mut()) == 0;
            (new.sa_sigaction, installed)
        });
        let usable = usable && (action == nothing as extern "C" fn(libc::c_int) as libc::sighandler_t || cfg!(not(target_vendor = "apple")) || TRUSTED.load(Ordering::SeqCst));
        if usable {
            ACCEPTED.store(action, Ordering::SeqCst);
        }
        usable
    })
}

/// The pipe `fd` is an end of, as `proc_pidfdinfo` describes it: (this end,
/// the other end).
#[cfg(target_vendor = "apple")]
fn pipe_ends(fd: &std::os::fd::OwnedFd) -> Option<(u64, u64)> {
    use std::os::fd::AsRawFd;
    /// `struct pipe_fdinfo` of `<sys/proc_info.h>`: `proc_fileinfo` (24
    /// bytes), then `pipe_info`, whose `vinfo_stat` (136 bytes) comes before
    /// `pipe_handle` and `pipe_peerhandle`.
    #[repr(C)]
    struct PipeFdInfo {
        _fileinfo: [u8; 24],
        _stat: [u8; 136],
        handle: u64,
        peer: u64,
        _status: i32,
        _reserved: i32,
    }
    const PROC_PIDFDPIPEINFO: libc::c_int = 6;
    const SIZE: libc::c_int = size_of::<PipeFdInfo>() as libc::c_int;
    const _: () = assert!(SIZE == 184);
    // SAFETY: plain integers; `proc_pidfdinfo` fills at most `SIZE` bytes.
    unsafe {
        let mut info: PipeFdInfo = std::mem::zeroed();
        let n = libc::proc_pidfdinfo(libc::getpid(), fd.as_raw_fd(), PROC_PIDFDPIPEINFO, (&raw mut info).cast(), SIZE);
        (n == SIZE && info.handle != 0).then_some((info.handle, info.peer))
    }
}

#[cfg(any(target_vendor = "apple", target_os = "linux", target_os = "android"))]
impl PipeShared {
    fn lock(&self) -> std::sync::MutexGuard<'_, PipeState> {
        self.state.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Whether the helper should get one more token.
    fn wants(&self, state: &PipeState) -> bool {
        !state.closing && !state.closed && state.ready.len() < state.wanted && state.ready.len() + state.taken < self.room
    }

    /// Never with the lock held. (On a description another process made
    /// non-blocking, a full pipe is waited for: the token is not dropped.)
    fn write(&self, token: u8) {
        use std::os::fd::AsRawFd;
        let fd = self.write.as_raw_fd();
        loop {
            // SAFETY: one byte from a live buffer to a descriptor this owns.
            if unsafe { libc::write(fd, (&raw const token).cast(), 1) } == 1 {
                return;
            }
            match std::io::Error::last_os_error().kind() {
                std::io::ErrorKind::Interrupted => {}
                std::io::ErrorKind::WouldBlock => {
                    let mut poll = libc::pollfd { fd, events: libc::POLLOUT, revents: 0 };
                    // SAFETY: one valid `pollfd`.
                    if unsafe { libc::poll(&mut poll, 1, -1) } < 0 && std::io::Error::last_os_error().kind() != std::io::ErrorKind::Interrupted {
                        return;
                    }
                }
                _ => return,
            }
        }
    }

    /// Waits for a token until `SIGUSR1`. (On a description another process
    /// made non-blocking, `poll` waits instead.)
    fn read(&self) -> Got {
        use std::os::fd::AsRawFd;
        let fd = self.read.as_raw_fd();
        loop {
            let mut token = 0u8;
            // SAFETY: one byte into a live buffer from a descriptor this owns.
            match unsafe { libc::read(fd, (&raw mut token).cast(), 1) } {
                1 => return Got::Token(token),
                0 => return Got::Closed,
                _ => match std::io::Error::last_os_error().kind() {
                    std::io::ErrorKind::Interrupted => return Got::Interrupted,
                    std::io::ErrorKind::WouldBlock => {}
                    _ => return Got::Closed,
                },
            }
            let mut poll = libc::pollfd { fd, events: libc::POLLIN, revents: 0 };
            // SAFETY: one valid `pollfd`.
            if unsafe { libc::poll(&mut poll, 1, -1) } < 0 {
                return match std::io::Error::last_os_error().kind() {
                    std::io::ErrorKind::Interrupted => Got::Interrupted,
                    _ => Got::Closed,
                };
            }
        }
    }

    fn helper(&self) {
        // SAFETY: a live signal set; only unblocks `SIGUSR1` on this thread.
        let unblocked = unsafe {
            let mut set: libc::sigset_t = std::mem::zeroed();
            libc::sigemptyset(&mut set);
            libc::sigaddset(&mut set, libc::SIGUSR1);
            libc::pthread_sigmask(libc::SIG_UNBLOCK, &set, std::ptr::null_mut()) == 0
        };
        let mut state = self.lock();
        if !unblocked {
            // A read nothing could interrupt: none.
            state.closed = true;
            self.changed.notify_all();
            return;
        }
        loop {
            while !state.closing && !self.wants(&state) {
                state = self.changed.wait(state).unwrap_or_else(|e| e.into_inner());
            }
            if state.closing {
                return;
            }
            state.busy = true;
            drop(state);
            let got = self.read();
            state = self.lock();
            let mut notify_avail = false;
            match got {
                Got::Token(token) if self.wants(&state) => {
                    state.ready.push(token);
                    notify_avail = true;
                }
                Got::Token(token) => {
                    // Still busy: the pool that waits for the helper waits
                    // for this too.
                    drop(state);
                    self.write(token);
                    state = self.lock();
                }
                Got::Interrupted => {}
                Got::Closed => {
                    state.closed = true;
                    notify_avail = true;
                }
            }
            state.busy = false;
            self.changed.notify_all();
            if notify_avail {
                self.avail.notify();
            }
            if state.closed {
                // No token will come: the pools go on with what they have.
                return;
            }
        }
    }

    /// Until the helper is out of its read and has given back what it read,
    /// when no pool wants a token any more.
    ///
    /// If something else changed the handler of `SIGUSR1` since
    /// [`interrupts`] accepted it (to any other handler: one that resets
    /// itself cannot be told apart on macOS), no signal is sent: the helper reads no more after
    /// the read it is in (`closed`), and this returns with it still `busy`.
    fn settle<'a>(&'a self, mut state: std::sync::MutexGuard<'a, PipeState>) -> std::sync::MutexGuard<'a, PipeState> {
        use std::os::unix::thread::JoinHandleExt;
        while state.busy && (state.wanted == 0 || state.closing) {
            if !accepted() {
                state.closed = true;
                break;
            }
            if let Some(helper) = &state.helper {
                // SAFETY: the helper is running while it is busy, and
                // `SIGUSR1` still has the accepted handler, which interrupts
                // its read (checked just above).
                unsafe { libc::pthread_kill(helper.as_pthread_t() as libc::pthread_t, libc::SIGUSR1) };
            }
            state = self.changed.wait_timeout(state, INTERRUPT_EVERY).unwrap_or_else(|e| e.into_inner()).0;
        }
        state
    }
}

#[cfg(any(target_vendor = "apple", target_os = "linux", target_os = "android"))]
impl Pipe {
    /// Only the two ends of one pipe this process has, which it duplicates:
    /// what they are cannot change under it. `room` is the most tokens it
    /// takes at once.
    fn open((read, write): (i32, i32), room: usize, avail: Arc<Avail>) -> Option<Pipe> {
        use std::os::fd::{FromRawFd, OwnedFd};
        if !interrupts() {
            return None;
        }
        // SAFETY: `F_DUPFD_CLOEXEC` on any number only fails or makes a new
        // descriptor, which nothing else owns; the status flags the
        // duplicate shares are left as they are.
        let dup = |fd| unsafe {
            let new = libc::fcntl(fd, libc::F_DUPFD_CLOEXEC, 0);
            (new >= 0).then(|| OwnedFd::from_raw_fd(new))
        };
        let (read, write) = (dup(read)?, dup(write)?);
        // SAFETY: `fcntl` and `fstat` on a descriptor this owns only report.
        let describe = |fd: &OwnedFd| unsafe {
            use std::os::fd::AsRawFd;
            let mut stat: libc::stat = std::mem::zeroed();
            let flags = libc::fcntl(fd.as_raw_fd(), libc::F_GETFL);
            (flags >= 0 && libc::fstat(fd.as_raw_fd(), &mut stat) == 0 && stat.st_mode & libc::S_IFMT == libc::S_IFIFO).then_some((stat, flags & libc::O_ACCMODE))
        };
        let ((read_stat, read_mode), (write_stat, write_mode)) = (describe(&read)?, describe(&write)?);
        // Both ends of a pipe (and a FIFO) are one inode, except on macOS,
        // where each end of a pipe is one of its own and knows the other.
        let same = (read_stat.st_dev, read_stat.st_ino) == (write_stat.st_dev, write_stat.st_ino);
        #[cfg(target_vendor = "apple")]
        let same = same || matches!((pipe_ends(&read), pipe_ends(&write)), (Some((r, r_peer)), Some((w, w_peer))) if r_peer == w && w_peer == r);
        let readable = matches!(read_mode, libc::O_RDONLY | libc::O_RDWR);
        let writable = matches!(write_mode, libc::O_WRONLY | libc::O_RDWR);
        (same && readable && writable).then(|| Pipe {
            shared: std::sync::Arc::new(PipeShared {
                read,
                write,
                room,
                state: Mutex::new(PipeState::default()),
                changed: Condvar::new(),
                avail,
            }),
        })
    }

    /// Does not wait.
    fn take(&self) -> Option<u8> {
        let mut state = self.shared.lock();
        let token = state.ready.pop()?;
        state.taken += 1;
        drop(state);
        self.shared.changed.notify_all();
        Some(token)
    }

    /// A token [`Pipe::take`] gave.
    fn give(&self, token: u8) {
        self.shared.write(token);
        self.shared.lock().taken -= 1;
        self.shared.changed.notify_all();
    }

    /// Ends the helper, and returns once every token nothing took is back
    /// in the pipe.
    fn close(&self) {
        let shared = &self.shared;
        let mut state = shared.lock();
        state.closing = true;
        shared.changed.notify_all();
        shared.avail.notify();
        let mut state = shared.settle(state);
        let helper = state.helper.take();
        // A helper still in a read nothing can interrupt is left to end on
        // its own (it has its reference to the descriptors).
        let stuck = state.busy;
        let back = std::mem::take(&mut state.ready);
        // A pool that ends right now may still be writing its own.
        while state.taken != 0 {
            state = shared.changed.wait(state).unwrap_or_else(|e| e.into_inner());
        }
        drop(state);
        for token in back {
            shared.write(token);
        }
        if let Some(helper) = helper.filter(|_| !stuck) {
            let _ = helper.join();
        }
    }

    /// Has the helper read tokens until the guard is dropped.
    fn want(&self) -> Want<'_> {
        let mut state = self.shared.lock();
        state.wanted += 1;
        if state.helper.is_none() && !state.closed {
            let shared = self.shared.clone();
            state.helper = std::thread::Builder::new().name("forge-jobserver".into()).spawn(move || shared.helper()).ok();
        }
        drop(state);
        self.shared.changed.notify_all();
        Want(self)
    }
}

#[cfg(any(target_vendor = "apple", target_os = "linux", target_os = "android"))]
impl Drop for Pipe {
    /// The descriptors are closed with the last reference.
    fn drop(&mut self) {
        self.close();
    }
}

/// A pool that wants more threads.
#[cfg(any(target_vendor = "apple", target_os = "linux", target_os = "android"))]
struct Want<'a>(&'a Pipe);

#[cfg(any(target_vendor = "apple", target_os = "linux", target_os = "android"))]
impl Drop for Want<'_> {
    fn drop(&mut self) {
        let shared = &self.0.shared;
        let mut state = shared.lock();
        state.wanted -= 1;
        // Tokens no pool takes go back now, not when the process ends.
        let keep = state.ready.len().min(state.wanted);
        let back = state.ready.split_off(keep);
        // Still the process's until they are in the pipe, as in `give`.
        state.taken += back.len();
        shared.changed.notify_all();
        drop(shared.settle(state));
        for &token in &back {
            shared.write(token);
        }
        if !back.is_empty() {
            shared.lock().taken -= back.len();
            shared.changed.notify_all();
        }
    }
}

#[cfg(not(any(target_vendor = "apple", target_os = "linux", target_os = "android")))]
enum Pipe {}

#[cfg(not(any(target_vendor = "apple", target_os = "linux", target_os = "android")))]
impl Pipe {
    fn open(_: (i32, i32), _: usize, _: Arc<Avail>) -> Option<Pipe> {
        None
    }
    fn take(&self) -> Option<u8> {
        match *self {}
    }
    fn give(&self, _: u8) {
        match *self {}
    }
    fn want(&self) {
        match *self {}
    }
    fn close(&self) {
        match *self {}
    }
}

#[cfg(windows)]
mod win32 {
    use std::ffi::c_void;

    pub(super) type Handle = *mut c_void;

    pub(super) const SYNCHRONIZE: u32 = 0x0010_0000;
    pub(super) const SEMAPHORE_MODIFY_STATE: u32 = 0x0002;
    pub(super) const WAIT_OBJECT_0: u32 = 0;

    #[link(name = "kernel32")]
    unsafe extern "system" {
        pub(super) fn OpenSemaphoreW(dwDesiredAccess: u32, bInheritHandle: i32, lpName: *const u16) -> Handle;
        pub(super) fn WaitForSingleObject(hHandle: Handle, dwMilliseconds: u32) -> u32;
        pub(super) fn ReleaseSemaphore(hSemaphore: Handle, lReleaseCount: i32, lpPreviousCount: *mut i32) -> i32;
        pub(super) fn CloseHandle(hObject: Handle) -> i32;
    }
}

/// A Windows named-semaphore jobserver shared with cargo or make.
///
/// Each token is one count of the semaphore: [`Semaphore::take`] does a
/// non-blocking wait (`dwMilliseconds = 0`), and [`Semaphore::give`] releases
/// one count back. No thread ever blocks on it and no token is held between
/// pools.
#[cfg(windows)]
struct Semaphore {
    handle: win32::Handle,
}

// SAFETY: A Win32 semaphore HANDLE is kernel-synchronized and safe to wait on
// and release concurrently across threads; `CloseHandle` runs only on drop
// when the last `Arc<Semaphore>` is gone.
#[cfg(windows)]
unsafe impl Send for Semaphore {}
#[cfg(windows)]
unsafe impl Sync for Semaphore {}

#[cfg(windows)]
impl Semaphore {
    fn open(name: &str) -> Option<Semaphore> {
        if name.is_empty() || name.contains('\0') {
            return None;
        }
        let wide: Vec<u16> = name.encode_utf16().chain(std::iter::once(0)).collect();
        // SAFETY: `wide` is a valid NUL-terminated UTF-16 string; `OpenSemaphoreW`
        // returns either a valid semaphore handle owned by this process or NULL.
        let handle = unsafe { win32::OpenSemaphoreW(win32::SYNCHRONIZE | win32::SEMAPHORE_MODIFY_STATE, 0, wide.as_ptr()) };
        (!handle.is_null()).then_some(Semaphore { handle })
    }

    /// Does not wait.
    fn take(&self) -> bool {
        // SAFETY: `self.handle` is a valid open semaphore handle.
        unsafe { win32::WaitForSingleObject(self.handle, 0) == win32::WAIT_OBJECT_0 }
    }

    /// Gives back one token that [`Semaphore::take`] acquired.
    fn give(&self) {
        // SAFETY: `self.handle` is a valid open semaphore handle with `SEMAPHORE_MODIFY_STATE`.
        unsafe {
            win32::ReleaseSemaphore(self.handle, 1, std::ptr::null_mut());
        }
    }
}

#[cfg(windows)]
impl Drop for Semaphore {
    fn drop(&mut self) {
        // SAFETY: `self.handle` is owned by this `Semaphore` and closed once here.
        unsafe {
            win32::CloseHandle(self.handle);
        }
    }
}

#[cfg(not(windows))]
enum Semaphore {}

#[cfg(not(windows))]
impl Semaphore {
    fn open(_: &str) -> Option<Semaphore> {
        None
    }
    fn take(&self) -> bool {
        match *self {}
    }
    fn give(&self) {
        match *self {}
    }
}

struct Budget {
    /// Persistent workers are dropped first so every worker exits before
    /// `fifo_watcher` / `fifo` / `pipe` / `semaphore` are closed (matters for
    /// non-`'static` test budgets).
    pool: WorkerPool,
    fifo_watcher: Option<FifoWatcher>,
    cap: usize,
    /// Threads the pools added to the ones that called them.
    extra: Arc<AtomicUsize>,
    avail: Arc<Avail>,
    fifo: Option<Arc<File>>,
    pipe: Option<Arc<Pipe>>,
    semaphore: Option<Arc<Semaphore>>,
    held: Held,
}

/// The tokens of the permits. `None`: they are all given back, and there are
/// no more ([`surrender`]). Locked while a permit takes or gives its token.
type Held = Arc<Mutex<Option<Vec<u8>>>>;

/// The right to run one more thread.
struct Permit {
    extra: Arc<AtomicUsize>,
    avail: Arc<Avail>,
    held: Held,
    fifo: Option<Arc<File>>,
    pipe: Option<Arc<Pipe>>,
    semaphore: Option<Arc<Semaphore>>,
    token: Option<u8>,
}

impl Drop for Permit {
    fn drop(&mut self) {
        if let Some(token) = self.token
            && let Some(held) = &mut *self.held.lock().unwrap_or_else(|e| e.into_inner())
            && let Some(at) = held.iter().position(|t| *t == token)
        {
            held.swap_remove(at);
            give_back(&self.fifo, &self.pipe, &self.semaphore, token);
        }
        self.extra.fetch_sub(1, Ordering::Release);
        self.avail.notify();
    }
}

fn give_back(fifo: &Option<Arc<File>>, pipe: &Option<Arc<Pipe>>, semaphore: &Option<Arc<Semaphore>>, token: u8) {
    if let Some(fifo) = fifo {
        let mut f = &**fifo;
        let _ = f.write_all(&[token]);
    } else if let Some(pipe) = pipe {
        pipe.give(token);
    } else if let Some(semaphore) = semaphore {
        semaphore.give();
    }
}

struct RunSync {
    active: AtomicUsize,
    finished: AtomicBool,
    panic: Mutex<Option<Box<dyn Any + Send>>>,
    done_lock: Mutex<()>,
    done_cv: Condvar,
    /// Shared budget availability notifier woken as soon as the calling thread
    /// or any worker finishes.
    avail: Arc<Avail>,
}

impl RunSync {
    fn new(avail: Arc<Avail>) -> Arc<Self> {
        Arc::new(Self {
            active: AtomicUsize::new(0),
            finished: AtomicBool::new(false),
            panic: Mutex::new(None),
            done_lock: Mutex::new(()),
            done_cv: Condvar::new(),
            avail,
        })
    }

    fn mark_finished(&self) {
        if !self.finished.swap(true, Ordering::SeqCst) {
            self.avail.wake_finished();
        }
    }

    fn worker_done(&self) {
        if self.active.fetch_sub(1, Ordering::AcqRel) == 1 {
            let _g = self.done_lock.lock().unwrap_or_else(|e| e.into_inner());
            self.done_cv.notify_all();
        }
    }

    fn wait_all(&self) {
        if self.active.load(Ordering::Acquire) == 0 {
            return;
        }
        let mut g = self.done_lock.lock().unwrap_or_else(|e| e.into_inner());
        while self.active.load(Ordering::Acquire) != 0 {
            g = self.done_cv.wait(g).unwrap_or_else(|e| e.into_inner());
        }
    }
}

#[derive(Clone, Copy)]
struct TaskPtr(*const (dyn Fn() + Sync));

// SAFETY: points to a `Sync` closure on the calling thread's stack, alive for
// the entire `Budget::run` call, which joins the grower and waits for
// `sync.active == 0` before returning.
unsafe impl Send for TaskPtr {}

struct Job {
    task: TaskPtr,
    permit: Permit,
    sync: Arc<RunSync>,
}

struct PoolState {
    queue: VecDeque<Job>,
    idle: usize,
    spawned: usize,
    closing: bool,
}

struct PoolInner {
    max_workers: usize,
    state: Mutex<PoolState>,
    wake: Condvar,
}

struct WorkerPool {
    inner: Arc<PoolInner>,
    threads: Mutex<Vec<JoinHandle<()>>>,
}

impl WorkerPool {
    fn new(max_workers: usize) -> Self {
        Self {
            inner: Arc::new(PoolInner {
                max_workers,
                state: Mutex::new(PoolState {
                    queue: VecDeque::new(),
                    idle: 0,
                    spawned: 0,
                    closing: false,
                }),
                wake: Condvar::new(),
            }),
            threads: Mutex::new(Vec::new()),
        }
    }

    fn dispatch(&self, job: Job) {
        let mut state = self.inner.state.lock().unwrap_or_else(|e| e.into_inner());
        let need_spawn = state.queue.len() >= state.idle && state.spawned < self.inner.max_workers && !state.closing;
        if need_spawn {
            state.spawned += 1;
        }
        state.queue.push_back(job);
        if !need_spawn {
            self.inner.wake.notify_one();
            return;
        }
        drop(state);

        let inner = self.inner.clone();
        match std::thread::Builder::new().name("forge-worker".into()).spawn(move || worker_loop(inner)) {
            Ok(handle) => {
                self.threads.lock().unwrap_or_else(|e| e.into_inner()).push(handle);
            }
            Err(_) => {
                let mut state = self.inner.state.lock().unwrap_or_else(|e| e.into_inner());
                state.spawned -= 1;
                if let Some(job) = state.queue.pop_back() {
                    drop(state);
                    // Drop permit before signaling worker_done.
                    let sync = job.sync;
                    drop(job.permit);
                    sync.worker_done();
                } else {
                    self.inner.wake.notify_one();
                }
            }
        }
    }
}

impl Drop for WorkerPool {
    fn drop(&mut self) {
        {
            let mut state = self.inner.state.lock().unwrap_or_else(|e| e.into_inner());
            state.closing = true;
            self.inner.wake.notify_all();
        }
        let threads = std::mem::take(&mut *self.threads.lock().unwrap_or_else(|e| e.into_inner()));
        for handle in threads {
            let _ = handle.join();
        }
    }
}

fn worker_loop(inner: Arc<PoolInner>) {
    struct WorkerDone<'a> {
        sync: &'a RunSync,
        permit: Option<Permit>,
    }

    impl Drop for WorkerDone<'_> {
        fn drop(&mut self) {
            // Stop the grower before it can re-acquire the released permit.
            self.sync.mark_finished();
            drop(self.permit.take());
            self.sync.worker_done();
        }
    }

    loop {
        let job = {
            let mut state = inner.state.lock().unwrap_or_else(|e| e.into_inner());
            loop {
                if let Some(job) = state.queue.pop_front() {
                    break job;
                }
                if state.closing {
                    return;
                }
                state.idle += 1;
                state = inner.wake.wait(state).unwrap_or_else(|e| e.into_inner());
                state.idle -= 1;
            }
        };
        let Job { task, permit, sync } = job;
        let _done = WorkerDone { sync: &sync, permit: Some(permit) };
        let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            // SAFETY: `Budget::run` waits for `sync.active == 0` before returning.
            unsafe { (*task.0)() };
        }));
        if let Err(payload) = res {
            let mut slot = sync.panic.lock().unwrap_or_else(|e| e.into_inner());
            if slot.is_none() {
                *slot = Some(payload);
            } else {
                drop(slot);
                if let Err(payload) = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| drop(payload))) {
                    // This payload may also panic when dropped. Keep the worker alive.
                    std::mem::forget(payload);
                }
            }
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum PermitStatus {
    Acquired,
    AtCap,
    FifoEmpty,
    ExternalEmpty,
    Surrendered,
}

impl Budget {
    fn new(config: Config) -> Budget {
        let avail = Avail::new();
        let fifo = config.fifo.as_deref().and_then(open_fifo).map(Arc::new);
        let fifo_watcher = fifo.as_ref().and_then(|f| FifoWatcher::new(f.clone(), avail.clone()));
        let pipe = if fifo.is_none() {
            config.pipe.and_then(|fds| Pipe::open(fds, config.cap.saturating_sub(1), avail.clone())).map(Arc::new)
        } else {
            None
        };
        let semaphore = if fifo.is_none() && pipe.is_none() { config.semaphore.as_deref().and_then(Semaphore::open).map(Arc::new) } else { None };
        let cap = if fifo.is_some() || pipe.is_some() || semaphore.is_some() { config.cap } else { config.without_fifo };
        Budget {
            pool: WorkerPool::new(cap.saturating_sub(1)),
            fifo_watcher,
            cap,
            extra: Arc::new(AtomicUsize::new(0)),
            avail,
            fifo,
            pipe,
            semaphore,
            held: Arc::new(Mutex::new(Some(Vec::new()))),
        }
    }

    fn surrender(&self) {
        let tokens = self.held.lock().unwrap_or_else(|e| e.into_inner()).take();
        for token in tokens.unwrap_or_default() {
            give_back(&self.fifo, &self.pipe, &self.semaphore, token);
        }
        if let Some(watcher) = &self.fifo_watcher {
            watcher.close();
        }
        if let Some(pipe) = &self.pipe {
            pipe.close();
        }
        self.avail.notify();
    }

    fn make_permit(&self, token: Option<u8>) -> Permit {
        Permit {
            extra: self.extra.clone(),
            avail: self.avail.clone(),
            fifo: self.fifo.clone(),
            pipe: self.pipe.clone(),
            semaphore: self.semaphore.clone(),
            held: self.held.clone(),
            token,
        }
    }

    /// Does not wait.
    fn try_permit(&self) -> Option<Permit> {
        self.extra.try_update(Ordering::Acquire, Ordering::Relaxed, |n| (n + 1 < self.cap).then_some(n + 1)).ok()?;
        let mut permit = self.make_permit(None);
        let mut held = self.held.lock().unwrap_or_else(|e| e.into_inner());
        let held = held.as_mut()?;
        if let Some(fifo) = &self.fifo {
            let mut f = &**fifo;
            let mut byte = [0];
            match f.read(&mut byte) {
                Ok(1) => permit.token = Some(byte[0]),
                _ => return None,
            }
        } else if let Some(pipe) = &self.pipe {
            permit.token = Some(pipe.take()?);
        } else if let Some(semaphore) = &self.semaphore {
            if !semaphore.take() {
                return None;
            }
            permit.token = Some(0);
        }
        held.extend(permit.token);
        Some(permit)
    }

    /// Acquire up to `want` permits without blocking (single syscall for FIFO).
    fn try_permits(&self, want: usize, out: &mut Vec<Permit>) -> PermitStatus {
        if want == 0 {
            return PermitStatus::AtCap;
        }
        let available = |n| self.cap.saturating_sub(1).saturating_sub(n);
        let Ok(previous) = self.extra.try_update(Ordering::Acquire, Ordering::Relaxed, |n| {
            let take = want.min(available(n));
            (take != 0).then_some(n + take)
        }) else {
            return PermitStatus::AtCap;
        };
        let reserved = want.min(available(previous));
        let first = out.len();
        let mut held = self.held.lock().unwrap_or_else(|e| e.into_inner());
        let Some(held) = held.as_mut() else {
            self.extra.fetch_sub(reserved, Ordering::Release);
            return PermitStatus::Surrendered;
        };
        if let Some(fifo) = &self.fifo {
            let mut buf = [0u8; 64];
            let mut left = reserved;
            let mut got = 0usize;
            let mut f = &**fifo;
            while left > 0 {
                let chunk = left.min(buf.len());
                match f.read(&mut buf[..chunk]) {
                    Ok(0) | Err(_) => break,
                    Ok(n) => {
                        for &tok in &buf[..n] {
                            out.push(self.make_permit(Some(tok)));
                        }
                        got += n;
                        left -= n;
                        if n < chunk {
                            break;
                        }
                    }
                }
            }
            if got < reserved {
                self.extra.fetch_sub(reserved - got, Ordering::Release);
            }
            held.extend(out[first..].iter().filter_map(|permit| permit.token));
            if got > 0 { PermitStatus::Acquired } else { PermitStatus::FifoEmpty }
        } else if let Some(pipe) = &self.pipe {
            let mut got = 0usize;
            for _ in 0..reserved {
                match pipe.take() {
                    Some(tok) => {
                        out.push(self.make_permit(Some(tok)));
                        got += 1;
                    }
                    None => break,
                }
            }
            if got < reserved {
                self.extra.fetch_sub(reserved - got, Ordering::Release);
            }
            held.extend(out[first..].iter().filter_map(|permit| permit.token));
            if got > 0 { PermitStatus::Acquired } else { PermitStatus::ExternalEmpty }
        } else if let Some(semaphore) = &self.semaphore {
            let mut got = 0usize;
            for _ in 0..reserved {
                if semaphore.take() {
                    out.push(self.make_permit(Some(0)));
                    got += 1;
                } else {
                    break;
                }
            }
            if got < reserved {
                self.extra.fetch_sub(reserved - got, Ordering::Release);
            }
            held.extend(out[first..].iter().filter_map(|permit| permit.token));
            if got > 0 { PermitStatus::Acquired } else { PermitStatus::ExternalEmpty }
        } else {
            for _ in 0..reserved {
                out.push(self.make_permit(None));
            }
            held.extend(out[first..].iter().filter_map(|permit| permit.token));
            PermitStatus::Acquired
        }
    }

    /// `f` on a thread of its own, which has its permit until it ends.
    fn try_spawn<T: Send + 'static>(&'static self, f: impl FnOnce() -> T + Send + 'static) -> Option<JoinHandle<T>> {
        let permit = self.try_permit()?;
        std::thread::Builder::new()
            .spawn(move || {
                let _permit = permit;
                f()
            })
            .ok()
    }

    fn join<A: Send, B: Send>(&self, a: impl FnOnce() -> A + Send, b: impl FnOnce() -> B + Send) -> (A, B) {
        let caller = std::thread::current().id();
        let (a, b) = (Mutex::new(Some(a)), Mutex::new(Some(b)));
        let (first, second) = (Mutex::new(None), Mutex::new(None));
        // (No lock is held while `a` or `b` runs.)
        fn take<T>(slot: &Mutex<Option<T>>) -> Option<T> {
            slot.lock().unwrap_or_else(|e| e.into_inner()).take()
        }
        self.run(2, || {
            if std::thread::current().id() == caller
                && let Some(a) = take(&a)
            {
                let result = a();
                *first.lock().unwrap_or_else(|e| e.into_inner()) = Some(result);
            }
            if let Some(b) = take(&b) {
                let result = b();
                *second.lock().unwrap_or_else(|e| e.into_inner()) = Some(result);
            }
        });
        (take(&first).expect("the calling thread ran `a`"), take(&second).expect("some thread ran `b`"))
    }

    fn run(&self, max: usize, worker: impl Fn() + Sync) -> usize {
        let max = max.min(self.cap);
        if max <= 1 {
            worker();
            return 1;
        }
        let sync = RunSync::new(self.avail.clone());
        let started = AtomicUsize::new(1);
        let task_ref: &(dyn Fn() + Sync) = &worker;
        // Erase lifetime for dispatch into the persistent worker pool.
        // SAFETY: `WaitAll` below guarantees `sync.wait_all()` runs before
        // `Budget::run` exits on both normal return and unwind.
        let task_ptr = TaskPtr(unsafe {
            std::mem::transmute::<*const (dyn Fn() + Sync), *const (dyn Fn() + Sync)>(task_ref as *const _)
        });

        let dispatch_permits = |permits: &mut Vec<Permit>| {
            for permit in permits.drain(..) {
                started.fetch_add(1, Ordering::Relaxed);
                sync.active.fetch_add(1, Ordering::AcqRel);
                self.pool.dispatch(Job { task: task_ptr, permit, sync: sync.clone() });
            }
        };

        let want = self.pipe.as_deref().map(Pipe::want);
        let mut permits = Vec::with_capacity(max - 1);
        self.try_permits(max - 1, &mut permits);
        dispatch_permits(&mut permits);

        struct WaitAll<'a>(&'a RunSync);
        impl Drop for WaitAll<'_> {
            fn drop(&mut self) {
                self.0.mark_finished();
                self.0.wait_all();
            }
        }
        struct MarkFinished<'a>(&'a RunSync);
        impl Drop for MarkFinished<'_> {
            fn drop(&mut self) {
                self.0.mark_finished();
            }
        }

        // Declared outside `std::thread::scope` so that if a grower thread is
        // spawned, `scope` joins the grower (after `_mark` signals it) BEFORE
        // `_wait` waits for all dispatched pool workers to finish.
        let _wait = WaitAll(&sync);

        let caller_res = if started.load(Ordering::Relaxed) < max {
            let sync_ref = &sync;
            let started_ref = &started;
            std::thread::scope(|s| {
                s.spawn(move || {
                    let _want = want;
                    let mut more = Vec::new();
                    while !sync_ref.finished.load(Ordering::Acquire) {
                        let cur = started_ref.load(Ordering::Relaxed);
                        if cur >= max {
                            break;
                        }
                        let seen_gen = self.avail.current();
                        let status = self.try_permits(max - cur, &mut more);
                        if !more.is_empty() {
                            for permit in more.drain(..) {
                                started_ref.fetch_add(1, Ordering::Relaxed);
                                sync_ref.active.fetch_add(1, Ordering::AcqRel);
                                self.pool.dispatch(Job { task: task_ptr, permit, sync: sync_ref.clone() });
                            }
                            continue;
                        }
                        let timeout = match status {
                            PermitStatus::Surrendered => break,
                            PermitStatus::Acquired => continue,
                            PermitStatus::AtCap => None,
                            PermitStatus::FifoEmpty => {
                                if self.fifo_watcher.as_ref().is_some_and(FifoWatcher::arm) {
                                    None
                                } else {
                                    Some(POLL)
                                }
                            }
                            PermitStatus::ExternalEmpty => {
                                if self.semaphore.is_some() {
                                    Some(POLL)
                                } else {
                                    None
                                }
                            }
                        };
                        self.avail.wait(seen_gen, sync_ref, timeout);
                    }
                });
                let _mark = MarkFinished(&sync);
                std::panic::catch_unwind(std::panic::AssertUnwindSafe(&worker))
            })
        } else {
            #[cfg(any(target_vendor = "apple", target_os = "linux", target_os = "android"))]
            drop(want);
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(&worker))
        };

        drop(_wait);

        // `WaitAll` has dropped, so all pool workers have finished and released
        // their permits.
        if let Err(payload) = caller_res {
            std::panic::resume_unwind(payload);
        }
        if let Some(payload) = sync.panic.lock().unwrap_or_else(|e| e.into_inner()).take() {
            std::panic::resume_unwind(payload);
        }
        started.load(Ordering::Relaxed)
    }
}

fn budget() -> &'static Budget {
    static BUDGET: OnceLock<Budget> = OnceLock::new();
    BUDGET.get_or_init(|| {
        let cores = std::thread::available_parallelism().map_or(1, |n| n.get());
        Budget::new(configure(|name| std::env::var(name).ok().filter(|v| !v.is_empty()), cores))
    })
}

/// The most threads a pool of this process can have. One: there is no
/// point in preparing work for several.
pub fn limit() -> usize {
    budget().cap
}

/// Runs `worker` on the calling thread and, while the process has threads to
/// spare, on others: at most `max` in all. `worker` takes its work from a
/// queue the threads share and returns when there is none left: the number of
/// threads can be one, and can grow until the calling thread returns from it.
/// Returns how many there were.
pub fn run(max: usize, worker: impl Fn() + Sync) -> usize {
    budget().run(max, worker)
}

/// `one(i)` for every `i` below `n`, in that order. Found `chunk` at a time
/// on the threads the process has to spare, for the module passes that read
/// every function before they decide anything.
pub fn par_map<T: Send>(n: usize, chunk: usize, one: impl Fn(usize) -> T + Sync) -> Vec<T> {
    let threads = limit().min(n / chunk);
    if threads <= 1 {
        return (0..n).map(one).collect();
    }
    let next = AtomicUsize::new(0);
    let parts = Mutex::new(Vec::with_capacity(n.div_ceil(chunk)));
    run(threads, || {
        loop {
            let at = next.fetch_add(chunk, Ordering::Relaxed);
            if at >= n {
                break;
            }
            let part: Vec<T> = (at..n.min(at + chunk)).map(&one).collect();
            parts.lock().unwrap().push((at, part));
        }
    });
    let mut parts = parts.into_inner().unwrap();
    parts.sort_unstable_by_key(|p| p.0);
    parts.into_iter().flat_map(|p| p.1).collect()
}

/// [`par_map`] over the items of `all`, which `one` may change.
pub fn par_map_mut<I: Send, T: Send>(all: &mut [I], chunk: usize, one: impl Fn(usize, &mut I) -> T + Sync) -> Vec<T> {
    let parts: Vec<_> = all.chunks_mut(chunk).map(Mutex::new).collect();
    let found = par_map(parts.len(), 1, |p| {
        let mut part = parts[p].lock().unwrap();
        part.iter_mut().enumerate().map(|(k, x)| one(p * chunk + k, x)).collect::<Vec<T>>()
    });
    found.into_iter().flatten().collect()
}

/// Runs `a` on the calling thread and `b` beside it, on another one, if the
/// process has one to spare before `a` is done. If not, `b` runs after `a`.
pub fn join<A: Send, B: Send>(a: impl FnOnce() -> A + Send, b: impl FnOnce() -> B + Send) -> (A, B) {
    budget().join(a, b)
}

/// Runs `f` ahead, on another thread, if the process has one to spare now.
/// The pools `f` runs count that thread as their calling one.
pub fn try_spawn<T: Send + 'static>(f: impl FnOnce() -> T + Send + 'static) -> Option<JoinHandle<T>> {
    budget().try_spawn(f)
}

/// Gives back every token this process took, and takes no more, whatever its
/// threads go on doing: for a process that is about to end, or to become
/// another program, while pools still run. Nothing else would give them back.
pub fn surrender() {
    budget().surrender();
}

/// [`run`] on exactly `threads` threads: for a caller that was told how many.
pub fn run_exactly(threads: usize, worker: impl Fn() + Sync) {
    std::thread::scope(|s| {
        for _ in 1..threads {
            s.spawn(&worker);
        }
        worker();
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    fn config(vars: &[(&str, &str)]) -> Config {
        configure(|name| vars.iter().find(|(k, _)| *k == name).map(|(_, v)| v.to_string()), 14)
    }

    fn config_for(vars: &[(&str, &str)], windows: bool) -> Config {
        configure_for(|name| vars.iter().find(|(k, _)| *k == name).map(|(_, v)| v.to_string()), 14, windows)
    }

    /// Runs a pool that wants `max` threads for `items` items of some length;
    /// returns (threads used, the most that ran at once).
    fn observe(budget: &Budget, max: usize, items: usize) -> (usize, usize) {
        let (next, active, peak) = (AtomicUsize::new(0), AtomicUsize::new(0), AtomicUsize::new(0));
        let used = budget.run(max, || {
            while next.fetch_add(1, Ordering::Relaxed) < items {
                peak.fetch_max(active.fetch_add(1, Ordering::SeqCst) + 1, Ordering::SeqCst);
                std::thread::sleep(Duration::from_millis(5));
                active.fetch_sub(1, Ordering::SeqCst);
            }
        });
        assert_eq!(budget.extra.load(Ordering::SeqCst), 0, "a permit was not given back");
        (used, peak.into_inner())
    }

    #[test]
    fn cargo_s_pipe_means_its_tokens_and_no_jobserver_every_core() {
        let pipe = |cap| Config { cap, without_fifo: 1, fifo: None, pipe: Some((3, 4)), semaphore: None };
        let one = Config { cap: 1, without_fifo: 1, fifo: None, pipe: None, semaphore: None };
        assert_eq!(config(&[]).cap, 14);
        assert_eq!(config(&[("CARGO_MAKEFLAGS", "-j --jobserver-fds=3,4 --jobserver-auth=3,4")]), pipe(14));
        assert_eq!(config(&[("CARGO_MAKEFLAGS", "-j")]).cap, 1);
        assert_eq!(config(&[("MAKEFLAGS", " -j8 --jobserver-auth=3,4")]), pipe(14));
        // `make` without `-j`.
        assert_eq!(config(&[("MAKEFLAGS", "k")]).cap, 14);
        assert_eq!(config(&[("FORGE_CODEGEN_THREADS", "3")]).cap, 3);
        for flags in ["--jobserver-auth=3,4", "--jobserver-fds=3,4", "-j --jobserver-fds=3,4 --jobserver-auth=3,4"] {
            for name in ["CARGO_MAKEFLAGS", "MAKEFLAGS", "MFLAGS"] {
                assert_eq!(config(&[("FORGE_CODEGEN_THREADS", "3"), (name, flags)]), pipe(3));
                assert_eq!(config(&[("FORGE_NO_JOBSERVER_THREADS", "0"), (name, flags)]), pipe(14));
                // The way back to one thread.
                assert_eq!(config(&[("FORGE_CODEGEN_THREADS", "3"), ("FORGE_NO_JOBSERVER_THREADS", "1"), (name, flags)]), one);
                // On Unix, a Windows semaphore name gives no token; on Windows it selects the semaphore.
                let sem_expected = if cfg!(windows) {
                    Config { cap: 3, without_fifo: 1, fifo: None, pipe: None, semaphore: Some("a_semaphore".into()) }
                } else {
                    Config { cap: 1, without_fifo: 1, fifo: None, pipe: None, semaphore: None }
                };
                assert_eq!(config(&[("FORGE_CODEGEN_THREADS", "3"), (name, "--jobserver-auth=a_semaphore")]), sem_expected);
                // No token, no thread: also when the variable asks for more.
                assert_eq!(config(&[("FORGE_CODEGEN_THREADS", "3"), (name, "--jobserver-auth=")]), one);
            }
        }
        assert_eq!(config(&[("CARGO_MAKEFLAGS", "--jobserver-auth=-1,4")]), one);
        assert_eq!(config(&[("FORGE_CODEGEN_THREADS", "3"), ("CARGO_MAKEFLAGS", "-j")]).cap, 3);
        let fifo = config(&[("FORGE_CODEGEN_THREADS", "3"), ("MAKEFLAGS", "--jobserver-auth=fifo:/x/y")]);
        assert_eq!(fifo, Config { cap: 3, without_fifo: 1, fifo: Some("/x/y".into()), pipe: None, semaphore: None });
        for bad in ["0", "many", "-1"] {
            assert_eq!(config(&[("FORGE_CODEGEN_THREADS", bad), ("CARGO_MAKEFLAGS", "--jobserver-auth=3,4")]), pipe(14));
        }
        let fifo = config(&[("CARGO_MAKEFLAGS", "-j --jobserver-fds=3,4 --jobserver-auth=fifo:/x/y")]);
        assert_eq!(fifo, Config { cap: 14, without_fifo: 1, fifo: Some("/x/y".into()), pipe: None, semaphore: None });
        // Cargo's variable comes before the one of the make that ran it.
        assert_eq!(config(&[("CARGO_MAKEFLAGS", "--jobserver-auth=3,4"), ("MAKEFLAGS", "--jobserver-auth=fifo:/x")]), pipe(14));
        // A FIFO that is not there any more.
        assert_eq!(Budget::new(fifo).cap, 1);
        // Descriptors that are not a pipe.
        assert_eq!(Budget::new(Config { cap: 14, without_fifo: 1, fifo: None, pipe: Some((1_000_000, 1_000_001)), semaphore: None }).cap, 1);
        // A semaphore that does not exist (or on non-Windows).
        assert_eq!(Budget::new(Config { cap: 14, without_fifo: 1, fifo: None, pipe: None, semaphore: Some("forge_ir_nonexistent_sem".into()) }).cap, 1);
    }

    #[test]
    fn windows_semaphore_auth_parsing() {
        let sem = |name: &str, cap| Config { cap, without_fifo: 1, fifo: None, pipe: None, semaphore: Some(name.into()) };
        let one = Config { cap: 1, without_fifo: 1, fifo: None, pipe: None, semaphore: None };

        for flags in [
            "--jobserver-auth=__rust_jobserver_semaphore_1234",
            "--jobserver-fds=__rust_jobserver_semaphore_1234",
            "-j --jobserver-fds=__rust_jobserver_semaphore_1234 --jobserver-auth=__rust_jobserver_semaphore_1234",
        ] {
            for var in ["CARGO_MAKEFLAGS", "MAKEFLAGS", "MFLAGS"] {
                assert_eq!(config_for(&[(var, flags)], true), sem("__rust_jobserver_semaphore_1234", 14));
                assert_eq!(config_for(&[("FORGE_CODEGEN_THREADS", "4"), (var, flags)], true), sem("__rust_jobserver_semaphore_1234", 4));
                assert_eq!(config_for(&[("FORGE_NO_JOBSERVER_THREADS", "0"), (var, flags)], true), sem("__rust_jobserver_semaphore_1234", 14));
                assert_eq!(config_for(&[("FORGE_CODEGEN_THREADS", "4"), ("FORGE_NO_JOBSERVER_THREADS", "1"), (var, flags)], true), one);
                // On non-Windows hosts, a semaphore name never yields extra threads.
                assert_eq!(config_for(&[("FORGE_CODEGEN_THREADS", "4"), (var, flags)], false), one);
            }
        }

        // Last flag wins, matching make semantics.
        assert_eq!(
            config_for(&[("CARGO_MAKEFLAGS", "--jobserver-fds=3,4 --jobserver-auth=gmake_semaphore_99")], true),
            sem("gmake_semaphore_99", 14),
        );

        // Reject empty, NUL-containing, comma-containing, and fifo: values as semaphore names.
        for bad in [
            "--jobserver-auth=",
            "--jobserver-fds=",
            "--jobserver-auth=bad\0sem",
            "--jobserver-auth=a,b",
            "--jobserver-auth=-1,4",
        ] {
            assert_eq!(config_for(&[("FORGE_CODEGEN_THREADS", "4"), ("CARGO_MAKEFLAGS", bad)], true), one, "{bad:?}");
        }
        assert_eq!(
            config_for(&[("CARGO_MAKEFLAGS", "--jobserver-auth=fifo:/tmp/js")], true),
            Config { cap: 14, without_fifo: 1, fifo: Some("/tmp/js".into()), pipe: None, semaphore: None },
        );
        assert_eq!(
            config_for(&[("CARGO_MAKEFLAGS", "--jobserver-auth=3,4")], true),
            Config { cap: 14, without_fifo: 1, fifo: None, pipe: Some((3, 4)), semaphore: None },
        );
    }

    #[test]
    fn a_pool_never_exceeds_the_budget() {
        let budget = Budget::new(Config { cap: 1, without_fifo: 1, fifo: None, pipe: None, semaphore: None });
        assert_eq!(observe(&budget, 14, 4), (1, 1));
        let budget = Budget::new(Config { cap: 3, without_fifo: 3, fifo: None, pipe: None, semaphore: None });
        let (used, peak) = observe(&budget, 14, 30);
        assert_eq!(used, 3);
        assert!(peak <= 3);
        assert_eq!(observe(&budget, 2, 10).0, 2);
    }

    #[test]
    fn join_runs_side_by_side_only_with_a_thread_to_spare() {
        let budget = |cap| Budget::new(Config { cap, without_fifo: cap, fifo: None, pipe: None, semaphore: None });
        let here = || std::thread::current().id();
        // None to spare: one after the other, on this thread.
        let order = Mutex::new(Vec::new());
        let note = |name: &'static str| {
            order.lock().unwrap().push(name);
            here()
        };
        assert_eq!(budget(1).join(|| note("a"), || note("b")), (here(), here()));
        assert_eq!(*order.lock().unwrap(), ["a", "b"]);
        // One to spare: each waits for the other to have started.
        let (two, both) = (budget(2), std::sync::Barrier::new(2));
        let meet = || {
            both.wait();
            here()
        };
        let (a, b) = two.join(meet, meet);
        assert!(a == here() && b != here());
        assert_eq!(two.extra.load(Ordering::SeqCst), 0, "a permit was not given back");
        // What `a` has the process do does not keep `b` waiting for ever.
        assert_eq!(two.join(|| two.join(|| 1, || 2), || 3), ((1, 2), 3));
    }

    #[test]
    fn contending_batch_reservations_cannot_exceed_the_budget() {
        let budget = Budget::new(Config { cap: 2, without_fifo: 2, fifo: None, pipe: None, semaphore: None });
        let barrier = std::sync::Barrier::new(4);
        let acquired = AtomicUsize::new(0);
        std::thread::scope(|scope| {
            let handles: Vec<_> = (0..4).map(|id| {
                let (budget, barrier, acquired) = (&budget, &barrier, &acquired);
                scope.spawn(move || {
                    let mut valid = true;
                    let mut permits = Vec::with_capacity(1);
                    for _ in 0..512 {
                        barrier.wait();
                        budget.try_permits(2, &mut permits);
                        acquired.fetch_add(permits.len(), Ordering::Relaxed);
                        barrier.wait();
                        if id == 0 {
                            valid &= acquired.swap(0, Ordering::Relaxed) == 1;
                            valid &= budget.extra.load(Ordering::Relaxed) == 1;
                        }
                        barrier.wait();
                        permits.clear();
                    }
                    valid
                })
            }).collect();
            for handle in handles {
                assert!(handle.join().unwrap());
            }
        });
        assert_eq!(budget.extra.load(Ordering::Relaxed), 0);
    }

    #[test]
    fn nested_pools_share_the_budget() {
        // The deferred libraries of a link, each compiled by a pool.
        let budget = Budget::new(Config { cap: 4, without_fifo: 4, fifo: None, pipe: None, semaphore: None });
        let (outer, active, peak) = (AtomicUsize::new(0), AtomicUsize::new(0), AtomicUsize::new(0));
        budget.run(4, || {
            while outer.fetch_add(1, Ordering::Relaxed) < 8 {
                let inner = AtomicUsize::new(0);
                budget.run(14, || {
                    while inner.fetch_add(1, Ordering::Relaxed) < 8 {
                        peak.fetch_max(active.fetch_add(1, Ordering::SeqCst) + 1, Ordering::SeqCst);
                        std::thread::sleep(Duration::from_millis(1));
                        active.fetch_sub(1, Ordering::SeqCst);
                    }
                });
            }
        });
        assert!(peak.into_inner() <= 4);
        assert_eq!(budget.extra.load(Ordering::SeqCst), 0);
    }

    #[test]
    fn a_thread_that_runs_ahead_has_a_permit_until_it_ends() {
        let budget = |cap| -> &'static Budget { Box::leak(Box::new(Budget::new(Config { cap, without_fifo: cap, fifo: None, pipe: None, semaphore: None }))) };
        assert!(budget(1).try_spawn(|| ()).is_none());
        let two = budget(2);
        let (go, wait) = std::sync::mpsc::channel::<()>();
        let ahead = two.try_spawn(move || wait.recv().is_ok()).unwrap();
        assert!(two.try_spawn(|| ()).is_none());
        assert_eq!(two.run(8, || std::thread::sleep(Duration::from_millis(10))), 1);
        go.send(()).unwrap();
        assert!(ahead.join().unwrap());
        assert_eq!(two.extra.load(Ordering::SeqCst), 0);
        // Also when it panics.
        assert!(two.try_spawn(|| panic!("as expected")).unwrap().join().is_err());
        assert_eq!(two.extra.load(Ordering::SeqCst), 0);
    }

    #[test]
    fn a_panicking_worker_ends_the_pool() {
        let budget = Budget::new(Config { cap: 3, without_fifo: 3, fifo: None, pipe: None, semaphore: None });
        let first = AtomicUsize::new(0);
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            budget.run(8, || {
                if first.fetch_add(1, Ordering::SeqCst) == 0 {
                    panic!("as expected");
                }
            });
        }));
        assert!(result.is_err());
        assert_eq!(budget.extra.load(Ordering::SeqCst), 0);
    }

    #[test]
    fn a_redundant_panic_payload_cannot_strand_pool_jobs() {
        struct PanicsOnDrop;
        impl Drop for PanicsOnDrop {
            fn drop(&mut self) {
                panic!("panic payload destructor");
            }
        }

        static PANICKING_TASK: &(dyn Fn() + Sync) = &|| std::panic::panic_any(PanicsOnDrop);
        static FOLLOWUP_TASK: &(dyn Fn() + Sync) = &|| {};
        let budget = Budget::new(Config { cap: 3, without_fifo: 3, fifo: None, pipe: None, semaphore: None });
        let sync = RunSync::new(budget.avail.clone());
        *sync.panic.lock().unwrap() = Some(Box::new("first worker panic"));
        sync.active.store(2, Ordering::Relaxed);
        let inner = budget.pool.inner.clone();
        {
            let mut state = inner.state.lock().unwrap();
            for task in [PANICKING_TASK, FOLLOWUP_TASK] {
                state.queue.push_back(Job {
                    task: TaskPtr(task),
                    permit: budget.try_permit().unwrap(),
                    sync: sync.clone(),
                });
            }
            state.closing = true;
        }

        worker_loop(inner);

        assert_eq!(sync.active.load(Ordering::Relaxed), 0);
        assert!(sync.finished.load(Ordering::Relaxed));
        assert_eq!(budget.extra.load(Ordering::Relaxed), 0);
        let first = sync.panic.lock().unwrap().take().unwrap();
        assert_eq!(first.downcast_ref::<&str>(), Some(&"first worker panic"));
    }

    #[cfg(any(target_vendor = "apple", target_os = "linux"))]
    #[test]
    fn fifo_tokens_are_the_extra_threads_and_come_back() {
        let path = std::env::temp_dir().join(format!("forge-ir-threads-{}", std::process::id()));
        let _ = std::fs::remove_file(&path);
        assert!(std::process::Command::new("mkfifo").arg(&path).status().unwrap().success());
        let mut server = open_fifo(&path).unwrap();
        let budget = Budget::new(Config { cap: 14, without_fifo: 1, fifo: Some(path.clone()), pipe: None, semaphore: None });
        // No token (`-j1`): the calling thread does the work.
        assert_eq!(observe(&budget, 8, 4), (1, 1));
        let ahead: &'static Budget = Box::leak(Box::new(Budget::new(Config { cap: 14, without_fifo: 1, fifo: Some(path.clone()), pipe: None, semaphore: None })));
        assert!(ahead.try_spawn(|| ()).is_none());
        server.write_all(b"ab").unwrap();
        let (used, peak) = observe(&budget, 8, 40);
        assert_eq!(used, 3);
        assert!(peak <= 3);
        let mut back = [0; 8];
        assert_eq!(server.read(&mut back).unwrap(), 2);
        back[..2].sort();
        assert_eq!(&back[..2], b"ab");
        // A token that comes while the pool runs.
        let late = std::thread::scope(|s| {
            s.spawn(|| {
                std::thread::sleep(Duration::from_millis(30));
                (&server).write_all(b"c").unwrap();
            });
            observe(&budget, 8, 40)
        });
        assert_eq!(late.0, 2);
        assert_eq!(server.read(&mut back).unwrap(), 1);
        std::fs::remove_file(path).unwrap();
    }


    #[cfg(any(target_vendor = "apple", target_os = "linux"))]
    use std::os::fd::{AsRawFd, FromRawFd, OwnedFd};

    /// A pipe without `O_CLOEXEC`, as cargo makes one: a child process has
    /// it too.
    #[cfg(any(target_vendor = "apple", target_os = "linux"))]
    fn pipe() -> (OwnedFd, OwnedFd) {
        let mut fds = [0; 2];
        // SAFETY: two descriptors into a live array, owned from then on.
        unsafe {
            assert_eq!(libc::pipe(fds.as_mut_ptr()), 0);
            (OwnedFd::from_raw_fd(fds[0]), OwnedFd::from_raw_fd(fds[1]))
        }
    }

    #[cfg(any(target_vendor = "apple", target_os = "linux"))]
    fn write_fd(fd: &OwnedFd, bytes: &[u8]) {
        // SAFETY: a live buffer.
        assert_eq!(unsafe { libc::write(fd.as_raw_fd(), bytes.as_ptr().cast(), bytes.len()) }, bytes.len() as isize);
    }

    /// A pipe jobserver, as cargo makes one; both ends are closed when it is
    /// dropped (after the budgets that use it: declare it before them).
    #[cfg(any(target_vendor = "apple", target_os = "linux"))]
    struct Jobserver {
        read: OwnedFd,
        write: OwnedFd,
    }

    #[cfg(any(target_vendor = "apple", target_os = "linux"))]
    impl Jobserver {
        fn new(tokens: &[u8]) -> Jobserver {
            let (read, write) = pipe();
            write_fd(&write, tokens);
            Jobserver { read, write }
        }

        fn fds(&self) -> (i32, i32) {
            (self.read.as_raw_fd(), self.write.as_raw_fd())
        }

        fn count(&self) -> usize {
            let mut n: libc::c_int = 0;
            // SAFETY: `FIONREAD` into a live `c_int`.
            assert_eq!(unsafe { libc::ioctl(self.read.as_raw_fd(), libc::FIONREAD, &mut n) }, 0);
            n as usize
        }

        /// Takes one token there is.
        fn take(&self) -> u8 {
            let mut byte = 0u8;
            // SAFETY: one byte into a live buffer; the pipe has it.
            assert_eq!(unsafe { libc::read(self.read.as_raw_fd(), (&raw mut byte).cast(), 1) }, 1);
            byte
        }

        /// The tokens in the pipe, sorted; puts them back.
        fn tokens(&self) -> Vec<u8> {
            let mut tokens: Vec<u8> = (0..self.count()).map(|_| self.take()).collect();
            write_fd(&self.write, &tokens);
            tokens.sort();
            tokens
        }
    }

    /// No read pending and every token back: what a process whose pools are
    /// done can end with.
    #[cfg(any(target_vendor = "apple", target_os = "linux"))]
    fn assert_settled(budget: &Budget) {
        if let Some(pipe) = &budget.pipe {
            let state = pipe.shared.lock();
            assert!(!state.busy, "the helper is still reading");
            assert_eq!((state.wanted, state.ready.len(), state.taken), (0, 0, 0));
        }
    }

    /// The tokens in the pipe once the pools of `budget` are done, sorted.
    #[cfg(any(target_vendor = "apple", target_os = "linux"))]
    fn tokens_left(budget: &Budget, jobserver: &Jobserver) -> Vec<u8> {
        assert_settled(budget);
        jobserver.tokens()
    }

    #[cfg(any(target_vendor = "apple", target_os = "linux"))]
    fn pipe_config(fds: (i32, i32), vars: &[(&str, &str)]) -> Config {
        let flags = format!("-j --jobserver-fds={0},{1} --jobserver-auth={0},{1}", fds.0, fds.1);
        let mut vars = vars.to_vec();
        vars.push(("CARGO_MAKEFLAGS", &flags));
        config(&vars)
    }

    #[cfg(any(target_vendor = "apple", target_os = "linux"))]
    #[test]
    fn pipe_tokens_are_the_extra_threads_and_come_back() {
        let jobserver = Jobserver::new(b"abc");
        let budget = Budget::new(pipe_config(jobserver.fds(), &[]));
        assert_eq!(budget.cap, 14);
        let (used, peak) = observe(&budget, 8, 80);
        assert_eq!(used, 4);
        assert!((2..=4).contains(&peak), "{peak}");
        assert_eq!(tokens_left(&budget, &jobserver), b"abc");
        // Again: the helper is still there.
        assert_eq!(observe(&budget, 8, 80).0, 4);
        assert_eq!(tokens_left(&budget, &jobserver), b"abc");
        // `FORGE_CODEGEN_THREADS` still caps the pools.
        let capped = Budget::new(pipe_config(jobserver.fds(), &[("FORGE_CODEGEN_THREADS", "2")]));
        let (used, peak) = observe(&capped, 8, 40);
        assert_eq!(used, 2);
        assert!(peak <= 2);
        assert_eq!(tokens_left(&capped, &jobserver), b"abc");
    }

    /// Budgets on a pipe and on a FIFO that have the tokens `abc`, and what
    /// tells the tokens there.
    #[cfg(any(target_vendor = "apple", target_os = "linux"))]
    fn on_a_pipe_and_a_fifo(name: &str, check: impl Fn(&dyn Fn() -> Budget, &dyn Fn() -> Vec<u8>)) {
        let jobserver = Jobserver::new(b"abc");
        let on_pipe = || Budget::new(Config { cap: 5, without_fifo: 1, fifo: None, pipe: Some(jobserver.fds()), semaphore: None });
        check(&on_pipe, &|| jobserver.tokens());

        let path = std::env::temp_dir().join(format!("forge-ir-{name}-{}", std::process::id()));
        let _ = std::fs::remove_file(&path);
        assert!(std::process::Command::new("mkfifo").arg(&path).status().unwrap().success());
        let server = open_fifo(&path).unwrap();
        (&server).write_all(b"abc").unwrap();
        let on_fifo = || Budget::new(Config { cap: 5, without_fifo: 1, fifo: Some(path.clone()), pipe: None, semaphore: None });
        check(&on_fifo, &|| {
            let mut tokens = vec![0; 8];
            let n = (&server).read(&mut tokens).unwrap_or(0);
            tokens.truncate(n);
            (&server).write_all(&tokens).unwrap();
            tokens.sort();
            tokens
        });
        std::fs::remove_file(path).unwrap();
    }

    #[cfg(any(target_vendor = "apple", target_os = "linux"))]
    #[test]
    fn a_process_that_surrenders_has_no_token_while_its_pools_run() {
        on_a_pipe_and_a_fifo("surrender", |budget, tokens| {
            let budget = budget();
            let (running, over) = (AtomicUsize::new(0), AtomicBool::new(false));
            let (mut had, mut back, mut later) = (vec![b'?'], Vec::new(), 0);
            std::thread::scope(|s| {
                s.spawn(|| {
                    budget.run(8, || {
                        running.fetch_add(1, Ordering::SeqCst);
                        while !over.load(Ordering::SeqCst) {
                            std::thread::sleep(Duration::from_millis(1));
                        }
                    })
                });
                for _ in 0..5000 {
                    if running.load(Ordering::SeqCst) == 4 {
                        had = tokens();
                        break;
                    }
                    std::thread::sleep(Duration::from_millis(1));
                }
                budget.surrender();
                back.push(tokens());
                // Neither that pool, which still wants threads, nor another
                // one takes them again.
                later = budget.run(8, || std::thread::sleep(Duration::from_millis(20)));
                back.push(tokens());
                over.store(true, Ordering::SeqCst);
            });
            back.push(tokens());
            assert_eq!((had, later), (Vec::new(), 1));
            assert_eq!(back, [b"abc", b"abc", b"abc"]);
            assert_eq!(budget.extra.load(Ordering::SeqCst), 0);
            assert!(budget.try_permit().is_none());
        });
    }

    #[cfg(any(target_vendor = "apple", target_os = "linux"))]
    #[test]
    fn no_moment_to_surrender_loses_a_token() {
        on_a_pipe_and_a_fifo("moments", |budget, tokens| {
            for moment in 0..200 {
                let budget = budget();
                let over = AtomicBool::new(false);
                let back = std::thread::scope(|s| {
                    for _ in 0..2 {
                        s.spawn(|| {
                            while !over.load(Ordering::SeqCst) {
                                budget.run(4, || std::thread::sleep(Duration::from_micros(50)));
                            }
                        });
                    }
                    std::thread::sleep(Duration::from_micros(moment * 10));
                    budget.surrender();
                    // The process could be gone now.
                    let back = tokens();
                    over.store(true, Ordering::SeqCst);
                    back
                });
                assert_eq!(back, b"abc", "{moment}");
                assert_eq!(tokens(), b"abc", "{moment}");
            }
        });
    }

    #[cfg(any(target_vendor = "apple", target_os = "linux"))]
    #[test]
    fn only_the_two_ends_of_one_pipe_are_a_jobserver() {
        let (one, other) = (Jobserver::new(b""), Jobserver::new(b""));
        let (read, write) = one.fds();
        let file = File::open(std::env::current_exe().unwrap()).unwrap();
        let open = |fds| Pipe::open(fds, 3, Avail::new()).is_some();
        assert!(open((read, write)));
        assert!(!open((read, other.write.as_raw_fd())), "two pipes");
        assert!(!open((write, read)), "the wrong way round");
        assert!(!open((read, file.as_raw_fd())), "not a pipe");
        // SAFETY: `fcntl` on descriptors the test owns only reports.
        let flags = |fd| unsafe { (libc::fcntl(fd, libc::F_GETFL), libc::fcntl(fd, libc::F_GETFD)) };
        let before = (flags(read), flags(write));
        let pipe = Pipe::open((read, write), 3, Avail::new()).unwrap();
        // The pipe has descriptors of its own, which do not outlive an exec.
        let own = (pipe.shared.read.as_raw_fd(), pipe.shared.write.as_raw_fd());
        assert!(own.0 != read && own.1 != write);
        assert!(flags(own.0).1 & libc::FD_CLOEXEC != 0 && flags(own.1).1 & libc::FD_CLOEXEC != 0);
        drop(pipe);
        // The inherited ones are as they were, and still open.
        assert_eq!((flags(read), flags(write)), before);
        write_fd(&one.write, b"x");
        assert_eq!(one.tokens(), b"x");
    }

    #[cfg(any(target_vendor = "apple", target_os = "linux"))]
    #[test]
    fn concurrent_pools_take_no_more_tokens_than_the_process_has_threads() {
        let jobserver = Jobserver::new(b"abcd");
        // One extra thread for the process, and two pools that want more.
        let budget = Budget::new(pipe_config(jobserver.fds(), &[("FORGE_CODEGEN_THREADS", "2")]));
        let (active, peak, held, done) = (AtomicUsize::new(0), AtomicUsize::new(0), AtomicUsize::new(0), AtomicUsize::new(0));
        let used: usize = std::thread::scope(|s| {
            s.spawn(|| {
                while done.load(Ordering::SeqCst) < 2 {
                    held.fetch_max(4 - jobserver.count(), Ordering::SeqCst);
                    let state = budget.pipe.as_ref().unwrap().shared.lock();
                    held.fetch_max(state.ready.len() + state.taken, Ordering::SeqCst);
                    drop(state);
                    std::thread::sleep(Duration::from_micros(200));
                }
            });
            let pools: Vec<_> = (0..2)
                .map(|_| {
                    s.spawn(|| {
                        let next = AtomicUsize::new(0);
                        let used = budget.run(8, || {
                            while next.fetch_add(1, Ordering::Relaxed) < 30 {
                                peak.fetch_max(active.fetch_add(1, Ordering::SeqCst) + 1, Ordering::SeqCst);
                                std::thread::sleep(Duration::from_millis(3));
                                active.fetch_sub(1, Ordering::SeqCst);
                            }
                        });
                        done.fetch_add(1, Ordering::SeqCst);
                        used
                    })
                })
                .collect();
            pools.into_iter().map(|pool| pool.join().unwrap()).sum()
        });
        assert_eq!(held.into_inner(), 1, "tokens the process held at once");
        assert!(peak.into_inner() <= 3);
        assert!(used >= 3, "the extra thread never ran: {used}");
        assert_eq!(tokens_left(&budget, &jobserver), b"abcd");
    }

    #[cfg(any(target_vendor = "apple", target_os = "linux"))]
    #[test]
    fn an_empty_pipe_never_holds_a_pool_up() {
        let jobserver = Jobserver::new(b"");
        let budget = Budget::new(pipe_config(jobserver.fds(), &[]));
        let started = std::time::Instant::now();
        assert_eq!(observe(&budget, 8, 4), (1, 1));
        assert!(started.elapsed() < Duration::from_millis(500));
        assert!(tokens_left(&budget, &jobserver).is_empty());
        // A token that comes while the pool runs.
        let late = std::thread::scope(|s| {
            s.spawn(|| {
                std::thread::sleep(Duration::from_millis(30));
                write_fd(&jobserver.write, b"x");
            });
            observe(&budget, 8, 40)
        });
        assert_eq!(late.0, 2);
        assert_eq!(tokens_left(&budget, &jobserver), b"x");
        // A pool that ends while the helper waits on the empty pipe: the
        // helper is out of its read when the pool returns, so a token that
        // comes then stays in the pipe.
        let empty = Jobserver::new(b"");
        let budget = Budget::new(pipe_config(empty.fds(), &[]));
        for _ in 0..20 {
            observe(&budget, 8, 1);
            assert_settled(&budget);
            write_fd(&empty.write, b"y");
            std::thread::sleep(Duration::from_millis(1));
            assert_eq!(empty.count(), 1);
            assert_eq!(empty.take(), b'y');
        }
    }

    #[cfg(any(target_vendor = "apple", target_os = "linux"))]
    #[test]
    fn a_panicking_worker_gives_its_pipe_tokens_back() {
        let jobserver = Jobserver::new(b"ab");
        let budget = Budget::new(pipe_config(jobserver.fds(), &[]));
        let (next, active, peak) = (AtomicUsize::new(0), AtomicUsize::new(0), AtomicUsize::new(0));
        let main = std::thread::current().id();
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            budget.run(8, || {
                while next.fetch_add(1, Ordering::SeqCst) < 200 {
                    peak.fetch_max(active.fetch_add(1, Ordering::SeqCst) + 1, Ordering::SeqCst);
                    std::thread::sleep(Duration::from_millis(2));
                    active.fetch_sub(1, Ordering::SeqCst);
                    // A worker with a token of its own.
                    if std::thread::current().id() != main && peak.load(Ordering::SeqCst) == 3 {
                        panic!("as expected");
                    }
                }
            });
        }));
        assert!(result.is_err());
        assert_eq!(peak.into_inner(), 3);
        assert_eq!(budget.extra.load(Ordering::SeqCst), 0);
        assert_eq!(tokens_left(&budget, &jobserver), b"ab");
    }

    #[cfg(any(target_vendor = "apple", target_os = "linux"))]
    #[test]
    fn no_jobserver_threads_means_one_thread_on_a_pipe() {
        let jobserver = Jobserver::new(b"abc");
        let budget = Budget::new(pipe_config(jobserver.fds(), &[("FORGE_NO_JOBSERVER_THREADS", "1")]));
        assert!(budget.pipe.is_none());
        assert_eq!(budget.cap, 1);
        assert_eq!(observe(&budget, 8, 20), (1, 1));
        assert_eq!(tokens_left(&budget, &jobserver), b"abc");
    }

    /// Set in the child process of the test below: its descriptors.
    #[cfg(any(target_vendor = "apple", target_os = "linux"))]
    const CHILD: &str = "FORGE_IR_THREADS_TEST_CHILD";

    /// The child process: a pool whose helper waits in a read of the empty
    /// pipe when the pool ends (its only token is with the extra thread);
    /// then the process tells the parent and ends when the parent, a sibling
    /// that gave a token back meanwhile, says so.
    #[cfg(any(target_vendor = "apple", target_os = "linux"))]
    fn child(fds: &str) {
        let fds: Vec<i32> = fds.split(',').map(|fd| fd.parse().unwrap()).collect();
        let [read, write, status, go] = fds[..] else { panic!("{fds:?}") };
        // SAFETY: the parent made them for this process.
        let (status, go) = unsafe { (OwnedFd::from_raw_fd(status), OwnedFd::from_raw_fd(go)) };
        // As rustc's: never dropped.
        let budget: &'static Budget = Box::leak(Box::new(Budget::new(Config { cap: 14, without_fifo: 1, fifo: None, pipe: Some((read, write)), semaphore: None })));
        let next = AtomicUsize::new(0);
        let used = budget.run(8, || {
            while next.fetch_add(1, Ordering::SeqCst) < 40 {
                std::thread::sleep(Duration::from_millis(5));
            }
        });
        assert_eq!(used, 2);
        assert_settled(budget);
        write_fd(&status, b"d");
        let mut byte = 0u8;
        // SAFETY: one byte into a live buffer.
        assert_eq!(unsafe { libc::read(go.as_raw_fd(), (&raw mut byte).cast(), 1) }, 1);
    }

    #[cfg(any(target_vendor = "apple", target_os = "linux"))]
    #[test]
    fn a_process_whose_pools_are_done_keeps_no_token() {
        if let Ok(fds) = std::env::var(CHILD) {
            return child(&fds);
        }
        let jobserver = Jobserver::new(b"a");
        let ((status_read, status_write), (go_read, go_write)) = (pipe(), pipe());
        // SAFETY: on descriptors the test owns: only the child's ends stay
        // open in the child.
        unsafe {
            assert_eq!(libc::fcntl(status_read.as_raw_fd(), libc::F_SETFD, libc::FD_CLOEXEC), 0);
            assert_eq!(libc::fcntl(go_write.as_raw_fd(), libc::F_SETFD, libc::FD_CLOEXEC), 0);
        }
        let (read, write) = jobserver.fds();
        let name = concat!(module_path!(), "::a_process_whose_pools_are_done_keeps_no_token").split_once("::").unwrap().1;
        let child = std::process::Command::new(std::env::current_exe().unwrap())
            .args([name, "--exact", "--test-threads=1", "--nocapture"])
            .env(CHILD, format!("{read},{write},{},{}", status_write.as_raw_fd(), go_read.as_raw_fd()))
            .stdin(std::process::Stdio::null())
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::piped())
            .spawn()
            .unwrap();
        drop((status_write, go_read));
        /// Kills the child if the test fails before it ends.
        struct Reap(std::process::Child);
        impl Drop for Reap {
            fn drop(&mut self) {
                let _ = self.0.kill();
                let _ = self.0.wait();
            }
        }
        let mut child = Reap(child);
        let deadline = std::time::Instant::now() + Duration::from_secs(30);
        let left = || deadline.saturating_duration_since(std::time::Instant::now()).as_millis() as libc::c_int;
        let mut poll = libc::pollfd { fd: status_read.as_raw_fd(), events: libc::POLLIN, revents: 0 };
        // SAFETY: one valid `pollfd`.
        assert_eq!(unsafe { libc::poll(&mut poll, 1, left()) }, 1, "the child's pool did not end");
        let mut byte = 0u8;
        // SAFETY: one byte into a live buffer.
        let n = unsafe { libc::read(status_read.as_raw_fd(), (&raw mut byte).cast(), 1) };
        let status = if n == 1 {
            // A sibling gives a token back while the child, its pool done,
            // still runs; then the child ends.
            write_fd(&jobserver.write, b"s");
            write_fd(&go_write, b"g");
            loop {
                if let Some(status) = child.0.try_wait().unwrap() {
                    break status;
                }
                assert!(left() > 0, "the child did not end");
                std::thread::sleep(Duration::from_millis(5));
            }
        } else {
            child.0.wait().unwrap()
        };
        let mut output = String::new();
        for pipe in [child.0.stdout.take().map(|o| Box::new(o) as Box<dyn Read>), child.0.stderr.take().map(|e| Box::new(e) as Box<dyn Read>)] {
            pipe.unwrap().read_to_string(&mut output).unwrap();
        }
        assert!(n == 1 && status.success(), "{status}\n{output}");
        assert_eq!(jobserver.tokens(), b"as");
    }

    /// Set in the child processes of the signal tests below: the jobserver's
    /// descriptors.
    #[cfg(any(target_vendor = "apple", target_os = "linux"))]
    const SIGNAL_CHILD: &str = "FORGE_IR_THREADS_TEST_SIGNAL_CHILD";

    /// Runs the test `name` again in a child process that has the pipe of
    /// `jobserver`, with `SIGUSR1` blocked if `block`; kills it after 30 s.
    #[cfg(any(target_vendor = "apple", target_os = "linux"))]
    fn in_child(name: &str, jobserver: &Jobserver, block: bool) {
        use std::os::unix::process::CommandExt;
        let (read, write) = jobserver.fds();
        let mut command = std::process::Command::new(std::env::current_exe().unwrap());
        command
            .args([name, "--exact", "--test-threads=1", "--nocapture"])
            .env(SIGNAL_CHILD, format!("{read},{write}"))
            .stdin(std::process::Stdio::null())
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::piped());
        if block {
            // SAFETY: only `sigemptyset`, `sigaddset` and `sigprocmask`,
            // which are async-signal-safe, between fork and exec.
            unsafe {
                command.pre_exec(|| {
                    let mut set: libc::sigset_t = std::mem::zeroed();
                    libc::sigemptyset(&mut set);
                    libc::sigaddset(&mut set, libc::SIGUSR1);
                    match libc::sigprocmask(libc::SIG_BLOCK, &set, std::ptr::null_mut()) {
                        0 => Ok(()),
                        _ => Err(std::io::Error::last_os_error()),
                    }
                });
            }
        }
        let mut child = command.spawn().unwrap();
        let deadline = std::time::Instant::now() + Duration::from_secs(30);
        let status = loop {
            if let Some(status) = child.try_wait().unwrap() {
                break Some(status);
            }
            if std::time::Instant::now() > deadline {
                let _ = child.kill();
                let _ = child.wait();
                break None;
            }
            std::thread::sleep(Duration::from_millis(5));
        };
        let mut output = String::new();
        for pipe in [child.stdout.take().map(|o| Box::new(o) as Box<dyn Read>), child.stderr.take().map(|e| Box::new(e) as Box<dyn Read>)] {
            pipe.unwrap().read_to_string(&mut output).unwrap();
        }
        assert!(status.is_some_and(|s| s.success()), "{status:?}\n{output}");
    }

    /// The jobserver's descriptors in a child of [`in_child`].
    #[cfg(any(target_vendor = "apple", target_os = "linux"))]
    fn signal_child() -> Option<(i32, i32)> {
        let fds = std::env::var(SIGNAL_CHILD).ok()?;
        let (read, write) = fds.split_once(',').unwrap();
        Some((read.parse().unwrap(), write.parse().unwrap()))
    }

    /// Runs a pool against a single-token pipe jobserver, holding the worker's
    /// token until `Want::drop` has settled the helper so the helper is
    /// guaranteed to be interrupted by `SIGUSR1` rather than woken by the
    /// worker returning its token early.
    #[cfg(any(target_vendor = "apple", target_os = "linux"))]
    fn run_until_helper_interrupted(budget: &Budget) {
        let pipe = budget.pipe.as_ref().expect("pipe jobserver");
        let main = std::thread::current().id();
        let worker_started = AtomicBool::new(false);
        let used = budget.run(8, || {
            if std::thread::current().id() == main {
                loop {
                    let state = pipe.shared.lock();
                    assert!(!state.closed, "the helper closed the pipe");
                    if worker_started.load(Ordering::SeqCst) && state.busy {
                        break;
                    }
                    drop(state);
                    std::thread::sleep(Duration::from_millis(1));
                }
            } else {
                worker_started.store(true, Ordering::SeqCst);
                let mut state = pipe.shared.lock();
                while !state.closed && (state.wanted > 0 || state.busy) {
                    state = pipe.shared.changed.wait(state).unwrap_or_else(|e| e.into_inner());
                }
            }
        });
        assert_eq!(used, 2);
        assert_settled(budget);
    }

    #[cfg(any(target_vendor = "apple", target_os = "linux"))]
    #[test]
    fn an_inherited_blocked_sigusr1_still_interrupts_the_helper() {
        if let Some(fds) = signal_child() {
            // SAFETY: only reports the mask of this thread.
            let blocked = unsafe {
                let mut set: libc::sigset_t = std::mem::zeroed();
                assert_eq!(libc::pthread_sigmask(libc::SIG_BLOCK, std::ptr::null(), &mut set), 0);
                libc::sigismember(&set, libc::SIGUSR1) == 1
            };
            assert!(blocked, "the child did not inherit a blocked SIGUSR1");
            let budget: &'static Budget = Box::leak(Box::new(Budget::new(Config { cap: 14, without_fifo: 1, fifo: None, pipe: Some(fds), semaphore: None })));
            assert!(budget.pipe.is_some());
            // Each pool ends with the helper in a read of the empty pipe: its
            // only token is with the extra thread.
            for _ in 0..5 {
                run_until_helper_interrupted(budget);
            }
            return;
        }
        let jobserver = Jobserver::new(b"a");
        in_child(concat!(module_path!(), "::an_inherited_blocked_sigusr1_still_interrupts_the_helper").split_once("::").unwrap().1, &jobserver, true);
        assert_eq!(jobserver.tokens(), b"a");
    }

    #[cfg(any(target_vendor = "apple", target_os = "linux"))]
    #[test]
    fn a_trusted_sigusr1_handler_drives_the_helper() {
        if let Some(fds) = signal_child() {
            static SIGNALS: AtomicUsize = AtomicUsize::new(0);
            extern "C" fn counted(_: libc::c_int) {
                SIGNALS.fetch_add(1, Ordering::SeqCst);
            }
            // SAFETY: `sigaction` with live structures; the handler only
            // bumps an atomic. Like the one of the `jobserver` crate: it
            // neither restarts reads nor resets itself.
            unsafe {
                let mut action: libc::sigaction = std::mem::zeroed();
                action.sa_sigaction = counted as extern "C" fn(libc::c_int) as libc::sighandler_t;
                libc::sigemptyset(&mut action.sa_mask);
                assert_eq!(libc::sigaction(libc::SIGUSR1, &action, std::ptr::null_mut()), 0);
            }
            trust_existing_sigusr1();
            let budget: &'static Budget = Box::leak(Box::new(Budget::new(Config { cap: 14, without_fifo: 1, fifo: None, pipe: Some(fds), semaphore: None })));
            assert!(budget.pipe.is_some());
            for _ in 0..5 {
                run_until_helper_interrupted(budget);
            }
            // Each pool ended with the helper in a read: the handler, still
            // the one installed above, interrupted it.
            assert!(SIGNALS.load(Ordering::SeqCst) >= 1);
            return;
        }
        let jobserver = Jobserver::new(b"a");
        in_child(concat!(module_path!(), "::a_trusted_sigusr1_handler_drives_the_helper").split_once("::").unwrap().1, &jobserver, false);
        assert_eq!(jobserver.tokens(), b"a");
    }

    #[cfg(any(target_vendor = "apple", target_os = "linux"))]
    #[test]
    fn a_sigusr1_handler_that_resets_itself_never_ends_the_process() {
        if let Some(fds) = signal_child() {
            static SIGNALS: AtomicUsize = AtomicUsize::new(0);
            extern "C" fn once(_: libc::c_int) {
                SIGNALS.fetch_add(1, Ordering::SeqCst);
            }
            // SAFETY: `sigaction` with live structures; the handler only
            // bumps an atomic.
            unsafe {
                let mut action: libc::sigaction = std::mem::zeroed();
                action.sa_sigaction = once as extern "C" fn(libc::c_int) as libc::sighandler_t;
                action.sa_flags = libc::SA_RESETHAND;
                libc::sigemptyset(&mut action.sa_mask);
                assert_eq!(libc::sigaction(libc::SIGUSR1, &action, std::ptr::null_mut()), 0);
            }
            // SAFETY: only reports into a live structure.
            let current = || unsafe {
                let mut cur: libc::sigaction = std::mem::zeroed();
                assert_eq!(libc::sigaction(libc::SIGUSR1, std::ptr::null(), &mut cur), 0);
                cur.sa_sigaction
            };
            // Linux reports `SA_RESETHAND`; macOS does not, and there a
            // handler this crate did not install is not trusted: no helper,
            // so never a signal either way.
            let budget: &'static Budget = Box::leak(Box::new(Budget::new(Config { cap: 14, without_fifo: 1, fifo: None, pipe: Some(fds), semaphore: None })));
            assert!(budget.pipe.is_none(), "a helper that a second SIGUSR1 would kill the process for");
            assert_eq!(budget.cap, 1);
            for _ in 0..5 {
                assert_eq!(observe(budget, 8, 20), (1, 1));
            }
            assert_eq!(SIGNALS.load(Ordering::SeqCst), 0);
            // Nothing sent it a signal: the handler is still there.
            assert_eq!(current(), once as extern "C" fn(libc::c_int) as libc::sighandler_t);
            return;
        }
        let jobserver = Jobserver::new(b"abc");
        in_child(concat!(module_path!(), "::a_sigusr1_handler_that_resets_itself_never_ends_the_process").split_once("::").unwrap().1, &jobserver, false);
        assert_eq!(jobserver.tokens(), b"abc");
    }

    #[cfg(any(target_vendor = "apple", target_os = "linux"))]
    #[test]
    fn a_sigusr1_handler_replaced_after_init_is_never_signalled() {
        if let Some(fds) = signal_child() {
            static SIGNALS: AtomicUsize = AtomicUsize::new(0);
            extern "C" fn replacement(_: libc::c_int) {
                SIGNALS.fetch_add(1, Ordering::SeqCst);
            }
            // SAFETY: only reports into a live structure.
            let current = || unsafe {
                let mut cur: libc::sigaction = std::mem::zeroed();
                assert_eq!(libc::sigaction(libc::SIGUSR1, std::ptr::null(), &mut cur), 0);
                cur.sa_sigaction
            };
            // No handler yet: this crate installs its own and drives the
            // helper with it. The pipe is empty, so every pool ends with the
            // helper in a read.
            let budget: &'static Budget = Box::leak(Box::new(Budget::new(Config { cap: 14, without_fifo: 1, fifo: None, pipe: Some(fds), semaphore: None })));
            let pipe = budget.pipe.as_ref().expect("no helper with this crate's own handler");
            let pool = || {
                let next = AtomicUsize::new(0);
                budget.run(8, || {
                    while next.fetch_add(1, Ordering::SeqCst) < 20 {
                        std::thread::sleep(Duration::from_millis(2));
                    }
                })
            };
            assert_eq!(pool(), 1);
            assert_settled(budget);
            // Something else then installs a handler that resets itself:
            // macOS does not report `SA_RESETHAND`, so only that it is not
            // the accepted one keeps a second signal from ending the process.
            // SAFETY: `sigaction` with live structures; the handler only
            // bumps an atomic.
            let replaced = unsafe {
                let mut action: libc::sigaction = std::mem::zeroed();
                action.sa_sigaction = replacement as extern "C" fn(libc::c_int) as libc::sighandler_t;
                action.sa_flags = libc::SA_RESETHAND;
                libc::sigemptyset(&mut action.sa_mask);
                assert_eq!(libc::sigaction(libc::SIGUSR1, &action, std::ptr::null_mut()), 0);
                action.sa_sigaction
            };
            for _ in 0..5 {
                assert_eq!(pool(), 1);
            }
            assert_eq!(SIGNALS.load(Ordering::SeqCst), 0);
            assert_eq!(current(), replaced, "the replacement handler ran and reset itself");
            // The helper was left in its read, and reads no more after it.
            let state = pipe.shared.lock();
            assert!(state.closed && state.busy);
            assert_eq!((state.wanted, state.ready.len(), state.taken), (0, 0, 0));
            return;
        }
        let jobserver = Jobserver::new(b"");
        in_child(concat!(module_path!(), "::a_sigusr1_handler_replaced_after_init_is_never_signalled").split_once("::").unwrap().1, &jobserver, false);
        assert_eq!(jobserver.tokens(), b"");
    }

    #[cfg(windows)]
    const WAIT_TIMEOUT: u32 = 0x0000_0102;

    #[cfg(windows)]
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn CreateSemaphoreW(
            lpSemaphoreAttributes: *mut std::ffi::c_void,
            lInitialCount: i32,
            lMaximumCount: i32,
            lpName: *const u16,
        ) -> win32::Handle;
    }

    /// A Windows named-semaphore jobserver owned by a test; closed on drop.
    #[cfg(windows)]
    struct WinJobserver {
        name: String,
        handle: win32::Handle,
    }

    // SAFETY: A Win32 semaphore HANDLE is kernel-synchronized and safe to wait
    // on and release concurrently across threads.
    #[cfg(windows)]
    unsafe impl Send for WinJobserver {}
    #[cfg(windows)]
    unsafe impl Sync for WinJobserver {}

    #[cfg(windows)]
    impl WinJobserver {
        fn new(initial: i32, max: i32) -> Self {
            static NEXT: AtomicUsize = AtomicUsize::new(0);
            let id = NEXT.fetch_add(1, Ordering::Relaxed);
            let name = format!("forge_ir_threads_test_{}_{}", std::process::id(), id);
            let wide: Vec<u16> = name.encode_utf16().chain(std::iter::once(0)).collect();
            // SAFETY: `wide` is a valid NUL-terminated UTF-16 string; null
            // security attributes use default process security.
            let handle = unsafe { CreateSemaphoreW(std::ptr::null_mut(), initial, max, wide.as_ptr()) };
            assert!(!handle.is_null(), "CreateSemaphoreW failed");
            Self { name, handle }
        }

        fn release(&self, count: i32) {
            // SAFETY: `self.handle` is a valid semaphore handle owned by this test.
            assert_ne!(unsafe { win32::ReleaseSemaphore(self.handle, count, std::ptr::null_mut()) }, 0);
        }

        /// Verifies the semaphore holds exactly `expected` tokens by acquiring
        /// `expected` tokens without blocking, confirming the next wait times
        /// out with `WAIT_TIMEOUT`, and releasing all `expected` tokens back.
        fn assert_count(&self, expected: usize) {
            for i in 0..expected {
                // SAFETY: `self.handle` is a valid semaphore handle owned by this test.
                let r = unsafe { win32::WaitForSingleObject(self.handle, 0) };
                assert_eq!(r, win32::WAIT_OBJECT_0, "expected token {i} of {expected}, got {r:#x}");
            }
            // SAFETY: `self.handle` is a valid semaphore handle owned by this test.
            let extra = unsafe { win32::WaitForSingleObject(self.handle, 0) };
            if expected > 0 {
                self.release(expected as i32);
            }
            assert_eq!(extra, WAIT_TIMEOUT, "semaphore held more than {expected} tokens (got {extra:#x})");
        }
    }

    #[cfg(windows)]
    impl Drop for WinJobserver {
        fn drop(&mut self) {
            // SAFETY: `self.handle` is owned by this `WinJobserver` and closed once here.
            unsafe {
                win32::CloseHandle(self.handle);
            }
        }
    }

    #[cfg(windows)]
    fn sem_config(name: &str, vars: &[(&str, &str)]) -> Config {
        let flags = format!("-j --jobserver-auth={name}");
        let mut vars = vars.to_vec();
        vars.push(("CARGO_MAKEFLAGS", &flags));
        config(&vars)
    }

    #[cfg(windows)]
    #[test]
    fn semaphore_tokens_are_the_extra_threads_and_come_back() {
        let jobserver = WinJobserver::new(0, 8);
        let budget = Budget::new(sem_config(&jobserver.name, &[]));
        assert!(budget.semaphore.is_some());
        assert_eq!(budget.cap, 14);
        // No token (`-j1`): the calling thread does the work.
        assert_eq!(observe(&budget, 8, 4), (1, 1));
        jobserver.assert_count(0);
        // Release 2 tokens: caller + 2 tokens = at most 3 concurrent threads.
        jobserver.release(2);
        let (used, peak) = observe(&budget, 8, 40);
        assert_eq!(used, 3);
        assert!(peak <= 3, "peak {peak} exceeded caller + 2 tokens");
        jobserver.assert_count(2);
        // `FORGE_CODEGEN_THREADS` still caps the pool.
        let capped = Budget::new(sem_config(&jobserver.name, &[("FORGE_CODEGEN_THREADS", "2")]));
        let (used, peak) = observe(&capped, 8, 40);
        assert_eq!(used, 2);
        assert!(peak <= 2, "peak {peak} exceeded cap 2");
        jobserver.assert_count(2);
        // `FORGE_NO_JOBSERVER_THREADS=1` disables extra threads.
        let disabled = Budget::new(sem_config(&jobserver.name, &[("FORGE_NO_JOBSERVER_THREADS", "1")]));
        assert!(disabled.semaphore.is_none());
        assert_eq!(disabled.cap, 1);
        assert_eq!(observe(&disabled, 8, 20), (1, 1));
        jobserver.assert_count(2);
        // A token arriving while the pool runs grows the pool via polling.
        let late_js = WinJobserver::new(0, 4);
        let late_budget = Budget::new(sem_config(&late_js.name, &[]));
        let (used, peak) = std::thread::scope(|s| {
            s.spawn(|| {
                std::thread::sleep(Duration::from_millis(30));
                late_js.release(1);
            });
            observe(&late_budget, 8, 40)
        });
        assert_eq!(used, 2);
        assert!(peak <= 2);
        late_js.assert_count(1);
        // Opening a missing or invalid semaphore name fails gracefully to 1 thread.
        assert!(Semaphore::open("").is_none());
        assert!(Semaphore::open("bad\0name").is_none());
        let missing = Budget::new(sem_config("forge_ir_nonexistent_sem_xyz", &[]));
        assert!(missing.semaphore.is_none());
        assert_eq!(missing.cap, 1);
        assert_eq!(observe(&missing, 8, 4), (1, 1));
    }

    #[cfg(windows)]
    #[test]
    fn a_panicking_worker_gives_its_semaphore_tokens_back() {
        let jobserver = WinJobserver::new(2, 2);
        let budget = Budget::new(sem_config(&jobserver.name, &[]));
        assert!(budget.semaphore.is_some());
        let (next, active, peak) = (AtomicUsize::new(0), AtomicUsize::new(0), AtomicUsize::new(0));
        let main = std::thread::current().id();
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            budget.run(8, || {
                while next.fetch_add(1, Ordering::SeqCst) < 200 {
                    peak.fetch_max(active.fetch_add(1, Ordering::SeqCst) + 1, Ordering::SeqCst);
                    std::thread::sleep(Duration::from_millis(2));
                    active.fetch_sub(1, Ordering::SeqCst);
                    // A worker holding a semaphore token panics.
                    if std::thread::current().id() != main && peak.load(Ordering::SeqCst) == 3 {
                        panic!("as expected");
                    }
                }
            });
        }));
        assert!(result.is_err());
        assert_eq!(peak.into_inner(), 3);
        assert_eq!(budget.extra.load(Ordering::SeqCst), 0);
        jobserver.assert_count(2);
    }

    #[test]
    fn event_driven_wakeup_acquires_released_permit_without_polling() {
        // Without a jobserver, releasing a permit must wake a waiting pool's
        // grower via condvar rather than sleeping for the polling interval.
        let budget = Budget::new(Config { cap: 2, without_fifo: 2, fifo: None, pipe: None, semaphore: None });
        let permit = budget.try_permit().unwrap();
        let started_pool = std::sync::Barrier::new(2);
        let worker_joined = Arc::new(AtomicBool::new(false));
        let main_id = std::thread::current().id();
        let (done_tx, done_rx) = std::sync::mpsc::channel::<std::time::Instant>();
        let used = std::thread::scope(|s| {
            let worker_joined_ref = &worker_joined;
            let budget_ref = &budget;
            let bar = &started_pool;
            s.spawn(move || {
                bar.wait();
                std::thread::sleep(Duration::from_millis(1));
                let released_at = std::time::Instant::now();
                drop(permit);
                let _ = done_tx.send(released_at);
                // Ensure the test cannot hang even under extreme scheduler delay.
                let deadline = std::time::Instant::now() + Duration::from_secs(2);
                while !worker_joined_ref.load(Ordering::Acquire) && std::time::Instant::now() < deadline {
                    std::thread::yield_now();
                }
            });
            budget_ref.run(2, || {
                if std::thread::current().id() == main_id {
                    bar.wait();
                    let deadline = std::time::Instant::now() + Duration::from_secs(2);
                    while !worker_joined_ref.load(Ordering::Acquire) && std::time::Instant::now() < deadline {
                        std::thread::yield_now();
                    }
                } else {
                    worker_joined_ref.store(true, Ordering::Release);
                }
            })
        });
        let released_at = done_rx.recv().unwrap();
        assert_eq!(used, 2);
        assert!(worker_joined.load(Ordering::Acquire));
        assert!(released_at.elapsed() < Duration::from_secs(1));
        assert_eq!(budget.extra.load(Ordering::SeqCst), 0);
    }

    #[cfg(any(target_vendor = "apple", target_os = "linux"))]
    #[test]
    fn pipe_and_fifo_wake_grower_immediately_on_late_token() {
        // Pipe jobserver: token written after the pool starts wakes the grower
        // via condvar instead of waiting for a fixed polling sleep.
        let jobserver = Jobserver::new(b"");
        let budget = Budget::new(pipe_config(jobserver.fds(), &[]));
        let worker_joined = AtomicBool::new(false);
        let main_id = std::thread::current().id();
        let bar = std::sync::Barrier::new(2);
        let (tx, rx) = std::sync::mpsc::channel();
        let used = std::thread::scope(|s| {
            s.spawn(|| {
                bar.wait();
                std::thread::sleep(Duration::from_millis(1));
                let sent = std::time::Instant::now();
                write_fd(&jobserver.write, b"t");
                tx.send(sent).unwrap();
            });
            budget.run(4, || {
                if std::thread::current().id() == main_id {
                    bar.wait();
                    let deadline = std::time::Instant::now() + Duration::from_secs(2);
                    while !worker_joined.load(Ordering::Acquire) && std::time::Instant::now() < deadline {
                        std::thread::yield_now();
                    }
                } else {
                    worker_joined.store(true, Ordering::Release);
                }
            })
        });
        let _ = rx.recv().unwrap();
        assert_eq!(used, 2);
        assert!(worker_joined.load(Ordering::Acquire));
        assert_eq!(tokens_left(&budget, &jobserver), b"t");

        // FIFO jobserver: token written to an empty FIFO wakes the FifoWatcher
        // via poll(2) and dispatches a worker without polling sleeps.
        let path = std::env::temp_dir().join(format!("forge-ir-fifo-wake-{}", std::process::id()));
        let _ = std::fs::remove_file(&path);
        assert!(std::process::Command::new("mkfifo").arg(&path).status().unwrap().success());
        let server = open_fifo(&path).unwrap();
        let budget = Budget::new(Config { cap: 4, without_fifo: 1, fifo: Some(path.clone()), pipe: None, semaphore: None });
        let worker_joined = AtomicBool::new(false);
        let bar = std::sync::Barrier::new(2);
        let used = std::thread::scope(|s| {
            s.spawn(|| {
                bar.wait();
                std::thread::sleep(Duration::from_millis(1));
                (&server).write_all(b"k").unwrap();
            });
            budget.run(4, || {
                if std::thread::current().id() == main_id {
                    bar.wait();
                    let deadline = std::time::Instant::now() + Duration::from_secs(2);
                    while !worker_joined.load(Ordering::Acquire) && std::time::Instant::now() < deadline {
                        std::thread::yield_now();
                    }
                } else {
                    worker_joined.store(true, Ordering::Release);
                }
            })
        });
        assert_eq!(used, 2);
        assert!(worker_joined.load(Ordering::Acquire));
        let mut back = [0u8; 4];
        assert_eq!((&server).read(&mut back).unwrap(), 1);
        assert_eq!(back[0], b'k');
        drop(budget);
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn parallel_maps_keep_the_order() {
        for n in [0, 1, 7, 8, 9, 1000] {
            for chunk in [1, 8, 64] {
                assert_eq!(par_map(n, chunk, |i| i * 3), (0..n).map(|i| i * 3).collect::<Vec<_>>(), "{n} by {chunk}");
                let mut all: Vec<usize> = (0..n).collect();
                let before = par_map_mut(&mut all, chunk, |i, x| {
                    *x += 1;
                    (i, *x)
                });
                assert_eq!(before, (0..n).map(|i| (i, i + 1)).collect::<Vec<_>>(), "{n} by {chunk}");
                assert_eq!(all, (1..=n).collect::<Vec<_>>(), "{n} by {chunk}");
            }
        }
    }
}
