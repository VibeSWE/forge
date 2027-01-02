//! One CPU budget for every `forge` build of the machine.
//!
//! Cargo's jobserver bounds one build. Several builds at once (worktrees,
//! agents) would each use every core, so each rustc the wrapper starts also
//! holds one of the machine's slots: the files
//! `$FORGE_HOME/scheduler/slots/<n>`, locked while the slot is held. The
//! kernel drops the lock of processes that die, however they die: a slot
//! cannot leak, and needs no cleanup. (The process ids in the file are only
//! meaningful while the file is locked.)
//!
//! The compiler that uses a slot holds it too: it inherits the locked
//! descriptors, so that a wrapper killed without its rustc does not free a
//! slot that is in use. (Windows does not share locks with children: there,
//! the compiler is in a job that ends with its wrapper, and cargo in one that
//! ends with the front-end.)
//!
//! A build uses the first `slots` files, as many as its power mode gives the
//! machine (`power.rs`). They are taken from the last one down, so that a
//! `max` build leaves the first ones to an `eco` build while it can.
//!
//! ## Threads of one rustc
//!
//! rustc takes a jobserver token per extra thread (parallel front-end,
//! codegen workers), and so do Forge's pools (`forge_ir::threads`). Cargo's
//! tokens are per build, so the wrapper gives rustc a jobserver of its own:
//! a FIFO whose tokens are machine slots the wrapper took for it
//! ([`Broker`]). Slots are added while rustc uses the ones it has, and taken
//! back when another rustc waits for its first. The slots of one build,
//! first and extra ones, are also bounded by its `-j`: a second set of files
//! in the build's own directory, `$FORGE_HOME/scheduler/builds/<id>`, which
//! the front-end removes (or the next one, if it could not). Whoever uses the
//! directory (the front-end, cargo, a wrapper, its rustc) holds a shared lock
//! on its `owner` file, and it is only removed under an exclusive one.
//!
//! Under a jobserver from outside (`make -j`), rustc keeps that one: its
//! threads are the ones that jobserver has tokens for.
//!
//! Anything that fails here costs the scheduling, not the build.

// What only the brokers use.
#![cfg_attr(not(any(target_vendor = "apple", target_os = "linux", target_os = "android")), allow(dead_code))]

use std::fs::{self, File, TryLockError};
use std::io::{self, Seek, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, ExitStatus};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

const DIR: &str = "__FORGE_SCHEDULER";
const SLOTS: &str = "__FORGE_SCHEDULER_SLOTS";
const BUILD: &str = "__FORGE_SCHEDULER_BUILD";
const JOBS: &str = "__FORGE_SCHEDULER_JOBS";
/// Set when cargo uses a jobserver from outside.
const JOBSERVER: &str = "__FORGE_SCHEDULER_JOBSERVER";
/// Set for what runs inside a rustc that holds a slot: a build started from
/// a proc-macro would wait for slots its own rustc holds.
const HELD: &str = "__FORGE_SCHEDULER_HELD";

/// How long a wrapper sleeps between two attempts at first, and at most.
const WAIT: (Duration, Duration) = (Duration::from_millis(1), Duration::from_millis(20));
/// How long it waits before it looks at who holds the slots.
const SUSPICION: Duration = Duration::from_secs(3);

/// Opens a lock or state file of the scheduler, created if missing. A new
/// one is private to its owner (`0600` on Unix): no other account may lock a
/// slot, which builds would wait for, or rewrite the memory table.
fn open(path: &Path) -> io::Result<File> {
    let mut options = File::options();
    options.create(true).truncate(false).read(true).write(true);
    #[cfg(unix)]
    std::os::unix::fs::OpenOptionsExt::mode(&mut options, 0o600);
    options.open(path)
}

/// Replaces the content of the scheduler's file `path`, created private
/// like the ones [`open`] creates.
fn write_private(path: &Path, data: &[u8]) -> io::Result<()> {
    let mut options = File::options();
    options.create(true).truncate(true).write(true);
    #[cfg(unix)]
    std::os::unix::fs::OpenOptionsExt::mode(&mut options, 0o600);
    options.open(path)?.write_all(data)
}

/// Creates the scheduler's directory `root` private to its owner (`0700`),
/// and `$FORGE_HOME` above it the same way when it is missing. An existing
/// `$FORGE_HOME` keeps its mode: it is the user's. The scheduler's own
/// directory, which earlier versions created `0755`, is made `0700` again
/// when it is the user's: its files were created readable by everybody, and
/// whoever can open a slot file can lock it.
fn create_root(root: &Path) -> io::Result<()> {
    crate::store::create_private_dir_all(root)?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::{MetadataExt, OpenOptionsExt, PermissionsExt};
        if let Ok(dir) = File::options().read(true).custom_flags(libc::O_DIRECTORY | libc::O_NOFOLLOW).open(root)
            && let Ok(md) = dir.metadata()
            // SAFETY: `geteuid` cannot fail.
            && md.uid() == unsafe { libc::geteuid() }
            && md.mode() & 0o077 != 0
        {
            let _ = dir.set_permissions(fs::Permissions::from_mode(0o700));
        }
    }
    Ok(())
}

/// `Ok(false)`: somebody else has it.
fn try_lock(file: &File) -> io::Result<bool> {
    match file.try_lock() {
        Ok(()) => Ok(true),
        Err(TryLockError::WouldBlock) => Ok(false),
        Err(TryLockError::Error(e)) => Err(e),
    }
}

/// Is the file locked by somebody?
fn is_locked(path: &Path) -> bool {
    open(path).is_ok_and(|f| match try_lock(&f) {
        Ok(true) => f.unlock().is_err(),
        other => other.is_ok(),
    })
}

/// Lets the programs this process starts from now on have `file`, and with it
/// the locks on it (they belong to the open file, not to the process). On
/// purpose, rustc's linker too: it uses the slot's CPU until the link is done.
#[cfg(unix)]
pub(crate) fn share_with_children(file: &File) {
    use std::os::fd::AsRawFd;
    // SAFETY: a descriptor of ours. (A failure only costs the sharing.)
    unsafe { libc::fcntl(file.as_raw_fd(), libc::F_SETFD, 0) };
}

#[cfg(not(unix))]
fn share_with_children(_: &File) {}

/// An open lock file.
#[derive(Debug)]
struct Handle {
    file: File,
    /// Locked by this process, through this handle: locking it again would
    /// succeed.
    held: AtomicBool,
}

impl Handle {
    fn new(file: File) -> Arc<Handle> {
        Arc::new(Handle { file, held: AtomicBool::new(false) })
    }

    fn try_lock(self: &Arc<Handle>) -> io::Result<Option<Slot>> {
        if self.held.swap(true, Ordering::Acquire) {
            return Ok(None);
        }
        match try_lock(&self.file) {
            Ok(true) => Ok(Some(Slot(self.clone()))),
            other => {
                self.held.store(false, Ordering::Release);
                other.map(|_| None)
            }
        }
    }

    fn lock_shared(self: &Arc<Handle>) -> io::Result<Slot> {
        self.file.lock_shared()?;
        self.held.store(true, Ordering::Relaxed);
        Ok(Slot(self.clone()))
    }
}

/// A lock. Held until dropped, or until this process and those that share
/// the file end.
#[derive(Debug)]
struct Slot(Arc<Handle>);

impl Slot {
    /// Notes another process that holds it.
    fn note(&self, pid: u32) {
        let _ = writeln!(&self.0.file, "{pid}");
    }
}

impl Drop for Slot {
    fn drop(&mut self) {
        // Closing the file is not enough while another process has a copy
        // of the descriptor: one that is being started, or one a compiler
        // left behind.
        let _ = self.0.file.unlock();
        self.0.held.store(false, Ordering::Release);
    }
}

fn is_fd_limit(err: &io::Error) -> bool {
    #[cfg(unix)]
    {
        matches!(err.raw_os_error(), Some(libc::EMFILE | libc::ENFILE))
    }
    #[cfg(not(unix))]
    {
        let _ = err;
        false
    }
}

/// A set of `n` locks: the files `0..n` of a directory.
#[derive(Clone, Debug)]
struct Pool {
    dir: PathBuf,
    n: usize,
    /// The files to use, if they have to be these open ones.
    open: Option<Arc<[Arc<Handle>]>>,
}

impl Pool {
    fn new(dir: PathBuf, n: usize) -> Pool {
        Pool { dir, n: n.max(1), open: None }
    }

    fn handle(&self, k: usize) -> io::Result<Arc<Handle>> {
        Ok(Handle::new(open(&self.dir.join(k.to_string()))?))
    }

    /// The same files, kept open so children can inherit their locks.
    /// If opening hits the process open-file limit, degrades gracefully to the
    /// slots already opened (leaving descriptor headroom for the broker FIFO
    /// and child spawn).
    fn kept_open(&self) -> io::Result<Pool> {
        const HEADROOM: usize = 32;
        let mut open = Vec::with_capacity(self.n);
        for k in (0..self.n).rev() {
            match self.handle(k) {
                Ok(h) => open.push(h),
                Err(e) if is_fd_limit(&e) && open.len() > HEADROOM => {
                    open.truncate(open.len() - HEADROOM);
                    break;
                }
                Err(e) => return Err(e),
            }
        }
        Ok(Pool { open: Some(open.into()), ..self.clone() })
    }

    /// Does not wait.
    fn try_acquire(&self) -> io::Result<Option<Slot>> {
        let count = self.open.as_ref().map_or(self.n, |open| open.len());
        for i in 0..count {
            let handle = match &self.open {
                Some(open) => open[i].clone(),
                None => self.handle(self.n - 1 - i)?,
            };
            if let Some(slot) = handle.try_lock()? {
                // Whatever a dead holder left is overwritten.
                let file = &mut &handle.file;
                let _ = file.set_len(0).and_then(|()| file.rewind());
                slot.note(std::process::id());
                return Ok(Some(slot));
            }
        }
        Ok(None)
    }

    /// The processes that hold slots.
    fn holders(&self) -> Vec<u32> {
        (0..self.n)
            .map(|k| self.dir.join(k.to_string()))
            .filter(|path| is_locked(path))
            .filter_map(|path| fs::read_to_string(path).ok())
            .flat_map(|pids| pids.split_whitespace().filter_map(|pid| pid.parse().ok()).collect::<Vec<_>>())
            .collect()
    }
}

/// The right to run one thread.
#[derive(Debug)]
pub struct Permit {
    build: Option<Slot>,
    machine: Slot,
}

#[derive(Clone, Debug)]
pub struct Scheduler {
    root: PathBuf,
    machine: Pool,
    build: Option<Pool>,
    /// Kept open by brokers so [`Scheduler::contended`] probes `flock` without
    /// `open`/`close` syscalls on every tick. Never shared with child processes.
    waiting: Option<Arc<File>>,
}

impl Scheduler {
    fn new(root: &Path, slots: usize, build: Option<(&Path, usize)>) -> Scheduler {
        Scheduler {
            root: root.into(),
            machine: Pool::new(root.join("slots"), slots),
            build: build.filter(|(dir, _)| dir.is_dir()).map(|(dir, n)| Pool::new(dir.into(), n)),
            waiting: None,
        }
    }

    /// The same, with the files of the slots open.
    fn kept_open(&self) -> io::Result<Scheduler> {
        let waiting = open(&self.root.join("waiting")).ok().map(Arc::new);
        Ok(Scheduler {
            root: self.root.clone(),
            machine: self.machine.kept_open()?,
            build: self.build.as_ref().map(Pool::kept_open).transpose()?,
            waiting,
        })
    }

    fn share_with_children(&self) {
        for handle in [Some(&self.machine), self.build.as_ref()].into_iter().flatten().filter_map(|pool| pool.open.as_ref()).flat_map(|open| open.iter()) {
            share_with_children(&handle.file);
        }
    }

    /// The scheduler the front-end set up for this build, and the lock that
    /// keeps the build's directory.
    fn from_env() -> Option<(Scheduler, Option<Slot>)> {
        if std::env::var_os(HELD).is_some() {
            return None;
        }
        let number = |name: &str| std::env::var(name).ok()?.parse().ok();
        let build = std::env::var_os(BUILD).map(PathBuf::from).zip(number(JOBS));
        let alive = build.as_ref().and_then(|(dir, _)| keep(dir));
        let build = build.as_ref().filter(|_| alive.is_some()).map(|(dir, n)| (dir.as_path(), *n));
        Some((Scheduler::new(Path::new(&std::env::var_os(DIR)?), number(SLOTS)?, build), alive))
    }

    /// Does not wait.
    fn try_acquire(&self) -> io::Result<Option<Permit>> {
        let build = match &self.build {
            Some(pool) => match pool.try_acquire()? {
                None => return Ok(None),
                slot => slot,
            },
            None => None,
        };
        Ok(self.machine.try_acquire()?.map(|slot| Permit { build, machine: slot }))
    }

    #[cfg(test)]
    fn acquire(&self) -> io::Result<Permit> {
        let (permit, _, _) = self.acquire_with_memory_policy(0, None)?;
        Ok(permit)
    }

    /// Waits for memory, then for a CPU slot. A job that memory holds back
    /// takes no slot, not even to look, and does not ask the brokers for
    /// one ([`Scheduler::contended`]): the jobs that run keep every core,
    /// finish sooner and free the memory. Once admitted, the job keeps its
    /// reservation while it waits for a slot, so that the jobs behind it do
    /// not take its memory. Also says how long memory held it back, and why.
    fn acquire_with_memory_policy(
        &self,
        est_rss: u64,
        policy: Option<mem::PolicySource>,
    ) -> io::Result<(Permit, Option<MemoryReservation>, Option<mem::Held>)> {
        let mut gate = policy.map(|source| mem::Gate::new(&self.root, source, est_rss));
        let mut admitted = gate.is_none();
        let mut reservation = None;
        let mut checked = Instant::now();
        let mut waiting = None;
        let mut pause = WAIT.0;
        loop {
            if !admitted && let Some(g) = &mut gate {
                admitted = match g.poll() {
                    mem::Admit::Reserved(r) => {
                        reservation = Some(r);
                        true
                    }
                    mem::Admit::Bypass => true,
                    mem::Admit::Wait => false,
                };
                if admitted {
                    pause = WAIT.0;
                }
            }
            if admitted {
                if let Some(permit) = self.try_acquire()? {
                    return Ok((permit, reservation, gate.as_ref().and_then(mem::Gate::held)));
                }
                if waiting.is_none() {
                    // Seen by the brokers ([`Scheduler::contended`]).
                    waiting = Some(Handle::new(open(&self.root.join("waiting"))?).lock_shared()?);
                }
            }
            std::thread::sleep(pause);
            // Memory comes back when a rustc ends: polling it less often
            // keeps the waiters off `mem.lock`.
            pause = (pause * 2).min(if admitted { WAIT.1 } else { mem::POLL });
            // A build stopped from its terminal keeps its slots and its
            // memory for as long as it is stopped, and uses no CPU.
            if checked.elapsed() >= SUSPICION {
                checked = Instant::now();
                let mut holders = self.machine.holders();
                if !admitted {
                    holders.extend(mem::holders(&self.root));
                }
                if stopped(&holders) {
                    return Err(io::Error::other("a holder of a slot is stopped"));
                }
            }
        }
    }

    /// Does a rustc wait for its first slot?
    fn contended(&self) -> bool {
        // (Two brokers that look at the same time can take each other for
        // one: they are wrong until they look again.)
        if let Some(f) = &self.waiting {
            return match try_lock(f) {
                Ok(true) => f.unlock().is_err(),
                other => other.is_ok(),
            };
        }
        is_locked(&self.root.join("waiting"))
    }
}

/// Keeps the directory of a build from being removed. None: it was.
fn keep(dir: &Path) -> Option<Slot> {
    let owner = dir.join("owner");
    let file = File::options().read(true).write(true).open(&owner).ok()?;
    let slot = Handle::new(file).lock_shared().ok()?;
    // It can have been removed until the lock was ours.
    owner.exists().then_some(slot)
}

/// Is one of these processes stopped (`^Z`, SIGSTOP)? On Linux, from
/// `/proc` (a slim container has no `ps`).
#[cfg(target_os = "linux")]
pub(crate) fn stopped(pids: &[u32]) -> bool {
    pids.iter().any(|pid| fs::read(format!("/proc/{pid}/stat")).is_ok_and(|bytes| proc_stat_stopped(&String::from_utf8_lossy(&bytes))))
}

/// The state in `/proc/<pid>/stat` follows the command name, which is in
/// parentheses and may hold any character: `T` stopped, `t` traced.
#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
fn proc_stat_stopped(stat: &str) -> bool {
    stat.rsplit_once(')').is_some_and(|(_, rest)| rest.trim_start().starts_with(['T', 't']))
}

#[cfg(all(unix, not(target_os = "linux")))]
pub(crate) fn stopped(pids: &[u32]) -> bool {
    let list: Vec<String> = pids.iter().map(u32::to_string).collect();
    !list.is_empty()
        && Command::new("ps")
            .args(["-o", "stat=", "-p", &list.join(",")])
            .output()
            .is_ok_and(|out| String::from_utf8_lossy(&out.stdout).lines().any(|l| l.trim_start().starts_with(['T', 't'])))
}

#[cfg(not(unix))]
pub(crate) fn stopped(_: &[u32]) -> bool {
    false
}

/// Identifies a crate and build profile for per-crate peak RSS weight tracking.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct JobProfile {
    pub crate_name: String,
    pub profile: String,
}

impl JobProfile {
    pub fn new(crate_name: &str, profile: &str) -> Self {
        let sanitize = |s: &str| -> String {
            s.chars()
                .map(|c| if c.is_ascii_control() || c.is_whitespace() || c == '\t' { '_' } else { c })
                .collect()
        };
        Self { crate_name: sanitize(crate_name), profile: sanitize(profile) }
    }
}

/// The slot, memory reservation, and extra threads of one rustc. Dropped once it ended.
#[derive(Debug, Default)]
pub struct Lease {
    #[cfg(any(target_vendor = "apple", target_os = "linux", target_os = "android"))]
    broker: Option<Broker>,
    permit: Option<Permit>,
    mem: Option<MemoryReservation>,
    alive: Option<Slot>,
    scheduler_root: Option<PathBuf>,
    job: Option<JobProfile>,
    record_rss: bool,
    #[cfg(windows)]
    job_obj: Option<crate::child_job::Job>,
}

impl Lease {
    /// Waits for a CPU slot and memory budget for `job`.
    pub fn acquire_for(job: Option<JobProfile>) -> Lease {
        match Scheduler::from_env() {
            Some((scheduler, alive)) => {
                let jobserver = std::env::var_os(JOBSERVER).is_some();
                let mem_enabled = mem::memory_gating_enabled();
                let (est_rss, policy) = if mem_enabled {
                    let est_rss = job.as_ref().map_or(mem::DEFAULT_ESTIMATED_RSS, |j| mem::lookup_crate_rss(&scheduler.root, j));
                    (est_rss, mem::active_policy(mem::max_memory_from_env()))
                } else {
                    (mem::DEFAULT_ESTIMATED_RSS, None)
                };
                let session = std::env::var_os("__FORGE_SESSION").map(PathBuf::from);
                Lease::of_with_memory(&scheduler, alive, jobserver, job, est_rss, policy, mem_enabled, session.as_deref())
            }
            None => Lease::default(),
        }
    }

    /// `jobserver`: rustc has one that is not cargo's own.
    #[cfg_attr(not(test), allow(dead_code))]
    fn of(scheduler: &Scheduler, alive: Option<Slot>, jobserver: bool) -> Lease {
        Lease::of_with_memory(scheduler, alive, jobserver, None, mem::DEFAULT_ESTIMATED_RSS, None, false, None)
    }

    /// `policy`: memory gates the job (`None`: `FORGE_SCHEDULER_MEM=0`).
    /// `session`: the front-end's log, told when memory held the job back.
    #[allow(clippy::too_many_arguments)]
    fn of_with_memory(
        scheduler: &Scheduler,
        alive: Option<Slot>,
        jobserver: bool,
        job: Option<JobProfile>,
        est_rss: u64,
        policy: Option<mem::PolicySource>,
        record_rss: bool,
        session: Option<&Path>,
    ) -> Lease {
        let Ok((permit, mem, held)) = scheduler.acquire_with_memory_policy(est_rss, policy) else {
            return Lease::default();
        };
        if let (Some(held), Some(session)) = (held, session) {
            mem::log_wait(session, job.as_ref().map_or("", |j| &j.crate_name), held);
        }
        // Targets where rustc's FIFO is known to behave; elsewhere, rustc
        // keeps the jobserver of cargo.
        #[cfg(any(target_vendor = "apple", target_os = "linux", target_os = "android"))]
        let broker = if jobserver { None } else { Broker::start(scheduler) };
        #[cfg(not(any(target_vendor = "apple", target_os = "linux", target_os = "android")))]
        let _ = jobserver;
        Lease {
            #[cfg(any(target_vendor = "apple", target_os = "linux", target_os = "android"))]
            broker,
            permit: Some(permit),
            mem,
            alive,
            scheduler_root: Some(scheduler.root.clone()),
            job,
            record_rss,
            #[cfg(windows)]
            job_obj: None,
        }
    }

    /// Starts the rustc, which holds what this lease does for as long as it
    /// runs.
    pub fn spawn(&mut self, cmd: &mut Command) -> io::Result<Child> {
        let Some(permit) = &self.permit else { return crate::child::spawn(cmd) };
        cmd.env(HELD, "1");
        for slot in [Some(&permit.machine), permit.build.as_ref(), self.alive.as_ref()].into_iter().flatten() {
            share_with_children(&slot.0.file);
        }
        if let Some(mem) = &self.mem {
            mem.share_with_children();
        }
        #[cfg(any(target_vendor = "apple", target_os = "linux", target_os = "android"))]
        if let Some(broker) = &self.broker {
            broker.scheduler.share_with_children();
            cmd.env("CARGO_MAKEFLAGS", format!("-j --jobserver-auth=fifo:{}", broker.fifo.display()));
        }
        #[cfg(windows)]
        let child = match crate::child_job::spawn(cmd) {
            Ok((child, job)) => {
                self.job_obj = Some(job);
                child
            }
            // Nothing would end it with this wrapper: it has no slot.
            Err(_) => {
                *self = Lease::default();
                return cmd.env_remove(HELD).spawn();
            }
        };
        #[cfg(not(windows))]
        let child = crate::child::spawn(cmd)?;
        permit.machine.note(child.id());
        Ok(child)
    }

    /// Waits for `child` to finish, measures its peak RSS, updates the
    /// per-crate RSS estimate on success, and releases the lease.
    pub fn wait_and_record(self, child: Child) -> io::Result<ExitStatus> {
        let (status, peak_rss) = if self.record_rss && self.scheduler_root.is_some() && self.job.is_some() {
            mem::wait_with_rusage(child)?
        } else {
            let mut child = child;
            (child.wait()?, None)
        };
        if self.record_rss
            && status.success()
            && let Some(rss) = peak_rss
            && let (Some(root), Some(job)) = (&self.scheduler_root, &self.job)
        {
            mem::record_crate_rss(root, job, rss);
        }
        Ok(status)
    }
}

use mem::MemoryReservation;
/// The front-end's way to find, in its session log, the jobs memory held back.
pub(crate) use mem::SESSION_KIND as MEMORY_WAIT;

/// Physical memory, capped by the effective cgroup limit where applicable.
pub(crate) fn total_memory_bytes() -> Option<u64> {
    mem::system_memory().map(|snapshot| snapshot.total_bytes)
}

mod mem {
    use super::*;
    use std::collections::HashMap;
    use std::io::Read;

    /// Default estimated peak RSS for an unseen crate (256 MiB).
    pub(super) const DEFAULT_ESTIMATED_RSS: u64 = 256 << 20;
    /// Minimum safety headroom to preserve for OS/Cargo/linkers (1.5 GiB).
    const MIN_HEADROOM_BYTES: u64 = 1536 << 20;
    /// Minimum fraction of total RAM kept as safety headroom (15%).
    const HEADROOM_PERCENT: u64 = 15;
    /// Absolute RSS threshold for treating a crate as heavy (2 GiB).
    const HEAVY_ABSOLUTE_BYTES: u64 = 2 << 30;
    /// Relative RSS threshold (% of memory budget) for serializing heavy crates.
    const HEAVY_BUDGET_PERCENT: u64 = 35;
    /// Scale past two heavy crates only with at least this much per crate.
    const HEAVY_SLOT_BYTES: u64 = 12 << 30;
    /// Maximum persisted crate weight entries in `rss-weights.tsv`.
    const MAX_WEIGHT_ENTRIES: usize = 1024;
    /// Floor for recorded crate RSS to avoid noisy tiny measurements (16 MiB).
    const MIN_RECORDED_RSS: u64 = 16 << 20;
    /// Max time to spin on `mem.lock` in one look at memory. A job that
    /// does not get it looks again ([`Gate::poll`]).
    const MEM_LOCK_ACQUIRE_TIMEOUT: Duration = Duration::from_millis(750);
    /// Max time to spin on `mem.lock` during `Drop` or weight recording.
    const MEM_LOCK_DROP_TIMEOUT: Duration = Duration::from_millis(250);
    /// How long a job memory holds back sleeps between two looks, at most.
    pub(super) const POLL: Duration = Duration::from_millis(50);
    /// How long a job waits for memory before it goes ahead of the jobs that
    /// came after it, so that small ones cannot keep a large one out.
    const STARVING: Duration = Duration::from_secs(3);
    /// How long a job memory holds back reads its denials from the table
    /// without `mem.lock`, after a look under it. A look under it removes
    /// the lines of jobs that were killed, and an admission or a claim
    /// takes it. Dozens of jobs that wait, each looking every `POLL` under
    /// `mem.lock`, kept it busy enough on a slow runner that jobs went
    /// without it.
    const LOOK: Duration = Duration::from_secs(1);
    /// How long `mem.lock` must stay with one holder, which no other look
    /// took it from, for a job to go past the gate without it: a holder
    /// that was stopped (`^Z`), or a forge from before `mem.mark`. A lock
    /// that others take in turn only makes it wait.
    const STUCK: Duration = Duration::from_secs(3);
    /// How long memory must hold a job back for the build to say so.
    pub(super) const NOTICE: Duration = Duration::from_secs(1);
    /// The session log's lines of jobs memory held back for `NOTICE` or more:
    /// `memwait <crate> <value> <ms> low|budget|heavy`. The value is available
    /// bytes, budget bytes or the heavy-crate concurrency limit, respectively.
    pub(crate) const SESSION_KIND: &str = "memwait";

    static MEM_SEQ: AtomicU64 = AtomicU64::new(0);

    /// What a claim's token starts with ([`try_reserve_as`]), on its line of
    /// `mem-state.tsv` and on its marker. A forge from before claims reads
    /// and writes four fields a line, but keeps every token as it found it:
    /// a fifth field would not survive it, and two claims that both lost it
    /// would each wait for the other. A reservation's token starts with a
    /// digit ([`unique_marker_token`]).
    const CLAIM: &str = "claim-";

    /// Generates a collision-resistant marker name (`{pid}-{seq}-{ns}-{rand}`)
    /// so containers with overlapping PID namespaces sharing one `FORGE_HOME`
    /// never collide. A claim's is this after [`CLAIM`].
    fn unique_marker_token() -> String {
        use std::collections::hash_map::RandomState;
        use std::hash::{BuildHasher, Hasher};

        let pid = std::process::id();
        let seq = MEM_SEQ.fetch_add(1, Ordering::Relaxed);
        let ns = SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_nanos());
        let mut h = RandomState::new().build_hasher();
        h.write_u32(pid);
        h.write_u64(seq);
        h.write_u128(ns);
        let rand = h.finish();
        format!("{pid}-{seq}-{ns}-{rand:016x}")
    }

    /// Acquires an exclusive lock on `file` with non-blocking `try_lock()` and
    /// exponential backoff (`WAIT.0`..`WAIT.1`) bounded by `timeout`.
    /// Returns `Ok(true)` if acquired, `Ok(false)` if still contended at timeout.
    fn try_lock_with_timeout(file: &File, timeout: Duration) -> io::Result<bool> {
        let started = Instant::now();
        let mut pause = WAIT.0;
        loop {
            if try_lock(file)? {
                return Ok(true);
            }
            let remaining = timeout.saturating_sub(started.elapsed());
            if remaining.is_zero() {
                return Ok(false);
            }
            std::thread::sleep(pause.min(remaining));
            pause = (pause * 2).min(WAIT.1);
        }
    }

    /// Takes `mem.lock` within `timeout`, and leaves a mark of its own in
    /// `mem.mark`: a job that does not get it can tell a lock that others
    /// take in turn, whose mark changes, from one a stopped holder keeps
    /// ([`Gate::poll`]). None: somebody else has it. (Not in `mem.lock`
    /// itself: on Windows, nobody else can read a locked file.)
    fn lock_mem(root: &Path, timeout: Duration) -> io::Result<Option<File>> {
        let lock = open(&root.join("mem.lock"))?;
        if !try_lock_with_timeout(&lock, timeout)? {
            return Ok(None);
        }
        let _ = write_private(&root.join("mem.mark"), unique_marker_token().as_bytes());
        Ok(Some(lock))
    }

    /// The mark of the last holder of `mem.lock` ([`lock_mem`]).
    fn mem_mark(root: &Path) -> Vec<u8> {
        fs::read(root.join("mem.mark")).unwrap_or_default()
    }

    pub(super) fn memory_gating_enabled() -> bool {
        std::env::var("FORGE_SCHEDULER_MEM").ok().as_deref() != Some("0")
    }

    pub(super) fn max_memory_from_env() -> Option<u64> {
        std::env::var("FORGE_MAX_MEMORY").ok().and_then(|s| parse_memory_limit(&s))
    }

    /// Parses a memory cap such as `8G`, `8GiB`, `4096M`, `4096MiB`, `1.5G`, or raw bytes.
    pub(super) fn parse_memory_limit(raw: &str) -> Option<u64> {
        let s = raw.trim();
        if s.is_empty() {
            return None;
        }
        let lower = s.to_ascii_lowercase();
        let (num_str, mult): (&str, u64) = if let Some(p) = lower.strip_suffix("tib").or_else(|| lower.strip_suffix("tb")).or_else(|| lower.strip_suffix('t')) {
            (p, 1u64 << 40)
        } else if let Some(p) = lower.strip_suffix("gib").or_else(|| lower.strip_suffix("gb")).or_else(|| lower.strip_suffix('g')) {
            (p, 1u64 << 30)
        } else if let Some(p) = lower.strip_suffix("mib").or_else(|| lower.strip_suffix("mb")).or_else(|| lower.strip_suffix('m')) {
            (p, 1u64 << 20)
        } else if let Some(p) = lower.strip_suffix("kib").or_else(|| lower.strip_suffix("kb")).or_else(|| lower.strip_suffix('k')) {
            (p, 1u64 << 10)
        } else if let Some(p) = lower.strip_suffix('b') {
            (p, 1)
        } else {
            (lower.as_str(), 1)
        };
        let num_str = num_str.trim();
        if num_str.is_empty() {
            return None;
        }
        if let Ok(n) = num_str.parse::<u64>() {
            return (n > 0).then(|| n.checked_mul(mult)).flatten();
        }
        let v: f64 = num_str.parse().ok()?;
        if !v.is_finite() || v <= 0.0 {
            return None;
        }
        let bytes = v * (mult as f64);
        (bytes.is_finite() && bytes >= 1.0 && bytes < u64::MAX as f64).then_some(bytes as u64)
    }

    /// Snapshot of effective system memory (already taking the tighter bound of
    /// host RAM and cgroup limit on Linux).
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub(super) struct MemorySnapshot {
        pub total_bytes: u64,
        pub available_bytes: u64,
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub(super) struct MemoryPolicy {
        pub budget_bytes: u64,
        pub headroom_bytes: u64,
        /// Only detected capacity can raise the heavy limit above two.
        heavy_budget_bytes: u64,
        /// True when `FORGE_MAX_MEMORY` was explicitly requested (keep the
        /// 3/4-budget unseen-crate guard active regardless of host free RAM).
        explicit_cap: bool,
    }

    /// Why memory holds a job back.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub(super) enum Refusal {
        /// Little memory is available (these bytes), whoever uses the rest.
        Low(u64),
        /// The estimated peaks of the jobs would not fit in the budget (bytes).
        Budget(u64),
        /// This many heavy crates may run at once.
        Heavy(u64),
    }

    /// How long memory held a job back, and why it last did.
    #[derive(Clone, Copy, Debug)]
    pub(super) struct Held {
        pub waited: Duration,
        pub why: Refusal,
    }

    impl MemoryPolicy {
        pub(super) fn from_snapshot(snap: MemorySnapshot, explicit_cap: Option<u64>) -> Self {
            let pct_headroom = (snap.total_bytes / 100).saturating_mul(HEADROOM_PERCENT);
            // Keep >= max(15%, 1.5 GiB) headroom, capped at 40% of total RAM so
            // small containers (e.g. 2 GiB) still retain a usable budget.
            let headroom_bytes = pct_headroom.max(MIN_HEADROOM_BYTES).min(snap.total_bytes / 100 * 40);
            let auto_budget = snap.total_bytes.saturating_sub(headroom_bytes).max(1);
            let budget_bytes = explicit_cap.unwrap_or(auto_budget).max(1);
            Self {
                budget_bytes,
                headroom_bytes,
                heavy_budget_bytes: budget_bytes.min(auto_budget),
                explicit_cap: explicit_cap.is_some(),
            }
        }

        pub(super) fn without_snapshot(cap: u64) -> Self {
            Self {
                budget_bytes: cap.max(1),
                headroom_bytes: 0,
                heavy_budget_bytes: 0,
                explicit_cap: true,
            }
        }

        #[cfg(test)]
        pub(super) fn fixed(budget_bytes: u64, headroom_bytes: u64) -> Self {
            Self {
                budget_bytes,
                headroom_bytes,
                heavy_budget_bytes: budget_bytes,
                explicit_cap: false,
            }
        }

        fn needs_serialization(&self, est_rss: u64) -> bool {
            100 * u128::from(est_rss)
                >= u128::from(HEAVY_BUDGET_PERCENT) * u128::from(self.budget_bytes)
        }

        pub(super) fn is_heavy(&self, est_rss: u64) -> bool {
            est_rss >= HEAVY_ABSOLUTE_BYTES || self.needs_serialization(est_rss)
        }

        fn max_concurrent_heavy(&self, est_rss: u64, largest_active: u64) -> u64 {
            if self.needs_serialization(est_rss) {
                return 1;
            }
            // Leave room for spikes up to twice the largest heavy estimate,
            // even when a smaller crate is the one asking for a slot.
            let peak = est_rss.max(largest_active);
            let per_crate = HEAVY_SLOT_BYTES.max(peak.saturating_mul(2));
            (self.heavy_budget_bytes / per_crate).max(2)
        }

        /// Below this much available memory, one job runs at a time: a
        /// third of the headroom (5% of RAM on most machines).
        pub(super) fn critical_bytes(&self) -> u64 {
            self.headroom_bytes / 3
        }

        /// Why a new compilation job must wait, if it must.
        ///
        /// **Forward-progress guarantee**: whenever no jobs are active, the
        /// job is admitted, so a large crate on a small machine can never
        /// deadlock.
        ///
        /// With `headroom_bytes` or more available, only the budget and heavy
        /// limit apply. Below that, the jobs already admitted may not have
        /// reached their peak (what is available only shows what they use
        /// now), so each counts at its estimate: a job is admitted while it
        /// and they fit above [`MemoryPolicy::critical_bytes`]. The number of
        /// jobs then falls smoothly with available memory, down to one below
        /// the critical floor, instead of dropping to one at the headroom.
        pub(super) fn refusal(
            &self,
            active: impl Iterator<Item = (u64, bool)>,
            est_rss: u64,
            live_available: u64,
        ) -> Option<Refusal> {
            let mut active = active.peekable();
            active.peek()?; // Always admit the first job.
            let mut committed = est_rss;
            let (mut active_heavy, mut largest_heavy) = (0, 0);
            for (rss, heavy) in active {
                committed = committed.saturating_add(rss);
                if heavy {
                    active_heavy += 1;
                    largest_heavy = largest_heavy.max(rss);
                }
            }
            if live_available < self.headroom_bytes && committed > live_available.saturating_sub(self.critical_bytes()) {
                return Some(Refusal::Low(live_available));
            }
            // Hold unseen small crates back once active jobs already reserve
            // 3/4 of the budget: always when `FORGE_MAX_MEMORY` was explicitly
            // requested (so cold crates cannot pile onto active jobs and push
            // the build tree past the user's cap even on a high-RAM host), or
            // beside a heavy job when host available RAM is tight.
            let tight_headroom = live_available < self.headroom_bytes.saturating_mul(2).max(self.budget_bytes / 2);
            let reserve_unseen_headroom = est_rss <= DEFAULT_ESTIMATED_RSS
                && committed - est_rss >= self.budget_bytes.saturating_mul(3) / 4
                && (self.explicit_cap || (tight_headroom && active_heavy > 0));
            if committed > self.budget_bytes || reserve_unseen_headroom {
                return Some(Refusal::Budget(self.budget_bytes));
            }
            if self.is_heavy(est_rss) {
                let limit = self.max_concurrent_heavy(est_rss, largest_heavy);
                if active_heavy >= limit {
                    return Some(Refusal::Heavy(limit));
                }
            }
            None
        }
    }

    #[derive(Clone, Copy, Debug)]
    pub(super) enum PolicySource {
        Live { explicit_cap: Option<u64> },
        #[cfg(test)]
        Fixed { policy: MemoryPolicy, live_available: u64 },
        #[cfg(test)]
        Unavailable,
    }

    impl PolicySource {
        fn evaluate(&self) -> Option<(MemoryPolicy, u64)> {
            match *self {
                PolicySource::Live { explicit_cap } => match system_memory() {
                    Some(snap) => Some((MemoryPolicy::from_snapshot(snap, explicit_cap), snap.available_bytes)),
                    None => explicit_cap.map(|cap| (MemoryPolicy::without_snapshot(cap), u64::MAX)),
                },
                #[cfg(test)]
                PolicySource::Fixed { policy, live_available } => Some((policy, live_available)),
                #[cfg(test)]
                PolicySource::Unavailable => None,
            }
        }
    }

    pub(super) fn active_policy(explicit_cap: Option<u64>) -> Option<PolicySource> {
        if explicit_cap.is_some() || system_memory().is_some() {
            Some(PolicySource::Live { explicit_cap })
        } else {
            None
        }
    }

    /// Parses Linux `/proc/meminfo` (values in KiB).
    #[cfg_attr(not(target_os = "linux"), allow(dead_code))]
    pub(super) fn parse_proc_meminfo(text: &str) -> Option<MemorySnapshot> {
        let mut total_kib = None;
        let mut avail_kib = None;
        let mut free_kib = 0u64;
        let mut buffers_kib = 0u64;
        let mut cached_kib = 0u64;
        let mut reclaimable_kib = 0u64;
        for line in text.lines() {
            let Some((key, rest)) = line.split_once(':') else { continue };
            let Some(val) = rest.split_whitespace().next().and_then(|v| v.parse::<u64>().ok()) else { continue };
            match key {
                "MemTotal" => total_kib = Some(val),
                "MemAvailable" => avail_kib = Some(val),
                "MemFree" => free_kib = val,
                "Buffers" => buffers_kib = val,
                "Cached" => cached_kib = val,
                "SReclaimable" => reclaimable_kib = val,
                _ => {}
            }
        }
        let total = total_kib.filter(|&k| k > 0)?.saturating_mul(1024);
        let avail = avail_kib
            .unwrap_or_else(|| free_kib.saturating_add(buffers_kib).saturating_add(cached_kib).saturating_add(reclaimable_kib))
            .saturating_mul(1024)
            .min(total);
        Some(MemorySnapshot { total_bytes: total, available_bytes: avail })
    }

    #[cfg_attr(not(target_os = "linux"), allow(dead_code))]
    pub(super) fn parse_cgroup_v2_path(proc_self_cgroup: &str) -> Option<String> {
        proc_self_cgroup
            .lines()
            .find_map(|l| l.strip_prefix("0::"))
            .map(|p| p.trim().to_owned())
            .filter(|p| !p.is_empty())
    }

    #[cfg_attr(not(target_os = "linux"), allow(dead_code))]
    pub(super) fn parse_cgroup_v1_memory_path(proc_self_cgroup: &str) -> Option<String> {
        for line in proc_self_cgroup.lines() {
            let mut parts = line.splitn(3, ':');
            let _id = parts.next()?;
            let controllers = parts.next()?;
            let path = parts.next()?;
            if controllers.split(',').any(|c| c == "memory") {
                let p = path.trim();
                if !p.is_empty() {
                    return Some(p.to_owned());
                }
            }
        }
        None
    }

    #[cfg_attr(not(target_os = "linux"), allow(dead_code))]
    pub(super) fn parse_cgroup_limit(text: &str) -> Option<u64> {
        let s = text.trim();
        if s.is_empty() || s == "max" {
            return None;
        }
        let val: u64 = s.parse().ok()?;
        // Cgroup v1 reports ~2^63-4096 when unlimited.
        if val == 0 || val >= (1u64 << 60) {
            return None;
        }
        Some(val)
    }

    #[cfg_attr(not(target_os = "linux"), allow(dead_code))]
    pub(super) fn parse_cgroup_inactive_file(stat_text: &str, v1: bool) -> u64 {
        let mut fallback = 0u64;
        for line in stat_text.lines() {
            let mut parts = line.split_whitespace();
            let (Some(k), Some(v)) = (parts.next(), parts.next()) else { continue };
            let Ok(bytes) = v.parse::<u64>() else { continue };
            if v1 && k == "total_inactive_file" {
                return bytes;
            }
            if k == "inactive_file" {
                if !v1 {
                    return bytes;
                }
                fallback = bytes;
            }
        }
        fallback
    }

    #[cfg_attr(not(target_os = "linux"), allow(dead_code))]
    fn cgroup_candidate_dirs(root: &Path, rel: Option<&str>) -> Vec<PathBuf> {
        let mut dirs = Vec::new();
        if let Some(rel) = rel {
            let trimmed = rel.trim_start_matches('/');
            let mut cur = if trimmed.is_empty() { root.to_path_buf() } else { root.join(trimmed) };
            loop {
                if cur.starts_with(root) && !dirs.contains(&cur) {
                    dirs.push(cur.clone());
                }
                if cur == root {
                    break;
                }
                let Some(parent) = cur.parent() else { break };
                cur = parent.to_path_buf();
            }
        }
        let root_buf = root.to_path_buf();
        if !dirs.contains(&root_buf) {
            dirs.push(root_buf);
        }
        dirs
    }

    /// Reads cgroup v2 (`memory.max` + `memory.current`) or cgroup v1
    /// (`memory/memory.limit_in_bytes` + `memory.usage_in_bytes`) headroom under `cgroup_root`.
    #[cfg_attr(not(target_os = "linux"), allow(dead_code))]
    pub(super) fn cgroup_memory_in_root(cgroup_root: &Path, proc_self_cgroup: &str, host_total: u64) -> Option<MemorySnapshot> {
        let mut best_limit: Option<u64> = None;
        let mut best_avail: Option<u64> = None;
        // Try cgroup v2 first.
        let v2_rel = parse_cgroup_v2_path(proc_self_cgroup);
        for dir in cgroup_candidate_dirs(cgroup_root, v2_rel.as_deref()) {
            let Ok(max_text) = fs::read_to_string(dir.join("memory.max")) else { continue };
            let Some(limit) = parse_cgroup_limit(&max_text) else { continue };
            if limit > host_total {
                continue;
            }
            let Ok(cur_text) = fs::read_to_string(dir.join("memory.current")) else { continue };
            let Ok(current) = cur_text.trim().parse::<u64>() else { continue };
            let inactive_file = fs::read_to_string(dir.join("memory.stat"))
                .ok()
                .map_or(0, |s| parse_cgroup_inactive_file(&s, false));
            let effective_used = current.saturating_sub(inactive_file);
            let avail = limit.saturating_sub(effective_used);
            best_limit = Some(best_limit.map_or(limit, |prev| prev.min(limit)));
            best_avail = Some(best_avail.map_or(avail, |prev| prev.min(avail)));
        }
        if let (Some(total_bytes), Some(available_bytes)) = (best_limit, best_avail) {
            return Some(MemorySnapshot { total_bytes, available_bytes });
        }
        // Fallback: cgroup v1 (`<cgroup_root>/memory`).
        let v1_root = cgroup_root.join("memory");
        let v1_rel = parse_cgroup_v1_memory_path(proc_self_cgroup);
        for dir in cgroup_candidate_dirs(&v1_root, v1_rel.as_deref()) {
            let Ok(limit_text) = fs::read_to_string(dir.join("memory.limit_in_bytes")) else { continue };
            let Some(limit) = parse_cgroup_limit(&limit_text) else { continue };
            if limit > host_total {
                continue;
            }
            let Ok(usage_text) = fs::read_to_string(dir.join("memory.usage_in_bytes")) else { continue };
            let Ok(usage) = usage_text.trim().parse::<u64>() else { continue };
            let inactive_file = fs::read_to_string(dir.join("memory.stat"))
                .ok()
                .map_or(0, |s| parse_cgroup_inactive_file(&s, true));
            let effective_used = usage.saturating_sub(inactive_file);
            let avail = limit.saturating_sub(effective_used);
            best_limit = Some(best_limit.map_or(limit, |prev| prev.min(limit)));
            best_avail = Some(best_avail.map_or(avail, |prev| prev.min(avail)));
        }
        best_limit.zip(best_avail).map(|(total_bytes, available_bytes)| MemorySnapshot { total_bytes, available_bytes })
    }

    #[cfg_attr(not(target_os = "linux"), allow(dead_code))]
    pub(super) fn combine_host_and_cgroup(host: MemorySnapshot, cgroup: Option<MemorySnapshot>) -> MemorySnapshot {
        match cgroup {
            Some(cg) => {
                let total = host.total_bytes.min(cg.total_bytes);
                let avail = host.available_bytes.min(cg.available_bytes).min(total);
                MemorySnapshot { total_bytes: total, available_bytes: avail }
            }
            None => host,
        }
    }

    #[cfg(target_os = "linux")]
    pub(super) fn system_memory() -> Option<MemorySnapshot> {
        let meminfo = fs::read_to_string("/proc/meminfo").ok()?;
        let host = parse_proc_meminfo(&meminfo)?;
        let proc_cgroup = fs::read_to_string("/proc/self/cgroup").unwrap_or_default();
        let cg = cgroup_memory_in_root(Path::new("/sys/fs/cgroup"), &proc_cgroup, host.total_bytes);
        Some(combine_host_and_cgroup(host, cg))
    }

    #[cfg(target_os = "macos")]
    pub(super) fn system_memory() -> Option<MemorySnapshot> {
        use std::ffi::{c_char, c_int, c_void};
        unsafe extern "C" {
            fn sysctlbyname(name: *const c_char, old: *mut c_void, old_len: *mut usize, new: *mut c_void, new_len: usize) -> c_int;
            static mach_task_self_: libc::mach_port_t;
            fn mach_host_self() -> libc::mach_port_t;
            fn mach_port_deallocate(task: libc::mach_port_t, name: libc::mach_port_t) -> libc::kern_return_t;
        }
        let mut total: u64 = 0;
        let mut len = size_of::<u64>();
        // SAFETY: `total` is `len` bytes and `sysctlbyname` only writes to it.
        let rc = unsafe { sysctlbyname(c"hw.memsize".as_ptr(), (&raw mut total).cast(), &mut len, std::ptr::null_mut(), 0) };
        if rc != 0 || len != size_of::<u64>() || total == 0 {
            return None;
        }
        // SAFETY: `sysconf(_SC_PAGESIZE)` has no preconditions.
        let page_size = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
        let page_size = u64::try_from(page_size).ok().filter(|&p| p > 0)?;
        let mut vm: libc::vm_statistics64 = unsafe { std::mem::zeroed() };
        let mut count = libc::HOST_VM_INFO64_COUNT;
        // SAFETY: `host` is a send right acquired from `mach_host_self()`, passed
        // with a zeroed `vm_statistics64` buffer sized by `HOST_VM_INFO64_COUNT`,
        // and deallocated immediately after the call.
        let kr = unsafe {
            let host = mach_host_self();
            let kr = libc::host_statistics64(host, libc::HOST_VM_INFO64, (&raw mut vm).cast(), &mut count);
            mach_port_deallocate(mach_task_self_, host);
            kr
        };
        if kr != libc::KERN_SUCCESS {
            return None;
        }
        let avail_pages = xnu_available_pages(
            vm.free_count.into(),
            vm.speculative_count.into(),
            vm.inactive_count.into(),
            vm.external_page_count.into(),
            vm.purgeable_count.into(),
        );
        let available_bytes = avail_pages.saturating_mul(page_size).min(total);
        Some(MemorySnapshot { total_bytes: total, available_bytes })
    }

    /// Available memory on XNU, in pages, from `vm_statistics64`. Free pages,
    /// and two sets of pages the kernel reclaims: the inactive and speculative
    /// ones (idle: dropped if they cache a file, compressed if not), and the
    /// file-backed and purgeable ones (dropped). The cache of the files a
    /// build writes stays active a while: counting only the inactive pages
    /// took it for memory in use, and a Mac with plenty of RAM for low on it.
    /// The kernel does not say how much the two sets overlap: the larger is
    /// counted.
    #[cfg_attr(not(target_os = "macos"), allow(dead_code))]
    pub(super) fn xnu_available_pages(free: u64, speculative: u64, inactive: u64, external: u64, purgeable: u64) -> u64 {
        // `free_count` already includes the speculative pages.
        let idle = inactive.saturating_add(speculative);
        let droppable = external.saturating_add(purgeable);
        free.saturating_sub(speculative).saturating_add(idle.max(droppable))
    }

    #[cfg(windows)]
    pub(super) fn system_memory() -> Option<MemorySnapshot> {
        #[repr(C)]
        #[derive(Default)]
        struct MemoryStatusEx {
            length: u32,
            memory_load: u32,
            total_phys: u64,
            avail_phys: u64,
            total_page_file: u64,
            avail_page_file: u64,
            total_virtual: u64,
            avail_virtual: u64,
            avail_extended_virtual: u64,
        }
        #[link(name = "kernel32")]
        unsafe extern "system" {
            fn GlobalMemoryStatusEx(buf: *mut MemoryStatusEx) -> i32;
        }
        let mut status = MemoryStatusEx { length: size_of::<MemoryStatusEx>() as u32, ..Default::default() };
        // SAFETY: `status.length` equals `size_of::<MemoryStatusEx>()` and the API only writes to `status`.
        let ok = unsafe { GlobalMemoryStatusEx(&mut status) };
        (ok != 0 && status.total_phys > 0).then_some(MemorySnapshot {
            total_bytes: status.total_phys,
            available_bytes: status.avail_phys.min(status.total_phys),
        })
    }

    #[cfg(not(any(target_os = "linux", target_os = "macos", windows)))]
    pub(super) fn system_memory() -> Option<MemorySnapshot> {
        None
    }

    /// Converts a platform `rusage.ru_maxrss` value to bytes.
    /// Apple platforms report bytes; Linux/Android/BSD report KiB.
    pub(super) fn ru_maxrss_to_bytes_for(raw: i64, is_bytes: bool) -> Option<u64> {
        let val = u64::try_from(raw).ok().filter(|&v| v > 0)?;
        Some(if is_bytes { val } else { val.saturating_mul(1024) })
    }

    #[cfg(unix)]
    pub(super) fn ru_maxrss_to_bytes(raw: i64) -> Option<u64> {
        ru_maxrss_to_bytes_for(raw, cfg!(target_vendor = "apple"))
    }

    /// Waits for `child` and returns its exit status together with its peak RSS in bytes.
    #[cfg(unix)]
    pub(super) fn wait_with_rusage(child: Child) -> io::Result<(ExitStatus, Option<u64>)> {
        use std::os::unix::process::ExitStatusExt;
        let pid = child.id() as libc::pid_t;
        let mut status: libc::c_int = 0;
        let mut usage: libc::rusage = unsafe { std::mem::zeroed() };
        loop {
            // SAFETY: `pid` is our direct child process, `status` and `usage` are valid writable pointers.
            let rc = unsafe { libc::wait4(pid, &mut status, 0, &mut usage) };
            if rc < 0 {
                let err = io::Error::last_os_error();
                if err.kind() == io::ErrorKind::Interrupted {
                    continue;
                }
                return Err(err);
            }
            break;
        }
        // `child` has no Unix Drop that reaps; dropping it closes any remaining stdio pipes.
        drop(child);
        Ok((ExitStatus::from_raw(status), ru_maxrss_to_bytes(usage.ru_maxrss as i64)))
    }

    #[cfg(windows)]
    pub(super) fn wait_with_rusage(mut child: Child) -> io::Result<(ExitStatus, Option<u64>)> {
        use std::ffi::c_void;
        use std::os::windows::io::AsRawHandle;

        #[repr(C)]
        #[derive(Default)]
        struct ProcessMemoryCounters {
            cb: u32,
            page_fault_count: u32,
            peak_working_set_size: usize,
            working_set_size: usize,
            quota_peak_paged_pool_usage: usize,
            quota_paged_pool_usage: usize,
            quota_peak_non_paged_pool_usage: usize,
            quota_non_paged_pool_usage: usize,
            pagefile_usage: usize,
            peak_pagefile_usage: usize,
        }
        #[link(name = "kernel32")]
        unsafe extern "system" {
            fn K32GetProcessMemoryInfo(process: *mut c_void, counters: *mut ProcessMemoryCounters, cb: u32) -> i32;
        }

        let status = child.wait()?;
        let mut counters = ProcessMemoryCounters { cb: size_of::<ProcessMemoryCounters>() as u32, ..Default::default() };
        // SAFETY: `child` holds an open process handle until dropped; `cb` matches struct size.
        let ok = unsafe { K32GetProcessMemoryInfo(child.as_raw_handle(), &mut counters, counters.cb) };
        let peak = (ok != 0 && counters.peak_working_set_size > 0).then_some(counters.peak_working_set_size as u64);
        Ok((status, peak))
    }

    #[cfg(not(any(unix, windows)))]
    pub(super) fn wait_with_rusage(mut child: Child) -> io::Result<(ExitStatus, Option<u64>)> {
        Ok((child.wait()?, None))
    }

    /// Smooths a newly measured peak RSS against the prior estimate: reacts
    /// immediately upward so growing crates don't under-reserve, and decays
    /// smoothly downward (`3/4 * old + 1/4 * new`) so stale spikes fade out.
    pub(super) fn smooth_rss(prev: Option<u64>, measured: u64) -> u64 {
        let measured = measured.max(MIN_RECORDED_RSS);
        match prev {
            None => measured,
            Some(old) if measured >= old => measured,
            Some(old) => (old.saturating_mul(3).saturating_add(measured)) / 4,
        }
    }

    pub(super) fn lookup_crate_rss(root: &Path, job: &JobProfile) -> u64 {
        let Ok(text) = fs::read_to_string(root.join("rss-weights.tsv")) else {
            return DEFAULT_ESTIMATED_RSS;
        };
        for line in text.lines() {
            let mut fields = line.split('\t');
            let (Some(krate), Some(profile), Some(bytes)) = (fields.next(), fields.next(), fields.next()) else {
                continue;
            };
            if krate == job.crate_name && profile == job.profile && let Ok(v) = bytes.parse::<u64>() && v > 0 {
                return v;
            }
        }
        DEFAULT_ESTIMATED_RSS
    }

    pub(super) fn record_crate_rss(root: &Path, job: &JobProfile, measured_bytes: u64) {
        if measured_bytes == 0 || job.crate_name.is_empty() {
            return;
        }
        if crate::store::create_private_dir_all(root).is_err() {
            return;
        }
        let Ok(lock) = open(&root.join("rss-weights.lock")) else { return };
        if !try_lock_with_timeout(&lock, MEM_LOCK_DROP_TIMEOUT).unwrap_or(false) {
            return;
        }
        let path = root.join("rss-weights.tsv");
        let mut entries: HashMap<(String, String), (u64, u64)> = HashMap::new();
        if let Ok(text) = fs::read_to_string(&path) {
            for line in text.lines() {
                let mut fields = line.split('\t');
                let (Some(krate), Some(profile), Some(bytes), Some(ts)) =
                    (fields.next(), fields.next(), fields.next(), fields.next())
                else {
                    continue;
                };
                if let (Ok(bytes), Ok(ts)) = (bytes.parse::<u64>(), ts.parse::<u64>()) {
                    entries.insert((krate.to_owned(), profile.to_owned()), (bytes, ts));
                }
            }
        }
        let key = (job.crate_name.clone(), job.profile.clone());
        let prev = entries.get(&key).map(|&(b, _)| b);
        let now = SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_secs());
        entries.insert(key, (smooth_rss(prev, measured_bytes), now));
        let mut list: Vec<_> = entries.into_iter().collect();
        if list.len() > MAX_WEIGHT_ENTRIES {
            list.sort_by_key(|a| std::cmp::Reverse(a.1.1));
            list.truncate(MAX_WEIGHT_ENTRIES);
        }
        let mut out = String::with_capacity(list.len() * 40);
        for ((krate, profile), (bytes, ts)) in list {
            use std::fmt::Write as _;
            let _ = writeln!(out, "{krate}\t{profile}\t{bytes}\t{ts}");
        }
        let tmp = root.join(format!(".rss-weights-{}.tmp", unique_marker_token()));
        if crate::store::create_private_file(&tmp).and_then(|mut file| file.write_all(out.as_bytes())).is_ok() {
            if fs::rename(&tmp, &path).is_err() {
                let _ = fs::remove_file(&tmp);
            }
        } else {
            let _ = fs::remove_file(&tmp);
        }
        let _ = lock.unlock();
    }

    /// Active cross-process memory reservation. Held until the compilation finishes
    /// (or until both wrapper and child `rustc` exit/die).
    #[derive(Debug)]
    pub(super) struct MemoryReservation {
        root: PathBuf,
        token: String,
        marker_path: PathBuf,
        marker: Option<File>,
        drop_lock_timeout: Duration,
    }

    impl MemoryReservation {
        pub(super) fn share_with_children(&self) {
            if let Some(file) = &self.marker {
                share_with_children(file);
            }
        }

        /// Gives up its marker, under `mem.lock`: the caller writes the
        /// table without its entry.
        fn release(mut self) {
            if let Some(file) = self.marker.take() {
                let _ = file.unlock();
                drop(file);
                let _ = fs::remove_file(&self.marker_path);
            }
        }
    }

    impl Drop for MemoryReservation {
        fn drop(&mut self) {
            // None: released.
            let Some(file) = self.marker.take() else { return };
            let _ = file.unlock();
            drop(file);
            if let Ok(Some(lock)) = lock_mem(&self.root, self.drop_lock_timeout) {
                let active_dir = self.root.join("mem-active");
                let (entries, _) = load_live_reservations(&self.root, &active_dir, Some(&self.token), false);
                let _ = save_reservations(&self.root, &entries);
                let _ = fs::remove_file(&self.marker_path);
                let _ = lock.unlock();
            } else {
                let _ = fs::remove_file(&self.marker_path);
            }
        }
    }

    /// Outcome of [`try_reserve_as`].
    #[derive(Debug)]
    pub(super) enum ReserveOutcome {
        /// Admitted with a tracked cross-process memory reservation.
        Reserved(MemoryReservation),
        /// Admitted without a reservation: no memory snapshot is available.
        AdmitBypass,
        /// Denied by memory policy; the caller waits, without a CPU slot.
        Denied(Refusal),
        /// `mem.lock` stayed with somebody else, whose mark this is
        /// ([`mem_mark`]): the caller looks again.
        Busy(Vec<u8>),
    }

    /// How [`try_reserve_as`] looks at the table.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub(super) enum Look {
        /// Under `mem.lock`, which removes the lines of jobs that were killed.
        Full,
        /// The same, and a caller memory denies gets a claim, if it has none.
        Claim,
        /// A denial is read from the table without `mem.lock` (see [`LOOK`]).
        Quick,
    }

    /// A line of `mem-state.tsv`: `<token> <pid> <est_rss> <heavy>`.
    struct ActiveEntry {
        token: String,
        pid: u32,
        est_rss: u64,
        heavy: bool,
    }

    impl ActiveEntry {
        fn parse(line: &str) -> Option<ActiveEntry> {
            let mut fields = line.split('\t');
            let (token, pid, est_rss, heavy) = (fields.next()?, fields.next()?, fields.next()?, fields.next()?);
            Some(ActiveEntry { token: token.to_owned(), pid: pid.parse().ok()?, est_rss: est_rss.parse().ok()?, heavy: heavy == "1" })
        }

        /// Not running yet: a job that has waited [`STARVING`] for memory
        /// and goes before the ones that came after it.
        fn is_claim(&self) -> bool {
            self.token.starts_with(CLAIM)
        }
    }

    fn marker_is_alive(path: &Path) -> bool {
        let Ok(file) = File::options().read(true).write(true).open(path) else {
            return false;
        };
        match try_lock(&file) {
            Ok(false) => true,
            Ok(true) => {
                let _ = file.unlock();
                drop(file);
                let _ = fs::remove_file(path);
                false
            }
            Err(_) => false,
        }
    }

    /// The entries of `mem-state.tsv` whose job still holds its marker, in
    /// order, and whether any line was left out. Every running entry is
    /// checked, but without `every_claim` only the claims up to the first
    /// live one: only that one counts ([`try_reserve_as`]), and the next is
    /// checked once it comes first. A look at memory then costs the running
    /// jobs, not every job that waits, under `mem.lock`.
    fn load_live_reservations(root: &Path, active_dir: &Path, skip_token: Option<&str>, every_claim: bool) -> (Vec<ActiveEntry>, bool) {
        let (mut live, mut left_out) = (Vec::new(), false);
        let Ok(mut file) = File::open(root.join("mem-state.tsv")) else {
            return (live, left_out);
        };
        let mut text = String::new();
        if file.read_to_string(&mut text).is_err() {
            return (live, left_out);
        }
        let mut first_claim = false;
        for line in text.lines() {
            let Some(entry) = ActiveEntry::parse(line).filter(|e| skip_token != Some(e.token.as_str())) else {
                left_out = true;
                continue;
            };
            let claim = entry.is_claim();
            if (claim && first_claim && !every_claim) || marker_is_alive(&active_dir.join(&entry.token)) {
                first_claim |= claim;
                live.push(entry);
            } else {
                left_out = true;
            }
        }
        (live, left_out)
    }

    fn save_reservations(root: &Path, entries: &[ActiveEntry]) -> io::Result<()> {
        let mut file = open(&root.join("mem-state.tsv"))?;
        file.set_len(0)?;
        file.rewind()?;
        let mut buf = String::with_capacity(entries.len() * 40);
        for e in entries {
            use std::fmt::Write as _;
            let _ = writeln!(buf, "{}\t{}\t{}\t{}", e.token, e.pid, e.est_rss, u8::from(e.heavy));
        }
        file.write_all(buf.as_bytes())
    }

    /// The processes that hold memory, and the first claim's: the jobs
    /// count it as running, and the claims behind it hold nothing back (one
    /// whose job was killed keeps its line until it comes first). Read
    /// without `mem.lock`: a torn or stale line names no stopped process.
    pub(super) fn holders(root: &Path) -> Vec<u32> {
        let text = fs::read_to_string(root.join("mem-state.tsv")).unwrap_or_default();
        let mut first_claim = false;
        text.lines()
            .filter_map(|line| {
                let mut fields = line.split('\t');
                if fields.next()?.starts_with(CLAIM) && std::mem::replace(&mut first_claim, true) {
                    return None;
                }
                fields.next()?.parse().ok()
            })
            .collect()
    }

    /// Sweeps any unlocked stale files in `<root>/mem-active/`.
    /// Returns `true` when no live memory reservations remain.
    pub(super) fn sweep_stale_markers(root: &Path) -> bool {
        let active_dir = root.join("mem-active");
        let Ok(rd) = fs::read_dir(&active_dir) else { return true };
        let entries: Vec<PathBuf> = rd.flatten().map(|e| e.path()).collect();
        let state_nonempty = fs::metadata(root.join("mem-state.tsv")).is_ok_and(|md| md.len() > 0);
        if entries.is_empty() && !state_nonempty {
            return true;
        }
        let Ok(Some(lock)) = lock_mem(root, Duration::ZERO) else { return false };
        for path in &entries {
            let _ = marker_is_alive(path);
        }
        let (live, _) = load_live_reservations(root, &active_dir, None, true);
        let _ = save_reservations(root, &live);
        let _ = lock.unlock();
        live.is_empty()
    }

    #[cfg(test)]
    pub(super) fn try_reserve(root: &Path, source: &PolicySource, est_rss: u64) -> io::Result<ReserveOutcome> {
        try_reserve_as(root, source, est_rss, &mut None, Look::Full, MEM_LOCK_ACQUIRE_TIMEOUT, MEM_LOCK_DROP_TIMEOUT)
    }

    #[cfg(test)]
    pub(super) fn try_reserve_with_timeouts(
        root: &Path,
        source: &PolicySource,
        est_rss: u64,
        acquire_timeout: Duration,
        drop_timeout: Duration,
    ) -> io::Result<ReserveOutcome> {
        try_reserve_as(root, source, est_rss, &mut None, Look::Full, acquire_timeout, drop_timeout)
    }

    /// Reads `VmRSS` (bytes) from a single Linux `/proc/<pid>/status` file.
    #[cfg(target_os = "linux")]
    pub(super) fn parse_proc_status_vmrss(text: &str) -> u64 {
        for line in text.lines() {
            let Some(rest) = line.strip_prefix("VmRSS:") else { continue };
            if let Some(kib) = rest.split_whitespace().next().and_then(|v| v.parse::<u64>().ok()) {
                return kib.saturating_mul(1024);
            }
        }
        0
    }

    /// Best-effort live RSS (bytes) of `root_pid` and its direct/nested
    /// descendants (up to depth 8) so `FORGE_MAX_MEMORY` catches heavy active
    /// `rustc` jobs (including depth-5 `ld.lld` under `flock`) even on a cold
    /// `rss-weights.tsv` where every crate starts at `DEFAULT_ESTIMATED_RSS`.
    /// Skips the caller's own PID.
    #[cfg(target_os = "linux")]
    fn live_process_tree_rss(root_pid: u32) -> u64 {
        if root_pid == 0 || root_pid == std::process::id() {
            return 0;
        }
        let mut seen = Vec::with_capacity(8);
        let mut stack = vec![(root_pid, 0u8)];
        let mut total = 0u64;
        while let Some((pid, depth)) = stack.pop() {
            if seen.contains(&pid) || seen.len() >= 64 {
                continue;
            }
            seen.push(pid);
            if let Ok(status) = fs::read_to_string(format!("/proc/{pid}/status")) {
                total = total.saturating_add(parse_proc_status_vmrss(&status));
            }
            if depth >= 8 {
                continue;
            }
            if let Ok(tasks) = fs::read_dir(format!("/proc/{pid}/task")) {
                for task in tasks.flatten() {
                    if let Ok(children) = fs::read_to_string(task.path().join("children")) {
                        for tok in children.split_whitespace() {
                            if let Ok(child) = tok.parse::<u32>() && !seen.contains(&child) {
                                stack.push((child, depth + 1));
                            }
                        }
                    }
                }
            }
        }
        total
    }

    #[cfg(not(target_os = "linux"))]
    fn live_process_tree_rss(_root_pid: u32) -> u64 {
        0
    }

    /// Samples live RSS for each distinct running PID outside `mem.lock` so
    /// `Look::Quick` and the locked admission check reuse one procfs walk.
    fn sample_live_rss(table: &[ActiveEntry]) -> Vec<(u32, u64)> {
        let mut sampled = Vec::new();
        for e in table {
            if !e.is_claim() && !sampled.iter().any(|&(pid, _)| pid == e.pid) {
                sampled.push((e.pid, live_process_tree_rss(e.pid)));
            }
        }
        sampled
    }

    /// Why memory denies a job of `est_rss` beside the jobs of `table`, if
    /// it does. `claim`: the job's own, if it has one. `sampled_rss`:
    /// pre-sampled `(pid, rss)` pairs collected before taking `mem.lock`.
    fn verdict(
        policy: &MemoryPolicy,
        table: &[ActiveEntry],
        claim: Option<&MemoryReservation>,
        est_rss: u64,
        live_available: u64,
        sampled_rss: &[(u32, u64)],
    ) -> Option<Refusal> {
        let own = claim.map(|c| c.token.as_str());
        let ahead = table.iter().position(|e| Some(e.token.as_str()) == own).unwrap_or(table.len());
        let first = table[..ahead].iter().find(|e| e.is_claim());
        let running = table.iter().filter(|e| !e.is_claim());
        let active = running.chain(first).map(|e| {
            // A running job may already use more than its estimate.
            let observed = if e.is_claim() {
                e.est_rss
            } else {
                let live = sampled_rss
                    .iter()
                    .find_map(|&(pid, rss)| (pid == e.pid).then_some(rss))
                    .unwrap_or_else(|| live_process_tree_rss(e.pid));
                e.est_rss.max(live)
            };
            (observed, e.heavy || (!e.is_claim() && policy.is_heavy(observed)))
        });
        policy.refusal(active, est_rss, live_available)
    }

    /// Atomically checks memory policy against live active jobs and reserves
    /// `est_rss` if permitted. `claim`: the caller's claim, if it has one; a
    /// caller that memory denies gets one with [`Look::Claim`], and an
    /// admitted one gives it up for its reservation, in the same write of
    /// the table.
    ///
    /// The oldest claim goes first: the other jobs count it as running, so
    /// that they are only admitted alongside it, and they do not have the
    /// forward-progress guarantee while it waits. (Entries keep their
    /// order: the first claim is the oldest, and the claims after the
    /// caller's own entry are younger than it.)
    pub(super) fn try_reserve_as(
        root: &Path,
        source: &PolicySource,
        est_rss: u64,
        claim: &mut Option<MemoryReservation>,
        look: Look,
        acquire_timeout: Duration,
        drop_timeout: Duration,
    ) -> io::Result<ReserveOutcome> {
        // When no memory snapshot is available (and no explicit cap), admit
        // immediately rather than looping forever.
        let Some((policy, live_available)) = source.evaluate() else {
            return Ok(ReserveOutcome::AdmitBypass);
        };
        // A line whose job was killed only denies more: the look under
        // `mem.lock` removes it, and decides an admission. Sample live RSS
        // before acquiring `mem.lock` to avoid double-scanning on `Look::Quick`
        // and to keep procfs walks outside the lock.
        let text = fs::read_to_string(root.join("mem-state.tsv")).unwrap_or_default();
        let table: Vec<ActiveEntry> = text.lines().filter_map(ActiveEntry::parse).collect();
        let sampled_rss = sample_live_rss(&table);
        if look == Look::Quick
            && let Some(why) = verdict(&policy, &table, claim.as_ref(), est_rss, live_available, &sampled_rss)
        {
            return Ok(ReserveOutcome::Denied(why));
        }
        let active_dir = root.join("mem-active");
        if !active_dir.is_dir() {
            crate::store::create_private_dir_all(&active_dir)?;
        }
        let Some(lock) = lock_mem(root, acquire_timeout)? else {
            return Ok(ReserveOutcome::Busy(mem_mark(root)));
        };
        let result = (|| {
            let (mut live, mut changed) = load_live_reservations(root, &active_dir, None, false);
            let heavy = policy.is_heavy(est_rss);
            if let Some(why) = verdict(&policy, &live, claim.as_ref(), est_rss, live_available, &sampled_rss) {
                if look == Look::Claim && claim.is_none() {
                    *claim = register(root, &active_dir, &mut live, est_rss, heavy, true, drop_timeout).ok();
                    changed |= claim.is_some();
                }
                // The jobs that wait look every `POLL`: a table they read
                // as it is is not written again.
                if changed {
                    let _ = save_reservations(root, &live);
                }
                return Ok(ReserveOutcome::Denied(why));
            }
            // A claimant's reservation has a token of its own ([`CLAIM`]):
            // its marker is locked before the claim's goes, and the table
            // has one or the other, all under `mem.lock`.
            let reservation = register(root, &active_dir, &mut live, est_rss, heavy, false, drop_timeout)?;
            if let Some(own) = claim.as_ref() {
                live.retain(|e| e.token != own.token);
            }
            if let Err(err) = save_reservations(root, &live) {
                reservation.release();
                return Err(err);
            }
            if let Some(own) = claim.take() {
                own.release();
            }
            Ok(ReserveOutcome::Reserved(reservation))
        })();
        let _ = lock.unlock();
        result
    }

    /// A new entry of `live`, held by its locked marker: a claim, or a
    /// reservation. Under `mem.lock`.
    fn register(
        root: &Path,
        active_dir: &Path,
        live: &mut Vec<ActiveEntry>,
        est_rss: u64,
        heavy: bool,
        claim: bool,
        drop_timeout: Duration,
    ) -> io::Result<MemoryReservation> {
        let token = if claim { format!("{CLAIM}{}", unique_marker_token()) } else { unique_marker_token() };
        let marker_path = active_dir.join(&token);
        let marker = open(&marker_path)?;
        if !try_lock(&marker)? {
            return Err(io::Error::other("a new memory marker is locked"));
        }
        live.push(ActiveEntry { token: token.clone(), pid: std::process::id(), est_rss, heavy });
        Ok(MemoryReservation { root: root.to_path_buf(), token, marker_path, marker: Some(marker), drop_lock_timeout: drop_timeout })
    }

    /// What [`Gate::poll`] found.
    pub(super) enum Admit {
        Reserved(MemoryReservation),
        /// Admitted without a reservation: memory is not gated for this job.
        Bypass,
        Wait,
    }

    /// One job's way through the memory gate.
    pub(super) struct Gate<'a> {
        root: &'a Path,
        source: PolicySource,
        est_rss: u64,
        /// Since when memory holds it back.
        since: Option<Instant>,
        held: Option<Held>,
        /// Its place before the jobs that came after it, once it starves.
        claim: Option<MemoryReservation>,
        /// When it last looked at the table under `mem.lock` ([`LOOK`]).
        looked: Option<Instant>,
        /// Since when `mem.lock` has had the same holder, whose mark this is.
        busy: Option<(Instant, Vec<u8>)>,
        acquire_timeout: Duration,
        stuck: Duration,
    }

    impl<'a> Gate<'a> {
        pub(super) fn new(root: &'a Path, source: PolicySource, est_rss: u64) -> Gate<'a> {
            Gate { root, source, est_rss, since: None, held: None, claim: None, looked: None, busy: None, acquire_timeout: MEM_LOCK_ACQUIRE_TIMEOUT, stuck: STUCK }
        }

        /// The same, quicker to give up on `mem.lock`.
        #[cfg(test)]
        pub(super) fn with_timeouts(mut self, acquire_timeout: Duration, stuck: Duration) -> Gate<'a> {
            (self.acquire_timeout, self.stuck) = (acquire_timeout, stuck);
            self
        }

        pub(super) fn poll(&mut self) -> Admit {
            let look = if self.claim.is_none() && self.since.is_some_and(|since| since.elapsed() >= STARVING) {
                Look::Claim
            } else if self.looked.is_some_and(|at| at.elapsed() < LOOK) {
                Look::Quick
            } else {
                Look::Full
            };
            let outcome = try_reserve_as(self.root, &self.source, self.est_rss, &mut self.claim, look, self.acquire_timeout, MEM_LOCK_DROP_TIMEOUT);
            let busy = self.busy.take();
            let admit = match outcome {
                Ok(ReserveOutcome::Reserved(reservation)) => Admit::Reserved(reservation),
                Ok(ReserveOutcome::Denied(why)) => {
                    if look != Look::Quick {
                        self.looked = Some(Instant::now());
                    }
                    self.held = Some(Held { waited: Duration::ZERO, why });
                    self.since.get_or_insert_with(Instant::now);
                    Admit::Wait
                }
                // Others taking `mem.lock` in turn is no reason to go past
                // the gate: only a holder that keeps it is.
                Ok(ReserveOutcome::Busy(mark)) => {
                    let since = busy.filter(|(_, last)| *last == mark).map_or_else(Instant::now, |(since, _)| since);
                    if since.elapsed() >= self.stuck {
                        self.claim = None;
                        Admit::Bypass
                    } else {
                        self.busy = Some((since, mark));
                        Admit::Wait
                    }
                }
                // A memory-subsystem I/O error disables only memory gating,
                // and CPU scheduling stays.
                Ok(ReserveOutcome::AdmitBypass) | Err(_) => {
                    self.claim = None;
                    Admit::Bypass
                }
            };
            if let (Some(held), Some(since)) = (&mut self.held, self.since) {
                held.waited = since.elapsed();
            }
            admit
        }

        /// How long memory held the job back, if it did, and why it last did.
        pub(super) fn held(&self) -> Option<Held> {
            self.held
        }
    }

    /// Tells the front-end that memory held a job back, in the session log
    /// ([`SESSION_KIND`]): the build says so once, at its end. Not on
    /// stderr: cargo would replay it with the crate's output on every build
    /// that finds the crate fresh.
    pub(super) fn log_wait(session: &Path, crate_name: &str, held: Held) {
        if held.waited < NOTICE {
            return;
        }
        let (value, why) = match held.why {
            Refusal::Low(available) => (available, "low"),
            Refusal::Budget(budget) => (budget, "budget"),
            Refusal::Heavy(limit) => (limit, "heavy"),
        };
        let line = format!(
            "{SESSION_KIND}\t{crate_name}\t{value}\t{}\t{why}\n",
            held.waited.as_millis()
        );
        if let Ok(mut f) = File::options().create(!cfg!(windows)).append(true).open(session) {
            let _ = f.write_all(line.as_bytes());
        }
    }
}

/// Cargo, started by [`Build::spawn`].
pub struct Cargo {
    pub child: Child,
    #[cfg(windows)]
    _job: Option<crate::child_job::Job>,
}

#[cfg(any(target_vendor = "apple", target_os = "linux", target_os = "android"))]
use broker::Broker;

#[cfg(any(target_vendor = "apple", target_os = "linux", target_os = "android"))]
mod broker {
    use super::*;
    use std::io::Read;
    use std::os::unix::fs::OpenOptionsExt;
    use std::sync::{Condvar, Mutex};
    use std::thread::JoinHandle;

    /// How often a broker checks its FIFO during a burst and its grace period.
    const TICK: Duration = Duration::from_millis(3);
    const IDLE_TICK: Duration = Duration::from_millis(10);
    /// How many uncontended idle ticks to keep extra tokens warm in the FIFO
    /// across short serial gaps between parallel backend phases (~60 ms).
    const IDLE_GRACE: u8 = 20;

    /// Serves the jobserver of one rustc.
    #[derive(Debug)]
    pub struct Broker {
        pub fifo: PathBuf,
        /// The private directory of `fifo` in a shared temporary directory,
        /// removed after it.
        _tmp: Option<crate::private_tmp::PrivateDir>,
        /// Whose files rustc shares: it uses the slots its threads run on.
        pub scheduler: Arc<Scheduler>,
        over: Arc<(Mutex<bool>, Condvar)>,
        thread: Option<JoinHandle<()>>,
    }

    fn make_fifo(path: &Path) -> io::Result<File> {
        let name = std::ffi::CString::new(path.as_os_str().as_encoded_bytes()).map_err(io::Error::other)?;
        // SAFETY: a C string.
        if unsafe { libc::mkfifo(name.as_ptr(), 0o600 as libc::mode_t) } != 0 {
            return Err(io::Error::last_os_error());
        }
        // Not blocking: this open file description is not rustc's.
        File::options().read(true).write(true).custom_flags(libc::O_NONBLOCK).open(path)
    }

    impl Broker {
        /// `None`: rustc keeps the jobserver of cargo.
        pub fn start(scheduler: &Scheduler) -> Option<Broker> {
            let scheduler = Arc::new(scheduler.kept_open().ok()?);
            let name = format!("jobserver-{}", std::process::id());
            // The path is a word of `CARGO_MAKEFLAGS`.
            let usable = |dir: &Path| dir.to_str().is_some_and(|d| !d.contains(char::is_whitespace));
            let home = scheduler.build.as_ref().map(|b| b.dir.clone()).filter(|dir| usable(dir));
            let (fifo, tmp) = match home {
                Some(dir) => (dir.join(name), None),
                // Not at a predictable path of a shared `/tmp`, where another
                // user could have put a symlink or a FIFO of their own.
                None => {
                    let tmp = crate::private_tmp::PrivateDir::new("jobserver").ok().filter(|tmp| usable(tmp.path()))?;
                    (tmp.path().join(name), Some(tmp))
                }
            };
            let _ = fs::remove_file(&fifo);
            let file = make_fifo(&fifo).ok()?;
            let over = Arc::new((Mutex::new(false), Condvar::new()));
            let mut broker = Broker { fifo, _tmp: tmp, scheduler: scheduler.clone(), over: over.clone(), thread: None };
            let max = scheduler.build.as_ref().map_or(scheduler.machine.n, |b| b.n.min(scheduler.machine.n)) - 1;
            if max > 0 {
                broker.thread = Some(std::thread::Builder::new().spawn(move || serve(&scheduler, file, max, &over)).ok()?);
            }
            Some(broker)
        }
    }

    impl Drop for Broker {
        fn drop(&mut self) {
            *self.over.0.lock().unwrap() = true;
            self.over.1.notify_all();
            if let Some(thread) = self.thread.take() {
                let _ = thread.join();
            }
            let _ = fs::remove_file(&self.fifo);
        }
    }

    fn serve(scheduler: &Scheduler, mut fifo: File, max: usize, over: &(Mutex<bool>, Condvar)) {
        // One per token rustc has, in the FIFO or in use.
        let mut granted: Vec<Permit> = Vec::new();
        let mut idle_ticks: u8 = 0;
        loop {
            let mut tokens = [b'+'; 256];
            let idle = fifo.read(&mut tokens).unwrap_or(0);
            let contended = scheduler.contended();
            let in_grace = idle_ticks < IDLE_GRACE;
            let mut give = if contended {
                idle_ticks = 0;
                0
            } else if idle > 0 && in_grace {
                // Keep tokens warm across short serial gaps between parallel
                // phases. The waiting lock signals demand for machine slots
                // without probing the whole pool on every tick.
                idle_ticks += 1;
                idle
            } else {
                // One spare token: rustc's next thread does not wait for a tick.
                idle.min(1)
            };
            granted.truncate(granted.len() - (idle - give).min(granted.len()));
            if idle == 0 {
                idle_ticks = 0;
                if !contended {
                    // Start with one spare token; once rustc consumes it,
                    // grant all available uncontended slots up to `max` so
                    // parallel optimizer/codegen phases hit full width in one tick.
                    let want = if granted.is_empty() { 1 } else { max - granted.len() };
                    for _ in 0..want {
                        let Ok(Some(permit)) = scheduler.try_acquire() else { break };
                        granted.push(permit);
                        give += 1;
                    }
                }
            }
            if give > 0 {
                const PLUS: [u8; 64] = [b'+'; 64];
                let mut rem = give;
                while rem > 0 {
                    let n = rem.min(PLUS.len());
                    if fifo.write_all(&PLUS[..n]).is_err() {
                        break;
                    }
                    rem -= n;
                }
            }
            // Keep polling quickly while any tokens are in use. Once the
            // grace period ends, an idle broker holds at most one spare.
            let delay = if granted.is_empty() || (idle == 1 && granted.len() == 1 && !in_grace) {
                IDLE_TICK
            } else {
                TICK
            };
            let guard = over.0.lock().unwrap();
            if *guard || *over.1.wait_timeout(guard, delay).unwrap().0 {
                return;
            }
        }
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        fn until(what: &str, mut done: impl FnMut() -> bool) {
            let t = Instant::now();
            while !done() {
                assert!(t.elapsed() < Duration::from_secs(10), "{what}");
                std::thread::sleep(Duration::from_millis(2));
            }
        }

        #[test]
        fn a_rustc_gets_the_slots_nobody_uses_and_gives_them_back() {
            let dir = crate::store::test_dir("scheduler-broker");
            let build = Build::start(&dir, 4, 3).unwrap();
            let scheduler = build.scheduler();
            let first = scheduler.acquire().unwrap();
            let broker = Broker::start(&scheduler).unwrap();
            let mut client = File::options().read(true).write(true).custom_flags(libc::O_NONBLOCK).open(&broker.fifo).unwrap();
            let mut token = [0];
            // `-j 3`: two threads besides the first, though the machine has three.
            let mut held = 0;
            until("two tokens", || {
                held += client.read(&mut token).unwrap_or(0);
                held == 2
            });
            std::thread::sleep(TICK * 4);
            assert_eq!(client.read(&mut token).unwrap_or(0), 0);
            assert!(scheduler.try_acquire().unwrap().is_none());
            // Another build's rustc takes the last slot of the machine, and
            // a second one waits until rustc gives a token back.
            let other = Scheduler::new(&dir, 4, None);
            let taken = other.acquire().unwrap();
            std::thread::scope(|s| {
                let waiter = s.spawn(|| other.acquire().unwrap());
                std::thread::sleep(TICK * 4);
                assert!(!waiter.is_finished());
                client.write_all(b"+").unwrap();
                drop(waiter.join().unwrap());
            });
            drop((taken, broker, first));
            // The end of the rustc gives everything back, the token it did
            // not return too.
            let all: Vec<_> = (0..4).map(|_| other.try_acquire().unwrap().unwrap()).collect();
            assert!(other.try_acquire().unwrap().is_none());
            drop((all, build));
            assert_eq!(fs::read_dir(dir.join("builds")).unwrap().count(), 0);
            fs::remove_dir_all(dir).unwrap();
        }

        #[test]
        fn broker_ramps_to_full_width_and_yields_on_contention() {
            let dir = crate::store::test_dir("scheduler-broker-ramp");
            let build = Build::start(&dir, 8, 8).unwrap();
            let scheduler = build.scheduler();
            let first = scheduler.acquire().unwrap();
            let broker = Broker::start(&scheduler).unwrap();
            let mut client = File::options().read(true).write(true).custom_flags(libc::O_NONBLOCK).open(&broker.fifo).unwrap();
            let mut buf = [b'+'; 7];
            // Consuming the spare lets the broker ramp up to full width.
            until("first token", || client.read(&mut buf[..1]).unwrap_or(0) == 1);
            let mut held = 1;
            until("all extra tokens", || {
                held += client.read(&mut buf[..7 - held]).unwrap_or(0);
                held == 7
            });
            let other = Scheduler::new(&dir, 8, None);
            assert!(other.try_acquire().unwrap().is_none());

            // Register a waiter before returning tokens so the broker sees
            // contention even if it reads the returned tokens immediately.
            let waiting = Handle::new(open(&dir.join("waiting")).unwrap()).lock_shared().unwrap();
            client.write_all(&buf).unwrap();
            let mut got = Vec::new();
            until("all returned slots released under contention", || {
                got.extend(other.try_acquire().unwrap());
                got.len() == held
            });
            drop(waiting);
            drop((got, broker, first, build));
            fs::remove_dir_all(dir).unwrap();
        }

        #[test]
        fn without_a_build_the_fifo_is_in_a_private_directory_removed_after_it() {
            use std::os::unix::fs::{FileTypeExt, PermissionsExt};
            let dir = crate::store::test_dir("scheduler-broker-tmp");
            fs::create_dir_all(dir.join("slots")).unwrap();
            let scheduler = Scheduler::new(&dir, 2, None);
            let broker = Broker::start(&scheduler).unwrap();
            let private = broker.fifo.parent().unwrap().to_path_buf();
            assert_ne!(private, std::env::temp_dir());
            assert!(private.starts_with(std::env::temp_dir()));
            let meta = fs::symlink_metadata(&private).unwrap();
            assert!(meta.is_dir());
            assert_eq!(meta.permissions().mode() & 0o777, 0o700);
            assert!(fs::symlink_metadata(&broker.fifo).unwrap().file_type().is_fifo());
            drop(broker);
            assert!(!private.exists());
            fs::remove_dir_all(dir).unwrap();
        }
    }
}

/// Marker file written when a clean build ends (after its initial sweep saw
/// no other live builds or memory markers). Its mtime reflects when that clean
/// build finished, so dead build directories stay at most one build duration
/// plus `SWEEP_INTERVAL` before the next sweep removes them.
const SWEEP_STAMP: &str = "sweep.stamp";
/// Amortize stale-build and memory-marker sweeps to at most once per minute
/// after the last clean build ended.
const SWEEP_INTERVAL: Duration = Duration::from_secs(60);

fn sweep_is_fresh(root: &Path, now: SystemTime, ttl: Duration) -> bool {
    if ttl.is_zero() {
        return false;
    }
    fs::metadata(root.join(SWEEP_STAMP))
        .ok()
        .and_then(|md| md.modified().ok())
        .and_then(|mtime| now.duration_since(mtime).ok())
        .is_some_and(|age| age < ttl)
}

/// The front-end's side: one build.
pub struct Build {
    root: PathBuf,
    dir: PathBuf,
    slots: usize,
    jobs: usize,
    /// Locked for as long as the build runs.
    owner: Option<Slot>,
    /// Cargo is given a jobserver from outside.
    jobserver: bool,
    /// Write `SWEEP_STAMP` on a clean drop so follow-up builds can skip
    /// redundant stale-build and memory-marker sweeps for `SWEEP_INTERVAL`.
    write_sweep_stamp: bool,
}

impl Build {
    /// `root`: the scheduler's directory.
    pub fn start(root: &Path, slots: usize, jobs: usize) -> io::Result<Build> {
        Self::start_with_ttl(root, slots, jobs, SWEEP_INTERVAL)
    }

    fn create_build_dir(builds: &Path) -> io::Result<(PathBuf, Slot)> {
        let nanos = SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_nanos());
        let dir = builds.join(format!("{}-{nanos}", std::process::id()));
        #[cfg_attr(not(unix), allow(unused_mut))]
        let mut private = fs::DirBuilder::new();
        #[cfg(unix)]
        std::os::unix::fs::DirBuilderExt::mode(&mut private, 0o700);
        private.create(&dir)?;
        let owner = Handle::new(open(&dir.join("owner"))?).lock_shared()?;
        Ok((dir, owner))
    }

    fn start_with_ttl(root: &Path, slots: usize, jobs: usize, sweep_ttl: Duration) -> io::Result<Build> {
        let builds = root.join("builds");
        let slots_dir = root.join("slots");
        // Fast path: when a recent build already verified `builds/` and
        // `mem-active/` were clean, skip directory re-creation, `read_dir(builds)`,
        // per-entry owner probing, and `mem::sweep_stale_markers`. Take a shared
        // lock on `builds.lock` so a concurrent sweeper (which takes an exclusive
        // lock) cannot race with creating our directory and locking `owner`.
        if sweep_is_fresh(root, SystemTime::now(), sweep_ttl) && slots_dir.is_dir() {
            let fast = (|| -> io::Result<Build> {
                let making = open(&root.join("builds.lock"))?;
                making.lock_shared()?;
                let (dir, owner) = Self::create_build_dir(&builds)?;
                Ok(Build {
                    root: root.into(),
                    dir,
                    slots,
                    jobs,
                    owner: Some(owner),
                    jobserver: false,
                    write_sweep_stamp: false,
                })
            })();
            match fast {
                Ok(build) => return Ok(build),
                Err(e) if e.kind() == io::ErrorKind::NotFound => {}
                Err(e) => return Err(e),
            }
        }
        create_root(root)?;
        crate::store::create_private_dir_all(&slots_dir)?;
        crate::store::create_private_dir_all(&builds)?;
        // A directory whose owner nobody has locked is a dead build's: not
        // one that is just being made, under this lock.
        let making = open(&root.join("builds.lock"))?;
        making.lock()?;
        let mut other_live = false;
        for entry in fs::read_dir(&builds)?.flatten() {
            let owner = File::options().write(true).open(entry.path().join("owner"));
            let dead = match &owner {
                Ok(f) => try_lock(f).unwrap_or(false),
                Err(e) => e.kind() == io::ErrorKind::NotFound,
            };
            if dead {
                // (Still locked: see `keep`.)
                let _ = fs::remove_dir_all(entry.path());
            } else {
                other_live = true;
            }
        }
        let (dir, owner) = Self::create_build_dir(&builds)?;
        let mem_clean = if mem::memory_gating_enabled() {
            mem::sweep_stale_markers(root)
        } else {
            true
        };
        Ok(Build {
            root: root.into(),
            dir,
            slots,
            jobs,
            owner: Some(owner),
            jobserver: false,
            write_sweep_stamp: !other_live && mem_clean,
        })
    }

    /// Cargo uses a jobserver from outside, which its rustcs keep.
    pub fn with_jobserver(mut self, jobserver: bool) -> Build {
        self.jobserver = jobserver;
        self
    }

    /// Cargo and what it runs keep the build's directory, if this process
    /// is killed before they end.
    pub fn configure(&self, cmd: &mut Command) {
        cmd.env(DIR, &self.root).env(SLOTS, self.slots.to_string()).env(BUILD, &self.dir).env(JOBS, self.jobs.to_string());
        if self.jobserver {
            cmd.env(JOBSERVER, "1");
        } else {
            cmd.env_remove(JOBSERVER);
        }
        if let Some(owner) = &self.owner {
            share_with_children(&owner.0.file);
        }
    }

    /// Starts cargo. `build`: `cmd` is configured for it. Where cargo cannot
    /// hold the lock on the build's directory, it ends with this process.
    pub fn spawn(build: Option<&Build>, cmd: &mut Command) -> io::Result<Cargo> {
        #[cfg(windows)]
        if build.is_some() {
            match crate::child_job::spawn(cmd) {
                Ok((child, job)) => return Ok(Cargo { child, _job: Some(job) }),
                // It could outlive the lock: it does not use the directory.
                Err(_) => disable(cmd),
            }
        }
        let _ = build;
        Ok(Cargo {
            child: crate::child::spawn(cmd)?,
            #[cfg(windows)]
            _job: None,
        })
    }

    #[cfg(test)]
    fn scheduler(&self) -> Scheduler {
        Scheduler::new(&self.root, self.slots, Some((&self.dir, self.jobs)))
    }
}

impl Drop for Build {
    fn drop(&mut self) {
        let Some(owner) = self.owner.take().map(|owner| owner.0.clone()) else { return };
        // Not while a wrapper that cargo left behind uses it.
        if let Ok(Some(_lock)) = owner.try_lock() {
            let _ = fs::remove_dir_all(&self.dir);
            if self.write_sweep_stamp {
                let _ = write_private(&self.root.join(SWEEP_STAMP), b"");
            }
        } else {
            let _ = fs::remove_file(self.root.join(SWEEP_STAMP));
        }
    }
}

/// No scheduling for what `cmd` runs, whatever this process inherited.
pub fn disable(cmd: &mut Command) {
    cmd.env_remove(DIR).env_remove(SLOTS).env_remove(BUILD).env_remove(JOBS).env_remove(JOBSERVER);
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    #[test]
    fn concurrent_builds_share_the_slots() {
        let dir = crate::store::test_dir("scheduler-share");
        let builds: Vec<Build> = (0..4).map(|_| Build::start(&dir, 3, 8).unwrap()).collect();
        let (active, peak) = (AtomicUsize::new(0), AtomicUsize::new(0));
        std::thread::scope(|s| {
            for build in &builds {
                for _ in 0..4 {
                    s.spawn(|| {
                        for _ in 0..4 {
                            let permit = build.scheduler().acquire().unwrap();
                            peak.fetch_max(active.fetch_add(1, Ordering::SeqCst) + 1, Ordering::SeqCst);
                            std::thread::sleep(Duration::from_millis(3));
                            active.fetch_sub(1, Ordering::SeqCst);
                            drop(permit);
                        }
                    });
                }
            }
        });
        assert_eq!(peak.into_inner(), 3);
        drop(builds);
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn a_build_stays_within_its_own_jobs() {
        let dir = crate::store::test_dir("scheduler-jobs");
        let (one, two) = (Build::start(&dir, 4, 1).unwrap(), Build::start(&dir, 4, 8).unwrap());
        let first = one.scheduler().try_acquire().unwrap().unwrap();
        assert!(one.scheduler().try_acquire().unwrap().is_none());
        let rest: Vec<_> = (0..3).map(|_| two.scheduler().try_acquire().unwrap().unwrap()).collect();
        assert!(two.scheduler().try_acquire().unwrap().is_none());
        drop(rest);
        assert!(one.scheduler().try_acquire().unwrap().is_none());
        drop(first);
        // A build with fewer slots for the machine uses the first ones, and
        // the others leave them free while they can.
        let eco = Scheduler::new(&dir, 2, None);
        let max: Vec<_> = (0..2).map(|_| two.scheduler().try_acquire().unwrap().unwrap()).collect();
        let small: Vec<_> = (0..2).map(|_| eco.try_acquire().unwrap().unwrap()).collect();
        assert!(eco.try_acquire().unwrap().is_none());
        drop((max, small, one, two));
        fs::remove_dir_all(dir).unwrap();
    }

    const HOLDER: &str = "FORGE_TEST_SCHEDULER_HOLDER";
    const ORPHAN: &str = "FORGE_TEST_SCHEDULER_ORPHAN";

    fn this_test_binary(test: &str) -> Command {
        let mut cmd = Command::new(std::env::current_exe().unwrap());
        cmd.args(["--exact", &format!("scheduler::tests::{test}")]).stdout(std::process::Stdio::null());
        cmd
    }

    /// Not a test of its own: the compiler of the next one. It ends when it
    /// is told to.
    #[test]
    fn helper_compiles_until_told() {
        let Some(dir) = std::env::var_os(ORPHAN) else { return };
        // It has a second thread, where it can be given a token for one.
        #[cfg(any(target_vendor = "apple", target_os = "linux", target_os = "android"))]
        {
            use std::io::Read;
            let flags = std::env::var("CARGO_MAKEFLAGS").unwrap();
            let mut fifo = File::options().read(true).write(true).open(flags.split("fifo:").nth(1).unwrap()).unwrap();
            fifo.read_exact(&mut [0]).unwrap();
            fs::write(Path::new(&dir).join("token"), b"").unwrap();
        }
        let t = Instant::now();
        while !Path::new(&dir).join("end").exists() && t.elapsed() < Duration::from_secs(60) {
            std::thread::sleep(Duration::from_millis(5));
        }
    }

    /// Not a test of its own: the process the next one kills.
    #[test]
    fn helper_holds_a_slot_until_killed() {
        let Some(dir) = std::env::var_os(HOLDER) else { return };
        let dir = Path::new(&dir);
        let build = Build::start(dir, 2, 2).unwrap();
        let mut lease = Lease::of(&build.scheduler(), keep(&build.dir), false);
        let mut compiler = lease.spawn(this_test_binary("helper_compiles_until_told").env(ORPHAN, dir)).unwrap();
        while cfg!(any(target_vendor = "apple", target_os = "linux", target_os = "android")) && !dir.join("token").exists() {
            std::thread::sleep(Duration::from_millis(5));
        }
        fs::write(dir.join("held.tmp"), compiler.id().to_string()).unwrap();
        fs::rename(dir.join("held.tmp"), dir.join("held")).unwrap();
        compiler.wait().unwrap();
        std::thread::sleep(Duration::from_secs(60));
    }

    #[test]
    fn a_killed_wrapper_s_slots_and_directory_are_its_compiler_s_until_it_ends() {
        let dir = crate::store::test_dir("scheduler-killed");
        let mut child = this_test_binary("helper_holds_a_slot_until_killed").env(HOLDER, &dir).spawn().unwrap();
        let t = Instant::now();
        while !dir.join("held").exists() {
            assert!(t.elapsed() < Duration::from_secs(20));
            std::thread::sleep(Duration::from_millis(5));
        }
        // (Elsewhere, the compiler has one slot and the other is free.)
        let extra = cfg!(any(target_vendor = "apple", target_os = "linux", target_os = "android"));
        let scheduler = Scheduler::new(&dir, 2, None);
        let _other = if extra { None } else { scheduler.try_acquire().unwrap() };
        assert!(scheduler.try_acquire().unwrap().is_none());
        // (On Windows, a locked file cannot be read.)
        #[cfg(unix)]
        {
            let compiler: u32 = fs::read_to_string(dir.join("held")).unwrap().parse().unwrap();
            let holders = scheduler.machine.holders();
            assert!(holders.contains(&child.id()) && holders.contains(&compiler), "{holders:?}");
            assert!(!stopped(&holders));
        }
        let builds = || fs::read_dir(dir.join("builds")).unwrap().count();
        // A build that starts meanwhile leaves it alone.
        drop(Build::start(&dir, 2, 2).unwrap());
        assert_eq!(builds(), 1);
        // Concurrent callers wait for it...
        let got = AtomicUsize::new(0);
        std::thread::scope(|s| {
            for _ in 0..3 {
                s.spawn(|| {
                    let permit = scheduler.acquire().unwrap();
                    got.fetch_add(1, Ordering::SeqCst);
                    drop(permit);
                });
            }
            std::thread::sleep(Duration::from_millis(100));
            assert_eq!(got.load(Ordering::SeqCst), 0);
            assert!(scheduler.contended());
            // ...also once it is dead (SIGKILL on Unix), while its compiler
            // runs. (On Windows, that one is dead too.)
            child.kill().unwrap();
            child.wait().unwrap();
            if cfg!(unix) {
                std::thread::sleep(Duration::from_millis(100));
                assert_eq!(got.load(Ordering::SeqCst), 0);
                drop(Build::start(&dir, 2, 2).unwrap());
                assert_eq!(builds(), 1);
                fs::write(dir.join("end"), b"").unwrap();
            }
        });
        assert_eq!(got.into_inner(), 3);
        assert!(!scheduler.contended());
        // The dead processes' ids were in the file; the new holder's is now.
        let _permit = scheduler.try_acquire().unwrap().unwrap();
        #[cfg(unix)]
        assert_eq!(scheduler.machine.holders(), [std::process::id()]);
        let build = Build::start(&dir, 2, 2).unwrap();
        assert_eq!(builds(), 1);
        drop((build, _permit, _other));
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn a_wrapper_keeps_the_directory_of_its_build() {
        let dir = crate::store::test_dir("scheduler-alive");
        let build = Build::start(&dir, 2, 2).unwrap();
        let path = build.dir.clone();
        let wrapper = keep(&path).unwrap();
        // Cargo ended before its wrapper, and so did the front-end.
        drop(build);
        assert!(path.join("owner").exists());
        drop(Build::start(&dir, 2, 2).unwrap());
        assert!(path.join("owner").exists());
        drop(wrapper);
        drop(Build::start(&dir, 2, 2).unwrap());
        assert!(!path.exists());
        assert!(keep(&path).is_none());
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn a_slot_is_held_once_by_the_files_kept_open() {
        let dir = crate::store::test_dir("scheduler-open");
        let build = Build::start(&dir, 3, 2).unwrap();
        let scheduler = build.scheduler().kept_open().unwrap();
        // Locking a file again through the same descriptor would succeed.
        let held = [scheduler.try_acquire().unwrap().unwrap(), scheduler.try_acquire().unwrap().unwrap()];
        assert!(scheduler.try_acquire().unwrap().is_none());
        drop(held);
        drop(build.scheduler().try_acquire().unwrap().unwrap());
        // A shorter id over a longer text.
        let slot = scheduler.machine.try_acquire().unwrap().unwrap();
        slot.note(1);
        drop(slot);
        let _slot = scheduler.machine.try_acquire().unwrap().unwrap();
        #[cfg(unix)]
        assert_eq!(scheduler.machine.holders(), [std::process::id()]);
        drop((_slot, build));
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn a_pool_kept_open_uses_every_slot() {
        let dir = crate::store::test_dir("scheduler-open-all");
        fs::create_dir_all(dir.join("slots")).unwrap();
        // More than the previous 64-file cap: every slot is pre-opened so
        // children inherit all of them and try_acquire does not open per tick.
        let n = 80;
        let scheduler = Scheduler::new(&dir, n, None).kept_open().unwrap();
        let open = scheduler.machine.open.as_ref().expect("kept_open populates open handles");
        assert_eq!(open.len(), n, "kept_open only opened {} of {n} slots", open.len());
        let held: Vec<_> = std::iter::from_fn(|| scheduler.try_acquire().unwrap()).collect();
        assert_eq!(held.len(), n, "a kept-open pool stopped at {} of {n} slots", held.len());
        for permit in &held {
            assert!(
                open.iter().any(|h| Arc::ptr_eq(h, &permit.machine.0)),
                "acquired slot was opened outside Pool::open and would not be inherited",
            );
        }
        drop(held);
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn proc_stat_names_the_state_after_the_command() {
        assert!(proc_stat_stopped("1234 (sleep) T 1 1234 1234 0 -1"));
        assert!(proc_stat_stopped("1234 (a) b) t 1 1234"));
        assert!(!proc_stat_stopped("1234 (rustc) S 1 1234 1234 0 -1"));
        assert!(!proc_stat_stopped("1234 (T) R 1"));
        assert!(!proc_stat_stopped("garbage"));
    }

    #[cfg(unix)]
    #[test]
    fn a_stopped_process_is_noticed() {
        let mut child = Command::new("sleep").arg("60").spawn().unwrap();
        // The shell's `kill`: a slim Linux image has no `/bin/kill`.
        let signal = |name: &str| assert!(Command::new("sh").args(["-c", &format!("kill {name} {}", child.id())]).status().unwrap().success());
        assert!(!stopped(&[child.id()]));
        signal("-STOP");
        let t = Instant::now();
        while !stopped(&[std::process::id(), child.id()]) {
            assert!(t.elapsed() < Duration::from_secs(10));
        }
        signal("-CONT");
        child.kill().unwrap();
        child.wait().unwrap();
        assert!(!stopped(&[]));
    }

    #[test]
    fn parse_memory_limit_handles_units_and_rejects_invalid() {
        assert_eq!(mem::parse_memory_limit("8G"), Some(8 << 30));
        assert_eq!(mem::parse_memory_limit("8GiB"), Some(8 << 30));
        assert_eq!(mem::parse_memory_limit("8gb"), Some(8 << 30));
        assert_eq!(mem::parse_memory_limit("4096M"), Some(4096 << 20));
        assert_eq!(mem::parse_memory_limit("4096MiB"), Some(4096 << 20));
        assert_eq!(mem::parse_memory_limit(" 512K "), Some(512 << 10));
        assert_eq!(mem::parse_memory_limit("1.5G"), Some(1536 << 20));
        assert_eq!(mem::parse_memory_limit("1T"), Some(1u64 << 40));
        assert_eq!(mem::parse_memory_limit("1048576"), Some(1048576));
        assert_eq!(mem::parse_memory_limit("1048576B"), Some(1048576));
        assert_eq!(mem::parse_memory_limit(""), None);
        assert_eq!(mem::parse_memory_limit("0"), None);
        assert_eq!(mem::parse_memory_limit("0G"), None);
        assert_eq!(mem::parse_memory_limit("-4G"), None);
        assert_eq!(mem::parse_memory_limit("NaN"), None);
        assert_eq!(mem::parse_memory_limit("abc"), None);
    }

    #[test]
    fn proc_meminfo_and_cgroup_v2_v1_take_tighter_bound() {
        let meminfo = "\
MemTotal:       32768000 kB
MemFree:         4000000 kB
MemAvailable:   16384000 kB
Buffers:          500000 kB
Cached:          8000000 kB
";
        let host = mem::parse_proc_meminfo(meminfo).unwrap();
        assert_eq!(host.total_bytes, 32_768_000 * 1024);
        assert_eq!(host.available_bytes, 16_384_000 * 1024);

        // Fallback when MemAvailable is absent (older kernels).
        let legacy = "MemTotal: 8000000 kB\nMemFree: 1000000 kB\nBuffers: 200000 kB\nCached: 800000 kB\n";
        let legacy_snap = mem::parse_proc_meminfo(legacy).unwrap();
        assert_eq!(legacy_snap.available_bytes, 2_000_000 * 1024);

        // Cgroup v2 with parent limit and leaf `max` + reclaimable `inactive_file`.
        let dir = crate::store::test_dir("scheduler-cgroup-v2");
        let parent = dir.join("user.slice");
        let leaf = parent.join("app.scope");
        fs::create_dir_all(&leaf).unwrap();
        fs::write(parent.join("memory.max"), format!("{}\n", 4u64 << 30)).unwrap();
        fs::write(parent.join("memory.current"), format!("{}\n", 3u64 << 30)).unwrap();
        fs::write(parent.join("memory.stat"), format!("anon {}\ninactive_file {}\n", 1u64 << 30, 1u64 << 30)).unwrap();
        fs::write(leaf.join("memory.max"), "max\n").unwrap();
        fs::write(leaf.join("memory.current"), format!("{}\n", 512u64 << 20)).unwrap();

        let cg_v2 = mem::cgroup_memory_in_root(&dir, "0::/user.slice/app.scope\n", host.total_bytes).unwrap();
        assert_eq!(cg_v2.total_bytes, 4u64 << 30);
        // effective_used = 3 GiB - 1 GiB inactive_file = 2 GiB => avail = 2 GiB.
        assert_eq!(cg_v2.available_bytes, 2u64 << 30);
        let combined = mem::combine_host_and_cgroup(host, Some(cg_v2));
        assert_eq!(combined.total_bytes, 4u64 << 30);
        assert_eq!(combined.available_bytes, 2u64 << 30);
        fs::remove_dir_all(&dir).unwrap();

        // Cgroup v1 fallback when v2 files are absent.
        let dir1 = crate::store::test_dir("scheduler-cgroup-v1");
        let v1_dir = dir1.join("memory/docker/abc");
        fs::create_dir_all(&v1_dir).unwrap();
        fs::write(v1_dir.join("memory.limit_in_bytes"), format!("{}\n", 6u64 << 30)).unwrap();
        fs::write(v1_dir.join("memory.usage_in_bytes"), format!("{}\n", 5u64 << 30)).unwrap();
        fs::write(v1_dir.join("memory.stat"), format!("total_inactive_file {}\n", 2u64 << 30)).unwrap();

        let cg_v1 = mem::cgroup_memory_in_root(&dir1, "4:memory:/docker/abc\n", host.total_bytes).unwrap();
        assert_eq!(cg_v1.total_bytes, 6u64 << 30);
        assert_eq!(cg_v1.available_bytes, 3u64 << 30);
        // Unlimited v1 sentinel (~2^63) is ignored.
        assert_eq!(mem::parse_cgroup_limit("9223372036854771712\n"), None);
        fs::remove_dir_all(&dir1).unwrap();
    }

    #[test]
    fn ru_maxrss_unit_conversion_linux_vs_macos() {
        // Linux reports KiB.
        assert_eq!(mem::ru_maxrss_to_bytes_for(1024, false), Some(1024 * 1024));
        // macOS reports bytes.
        assert_eq!(mem::ru_maxrss_to_bytes_for(1024 * 1024, true), Some(1024 * 1024));
        assert_eq!(mem::ru_maxrss_to_bytes_for(0, false), None);
        assert_eq!(mem::ru_maxrss_to_bytes_for(-5, true), None);
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn parse_proc_status_vmrss_reads_kib_and_ignores_missing() {
        let status = "Name:\trustc\nVmPeak:\t   512000 kB\nVmRSS:\t   123456 kB\nThreads:\t4\n";
        assert_eq!(mem::parse_proc_status_vmrss(status), 123_456 * 1024);
        assert_eq!(mem::parse_proc_status_vmrss("Name:\tsh\nVmPeak:\t10 kB\n"), 0);
        assert_eq!(mem::parse_proc_status_vmrss("VmRSS:\tnotanumber kB\n"), 0);
    }

    #[test]
    fn memory_policy_gates_budget_heavy_crates_and_guarantees_forward_progress() {
        use mem::Refusal::{Budget, Heavy, Low};
        let snap = mem::MemorySnapshot {
            total_bytes: 16 << 30,
            available_bytes: 12 << 30,
        };
        let policy = mem::MemoryPolicy::from_snapshot(snap, Some(4 << 30));
        assert_eq!(policy.budget_bytes, 4 << 30);
        let refusal = |running: &[u64], est, available| {
            let active = running.iter().map(|&rss| (rss, policy.is_heavy(rss)));
            policy.refusal(active, est, available)
        };

        // Even a job larger than the budget runs when idle, with no free RAM.
        assert_eq!(refusal(&[], 10 << 30, 0), None);

        // Below the headroom, both jobs must fit above the critical floor.
        let floor = policy.critical_bytes();
        let small = 256 << 20;
        assert_eq!(refusal(&[small], small, policy.headroom_bytes), None);
        assert_eq!(refusal(&[small], small, policy.headroom_bytes - 1), None);
        assert_eq!(refusal(&[small], small, floor + 2 * small), None);
        let tight = floor + 2 * small - 1;
        assert_eq!(refusal(&[small], small, tight), Some(Low(tight)));
        assert_eq!(refusal(&[16 << 20], 16 << 20, floor), Some(Low(floor)));

        let free = snap.available_bytes;
        let heavy = 1536 << 20; // 1.5 GiB exceeds 35% of 4 GiB.
        assert!(policy.is_heavy(heavy));
        assert_eq!(refusal(&[heavy], heavy, free), Some(Heavy(1)));
        assert_eq!(refusal(&[heavy], small, free), None);
        assert_eq!(refusal(&[1500 << 20; 2], 700 << 20, free), None);
        assert_eq!(
            refusal(&[1750 << 20; 2], 700 << 20, free),
            Some(Budget(4 << 30))
        );

        // Under an explicit cap (`FORGE_MAX_MEMORY`), unseen small crates wait
        // once active jobs reach 3/4 of the budget regardless of host free RAM
        // (even when no single active job is individually heavy).
        let unseen = mem::DEFAULT_ESTIMATED_RSS;
        let tight_avail = policy.headroom_bytes;
        assert!(tight_avail < policy.headroom_bytes * 2);
        assert_eq!(refusal(&[(3 << 30) - 1], unseen, tight_avail), None);
        assert_eq!(refusal(&[3 << 30], unseen, tight_avail), Some(Budget(4 << 30)));
        assert_eq!(refusal(&[(3 << 30) - 1], unseen, free), None);
        assert_eq!(refusal(&[3 << 30], unseen, free), Some(Budget(4 << 30)));
        assert_eq!(refusal(&[1 << 30, 1 << 30, 1 << 30], unseen, free), Some(Budget(4 << 30)));
        assert_eq!(refusal(&[3 << 30], unseen + 1, free), None);
        assert_eq!(refusal(&[(4 << 30) - unseen + 1], unseen, free), Some(Budget(4 << 30)));

        // Without an explicit cap, unseen crates beside a heavy job wait past
        // 3/4 of the budget only when live available RAM is tight; with
        // abundant free RAM they run up to the hard budget cap.
        let auto_policy = mem::MemoryPolicy::fixed(4 << 30, policy.headroom_bytes);
        let auto_refusal = |running: &[u64], est, available| {
            let active = running.iter().map(|&rss| (rss, auto_policy.is_heavy(rss)));
            auto_policy.refusal(active, est, available)
        };
        assert_eq!(auto_refusal(&[3 << 30], unseen, tight_avail), Some(Budget(4 << 30)));
        assert_eq!(auto_refusal(&[3 << 30], unseen, free), None);
        assert_eq!(auto_refusal(&[(4 << 30) - unseen + 1], unseen, free), Some(Budget(4 << 30)));

        // Low memory takes precedence over both other reasons. A real budget
        // overflow likewise takes precedence over the heavy limit.
        let full = 4 << 30;
        assert_eq!(refusal(&[full], heavy, floor), Some(Low(floor)));
        assert_eq!(refusal(&[full], heavy, free), Some(Budget(full)));
        assert_eq!(refusal(&[heavy], heavy, floor), Some(Low(floor)));
    }

    #[test]
    fn heavy_limit_scales_with_detected_and_requested_budgets() {
        let est = 2560 << 20;
        let check = |policy: mem::MemoryPolicy, limit: usize| {
            let refusal = |n| policy.refusal(std::iter::repeat_n((est, true), n), est, u64::MAX);
            assert_eq!(refusal(limit - 1), None, "{policy:?}");
            assert_eq!(
                refusal(limit),
                Some(mem::Refusal::Heavy(limit as u64)),
                "{policy:?}"
            );
        };
        let host = |gib: u64, cap| {
            let snap = mem::MemorySnapshot {
                total_bytes: gib << 30,
                available_bytes: gib << 30,
            };
            mem::MemoryPolicy::from_snapshot(snap, cap)
        };
        for (gib, limit) in [
            (8, 1),
            (16, 2),
            (24, 2),
            (32, 2),
            (48, 3),
            (64, 4),
            (94, 6),
            (128, 9),
        ] {
            check(host(gib, None), limit);
        }
        check(host(94, Some(63 << 30)), 5);
        check(host(64, Some(32 << 30)), 2);

        // An oversized override sets the aggregate budget but cannot buy
        // extra heavy slots beyond the detected capacity.
        let cap = 256 << 30;
        let small = host(16, Some(cap));
        assert_eq!(small.budget_bytes, cap);
        check(small, 2);
        check(host(48, Some(cap)), 3);
        check(mem::MemoryPolicy::without_snapshot(cap), 2);
    }

    #[test]
    fn heavy_limit_uses_the_largest_peak_but_only_serializes_on_the_incoming_peak() {
        use mem::Refusal::Heavy;
        let policy = mem::MemoryPolicy::fixed(60 << 30, 0);
        let small = 2 << 30;
        let large = 10 << 30;
        let refusal = |running: &[u64], est| {
            policy.refusal(running.iter().map(|&rss| (rss, true)), est, u64::MAX)
        };
        // Five 2 GiB crates fit, but a 10 GiB estimate on either side
        // lowers the limit to three, even though all four fit in 60 GiB.
        assert_eq!(refusal(&[small; 4], small), None);
        assert_eq!(refusal(&[small; 3], large), Some(Heavy(3)));
        assert_eq!(refusal(&[small, large, small], small), Some(Heavy(3)));
        assert_eq!(refusal(&[large, small], small), None);
        assert_eq!(refusal(&[large; 3], small - 1), None);

        let boundary = 21 << 30; // Exactly 35% of 60 GiB.
        assert_eq!(refusal(&[small], boundary - 1), None);
        assert_eq!(refusal(&[small], boundary), Some(Heavy(1)));
        assert_eq!(refusal(&[boundary], small), None);
        assert_eq!(refusal(&[boundary, small], small), Some(Heavy(2)));
    }

    #[test]
    fn the_oldest_claim_counts_toward_the_heavy_peak_until_it_runs() {
        use mem::Look::{Claim, Full, Quick};
        use mem::Refusal::Heavy;
        use mem::ReserveOutcome::{Denied, Reserved};
        let dir = crate::store::test_dir("scheduler-heavy-claim");
        let source = mem::PolicySource::Fixed {
            policy: mem::MemoryPolicy::fixed(60 << 30, 0),
            live_available: u64::MAX,
        };
        let t = Duration::from_secs(1);
        let reserve = |gib: u64, claim: &mut Option<MemoryReservation>, look| {
            mem::try_reserve_as(&dir, &source, gib << 30, claim, look, t, t).unwrap()
        };
        let mut running = Vec::new();
        for _ in 0..3 {
            let Reserved(job) = reserve(2, &mut None, Full) else {
                panic!("expected a heavy slot");
            };
            running.push(job);
        }
        let mut claim = None;
        assert!(matches!(reserve(10, &mut claim, Claim), Denied(Heavy(3))));
        assert!(claim.is_some());
        drop(running.pop());
        // The large claimant lowers the limit from five to three. A later
        // job must count it, but the claimant must not count itself.
        for look in [Quick, Full] {
            assert!(matches!(reserve(2, &mut None, look), Denied(Heavy(3))));
        }
        assert!(matches!(reserve(10, &mut claim, Full), Reserved(_)));
        assert!(claim.is_none());
        drop(running);
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn crate_rss_weights_persist_and_smooth() {
        let dir = crate::store::test_dir("scheduler-rss-weights");
        let job = JobProfile::new("my_crate", "opt3-link");
        // Unseen crate gets default baseline (256 MiB).
        assert_eq!(mem::lookup_crate_rss(&dir, &job), mem::DEFAULT_ESTIMATED_RSS);

        // First observation sets estimate immediately.
        mem::record_crate_rss(&dir, &job, 800 << 20);
        assert_eq!(mem::lookup_crate_rss(&dir, &job), 800 << 20);

        // Higher observation reacts immediately upward.
        mem::record_crate_rss(&dir, &job, 1200 << 20);
        assert_eq!(mem::lookup_crate_rss(&dir, &job), 1200 << 20);

        // Lower observation decays smoothly: (1200 * 3 + 400) / 4 = 1000 MiB.
        mem::record_crate_rss(&dir, &job, 400 << 20);
        assert_eq!(mem::lookup_crate_rss(&dir, &job), 1000 << 20);

        // Distinct profile key does not collide.
        let check_job = JobProfile::new("my_crate", "check");
        assert_eq!(mem::lookup_crate_rss(&dir, &check_job), mem::DEFAULT_ESTIMATED_RSS);

        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn memory_reservations_gate_concurrent_jobs_and_clean_dead_entries() {
        let dir = crate::store::test_dir("scheduler-mem-gate");
        let build = Build::start(&dir, 4, 4).unwrap();
        let policy = mem::MemoryPolicy::fixed(1024 << 20, 256 << 20);
        let src = mem::PolicySource::Fixed { policy, live_available: 4096 << 20 };

        // 4 threads each need 600 MiB under a 1 GiB budget => peak concurrency must be 1.
        let (active, peak) = (AtomicUsize::new(0), AtomicUsize::new(0));
        std::thread::scope(|s| {
            for _ in 0..4 {
                s.spawn(|| {
                    let sched = build.scheduler();
                    let (permit, mem_res, _) = sched.acquire_with_memory_policy(600 << 20, Some(src)).unwrap();
                    peak.fetch_max(active.fetch_add(1, Ordering::SeqCst) + 1, Ordering::SeqCst);
                    std::thread::sleep(Duration::from_millis(25));
                    active.fetch_sub(1, Ordering::SeqCst);
                    drop((permit, mem_res));
                });
            }
        });
        assert_eq!(peak.into_inner(), 1, "600 MiB jobs under 1 GiB budget must serialize");

        // Forward progress: a 2 GiB crate under a 1 GiB budget still acquires when idle.
        let (permit, mem_res, _) = build.scheduler().acquire_with_memory_policy(2048 << 20, Some(src)).unwrap();
        drop((permit, mem_res));

        // Simulate a crashed/SIGKILLed holder: an unlocked stale marker in mem-state.tsv.
        let active_dir = dir.join("mem-active");
        fs::create_dir_all(&active_dir).unwrap();
        fs::write(active_dir.join("999999-0"), b"").unwrap();
        fs::write(dir.join("mem-state.tsv"), format!("999999-0\t999999\t{}\t1\n", 1024u64 << 20)).unwrap();

        // Next reservation must prune the dead entry and admit immediately.
        let res = mem::try_reserve(&dir, &src, 600 << 20).unwrap();
        assert!(matches!(res, mem::ReserveOutcome::Reserved(_)), "dead reservation must be pruned automatically");
        assert!(!active_dir.join("999999-0").exists(), "stale marker file should be removed");
        drop((res, build));
        fs::remove_dir_all(dir).unwrap();
    }

    #[cfg(unix)]
    #[test]
    fn the_scheduler_and_a_forge_home_it_creates_are_private() {
        use std::os::unix::fs::PermissionsExt;
        let mode = |p: &Path| fs::symlink_metadata(p).unwrap().permissions().mode() & 0o777;
        let dir = crate::store::test_dir("scheduler-private");
        let home = dir.join("forge-home");
        let root = home.join("scheduler");
        let build = Build::start(&root, 2, 2).unwrap();
        let scheduler = build.scheduler().kept_open().unwrap();
        let permit = scheduler.acquire().unwrap();
        let policy = mem::MemoryPolicy::fixed(2048 << 20, 256 << 20);
        let src = mem::PolicySource::Fixed { policy, live_available: 4096 << 20 };
        let reserved = mem::try_reserve(&root, &src, 256 << 20).unwrap();
        assert!(matches!(reserved, mem::ReserveOutcome::Reserved(_)));
        mem::record_crate_rss(&root, &JobProfile::new("foo", "dev"), 512 << 20);

        // No other account can lock a slot, or rewrite the memory table.
        assert_eq!(mode(&home), 0o700);
        assert_eq!(mode(&root), 0o700);
        let mut seen = Vec::new();
        let mut todo = vec![root.clone()];
        while let Some(d) = todo.pop() {
            for entry in fs::read_dir(&d).unwrap().flatten() {
                let path = entry.path();
                if entry.file_type().unwrap().is_dir() {
                    assert_eq!(mode(&path), 0o700, "{}", path.display());
                    todo.push(path.clone());
                } else {
                    assert_eq!(mode(&path), 0o600, "{}", path.display());
                }
                seen.push(path.strip_prefix(&root).unwrap().to_path_buf());
            }
        }
        for name in ["slots/0", "slots/1", "waiting", "builds.lock", "mem.lock", "mem.mark", "mem-state.tsv", "rss-weights.lock", "rss-weights.tsv"] {
            assert!(seen.contains(&PathBuf::from(name)), "{name} not in {seen:?}");
        }
        assert!(seen.iter().any(|p| p.starts_with("mem-active") && p != Path::new("mem-active")), "{seen:?}");
        assert!(seen.iter().any(|p| p.starts_with("builds") && p.ends_with("owner")), "{seen:?}");
        drop((reserved, permit, scheduler, build));

        // An existing `$FORGE_HOME` keeps its mode, but the scheduler's
        // directory an older version left open to others is made private.
        let home = dir.join("existing-home");
        let root = home.join("scheduler");
        fs::create_dir_all(&root).unwrap();
        fs::set_permissions(&home, fs::Permissions::from_mode(0o755)).unwrap();
        fs::set_permissions(&root, fs::Permissions::from_mode(0o755)).unwrap();
        drop(Build::start(&root, 2, 2).unwrap());
        assert_eq!(mode(&home), 0o755);
        assert_eq!(mode(&root), 0o700);
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn unavailable_memory_snapshot_admits_immediately() {
        let dir = crate::store::test_dir("scheduler-mem-unavail");
        let build = Build::start(&dir, 2, 2).unwrap();
        let src = mem::PolicySource::Unavailable;

        let t = Instant::now();
        let outcome = mem::try_reserve(&dir, &src, 600 << 20).unwrap();
        assert!(matches!(outcome, mem::ReserveOutcome::AdmitBypass));
        assert!(t.elapsed() < Duration::from_secs(2));

        let t = Instant::now();
        let (permit, mem_res, _) = build.scheduler().acquire_with_memory_policy(600 << 20, Some(src)).unwrap();
        assert!(mem_res.is_none());
        assert!(t.elapsed() < Duration::from_secs(2));
        drop((permit, build));
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn mem_lock_contention_does_not_hang_reserve_or_drop() {
        let dir = crate::store::test_dir("scheduler-mem-lock-timeout");
        fs::create_dir_all(&dir).unwrap();
        let policy = mem::MemoryPolicy::fixed(2048 << 20, 256 << 20);
        let src = mem::PolicySource::Fixed { policy, live_available: 4096 << 20 };

        // Acquire a real reservation first with short lock timeouts.
        let res = match mem::try_reserve_with_timeouts(
            &dir,
            &src,
            256 << 20,
            Duration::from_millis(80),
            Duration::from_millis(80),
        )
        .unwrap()
        {
            mem::ReserveOutcome::Reserved(r) => r,
            other => panic!("expected Reserved, got {other:?}"),
        };
        let active_dir = dir.join("mem-active");
        let markers: Vec<PathBuf> = fs::read_dir(&active_dir).unwrap().map(|e| e.unwrap().path()).collect();
        assert_eq!(markers.len(), 1);
        let marker_name = markers[0].file_name().unwrap().to_string_lossy().into_owned();
        // Token format: `{pid}-{seq}-{ns}-{rand:016x}`.
        assert_eq!(marker_name.split('-').count(), 4, "unexpected marker token format: {marker_name}");

        // Hold `mem.lock` externally to simulate a suspended (`^Z`) holder.
        let external_lock = open(&dir.join("mem.lock")).unwrap();
        external_lock.lock().unwrap();

        // A concurrent `try_reserve` must NOT hang: it times out and says the
        // lock is busy, with the mark its last holder left.
        let t = Instant::now();
        let outcome = mem::try_reserve_with_timeouts(
            &dir,
            &src,
            256 << 20,
            Duration::from_millis(80),
            Duration::from_millis(80),
        )
        .unwrap();
        let mem::ReserveOutcome::Busy(mark) = outcome else { panic!("expected Busy, got {outcome:?}") };
        assert_eq!(mark, fs::read(dir.join("mem.mark")).unwrap());
        assert!(!mark.is_empty());
        assert!(t.elapsed() < Duration::from_secs(2), "try_reserve hung on contended mem.lock");

        // Dropping the existing reservation must NOT hang and must still unlink its marker file.
        let t = Instant::now();
        drop(res);
        assert!(t.elapsed() < Duration::from_secs(2), "MemoryReservation::drop hung on contended mem.lock");
        assert!(!markers[0].exists(), "marker file must still be unlinked even when mem.lock is contended");

        let _ = external_lock.unlock();
        drop(external_lock);
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn a_job_waits_for_a_busy_mem_lock_and_goes_past_only_one_a_holder_keeps() {
        let dir = crate::store::test_dir("scheduler-mem-busy-lock");
        let policy = mem::MemoryPolicy::fixed(1000 << 20, 0);
        let src = mem::PolicySource::Fixed { policy, live_available: u64::MAX };
        let (acquire, stuck) = (Duration::from_millis(20), Duration::from_millis(300));
        let external = open(&dir.join("mem.lock")).unwrap();
        external.lock().unwrap();
        let mut gate = mem::Gate::new(&dir, src, 100 << 20).with_timeouts(acquire, stuck);
        // Others take the lock in turn, for longer than `stuck`: the job
        // waits for it, however long that takes.
        let t = Instant::now();
        for i in 0.. {
            fs::write(dir.join("mem.mark"), format!("{i}")).unwrap();
            assert!(matches!(gate.poll(), mem::Admit::Wait), "a busy mem.lock let a job past the gate");
            if t.elapsed() >= stuck * 3 {
                break;
            }
        }
        // A holder that keeps it lets the job go, once `stuck` went by.
        let t = Instant::now();
        fs::write(dir.join("mem.mark"), "kept").unwrap();
        let admit = loop {
            match gate.poll() {
                mem::Admit::Wait => continue,
                other => break other,
            }
        };
        assert!(matches!(admit, mem::Admit::Bypass) && t.elapsed() >= stuck);
        // A free lock admits the job, with a reservation.
        external.unlock().unwrap();
        let mut gate = mem::Gate::new(&dir, src, 100 << 20).with_timeouts(acquire, stuck);
        assert!(matches!(gate.poll(), mem::Admit::Reserved(_)));
        assert_eq!(fs::read_to_string(dir.join("mem-state.tsv")).unwrap(), "");
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn a_denial_needs_no_mem_lock_but_an_admission_and_a_claim_do() {
        use mem::Look::{Claim, Full, Quick};
        use mem::ReserveOutcome::{Busy, Denied, Reserved};
        let dir = crate::store::test_dir("scheduler-mem-quick-look");
        let policy = mem::MemoryPolicy::fixed(1000 << 20, 0);
        let src = mem::PolicySource::Fixed { policy, live_available: u64::MAX };
        let t = Duration::from_millis(50);
        let reserve = |est: u64, claim: &mut Option<MemoryReservation>, look| mem::try_reserve_as(&dir, &src, est << 20, claim, look, t, t).unwrap();
        let Reserved(running) = reserve(600, &mut None, Full) else { panic!("an empty table admits") };
        let external = open(&dir.join("mem.lock")).unwrap();
        external.lock().unwrap();
        // The table says no: a quick look says so without the lock...
        assert!(matches!(reserve(600, &mut None, Quick), Denied(_)));
        // ...and a full look, a claim or an admission waits for it.
        assert!(matches!(reserve(600, &mut None, Full), Busy(_)));
        let mut claim = None;
        assert!(matches!(reserve(600, &mut claim, Claim), Busy(_)) && claim.is_none());
        assert!(matches!(reserve(300, &mut None, Quick), Busy(_)));
        external.unlock().unwrap();
        let Reserved(small) = reserve(300, &mut None, Quick) else { panic!("300 MiB fit beside 600") };
        drop((small, running));
        assert_eq!(fs::read_to_string(dir.join("mem-state.tsv")).unwrap(), "");
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn memory_io_error_keeps_cpu_scheduling_active() {
        let dir = crate::store::test_dir("scheduler-mem-io-err");
        let build = Build::start(&dir, 2, 2).unwrap();
        // Place a regular file at `mem-active` so `create_dir_all` fails with I/O error.
        fs::write(dir.join("mem-active"), b"not a directory").unwrap();

        let sched = build.scheduler();
        let lease = Lease::of_with_memory(
            &sched,
            keep(&build.dir),
            true,
            Some(JobProfile::new("demo", "dev")),
            256 << 20,
            Some(mem::PolicySource::Live { explicit_cap: Some(4 << 30) }),
            true,
            None,
        );
        assert!(lease.permit.is_some(), "CPU scheduling must remain active on memory I/O error");
        assert!(lease.mem.is_none(), "memory reservation should be disabled on I/O error");
        drop((lease, build));
        fs::remove_dir_all(dir).unwrap();
    }

    #[cfg(unix)]
    #[test]
    fn memory_gating_disabled_skips_rss_weight_recording() {
        let dir = crate::store::test_dir("scheduler-mem-disabled");
        let build = Build::start(&dir, 2, 2).unwrap();
        let sched = build.scheduler();
        let mut lease = Lease::of_with_memory(
            &sched,
            keep(&build.dir),
            true,
            Some(JobProfile::new("demo", "dev")),
            256 << 20,
            None,
            false,
            None,
        );
        let child = lease.spawn(&mut Command::new("true")).unwrap();
        let status = lease.wait_and_record(child).unwrap();
        assert!(status.success());
        assert!(!dir.join("rss-weights.tsv").exists(), "FORGE_SCHEDULER_MEM=0 must not write rss-weights.tsv");
        assert!(!dir.join("rss-weights.lock").exists(), "FORGE_SCHEDULER_MEM=0 must not take rss-weights.lock");
        drop(build);
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn memory_first_wait_loop_leaves_no_waiting_contention_or_slot_leaks() {
        let dir = crate::store::test_dir("scheduler-memory-first");
        let build = Build::start(&dir, 2, 2).unwrap();
        let sched = build.scheduler();
        let policy = mem::MemoryPolicy::fixed(1024 << 20, 256 << 20);
        let src = mem::PolicySource::Fixed { policy, live_available: 4096 << 20 };

        // Hold 1 CPU slot + 800 MiB memory reservation: a 2nd 800 MiB job
        // waits on memory, with neither the free CPU slot nor `waiting`.
        let (p1, m1, _) = sched.acquire_with_memory_policy(800 << 20, Some(src)).unwrap();
        std::thread::scope(|s| {
            let waiter = s.spawn(|| {
                let (p2, m2, _) = sched.acquire_with_memory_policy(800 << 20, Some(src)).unwrap();
                drop((p2, m2));
            });
            std::thread::sleep(Duration::from_millis(60));
            assert!(!waiter.is_finished(), "second 800 MiB job should wait on memory");
            assert!(!sched.contended(), "memory-blocked waiter must not signal CPU contention");
            drop((p1, m1));
            waiter.join().unwrap();
        });
        assert!(!sched.contended());
        // Both CPU slots must be completely free afterwards.
        let both = [sched.try_acquire().unwrap().unwrap(), sched.try_acquire().unwrap().unwrap()];
        assert!(sched.try_acquire().unwrap().is_none());
        drop((both, build));
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn system_memory_reports_nonzero_on_host() {
        let snap = mem::system_memory().expect("host should report memory snapshot");
        assert!(snap.total_bytes > 0);
        assert!(snap.available_bytes <= snap.total_bytes);
    }

    #[cfg(unix)]
    #[test]
    fn wait_with_rusage_measures_child_rss() {
        let child = Command::new("true").spawn().unwrap();
        let (status, rss) = mem::wait_with_rusage(child).unwrap();
        assert!(status.success());
        assert!(rss.is_some_and(|bytes| bytes > 0), "expected nonzero child peak RSS: {rss:?}");
    }

    #[test]
    fn memory_gate_degrades_gradually_instead_of_dropping_to_one_rustc() {
        // An M4 Pro: 48 GiB and 14 slots, building 512 MiB crates.
        let total = 48u64 << 30;
        let policy = mem::MemoryPolicy::from_snapshot(mem::MemorySnapshot { total_bytes: total, available_bytes: total }, None);
        let (slots, est) = (14, 512u64 << 20);
        let jobs = |k: usize| k as u64 * est;
        // How many rustc run at once when `free` is available without them,
        // once each uses its estimate...
        let fits = |k, free| {
            let active = std::iter::repeat_n((est, false), k);
            policy.refusal(active, est, free).is_none()
        };
        let steady = |free: u64| {
            (0..slots)
                .take_while(|&k| fits(k, free.saturating_sub(jobs(k))))
                .count()
        };
        // ...and how many are admitted at once, before any of them allocates.
        let burst = |free: u64| (0..slots).take_while(|&k| fits(k, free)).count();
        let gib = |g: u64| g << 30;
        let tiers = [gib(24), gib(9), gib(6), gib(4), gib(2)];
        let counts: Vec<usize> = tiers.iter().map(|&free| steady(free)).collect();
        // Plenty, moderate, tight, low, critical. The old gate ran one rustc
        // as soon as less than the headroom (7.2 GiB) was left: [14, 4, 1, 1, 1].
        assert_eq!(counts, [14, 7, 4, 2, 1]);
        for free in (0..=24).map(gib) {
            // Never 0: with nothing running, a job always is admitted.
            assert!(steady(free) >= 1 && burst(free) >= 1);
            assert!(steady(free + gib(1)) >= steady(free), "more memory never means fewer jobs");
            // Below the headroom, the jobs admitted at once fit above the
            // critical floor even when they all reach their estimate.
            let k = burst(free);
            assert!(k == 1 || free >= policy.headroom_bytes || free - jobs(k) >= policy.critical_bytes(), "{k} jobs with {free} available");
        }
    }

    #[test]
    fn xnu_available_memory_counts_the_file_cache_a_build_leaves_active() {
        let page = 16u64 << 10;
        let pages = |mib: u64| (mib << 20) / page;
        let headroom = mem::MemoryPolicy::from_snapshot(mem::MemorySnapshot { total_bytes: 48 << 30, available_bytes: 0 }, None).headroom_bytes;
        // A 48 GiB Mac after a build: 18 GiB of file cache, most of it still
        // active, and little free or inactive memory.
        let (free, speculative, inactive, external, purgeable) = (pages(1024), pages(16), pages(3072), pages(18 << 10), pages(64));
        let before = free + inactive + purgeable;
        assert!(before * page < headroom, "the old reading: one rustc at a time");
        let now = mem::xnu_available_pages(free, speculative, inactive, external, purgeable);
        assert_eq!(now, free - speculative + external + purgeable);
        assert!(now * page > headroom);
        // Idle anonymous memory counts when it is the larger set.
        assert_eq!(mem::xnu_available_pages(free, 0, pages(10 << 10), pages(2048), 0), free + pages(10 << 10));
        // Speculative pages are in `free_count` and cache files: counted once.
        assert_eq!(mem::xnu_available_pages(100, 100, 0, 100, 0), 100);
        assert_eq!(mem::xnu_available_pages(0, 0, 0, 0, 0), 0);
    }

    #[test]
    fn a_job_memory_holds_back_leaves_the_cpu_slots_to_other_work() {
        let dir = crate::store::test_dir("scheduler-mem-no-slot");
        let build = Build::start(&dir, 2, 2).unwrap();
        let sched = build.scheduler();
        let policy = mem::MemoryPolicy::fixed(1024 << 20, 256 << 20);
        let src = mem::PolicySource::Fixed { policy, live_available: 4096 << 20 };
        let (p1, m1, held) = sched.acquire_with_memory_policy(800 << 20, Some(src)).unwrap();
        assert!(held.is_none());
        std::thread::scope(|s| {
            let waiter = s.spawn(|| sched.acquire_with_memory_policy(800 << 20, Some(src)).unwrap());
            // The other slot stays free for work that memory admits, and the
            // waiter does not ask the brokers for theirs (it used to, every
            // time it found the slot taken between two looks at memory).
            for _ in 0..5 {
                let other = sched.try_acquire().unwrap().expect("a job memory holds back took a CPU slot");
                std::thread::sleep(Duration::from_millis(40));
                assert!(!sched.contended(), "a job memory holds back asked the brokers for a slot");
                drop(other);
                std::thread::sleep(Duration::from_millis(5));
            }
            assert!(!waiter.is_finished());
            drop((p1, m1));
            let (p2, m2, held) = waiter.join().unwrap();
            let held = held.expect("memory held the job back");
            // It slept at least once between its first look and the last.
            assert!(held.waited >= WAIT.0, "{held:?}");
            assert_eq!(held.why, mem::Refusal::Budget(1024 << 20));
            drop((p2, m2));
        });
        let both = [sched.try_acquire().unwrap().unwrap(), sched.try_acquire().unwrap().unwrap()];
        drop((both, build));
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn a_job_starving_for_memory_goes_before_the_later_ones() {
        use mem::ReserveOutcome::{Denied, Reserved};
        let dir = crate::store::test_dir("scheduler-mem-starving");
        fs::create_dir_all(&dir).unwrap();
        let policy = mem::MemoryPolicy::fixed(1000 << 20, 0);
        let src = mem::PolicySource::Fixed { policy, live_available: u64::MAX };
        let t = Duration::from_millis(500);
        let reserve = |est: u64, claim: &mut Option<MemoryReservation>, starving| {
            let look = if starving { mem::Look::Claim } else { mem::Look::Full };
            mem::try_reserve_as(&dir, &src, est << 20, claim, look, t, t).unwrap()
        };
        let admitted = |outcome: mem::ReserveOutcome| match outcome {
            Reserved(r) => r,
            other => panic!("expected a reservation, got {other:?}"),
        };
        let claims = || fs::read_to_string(dir.join("mem-state.tsv")).unwrap().lines().filter(|l| l.starts_with("claim-")).count();
        // (No job here is heavy: all are under 35% of the budget.)
        let running: Vec<_> = (0..3).map(|_| admitted(reserve(300, &mut None, false))).collect();
        // A large job waits; once it starves, it claims its place.
        let mut large = None;
        assert!(matches!(reserve(340, &mut large, false), Denied(mem::Refusal::Budget(_))) && large.is_none());
        assert!(matches!(reserve(340, &mut large, true), Denied(_)) && large.is_some());
        assert_eq!(claims(), 1);
        // A later job that would fit beside the running ones waits behind
        // it, unless it fits beside both.
        let mut running = running.into_iter();
        drop(running.next());
        assert!(matches!(reserve(100, &mut None, false), Denied(_)));
        let small = admitted(reserve(60, &mut None, false));
        // A second starving job queues behind the first, without blocking it.
        let mut second = None;
        assert!(matches!(reserve(300, &mut second, true), Denied(_)) && claims() == 2);
        // The oldest claim goes first, and becomes its reservation.
        let large_res = admitted(reserve(340, &mut large, true));
        assert!(large.is_none() && claims() == 1);
        // With nothing running, a job still waits for an older claim it does
        // not fit beside, and the claim needs no room for the younger jobs.
        drop((running, small, large_res));
        assert!(matches!(reserve(750, &mut None, false), Denied(_)));
        let tiny = admitted(reserve(340, &mut None, false));
        let second_res = admitted(reserve(300, &mut second, true));
        assert_eq!(claims(), 0);
        // A claimant that gives up takes its claim with it.
        let mut quitter = None;
        assert!(matches!(reserve(900, &mut quitter, true), Denied(_)) && claims() == 1);
        drop(quitter);
        assert_eq!(claims(), 0);
        drop((tiny, second_res));
        assert_eq!(fs::read_to_string(dir.join("mem-state.tsv")).unwrap(), "");
        fs::remove_dir_all(dir).unwrap();
    }

    /// What a forge from before claims does to `mem-state.tsv` at each look
    /// at memory, under `mem.lock`: it keeps the first four fields of the
    /// lines whose marker is locked, and removes the markers that are not.
    fn look_as_an_older_forge(dir: &Path) {
        let lock = open(&dir.join("mem.lock")).unwrap();
        assert!(try_lock(&lock).unwrap());
        let text = fs::read_to_string(dir.join("mem-state.tsv")).unwrap_or_default();
        let kept: String = text
            .lines()
            .filter_map(|line| {
                let fields: Vec<&str> = line.split('\t').take(4).collect();
                if fields.len() < 4 {
                    return None;
                }
                let marker = dir.join("mem-active").join(fields[0]);
                let file = File::options().read(true).write(true).open(&marker).ok()?;
                if try_lock(&file).unwrap() {
                    drop(file);
                    let _ = fs::remove_file(&marker);
                    return None;
                }
                Some(fields.join("\t") + "\n")
            })
            .collect();
        fs::write(dir.join("mem-state.tsv"), kept).unwrap();
        lock.unlock().unwrap();
    }

    #[test]
    fn two_claims_go_in_turn_when_an_older_forge_rewrites_the_table_at_every_look() {
        use mem::ReserveOutcome::{Denied, Reserved};
        let dir = crate::store::test_dir("scheduler-mem-old-forge-claims");
        fs::create_dir_all(&dir).unwrap();
        let state = dir.join("mem-state.tsv");
        let policy = mem::MemoryPolicy::fixed(1000 << 20, 0);
        let src = mem::PolicySource::Fixed { policy, live_available: u64::MAX };
        let t = Duration::from_millis(500);
        // An older forge shares the scheduler, and looks before every look of ours.
        let reserve = |claim: &mut Option<MemoryReservation>| {
            look_as_an_older_forge(&dir);
            mem::try_reserve_as(&dir, &src, 600 << 20, claim, mem::Look::Claim, t, t).unwrap()
        };
        let admitted = |outcome: mem::ReserveOutcome| match outcome {
            Reserved(r) => r,
            other => panic!("expected a reservation, got {other:?}"),
        };
        let claims = || fs::read_to_string(&state).unwrap().lines().filter(|l| l.starts_with("claim-")).count();
        let markers = || {
            let mut names: Vec<String> = fs::read_dir(dir.join("mem-active")).unwrap().map(|e| e.unwrap().file_name().into_string().unwrap()).collect();
            names.sort();
            names
        };
        // Two 600 MiB jobs never fit in 1000 MiB together: A, then B, claim
        // their place behind the running one.
        let running = admitted(reserve(&mut None));
        let (mut a, mut b) = (None, None);
        assert!(matches!(reserve(&mut a), Denied(_)) && a.is_some());
        assert!(matches!(reserve(&mut b), Denied(_)) && b.is_some());
        // The older forge writes four fields a line, and each token as it was.
        look_as_an_older_forge(&dir);
        let text = fs::read_to_string(&state).unwrap();
        assert!(text.lines().all(|l| l.split('\t').count() == 4), "{text}");
        assert_eq!((text.lines().count(), claims()), (3, 2), "{text}");
        for _ in 0..3 {
            assert!(matches!(reserve(&mut a), Denied(_)), "the running job still runs");
            assert!(matches!(reserve(&mut b), Denied(_)));
        }
        drop(running);
        // B still waits for A, and A goes at its next look, with a reservation
        // of its own: its claim and the claim's marker are gone.
        assert!(matches!(reserve(&mut b), Denied(_)));
        let a_res = admitted(reserve(&mut a));
        assert!(a.is_none() && claims() == 1);
        let (claim_markers, reservation_markers): (Vec<_>, Vec<_>) = markers().into_iter().partition(|m| m.starts_with("claim-"));
        assert_eq!((claim_markers.len(), reservation_markers.len()), (1, 1), "{claim_markers:?} {reservation_markers:?}");
        assert!(reservation_markers[0].starts_with(|c: char| c.is_ascii_digit()), "{reservation_markers:?}");
        for _ in 0..3 {
            assert!(matches!(reserve(&mut b), Denied(_)), "B went beside A");
        }
        // B goes once A ends.
        drop(a_res);
        let b_res = admitted(reserve(&mut b));
        assert!(b.is_none() && claims() == 0);
        drop(b_res);
        look_as_an_older_forge(&dir);
        assert_eq!(fs::read_to_string(&state).unwrap(), "");
        assert!(markers().is_empty(), "{:?}", markers());
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn the_stopped_check_looks_at_the_memory_holders_and_the_first_claim_only() {
        let dir = crate::store::test_dir("scheduler-mem-holders");
        fs::create_dir_all(&dir).unwrap();
        // A torn line names nobody, and a claim behind the first holds nothing back.
        let table = "1-0-0-0\t11\t1\t0\nclaim-2-0-0-0\t22\t1\t0\n3-0-0-0\t33\t1\t1\nclaim-4-0-0-0\t44\t1\t0\n5-0\n";
        fs::write(dir.join("mem-state.tsv"), table).unwrap();
        assert_eq!(mem::holders(&dir), [11, 22, 33]);
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn a_job_memory_holds_back_rewrites_nothing_and_checks_only_the_first_claim() {
        use mem::ReserveOutcome::{Denied, Reserved};
        let dir = crate::store::test_dir("scheduler-mem-quiet-wait");
        fs::create_dir_all(&dir).unwrap();
        let (state, active_dir) = (dir.join("mem-state.tsv"), dir.join("mem-active"));
        let policy = mem::MemoryPolicy::fixed(1000 << 20, 0);
        let src = mem::PolicySource::Fixed { policy, live_available: u64::MAX };
        let t = Duration::from_millis(500);
        let reserve = |claim: &mut Option<MemoryReservation>, starving| {
            let look = if starving { mem::Look::Claim } else { mem::Look::Full };
            mem::try_reserve_as(&dir, &src, 600 << 20, claim, look, t, t).unwrap()
        };
        let admitted = |outcome: mem::ReserveOutcome| match outcome {
            Reserved(r) => r,
            other => panic!("expected a reservation, got {other:?}"),
        };
        let running = admitted(reserve(&mut None, false));
        let mut first = None;
        assert!(matches!(reserve(&mut first, true), Denied(_)) && first.is_some());
        // A claim behind it whose job was killed: its marker is not locked.
        let dead = "claim-999999-0";
        fs::write(active_dir.join(dead), b"").unwrap();
        let mut f = File::options().append(true).open(&state).unwrap();
        writeln!(f, "{dead}\t999999\t{}\t0", 600u64 << 20).unwrap();
        let long_ago = UNIX_EPOCH + Duration::from_secs(1 << 30);
        f.set_modified(long_ago).unwrap();
        drop(f);
        // The jobs that wait leave the table as it is, and do not look at
        // the claims behind the first.
        for _ in 0..3 {
            assert!(matches!(reserve(&mut None, false), Denied(_)));
            assert!(matches!(reserve(&mut first, true), Denied(_)));
        }
        assert_eq!(fs::metadata(&state).unwrap().modified().unwrap(), long_ago, "a denial rewrote mem-state.tsv");
        assert!(active_dir.join(dead).exists());
        // Once the dead claim comes first, the next look removes it.
        drop(running);
        let first_res = admitted(reserve(&mut first, true));
        assert!(fs::read_to_string(&state).unwrap().contains(dead));
        assert!(matches!(reserve(&mut None, false), Denied(_)));
        assert!(!fs::read_to_string(&state).unwrap().contains(dead));
        assert!(!active_dir.join(dead).exists());
        drop(first_res);
        assert_eq!(fs::read_to_string(&state).unwrap(), "");
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn many_jobs_memory_holds_back_neither_bypass_the_gate_nor_stall() {
        let dir = crate::store::test_dir("scheduler-mem-many-waiters");
        let build = Build::start(&dir, 8, 8).unwrap();
        // Four of these 250 MiB jobs fit in the budget at once, and 48 want
        // to run: most of them wait past `STARVING` and claim their place.
        let (jobs, fit, run) = (48, 4, Duration::from_millis(400));
        let policy = mem::MemoryPolicy::fixed(1000 << 20, 0);
        let src = mem::PolicySource::Fixed { policy, live_available: u64::MAX };
        let (active, peak, bypassed) = (AtomicUsize::new(0), AtomicUsize::new(0), AtomicUsize::new(0));
        let started = Instant::now();
        std::thread::scope(|s| {
            for _ in 0..jobs {
                s.spawn(|| {
                    let (permit, reservation, _) = build.scheduler().acquire_with_memory_policy(250 << 20, Some(src)).unwrap();
                    // No reservation: the job went ahead without the gate,
                    // as if a holder kept `mem.lock`.
                    if reservation.is_none() {
                        bypassed.fetch_add(1, Ordering::SeqCst);
                    }
                    peak.fetch_max(active.fetch_add(1, Ordering::SeqCst) + 1, Ordering::SeqCst);
                    std::thread::sleep(run);
                    active.fetch_sub(1, Ordering::SeqCst);
                    drop((permit, reservation));
                });
            }
        });
        let took = started.elapsed();
        assert_eq!(bypassed.into_inner(), 0, "jobs went past the memory gate");
        assert!(peak.into_inner() <= fit);
        // 12 rounds of 400 ms: 4.8 s if every job ran as soon as memory let it.
        assert!(took < Duration::from_secs(20), "{jobs} jobs took {took:?}");
        assert_eq!(fs::read_to_string(dir.join("mem-state.tsv")).unwrap(), "");
        drop(build);
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn heavy_wait_log_records_the_limit_starting_at_one_second() {
        let dir = crate::store::test_dir("scheduler-heavy-notice");
        let session = dir.join("session");
        fs::write(&session, "").unwrap();
        for ms in [999, 1000] {
            let held = mem::Held {
                waited: Duration::from_millis(ms),
                why: mem::Refusal::Heavy(5),
            };
            mem::log_wait(&session, "demo", held);
        }
        assert_eq!(
            fs::read_to_string(session).unwrap(),
            "memwait\tdemo\t5\t1000\theavy\n"
        );
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn plenty_of_memory_or_no_gating_logs_nothing() {
        let dir = crate::store::test_dir("scheduler-mem-quiet");
        let build = Build::start(&dir, 4, 4).unwrap();
        let session = dir.join("session");
        fs::write(&session, "").unwrap();
        let policy = mem::MemoryPolicy::fixed(8 << 30, 1 << 30);
        let plenty = Some(mem::PolicySource::Fixed { policy, live_available: 16 << 30 });
        let job = || Some(JobProfile::new("demo", "dev"));
        let leases: Vec<Lease> = [(plenty, true), (plenty, true), (None, false), (None, false)]
            .into_iter()
            .map(|(policy, gated)| {
                let t = Instant::now();
                let lease = Lease::of_with_memory(&build.scheduler(), keep(&build.dir), true, job(), 512 << 20, policy, gated, Some(&session));
                assert!(lease.permit.is_some() && t.elapsed() < Duration::from_secs(2));
                assert_eq!(lease.mem.is_some(), gated);
                lease
            })
            .collect();
        assert_eq!(fs::read_to_string(&session).unwrap(), "");
        drop((leases, build));
        fs::remove_dir_all(dir).unwrap();
    }

    const MEMWAIT: &str = "FORGE_TEST_SCHEDULER_MEMWAIT";

    /// Not a test of its own: a wrapper whose second rustc memory holds back
    /// (`FORGE_MAX_MEMORY=1`), unless `FORGE_SCHEDULER_MEM=0`.
    #[test]
    fn helper_waits_for_memory() {
        let Ok(mode) = std::env::var(MEMWAIT) else { return };
        let job = || Some(JobProfile::new("demo", "dev"));
        let first = Lease::acquire_for(job());
        assert!(first.permit.is_some(), "no scheduler in the helper");
        let t = Instant::now();
        std::thread::scope(|s| {
            s.spawn(move || {
                std::thread::sleep(Duration::from_millis(1500));
                drop(first);
            });
            let second = Lease::acquire_for(job());
            assert!(second.permit.is_some());
            match mode.as_str() {
                "gated" => assert!(t.elapsed() >= mem::NOTICE, "{:?}", t.elapsed()),
                _ => assert!(t.elapsed() < Duration::from_millis(1000), "{:?}", t.elapsed()),
            }
        });
    }

    #[test]
    fn a_memory_wait_reaches_the_session_log_and_never_the_wrapper_s_stderr() {
        for (mode, switch) in [("gated", None), ("off", Some("0"))] {
            let dir = crate::store::test_dir(&format!("scheduler-memwait-{mode}"));
            let build = Build::start(&dir, 2, 2).unwrap();
            let session = dir.join("session");
            fs::write(&session, "").unwrap();
            let mut cmd = this_test_binary("helper_waits_for_memory");
            build.configure(&mut cmd);
            cmd.env(MEMWAIT, mode).env("__FORGE_SESSION", &session).env("FORGE_MAX_MEMORY", "1").env_remove(HELD).env_remove(JOBSERVER);
            match switch {
                Some(v) => cmd.env("FORGE_SCHEDULER_MEM", v),
                None => cmd.env_remove("FORGE_SCHEDULER_MEM"),
            };
            let out = cmd.stderr(std::process::Stdio::piped()).spawn().unwrap().wait_with_output().unwrap();
            let stderr = String::from_utf8_lossy(&out.stderr);
            assert!(out.status.success(), "{mode}: {stderr}");
            // Cargo parses the wrapper's stderr, and replays it on fresh builds.
            assert!(stderr.is_empty(), "{mode}: the wrapper wrote to stderr: {stderr}");
            let log = fs::read_to_string(&session).unwrap();
            let waits: Vec<Vec<&str>> = log.lines().map(|l| l.split('\t').collect()).filter(|f: &Vec<&str>| f[0] == MEMORY_WAIT).collect();
            if mode == "gated" {
                assert_eq!(waits.len(), 1, "{log}");
                let f = &waits[0];
                assert_eq!((f.len(), f[1]), (5, "demo"), "{log}");
                assert!(f[3].parse::<u64>().unwrap() >= 1000 && ["low", "budget"].contains(&f[4]), "{log}");
            } else {
                assert!(waits.is_empty(), "{log}");
                assert!(!dir.join("mem-state.tsv").exists(), "FORGE_SCHEDULER_MEM=0 must not reserve memory");
            }
            drop(build);
            fs::remove_dir_all(dir).unwrap();
        }
    }

    #[test]
    fn lazy_sweep_amortizes_when_stamp_is_fresh_and_sweeps_when_stale() {
        let dir = crate::store::test_dir("scheduler-lazy-sweep");
        // First build runs a full sweep and writes the stamp on clean drop.
        drop(Build::start(&dir, 2, 2).unwrap());
        let stamp = dir.join(SWEEP_STAMP);
        assert!(stamp.is_file(), "clean build drop should create sweep stamp");
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mode = fs::symlink_metadata(&stamp).unwrap().permissions().mode() & 0o777;
            assert_eq!(mode, 0o600);
        }

        // Plant a stale dead build directory while the stamp is fresh.
        let stale = dir.join("builds/stale-dead");
        fs::create_dir(&stale).unwrap();

        // Within SWEEP_INTERVAL, Build::start takes the fast path without sweeping.
        let fast = Build::start_with_ttl(&dir, 2, 2, SWEEP_INTERVAL).unwrap();
        let fast_dir = fast.dir.clone();
        assert!(fast_dir.join("owner").is_file());
        assert!(stale.exists(), "fresh sweep stamp should skip stale-build scan");
        drop(fast);
        assert!(!fast_dir.exists(), "fast-path build still cleans its own dir on drop");
        assert!(stale.exists(), "fast-path drop does not sweep unrelated dirs");

        // Once the sweep TTL has elapsed (simulated with Duration::ZERO), the
        // full sweep runs and removes the stale directory.
        drop(Build::start_with_ttl(&dir, 2, 2, Duration::ZERO).unwrap());
        assert!(!stale.exists(), "expired sweep stamp must trigger stale-build sweep");
        assert_eq!(fs::read_dir(dir.join("builds")).unwrap().count(), 0);
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn lazy_sweep_recovers_if_builds_dir_was_deleted_while_stamp_fresh() {
        let dir = crate::store::test_dir("scheduler-lazy-recover");
        drop(Build::start(&dir, 2, 2).unwrap());
        assert!(dir.join(SWEEP_STAMP).is_file());
        fs::remove_dir_all(dir.join("builds")).unwrap();
        let build = Build::start(&dir, 2, 2).unwrap();
        assert!(build.dir.join("owner").is_file());
        drop(build);
        assert_eq!(fs::read_dir(dir.join("builds")).unwrap().count(), 0);
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn mem_sweep_skips_lock_and_rewrite_when_empty() {
        let dir = crate::store::test_dir("scheduler-mem-sweep-empty");
        fs::create_dir_all(dir.join("mem-active")).unwrap();
        assert!(mem::sweep_stale_markers(&dir));
        assert!(!dir.join("mem.lock").exists(), "empty mem-active should not open mem.lock");
        assert!(!dir.join("mem-state.tsv").exists(), "empty mem-active should not write mem-state.tsv");
        fs::remove_dir_all(dir).unwrap();
    }
}
