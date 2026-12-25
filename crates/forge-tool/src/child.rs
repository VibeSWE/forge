//! Child processes that stop with everything they started.
//!
//! `forge watch` and `forge test --fast` start programs they may have to
//! stop: a build a new edit makes useless, a test that hangs. On Unix each
//! one leads its own process group, so one signal reaches cargo, rustc and
//! whatever a test spawned. That takes the children out of the terminal's
//! foreground group: Ctrl-C no longer reaches them, and [`catch_interrupts`]
//! lets the caller stop them itself. On Windows a job object holds each
//! tree from before its leader starts until the group is stopped.

use std::io;
use std::process::{Child, Command, ExitStatus, Output};
use std::sync::atomic::{AtomicBool, AtomicI32, Ordering};
use std::time::Duration;
#[cfg(unix)]
use std::time::Instant;

/// Maximum attempts for spawning a process when Linux returns transient
/// `ETXTBSY` (`ErrorKind::ExecutableFileBusy`). With 1, 2, 4, 5... ms sleeps,
/// 10 attempts sleep at most 37 ms in total and add zero overhead on success.
const ETXTBSY_MAX_ATTEMPTS: usize = 10;

/// Retries `op` on transient `ETXTBSY` (`io::ErrorKind::ExecutableFileBusy`).
///
/// On Linux, if another thread forks a child while a newly written script or
/// shim is briefly open for writing, the child inherits that writable fd until
/// `execve` closes `O_CLOEXEC` descriptors, causing a concurrent `execve` of
/// the script to fail with `ETXTBSY`.
fn retry_busy<T>(mut op: impl FnMut() -> io::Result<T>) -> io::Result<T> {
    let mut delay = Duration::from_millis(1);
    for _ in 1..ETXTBSY_MAX_ATTEMPTS {
        match op() {
            Err(e) if e.kind() == io::ErrorKind::ExecutableFileBusy => {
                std::thread::sleep(delay);
                delay = (delay * 2).min(Duration::from_millis(5));
            }
            other => return other,
        }
    }
    op()
}

/// Spawns `cmd`, retrying transient `ETXTBSY` (`ExecutableFileBusy`) errors.
pub(crate) fn spawn(cmd: &mut Command) -> io::Result<Child> {
    retry_busy(|| cmd.spawn())
}

/// Runs `cmd` and collects its output, retrying transient `ETXTBSY` errors.
pub(crate) fn output(cmd: &mut Command) -> io::Result<Output> {
    retry_busy(|| cmd.output())
}

/// Runs `cmd` and returns its exit status, retrying transient `ETXTBSY` errors.
pub(crate) fn status(cmd: &mut Command) -> io::Result<ExitStatus> {
    retry_busy(|| cmd.status())
}

/// The code a command ended with, as the shells report it: its own, or 128
/// plus the number of the signal that killed it.
pub(crate) fn exit_code(status: ExitStatus) -> i32 {
    if let Some(code) = status.code() {
        return code;
    }
    #[cfg(unix)]
    if let Some(signal) = std::os::unix::process::ExitStatusExt::signal(&status) {
        return 128 + signal;
    }
    1
}

static INTERRUPTED: AtomicI32 = AtomicI32::new(0);
static BUSY: AtomicBool = AtomicBool::new(false);

/// How many process groups may run at once (one per parallel
/// `forge test --fast` job), kept for a second interrupt to end.
#[cfg(unix)]
const RUNNING_GROUPS: usize = 128;

/// How long to wait for SIGKILL or Windows job termination to finish.
#[cfg(any(unix, windows))]
pub(crate) const KILL_WAIT: Duration = Duration::from_secs(1);

/// The process groups running now, by leader id (0: free). A slot is taken
/// when a group starts and freed just before its leader is reaped, while
/// the id is still the group's.
#[cfg(unix)]
static RUNNING: [AtomicI32; RUNNING_GROUPS] = [const { AtomicI32::new(0) }; RUNNING_GROUPS];

/// Notes that the group `pid` leads runs, for [`end_groups`].
#[cfg(unix)]
fn keep_group(pid: i32) {
    for slot in &RUNNING {
        if slot.compare_exchange(0, pid, Ordering::SeqCst, Ordering::SeqCst).is_ok() {
            return;
        }
    }
}

/// The group `pid` led is about to be reaped: nothing signals it again.
#[cfg(unix)]
fn release_group(pid: i32) {
    for slot in &RUNNING {
        let _ = slot.compare_exchange(pid, 0, Ordering::SeqCst, Ordering::SeqCst);
    }
}

/// Ends every running group with SIGKILL. For a second interrupt, which
/// ends this process: nothing else would stop them afterwards.
#[cfg(unix)]
fn end_groups() {
    for slot in &RUNNING {
        let pid = slot.load(Ordering::SeqCst);
        // (Not init's group, which is every process's, nor our own: see
        // `Group::id`.)
        // SAFETY: `getpgrp` only reads.
        if pid > 1 && pid != unsafe { libc::getpgrp() } {
            // SAFETY: a group of one of our children, which is not reaped
            // while its id is in `RUNNING`.
            unsafe { libc::kill(-pid, libc::SIGKILL) };
        }
    }
}

/// Makes `cmd` the leader of a new process group (Unix).
fn own_group(cmd: &mut Command) {
    #[cfg(unix)]
    std::os::unix::process::CommandExt::process_group(cmd, 0);
    #[cfg(not(unix))]
    let _ = cmd;
}

/// From now on SIGINT and SIGTERM only raise [`interrupted`] while
/// [`set_busy`] is on, so that the caller stops its children first. They
/// end the process as usual otherwise, and the second one always does:
/// it ends what still runs (see [`end_groups`]) before it.
pub fn catch_interrupts() {
    #[cfg(unix)]
    {
        extern "C" fn on_signal(signal: libc::c_int) {
            if !BUSY.load(Ordering::SeqCst) {
                // SAFETY: `_exit` is async-signal-safe.
                unsafe { libc::_exit(128 + signal) };
            }
            if INTERRUPTED.swap(signal, Ordering::SeqCst) != 0 {
                // The second one: the caller was told to stop the children,
                // and gets no more time. End them here, then the process.
                end_groups();
                // SAFETY: `getpgrp`, `kill` and `_exit` are async-signal-safe.
                unsafe { libc::_exit(128 + signal) };
            }
        }
        let handler = on_signal as extern "C" fn(libc::c_int) as libc::sighandler_t;
        // SAFETY: the handler only touches atomics and calls `getpgrp`,
        // `kill` and `_exit`.
        unsafe {
            libc::signal(libc::SIGINT, handler);
            libc::signal(libc::SIGTERM, handler);
        }
    }
}

/// Whether children are running that an interrupt must not orphan.
pub fn set_busy(busy: bool) {
    BUSY.store(busy, Ordering::SeqCst);
}

/// Whether the user asked to stop (see [`catch_interrupts`]).
pub fn interrupted() -> bool {
    INTERRUPTED.load(Ordering::SeqCst) != 0
}

/// The exit code of a run the user interrupted: 128 + the signal, as the
/// shells report it (130, SIGINT, when none was recorded).
pub fn interrupted_code() -> i32 {
    match INTERRUPTED.load(Ordering::SeqCst) {
        0 => 130,
        signal => 128 + signal,
    }
}

/// Is any process of the group `pid` led still running?
#[cfg(unix)]
fn group_alive(pid: i32) -> bool {
    // SAFETY: signal 0 only checks that the group exists.
    if unsafe { libc::kill(-pid, 0) } != 0 {
        return false;
    }
    // Linux counts the dead that nobody reaped yet, and in a container
    // whose first process is not an init, nobody ever does.
    #[cfg(target_os = "linux")]
    if let Some(running) = group_runs(pid) {
        return running;
    }
    true
}

/// Whether a process of the group is not a zombie, from `/proc` (none if
/// it cannot be read).
#[cfg(target_os = "linux")]
fn group_runs(group: i32) -> Option<bool> {
    #[cfg(test)]
    tests::SCANS.with(|scans| scans.set(scans.get() + 1));
    for entry in std::fs::read_dir("/proc").ok()?.flatten() {
        let Some(pid) = entry.file_name().to_str().and_then(|name| name.parse::<i32>().ok()) else { continue };
        // Only the group's own `stat` is read: `getpgid` is one system
        // call, where a `stat` is opened, written out by the kernel, read
        // and closed, and this goes over every process of the system once
        // per test.
        // SAFETY: `getpgid` only reads.
        if unsafe { libc::getpgid(pid) } != group {
            continue;
        }
        let Ok(stat) = std::fs::read(entry.path().join("stat")) else { continue };
        // `pid (name) state parent group ...`: the name can hold anything.
        let Some(end) = stat.iter().rposition(|&b| b == b')') else { continue };
        let rest = String::from_utf8_lossy(&stat[end + 1..]);
        let mut fields = rest.split_ascii_whitespace();
        let (state, _parent, its_group) = (fields.next(), fields.next(), fields.next());
        if its_group.and_then(|g| g.parse().ok()) == Some(group) && !matches!(state, Some("Z" | "X")) {
            return Some(true);
        }
    }
    Some(false)
}

/// A child and its process group (Unix) or job object (Windows).
///
/// On Unix a group is signalled by the id of its leader, which is only the
/// group's for as long as the leader was not reaped: afterwards the system
/// may give it to a process that has nothing to do with this one. So the
/// leader is watched without being reaped ([`Group::leader_exited`]), and
/// [`Group::stop`] reaps it once the last signal was sent.
pub struct Group {
    child: Child,
    #[cfg(windows)]
    job: Option<crate::child_job::GroupJob>,
    /// The leader's status, once it was reaped.
    status: Option<ExitStatus>,
}

impl Group {
    /// Starts `cmd` as the leader of a new process group.
    pub fn spawn(cmd: &mut Command) -> io::Result<Group> {
        own_group(cmd);
        #[cfg(windows)]
        let (child, job) = crate::child_job::GroupJob::spawn(cmd)?;
        #[cfg(not(windows))]
        let child = spawn(cmd)?;
        #[cfg(unix)]
        if let Ok(pid) = i32::try_from(child.id()) {
            keep_group(pid);
        }
        Ok(Group {
            child,
            #[cfg(windows)]
            job,
            status: None,
        })
    }

    /// Whether the leader ended. On Unix it stays a zombie until [`Group::stop`],
    /// which keeps the group's id.
    pub fn leader_exited(&mut self) -> bool {
        if self.status.is_some() {
            return true;
        }
        #[cfg(unix)]
        {
            // SAFETY: `info` is a valid, zeroed `siginfo_t`; WNOWAIT leaves
            // the child to be waited for.
            let mut info: libc::siginfo_t = unsafe { std::mem::zeroed() };
            let waited = unsafe { libc::waitid(libc::P_PID, self.child.id() as libc::id_t, &mut info, libc::WEXITED | libc::WNOHANG | libc::WNOWAIT) };
            // (An error: there is nothing left to wait for.)
            waited != 0 || info.si_signo == libc::SIGCHLD
        }
        #[cfg(not(unix))]
        match self.child.try_wait() {
            Ok(None) => false,
            Ok(Some(status)) => {
                self.status = Some(status);
                true
            }
            Err(_) => true,
        }
    }

    /// The id of the group, while it is safe to signal: the leader was not
    /// reaped, and the id is not init's, every process's (`kill(-1)`), nor
    /// this process's own group.
    #[cfg(unix)]
    fn id(&self) -> Option<i32> {
        let pid = i32::try_from(self.child.id()).ok()?;
        // SAFETY: `getpgrp` only reads.
        (self.status.is_none() && pid > 1 && pid != unsafe { libc::getpgrp() }).then_some(pid)
    }

    /// Is a process of the group still running (a leader that ended and
    /// waits to be reaped is not)?
    #[cfg(unix)]
    fn alive(&self) -> bool {
        self.id().is_some_and(group_alive)
    }

    #[cfg(unix)]
    fn signal(&self, signal: libc::c_int) {
        if let Some(group) = self.id() {
            // SAFETY: the group is this child's (see `id`).
            unsafe { libc::kill(-group, signal) };
        }
    }

    /// Finish a watch step whose leader exited on its own. On Windows, let
    /// shared linker servers survive, as the build scheduler does. Test
    /// binaries use `stop` instead to clean up leaked children.
    pub fn finish_step(&mut self, grace: Duration) -> io::Result<ExitStatus> {
        #[cfg(windows)]
        if let Some(status) = self.status {
            if let Some(job) = self.job.take() {
                job.finish()?;
            }
            return Ok(status);
        }
        self.stop(grace)
    }

    /// Stops what still runs in the group (SIGTERM, then SIGKILL for what
    /// is still there after `grace`; nothing for a group that is gone),
    /// then reaps the leader. Returns the leader's status.
    pub fn stop(&mut self, grace: Duration) -> io::Result<ExitStatus> {
        // On Windows try_wait may already have reaped the leader. Its
        // descendants still belong to the job, so stop them first.
        #[cfg(windows)]
        if let Some(job) = self.job.take() {
            let stopped = job.terminate();
            // Descendant cleanup cannot invalidate a reaped leader's status.
            if let Some(status) = self.status {
                return Ok(status);
            }
            stopped?;
            // The leader was among the processes waited on. Never start a
            // second, unbounded wait after the job's deadline.
            let status = self.child.try_wait()?.ok_or(io::ErrorKind::TimedOut)?;
            self.status = Some(status);
            return Ok(status);
        }
        if let Some(status) = self.status {
            return Ok(status);
        }
        #[cfg(unix)]
        if self.id().is_none() {
            // Not a group this may signal: the leader alone.
            let _ = self.child.kill();
        } else {
            // Signal unconditionally before reaping: on Linux a `/proc` scan
            // can miss a descendant forked mid-scan and wrongly report the
            // group empty.
            self.signal(libc::SIGTERM);
            let deadline = Instant::now() + grace;
            let mut pause = Duration::from_micros(200);
            // A process the leader was starting when the signal came is
            // not hit by it: once the leader is gone, what is left is told
            // again, once.
            let mut again = self.leader_exited();
            let mut alive = self.alive();
            while alive && Instant::now() < deadline {
                if !again && self.leader_exited() {
                    again = true;
                    self.signal(libc::SIGTERM);
                }
                std::thread::sleep(pause);
                pause = (pause * 2).min(Duration::from_millis(10));
                alive = self.alive();
            }
            // (What was seen last still holds unless something was told
            // again since: a group that ended is not looked at twice.)
            if !again && self.leader_exited() {
                self.signal(libc::SIGTERM);
                alive = self.alive();
            }
            if alive {
                self.signal(libc::SIGKILL);
                // SIGKILL is delivered asynchronously: wait until the group has
                // actually stopped before returning (and re-signal in case a
                // process forked mid-signal). Bounded so a task stuck in
                // uninterruptible sleep cannot hang shutdown.
                let kill_deadline = Instant::now() + KILL_WAIT;
                let mut kill_pause = Duration::from_micros(200);
                while self.alive() && Instant::now() < kill_deadline {
                    std::thread::sleep(kill_pause);
                    kill_pause = (kill_pause * 2).min(Duration::from_millis(10));
                    self.signal(libc::SIGKILL);
                }
            }
        }
        #[cfg(not(unix))]
        {
            let _ = grace;
            let _ = self.child.kill();
        }
        // From here on nothing signals it: once the leader is reaped, the
        // id may be another group's (see `Group`).
        #[cfg(unix)]
        if let Ok(pid) = i32::try_from(self.child.id()) {
            release_group(pid);
        }
        let status = self.child.wait()?;
        self.status = Some(status);
        Ok(status)
    }
}

impl Drop for Group {
    fn drop(&mut self) {
        // Closing an unfinished job kills its tree. Avoid an unbounded
        // child.wait() here if explicit termination hit its deadline.
        #[cfg(windows)]
        if self.job.is_none() && self.status.is_none() {
            let _ = self.child.kill();
        }
        #[cfg(not(windows))]
        let _ = self.stop(Duration::ZERO);
    }
}

#[cfg(all(test, unix))]
mod tests {
    use super::*;

    thread_local! {
        /// How many times this thread looked through `/proc` for a group.
        #[cfg(target_os = "linux")]
        pub(super) static SCANS: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
    }

    fn sh(script: &str) -> Group {
        let mut cmd = Command::new("sh");
        cmd.args(["-c", script]);
        Group::spawn(&mut cmd).unwrap()
    }

    /// The pid a script wrote to `file`.
    fn pid_in(file: &std::path::Path) -> i32 {
        let deadline = Instant::now() + Duration::from_secs(10);
        loop {
            if let Some(pid) = std::fs::read_to_string(file).ok().and_then(|s| s.trim().parse().ok()) {
                return pid;
            }
            assert!(Instant::now() < deadline, "the shell never started");
            std::thread::sleep(Duration::from_millis(5));
        }
    }

    /// Whether `pid` is already gone (reaped) or dead/zombie waiting for init.
    fn is_gone(pid: i32) -> bool {
        #[cfg(target_os = "linux")]
        {
            match std::fs::read_to_string(format!("/proc/{pid}/stat")) {
                Ok(stat) => stat
                    .rsplit_once(')')
                    .and_then(|(_, rest)| rest.split_ascii_whitespace().next())
                    .is_some_and(|state| matches!(state, "Z" | "X")),
                Err(_) => true,
            }
        }
        #[cfg(not(target_os = "linux"))]
        {
            if unsafe { libc::kill(pid, 0) } != 0 {
                return true;
            }
            Command::new("ps").args(["-o", "state=", "-p", &pid.to_string()]).output().ok().is_some_and(|out| {
                let state = String::from_utf8_lossy(&out.stdout);
                let state = state.trim();
                state.is_empty() || state.starts_with('Z')
            })
        }
    }

    /// Whether `pid` goes away: no longer there, or a zombie that waits
    /// for an init to reap it.
    fn goes_away(pid: i32) -> bool {
        (0..500).any(|_| {
            std::thread::sleep(Duration::from_millis(2));
            is_gone(pid)
        })
    }

    fn wait_for_the_leader(group: &mut Group) {
        let deadline = Instant::now() + Duration::from_secs(10);
        while !group.leader_exited() {
            assert!(Instant::now() < deadline, "the leader never ended");
            std::thread::sleep(Duration::from_millis(2));
        }
    }

    #[test]
    fn stop_ends_the_whole_group() {
        // The leader waits on a grandchild that would outlive it.
        let dir = crate::private_tmp::PrivateDir::new("child").unwrap();
        let pid_file = dir.path().join("pid");
        let mut group = sh(&format!("sleep 60 & echo $! > '{}'; wait", pid_file.display()));
        let grandchild = pid_in(&pid_file);
        assert!(!group.leader_exited());
        let start = Instant::now();
        let status = group.stop(Duration::from_secs(5)).unwrap();
        assert!(!status.success());
        assert!(start.elapsed() < Duration::from_secs(4), "SIGTERM was enough");
        assert!(goes_away(grandchild));
    }

    #[test]
    fn stop_kills_what_ignores_sigterm() {
        // A shell takes its time to ignore SIGTERM, more on a loaded machine.
        // Wait until it says so instead of sleeping a guessed while: a signal
        // sent before the trap is in place ends it, and the test with it.
        for delay_ms in [0, 50, 150, 300] {
            let dir = crate::private_tmp::PrivateDir::new("child-term").unwrap();
            let ready = dir.path().join("ready");
            let mut group = sh(&format!(
                "sleep {}; trap '' TERM; touch '{}'; while :; do sleep 1; done",
                delay_ms as f64 / 1000.0,
                ready.display()
            ));
            let deadline = Instant::now() + Duration::from_secs(10);
            while !ready.exists() {
                assert!(Instant::now() < deadline, "the shell never ignored SIGTERM ({delay_ms} ms)");
                std::thread::sleep(Duration::from_millis(1));
            }
            let start = Instant::now();
            let status = group.stop(Duration::from_millis(150)).unwrap();
            assert_eq!(std::os::unix::process::ExitStatusExt::signal(&status), Some(libc::SIGKILL), "{delay_ms} ms");
            assert!(start.elapsed() < Duration::from_secs(5));
        }
    }

    /// A leader that ended is seen without being reaped, and its group is
    /// not waited for: nothing of it runs.
    #[test]
    fn stop_returns_the_status_of_a_leader_that_ended() {
        let mut group = sh("exit 7");
        wait_for_the_leader(&mut group);
        assert!(group.leader_exited(), "still there to be asked again");
        assert!(group.id().is_some() && !group.alive());
        let start = Instant::now();
        assert_eq!(group.stop(Duration::from_secs(20)).unwrap().code(), Some(7));
        assert!(start.elapsed() < Duration::from_secs(5), "{:?}", start.elapsed());
        // Reaped: the id may be another group's now, and is left alone.
        assert!(group.id().is_none() && !group.alive());
        assert_eq!(group.stop(Duration::ZERO).unwrap().code(), Some(7));
    }

    /// What the leader left behind is stopped while its id is still the
    /// group's: before it is reaped.
    #[test]
    fn stop_ends_what_the_leader_left_behind() {
        let dir = crate::private_tmp::PrivateDir::new("child-left").unwrap();
        let pid_file = dir.path().join("pid");
        let mut group = sh(&format!("sleep 60 & echo $! > '{}'; exit 3", pid_file.display()));
        let left = pid_in(&pid_file);
        wait_for_the_leader(&mut group);
        assert!(group.alive(), "the group outlives its leader");
        assert_eq!(group.stop(Duration::from_secs(5)).unwrap().code(), Some(3));
        assert!(goes_away(left));
    }

    /// The common end of a test: the leader exited alone. Its group is
    /// looked for once, and `/proc` tells the zombie leader from what runs.
    #[cfg(target_os = "linux")]
    #[test]
    fn a_group_that_ended_is_looked_for_once() {
        let mut group = sh("exit 5");
        wait_for_the_leader(&mut group);
        let leader = group.id().unwrap();
        assert_eq!(group_runs(leader), Some(false), "a zombie leader runs nothing");
        // SAFETY: `getpgrp` only reads.
        assert_eq!(group_runs(unsafe { libc::getpgrp() }), Some(true), "this thread runs in its group");
        SCANS.with(|scans| scans.set(0));
        assert_eq!(group.stop(Duration::from_secs(5)).unwrap().code(), Some(5));
        assert_eq!(SCANS.with(std::cell::Cell::get), 1);
    }

    /// When a background child ignores SIGTERM and has to be SIGKILLed after
    /// the leader has already exited, `stop` does not return until the child
    /// has actually stopped.
    #[test]
    fn stop_waits_for_sigkilled_grandchild() {
        let dir = crate::private_tmp::PrivateDir::new("child-sigkill").unwrap();
        let pid_file = dir.path().join("pid");
        let ready = dir.path().join("ready");
        let mut group = sh(&format!(
            "(trap '' TERM; touch '{}'; while :; do sleep 1; done) & echo $! > '{}'; while [ ! -e '{}' ]; do sleep 0.01; done; exit 0",
            ready.display(),
            pid_file.display(),
            ready.display(),
        ));
        let grandchild = pid_in(&pid_file);
        wait_for_the_leader(&mut group);
        assert!(group.alive(), "the SIGTERM-ignoring grandchild outlives its leader");
        let status = group.stop(Duration::from_millis(50)).unwrap();
        assert_eq!(status.code(), Some(0));
        assert!(is_gone(grandchild), "grandchild {grandchild} was still running after stop returned");
    }

    #[test]
    fn dropping_a_group_ends_it() {
        let dir = crate::private_tmp::PrivateDir::new("child-drop").unwrap();
        let pid_file = dir.path().join("pid");
        let group = sh(&format!("sleep 60 & echo $! > '{}'; wait", pid_file.display()));
        let grandchild = pid_in(&pid_file);
        drop(group);
        assert!(goes_away(grandchild));
    }
}

#[cfg(test)]
mod retry_tests {
    use super::*;
    use std::time::Instant;

    #[test]
    fn retry_busy_retries_executable_file_busy_until_success() {
        let mut attempts = 0usize;
        let result = retry_busy(|| {
            attempts += 1;
            if attempts < 4 {
                Err(io::Error::from(io::ErrorKind::ExecutableFileBusy))
            } else {
                Ok(42)
            }
        });
        assert_eq!(result.unwrap(), 42);
        assert_eq!(attempts, 4);
    }

    #[test]
    fn retry_busy_gives_up_after_bounded_attempts() {
        let mut attempts = 0usize;
        let err = retry_busy::<()>(|| {
            attempts += 1;
            Err(io::Error::from(io::ErrorKind::ExecutableFileBusy))
        })
        .unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::ExecutableFileBusy);
        assert_eq!(attempts, ETXTBSY_MAX_ATTEMPTS);
    }

    #[test]
    fn retry_busy_does_not_retry_other_errors() {
        for kind in [io::ErrorKind::NotFound, io::ErrorKind::PermissionDenied] {
            let mut attempts = 0usize;
            let start = Instant::now();
            let err = retry_busy::<()>(|| {
                attempts += 1;
                Err(io::Error::from(kind))
            })
            .unwrap_err();
            assert_eq!(err.kind(), kind);
            assert_eq!(attempts, 1);
            assert!(start.elapsed() < Duration::from_millis(50), "non-ETXTBSY error slept: {:?}", start.elapsed());
        }
    }
}
