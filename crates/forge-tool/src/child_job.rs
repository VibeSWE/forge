//! Windows child processes that end with the process that started them.
//!
//! A job object holds a process tree with kill-on-close; the child is
//! created suspended so it is in the job before its first instruction and
//! resumed through its process handle.

use std::ffi::c_void;
use std::io;
use std::os::windows::io::{AsHandle, AsRawHandle, FromRawHandle, OwnedHandle};
use std::os::windows::process::CommandExt;
use std::process::{Child, Command};
use std::time::Instant;

#[repr(C)]
#[derive(Default)]
struct Limits {
    times: [i64; 2],
    flags: u32,
    working_set: [usize; 2],
    active_processes: u32,
    affinity: usize,
    priority_class: u32,
    scheduling_class: u32,
    io: [u64; 6],
    memory: [usize; 4],
}

const _: () = {
    // JOBOBJECT_EXTENDED_LIMIT_INFORMATION: the basic limits, IO_COUNTERS
    // and four SIZE_Ts. The basic limits end on an 8-byte boundary.
    assert!(std::mem::offset_of!(Limits, flags) == 16);
    assert!(std::mem::offset_of!(Limits, io) == if cfg!(target_pointer_width = "64") { 64 } else { 48 });
    assert!(size_of::<Limits>() == if cfg!(target_pointer_width = "64") { 144 } else { 112 });
};

const BASIC_PROCESS_ID_LIST: i32 = 3;
const SYNCHRONIZE: u32 = 0x0010_0000;
const PROCESS_QUERY_LIMITED_INFORMATION: u32 = 0x1000;
const ERROR_INVALID_PARAMETER: i32 = 87;
const ERROR_MORE_DATA: i32 = 234;
const WAIT_TIMEOUT: u32 = 258;
const EXTENDED_LIMIT_INFORMATION: i32 = 9;
const KILL_ON_JOB_CLOSE: u32 = 0x2000;
const CREATE_SUSPENDED: u32 = 0x4;

#[link(name = "kernel32")]
unsafe extern "system" {
    fn CreateJobObjectW(attributes: *const c_void, name: *const u16) -> *mut c_void;
    fn SetInformationJobObject(job: *mut c_void, class: i32, info: *const c_void, len: u32) -> i32;
    fn AssignProcessToJobObject(job: *mut c_void, process: *mut c_void) -> i32;
    fn TerminateJobObject(job: *mut c_void, code: u32) -> i32;
    fn QueryInformationJobObject(job: *mut c_void, class: i32, info: *mut c_void, len: u32, returned: *mut u32) -> i32;
    fn OpenProcess(access: u32, inherit: i32, pid: u32) -> *mut c_void;
    fn IsProcessInJob(process: *mut c_void, job: *mut c_void, result: *mut i32) -> i32;
    fn WaitForSingleObject(handle: *mut c_void, milliseconds: u32) -> u32;
}

#[link(name = "ntdll")]
unsafe extern "system" {
    fn NtResumeProcess(process: *mut c_void) -> i32;
}

/// Starts `cmd` in a job of its own, which it is in before it runs: it is
/// suspended until then. It does not run at all when this fails.
pub(crate) fn spawn(cmd: &mut Command) -> io::Result<(Child, Job)> {
    let (child, handle, process) = spawn_in_job(cmd).map_err(|e| match e {
        SpawnError::Job(e) | SpawnError::Process(e) => e,
    })?;
    Ok((child, Job { handle, process }))
}

/// Tests and watch steps keep kill-on-close armed until the caller
/// distinguishes a normal exit from a timeout or cancellation.
pub(crate) struct GroupJob(OwnedHandle);

impl GroupJob {
    pub(crate) fn spawn(cmd: &mut Command) -> io::Result<(Child, Option<Self>)> {
        match spawn_in_job(cmd) {
            Ok((child, handle, _)) => Ok((child, Some(Self(handle)))),
            // An enclosing job may forbid nesting. Nothing ran in that
            // case, so start normally and let Group stop the child alone.
            Err(SpawnError::Job(_)) => crate::child::spawn(cmd).map(|child| (child, None)),
            Err(SpawnError::Process(e)) => Err(e),
        }
    }

    /// As in Job::drop, let shared linker servers outlive a completed build.
    pub(crate) fn finish(self) -> io::Result<()> {
        limit(&self.0, 0)
    }

    pub(crate) fn terminate(self) -> io::Result<()> {
        let deadline = Instant::now() + crate::child::KILL_WAIT;
        let mut buffer = vec![0usize; 16];
        loop {
            let ids = self.process_ids(&mut buffer, deadline)?;
            if ids.is_empty() {
                return Ok(());
            }
            // Job accounting can reach zero before processes release their
            // resources. Keep their handles across TerminateJobObject.
            let mut members = Vec::with_capacity(ids.len());
            for &pid in ids {
                remaining_ms(deadline)?;
                if let Some(process) = self.member(pid as u32)? {
                    members.push(process);
                }
            }
            // SAFETY: this is our own job, with full access.
            if unsafe { TerminateJobObject(self.0.as_raw_handle(), 1) } == 0 {
                return Err(io::Error::last_os_error());
            }
            for process in members {
                let ms = remaining_ms(deadline)?;
                // SAFETY: we own a live handle with SYNCHRONIZE access.
                match unsafe { WaitForSingleObject(process.as_raw_handle(), ms) } {
                    0 => {}
                    WAIT_TIMEOUT => return Err(io::ErrorKind::TimedOut.into()),
                    _ => return Err(io::Error::last_os_error()),
                }
            }
            // A child being created during termination can join the job late.
        }
    }

    fn process_ids<'a>(&self, buffer: &'a mut Vec<usize>, deadline: Instant) -> io::Result<&'a [usize]> {
        // JOBOBJECT_BASIC_PROCESS_ID_LIST: two DWORD counts, then ULONG_PTRs.
        const HEADER: usize = size_of::<[u32; 2]>() / size_of::<usize>();
        const MAX_WORDS: usize = 65_536;
        loop {
            remaining_ms(deadline)?;
            // SAFETY: the buffer is pointer-aligned and includes the header.
            let ok = unsafe {
                QueryInformationJobObject(
                    self.0.as_raw_handle(),
                    BASIC_PROCESS_ID_LIST,
                    buffer.as_mut_ptr().cast(),
                    size_of_val(buffer.as_slice()) as u32,
                    std::ptr::null_mut(),
                )
            };
            if ok == 0 {
                let error = io::Error::last_os_error();
                if error.raw_os_error() != Some(ERROR_MORE_DATA) {
                    return Err(error);
                }
            } else {
                // SAFETY: the first two DWORDs fit and are aligned on both ABIs.
                let [assigned, listed] = unsafe { *buffer.as_ptr().cast::<[u32; 2]>() };
                // A short list fits even if the assigned count changed during the query.
                if listed == assigned || (listed as usize) < buffer.len() - HEADER {
                    return buffer[HEADER..]
                        .get(..listed as usize)
                        .ok_or_else(|| io::ErrorKind::InvalidData.into());
                }
            }
            if buffer.len() >= MAX_WORDS {
                return Err(io::ErrorKind::InvalidData.into());
            }
            buffer.resize((buffer.len() * 2).min(MAX_WORDS), 0);
        }
    }

    fn member(&self, pid: u32) -> io::Result<Option<OwnedHandle>> {
        // SAFETY: OpenProcess takes only integer arguments.
        let raw = unsafe { OpenProcess(SYNCHRONIZE | PROCESS_QUERY_LIMITED_INFORMATION, 0, pid) };
        if raw.is_null() {
            let error = io::Error::last_os_error();
            // The process may have exited since the query.
            return if error.raw_os_error() == Some(ERROR_INVALID_PARAMETER) { Ok(None) } else { Err(error) };
        }
        // SAFETY: OpenProcess returned a new handle owned by us.
        let process = unsafe { OwnedHandle::from_raw_handle(raw) };
        // A PID could have been reused. Never wait on an unrelated process.
        let mut member = 0;
        // SAFETY: both handles are live and member is writable.
        if unsafe { IsProcessInJob(process.as_raw_handle(), self.0.as_raw_handle(), &mut member) } == 0 {
            return Err(io::Error::last_os_error());
        }
        Ok((member != 0).then_some(process))
    }
}

fn remaining_ms(deadline: Instant) -> io::Result<u32> {
    let remaining = deadline.saturating_duration_since(Instant::now());
    if remaining.is_zero() {
        return Err(io::ErrorKind::TimedOut.into());
    }
    Ok(remaining.as_nanos().div_ceil(1_000_000) as u32)
}

enum SpawnError {
    Job(io::Error),
    Process(io::Error),
}

fn spawn_in_job(cmd: &mut Command) -> Result<(Child, OwnedHandle, OwnedHandle), SpawnError> {
    let handle = create().map_err(SpawnError::Job)?;
    limit(&handle, KILL_ON_JOB_CLOSE).map_err(SpawnError::Job)?;
    let child = cmd.creation_flags(CREATE_SUSPENDED).spawn();
    cmd.creation_flags(0);
    let mut child = child.map_err(SpawnError::Process)?;
    let assigned = assign(&handle, &child).map_err(SpawnError::Job);
    let process = match assigned.and_then(|process| {
        resume(&process).map_err(SpawnError::Process)?;
        Ok(process)
    }) {
        Ok(process) => process,
        Err(e) => {
            let _ = child.kill();
            let _ = child.wait();
            return Err(e);
        }
    };
    Ok((child, handle, process))
}

fn create() -> io::Result<OwnedHandle> {
    // SAFETY: no attributes (no child inherits it), no name.
    let handle = unsafe { CreateJobObjectW(std::ptr::null(), std::ptr::null()) };
    if handle.is_null() {
        return Err(io::Error::last_os_error());
    }
    // SAFETY: a handle that is ours.
    Ok(unsafe { OwnedHandle::from_raw_handle(handle) })
}

fn limit(job: &OwnedHandle, flags: u32) -> io::Result<()> {
    let limits = Limits { flags, ..Limits::default() };
    // SAFETY: a valid handle, and the structure of this class.
    let set = unsafe {
        SetInformationJobObject(
            job.as_raw_handle(),
            EXTENDED_LIMIT_INFORMATION,
            (&raw const limits).cast(),
            size_of::<Limits>() as u32,
        )
    };
    if set == 0 { Err(io::Error::last_os_error()) } else { Ok(()) }
}

fn assign(job: &OwnedHandle, child: &Child) -> io::Result<OwnedHandle> {
    let process = child.as_handle().try_clone_to_owned()?;
    // SAFETY: two valid handles.
    if unsafe { AssignProcessToJobObject(job.as_raw_handle(), process.as_raw_handle()) } == 0 {
        return Err(io::Error::last_os_error());
    }
    Ok(process)
}

/// Resumes a suspended process through its handle. The child has only one
/// thread before it runs.
fn resume(process: &OwnedHandle) -> io::Result<()> {
    // SAFETY: a valid process handle owned by this process.
    let status = unsafe { NtResumeProcess(process.as_raw_handle()) };
    if status >= 0 {
        Ok(())
    } else {
        Err(io::Error::other(format!("cannot resume child process: NTSTATUS {status:#x}")))
    }
}

/// What is in it ends with this process, or when this is dropped while the
/// process it was made for runs.
#[derive(Debug)]
pub(crate) struct Job {
    handle: OwnedHandle,
    process: OwnedHandle,
}

impl Drop for Job {
    fn drop(&mut self) {
        // SAFETY: a valid handle.
        if unsafe { WaitForSingleObject(self.process.as_raw_handle(), 0) } == 0 {
            // It ended. The servers of the linker live on.
            let _ = limit(&self.handle, 0);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn missing_executable_is_a_process_error() {
        let mut cmd = Command::new(r".\no-such-forge-tool-command.exe");
        assert!(matches!(spawn_in_job(&mut cmd), Err(SpawnError::Process(e)) if e.kind() == io::ErrorKind::NotFound));
    }

    #[test]
    fn job_members_are_waited_on_even_when_the_list_grows() {
        let mut cmd = Command::new("ping.exe");
        cmd.args(["-n", "60", "127.0.0.1"]).stdout(std::process::Stdio::null());
        let (mut child, job) = GroupJob::spawn(&mut cmd).unwrap();
        let job = job.unwrap();
        let mut other = cmd.spawn().unwrap();
        assign(&job.0, &other).unwrap();
        let mut buffer = vec![0; size_of::<[u32; 2]>() / size_of::<usize>() + 1];
        let ids = job.process_ids(&mut buffer, Instant::now() + crate::child::KILL_WAIT).unwrap();
        assert!(ids.contains(&(child.id() as usize)) && ids.contains(&(other.id() as usize)));
        assert!(job.member(std::process::id()).unwrap().is_none());
        job.terminate().unwrap();
        assert!(child.try_wait().unwrap().is_some() && other.try_wait().unwrap().is_some());
    }

    #[test]
    fn a_process_runs_once_it_is_in_its_job_and_ends_with_it() {
        let mut cmd = Command::new("cmd");
        cmd.args(["/c", "exit 7"]);
        let (mut child, job) = spawn(&mut cmd).unwrap();
        assert_eq!(child.wait().unwrap().code(), Some(7));
        drop(job);
        // The command is not left suspending what it starts.
        assert_eq!(cmd.status().unwrap().code(), Some(7));
        let mut cmd = Command::new("ping");
        let cmd = cmd.args(["-n", "60", "127.0.0.1"]);
        cmd.stdout(std::process::Stdio::null());
        let (mut child, job) = spawn(cmd).unwrap();
        std::thread::sleep(std::time::Duration::from_millis(100));
        assert!(child.try_wait().unwrap().is_none());
        let started = std::time::Instant::now();
        drop(job);
        child.wait().unwrap();
        assert!(started.elapsed() < std::time::Duration::from_secs(20));
    }
}
