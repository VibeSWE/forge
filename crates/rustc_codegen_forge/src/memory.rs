//! Keeping rustc's memory and the backend's apart in time.
//!
//! The most a large optimized crate needs at once is when its last codegen
//! unit is lowered: rustc still has the MIR, types and metadata of the whole
//! crate, and the IR of every unit waits to be linked into one module. The
//! backend then allocates while the pages rustc freed stay with the
//! process. For such a crate:
//!
//! * the bodies of a unit are packed as soon as it is lowered
//!   ([`forge_ir::packed`]);
//! * they are unpacked once rustc has dropped its tables
//!   ([`wait_for_frontend`]), which it does at the same moment;
//! * the pages those took go back to the system ([`release_free_pages`]).

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Condvar, Mutex};
use std::time::Duration;

/// The size of a crate worth the trouble, in MIR statements and terminators
/// as rustc estimates them for its codegen units. Below, the waiting IR is a
/// small part of what the frontend needs.
const LARGE_CRATE: usize = 80_000;

/// This process compiles a large crate, see [`start`].
static STAGED: AtomicBool = AtomicBool::new(false);
static FRONTEND_DONE: (Mutex<bool>, Condvar) = (Mutex::new(false), Condvar::new());

/// Whether this crate is using staged packing/unpacking around frontend drop.
pub(crate) fn is_staged() -> bool {
    STAGED.load(Ordering::Relaxed)
}

/// Before the units of a crate are lowered: whether to pack them.
/// (`FORGE_NO_PACK=1`: never.)
pub(crate) fn start(size_estimate: usize) -> bool {
    let staged = size_estimate >= LARGE_CRATE && !crate::env_flag("FORGE_NO_PACK");
    STAGED.store(staged, Ordering::Relaxed);
    *FRONTEND_DONE.0.lock().unwrap() = false;
    if staged {
        // What type checking and monomorphization no longer use.
        release_free_pages();
    }
    staged
}

/// rustc has dropped its tables, and only waits for the backend.
pub(crate) fn frontend_done() {
    if STAGED.load(Ordering::Relaxed) {
        release_free_pages();
    }
    *FRONTEND_DONE.0.lock().unwrap() = true;
    FRONTEND_DONE.1.notify_all();
}

/// Waits until [`frontend_done`]: well under a tenth of a second after the
/// last unit is lowered. When rustc stops on an error in between, it waits
/// for the thread that is here, so not forever: more memory is all it costs.
pub(crate) fn wait_for_frontend() {
    let done = FRONTEND_DONE.0.lock().unwrap();
    drop(FRONTEND_DONE.1.wait_timeout_while(done, Duration::from_secs(1), |done| !*done));
}

/// Gives the free pages of rustc's allocator back to the system.
///
/// jemalloc keeps them for the next allocations of the same arena and
/// returns them little by little, as that arena is used. rustc's main thread
/// frees nearly everything it has and then only waits, while the threads of
/// the backend allocate from other arenas: its pages would stay until the
/// process ends.
///
/// Only where rustc's executable exports jemalloc's interface: elsewhere
/// (another allocator, or a `mallctl` the dynamic linker does not see, as on
/// Linux) nothing happens.
#[cfg(target_vendor = "apple")]
pub(crate) fn release_free_pages() {
    use std::ffi::{c_char, c_int, c_void};
    use std::ptr::null_mut;
    type Mallctl = unsafe extern "C" fn(*const c_char, *mut c_void, *mut usize, *mut c_void, usize) -> c_int;
    unsafe extern "C" {
        fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
    }
    /// `RTLD_DEFAULT`: every image of the process.
    const EVERYWHERE: *mut c_void = std::ptr::without_provenance_mut(-2_isize as usize);
    static MALLCTL: std::sync::OnceLock<Option<Mallctl>> = std::sync::OnceLock::new();
    let mallctl = MALLCTL.get_or_init(|| {
        // SAFETY: a NUL-terminated name, and the handle documented for a
        // search in the whole process.
        let found = unsafe { dlsym(EVERYWHERE, c"_rjem_mallctl".as_ptr()) };
        // SAFETY: jemalloc's `mallctl` has this signature, and the
        // executable it is in stays loaded.
        (!found.is_null()).then(|| unsafe { std::mem::transmute::<*mut c_void, Mallctl>(found) })
    });
    let Some(mallctl) = mallctl else { return };
    // The free objects this thread caches, then the unused dirty pages of
    // all arenas (4096: `MALLCTL_ARENAS_ALL`).
    for action in [c"thread.tcache.flush", c"arena.4096.purge"] {
        // SAFETY: both take no value and return none. A version that does
        // not know one returns an error and does nothing.
        unsafe { mallctl(action.as_ptr(), null_mut(), null_mut(), null_mut(), 0) };
    }
}

#[cfg(all(target_os = "linux", target_env = "gnu"))]
pub(crate) fn release_free_pages() {
    // (Under one lock with the calls of `forge`.)
    #[cfg(feature = "backend")]
    forge::release_free_pages();
}

#[cfg(not(any(target_vendor = "apple", all(target_os = "linux", target_env = "gnu"))))]
pub(crate) fn release_free_pages() {}

#[test]
fn waiting_for_the_frontend_ends() {
    // Small: nothing to pack.
    assert!(!start(LARGE_CRATE - 1));
    assert!(start(LARGE_CRATE));
    let waiting = std::thread::spawn(wait_for_frontend);
    frontend_done();
    waiting.join().unwrap();
    // Already done: at once. Never done: not forever.
    let t = std::time::Instant::now();
    wait_for_frontend();
    assert!(t.elapsed() < Duration::from_millis(900));
    assert!(start(LARGE_CRATE));
    wait_for_frontend();
}
