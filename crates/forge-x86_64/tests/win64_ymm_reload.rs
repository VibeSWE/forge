//! A 256-bit value that both sides of a branch reload, one of them after a
//! Win64 call.
//!
//! The moves of an edge block go before the branch into it, and the other
//! side then drops the ones it repeats (`src/emit/edge_hoist.rs`). A Win64
//! call keeps the low 128 bits of `ymm6`..`ymm15` only, so a reload that
//! comes after such a call repeats nothing: without it, the upper half of
//! the value is lost.
//!
//! The shape of the code is checked on every host. On x86-64 the functions
//! also run in this process, with no C compiler involved. That test prints
//! `EXECUTED` once per calling convention. On a CPU without AVX2 it prints
//! `SKIPPED` instead, and fails only if `FORGE_TEST_REQUIRE_AVX2=1` asks for it.

#[cfg(target_arch = "x86_64")]
mod common;

use std::fmt::Write as _;

use forge_codegen::{CompiledFunction, Triple};

const VZEROUPPER: [u8; 3] = [0xc5, 0xf8, 0x77];

/// What the function compares the first call's result with: an immediate
/// byte that finds the compare in the code.
const PIVOT: u8 = 0x5b;

/// Vectors live where the value is used again. How many decides which
/// register it is reloaded into, and that is the allocator's business: the
/// tests go through all of these and ask that some reach `ymm6`..`ymm15`.
const TEMPS: std::ops::Range<usize> = 0..10;

/// Byte offsets in the buffer: the value, the temporaries after it, then
/// what each side of the branch computes and what the second call returns.
const SIDE: usize = 512;
const JOIN: usize = 544;
const SECOND: usize = 576;

/// A caller of a Win64 function: its name here, target and convention.
struct Caller {
    name: &'static str,
    triple: &'static str,
    conv: &'static str,
}

const SYSV: Caller = Caller { name: "sysv-calls-win64", triple: "x86_64-unknown-linux-gnu", conv: "" };
const WIN64_ON_LINUX: Caller = Caller { name: "win64cc-calls-win64", triple: "x86_64-unknown-linux-gnu", conv: " win64cc" };
const WIN64: Caller = Caller { name: "windows-calls-win64", triple: "x86_64-pc-windows-msvc", conv: "" };
const CALLERS: [Caller; 3] = [SYSV, WIN64_ON_LINUX, WIN64];

/// `f(buffer, g, x)`: reads `v`, calls `g(x)` and compares the result with
/// `PIVOT`. When it differs, `block1` calls `g` again (if `second_call`) and
/// uses `v` while `temps` other vectors are live. Both ways then use `v`.
fn compile(caller: &Caller, temps: usize, second_call: bool) -> CompiledFunction {
    let mut ir = format!(
        "func @f(i64, i64, i64) -> i64{} export target_features \"avx2\" {{
  sig0 = (i64) -> i64 win64cc
block0(p: i64, g: i64, x: i64):
  v = load.v256 p
  r0 = call_indirect sig0, g(x)
  k = iconst.i64 {PIVOT}
  c = icmp eq r0, k
  brif c, block2, block1
block1:
",
        caller.conv
    );
    if second_call {
        writeln!(ir, "  r1 = call_indirect sig0, g(r0)\n  store r1, p+{SECOND}").unwrap();
    }
    // Two uses each: a load used once becomes an operand, not a register.
    for i in 0..temps {
        writeln!(ir, "  t{i} = load.v256 p+{}", 32 * (i + 1)).unwrap();
    }
    writeln!(ir, "  a0 = viadd.i64x4 v, v").unwrap();
    for i in 0..temps {
        writeln!(ir, "  a{} = vbxor.i64x4 a{i}, t{i}", i + 1).unwrap();
    }
    for i in 0..temps {
        writeln!(ir, "  a{} = viadd.i64x4 a{}, t{i}", temps + i + 1, temps + i).unwrap();
    }
    writeln!(ir, "  store a{}, p+{SIDE}\n  jump block2", 2 * temps).unwrap();
    writeln!(ir, "block2:\n  z = viadd.i64x4 v, v\n  store z, p+{JOIN}\n  return r0\n}}").unwrap();

    let module = forge_ir::parse::parse_module(&ir).unwrap_or_else(|e| panic!("{e}\n{ir}"));
    forge_ir::verify::verify_module(&module).unwrap_or_else(|e| panic!("{e}\n{ir}"));
    let (_, body) = module.defined_funcs().next().unwrap();
    let mut body = body.clone();
    // The order the optimizer's layout would give: the edge moves need it.
    body.emit_order = body.layout.clone();
    let isa = forge_x86_64::isa(Triple::parse(caller.triple).unwrap());
    let f = isa.compile_function(&module.decls, &body, &mut Default::default()).unwrap_or_else(|e| panic!("{e:?}\n{ir}"));
    assert!(f.relocs.is_empty(), "{}: the code must run on its own", caller.name);
    f
}

/// `vmovups ymm, [rsp or rbp + disp]`: a 256-bit reload of a stack slot.
#[derive(Clone, Copy, PartialEq, Debug)]
struct Reload {
    ymm: u8,
    base: u8,
    disp: i32,
}

/// The reload `code` starts with, and its length.
fn reload(code: &[u8]) -> Option<(Reload, usize)> {
    // VEX.256.0F 10 /r. The L bit is what makes it 256 bits wide.
    let (high, modrm, rest) = match *code {
        [0xc5, 0xfc, 0x10, modrm, ref rest @ ..] => (0, modrm, rest),
        [0xc5, 0x7c, 0x10, modrm, ref rest @ ..] => (8, modrm, rest),
        _ => return None,
    };
    let (base, rest, len) = match (modrm & 7, modrm >> 6) {
        (4, _) if rest.first() == Some(&0x24) => (4, &rest[1..], 5),
        (5, 1 | 2) => (5, rest, 4),
        _ => return None,
    };
    let (disp, len) = match modrm >> 6 {
        0 => (0, len),
        1 => (i32::from(*rest.first()? as i8), len + 1),
        2 => (i32::from_le_bytes(*rest.first_chunk::<4>()?), len + 4),
        _ => return None,
    };
    Some((Reload { ymm: high + ((modrm >> 3) & 7), base, disp }, len))
}

fn reloads(code: &[u8]) -> Vec<Reload> {
    (0..code.len()).filter_map(|i| reload(&code[i..])).map(|(r, _)| r).collect()
}

fn find(code: &[u8], from: usize, what: impl Fn(&[u8]) -> bool) -> Option<usize> {
    (from..code.len()).find(|&i| what(&code[i..]))
}

/// The offset of the conditional branch, and the 256-bit reloads between
/// the first call and it: they run on both of its sides.
fn branch(code: &[u8]) -> (usize, Vec<Reload>) {
    let call = find(code, 0, |c| c.starts_with(&VZEROUPPER)).unwrap_or_else(|| panic!("no vzeroupper: {code:02x?}"));
    let cmp = find(code, call, |c| matches!(c, [0x48 | 0x49, 0x83, 0xf8..=0xff, PIVOT, ..]))
        .unwrap_or_else(|| panic!("no compare with {PIVOT:#x}: {code:02x?}"));
    let mut at = cmp + 4;
    while let Some((_, len)) = reload(&code[at..]) {
        at += len;
    }
    assert!(matches!(code[at..], [0x74 | 0x75, ..] | [0x0f, 0x84 | 0x85, ..]), "no branch at {at:#x}: {code:02x?}");
    (at, reloads(&code[call..at]))
}

/// The register above `ymm5` that `code` reloads before the branch: one
/// whose upper half the second call loses. `None` when it has none.
fn exposed(code: &[u8]) -> Option<Reload> {
    branch(code).1.into_iter().find(|r| r.ymm >= 6)
}

#[test]
fn a_reload_after_a_win64_call_stays() {
    for caller in &CALLERS {
        let mut registers = Vec::new();
        for temps in TEMPS {
            let f = compile(caller, temps, true);
            let Some(before) = exposed(&f.code) else { continue };
            let second = find(&f.code, branch(&f.code).0, |c| c.starts_with(&VZEROUPPER)).expect("no second vzeroupper");
            assert!(
                reloads(&f.code[second..]).contains(&before),
                "{}, {temps} temporaries: {before:?} is not loaded again after the second call: {:02x?}",
                caller.name,
                f.code
            );
            registers.push(before.ymm);
        }
        assert!(!registers.is_empty(), "{}: no reload of ymm6..ymm15 before the branch, this test checks nothing", caller.name);
    }
}

/// The same functions without the second call: the reload is a repeated one
/// and goes. This fails when the pass does not drop anything (say, under
/// `FORGE_X86_NO_EDGE_DEDUP=1`), and the other tests then prove nothing.
#[test]
fn a_reload_with_no_call_before_it_is_dropped() {
    for caller in &CALLERS {
        let dropped = TEMPS.filter(|&temps| {
            let f = compile(caller, temps, false);
            let (at, before) = branch(&f.code);
            let after = reloads(&f.code[at..]);
            !before.is_empty() && before.iter().all(|r| !after.contains(r))
        });
        assert!(dropped.count() > 0, "{}: every reload before the branch is repeated after it", caller.name);
    }
}

#[test]
#[cfg_attr(not(target_arch = "x86_64"), ignore = "runs x86-64 code")]
fn the_upper_half_survives_a_win64_call() {
    #[cfg(target_arch = "x86_64")]
    native::run();
    #[cfg(not(target_arch = "x86_64"))]
    panic!("this test runs x86-64 code");
}

#[cfg(target_arch = "x86_64")]
mod native {
    use std::ffi::c_void;
    use std::io::Write as _;

    use super::*;

    type Callee = unsafe extern "win64" fn(u64) -> u64;

    const WORDS: usize = 80;

    #[repr(C, align(32))]
    struct Buffer([u64; WORDS]);

    /// `x + 1`, and the upper halves of `ymm0`..`ymm15` are gone, as the
    /// convention allows.
    #[target_feature(enable = "avx")]
    unsafe extern "win64" fn callee(x: u64) -> u64 {
        std::arch::x86_64::_mm256_zeroupper();
        x + 1
    }

    /// Past the test harness, which hides what a passing test prints.
    fn report(line: &str) {
        let mut stderr = std::io::stderr().lock();
        writeln!(stderr, "win64_ymm_reload: {line}").unwrap();
    }

    /// A copy of `code` that can run. It stays until the process ends.
    #[cfg(unix)]
    fn executable(code: &[u8]) -> *mut c_void {
        unsafe extern "C" {
            fn mmap(addr: *mut c_void, len: usize, prot: i32, flags: i32, fd: i32, off: i64) -> *mut c_void;
            fn mprotect(addr: *mut c_void, len: usize, prot: i32) -> i32;
        }
        let map_anon = if cfg!(target_os = "linux") { 0x20 } else { 0x1000 };
        // SAFETY: a new private mapping of at least `code.len()` bytes,
        // written before it becomes read and execute only.
        unsafe {
            // PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON
            let at = mmap(std::ptr::null_mut(), code.len(), 3, 2 | map_anon, -1, 0);
            assert!(at.addr() != usize::MAX, "mmap: {}", std::io::Error::last_os_error());
            std::ptr::copy_nonoverlapping(code.as_ptr(), at.cast(), code.len());
            // PROT_READ | PROT_EXEC
            assert_eq!(mprotect(at, code.len(), 5), 0, "mprotect: {}", std::io::Error::last_os_error());
            at
        }
    }

    /// A copy of `code` that can run. It stays until the process ends.
    #[cfg(windows)]
    fn executable(code: &[u8]) -> *mut c_void {
        #[link(name = "kernel32")]
        unsafe extern "system" {
            fn VirtualAlloc(addr: *mut c_void, len: usize, kind: u32, protect: u32) -> *mut c_void;
            fn VirtualProtect(addr: *mut c_void, len: usize, protect: u32, old: *mut u32) -> i32;
        }
        // SAFETY: a new allocation of at least `code.len()` bytes, written
        // before it becomes read and execute only.
        unsafe {
            // MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE
            let at = VirtualAlloc(std::ptr::null_mut(), code.len(), 0x3000, 0x04);
            assert!(!at.is_null(), "VirtualAlloc: {}", std::io::Error::last_os_error());
            std::ptr::copy_nonoverlapping(code.as_ptr(), at.cast(), code.len());
            // PAGE_EXECUTE_READ
            let mut old = 0;
            assert!(VirtualProtect(at, code.len(), 0x20, &mut old) != 0, "VirtualProtect: {}", std::io::Error::last_os_error());
            at
        }
    }

    /// The buffer before the call: the inputs, whose words are all distinct
    /// and not zero, then all ones where the results go.
    fn input() -> [u64; WORDS] {
        std::array::from_fn(|i| if i < SIDE / 8 { (i as u64 + 1).wrapping_mul(0x9e37_79b9_7f4a_7c15) } else { !0 })
    }

    /// What `f` leaves in the buffer.
    fn expected(temps: usize, x: u64) -> [u64; WORDS] {
        let start = input();
        let mut b = start;
        for lane in 0..4 {
            let twice = start[lane].wrapping_mul(2);
            if x + 1 != u64::from(PIVOT) {
                let t = |i: usize| start[4 * (i + 1) + lane];
                let xored = (0..temps).fold(twice, |a, i| a ^ t(i));
                b[SIDE / 8 + lane] = (0..temps).fold(xored, |a, i| a.wrapping_add(t(i)));
                b[SECOND / 8] = x + 2;
            }
            b[JOIN / 8 + lane] = twice;
        }
        b
    }

    pub fn run() {
        if !std::arch::is_x86_feature_detected!("avx2") {
            report("SKIPPED, no AVX2 on this CPU: no 256-bit code ran");
            let required = std::env::var("FORGE_TEST_REQUIRE_AVX2").is_ok_and(|v| !v.is_empty() && v != "0");
            assert!(!required, "FORGE_TEST_REQUIRE_AVX2 is set and this CPU has no AVX2");
            return;
        }
        let mut wrong = Vec::new();
        for caller in &CALLERS {
            let sysv = caller.name == SYSV.name;
            // Windows has no System V callers of its own.
            if sysv && cfg!(windows) {
                continue;
            }
            let (mut calls, mut registers) = (0, Vec::new());
            for temps in TEMPS {
                let f = compile(caller, temps, true);
                let exposed = exposed(&f.code).map(|r| r.ymm);
                registers.extend(exposed);
                let at = executable(&common::image(&f));
                // Straight to the join, then through the second call.
                for x in [u64::from(PIVOT) - 1, 7] {
                    let mut buffer = Buffer(input());
                    let p = buffer.0.as_mut_ptr();
                    // SAFETY: `at` is the code of a function of this type,
                    // which stays within the buffer, and AVX2 is there.
                    let result = unsafe {
                        if sysv {
                            std::mem::transmute::<*mut c_void, unsafe extern "sysv64" fn(*mut u64, Callee, u64) -> u64>(at)(p, callee, x)
                        } else {
                            std::mem::transmute::<*mut c_void, unsafe extern "win64" fn(*mut u64, Callee, u64) -> u64>(at)(p, callee, x)
                        }
                    };
                    calls += 1;
                    let want = expected(temps, x);
                    if result != x + 1 || buffer.0 != want {
                        let words: Vec<_> = (0..WORDS).filter(|&i| buffer.0[i] != want[i]).map(|i| (i, buffer.0[i], want[i])).collect();
                        wrong.push(format!(
                            "{}, {temps} temporaries, f({x}) = {result}, register reloaded before the branch: {exposed:?}, (word, got, want) in hex: {words:x?}",
                            caller.name
                        ));
                    }
                }
            }
            report(&format!("EXECUTED {}: {calls} calls, 256-bit reloads before the branch in ymm{registers:?}", caller.name));
            assert!(!registers.is_empty(), "{}: no reload of ymm6..ymm15 before the branch, this test checks nothing", caller.name);
        }
        assert!(wrong.is_empty(), "{} wrong results:\n{}", wrong.len(), wrong.join("\n"));
    }
}
