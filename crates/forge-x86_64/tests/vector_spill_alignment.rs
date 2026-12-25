//! Where the spilled 256-bit vectors of a realigned frame go.
//!
//! A stack slot aligned to 32 bytes or more makes the prologue align `rsp`
//! itself (`and rsp, -align`). The spill slots of the vectors then sit on
//! their own size too: 16 bytes would leave all of them across two 32-byte
//! blocks, and half of them across two cache lines, whenever the number of
//! scalar spills below them is unlucky. Frames that are not realigned get
//! no such padding, which would align nothing.
//!
//! The shape of the code is checked on every host. On x86-64 Unix the functions
//! also run in this process, with no C compiler involved. That test prints
//! `EXECUTED` once per calling convention. On a CPU without AVX2 it prints
//! `SKIPPED` instead, and fails only if `FORGE_TEST_REQUIRE_AVX2=1` asks for it.

#[cfg(all(target_arch = "x86_64", unix))]
mod common;

use std::fmt::Write as _;

use forge_codegen::{CompiledFunction, Triple, UnwindInfo};

const LINUX: &str = "x86_64-unknown-linux-gnu";
const DARWIN: &str = "x86_64-apple-darwin";
const WINDOWS: &str = "x86_64-pc-windows-msvc";

/// Scalar and vector values live across the call.
const SCALARS: std::ops::RangeInclusive<usize> = 0..=16;
const VECTORS: [usize; 4] = [1, 3, 17, 24];

/// Byte offset of the vectors in the source buffer.
const VECTOR_BASE: usize = 256;

/// `f(src, dst, g)`: reads `scalars` words and `vectors` vectors, stores the
/// first vector in a stack slot of alignment `align`, calls `g()`, and writes
/// the sum of the words, the sum of the vectors and the slot to `dst`.
fn compile(triple: &str, conv: &str, align: u32, scalars: usize, vectors: usize, fast: bool) -> CompiledFunction {
    let mut ir = format!(
        "func @mix(i64, i64, i64){conv} export target_features \"avx2\" {{
  ss0 = slot 32 align {align}
  sig0 = ()
block0(src: i64, dst: i64, g: i64):
  p = stack_addr ss0
  a0 = iconst.i64 0
"
    );
    for i in 0..scalars {
        writeln!(ir, "  s{i} = load.i64 src+{}", 8 * i).unwrap();
    }
    for i in 0..vectors {
        writeln!(ir, "  v{i} = load.v256 src+{}", VECTOR_BASE + 32 * i).unwrap();
    }
    writeln!(ir, "  store v0, p\n  call_indirect sig0, g()").unwrap();
    for i in 0..scalars {
        writeln!(ir, "  a{} = iadd a{i}, s{i}", i + 1).unwrap();
    }
    writeln!(ir, "  store a{scalars}, dst\n  b0 = viadd.i64x4 v0, v0").unwrap();
    for i in 1..vectors {
        writeln!(ir, "  b{i} = viadd.i64x4 b{}, v{i}", i - 1).unwrap();
    }
    writeln!(ir, "  store b{}, dst+32\n  w = load.v256 p\n  store w, dst+64\n  return\n}}", vectors - 1).unwrap();

    let module = forge_ir::parse::parse_module(&ir).unwrap_or_else(|e| panic!("{e}\n{ir}"));
    forge_ir::verify::verify_module(&module).unwrap_or_else(|e| panic!("{e}\n{ir}"));
    let (_, body) = module.defined_funcs().next().unwrap();
    let isa = forge_x86_64::isa(Triple::parse(triple).unwrap());
    let mut ctx = forge_codegen::CodegenContext::default();
    ctx.fast = fast;
    isa.compile_function(&module.decls, body, &mut ctx).unwrap_or_else(|e| panic!("{e:?}\n{ir}"))
}

/// The displacements of the `vmovups` between a `ymm` register and
/// `[rsp + disp]`, loads and stores.
fn stack_moves(code: &[u8]) -> Vec<i32> {
    // VEX.256.0F 10 or 11 /r, with rsp alone as the base (a SIB byte of 0x24).
    let at = |code: &[u8]| match *code {
        [0xc5, 0xfc | 0x7c, 0x10 | 0x11, modrm, 0x24, ref rest @ ..] if modrm & 7 == 4 => match modrm >> 6 {
            0 => Some(0),
            1 => rest.first().map(|&d| i32::from(d as i8)),
            2 => rest.first_chunk::<4>().map(|&d| i32::from_le_bytes(d)),
            _ => None,
        },
        _ => None,
    };
    (0..code.len()).filter_map(|i| at(&code[i..])).collect()
}

/// `and rsp, -align`, which only the prologue of a realigned frame has.
fn realigns(code: &[u8], align: u32) -> bool {
    code.windows(4).any(|w| w == [0x48, 0x83, 0xe4, (align as i32).wrapping_neg() as u8])
}

#[test]
fn vector_spills_of_a_realigned_frame_are_aligned() {
    let mut wrong = Vec::new();
    for (triple, conv) in [(LINUX, ""), (LINUX, " win64cc"), (DARWIN, "")] {
        for align in [32, 64] {
            for fast in [false, true] {
                for vectors in VECTORS {
                    for scalars in SCALARS {
                        let f = compile(triple, conv, align, scalars, vectors, fast);
                        let name = format!("{triple}{conv}, align {align}, fast {fast}, {scalars} scalars, {vectors} vectors");
                        assert!(realigns(&f.code, align), "{name}: rsp is not aligned: {:02x?}", f.code);
                        let moves = stack_moves(&f.code);
                        // Every vector but at most the first one is spilled.
                        assert!(moves.len() >= vectors, "{name}: {moves:?}");
                        let off = moves.iter().filter(|&d| d % 32 != 0).count();
                        if off != 0 {
                            wrong.push(format!("{name}: {off} of {}", moves.len()));
                        }
                    }
                }
            }
        }
    }
    assert!(wrong.is_empty(), "misaligned 256-bit stack moves in {} functions:\n{}", wrong.len(), wrong.join("\n"));
}

/// The stack pointer of a Win64 frame is only 16-byte aligned, whatever the
/// slots ask for: its prologue must stay one the unwind codes describe.
#[test]
fn win64_frames_are_not_realigned() {
    for align in [16, 32, 64] {
        for vectors in VECTORS {
            for scalars in SCALARS {
                let f = compile(WINDOWS, "", align, scalars, vectors, false);
                assert!(!realigns(&f.code, 32) && !realigns(&f.code, 64), "{:02x?}", f.code);
                assert!(matches!(f.unwind, UnwindInfo::WindowsX64 { ref record, .. } if !record.is_empty()));
            }
        }
    }
}

/// Without an over-aligned slot nothing says where `rsp` is modulo 32.
#[test]
fn frames_with_16_byte_slots_are_not_realigned() {
    for triple in [LINUX, DARWIN] {
        for vectors in VECTORS {
            for scalars in SCALARS {
                let f = compile(triple, "", 16, scalars, vectors, false);
                assert!(!realigns(&f.code, 32) && !realigns(&f.code, 64), "{:02x?}", f.code);
            }
        }
    }
}

#[test]
#[cfg_attr(not(target_arch = "x86_64"), ignore = "runs x86-64 code")]
fn spilled_values_survive_the_call() {
    #[cfg(target_arch = "x86_64")]
    native::run();
    #[cfg(not(target_arch = "x86_64"))]
    panic!("this test runs x86-64 code");
}

#[cfg(target_arch = "x86_64")]
mod native {
    #[cfg(unix)]
    use std::ffi::c_void;
    use std::io::Write as _;

    #[cfg(unix)]
    use super::*;

    #[cfg(unix)]
    const WORDS: usize = 32 + 4 * 24;

    #[cfg(unix)]
    #[repr(C, align(64))]
    struct Buffer<const N: usize>([u64; N]);

    /// Overwrites the registers a System V callee may.
    #[cfg(unix)]
    #[target_feature(enable = "avx")]
    unsafe extern "sysv64" fn clobber_sysv() {
        // SAFETY: only the registers it declares change.
        unsafe {
            std::arch::asm!(
                "vzeroall",
                "mov rax, -1", "mov rcx, -1", "mov rdx, -1", "mov rsi, -1", "mov rdi, -1",
                "mov r8, -1", "mov r9, -1", "mov r10, -1", "mov r11, -1",
                clobber_abi("sysv64")
            );
        }
    }

    /// Past the test harness, which hides what a passing test prints.
    fn report(line: &str) {
        let mut stderr = std::io::stderr().lock();
        writeln!(stderr, "vector_spill_alignment: {line}").unwrap();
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

    #[cfg(not(unix))]
    pub fn run() {
        report("SKIPPED, the realigned frames are those of ELF and Mach-O");
    }

    #[cfg(unix)]
    pub fn run() {
        if !std::arch::is_x86_feature_detected!("avx2") {
            report("SKIPPED, no AVX2 on this CPU: no 256-bit code ran");
            let required = std::env::var("FORGE_TEST_REQUIRE_AVX2").is_ok_and(|v| !v.is_empty() && v != "0");
            assert!(!required, "FORGE_TEST_REQUIRE_AVX2 is set and this CPU has no AVX2");
            return;
        }
        let source = Buffer::<WORDS>(std::array::from_fn(|i| (i as u64 + 1).wrapping_mul(0x9e37_79b9_7f4a_7c15)));
        for conv in ["", " win64cc"] {
            let mut calls = 0;
            for align in [16, 32, 64] {
                for fast in [false, true] {
                    for vectors in VECTORS {
                        for scalars in SCALARS {
                            let f = compile(LINUX, conv, align, scalars, vectors, fast);
                            assert!(f.relocs.is_empty(), "the code must run on its own");
                            let at = executable(&common::image(&f));
                            let mut got = Buffer([!0u64; 16]);
                            let (src, dst) = (source.0.as_ptr(), got.0.as_mut_ptr());
                            // SAFETY: `at` is the code of a function of this
                            // type, which reads `src` and writes 96 bytes of
                            // `dst`, and AVX2 is there.
                            unsafe {
                                if conv.is_empty() {
                                    let f: unsafe extern "sysv64" fn(*const u64, *mut u64, *const c_void) = std::mem::transmute(at);
                                    f(src, dst, clobber_sysv as *const c_void);
                                } else {
                                    let f: unsafe extern "win64" fn(*const u64, *mut u64, *const c_void) = std::mem::transmute(at);
                                    f(src, dst, clobber_sysv as *const c_void);
                                }
                            }
                            calls += 1;
                            let mut want = [!0u64; 16];
                            let vector = |i: usize, lane: usize| source.0[VECTOR_BASE / 8 + 4 * i + lane];
                            want[0] = source.0[..scalars].iter().fold(0, |a, &s| a.wrapping_add(s));
                            for lane in 0..4 {
                                want[4 + lane] = (0..vectors).fold(vector(0, lane), |a, i| a.wrapping_add(vector(i, lane)));
                                want[8 + lane] = vector(0, lane);
                            }
                            assert_eq!(got.0, want, "{conv:?}, align {align}, fast {fast}, {scalars} scalars, {vectors} vectors");
                        }
                    }
                }
            }
            report(&format!("EXECUTED {}: {calls} calls", if conv.is_empty() { "sysv" } else { "win64cc" }));
        }
    }
}
