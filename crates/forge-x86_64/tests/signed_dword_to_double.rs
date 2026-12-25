//! Two signed dwords converted to doubles by one `cvtdq2pd`, and a dword
//! comparison mask widened to qwords by one `pshufd`.
//!
//! The instructions are checked on every host. On x86-64 the functions also
//! run in this process, with no C compiler involved: `i32::MIN`, -1, 0 and
//! `i32::MAX`, in a register or read from memory at every offset of a cache
//! line and right before a page that cannot be read. Those tests print one
//! `EXECUTED` line per instruction set. On a CPU without AVX they print
//! `SKIPPED` for it, and fail only if `FORGE_TEST_REQUIRE_AVX=1` asks for it.

#[cfg(target_arch = "x86_64")]
mod common;

use forge_codegen::{CodegenContext, CompiledFunction, TargetIsa, Triple};
use forge_ir::IntCC;
use forge_x86_64::X64Isa;

const LINUX: &str = "x86_64-unknown-linux-gnu";

/// The target whose C convention is the one of this process, on x86-64.
const HOST: &str = if cfg!(windows) { "x86_64-pc-windows-msvc" } else { LINUX };

/// The instruction sets: a name, and the target features. The first gives
/// the legacy SSE2 encodings and the second the VEX.128 ones.
const SETS: [(&str, &str); 2] = [("sse2", ""), ("avx", "avx")];

/// R's `NA_real_`, which its `NA_integer_` (`i32::MIN`) becomes.
const NA_REAL: u64 = 0x7ff0_0000_0000_07a2;

/// How the two dwords at `p` reach the low half of `v`.
struct Source {
    name: &'static str,
    /// Defines `v`.
    load: &'static str,
    /// What follows the conversion.
    after: &'static str,
    /// The conversion reads memory itself, in place of the load.
    folds: bool,
}

const SOURCES: [Source; 7] = [
    Source { name: "register", load: "  v = load.v128 p\n", after: "", folds: false },
    Source { name: "memory", load: "  l = load.i64 p\n  v = insertlane.i64x2 z, l, 0\n", after: "", folds: true },
    Source { name: "volatile", load: "  l = load.i64 volatile p\n  v = insertlane.i64x2 z, l, 0\n", after: "", folds: false },
    Source {
        name: "write before the insert",
        load: "  l = load.i64 p\n  n = iconst.i64 7\n  store n, p\n  v = insertlane.i64x2 z, l, 0\n",
        after: "",
        folds: false,
    },
    Source {
        name: "write after the insert",
        load: "  l = load.i64 p\n  v = insertlane.i64x2 z, l, 0\n  n = iconst.i64 7\n  store n, p\n",
        after: "",
        folds: false,
    },
    Source {
        name: "shared load",
        load: "  l = load.i64 p\n  v = insertlane.i64x2 z, l, 0\n",
        after: "  store l, q+16\n",
        folds: false,
    },
    Source {
        name: "shared insert",
        load: "  l = load.i64 p\n  v = insertlane.i64x2 z, l, 0\n",
        after: "  store v, q+16\n",
        folds: false,
    },
];

/// `y`, the two low dwords of `v` sign-extended to qwords the way the
/// vectorizer writes it.
fn widen(v: &str, y: &str) -> String {
    format!(
        "  {y}w = shuffle {v}, z, [0, 1, 2, 3, 16, 16, 16, 16, 4, 5, 6, 7, 16, 16, 16, 16]\n  \
         {y}x = vbxor.i64x2 {y}w, k\n  {y} = visub.i64x2 {y}x, k\n"
    )
}

/// The dwords of `source` as doubles.
fn convert(source: &Source) -> String {
    format!("{}{}  r = vstof.f64x2 y\n  store r, q\n{}  return\n", source.load, widen("v", "y"), source.after)
}

/// The dwords at `p` compared with those at `p+16`: the mask of the two low
/// lanes as qwords, or converted to doubles.
fn mask(cc: IntCC, as_double: bool) -> String {
    let result = if as_double { "  r = vstof.f64x2 y\n  store r, q\n" } else { "  store y, q\n" };
    format!(
        "  a = load.v128 p\n  b = load.v128 p+16\n  v = vicmp.i32x4 {} a, b\n{}{result}  return\n",
        cc.name(),
        widen("v", "y")
    )
}

/// Dwords that are no mask, as qwords.
fn sign_extend() -> String {
    format!("  v = load.v128 p\n{}  store y, q\n  return\n", widen("v", "y"))
}

/// R's integers as doubles: a mask and a conversion of the same dwords.
fn na_aware() -> String {
    format!(
        "  l = load.i64 p\n  v = insertlane.i64x2 z, l, 0\n  na = vconst 0x8000000080000000, 0x8000000080000000\n  \
         e = vicmp.i32x4 eq v, na\n{}{}  c = vstof.f64x2 y\n  nr = vconst {NA_REAL}, {NA_REAL}\n  \
         r = vselect m, nr, c\n  store r, q\n  return\n",
        widen("e", "m"),
        widen("v", "y")
    )
}

/// `f`, whose `body` can use `z` (zero) and `k` (the sign bit of a dword).
fn compile_for(triple: &str, signature: &str, features: &str, params: &str, body: &str) -> CompiledFunction {
    let attrs = if features.is_empty() { String::new() } else { format!(" target_features \"{features}\"") };
    let ir = format!(
        "func @f{signature} export{attrs} {{\nblock0({params}):\n  z = vconst 0, 0\n  k = vconst 0x80000000, 0x80000000\n{body}}}\n"
    );
    let m = forge_ir::parse::parse_module(&ir).unwrap_or_else(|e| panic!("IR parse failed: {e}\n{ir}"));
    forge_ir::verify::verify_module(&m).unwrap_or_else(|e| panic!("IR verify failed: {e}\n{ir}"));
    let (_, f) = m.defined_funcs().next().unwrap();
    let isa = X64Isa::new(Triple::parse(triple).unwrap());
    let f = isa.compile_function(&m.decls, f, &mut CodegenContext::default()).unwrap_or_else(|e| panic!("{e:?}\n{ir}"));
    assert!(f.relocs.is_empty(), "the code must run on its own");
    f
}

/// `f(p, q)`, which reads at `p` and writes at `q`.
fn compile(features: &str, body: &str) -> CompiledFunction {
    compile_for(HOST, "(i64, i64)", features, "p: i64, q: i64", body)
}

/// What follows the opcode, if `code` starts with the 128-bit instruction
/// `prefix 0F op`. Its VEX form is one with no second source.
fn operands(code: &[u8], vex: bool, prefix: u8, op: u8) -> Option<&[u8]> {
    // W = 0, vvvv = 1111, L = 0, and pp for the prefix.
    let vex_byte = if prefix == 0x66 { 0x79 } else { 0x7a };
    match *code {
        [0xc5, b, o, ref rest @ ..] if vex && b & 0x7f == vex_byte && o == op => Some(rest),
        [0xc4, m, b, o, ref rest @ ..] if vex && m & 0x1f == 1 && b == vex_byte && o == op => Some(rest),
        [p, 0x0f, o, ref rest @ ..] if !vex && p == prefix && o == op => Some(rest),
        [p, 0x40..=0x4f, 0x0f, o, ref rest @ ..] if !vex && p == prefix && o == op => Some(rest),
        _ => None,
    }
}

/// How many `cvtdq2pd` read a register, and how many read memory.
fn cvtdq2pd(code: &[u8], vex: bool) -> (usize, usize) {
    let modrm: Vec<u8> = (0..code.len()).filter_map(|i| operands(&code[i..], vex, 0xf3, 0xe6)?.first().copied()).collect();
    let register = modrm.iter().filter(|&&m| m >= 0xc0).count();
    (register, modrm.len() - register)
}

/// How many `pshufd xmm, xmm, 0x50`, which doubles the two low dwords.
fn pshufd_0x50(code: &[u8], vex: bool) -> usize {
    (0..code.len()).filter(|&i| matches!(operands(&code[i..], vex, 0x66, 0x70), Some([0xc0..=0xff, 0x50, ..]))).count()
}

#[test]
fn the_conversion_is_the_whole_function() {
    // System V: `v` in xmm0 or `p` in rdi, the result in xmm0.
    let memory = "  l = load.i64 p\n  v = insertlane.i64x2 z, l, 0\n";
    for (features, params, load, code) in [
        ("", "v: v128", "", [0xf3u8, 0x0f, 0xe6, 0xc0, 0xc3]), // cvtdq2pd xmm0, xmm0; ret
        ("", "p: i64", memory, [0xf3, 0x0f, 0xe6, 0x07, 0xc3]), // cvtdq2pd xmm0, [rdi]; ret
        ("avx", "v: v128", "", [0xc5, 0xfa, 0xe6, 0xc0, 0xc3]), // vcvtdq2pd xmm0, xmm0; ret
        ("avx", "p: i64", memory, [0xc5, 0xfa, 0xe6, 0x07, 0xc3]), // vcvtdq2pd xmm0, [rdi]; ret
    ] {
        let signature = format!("({}) -> v128", &params[3..]);
        let body = format!("{load}{}  r = vstof.f64x2 y\n  return r\n", widen("v", "y"));
        let f = compile_for(LINUX, &signature, features, params, &body);
        assert_eq!(f.code, code, "{features:?}, {params}: {:02x?}", f.code);
    }
}

#[test]
fn only_a_load_that_can_move_folds_into_the_conversion() {
    for (set, features) in SETS {
        for source in &SOURCES {
            let code = compile(features, &convert(source)).code;
            let want = if source.folds { (0, 1) } else { (1, 0) };
            assert_eq!(cvtdq2pd(&code, set == "avx"), want, "{set}, {}, (register, memory): {code:02x?}", source.name);
        }
    }
}

#[test]
fn a_comparison_mask_widens_with_one_shuffle() {
    for (set, features) in SETS {
        let count = |body: &str| {
            let code = compile(features, body).code;
            (pshufd_0x50(&code, set == "avx"), cvtdq2pd(&code, set == "avx"))
        };
        for &cc in IntCC::ALL {
            assert_eq!(count(&mask(cc, false)), (1, (0, 0)), "{set}, {}", cc.name());
            assert_eq!(count(&mask(cc, true)), (0, (1, 0)), "{set}, {} as doubles", cc.name());
        }
        assert_eq!(count(&sign_extend()), (0, (0, 0)), "{set}, no mask");
        // The comparison reads the dwords too: they are in a register.
        assert_eq!(count(&na_aware()), (1, (1, 0)), "{set}, NA");
    }
}

#[test]
#[cfg_attr(not(target_arch = "x86_64"), ignore = "runs x86-64 code")]
fn conversions_give_the_right_doubles() {
    #[cfg(target_arch = "x86_64")]
    native::conversions();
    #[cfg(not(target_arch = "x86_64"))]
    panic!("this test runs x86-64 code");
}

#[test]
#[cfg_attr(not(target_arch = "x86_64"), ignore = "runs x86-64 code")]
fn masks_give_the_right_qwords() {
    #[cfg(target_arch = "x86_64")]
    native::masks();
    #[cfg(not(target_arch = "x86_64"))]
    panic!("this test runs x86-64 code");
}

#[cfg(target_arch = "x86_64")]
mod native {
    use std::io::Write as _;

    use super::*;

    type Kernel = unsafe extern "C" fn(*mut u8, *mut u64);

    const VALUES: [i32; 4] = [i32::MIN, -1, 0, i32::MAX];

    /// In the output words, for those the function must leave alone.
    const CANARY: u64 = 0x5ca1_ab1e_5ca1_ab1e;

    /// Bytes of input that can be read, before as many that cannot: a
    /// multiple of the page size.
    const READABLE: usize = 0x4000;

    /// Past the test harness, which hides what a passing test prints.
    fn report(line: &str) {
        let mut stderr = std::io::stderr().lock();
        writeln!(stderr, "signed_dword_to_double: {line}").unwrap();
    }

    /// Whether this CPU has the instructions of `set`.
    fn available(test: &str, set: &str) -> bool {
        if set != "avx" || std::arch::is_x86_feature_detected!("avx") {
            return true;
        }
        report(&format!("SKIPPED {test}, {set}: no AVX on this CPU"));
        let required = std::env::var("FORGE_TEST_REQUIRE_AVX").is_ok_and(|v| !v.is_empty() && v != "0");
        assert!(!required, "FORGE_TEST_REQUIRE_AVX is set and this CPU has no AVX");
        false
    }

    /// `code`, ready to be called. It stays until the process ends.
    fn kernel(code: &CompiledFunction) -> Kernel {
        let image = common::image(code);
        let at = pages::new(image.len());
        // SAFETY: `at` is new memory of that length, written before it
        // becomes read and execute only. Every `compile` gives a function of
        // this type.
        unsafe {
            at.copy_from_nonoverlapping(image.as_ptr(), image.len());
            pages::protect(at, image.len(), pages::READ_EXECUTE);
            std::mem::transmute::<*mut u8, Kernel>(at)
        }
    }

    /// `READABLE` bytes, which start and end with a page. Reading past them
    /// ends the process.
    fn input_pages() -> &'static mut [u8] {
        let at = pages::new(2 * READABLE);
        // SAFETY: the second half is not used from here on, and the first
        // half, zeroed and writable, is used through this slice only.
        unsafe {
            pages::protect(at.add(READABLE), READABLE, pages::NO_ACCESS);
            std::slice::from_raw_parts_mut(at, READABLE)
        }
    }

    /// What `f` writes for `input`.
    fn call(f: Kernel, input: &mut [u8]) -> [u64; 4] {
        let mut output = [CANARY; 4];
        // SAFETY: `f` stays within both and `available` said it can run.
        unsafe { f(input.as_mut_ptr(), output.as_mut_ptr()) };
        output
    }

    fn word(bytes: &[u8]) -> u64 {
        u64::from_le_bytes(*bytes.first_chunk().unwrap())
    }

    /// Calls `code` with every pair of `VALUES` as the low dwords of its
    /// `size` bytes of input, everywhere in a cache line and at the end of
    /// the readable pages. `want` gives the output and the first word of the
    /// input after the call, from the pair and that word before it.
    fn sweep(
        name: &str,
        code: &CompiledFunction,
        size: usize,
        want: impl Fn([i32; 2], u64) -> ([u64; 4], u64),
        wrong: &mut Vec<String>,
    ) -> usize {
        let (f, memory) = (kernel(code), input_pages());
        let mut calls = 0;
        for x in VALUES {
            for y in VALUES {
                let mut input = [0x5a; 16];
                input[..4].copy_from_slice(&x.to_le_bytes());
                input[4..8].copy_from_slice(&y.to_le_bytes());
                let want = want([x, y], word(&input));
                for at in (0..64).chain([READABLE - size]) {
                    memory[at..at + size].copy_from_slice(&input[..size]);
                    let output = call(f, &mut memory[at..]);
                    let got = (output, word(&memory[at..]));
                    calls += 1;
                    if got != want {
                        wrong.push(format!("{name}, {x} and {y} at {at}: got {got:x?}, want {want:x?}"));
                    }
                }
            }
        }
        calls
    }

    fn check(wrong: &[String]) {
        assert!(wrong.is_empty(), "{} wrong results, the first ones:\n{}", wrong.len(), wrong[..wrong.len().min(8)].join("\n"));
    }

    pub fn conversions() {
        let mut wrong = Vec::new();
        for (set, features) in SETS {
            if !available("conversions", set) {
                continue;
            }
            let (mut calls, mut folded) = (0, 0);
            for source in &SOURCES {
                let code = compile(features, &convert(source));
                folded += cvtdq2pd(&code.code, set == "avx").1;
                let size = if source.name == "register" { 16 } else { 8 };
                let want = |[x, y]: [i32; 2], word: u64| {
                    let (third, fourth, left) = match source.name {
                        "write before the insert" | "write after the insert" => (CANARY, CANARY, 7),
                        "shared load" => (word, CANARY, word),
                        "shared insert" => (word, 0, word),
                        _ => (CANARY, CANARY, word),
                    };
                    ([f64::from(x).to_bits(), f64::from(y).to_bits(), third, fourth], left)
                };
                calls += sweep(&format!("{set}, {}", source.name), &code, size, want, &mut wrong);
            }
            let real = |x: i32| if x == i32::MIN { NA_REAL } else { f64::from(x).to_bits() };
            let want = |[x, y]: [i32; 2], word: u64| ([real(x), real(y), CANARY, CANARY], word);
            calls += sweep(&format!("{set}, NA"), &compile(features, &na_aware()), 8, want, &mut wrong);
            report(&format!("EXECUTED conversions, {set}: {calls} calls, {folded} of 8 functions convert from memory"));
        }
        check(&wrong);
    }

    fn holds(cc: IntCC, a: i32, b: i32) -> bool {
        let (ua, ub) = (a as u32, b as u32);
        match cc {
            IntCC::Eq => a == b,
            IntCC::Ne => a != b,
            IntCC::Slt => a < b,
            IntCC::Sle => a <= b,
            IntCC::Sgt => a > b,
            IntCC::Sge => a >= b,
            IntCC::Ult => ua < ub,
            IntCC::Ule => ua <= ub,
            IntCC::Ugt => ua > ub,
            IntCC::Uge => ua >= ub,
        }
    }

    pub fn masks() {
        let mut wrong = Vec::new();
        for (set, features) in SETS {
            if !available("masks", set) {
                continue;
            }
            let want = |[x, y]: [i32; 2], word: u64| ([i64::from(x) as u64, i64::from(y) as u64, CANARY, CANARY], word);
            let mut calls = sweep(&format!("{set}, no mask"), &compile(features, &sign_extend()), 16, want, &mut wrong);
            let (memory, mut shuffles) = (input_pages(), 0);
            for &cc in IntCC::ALL {
                for as_double in [false, true] {
                    let code = compile(features, &mask(cc, as_double));
                    shuffles += pshufd_0x50(&code.code, set == "avx");
                    let f = kernel(&code);
                    for n in 0..256usize {
                        // Every pair of pairs in the low lanes, and other
                        // pairs in the high ones, which no result reads.
                        let v = |digit: usize| VALUES[(n >> (2 * digit)) & 3];
                        let (a, b) = ([v(0), v(1), v(0), v(1)], [v(2), v(3), v(3), v(2)]);
                        let at = n % 64;
                        for (lane, value) in a.iter().chain(&b).enumerate() {
                            memory[at + 4 * lane..][..4].copy_from_slice(&value.to_le_bytes());
                        }
                        let got = call(f, &mut memory[at..]);
                        let lane = |i: usize| match (holds(cc, a[i], b[i]), as_double) {
                            (false, _) => 0,
                            (true, false) => u64::MAX,
                            (true, true) => (-1.0f64).to_bits(),
                        };
                        let want = [lane(0), lane(1), CANARY, CANARY];
                        calls += 1;
                        if got != want {
                            wrong.push(format!(
                                "{set}, {}, as doubles: {as_double}, {a:?} and {b:?} at {at}: got {got:x?}, want {want:x?}",
                                cc.name()
                            ));
                        }
                    }
                }
            }
            report(&format!("EXECUTED masks, {set}: {calls} calls, {shuffles} of 10 masks widen with pshufd"));
        }
        check(&wrong);
    }

    #[cfg(unix)]
    mod pages {
        use std::ffi::c_void;

        pub const NO_ACCESS: i32 = 0;
        /// PROT_READ | PROT_EXEC
        pub const READ_EXECUTE: i32 = 5;

        unsafe extern "C" {
            fn mmap(addr: *mut c_void, len: usize, prot: i32, flags: i32, fd: i32, off: i64) -> *mut c_void;
            fn mprotect(addr: *mut c_void, len: usize, prot: i32) -> i32;
        }

        /// `len` zeroed bytes from the start of a page, never freed.
        pub fn new(len: usize) -> *mut u8 {
            let map_anon = if cfg!(target_os = "linux") { 0x20 } else { 0x1000 };
            // SAFETY: a new private mapping, which no other memory overlaps.
            // PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON.
            let at = unsafe { mmap(std::ptr::null_mut(), len, 3, 2 | map_anon, -1, 0) };
            assert!(at.addr() != usize::MAX, "mmap: {}", std::io::Error::last_os_error());
            at.cast()
        }

        /// # Safety
        /// The pages come from `new`, and nothing uses them in a way that
        /// `access` forbids.
        pub unsafe fn protect(at: *mut u8, len: usize, access: i32) {
            // SAFETY: as above.
            let failed = unsafe { mprotect(at.cast(), len, access) };
            assert_eq!(failed, 0, "mprotect: {}", std::io::Error::last_os_error());
        }
    }

    #[cfg(windows)]
    mod pages {
        use std::ffi::c_void;

        /// PAGE_NOACCESS
        pub const NO_ACCESS: u32 = 0x01;
        /// PAGE_EXECUTE_READ
        pub const READ_EXECUTE: u32 = 0x20;

        #[link(name = "kernel32")]
        unsafe extern "system" {
            fn VirtualAlloc(addr: *mut c_void, len: usize, kind: u32, access: u32) -> *mut c_void;
            fn VirtualProtect(addr: *mut c_void, len: usize, access: u32, old: *mut u32) -> i32;
        }

        /// `len` zeroed bytes from the start of a page, never freed.
        pub fn new(len: usize) -> *mut u8 {
            // SAFETY: a new allocation, which no other memory overlaps.
            // MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE.
            let at = unsafe { VirtualAlloc(std::ptr::null_mut(), len, 0x3000, 0x04) };
            assert!(!at.is_null(), "VirtualAlloc: {}", std::io::Error::last_os_error());
            at.cast()
        }

        /// # Safety
        /// The pages come from `new`, and nothing uses them in a way that
        /// `access` forbids.
        pub unsafe fn protect(at: *mut u8, len: usize, access: u32) {
            let mut old = 0;
            // SAFETY: as above.
            let done = unsafe { VirtualProtect(at.cast(), len, access, &mut old) };
            assert!(done != 0, "VirtualProtect: {}", std::io::Error::last_os_error());
        }
    }
}
