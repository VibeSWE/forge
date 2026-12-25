//! Wave 31 vector lowerings run on the host CPU, every lane checked against
//! a scalar reference: byte popcount by nibble lookups, 64-bit lane
//! min/max by `pcmpgtq` and a blend, unsigned saturating add/sub fused to
//! `paddus*`/`psubus*`, and the tree reductions of 64-bit min/max and of
//! the bitwise ops and products.
//!
//! Each function is compiled for Linux, copied into an executable page and
//! called with the System V convention. The tests need an x86-64 host;
//! the AVX and AVX2 variants are skipped on a CPU without them.

#![cfg(all(target_arch = "x86_64", target_os = "linux"))]

mod common;

use forge_codegen::{CodegenContext, TargetIsa, Triple};
use forge_x86_64::X64Isa;

unsafe extern "C" {
    fn mmap(addr: *mut u8, len: usize, prot: i32, flags: i32, fd: i32, off: i64) -> *mut u8;
    fn mprotect(addr: *mut u8, len: usize, prot: i32) -> i32;
    fn munmap(addr: *mut u8, len: usize) -> i32;
}

const PROT_READ: i32 = 1;
const PROT_WRITE: i32 = 2;
const PROT_EXEC: i32 = 4;
const MAP_PRIVATE: i32 = 0x02;
const MAP_ANONYMOUS: i32 = 0x20;

/// Machine code of the one function of `ir` in an executable page.
struct Jit {
    page: *mut u8,
    len: usize,
}

impl Jit {
    fn new(ir: &str, verify: bool) -> Jit {
        let m = forge_ir::parse::parse_module(ir).unwrap_or_else(|e| panic!("IR parse failed: {e}\n{ir}"));
        if verify {
            forge_ir::verify::verify_module(&m).unwrap_or_else(|e| panic!("IR verify failed: {e}\n{ir}"));
        }
        let (_, f) = m.defined_funcs().next().expect("no defined function in IR");
        let isa = X64Isa::new(Triple::parse("x86_64-unknown-linux-gnu").unwrap());
        let mut ctx = CodegenContext::default();
        let cf = isa.compile_function(&m.decls, f, &mut ctx).unwrap_or_else(|e| panic!("{e:?}\n{ir}"));
        assert!(cf.relocs.is_empty(), "the function must be self-contained: {:?}\n{ir}", cf.relocs);
        let code = common::image(&cf);
        let len = code.len().next_multiple_of(4096);
        // SAFETY: a fresh private anonymous mapping, written before it is
        // made executable and never written after.
        unsafe {
            let page = mmap(std::ptr::null_mut(), len, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
            assert!(!page.is_null() && page as isize != -1, "mmap failed");
            std::ptr::copy_nonoverlapping(code.as_ptr(), page, code.len());
            assert_eq!(mprotect(page, len, PROT_READ | PROT_EXEC), 0, "mprotect failed");
            Jit { page, len }
        }
    }

    /// Calls `fn(a, b, out)` (the binary/unary vector shape).
    fn call3(&self, a: &[u8], b: &[u8], out: &mut [u8]) {
        // SAFETY: the page holds a function of this signature that reads
        // one vector at `a` and at `b` and writes one at `out`.
        unsafe {
            let f: extern "sysv64" fn(*const u8, *const u8, *mut u8) = std::mem::transmute(self.page);
            f(a.as_ptr(), b.as_ptr(), out.as_mut_ptr());
        }
    }

    /// Calls `fn(a) -> u64` (the reduction shape).
    fn call1(&self, a: &[u8]) -> u64 {
        // SAFETY: the page holds a function of this signature that reads
        // one vector at `a`.
        unsafe {
            let f: extern "sysv64" fn(*const u8) -> u64 = std::mem::transmute(self.page);
            f(a.as_ptr())
        }
    }
}

impl Drop for Jit {
    fn drop(&mut self) {
        // SAFETY: the mapping `new` made.
        unsafe {
            munmap(self.page, self.len);
        }
    }
}

/// A function computing `r` from vectors `a` (at the first pointer) and
/// `b` (at the second) of type `vt`, stored at the third.
fn binary_fn(vt: &str, features: &str, body: &str) -> Jit {
    Jit::new(
        &format!(
            "func @t(i64, i64, i64) export{features} {{\nblock0(p: i64, q: i64, o: i64):\n  a = load.{vt} p\n  b = load.{vt} q\n{body}\n  store r, o\n  return\n}}\n"
        ),
        true,
    )
}

/// The feature sets the host runs: baseline SSE4.2, AVX (VEX 128) and AVX2.
fn variants(wide: bool) -> Vec<&'static str> {
    let mut v = Vec::new();
    if !wide {
        v.push("");
        if std::is_x86_feature_detected!("avx") {
            v.push(" target_features \"avx\"");
        }
    }
    if std::is_x86_feature_detected!("avx2") {
        v.push(" target_features \"avx2\"");
    }
    v
}

/// A deterministic xorshift64* stream.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_f491_4f6c_dd1d)
    }
}

const EDGES64: [u64; 12] = [
    0,
    1,
    2,
    u64::MAX,
    u64::MAX - 1,
    i64::MIN as u64,
    i64::MAX as u64,
    (i64::MIN as u64) + 1,
    0xffff_ffff,
    0x1_0000_0000,
    0x8000_0000,
    0x7fff_ffff_8000_0000,
];

fn lanes_u64(bytes: &[u8]) -> Vec<u64> {
    bytes.as_chunks::<8>().0.iter().map(|c| u64::from_le_bytes(*c)).collect()
}

fn bytes_u64(lanes: &[u64]) -> Vec<u8> {
    lanes.iter().flat_map(|l| l.to_le_bytes()).collect()
}

#[test]
fn byte_popcount_matches_count_ones_for_all_256_bytes() {
    let all: Vec<u8> = (0..=255u8).collect();
    for feat in variants(false) {
        let jit = binary_fn("v128", feat, "  r = vpopcnt.i8x16 a");
        for chunk in all.as_chunks::<16>().0 {
            let mut out = [0u8; 16];
            jit.call3(chunk, &[0; 16], &mut out);
            for (x, r) in chunk.iter().zip(out) {
                assert_eq!(r, x.count_ones() as u8, "popcnt({x:#04x}){feat}");
            }
        }
    }
}

#[test]
fn i64_lane_minmax_matches_scalar() {
    let mut rng = Rng(0x9e37_79b9_7f4a_7c15);
    let mut pairs: Vec<(u64, u64)> = EDGES64.iter().flat_map(|&a| EDGES64.iter().map(move |&b| (a, b))).collect();
    pairs.extend((0..4000).map(|_| (rng.next(), rng.next())));
    // Values sharing high halves, where only the low dword decides.
    pairs.extend((0..1000).map(|_| {
        let h = rng.next() & 0xffff_ffff_0000_0000;
        (h | (rng.next() & 0xffff_ffff), h | (rng.next() & 0xffff_ffff))
    }));
    type Ref = fn(u64, u64) -> u64;
    let ops: [(&str, Ref); 4] = [
        ("smin", |a, b| (a as i64).min(b as i64) as u64),
        ("smax", |a, b| (a as i64).max(b as i64) as u64),
        ("umin", |a, b| a.min(b)),
        ("umax", |a, b| a.max(b)),
    ];
    for (op, reference) in ops {
        for (shape, vt, lanes) in [("i64x2", "v128", 2), ("i64x4", "v256", 4)] {
            for feat in variants(lanes == 4) {
                let jit = binary_fn(vt, feat, &format!("  r = v{op}.{shape} a, b"));
                for group in pairs.chunks(lanes) {
                    if group.len() < lanes {
                        continue;
                    }
                    let a: Vec<u64> = group.iter().map(|p| p.0).collect();
                    let b: Vec<u64> = group.iter().map(|p| p.1).collect();
                    let mut out = vec![0u8; lanes * 8];
                    jit.call3(&bytes_u64(&a), &bytes_u64(&b), &mut out);
                    for ((&x, &y), r) in a.iter().zip(&b).zip(lanes_u64(&out)) {
                        assert_eq!(r, reference(x, y), "{op}.{shape}{feat}({x:#x}, {y:#x})");
                    }
                }
            }
        }
    }
}

#[test]
fn unsigned_saturating_add_and_sub_match_scalar() {
    let add = |s: &str| format!("  n = vbnot.{s} a\n  m = vumin.{s} b, n\n  r = viadd.{s} a, m");
    let sub = |s: &str| format!("  m = vumax.{s} a, b\n  r = visub.{s} m, b");
    // Every pair of bytes.
    for (shape, vt, wide) in [("i8x16", "v128", false), ("i8x32", "v256", true)] {
        let n = if wide { 32 } else { 16 };
        for feat in variants(wide) {
            let jadd = binary_fn(vt, feat, &add(shape));
            let jsub = binary_fn(vt, feat, &sub(shape));
            for x in 0..=255u8 {
                let a = vec![x; n];
                for start in (0..256).step_by(n) {
                    let b: Vec<u8> = (start..start + n).map(|v| (v & 0xff) as u8).collect();
                    let mut out = vec![0u8; n];
                    jadd.call3(&a, &b, &mut out);
                    for (y, r) in b.iter().zip(&out) {
                        assert_eq!(*r, x.saturating_add(*y), "uadd_sat.{shape}{feat}({x}, {y})");
                    }
                    jsub.call3(&a, &b, &mut out);
                    for (y, r) in b.iter().zip(&out) {
                        assert_eq!(*r, x.saturating_sub(*y), "usub_sat.{shape}{feat}({x}, {y})");
                    }
                }
            }
        }
    }
    // Words: edges and random pairs.
    let mut rng = Rng(0x0123_4567_89ab_cdef);
    let edges16 = [0u16, 1, 2, 0x7fff, 0x8000, 0xfffe, 0xffff, 0x00ff, 0xff00];
    let mut pairs: Vec<(u16, u16)> = edges16.iter().flat_map(|&a| edges16.iter().map(move |&b| (a, b))).collect();
    pairs.extend((0..8000).map(|_| (rng.next() as u16, rng.next() as u16)));
    for (shape, vt, lanes) in [("i16x8", "v128", 8), ("i16x16", "v256", 16)] {
        for feat in variants(lanes == 16) {
            let jadd = binary_fn(vt, feat, &add(shape));
            let jsub = binary_fn(vt, feat, &sub(shape));
            for group in pairs.chunks_exact(lanes) {
                let a: Vec<u8> = group.iter().flat_map(|p| p.0.to_le_bytes()).collect();
                let b: Vec<u8> = group.iter().flat_map(|p| p.1.to_le_bytes()).collect();
                let mut out = vec![0u8; lanes * 2];
                jadd.call3(&a, &b, &mut out);
                for (p, r) in group.iter().zip(out.as_chunks::<2>().0) {
                    assert_eq!(u16::from_le_bytes(*r), p.0.saturating_add(p.1), "uadd_sat.{shape}{feat}{p:?}");
                }
                jsub.call3(&a, &b, &mut out);
                for (p, r) in group.iter().zip(out.as_chunks::<2>().0) {
                    assert_eq!(u16::from_le_bytes(*r), p.0.saturating_sub(p.1), "usub_sat.{shape}{feat}{p:?}");
                }
            }
        }
    }
}

#[test]
fn byte_sad_widening_sum_matches_scalar() {
    // `umax(a, b) - umin(a, b)` widened pairwise to u64 lanes: one `psadbw(a, b)`.
    let mut rng = Rng(0x5ad0_5ad0_5ad0_5ad0);
    for (vt, s8, s16, s32, s64, lanes, wide) in
        [("v128", "i8x16", "i16x8", "i32x4", "i64x2", 2usize, false), ("v256", "i8x32", "i16x16", "i32x8", "i64x4", 4, true)]
    {
        let c = |n: &str, v: &str| {
            if wide { format!("  {n}h = vconst {v}, {v}\n  {n} = vconcat {n}h, {n}h\n") } else { format!("  {n} = vconst {v}, {v}\n") }
        };
        let body = format!(
            "  mx = vumax.{s8} a, b\n  mn = vumin.{s8} b, a\n  v = visub.{s8} mx, mn\n{}{}{}{}{}{}\
             e16 = vband.{s16} v, m8\n  o16 = vushr.{s16} v, s8\n  w16 = viadd.{s16} e16, o16\n\
             e32 = vband.{s32} w16, m16\n  o32 = vushr.{s32} w16, s16\n  w32 = viadd.{s32} e32, o32\n\
             e64 = vband.{s64} w32, m32\n  o64 = vushr.{s64} w32, s32\n  r = viadd.{s64} e64, o64",
            c("m8", "0x00ff00ff00ff00ff"),
            c("s8", "0x0008000800080008"),
            c("m16", "0x0000ffff0000ffff"),
            c("s16", "0x0000001000000010"),
            c("m32", "0x00000000ffffffff"),
            c("s32", "0x0000000000000020"),
        );
        for feat in variants(wide) {
            let jit = binary_fn(vt, feat, &body);
            for round in 0..2000 {
                let n = lanes * 8;
                let (a, b): (Vec<u8>, Vec<u8>) = if round < 2 {
                    // All-255 against all-0: the 2040 bound, both ways round.
                    (vec![if round == 0 { 255 } else { 0 }; n], vec![if round == 0 { 0 } else { 255 }; n])
                } else {
                    ((0..n).map(|_| rng.next() as u8).collect(), (0..n).map(|_| rng.next() as u8).collect())
                };
                let mut out = vec![0u8; lanes * 8];
                jit.call3(&a, &b, &mut out);
                for (q, got) in lanes_u64(&out).into_iter().enumerate() {
                    let want: u64 = (0..8).map(|i| u64::from(a[q * 8 + i].abs_diff(b[q * 8 + i]))).sum();
                    assert_eq!(got, want, "sad.{s8}{feat} qword {q}: {a:?} {b:?}");
                }
            }
        }
    }
}

/// `vreduce_{op}.{shape}` of the vector at the pointer, as a `u64`.
fn reduce_fn(op: &str, shape: &str, verify: bool) -> Option<Jit> {
    let s = forge_ir::VecShape::from_name(shape).unwrap();
    let (vt, feat) = if s.bits() == 256 {
        if !std::is_x86_feature_detected!("avx2") {
            return None;
        }
        ("v256", " target_features \"avx2\"")
    } else {
        ("v128", "")
    };
    let lt = s.lane_ty();
    let widen = if lt.bits() < 64 { "  w = uext.i64 r\n  return w\n".to_string() } else { "  return r\n".to_string() };
    Some(Jit::new(&format!("func @t(i64) -> i64 export{feat} {{\nblock0(p: i64):\n  a = load.{vt} p\n  r = vreduce_{op}.{shape} a\n{widen}}}\n"), verify))
}

#[test]
fn tree_reductions_match_the_scalar_fold() {
    let mut rng = Rng(0xdead_beef_cafe_f00d);
    type Fold = fn(u64, u64, u32) -> u64;
    let mask = |v: u64, bits: u32| if bits == 64 { v } else { v & ((1u64 << bits) - 1) };
    let cases: [(&str, bool, Fold); 7] = [
        ("umax", true, |a, b, _| a.max(b)),
        ("smin", true, |a, b, bits| {
            let sx = |v: u64| ((v << (64 - bits)) as i64) >> (64 - bits);
            if sx(a) <= sx(b) { a } else { b }
        }),
        ("smax", true, |a, b, bits| {
            let sx = |v: u64| ((v << (64 - bits)) as i64) >> (64 - bits);
            if sx(a) >= sx(b) { a } else { b }
        }),
        ("band", false, |a, b, _| a & b),
        ("bor", false, |a, b, _| a | b),
        ("bxor", false, |a, b, _| a ^ b),
        ("imul", false, |a, b, _| a.wrapping_mul(b)),
    ];
    for (op, verified, fold) in cases {
        for shape in ["i8x16", "i16x8", "i32x4", "i64x2", "i32x8", "i64x4"] {
            let s = forge_ir::VecShape::from_name(shape).unwrap();
            let bits = s.lane_bits();
            if op == "imul" && bits == 64 {
                continue;
            }
            let Some(jit) = reduce_fn(op, shape, verified) else { continue };
            let bytes = (s.bits() / 8) as usize;
            for round in 0..400 {
                let mut v: Vec<u8> = (0..bytes).map(|_| rng.next() as u8).collect();
                if round % 4 == 0 {
                    // Edge lanes: all ones, sign bits, zeros.
                    for (i, b) in v.iter_mut().enumerate() {
                        *b = match (round / 4 + i) % 3 {
                            0 => 0xff,
                            1 => 0x80,
                            _ => 0,
                        };
                    }
                }
                let lanes: Vec<u64> = v
                    .chunks_exact((bits / 8) as usize)
                    .map(|c| {
                        let mut w = [0u8; 8];
                        w[..c.len()].copy_from_slice(c);
                        u64::from_le_bytes(w)
                    })
                    .collect();
                let want = mask(lanes[1..].iter().fold(lanes[0], |acc, &x| mask(fold(acc, x, bits), bits)), bits);
                let got = mask(jit.call1(&v), bits);
                assert_eq!(got, want, "vreduce_{op}.{shape} of {lanes:x?}");
            }
        }
    }
}
