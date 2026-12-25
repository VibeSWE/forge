//! Wave 32 instructions run on the host CPU, every lane checked against a
//! scalar model of the instruction:
//!
//! * AVX2 `vpmaskmovd`/`vpmaskmovq` loads and stores, including masked-off
//!   lanes on an inaccessible page and a null pointer with an all-zero
//!   mask (neither may fault), and masked-off lanes never written;
//! * AVX-VNNI `{vex} vpdpbusd{,s}`/`vpdpwssd{,s}`, with the
//!   `(-32768) * (-32768) * 2 = 2^31` saturation corner;
//! * GFNI `gf2p8mulb` (FIPS-197 products, all 65,536 byte pairs) and
//!   `gf2p8affineqb`/`gf2p8affineinvqb` (random matrices, the AES S-box),
//!   in their legacy SSE, `VEX.128` and `VEX.256` forms;
//! * AVX2 gathers of every element/index size and width, including the
//!   index and mask being one value (which would `#UD` if the allocator
//!   gave the instruction's index and mask one register), masked-off lanes
//!   pointing at a null or inaccessible address, and the caller's mask
//!   kept intact after the gather.
//!
//! Each function is compiled for Linux, copied into an executable page and
//! called with the System V convention. A test whose CPU feature the host
//! lacks is skipped (reported on stderr).

#![cfg(all(target_arch = "x86_64", target_os = "linux"))]

mod common;

use forge_codegen::{CodegenContext, TargetIsa, Triple};
use forge_x86_64::X64Isa;

unsafe extern "C" {
    fn mmap(addr: *mut u8, len: usize, prot: i32, flags: i32, fd: i32, off: i64) -> *mut u8;
    fn mprotect(addr: *mut u8, len: usize, prot: i32) -> i32;
    fn munmap(addr: *mut u8, len: usize) -> i32;
}

const PROT_NONE: i32 = 0;
const PROT_READ: i32 = 1;
const PROT_WRITE: i32 = 2;
const PROT_EXEC: i32 = 4;
const MAP_PRIVATE: i32 = 0x02;
const MAP_ANONYMOUS: i32 = 0x20;
const PAGE: usize = 4096;

/// Machine code of the one function of `ir` in an executable page.
struct Jit {
    page: *mut u8,
    len: usize,
}

impl Jit {
    fn new(ir: &str) -> Jit {
        let m = forge_ir::parse::parse_module(ir).unwrap_or_else(|e| panic!("IR parse failed: {e}\n{ir}"));
        forge_ir::verify::verify_module(&m).unwrap_or_else(|e| panic!("IR verify failed: {e}\n{ir}"));
        let (_, f) = m.defined_funcs().next().expect("no defined function in IR");
        let isa = X64Isa::new(Triple::parse("x86_64-unknown-linux-gnu").unwrap());
        let mut ctx = CodegenContext::default();
        let cf = isa.compile_function(&m.decls, f, &mut ctx).unwrap_or_else(|e| panic!("{e:?}\n{ir}"));
        assert!(cf.relocs.is_empty(), "the function must be self-contained: {:?}\n{ir}", cf.relocs);
        let code = common::image(&cf);
        let len = code.len().next_multiple_of(PAGE);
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

    /// Calls `fn(a, b, c)`, three pointer-sized arguments.
    ///
    /// # Safety
    /// The compiled function must only touch memory `a`, `b` and `c` allow.
    unsafe fn call(&self, a: usize, b: usize, c: usize) {
        // SAFETY: the page holds a System V function of three integer
        // arguments; the caller vouches for the memory it touches.
        unsafe {
            let f: extern "sysv64" fn(usize, usize, usize) = std::mem::transmute(self.page);
            f(a, b, c);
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

/// Two pages: the first readable and writable, the second inaccessible.
/// [`Guard::edge`] is the address `n` bytes before the inaccessible page.
struct Guard {
    base: *mut u8,
}

impl Guard {
    fn new(second: i32) -> Guard {
        // SAFETY: a fresh private anonymous mapping of two pages; only the
        // protection of the second page changes.
        unsafe {
            let base = mmap(std::ptr::null_mut(), 2 * PAGE, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
            assert!(!base.is_null() && base as isize != -1, "mmap failed");
            assert_eq!(mprotect(base.add(PAGE), PAGE, second), 0, "mprotect failed");
            Guard { base }
        }
    }

    fn edge(&self, n: usize) -> *mut u8 {
        // SAFETY: `n` is at most a page: the result stays in the mapping.
        assert!(n <= PAGE);
        unsafe { self.base.add(PAGE - n) }
    }

    fn second(&self) -> *mut u8 {
        // SAFETY: the start of the second page of the mapping.
        unsafe { self.base.add(PAGE) }
    }
}

impl Drop for Guard {
    fn drop(&mut self) {
        // SAFETY: the mapping `new` made.
        unsafe {
            munmap(self.base, 2 * PAGE);
        }
    }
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
    fn bytes(&mut self, n: usize) -> Vec<u8> {
        (0..n).map(|_| self.next() as u8).collect()
    }
}

fn skip(feature: &str, test: &str) -> bool {
    let have = match feature {
        "avx2" => std::is_x86_feature_detected!("avx2"),
        "avxvnni" => std::is_x86_feature_detected!("avxvnni"),
        "gfni" => std::is_x86_feature_detected!("gfni"),
        "avx" => std::is_x86_feature_detected!("avx"),
        _ => false,
    };
    if !have {
        eprintln!("{test}: host CPU lacks `{feature}`; skipped");
    }
    !have
}

fn le32(b: &[u8], i: usize) -> u32 {
    u32::from_le_bytes(b[4 * i..4 * i + 4].try_into().unwrap())
}

fn le64(b: &[u8], i: usize) -> u64 {
    u64::from_le_bytes(b[8 * i..8 * i + 8].try_into().unwrap())
}

// ------------------------------------------------------------ vpmaskmov

/// `(name suffix, lane bytes, vector bytes)` of the four integer forms.
const MASKMOV: [(&str, usize, usize); 4] = [("d_128", 4, 16), ("q_128", 8, 16), ("d_256", 4, 32), ("q_256", 8, 32)];

fn vt(bytes: usize) -> &'static str {
    if bytes == 32 { "v256" } else { "v128" }
}

/// A mask vector with all-ones lanes where `bit i` of `bits` is set.
fn lane_mask(bits: u32, lane: usize, bytes: usize) -> Vec<u8> {
    (0..bytes).map(|k| if bits >> (k / lane) & 1 != 0 { 0xff } else { 0 }).collect()
}

#[test]
fn vpmaskmov_loads_only_active_lanes_and_never_faults_on_masked_ones() {
    if skip("avx2", "vpmaskmov load") {
        return;
    }
    let mut rng = Rng(0x5151_aaaa_0303_7777);
    for (sfx, lane, bytes) in MASKMOV {
        let ty = vt(bytes);
        let jit = Jit::new(&format!(
            "decl @__forge_x86_maskload_{sfx}(i64, {ty}) -> {ty} import\n\
             func @t(i64, i64, i64) export target_features \"avx2\" {{\nblock0(p: i64, m: i64, o: i64):\n  mk = load.{ty} m\n  r = call @__forge_x86_maskload_{sfx}(p, mk)\n  store r, o\n  return\n}}\n"
        ));
        let lanes = bytes / lane;
        let guard = Guard::new(PROT_NONE);
        for bits in 0..(1u32 << lanes) {
            // The vector straddles the inaccessible page: only the lanes
            // below it may be active; the lanes over it are masked off.
            for inside in 0..=lanes {
                if bits >> inside != 0 {
                    continue;
                }
                let p = guard.edge(inside * lane);
                let data = rng.bytes(inside * lane);
                // SAFETY: `inside * lane` bytes before the guard page are writable.
                unsafe { std::ptr::copy_nonoverlapping(data.as_ptr(), p, data.len()) };
                let mask = lane_mask(bits, lane, bytes);
                let mut out = vec![0xAAu8; bytes];
                // SAFETY: only the active lanes, all below the guard page, are read.
                unsafe { jit.call(p as usize, mask.as_ptr() as usize, out.as_mut_ptr() as usize) };
                for k in 0..bytes {
                    let want = if bits >> (k / lane) & 1 != 0 { data[k] } else { 0 };
                    assert_eq!(out[k], want, "maskload_{sfx} mask {bits:#b} byte {k}");
                }
            }
        }
        // A null pointer with every lane masked off: no access at all.
        let zero = vec![0u8; bytes];
        let mut out = vec![0xAAu8; bytes];
        // SAFETY: the mask is all zero, so nothing is read.
        unsafe { jit.call(0, zero.as_ptr() as usize, out.as_mut_ptr() as usize) };
        assert!(out.iter().all(|&b| b == 0), "maskload_{sfx} of null with a zero mask");
        // Only the sign bit of each lane counts (a raw 0/1 boolean mask selects nothing).
        let one: Vec<u8> = (0..bytes).map(|k| u8::from(k % lane == 0)).collect();
        // SAFETY: no lane of `one` has its sign bit set: nothing is read.
        unsafe { jit.call(0, one.as_ptr() as usize, out.as_mut_ptr() as usize) };
        assert!(out.iter().all(|&b| b == 0), "maskload_{sfx}: a 0/1 mask is all off");
    }
}

#[test]
fn vpmaskmov_stores_only_active_lanes_and_never_faults_on_masked_ones() {
    if skip("avx2", "vpmaskmov store") {
        return;
    }
    let mut rng = Rng(0x0bad_cafe_1234_5678);
    for (sfx, lane, bytes) in MASKMOV {
        let ty = vt(bytes);
        let jit = Jit::new(&format!(
            "decl @__forge_x86_maskstore_{sfx}(i64, {ty}, {ty}) import\n\
             func @t(i64, i64, i64) export target_features \"avx2\" {{\nblock0(p: i64, m: i64, v: i64):\n  mk = load.{ty} m\n  x = load.{ty} v\n  call @__forge_x86_maskstore_{sfx}(p, mk, x)\n  return\n}}\n"
        ));
        let lanes = bytes / lane;
        // Masked-off lanes over a read-only page: a read-modify-write
        // would fault there; the masked store must not.
        for second in [PROT_NONE, PROT_READ] {
            let guard = Guard::new(second);
            for bits in 0..(1u32 << lanes) {
                for inside in 0..=lanes {
                    if bits >> inside != 0 {
                        continue;
                    }
                    let p = guard.edge(inside * lane);
                    let before = rng.bytes(inside * lane);
                    // SAFETY: `inside * lane` bytes before the guard page are writable.
                    unsafe { std::ptr::copy_nonoverlapping(before.as_ptr(), p, before.len()) };
                    let mask = lane_mask(bits, lane, bytes);
                    let val = rng.bytes(bytes);
                    // SAFETY: only the active lanes, all below the guard page, are written.
                    unsafe { jit.call(p as usize, mask.as_ptr() as usize, val.as_ptr() as usize) };
                    // SAFETY: reading back the bytes written above.
                    let after = unsafe { std::slice::from_raw_parts(p, inside * lane) };
                    for k in 0..inside * lane {
                        let want = if bits >> (k / lane) & 1 != 0 { val[k] } else { before[k] };
                        assert_eq!(after[k], want, "maskstore_{sfx} mask {bits:#b} byte {k} (second page {second})");
                    }
                }
            }
        }
        let zero = vec![0u8; bytes];
        let val = rng.bytes(bytes);
        // SAFETY: the mask is all zero, so nothing is written.
        unsafe { jit.call(0, zero.as_ptr() as usize, val.as_ptr() as usize) };
    }
}

// ------------------------------------------------------------ AVX-VNNI

fn sat32(x: i64) -> u32 {
    x.clamp(i64::from(i32::MIN), i64::from(i32::MAX)) as i32 as u32
}

/// The `vpdp*` result for one dword: `acc` plus the products of the bytes
/// (`u8 * s8`) or words (`s16 * s16`) of `a` and `b`.
fn vnni_ref(op: &str, acc: u32, a: u32, b: u32) -> u32 {
    let (ab, bb) = (a.to_le_bytes(), b.to_le_bytes());
    let sum: i64 = if op.starts_with("vpdpbus") {
        (0..4).map(|k| i64::from(ab[k]) * i64::from(bb[k] as i8)).sum()
    } else {
        (0..2)
            .map(|k| {
                let x = i16::from_le_bytes([ab[2 * k], ab[2 * k + 1]]);
                let y = i16::from_le_bytes([bb[2 * k], bb[2 * k + 1]]);
                i64::from(x) * i64::from(y)
            })
            .sum()
    };
    let exact = i64::from(acc as i32) + sum;
    if op.ends_with("ds") { sat32(exact) } else { exact as u32 }
}

#[test]
fn avx_vnni_dot_products_match_the_exact_reference() {
    if skip("avxvnni", "AVX-VNNI") {
        return;
    }
    let mut rng = Rng(0x7e57_0000_dead_beef);
    for op in ["vpdpbusd", "vpdpbusds", "vpdpwssd", "vpdpwssds"] {
        for bytes in [16usize, 32] {
            let ty = vt(bytes);
            let w = bytes * 8;
            let jit = Jit::new(&format!(
                "decl @__forge_x86_{op}_avx_{w}({ty}, {ty}, {ty}) -> {ty} import\n\
                 func @t(i64, i64, i64) export target_features \"avxvnni\" {{\nblock0(p: i64, q: i64, o: i64):\n  acc = load.{ty} p\n  a = load.{ty} p+32\n  b = load.{ty} p+64\n  r = call @__forge_x86_{op}_avx_{w}(acc, a, b)\n  store r, o\n  return\n}}\n"
            ));
            let lanes = bytes / 4;
            let mut groups: Vec<(Vec<u32>, Vec<u32>, Vec<u32>)> = Vec::new();
            // Corners: (-32768) * (-32768) twice is 2^31, one past i32::MAX;
            // with i32::MAX / i32::MIN accumulators and the extreme bytes.
            let corner_words = 0x8000_8000u32;
            let accs = [0u32, 1, u32::MAX, i32::MAX as u32, i32::MIN as u32, 0x7fff_0000];
            let srcs = [corner_words, 0x7fff_7fff, 0xffff_ffff, 0x8080_8080, 0x7f7f_7f7f, 0, 0x0102_8081];
            for &acc in &accs {
                for &a in &srcs {
                    for &b in &srcs {
                        groups.push((vec![acc; lanes], vec![a; lanes], vec![b; lanes]));
                    }
                }
            }
            for _ in 0..2000 {
                let mut r = || (0..lanes).map(|_| rng.next() as u32).collect::<Vec<u32>>();
                let (acc, a, b) = (r(), r(), r());
                groups.push((acc, a, b));
            }
            for (acc, a, b) in groups {
                let mut inp = [0u8; 96];
                for i in 0..lanes {
                    inp[4 * i..4 * i + 4].copy_from_slice(&acc[i].to_le_bytes());
                    inp[32 + 4 * i..36 + 4 * i].copy_from_slice(&a[i].to_le_bytes());
                    inp[64 + 4 * i..68 + 4 * i].copy_from_slice(&b[i].to_le_bytes());
                }
                let mut out = vec![0u8; bytes];
                // SAFETY: reads 96 bytes at `inp`, writes `bytes` at `out`.
                unsafe { jit.call(inp.as_ptr() as usize, 0, out.as_mut_ptr() as usize) };
                for i in 0..lanes {
                    let want = vnni_ref(op, acc[i], a[i], b[i]);
                    assert_eq!(le32(&out, i), want, "{op}_{w} lane {i}: acc {:#x} a {:#x} b {:#x}", acc[i], a[i], b[i]);
                }
            }
        }
    }
    // The saturation corner by itself: 0 + 2^31 saturates, -1 + 2^31 does not.
    assert_eq!(vnni_ref("vpdpwssds", 0, 0x8000_8000, 0x8000_8000), i32::MAX as u32);
    assert_eq!(vnni_ref("vpdpwssds", u32::MAX, 0x8000_8000, 0x8000_8000), i32::MAX as u32);
    assert_eq!(vnni_ref("vpdpwssd", 0, 0x8000_8000, 0x8000_8000), 0x8000_0000);
}

// ------------------------------------------------------------ GFNI

fn gf_mul(mut a: u8, mut b: u8) -> u8 {
    let mut p = 0u8;
    while b != 0 {
        if b & 1 != 0 {
            p ^= a;
        }
        let carry = a & 0x80 != 0;
        a <<= 1;
        if carry {
            a ^= 0x1b;
        }
        b >>= 1;
    }
    p
}

fn gf_inv(a: u8) -> u8 {
    // a^254 (0 maps to 0).
    let mut r = 1u8;
    for _ in 0..254 {
        r = gf_mul(r, a);
    }
    if a == 0 { 0 } else { r }
}

/// Intel's `affine_byte`: bit `i` is the parity of `x & matrix.byte[7 - i]`
/// XOR bit `i` of `imm`.
fn affine_byte(m: u64, x: u8, imm: u8) -> u8 {
    (0..8).fold(0u8, |acc, i| {
        let row = (m >> (8 * (7 - i))) as u8;
        let bit = ((row & x).count_ones() as u8 & 1) ^ (imm >> i & 1);
        acc | bit << i
    })
}

/// The AES S-box, from its definition (inverse, then the affine map).
fn aes_sbox(x: u8) -> u8 {
    let b = gf_inv(x);
    b ^ b.rotate_left(1) ^ b.rotate_left(2) ^ b.rotate_left(3) ^ b.rotate_left(4) ^ 0x63
}

/// The GFNI feature sets the host runs: legacy SSE and `VEX.128` for 16
/// bytes, `VEX.256` for 32.
fn gfni_variants(bytes: usize) -> Vec<&'static str> {
    let avx = std::is_x86_feature_detected!("avx");
    match (bytes, avx) {
        (16, true) => vec!["gfni", "gfni,avx"],
        (16, false) => vec!["gfni"],
        (_, true) => vec!["gfni,avx"],
        _ => vec![],
    }
}

fn gfni_fn(name: &str, imm: Option<u8>, bytes: usize, feat: &str) -> Jit {
    let ty = vt(bytes);
    let w = bytes * 8;
    let sym = match imm {
        Some(i) => format!("__forge_x86_{name}_{w}_{i}"),
        None => format!("__forge_x86_{name}_{w}"),
    };
    Jit::new(&format!(
        "decl @{sym}({ty}, {ty}) -> {ty} import\n\
         func @t(i64, i64, i64) export target_features \"{feat}\" {{\nblock0(p: i64, q: i64, o: i64):\n  x = load.{ty} p\n  m = load.{ty} q\n  r = call @{sym}(x, m)\n  store r, o\n  return\n}}\n"
    ))
}

#[test]
fn gfni_multiply_matches_the_field_for_every_byte_pair() {
    if skip("gfni", "GFNI gf2p8mulb") {
        return;
    }
    // FIPS-197 4.2: {57} * {83} = {c1}, {57} * {13} = {fe}, {53} * {ca} = {01}.
    assert_eq!((gf_mul(0x57, 0x83), gf_mul(0x57, 0x13), gf_mul(0x53, 0xca)), (0xc1, 0xfe, 0x01));
    for bytes in [16usize, 32] {
        for feat in gfni_variants(bytes) {
            let jit = gfni_fn("gf2p8mulb", None, bytes, feat);
            let pairs: Vec<(u8, u8)> = (0..=255u8).flat_map(|a| (0..=255u8).map(move |b| (a, b))).collect();
            for chunk in pairs.chunks(bytes) {
                let a: Vec<u8> = chunk.iter().map(|p| p.0).collect();
                let b: Vec<u8> = chunk.iter().map(|p| p.1).collect();
                let mut out = vec![0u8; bytes];
                // SAFETY: reads `bytes` at `a` and `b`, writes `bytes` at `out`.
                unsafe { jit.call(a.as_ptr() as usize, b.as_ptr() as usize, out.as_mut_ptr() as usize) };
                for k in 0..bytes {
                    assert_eq!(out[k], gf_mul(a[k], b[k]), "gf2p8mulb {feat}: {:#04x} * {:#04x}", a[k], b[k]);
                }
            }
        }
    }
}

#[test]
fn gfni_affine_transforms_match_the_bit_matrix_and_the_aes_sbox() {
    if skip("gfni", "GFNI affine") {
        return;
    }
    let mut rng = Rng(0xa11e_5b0c_0000_0063);
    for bytes in [16usize, 32] {
        for feat in gfni_variants(bytes) {
            for inverse in [false, true] {
                let name = if inverse { "gf2p8affineinvqb" } else { "gf2p8affineqb" };
                for imm in [0x00u8, 0x63, 0xff, 0x5a] {
                    let jit = gfni_fn(name, Some(imm), bytes, feat);
                    for round in 0..64 {
                        let x: Vec<u8> = if round < 8 {
                            (0..bytes).map(|k| (round * bytes + k) as u8).collect()
                        } else {
                            rng.bytes(bytes)
                        };
                        let m: Vec<u8> = if round == 0 {
                            // The identity matrix: byte `7 - i` of the qword selects bit `i`.
                            [0x01u8, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40, 0x80].repeat(bytes / 8)
                        } else {
                            rng.bytes(bytes)
                        };
                        let mut out = vec![0u8; bytes];
                        // SAFETY: reads `bytes` at `x` and `m`, writes `bytes` at `out`.
                        unsafe { jit.call(x.as_ptr() as usize, m.as_ptr() as usize, out.as_mut_ptr() as usize) };
                        for k in 0..bytes {
                            let q = le64(&m, k / 8);
                            let v = if inverse { gf_inv(x[k]) } else { x[k] };
                            assert_eq!(out[k], affine_byte(q, v, imm), "{name}_{imm} {feat}: x {:#04x} matrix {q:#018x}", x[k]);
                        }
                    }
                }
            }
            // The AES S-box: `affineinv(x, 0xF1E3C78F1F3E7CF8, 0x63)` for every byte.
            let jit = gfni_fn("gf2p8affineinvqb", Some(0x63), bytes, feat);
            let m: Vec<u8> = 0xF1E3_C78F_1F3E_7CF8u64.to_le_bytes().repeat(bytes / 8);
            let all: Vec<u8> = (0..=255u8).collect();
            for chunk in all.chunks(bytes) {
                let mut out = vec![0u8; bytes];
                // SAFETY: reads `bytes` at `chunk` and `m`, writes `bytes` at `out`.
                unsafe { jit.call(chunk.as_ptr() as usize, m.as_ptr() as usize, out.as_mut_ptr() as usize) };
                for (k, &x) in chunk.iter().enumerate() {
                    assert_eq!(out[k], aes_sbox(x), "AES S-box {feat}: S({x:#04x})");
                }
            }
        }
    }
    assert_eq!((aes_sbox(0x00), aes_sbox(0x01), aes_sbox(0x53)), (0x63, 0x7c, 0xed));
}

// ------------------------------------------------------------ AVX2 gathers

/// One gather form: name, element bytes, index bytes, `VEX.L`.
struct GatherForm {
    name: &'static str,
    elem: usize,
    index: usize,
    wide: bool,
}

impl GatherForm {
    /// Bytes of the destination (and mask) and of the index vector.
    fn sizes(&self) -> (usize, usize) {
        let qd = self.elem == 4 && self.index == 8;
        let dq = self.elem == 8 && self.index == 4;
        let full = if self.wide { 32 } else { 16 };
        (if qd { 16 } else { full }, if dq { 16 } else { full })
    }
}

const GATHERS: [(&str, usize, usize); 8] = [
    ("vpgatherdd", 4, 4),
    ("vpgatherdq", 8, 4),
    ("vpgatherqd", 4, 8),
    ("vpgatherqq", 8, 8),
    ("vgatherdps", 4, 4),
    ("vgatherdpd", 8, 4),
    ("vgatherqps", 4, 8),
    ("vgatherqpd", 8, 8),
];

/// `fn(base, inp, out)`: `src` at `inp`, `idx` at `inp + 32`, `mask` at
/// `inp + 64`; the gather's result at `out` and the mask, read again
/// after the gather, at `out + 32`. With `same`, the mask is also the index.
fn gather_fn(g: &GatherForm, shift: u8, same: bool) -> Jit {
    let (db, ib) = g.sizes();
    let (dt, it) = (vt(db), vt(ib));
    let w = if g.wide { 256 } else { 128 };
    let sym = format!("__forge_x86_{}_{w}_{shift}", g.name);
    let call = if same { format!("call @{sym}(s, base, m, m)") } else { format!("call @{sym}(s, base, i, m)") };
    Jit::new(&format!(
        "decl @{sym}({dt}, i64, {it}, {dt}) -> {dt} import\n\
         func @t(i64, i64, i64) export target_features \"avx2\" {{\nblock0(base: i64, p: i64, o: i64):\n  s = load.{dt} p\n  i = load.{it} p+32\n  m = load.{dt} p+64\n  r = {call}\n  store r, o\n  store m, o+32\n  return\n}}\n"
    ))
}

/// The gather's result: lane `i` from `base + idx[i] << shift` where the
/// sign bit of `mask[i]` is set, `src[i]` elsewhere, zero past the lanes
/// the index vector covers.
fn gather_ref(g: &GatherForm, shift: u8, base: usize, src: &[u8], idx: &[u8], mask: &[u8]) -> Vec<u8> {
    let (db, ib) = g.sizes();
    let n = (db / g.elem).min(ib / g.index);
    let mut out = vec![0u8; db];
    for l in 0..n {
        let off: i64 = if g.index == 4 { i64::from(le32(idx, l) as i32) } else { le64(idx, l) as i64 };
        let active = mask[l * g.elem + g.elem - 1] & 0x80 != 0;
        let lane = &mut out[l * g.elem..(l + 1) * g.elem];
        if active {
            let addr = (base as i64).wrapping_add(off << shift) as usize as *const u8;
            // SAFETY: the tests only make lanes active whose address is in
            // a live buffer.
            let v = unsafe { std::slice::from_raw_parts(addr, g.elem) };
            lane.copy_from_slice(v);
        } else {
            lane.copy_from_slice(&src[l * g.elem..(l + 1) * g.elem]);
        }
    }
    out
}

fn put_lane(buf: &mut [u8], size: usize, l: usize, v: i64) {
    buf[l * size..(l + 1) * size].copy_from_slice(&v.to_le_bytes()[..size]);
}

#[test]
fn avx2_gathers_match_the_masked_loads_and_keep_the_callers_mask() {
    if skip("avx2", "AVX2 gathers") {
        return;
    }
    let mut rng = Rng(0x6a7e_0e25_0000_0001);
    // The table the active lanes read, with room for negative indices.
    let table: Vec<u8> = rng.bytes(4096);
    let base = table.as_ptr() as usize + 2048;
    let guard = Guard::new(PROT_NONE);
    for &(name, elem, index) in &GATHERS {
        for wide in [false, true] {
            let g = GatherForm { name, elem, index, wide };
            let (db, ib) = g.sizes();
            let (dl, il) = (db / elem, ib / index);
            let n = dl.min(il);
            for shift in 0..4u8 {
                let jit = gather_fn(&g, shift, false);
                for round in 0..200 {
                    let src = rng.bytes(db);
                    let mut idx = [0u8; 32];
                    let mut mask = [0u8; 32];
                    for l in 0..il {
                        // Offsets within +-1 KiB of `base` (scaled).
                        let off = (rng.next() % 256) as i64 - 128;
                        put_lane(&mut idx, index, l, off);
                    }
                    let bits = if round < 16 { round as u32 } else { rng.next() as u32 };
                    for l in 0..dl {
                        let v: i64 = if bits >> l & 1 != 0 { -1 - (rng.next() % 7) as i64 } else { (rng.next() % 1000) as i64 };
                        put_lane(&mut mask, elem, l, v);
                    }
                    let mut inp = [0u8; 96];
                    inp[..db].copy_from_slice(&src);
                    inp[32..64].copy_from_slice(&idx);
                    inp[64..96].copy_from_slice(&mask);
                    let mut out = [0x55u8; 64];
                    // SAFETY: every active lane reads `table`.
                    unsafe { jit.call(base, inp.as_ptr() as usize, out.as_mut_ptr() as usize) };
                    let want = gather_ref(&g, shift, base, &src, &idx[..ib], &mask[..db]);
                    assert_eq!(&out[..db], &want[..], "{name} L={} scale {} mask {bits:#b}", u8::from(wide), 1 << shift);
                    assert_eq!(&out[32..32 + db], &mask[..db], "{name}: the caller's mask must survive the gather");
                }
                // Every lane masked off: a null base, and lanes aimed into
                // the inaccessible page, read nothing.
                let src = rng.bytes(db);
                let mut inp = [0u8; 96];
                inp[..db].copy_from_slice(&src);
                let mut out = [0u8; 64];
                // SAFETY: the mask is all zero, so nothing is read.
                unsafe { jit.call(0, inp.as_ptr() as usize, out.as_mut_ptr() as usize) };
                let mut want = vec![0u8; db];
                want[..n * elem].copy_from_slice(&src[..n * elem]);
                assert_eq!(&out[..db], &want[..], "{name}: null base, zero mask");
                // Half the lanes active on the last bytes of a page, the
                // others aimed at the next (inaccessible) page.
                let edge = guard.edge(PAGE / 2);
                // SAFETY: the first page is readable and writable.
                unsafe { std::ptr::write_bytes(edge, 0x3c, PAGE / 2) };
                let mut idx = [0u8; 32];
                let mut mask = [0u8; 32];
                let mut bits = 0u32;
                for l in 0..n {
                    let active = l % 2 == 0;
                    let target = if active { edge as usize + 8 * l } else { guard.second() as usize + 64 * l };
                    let off = ((target - edge as usize) >> shift) as i64;
                    put_lane(&mut idx, index, l, off);
                    put_lane(&mut mask, elem, l, if active { -1 } else { 0 });
                    bits |= u32::from(active) << l;
                }
                let mut inp = [0u8; 96];
                inp[..db].copy_from_slice(&src);
                inp[32..64].copy_from_slice(&idx);
                inp[64..96].copy_from_slice(&mask);
                let mut out = [0u8; 64];
                // SAFETY: the active lanes read the first page; the rest are masked off.
                unsafe { jit.call(edge as usize, inp.as_ptr() as usize, out.as_mut_ptr() as usize) };
                let want = gather_ref(&g, shift, edge as usize, &src, &idx[..ib], &mask[..db]);
                assert_eq!(&out[..db], &want[..], "{name}: masked lanes on an inaccessible page (mask {bits:#b})");
                assert_eq!(&out[32..32 + db], &mask[..db], "{name}: mask kept");
            }
            // The index and the mask one value (`#UD` if they shared a
            // register in the instruction): the active lanes are the ones
            // whose index is negative (sign bit set) and read just below
            // `base`; the others are inactive whatever their index.
            if db == ib && elem == index {
                for shift in 0..4u8 {
                    let jit = gather_fn(&g, shift, true);
                    for round in 0..64 {
                        let src = rng.bytes(db);
                        let mut m = [0u8; 32];
                        for l in 0..dl {
                            let v: i64 = if (round >> l) & 1 != 0 { -1 - (rng.next() % 64) as i64 } else { (rng.next() % 0x7fff_ffff) as i64 };
                            put_lane(&mut m, elem, l, v);
                        }
                        let mut inp = [0u8; 96];
                        inp[..db].copy_from_slice(&src);
                        inp[64..96].copy_from_slice(&m);
                        let mut out = [0u8; 64];
                        // SAFETY: active lanes read at most 64 << 3 bytes below `base`, inside `table`.
                        unsafe { jit.call(base, inp.as_ptr() as usize, out.as_mut_ptr() as usize) };
                        let want = gather_ref(&g, shift, base, &src, &m[..ib], &m[..db]);
                        assert_eq!(&out[..db], &want[..], "{name} with idx == mask, scale {}", 1 << shift);
                        assert_eq!(&out[32..32 + db], &m[..db], "{name} with idx == mask: mask kept");
                    }
                }
            }
        }
    }
}
