//! Tests that compile Rust sources with the built backend plugin. They are
//! skipped until the plugin exists (`FORGE_BACKEND`, a sibling of the test
//! binary, or `target-plugin/release`).

use std::path::{Path, PathBuf};
use std::process::Command;

fn workspace_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).ancestors().nth(2).unwrap().to_path_buf()
}

pub(crate) fn plugin() -> Option<PathBuf> {
    let lib_name = format!("librustc_codegen_forge.{}", if cfg!(target_os = "macos") { "dylib" } else { "so" });
    let found = std::env::var_os("FORGE_BACKEND")
        .map(PathBuf::from)
        .or_else(|| {
            let exe = std::env::current_exe().ok()?;
            exe.ancestors().take(6).map(|d| d.join(&lib_name)).find(|p| p.is_file())
        })
        .or_else(|| Some(workspace_root().join("target-plugin/release").join(&lib_name)))
        .filter(|p| p.is_file());
    if found.is_none() {
        eprintln!("skipped: {lib_name} not built yet");
    }
    found
}

fn rustc() -> Command {
    Command::new(std::env::var_os("RUSTC").unwrap_or_else(|| "rustc".into()))
}

fn scratch(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("forge-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

/// `x86_64-apple-darwin` programs build and run on this Apple silicon Mac.
fn rosetta_target() -> bool {
    let has_std = rustc()
        .args(["--print", "target-libdir", "--target", "x86_64-apple-darwin"])
        .output()
        .ok()
        .filter(|o| o.status.success())
        .and_then(|o| std::fs::read_dir(String::from_utf8_lossy(&o.stdout).trim()).ok())
        .is_some_and(|d| d.filter_map(Result::ok).any(|e| e.file_name().to_string_lossy().starts_with("libstd-")));
    has_std && Command::new("arch").args(["-x86_64", "/usr/bin/true"]).status().is_ok_and(|s| s.success())
}

/// A byte length just over 512 MiB looks like a single byte if the bit
/// count is truncated to u32. Inspect the IR without allocating the arrays.
#[test]
fn raw_eq_keeps_the_full_length_of_large_arrays() {
    let Some(plugin) = plugin() else { return };
    let dir = scratch("large-raw-eq");
    let src = dir.join("probe.rs");
    std::fs::write(&src, r#"
const N: usize = (1 << 29) + 1;

#[unsafe(no_mangle)]
pub fn eq_large(a: &[u8; N], b: &[u8; N]) -> bool {
    a == b
}
"#).unwrap();
    let out = rustc()
        .env("FORGE_NO_LLVM_FALLBACK", "1")
        .env("FORGE_DUMP_IR", "1")
        .env("FORGE_DUMP_FILTER", "eq_large")
        .arg(format!("-Zcodegen-backend={}", plugin.display()))
        .args(["--edition=2024", "--crate-type=lib", "-Copt-level=3", "-Cpanic=abort", "--emit=obj", "-o"])
        .arg(dir.join("probe.o")).arg(&src).output().unwrap();
    let _ = std::fs::remove_dir_all(&dir);
    let ir = String::from_utf8_lossy(&out.stderr);
    assert!(out.status.success(), "{ir}");
    assert!(ir.contains("iconst.i64 536870913") && ir.contains("call @memcmp("), "{ir}");
}

/// Exercise both target settings without requiring a wasm32 sysroot.
#[test]
fn wasm_raw_eq_respects_simd128() {
    let Some(plugin) = plugin() else { return };
    let dir = scratch("wasm-raw-eq");
    let src = dir.join("eq.rs");
    std::fs::write(&src, r#"
#![feature(no_core, lang_items, intrinsics)]
#![allow(internal_features)]
#![no_core]

#[lang = "pointee_sized"]
pub trait PointeeSized {}
#[lang = "meta_sized"]
pub trait MetaSized: PointeeSized {}
#[lang = "sized"]
pub trait Sized: MetaSized {}
#[lang = "copy"]
pub trait Copy {}
#[rustc_intrinsic]
pub const unsafe fn raw_eq<T>(a: &T, b: &T) -> bool;

#[unsafe(no_mangle)]
pub fn eq48(a: &[u8; 48], b: &[u8; 48]) -> bool {
    unsafe { raw_eq(a, b) }
}
"#).unwrap();
    for (feature, simd) in [("-simd128", false), ("+simd128", true)] {
        let out = rustc()
            .env("FORGE_NO_LLVM_FALLBACK", "1")
            .env("FORGE_DUMP_IR", "1")
            .env("FORGE_DUMP_FILTER", "eq48")
            .arg(format!("-Zcodegen-backend={}", plugin.display()))
            .arg(format!("-Ctarget-feature={feature}"))
            .args(["--edition=2024", "--target=wasm32-unknown-unknown", "--crate-type=lib", "-O", "--emit=obj", "-o"])
            .arg(dir.join("eq.o")).arg(&src).output().unwrap();
        let ir = String::from_utf8_lossy(&out.stderr);
        assert!(out.status.success(), "{feature}: {ir}");
        assert_eq!(ir.contains("load.v128"), simd, "{feature}: {ir}");
        assert_eq!(ir.contains("call @memcmp("), !simd, "{feature}: {ir}");
    }
    let _ = std::fs::remove_dir_all(&dir);
}

/// A packed field has less alignment than its type. On SSE2 a spurious
/// align16 can fold a load into a faulting memory operand of paddq.
#[cfg(target_arch = "x86_64")]
#[test]
fn packed_aggregate_copy_uses_the_field_alignment() {
    let Some(plugin) = plugin() else { return };
    let dir = scratch("packed-aggregate-copy");
    let src = dir.join("packed.rs");
    let exe = dir.join("packed");
    std::fs::write(&src, r#"
#[repr(C, packed)]
pub struct Packet {
    header: u8,
    body: [u128; 2],
}

#[repr(align(64))]
struct Aligned(Packet);
#[inline(never)]
#[unsafe(no_mangle)]
pub fn add_body(dst: &mut [u64; 4], src: &Packet) {
    // Both arrays are 32 initialized bytes and allow every bit pattern.
    let v: [u64; 4] = unsafe { std::mem::transmute(src.body) };
    dst[0] = dst[0].wrapping_add(v[0]);
    dst[1] = dst[1].wrapping_add(v[1]);
    dst[2] = dst[2].wrapping_add(v[2]);
    dst[3] = dst[3].wrapping_add(v[3]);
}
fn main() {
    let a = Aligned(Packet { header: 7, body: [4, 6] });
    let mut b = [0; 4];
    add_body(&mut b, &a.0);
    assert_eq!(b, [4, 0, 6, 0]);
}
"#).unwrap();
    let out = rustc()
        .env("FORGE_NO_LLVM_FALLBACK", "1")
        .env("FORGE_DUMP_IR", "1")
        .env("FORGE_DUMP_FILTER", "add_body")
        .arg(format!("-Zcodegen-backend={}", plugin.display()))
        .args(["--edition=2024", "-Ctarget-cpu=x86-64", "-Copt-level=3", "-Cpanic=abort", "-o"])
        .arg(&exe).arg(&src).output().unwrap();
    let ir = String::from_utf8_lossy(&out.stderr);
    assert!(out.status.success(), "{ir}");
    let run = Command::new(&exe).current_dir(&dir).output().unwrap();
    let _ = std::fs::remove_dir_all(&dir);
    assert!(run.status.success(), "{run:?}\n{ir}");
    for line in ir.lines().filter(|l| l.contains("load.") && l.ends_with("+1")) {
        assert!(!line.contains("aligned") && !line.contains("align16"), "{line}");
    }
}

#[cfg(target_arch = "x86_64")]
#[test]
fn raw_eq_compares_both_ends_of_short_arrays() {
    let Some(plugin) = plugin() else { return };
    let dir = scratch("short-raw-eq");
    let src = dir.join("eq.rs");
    let exe = dir.join("eq");
    std::fs::write(&src, r#"
#[inline(never)]
fn equal<const N: usize>(a: &[u8; N], b: &[u8; N]) -> bool {
    a == b
}

fn check<const N: usize>() {
    let a = [0u8; N];
    let mut b = a;
    assert!(equal(&a, &b));
    for i in 0..N {
        b[i] = 1;
        assert!(!equal(&a, &b));
        b[i] = 0;
    }
}

fn main() {
    check::<24>();
    check::<25>();
    check::<31>();
    check::<32>();
    check::<33>();
}
"#).unwrap();
    let out = rustc().env("FORGE_NO_LLVM_FALLBACK", "1")
        .arg(format!("-Zcodegen-backend={}", plugin.display()))
        .args(["--edition=2024", "-Copt-level=3", "-Cpanic=abort", "-o"])
        .arg(&exe).arg(&src).output().unwrap();
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
    let run = Command::new(&exe).output().unwrap();
    let _ = std::fs::remove_dir_all(&dir);
    assert!(run.status.success(), "{run:?}");
}

/// Only a borrow of the local itself should force a stack slot at O0.
#[test]
fn reborrowing_a_field_keeps_the_pointer_in_ssa_at_o0() {
    let Some(plugin) = plugin() else { return };
    let dir = scratch("reborrow-ssa");
    let src = dir.join("probe.rs");
    std::fs::write(&src, r#"
#[unsafe(no_mangle)]
pub fn borrow_field(pair: &mut (u64, u64)) -> &mut u64 {
    &mut pair.1
}

#[unsafe(no_mangle)]
pub fn borrow_local(x: u64) -> u64 {
    read(&x)
}

#[inline(never)]
fn read(x: &u64) -> u64 {
    *x
}
"#).unwrap();
    let out = rustc()
        .env("FORGE_NO_LLVM_FALLBACK", "1")
        .env("FORGE_DUMP_IR", "1")
        .env("FORGE_DUMP_FILTER", "borrow_")
        .arg(format!("-Zcodegen-backend={}", plugin.display()))
        .args(["--edition=2024", "--crate-type=lib", "-Copt-level=0", "-Cpanic=abort", "--emit=obj", "-o"])
        .arg(dir.join("probe.o")).arg(&src).output().unwrap();
    let _ = std::fs::remove_dir_all(&dir);
    let ir = String::from_utf8_lossy(&out.stderr);
    assert!(out.status.success(), "{ir}");
    let field = ir.split("func @borrow_field(").nth(1).unwrap().split("\n}").next().unwrap();
    let local = ir.split("func @borrow_local(").nth(1).unwrap().split("\n}").next().unwrap();
    assert!(!field.contains("stack_addr"), "{field}");
    assert!(local.contains("stack_addr"), "{local}");
}

/// A short native vector used as a whole value is one SSA component. A
/// borrow still needs stable storage, and a constructor writes its fields.
#[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
#[test]
fn whole_simd_values_stay_in_ssa_at_o0() {
    let Some(plugin) = plugin() else { return };
    let dir = scratch("whole-simd-ssa");
    let src = dir.join("probe.rs");
    std::fs::write(&src, r#"
#![feature(repr_simd, core_intrinsics)]
#![allow(internal_features)]
#[repr(simd)]
#[derive(Clone, Copy)]
pub struct V([u32; 4]);

#[unsafe(no_mangle)]
pub fn vector_xor(x: V, y: V) -> V {
    unsafe { core::intrinsics::simd::simd_xor(x, y) }
}

#[inline(never)]
fn read(x: &V) -> V { *x }

#[unsafe(no_mangle)]
pub fn vector_borrow(x: V, y: V) -> V {
    let tmp = unsafe { core::intrinsics::simd::simd_xor(x, y) };
    read(&tmp)
}

fn main() {
    let a = V([std::hint::black_box(21), 3, 5, 7]);
    let b = V([3, 7, 1, 23]);
    for v in [vector_xor(a, b), vector_borrow(a, b)] {
        assert_eq!(unsafe { std::mem::transmute::<V, [u32; 4]>(v) }, [22, 4, 4, 16]);
    }
}
"#).unwrap();
    let exe = dir.join(format!("probe{}", std::env::consts::EXE_SUFFIX));
    let out = rustc()
        .env("FORGE_NO_LLVM_FALLBACK", "1")
        .env_remove("FORGE_NO_VECTOR_SIMD")
        .env("FORGE_DUMP_IR", "1")
        .env("FORGE_DUMP_FILTER", "vector_")
        .arg(format!("-Zcodegen-backend={}", plugin.display()))
        .args(["--edition=2024", "-Copt-level=0", "-Cpanic=abort", "-o"])
        .arg(&exe).arg(&src).output().unwrap();
    let run = out.status.success().then(|| Command::new(&exe).output());
    let _ = std::fs::remove_dir_all(&dir);
    let ir = String::from_utf8_lossy(&out.stderr);
    assert!(out.status.success(), "{ir}");
    let run = run.unwrap().unwrap();
    assert!(run.status.success(), "{run:?}");
    let xor = ir.split("func @vector_xor(").nth(1).unwrap().split("\n}").next().unwrap();
    let borrowed = ir.split("func @vector_borrow(").nth(1).unwrap().split("\n}").next().unwrap();
    assert!(xor.contains("vbxor") && !xor.contains("stack_addr"), "{xor}");
    assert!(borrowed.contains("stack_addr"), "{borrowed}");
}

/// Byte-aligned aggregates on both sides of the expansion limit. The
/// tail must stay inside the source and destination at every alignment.
#[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
#[test]
fn short_unaligned_aggregate_copy_at_o0() {
    let Some(plugin) = plugin() else { return };
    let dir = scratch("aggregate-unaligned-copy");
    let src = dir.join("probe.rs");
    std::fs::write(&src, r#"
#[unsafe(no_mangle)]
pub fn copy_23(dst: &mut [u8; 23], src: &[u8; 23]) {
    *dst = *src;
}

#[unsafe(no_mangle)]
pub fn copy_47(dst: &mut [u8; 47], src: &[u8; 47]) {
    *dst = *src;
}

fn main() {
    let bytes: [u8; 80] = std::array::from_fn(|i| (i * 3) as u8);
    for a in 0..16 {
        for b in 0..16 {
            let mut to = [255; 80];
            copy_23((&mut to[b..b + 23]).try_into().unwrap(), bytes[a..a + 23].try_into().unwrap());
            assert_eq!(&to[b..b + 23], &bytes[a..a + 23]);
            assert!(to[..b].iter().chain(&to[b + 23..]).all(|x| *x == 255));
            to.fill(255);
            copy_47((&mut to[b..b + 47]).try_into().unwrap(), bytes[a..a + 47].try_into().unwrap());
            assert_eq!(&to[b..b + 47], &bytes[a..a + 47]);
            assert!(to[..b].iter().chain(&to[b + 47..]).all(|x| *x == 255));
        }
    }
}
"#).unwrap();
    let exe = dir.join(format!("probe{}", std::env::consts::EXE_SUFFIX));
    let out = rustc()
        .env("FORGE_NO_LLVM_FALLBACK", "1")
        .env("FORGE_DUMP_IR", "1")
        .env("FORGE_DUMP_FILTER", "copy_")
        .arg(format!("-Zcodegen-backend={}", plugin.display()))
        .args(["--edition=2024", "-Copt-level=0", "-Cpanic=abort", "-o"])
        .arg(&exe).arg(&src).output().unwrap();
    let run = out.status.success().then(|| Command::new(&exe).output());
    let _ = std::fs::remove_dir_all(&dir);
    let ir = String::from_utf8_lossy(&out.stderr);
    assert!(out.status.success(), "{ir}");
    let run = run.unwrap().unwrap();
    assert!(run.status.success(), "{run:?}");
    let short = ir.split("func @copy_23(").nth(1).unwrap().split("\n}").next().unwrap();
    // Unoptimized MIR can materialize the right-hand side on the stack.
    // Expect one vector and the exact 4 + 2 + 1 byte tail for each copy.
    let copies = short.matches("load.v128").count();
    assert!((1..=2).contains(&copies), "{short}");
    for ty in ["load.i32", "load.i16", "load.i8"] {
        assert_eq!(short.matches(ty).count(), copies, "{short}");
    }
    assert!(!short.contains("load.i64") && !short.contains("memcpy "), "{short}");
    let body = ir.split("func @copy_47(").nth(1).unwrap().split("\n}").next().unwrap();
    assert!(body.contains("memcpy "), "{body}");
    assert!(!body.contains("load.i8"), "{body}");
}

/// A null niche gives a two-valued discriminant. Two explicit switch
/// cases on a general integer must still preserve the default path.
#[test]
fn boolean_discriminant_switch_only_drops_impossible_cases() {
    let Some(plugin) = plugin() else { return };
    let dir = scratch("boolean-discriminant");
    let src = dir.join("probe.rs");
    std::fs::write(&src, r#"
#[unsafe(no_mangle)]
pub fn test_option(x: Option<&u32>) -> u32 {
    match x {
        Some(p) => *p,
        None => 42,
    }
}

#[unsafe(no_mangle)]
pub fn test_integer(x: u8) -> u32 {
    match x {
        1 => 11,
        0 => 10,
        _ => 99,
    }
}

fn main() {
    let v = std::hint::black_box(123);
    assert_eq!(test_option(Some(&v)), 123);
    assert_eq!(test_option(None), 42);
    for x in 0..=u8::MAX {
        assert_eq!(test_integer(x), if x < 2 { 10 + u32::from(x) } else { 99 });
    }
}
"#).unwrap();
    let exe = dir.join(format!("probe{}", std::env::consts::EXE_SUFFIX));
    let out = rustc()
        .env("FORGE_NO_LLVM_FALLBACK", "1")
        .env("FORGE_DUMP_IR", "1")
        .env("FORGE_DUMP_FILTER", "test_")
        .arg(format!("-Zcodegen-backend={}", plugin.display()))
        .args(["--edition=2024", "-Copt-level=0", "-Cpanic=abort", "-o"])
        .arg(&exe).arg(&src).output().unwrap();
    let run = out.status.success().then(|| Command::new(&exe).output());
    let _ = std::fs::remove_dir_all(&dir);
    let ir = String::from_utf8_lossy(&out.stderr);
    assert!(out.status.success(), "{ir}");
    let run = run.unwrap().unwrap();
    assert!(run.status.success(), "{run:?}");
    let option = ir.split("func @test_option(").nth(1).unwrap().split("\n}").next().unwrap();
    assert!(option.contains("brif ") && !option.contains("switch "), "{option}");
    let integer = ir.split("func @test_integer(").nth(1).unwrap().split("\n}").next().unwrap();
    assert!(integer.contains("switch "), "{integer}");
}

/// A niche-producing unsafe constructor promises a nonzero result using a
/// MIR assume; its following switch must not need another null check. The
/// checked constructor still has a real zero case.
#[test]
fn niche_constructor_assume_elides_only_redundant_switch() {
    let Some(plugin) = plugin() else { return };
    let dir = scratch("niche-assume");
    let src = dir.join("probe.rs");
    std::fs::write(&src, r#"
use std::num::NonZeroU32;

#[inline(always)]
unsafe fn nth(first: NonZeroU32, index: u32) -> NonZeroU32 {
    unsafe { NonZeroU32::new_unchecked(first.get().wrapping_add((index & 4095) * 2)) }
}

#[inline(always)]
unsafe fn lookup(first: Option<NonZeroU32>, slot: u32) -> Option<NonZeroU32> {
    Some(unsafe { nth(first?, slot) })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn niche_unchecked(base: *const NonZeroU32, slot: u32, arena: *const u32) -> u32 {
    let first = unsafe { base.add((slot >> 12) as usize).read() };
    let Some(h) = (unsafe { lookup(Some(first), slot) }) else { return 0 };
    unsafe { arena.add(h.get() as usize * 2 + 2).read() }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn niche_checked(base: *const NonZeroU32, slot: u32, arena: *const u32) -> u32 {
    let first = unsafe { base.add((slot >> 12) as usize).read() };
    let Some(h) = NonZeroU32::new(first.get().wrapping_add((slot & 4095) * 2)) else { return 0 };
    unsafe { arena.add(h.get() as usize * 2 + 2).read() }
}
"#).unwrap();
    let out = rustc().env("FORGE_NO_LLVM_FALLBACK", "1")
        .env("FORGE_DUMP_IR", "1")
        .env("FORGE_DUMP_FILTER", "niche_")
        .arg(format!("-Zcodegen-backend={}", plugin.display()))
        .args(["--edition=2024", "--crate-type=lib", "-Copt-level=3", "-Cpanic=abort", "--emit=obj", "-o"])
        .arg(dir.join("probe.o")).arg(&src).output().unwrap();
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
    let ir = String::from_utf8_lossy(&out.stderr);
    let unchecked = ir.split("func @niche_unchecked(").nth(1).unwrap().split("\n}").next().unwrap();
    let checked = ir.split("func @niche_checked(").nth(1).unwrap().split("\n}").next().unwrap();
    assert!(!unchecked.contains("switch ") && !unchecked.contains("brif "), "{unchecked}");
    assert!(checked.contains("switch ") || checked.contains("brif "), "{checked}");
    let _ = std::fs::remove_dir_all(&dir);
}

/// `str::chars()` reads the continuation bytes with `unwrap_unchecked`: the
/// only end test left is the one of the loop, and no address is selected.
#[test]
fn chars_loop_tests_the_end_of_the_text_once() {
    let Some(plugin) = plugin() else { return };
    let dir = scratch("chars-end-test");
    let src = dir.join("probe.rs");
    std::fs::write(&src, r#"
#[unsafe(no_mangle)]
pub fn chars_forward(s: &str) -> u64 {
    let mut t = 0u64;
    for c in s.chars() { t += c as u64; }
    t
}

#[unsafe(no_mangle)]
pub fn chars_backward(s: &str) -> u64 {
    let mut h = 7u64;
    for c in s.chars().rev() { h = h.wrapping_mul(31).wrapping_add(c as u64); }
    h
}
"#).unwrap();
    for opt in ["2", "3", "s"] {
        let out = rustc().env("FORGE_NO_LLVM_FALLBACK", "1")
            .env("FORGE_PRINT_AFTER", "layout")
            .env("FORGE_PRINT_FUNC", "chars_")
            .arg(format!("-Zcodegen-backend={}", plugin.display()))
            .args(["--edition=2024", "--crate-type=lib", "-Cpanic=abort", "--emit=obj", "-o"])
            .arg(dir.join("probe.o")).arg(format!("-Copt-level={opt}")).arg(&src).output().unwrap();
        assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
        let ir = String::from_utf8_lossy(&out.stderr);
        for name in ["chars_forward", "chars_backward"] {
            let body = ir.rsplit(&format!("func @{name}(")).next().unwrap().split("\n}").next().unwrap();
            assert!(!body.contains("select"), "O{opt} {name}\n{body}");
            let end_tests = body.lines().filter_map(|l| l.trim().split_once(" = icmp eq ")).filter(|(v, _)| body.contains(&format!("brif {v},"))).count();
            assert_eq!(end_tests, 1, "O{opt} {name}\n{body}");
        }
    }
    let _ = std::fs::remove_dir_all(&dir);
}

/// Check actual rustc target-cpu and function-feature propagation, not just
/// the machine instruction encoder. The script also runs a scalar oracle when
/// the host supports BMI1/BMI2/LZCNT.
#[test]
fn scalar_bmi_codegen_and_native_fallback() {
    if !cfg!(all(target_os = "linux", target_arch = "x86_64")) {
        return;
    }
    let Some(plugin) = plugin() else { return };
    let out = Command::new("sh")
        .arg(workspace_root().join("tests/run_scalar_bmi.sh"))
        .env("PLUGIN", plugin)
        .output()
        .unwrap();
    assert!(out.status.success(), "stdout: {}\nstderr: {}", String::from_utf8_lossy(&out.stdout), String::from_utf8_lossy(&out.stderr));
}

/// C-variadic definitions and calls (`tests/interop/c_variadic.rs`) behave
/// like LLVM's, against C, with a System V x86-64 `va_list` (natively, or
/// under Rosetta 2) and with the pointer list of Apple arm64.
#[test]
fn c_variadic_definitions_match_llvm_and_c() {
    let Some(plugin) = plugin() else { return };
    let host = rustc().arg("-vV").output().unwrap();
    let host = String::from_utf8_lossy(&host.stdout).lines().find_map(|l| l.strip_prefix("host: ").map(str::to_owned)).unwrap();
    let mut targets = Vec::new();
    if cfg!(any(target_arch = "x86_64", all(target_os = "macos", target_arch = "aarch64"))) {
        targets.push(host);
    }
    if cfg!(all(target_os = "macos", target_arch = "aarch64")) && rosetta_target() {
        targets.push("x86_64-apple-darwin".into());
    }
    if targets.is_empty() {
        eprintln!("skipped: no target with C-variadic definitions on this host");
        return;
    }
    let script = workspace_root().join("tests/run_c_variadic.sh");
    for target in targets {
        let dir = scratch("c-variadic");
        let out = Command::new("sh")
            .arg(&script)
            .env("PLUGIN", &plugin)
            .env("TARGET", &target)
            .env("OPTS", "0 2")
            .env("OUT", &dir)
            .output()
            .unwrap();
        let _ = std::fs::remove_dir_all(&dir);
        assert!(
            out.status.success(),
            "{target}:\nstdout: {}\nstderr: {}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
    }
}

/// `--emit=llvm-ir` succeeds and leaves the unit's Forge IR in the `.ll`
/// file rustc expects (rustc failed to copy a file that was never written),
/// here for one symbol declared with two types
/// (`tests/ui/statics/issue-91050-{1,2}.rs`).
#[test]
fn emit_llvm_ir_writes_forge_ir() {
    let Some(plugin) = plugin() else { return };
    let dir = scratch("emit-ir");
    let src = dir.join("clashing_statics.rs");
    std::fs::write(
        &src,
        r#"
pub mod before {
    #[unsafe(no_mangle)]
    pub static GLOBAL1: [u8; 1] = [1];
    unsafe extern "C" {
        pub static GLOBAL3: [u8; 1];
    }
    pub unsafe fn first() -> u8 {
        unsafe { GLOBAL3[0] }
    }
}
pub mod inner {
    unsafe extern "C" {
        pub static GLOBAL1: u8;
        pub static GLOBAL2: u8;
        pub static GLOBAL3: u8;
    }
    pub fn call() -> u8 {
        unsafe { GLOBAL1 + GLOBAL2 + GLOBAL3 }
    }
}
pub mod after {
    #[unsafe(no_mangle)]
    pub static GLOBAL2: [u8; 1] = [2];
}
"#,
    )
    .unwrap();
    let compile = |emit: &str| {
        let out = rustc()
            .arg(format!("-Zcodegen-backend={}", plugin.display()))
            .args(["--edition=2021", "--crate-type=rlib", "--crate-name=clashing", "-Cno-prepopulate-passes"])
            .arg(format!("--emit={emit}"))
            .arg("--out-dir")
            .arg(&dir)
            .arg(&src)
            .output()
            .unwrap();
        assert!(out.status.success(), "--emit={emit}: {}", String::from_utf8_lossy(&out.stderr));
        assert!(out.stderr.is_empty(), "--emit={emit}: {}", String::from_utf8_lossy(&out.stderr));
    };
    let ll = dir.join("clashing.ll");
    for emit in ["llvm-ir", "llvm-ir,obj", "llvm-ir,link"] {
        let _ = std::fs::remove_file(&ll);
        compile(emit);
        let text = std::fs::read_to_string(&ll).unwrap_or_else(|e| panic!("--emit={emit}: {}: {e}", ll.display()));
        assert!(text.starts_with("; Forge IR of codegen unit clashing."), "--emit={emit}: {text}");
        for symbol in ["@GLOBAL1", "@GLOBAL2", "@GLOBAL3"] {
            assert!(text.contains(symbol), "--emit={emit}: no {symbol} in {text}");
        }
    }
    assert!(dir.join("clashing.o").is_file());
    assert!(dir.join("libclashing.rlib").is_file());
    let _ = std::fs::remove_dir_all(&dir);
}

/// Rust 1.101 stabilized the per-function hints. Inspect the optimized
/// bodies: minimum size keeps a division that speed expands to a multiply.
#[cfg(all(forge_rustc_1_101, any(target_arch = "aarch64", target_arch = "x86_64")))]
#[test]
fn optimize_attributes_override_only_the_annotated_body() {
    let Some(plugin) = plugin() else { return };
    let dir = scratch("optimize-attr");
    let src = dir.join("probe.rs");
    std::fs::write(&src, r#"
#[unsafe(no_mangle)]
pub fn attr_plain(x: u64) -> u64 { x / 10 }
#[unsafe(no_mangle)]
#[optimize(size)]
pub fn attr_small(x: u64) -> u64 { x / 11 }
#[unsafe(no_mangle)]
#[optimize(speed)]
pub fn attr_fast(x: u64) -> u64 { x / 13 }
"#).unwrap();
    for level in ["3", "s", "z"] {
        let out = rustc()
            .arg(format!("-Zcodegen-backend={}", plugin.display()))
            .args(["--edition=2024", "--crate-type=lib", "-Ccodegen-units=1", "-Cpanic=abort", "--emit=obj"])
            .arg(format!("-Copt-level={level}"))
            .arg("--out-dir").arg(&dir).arg(&src)
            .env_remove("FORGE_OPT")
            .env("FORGE_NO_LLVM_FALLBACK", "1")
            .env("FORGE_IR_ROUNDTRIP", "1")
            .env("FORGE_PRINT_AFTER", "layout")
            .env("FORGE_PRINT_FUNC", "attr_")
            .output().unwrap();
        let ir = String::from_utf8_lossy(&out.stderr);
        assert!(out.status.success(), "{level}: {ir}");
        for (name, size, speed) in [("plain", level, false), ("small", "z", false), ("fast", "3", true)] {
            let (_, rest) = ir.rsplit_once(&format!("func @attr_{name}(")).unwrap_or_else(|| panic!("{level}: {ir}"));
            let body = rest.split_once("\n}").unwrap().0;
            assert_eq!(body.contains("opt_speed"), speed, "{level} {name}: {body}");
            assert_eq!(body.contains("opt_size s"), size == "s", "{level} {name}: {body}");
            assert_eq!(body.contains("opt_size z"), size == "z", "{level} {name}: {body}");
            assert_eq!(body.contains("udiv "), size == "z", "{level} {name}: {body}");
            assert_eq!(body.contains("umulhi "), size != "z", "{level} {name}: {body}");
        }
    }
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn black_box_reloads_the_aggregate_even_when_unused() {
    use forge_ir::{InstData, MemFlags, MemOpKind};

    let Some(plugin) = plugin() else { return };
    let dir = scratch("black-box-aggregate");
    let src = dir.join("probe.rs");
    std::fs::write(
        &src,
        r#"
#[unsafe(no_mangle)]
pub fn used() -> u64 {
    let a = std::hint::black_box([11u64, 31]);
    a[0] + a[1]
}
#[unsafe(no_mangle)]
pub fn unused(x: u8) {
    std::hint::black_box([x; 15]);
}
#[unsafe(no_mangle)]
pub fn large() -> u8 {
    std::hint::black_box([11u8; 65536])[1234]
}
#[unsafe(no_mangle)]
pub fn large_equal(x: u8) -> bool {
    std::hint::black_box([x; 65536])[1234] == x
}
#[unsafe(no_mangle)]
pub fn large_unused(x: u8) {
    std::hint::black_box([x; 65536]);
}
"#,
    )
    .unwrap();
    let out = rustc()
        .arg(format!("-Zcodegen-backend={}", plugin.display()))
        .args(["--edition=2024", "--crate-type=lib", "-O", "-Cpanic=abort", "--emit=llvm-ir"])
        .arg("--out-dir")
        .arg(&dir)
        .arg(&src)
        .output()
        .unwrap();
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
    let ir = std::fs::read_to_string(dir.join("probe.ll")).unwrap();
    let _ = std::fs::remove_dir_all(&dir);
    let mut m = forge_ir::parse::parse_module(&ir).unwrap();
    forge::optimize_module(&mut m, forge::OptLevel::O3);
    for (name, size) in [("used", 16), ("unused", 15)] {
        let id = m.decls.func_by_name(name).unwrap();
        let f = m.bodies[id.index()].as_ref().unwrap();
        let mut bytes = 0;
        for &b in &f.layout {
            for &i in f.block_insts(b) {
                match *f.inst(i) {
                    InstData::Load { ty, flags, .. } if flags.contains(MemFlags::VOLATILE) => {
                        assert!(ty.is_int() && ty.bits() <= 64);
                        bytes += ty.bits() / 8;
                    }
                    InstData::Store { flags, .. } => assert!(!flags.contains(MemFlags::VOLATILE)),
                    InstData::Return { args } if name == "used" => {
                        assert!(f.iconst_value(f.list(args)[0]).is_none(), "folded through black_box");
                    }
                    _ => {}
                }
            }
        }
        assert_eq!(bytes, size, "{name}");
    }
    for name in ["large", "large_equal", "large_unused"] {
        let f = m.body(m.decls.func_by_name(name).unwrap()).unwrap();
        let mut initialized = false;
        let mut reloaded = false;
        for (_, i) in f.layout_insts() {
            match *f.inst(i) {
                InstData::MemOp {
                    kind: MemOpKind::Set,
                    ..
                } => initialized = true,
                InstData::MemOp {
                    kind: MemOpKind::Move,
                    args: [_, src, _],
                } => {
                    reloaded = matches!(
                        f.value_inst_data(src),
                        Some(InstData::Load { flags, .. }) if flags.contains(MemFlags::VOLATILE)
                    );
                }
                InstData::Return { args } if name != "large_unused" => {
                    assert!(
                        f.iconst_value(f.list(args)[0]).is_none(),
                        "folded through black_box:\n{f}"
                    );
                }
                _ => {}
            }
        }
        assert!(
            initialized && reloaded,
            "{name}: lost the input or its opaque reload:\n{f}"
        );
    }
}

fn target_has_std(target: &str) -> bool {
    rustc()
        .args(["--print", "target-libdir", "--target", target])
        .output()
        .ok()
        .filter(|o| o.status.success())
        .and_then(|o| std::fs::read_dir(String::from_utf8_lossy(&o.stdout).trim()).ok())
        .is_some_and(|d| d.filter_map(Result::ok).any(|e| e.file_name().to_string_lossy().starts_with("libstd-")))
}

/// Inspect rustc's final command without requiring Zig, LLD or an Apple SDK.
#[test]
fn macho_executable_linker_flags() {
    let Some(plugin) = plugin() else { return };
    let Some(target) = ["aarch64-apple-darwin", "x86_64-apple-darwin"].into_iter().find(|t| target_has_std(t)) else { return };
    let dir = scratch("macho-linker");
    let src = dir.join("main.rs");
    std::fs::write(&src, "fn main() {}").unwrap();
    let drivers = ["gcc-15", "clang-21", "aarch64-apple-darwin-clang", "x86_64-apple-darwin-gcc-15"];
    let other = ["zigcc-aarch64-apple-darwin-aeba.sh", "zig-cc", "cargo-zigbuild", "ld64.lld", "rust-lld"];
    for linker in ["cc"].into_iter().chain(drivers).chain(other) {
        std::os::unix::fs::symlink("/usr/bin/true", dir.join(linker)).unwrap();
    }
    let flags = |linker: &str, extra: &[&str], export: &str, keep: &str| {
        let out = rustc()
            .arg(format!("-Zcodegen-backend={}", plugin.display()))
            .args(["--target", target, "--print", "link-args"])
            .arg(format!("-Clinker={}", dir.join(linker).display()))
            .args(extra)
            .env("SDKROOT", &dir)
            .env("FORGE_EXPORT_RUST_SYMBOLS", export)
            .env("FORGE_KEEP_LOCAL_LABELS", keep)
            .arg(&src).arg("-o").arg(dir.join("app"))
            .output().unwrap();
        assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
        let args = String::from_utf8_lossy(&out.stdout);
        assert!(args.contains("-dead_strip"), "{args}");
        (args.contains("-unexported_symbol"), args.contains("-non_global_symbols_strip_list"))
    };
    let native = cfg!(target_os = "macos");
    assert_eq!(flags("cc", &[], "0", "0"), (native, native));
    assert_eq!(flags("cc", &[], "1", "0"), (false, native));
    assert_eq!(flags("cc", &[], "0", "1"), (native, false));
    assert_eq!(flags("cc", &[], "1", "1"), (false, false));
    for driver in drivers {
        assert_eq!(flags(driver, &[], "0", "0"), (native, native), "{driver}");
    }
    for linker in other {
        assert_eq!(flags(linker, &[], "0", "0"), (false, false), "{linker}");
    }
    assert_eq!(flags("clang-21", &["-Clink-arg=-fuse-ld=/opt/ld64.lld"], "0", "0"), (false, false));
    assert_eq!(flags("cc", &["-Clink-arg=-fuse-ld=lld"], "0", "0"), (false, false));
    assert_eq!(flags("cc", &["-Clinker-flavor=ld64.lld"], "0", "0"), (false, false));
    let _ = std::fs::remove_dir_all(&dir);
}

fn find_llvm_objdump() -> Option<PathBuf> {
    let sysroot = rustc().args(["--print", "sysroot"]).output().ok().filter(|o| o.status.success())?;
    let host = rustc().arg("-vV").output().ok().filter(|o| o.status.success())?;
    let host = String::from_utf8_lossy(&host.stdout).lines().find_map(|l| l.strip_prefix("host: ").map(str::to_owned))?;
    let exe = format!("llvm-objdump{}", std::env::consts::EXE_SUFFIX);
    let bundled = PathBuf::from(String::from_utf8_lossy(&sysroot.stdout).trim()).join("lib/rustlib").join(host).join("bin").join(&exe);
    if bundled.is_file() {
        return Some(bundled);
    }
    for name in ["llvm-objdump", "objdump"] {
        if Command::new(name).arg("--version").output().is_ok_and(|o| o.status.success()) {
            return Some(PathBuf::from(name));
        }
    }
    None
}

/// CSE shares the bumps' TLS operand. The unrolled loop's shared early exit
/// must still name COUNTER directly, even with multiple incoming edges.
#[test]
fn x86_64_inline_tls_asm_survives_o3_loop_unrolling() {
    use object::{Object, ObjectSection, ObjectSymbol, RelocationFlags, RelocationTarget};

    let Some(plugin) = plugin() else { return };
    let target = "x86_64-unknown-linux-gnu";
    if !has_target_core(target) {
        eprintln!("skipped: {target} libcore unavailable");
        return;
    }
    let dir = scratch("x86-inline-tls");
    std::fs::write(dir.join("scan.rs"), r#"
#![no_std]
#![feature(thread_local)]
#[thread_local]
#[unsafe(no_mangle)]
pub static mut COUNTER: u64 = 0;

#[inline(always)]
fn bump() {
    unsafe { core::arch::asm!("inc qword ptr fs:[{}@tpoff]", sym COUNTER) }
}

#[unsafe(no_mangle)]
pub fn scan(v: &[u8; 4], w: &[u8; 4]) {
    for i in 0..4 {
        if v[i] != 0 {
            bump();
            if w[i] != 0 {
                bump();
                return;
            }
        }
    }
}
"#).unwrap();
    let out = rustc()
        .current_dir(&dir)
        .arg(format!("-Zcodegen-backend={}", plugin.display()))
        .args(["--target", target, "--edition=2024", "-Copt-level=3", "-Cpanic=abort", "--crate-type=lib", "--emit=obj", "scan.rs"])
        .output()
        .unwrap();
    let bytes = std::fs::read(dir.join("scan.o"));
    let _ = std::fs::remove_dir_all(&dir);
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
    let bytes = bytes.unwrap();
    let obj = object::File::parse(&*bytes).unwrap();
    let text = obj.section_by_name(".text.scan").unwrap();
    let mut bumps = 0;
    for (_, r) in text.relocations() {
        assert_eq!(r.flags(), RelocationFlags::Elf { r_type: object::elf::R_X86_64_TPOFF32 });
        let RelocationTarget::Symbol(idx) = r.target() else { panic!("missing TLS symbol") };
        assert_eq!(obj.symbol_by_index(idx).unwrap().name().unwrap(), "COUNTER");
        assert_eq!(r.addend(), 0);
        bumps += 1;
    }
    assert!(bumps >= 2, "expected both inline increments");
}

#[test]
fn black_box_float_aggregates_use_v128_on_x86_64_sse2() {
    use forge_ir::{InstData, MemFlags, Type};

    let Some(plugin) = plugin() else { return };
    let target = "x86_64-unknown-linux-gnu";
    if !target_has_std(target) {
        eprintln!("skipped: {target} sysroot not installed");
        return;
    }
    let dir = scratch("black-box-x86-sse2");
    let src = dir.join("probe.rs");
    std::fs::write(
        &src,
        r#"
use std::hint::black_box;

#[repr(C)]
#[derive(Clone, Copy)]
pub struct Vec4 {
    pub x: f32,
    pub y: f32,
    pub z: f32,
    pub w: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct Vec3 {
    pub x: f32,
    pub y: f32,
    pub z: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct Matrix4 {
    pub x: Vec4,
    pub y: Vec4,
    pub z: Vec4,
    pub t: Vec4,
}

#[inline]
fn vec4_transform(v: &Vec4, m: &Matrix4) -> Vec4 {
    Vec4 {
        x: m.x.x * v.x + m.y.x * v.y + m.z.x * v.z + m.t.x * v.w,
        y: m.x.y * v.x + m.y.y * v.y + m.z.y * v.z + m.t.y * v.w,
        z: m.x.z * v.x + m.y.z * v.y + m.z.z * v.z + m.t.z * v.w,
        w: m.x.w * v.x + m.y.w * v.y + m.z.w * v.z + m.t.w * v.w,
    }
}

#[inline]
fn vec4_from_vec3(v: &Vec3) -> Vec4 {
    Vec4 { x: v.x, y: v.y, z: v.z, w: 1.0 }
}

#[unsafe(no_mangle)]
pub fn transform_single(v: &Vec4, m: &Matrix4) -> f32 {
    let mut acc = 0.0f32;
    for _ in 0..1000 {
        acc += black_box(vec4_transform(black_box(v), black_box(m))).x;
    }
    acc
}

#[unsafe(no_mangle)]
pub fn transform_nested(v: &Vec4, m: &Matrix4) -> f32 {
    let mut acc = 0.0f32;
    for _ in 0..1000 {
        acc += black_box(black_box(vec4_transform(black_box(v), black_box(m)))).x;
    }
    acc
}

#[unsafe(no_mangle)]
pub fn transform_array_single(v: &[f32; 4], m: &[[f32; 4]; 4]) -> f32 {
    let mut acc = 0.0f32;
    for _ in 0..1001 {
        let v = black_box(v);
        let m = black_box(m);
        let out = black_box([
            m[0][0] * v[0] + m[1][0] * v[1] + m[2][0] * v[2] + m[3][0] * v[3],
            m[0][1] * v[0] + m[1][1] * v[1] + m[2][1] * v[2] + m[3][1] * v[3],
            m[0][2] * v[0] + m[1][2] * v[1] + m[2][2] * v[2] + m[3][2] * v[3],
            m[0][3] * v[0] + m[1][3] * v[1] + m[2][3] * v[2] + m[3][3] * v[3],
        ]);
        acc += out[0];
    }
    acc
}

#[unsafe(no_mangle)]
pub fn from_vec3_nested(v: &Vec3) -> f32 {
    let mut acc = 0.0f32;
    for _ in 0..1000 {
        acc += black_box(black_box(vec4_from_vec3(black_box(v)))).x;
    }
    acc
}

#[unsafe(no_mangle)]
pub fn const_vec4() -> f32 {
    let a = black_box([1.0f32, 2.0, 3.0, 4.0]);
    a[0] + a[3]
}

#[unsafe(no_mangle)]
pub fn unused_vec4(x: f32) {
    black_box([x; 4]);
}

#[unsafe(no_mangle)]
pub fn black_box_vec3(v: [f32; 3]) -> f32 {
    let a = black_box(v);
    a[0] + a[1] + a[2]
}
"#,
    )
    .unwrap();
    let out = rustc()
        .arg(format!("-Zcodegen-backend={}", plugin.display()))
        .args([
            "--edition=2024",
            "--crate-type=lib",
            "-Copt-level=3",
            "-Cpanic=abort",
            "--target",
            target,
            "--emit=llvm-ir,obj",
        ])
        .arg("--out-dir")
        .arg(&dir)
        .arg(&src)
        .output()
        .unwrap();
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
    let ir = std::fs::read_to_string(dir.join("probe.ll")).unwrap();
    let mut m = forge_ir::parse::parse_module(&ir).unwrap();
    forge::optimize_module(&mut m, forge::OptLevel::O3);

    // 16-byte float aggregates reload via volatile v128 loads.
    for (name, min_v128_loads) in [
        ("transform_single", 1),
        ("transform_nested", 2),
        ("transform_array_single", 1),
        ("from_vec3_nested", 2),
        ("const_vec4", 1),
        ("unused_vec4", 1),
    ] {
        let id = m.decls.func_by_name(name).unwrap();
        let f = m.bodies[id.index()].as_ref().unwrap();
        let mut v128_loads = 0;
        for &b in &f.layout {
            for &i in f.block_insts(b) {
                match *f.inst(i) {
                    InstData::Load { ty: Type::V128, flags, .. } if flags.contains(MemFlags::VOLATILE) => {
                        v128_loads += 1;
                    }
                    InstData::Store { flags, .. } => assert!(!flags.contains(MemFlags::VOLATILE), "{name}"),
                    InstData::Return { args } if name == "const_vec4" => {
                        assert!(
                            !matches!(f.value_inst_data(f.list(args)[0]), Some(InstData::Fconst { .. })),
                            "const_vec4 folded through black_box:\n{f}"
                        );
                    }
                    _ => {}
                }
            }
        }
        assert!(v128_loads >= min_v128_loads, "{name}: expected >= {min_v128_loads} volatile v128 loads:\n{f}");
    }

    // 12-byte `[f32; 3]` still reloads cleanly via exact 12 bytes of volatile integer loads (no v128 over-read).
    {
        let id = m.decls.func_by_name("black_box_vec3").unwrap();
        let f = m.bodies[id.index()].as_ref().unwrap();
        let mut bytes = 0;
        for &b in &f.layout {
            for &i in f.block_insts(b) {
                if let InstData::Load { ty, flags, .. } = *f.inst(i)
                    && flags.contains(MemFlags::VOLATILE)
                {
                    assert!(ty.is_int() && ty.bits() <= 64, "black_box_vec3: unexpected volatile load {ty}:\n{f}");
                    bytes += ty.bits() / 8;
                }
            }
        }
        assert_eq!(bytes, 12, "black_box_vec3:\n{f}");
    }

    // Verify default x86-64 SSE2 object uses direct XMM loads and has zero GPR-to-XMM round-trips.
    if let Some(objdump) = find_llvm_objdump() {
        let obj = dir.join("probe.o");
        let args: &[&str] = if objdump.file_name().is_some_and(|n| n.to_string_lossy().contains("llvm-objdump")) {
            &["-d", "--x86-asm-syntax=intel"]
        } else {
            &["-d", "-M", "intel"]
        };
        let out = Command::new(&objdump).args(args).arg(&obj).output().unwrap();
        assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
        let asm = String::from_utf8_lossy(&out.stdout).to_ascii_lowercase();
        let mut funcs: std::collections::HashMap<String, String> = std::collections::HashMap::new();
        let mut cur: Option<String> = None;
        for line in asm.lines() {
            if let Some(name) = line.trim_end().strip_suffix(">:").and_then(|l| l.split_once('<')).map(|(_, n)| n) {
                cur = Some(name.trim_start_matches('_').to_owned());
            } else if let Some(ref name) = cur {
                let entry = funcs.entry(name.clone()).or_default();
                entry.push_str(line);
                entry.push('\n');
            }
        }
        for name in ["transform_single", "transform_nested", "transform_array_single", "from_vec3_nested"] {
            let body = funcs.get(name).unwrap_or_else(|| panic!("missing {name} in:\n{asm}"));
            assert!(
                body.contains("movups") || body.contains("movaps"),
                "{name}: expected direct XMM movups/movaps load:\n{body}"
            );
            for bad in ["\tmovd\t", "\tmovq\t", "\tpinsrq\t", "\tpunpcklqdq\t"] {
                assert!(!body.contains(bad), "{name}: unexpected GPR-to-XMM instruction `{bad}`:\n{body}");
            }
        }
    }
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn black_box_by_value_aggregates_keep_distinct_slots_and_xmm_on_x86_64() {
    let Some(plugin) = plugin() else { return };
    let target = "x86_64-unknown-linux-gnu";
    if !target_has_std(target) {
        eprintln!("skipped: {target} sysroot not installed");
        return;
    }
    let Some(objdump) = find_llvm_objdump() else {
        eprintln!("skipped: llvm-objdump/objdump not found");
        return;
    };
    let dir = scratch("black-box-x86-byval");
    let src = dir.join("probe.rs");
    std::fs::write(
        &src,
        r#"
use std::hint::black_box;

#[derive(Clone, Copy)]
pub struct Mat4 {
    x: [f32; 4],
    y: [f32; 4],
    z: [f32; 4],
    t: [f32; 4],
}

#[inline(always)]
fn transform(v: [f32; 4], m: &Mat4) -> [f32; 4] {
    let mut o = [0.0f32; 4];
    for i in 0..4 {
        o[i] = v[0] * m.x[i] + v[1] * m.y[i] + v[2] * m.z[i] + v[3] * m.t[i];
    }
    o
}

#[inline(always)]
fn from_vec3(v: [f32; 3]) -> [f32; 4] {
    [v[0], v[1], v[2], 1.0]
}

#[inline(always)]
fn cmul(a: [f64; 2], b: [f64; 2]) -> [f64; 2] {
    [a[0] * b[0] - a[1] * b[1], a[0] * b[1] + a[1] * b[0]]
}

#[unsafe(no_mangle)]
#[inline(never)]
pub fn sb_transform_single(v: [f32; 4], m: &Mat4, n: u64) -> f32 {
    let mut acc = 0.0f32;
    for _ in 0..n {
        acc += black_box(transform(black_box(v), black_box(m)))[0];
    }
    acc
}

#[unsafe(no_mangle)]
#[inline(never)]
pub fn sb_from_vec3_single(v: [f32; 3], n: u64) -> f32 {
    let mut acc = 0.0f32;
    for _ in 0..n {
        acc += black_box(from_vec3(black_box(v)))[0];
    }
    acc
}

#[unsafe(no_mangle)]
#[inline(never)]
pub fn sb_f64x2_single(a: [f64; 2], b: [f64; 2], n: u64) -> f64 {
    let mut acc = 0.0f64;
    for _ in 0..n {
        acc += black_box(cmul(black_box(a), black_box(b)))[0];
    }
    acc
}
"#,
    )
    .unwrap();

    for (tag, extra) in [("base", None), ("znver4", Some("-Ctarget-cpu=znver4"))] {
        let obj = dir.join(format!("probe-{tag}.o"));
        let mut cmd = rustc();
        cmd.arg(format!("-Zcodegen-backend={}", plugin.display())).args([
            "--edition=2024",
            "--crate-type=lib",
            "-Copt-level=3",
            "-Cpanic=abort",
            "--target",
            target,
            "--emit=obj",
        ]);
        if let Some(flag) = extra {
            cmd.arg(flag);
        }
        let out = cmd.arg("-o").arg(&obj).arg(&src).output().unwrap();
        assert!(out.status.success(), "{tag}: {}", String::from_utf8_lossy(&out.stderr));

        let dargs: &[&str] = if objdump.file_name().is_some_and(|n| n.to_string_lossy().contains("llvm-objdump")) {
            &["-d", "--x86-asm-syntax=intel"]
        } else {
            &["-d", "-M", "intel"]
        };
        let out = Command::new(&objdump).args(dargs).arg(&obj).output().unwrap();
        assert!(out.status.success(), "{tag}: {}", String::from_utf8_lossy(&out.stderr));
        let asm = String::from_utf8_lossy(&out.stdout).to_ascii_lowercase();
        let mut funcs: std::collections::HashMap<String, String> = std::collections::HashMap::new();
        let mut cur: Option<String> = None;
        for line in asm.lines() {
            if let Some(name) = line.trim_end().strip_suffix(">:").and_then(|l| l.split_once('<')).map(|(_, n)| n) {
                cur = Some(name.trim_start_matches('_').to_owned());
            } else if let Some(ref name) = cur {
                let entry = funcs.entry(name.clone()).or_default();
                entry.push_str(line);
                entry.push('\n');
            }
        }

        // Collect distinct `[rbp - 0x...]` stack slots touched in each function.
        let rbp_slots = |body: &str| -> std::collections::BTreeSet<String> {
            let mut set = std::collections::BTreeSet::new();
            for line in body.lines() {
                if let Some(idx) = line.find("[rbp - ")
                    && let Some(end) = line[idx..].find(']')
                {
                    set.insert(line[idx..=idx + end].to_owned());
                }
            }
            set
        };

        // By-value `[f32; 4]` transform and `[f64; 2]` cmul keep loop-invariant
        // inputs in XMM with zero GPR<->XMM rebuilds, and separate all three
        // volatile barrier slots (`>= 3` distinct rbp offsets).
        for name in ["sb_transform_single", "sb_f64x2_single"] {
            let body = funcs.get(name).unwrap_or_else(|| panic!("{tag}: missing {name} in:\n{asm}"));
            for bad in ["\tmovq\t", "\tvmovq\t", "\tpinsrq\t", "\tvpinsrq\t", "\tmovd\t", "\tvmovd\t"] {
                assert!(!body.contains(bad), "{tag} {name}: unexpected GPR<->XMM transfer `{bad}`:\n{body}");
            }
            let slots = rbp_slots(body);
            assert!(
                slots.len() >= 3,
                "{tag} {name}: expected >= 3 distinct volatile stack slots, got {slots:?}:\n{body}"
            );
        }

        // `from_vec3_single` mixes a 12-byte (8B+4B) input barrier with a
        // 16-byte v128 output barrier: the 16-byte v128 slot must not share the
        // same stack address as the 8B+4B input slot.
        {
            let body = funcs.get("sb_from_vec3_single").unwrap_or_else(|| panic!("{tag}: missing sb_from_vec3_single"));
            let mut vec_slots = std::collections::BTreeSet::new();
            let mut int_slots = std::collections::BTreeSet::new();
            for line in body.lines() {
                let Some(idx) = line.find("[rbp - ") else { continue };
                let Some(end) = line[idx..].find(']') else { continue };
                let slot = line[idx..=idx + end].to_owned();
                if line.contains("movups") || line.contains("movaps") {
                    vec_slots.insert(slot);
                } else if line.contains("\tmov\t") {
                    int_slots.insert(slot);
                }
            }
            assert!(!vec_slots.is_empty(), "{tag} sb_from_vec3_single: expected v128 barrier slot:\n{body}");
            assert!(!int_slots.is_empty(), "{tag} sb_from_vec3_single: expected int barrier slot:\n{body}");
            assert!(
                vec_slots.is_disjoint(&int_slots),
                "{tag} sb_from_vec3_single: 16B v128 slot {vec_slots:?} overlaps int slot {int_slots:?}:\n{body}"
            );
        }
    }
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn black_box_mat4_and_byref_deref_keep_vaddps_and_avoid_gpr_rebuilds() {
    let Some(plugin) = plugin() else { return };
    let target = "x86_64-unknown-linux-gnu";
    if !target_has_std(target) {
        eprintln!("skipped: {target} sysroot not installed");
        return;
    }
    let Some(objdump) = find_llvm_objdump() else {
        eprintln!("skipped: llvm-objdump/objdump not found");
        return;
    };
    let dir = scratch("black-box-x86-mat4-byref");
    let src = dir.join("probe.rs");
    std::fs::write(
        &src,
        r#"
use std::hint::black_box;

#[inline(always)]
fn mat_mul(a: &[[f32; 4]; 4], b: &[[f32; 4]; 4]) -> [[f32; 4]; 4] {
    let mut o = [[0.0f32; 4]; 4];
    for i in 0..4 {
        for j in 0..4 {
            o[i][j] = a[i][0] * b[0][j] + a[i][1] * b[1][j] + a[i][2] * b[2][j] + a[i][3] * b[3][j];
        }
    }
    o
}

#[unsafe(no_mangle)]
#[inline(never)]
pub fn sb_mat4_single(a: &[[f32; 4]; 4], b: &[[f32; 4]; 4], n: u64) -> f32 {
    let mut acc = 0.0f32;
    for _ in 0..n {
        acc += black_box(mat_mul(&black_box(*a), &black_box(*b)))[0][0];
    }
    acc
}

#[unsafe(no_mangle)]
#[inline(never)]
pub fn dr_sum4(r: &[f32; 4], n: u64) -> f32 {
    let mut s = 0.0f32;
    for _ in 0..n {
        let v = black_box(*r);
        s += (v[0] + v[1]) + (v[2] + v[3]);
    }
    s
}

#[unsafe(no_mangle)]
#[inline(never)]
pub fn dr_mat4(r: &[[f32; 4]; 4], n: u64) -> f32 {
    let mut s = 0.0f32;
    for _ in 0..n {
        s += black_box(*r)[1][2];
    }
    s
}

#[unsafe(no_mangle)]
#[inline(never)]
pub fn tp_xyzw(x: f32, y: f32, z: f32, w: f32, n: u64) -> f32 {
    let v = [x, y, z, w];
    let mut acc = 0.0f32;
    for _ in 0..n {
        acc += black_box(v)[0];
    }
    acc
}
"#,
    )
    .unwrap();

    for (tag, extra) in [("base", None), ("znver4", Some("-Ctarget-cpu=znver4"))] {
        let obj = dir.join(format!("probe-{tag}.o"));
        let mut cmd = rustc();
        cmd.arg(format!("-Zcodegen-backend={}", plugin.display())).args([
            "--edition=2024",
            "--crate-type=lib",
            "-Copt-level=3",
            "-Cpanic=abort",
            "--target",
            target,
            "--emit=obj",
        ]);
        if let Some(flag) = extra {
            cmd.arg(flag);
        }
        let out = cmd.arg("-o").arg(&obj).arg(&src).output().unwrap();
        assert!(out.status.success(), "{tag}: {}", String::from_utf8_lossy(&out.stderr));

        let dargs: &[&str] = if objdump.file_name().is_some_and(|n| n.to_string_lossy().contains("llvm-objdump")) {
            &["-d", "--x86-asm-syntax=intel"]
        } else {
            &["-d", "-M", "intel"]
        };
        let out = Command::new(&objdump).args(dargs).arg(&obj).output().unwrap();
        assert!(out.status.success(), "{tag}: {}", String::from_utf8_lossy(&out.stderr));
        let asm = String::from_utf8_lossy(&out.stdout).to_ascii_lowercase();
        let mut funcs: std::collections::HashMap<String, String> = std::collections::HashMap::new();
        let mut cur: Option<String> = None;
        for line in asm.lines() {
            if let Some(name) = line.trim_end().strip_suffix(">:").and_then(|l| l.split_once('<')).map(|(_, n)| n) {
                cur = Some(name.trim_start_matches('_').to_owned());
            } else if let Some(ref name) = cur {
                let entry = funcs.entry(name.clone()).or_default();
                entry.push_str(line);
                entry.push('\n');
            }
        }

        // `sb_mat4_single` must vectorize vertically (12 addps/vaddps, <= 1
        // scalar addss/vaddss, zero insertps gathers, zero GPR-to-XMM rebuilds).
        {
            let body = funcs.get("sb_mat4_single").unwrap_or_else(|| panic!("{tag}: missing sb_mat4_single"));
            let vaddps = body.lines().filter(|l| l.contains("\taddps\t") || l.contains("\tvaddps\t")).count();
            let vaddss = body.lines().filter(|l| l.contains("\taddss\t") || l.contains("\tvaddss\t")).count();
            let insertps = body.lines().filter(|l| l.contains("\tinsertps\t") || l.contains("\tvinsertps\t")).count();
            assert_eq!(vaddps, 12, "{tag} sb_mat4_single: expected 12 vector addps:\n{body}");
            assert!(vaddss <= 1, "{tag} sb_mat4_single: expected at most 1 scalar addss, got {vaddss}:\n{body}");
            assert_eq!(insertps, 0, "{tag} sb_mat4_single: expected 0 insertps gathers:\n{body}");
            for bad in ["\tmovq\t", "\tvmovq\t", "\tpinsrq\t", "\tvpinsrq\t"] {
                assert!(!body.contains(bad), "{tag} sb_mat4_single: unexpected GPR->XMM `{bad}`:\n{body}");
            }
        }

        // By-ref deref probes must load into XMM once before the loop with zero
        // GPR-to-XMM rebuilds.
        for name in ["dr_sum4", "dr_mat4"] {
            let body = funcs.get(name).unwrap_or_else(|| panic!("{tag}: missing {name}"));
            assert!(
                body.contains("movups") || body.contains("movaps"),
                "{tag} {name}: expected direct XMM load/store:\n{body}"
            );
            for bad in ["\tmovq\t", "\tvmovq\t", "\tpinsrq\t", "\tvpinsrq\t"] {
                assert!(!body.contains(bad), "{tag} {name}: unexpected GPR->XMM `{bad}`:\n{body}");
            }
        }

        // `tp_xyzw` must gather the four scalars in front of the loop: no
        // `insertps` between the target of the jump back and the jump.
        {
            let body = funcs.get("tp_xyzw").unwrap_or_else(|| panic!("{tag}: missing tp_xyzw"));
            let address = |text: &str| u64::from_str_radix(text.trim().trim_start_matches("0x"), 16).ok();
            let lines: Vec<(u64, &str)> = body.lines().filter_map(|l| Some((address(l.split_once(':')?.0)?, l))).collect();
            let turns = lines.iter().filter_map(|&(at, l)| {
                let target = l.rsplit_once("\tj").and_then(|(_, jump)| address(jump.split_whitespace().nth(1)?))?;
                (target <= at).then_some(target..=at)
            });
            let turns: Vec<_> = turns.collect();
            assert_eq!(turns.len(), 1, "{tag} tp_xyzw: expected one loop:\n{body}");
            assert!(body.contains("insertps"), "{tag} tp_xyzw: expected a gather:\n{body}");
            assert!(
                !lines.iter().any(|(at, l)| turns[0].contains(at) && l.contains("insertps")),
                "{tag} tp_xyzw: expected zero insertps inside loop body:\n{body}"
            );
        }
    }
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn wasm32_overaligned_locals_are_promoted_unless_the_address_escapes() {
    let Some(plugin) = plugin() else { return };
    let target = "wasm32-unknown-unknown";
    if !target_has_std(target) {
        return;
    }
    let dir = scratch("wasm32-aligned-slots");
    let src = dir.join("slots.rs");
    std::fs::write(&src, r#"
#![no_std]
#[repr(C, align(32))]
struct A(u32, u32);
#[repr(C, align(64))]
struct B(A, u32);

#[unsafe(no_mangle)]
pub fn private(a: u32, b: u32) -> u32 {
    let v = A(a, b);
    let w = B(A(v.1, v.0), a);
    w.0.0.wrapping_add(w.0.1).wrapping_mul(w.1)
}

#[unsafe(no_mangle)]
pub fn escaped(a: u32) -> usize {
    let v = B(A(a, a), a);
    core::hint::black_box(&v) as *const _ as usize
}
"#).unwrap();
    // Leave the aggregates intact for the backend's own scalar replacement.
    let out = rustc()
        .env("FORGE_NO_LLVM_FALLBACK", "1")
        .arg(format!("-Zcodegen-backend={}", plugin.display()))
        .args(["--edition=2024", "--crate-type=lib", "-Copt-level=3", "-Zmir-opt-level=0", "-Cpanic=abort", "--target", target])
        .args(["--emit=llvm-ir,obj", "--out-dir"])
        .arg(&dir)
        .arg(&src)
        .output()
        .unwrap();
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
    let ir = std::fs::read_to_string(dir.join("slots.ll")).unwrap();
    let _ = std::fs::remove_dir_all(&dir);
    let mut m = forge_ir::parse::parse_module(&ir).unwrap();
    let private = m.decls.func_by_name("private").unwrap();
    let escaped = m.decls.func_by_name("escaped").unwrap();
    let f = m.body(private).unwrap();
    for align in [32, 64] {
        assert!(f.slots.iter().any(|s| s.size == align && s.align == align), "{f}");
    }
    forge::optimize_module(&mut m, forge::OptLevel::O3);
    let f = m.body(private).unwrap();
    assert!(f.slots.is_empty(), "{f}");
    let code = forge_wasm::lower::compile_function(&m.decls, f).unwrap();
    assert!(matches!(code.unwind, forge::codegen::UnwindInfo::Wasm { uses_stack_pointer: false, .. }));
    let f = m.body(escaped).unwrap();
    assert!(f.slots.iter().any(|s| s.size == 64 && s.align == 64), "{f}");
}

#[test]
fn black_box_wasm32_default_emits_no_v128() {
    use forge_ir::{InstData, MemFlags, Type};

    let Some(plugin) = plugin() else { return };
    let target = "wasm32-unknown-unknown";
    if !target_has_std(target) {
        eprintln!("skipped: {target} sysroot not installed");
        return;
    }
    let dir = scratch("black-box-wasm32");
    let src = dir.join("probe.rs");
    std::fs::write(
        &src,
        r#"
use std::hint::black_box;

#[repr(C)]
#[derive(Clone, Copy)]
pub struct Vec4 {
    pub x: f32,
    pub y: f32,
    pub z: f32,
    pub w: f32,
}

#[unsafe(no_mangle)]
pub fn vec4_struct(x: f32) -> f32 {
    let v = black_box(Vec4 { x, y: 2.0, z: 3.0, w: 4.0 });
    v.x + v.w
}

#[unsafe(no_mangle)]
pub fn vec4_array(a: [f32; 4]) -> f32 {
    let v = black_box(a);
    v[0] + v[3]
}

#[unsafe(no_mangle)]
pub fn f64_pair(a: [f64; 2]) -> f64 {
    let v = black_box(a);
    v[0] + v[1]
}

#[unsafe(no_mangle)]
pub fn vec3_array(a: [f32; 3]) -> f32 {
    let v = black_box(a);
    v[0] + v[1] + v[2]
}
"#,
    )
    .unwrap();
    let out = rustc()
        .arg(format!("-Zcodegen-backend={}", plugin.display()))
        .args([
            "--edition=2024",
            "--crate-type=lib",
            "-Copt-level=3",
            "-Cpanic=abort",
            "--target",
            target,
            "--emit=llvm-ir,obj",
        ])
        .arg("--out-dir")
        .arg(&dir)
        .arg(&src)
        .output()
        .unwrap();
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
    let ir = std::fs::read_to_string(dir.join("probe.ll")).unwrap();
    assert!(!ir.contains("v128"), "default wasm32 IR must not contain v128:\n{ir}");
    let mut m = forge_ir::parse::parse_module(&ir).unwrap();
    forge::optimize_module(&mut m, forge::OptLevel::O3);
    for (name, size) in [("vec4_struct", 16), ("vec4_array", 16), ("f64_pair", 16), ("vec3_array", 12)] {
        let id = m.decls.func_by_name(name).unwrap();
        let f = m.bodies[id.index()].as_ref().unwrap();
        let mut bytes = 0;
        for &b in &f.layout {
            for &i in f.block_insts(b) {
                for r in f.inst_results(i) {
                    assert_ne!(f.value_type(r), Type::V128, "{name}: unexpected v128 in optimized wasm32 IR:\n{f}");
                }
                if let InstData::Load { ty, flags, .. } = *f.inst(i)
                    && flags.contains(MemFlags::VOLATILE)
                {
                    assert!(ty.is_int() && ty.bits() <= 64, "{name}: unexpected volatile load {ty}:\n{f}");
                    bytes += ty.bits() / 8;
                }
            }
        }
        assert_eq!(bytes, size, "{name}:\n{f}");
    }
    if let Some(objdump) = find_llvm_objdump()
        && objdump.file_name().is_some_and(|n| n.to_string_lossy().contains("llvm-objdump"))
    {
        let out = Command::new(&objdump).arg("-d").arg(dir.join("probe.o")).output().unwrap();
        assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
        let asm = String::from_utf8_lossy(&out.stdout).to_ascii_lowercase();
        assert!(!asm.contains("v128"), "default wasm32 object must not contain v128:\n{asm}");
    }
    let _ = std::fs::remove_dir_all(&dir);
}

fn darwin_global_asm(name: &str) -> Option<(PathBuf, Command)> {
    let (dir, mut cmd) = no_core_global_asm(name, "aarch64-apple-darwin")?;
    cmd.env("MACOSX_DEPLOYMENT_TARGET", "13.0")
        .env_remove("CC_aarch64-apple-darwin")
        .env_remove("CFLAGS_aarch64-apple-darwin")
        .env("TARGET_CC", "missing-cc")
        .env("CC", "missing-cc");
    Some((dir, cmd))
}

/// Exercise the backend directly without a target libcore.
fn no_core_global_asm(name: &str, target: &str) -> Option<(PathBuf, Command)> {
    let plugin = plugin()?;
    if !Command::new("clang").arg("--version").output().is_ok_and(|out| out.status.success()) {
        eprintln!("skipped: clang unavailable");
        return None;
    }
    let dir = scratch(name);
    let src = dir.join("lib.rs");
    std::fs::write(&src, r#"
#![feature(no_core, rustc_attrs)]
#![allow(internal_features)]
#![no_core]
#[rustc_builtin_macro]
macro_rules! global_asm { () => {} }
global_asm!("nop");
"#).unwrap();
    let mut cmd = rustc();
    cmd.arg(format!("-Zcodegen-backend={}", plugin.display()))
        .args(["--edition=2024", "--crate-type=lib", "--target", target])
        .arg("--out-dir").arg(&dir)
        .arg(&src);
    Some((dir, cmd))
}

#[test]
fn darwin_global_asm_uses_the_rust_targets_cc() {
    let Some((dir, mut cmd)) = darwin_global_asm("darwin-global-asm-cc") else { return };
    for (target_cc, cc) in [("clang", "missing-cc"), ("", "clang -v")] {
        let out = cmd.env("CC_aarch64_apple_darwin", target_cc)
            .env("CC", cc).env_remove("TARGET_CC").output().unwrap();
        assert!(out.status.success(), "target CC={target_cc:?}: {}", String::from_utf8_lossy(&out.stderr));
    }
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn darwin_wrapped_cc_assembles_and_combines_objects() {
    use std::os::unix::fs::PermissionsExt;

    let Some((dir, mut cmd)) = darwin_global_asm("darwin-wrapped-cc") else { return };
    let script = |path: &Path, body: &str| {
        std::fs::write(path, format!("#!/bin/sh\n{body}\n")).unwrap();
        std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o755)).unwrap();
    };
    let compiler = dir.join("My Tools/clang");
    std::fs::create_dir(compiler.parent().unwrap()).unwrap();
    script(&compiler, r#"exec clang "$@""#);
    let out = cmd.env("CC_aarch64_apple_darwin", &compiler).output().unwrap();
    assert!(out.status.success(), "compiler path: {}", String::from_utf8_lossy(&out.stderr));

    script(&dir.join("ccache"), "echo \"$@\" >> \"$CC_LOG\"\nexec \"$@\"");
    let log = dir.join("cc.log");
    cmd.env("PATH", format!("{}:{}", dir.display(), std::env::var("PATH").unwrap()))
        .env("CC_LOG", &log)
        .env("CC_aarch64_apple_darwin", format!("ccache \"{}\"", compiler.display()))
        .env("CFLAGS_aarch64_apple_darwin", "--target=arm64-apple-macosx14.0.0")
        .env("CFLAGS_arm64-apple-macosx13.0.0", "--target=invalid");
    // Combining Mach-O objects also needs the Darwin linker.
    if cfg!(target_os = "macos") {
        cmd.arg("--emit=obj");
    }
    let out = cmd.output().unwrap();
    assert!(out.status.success(), "wrapped compiler: {}", String::from_utf8_lossy(&out.stderr));
    let calls = std::fs::read_to_string(log).unwrap();
    assert!(calls.contains("-target arm64-apple-macosx14.0.0 -c "), "{calls}");
    if cfg!(target_os = "macos") {
        assert!(calls.contains("-target arm64-apple-macosx14.0.0 -nostdlib -Wl,-r,"), "{calls}");
        assert!(dir.join("lib.o").is_file());
    }
    let _ = std::fs::remove_dir_all(&dir);
}

/// #1809: `cl` ignores the options of a Clang command and succeeds without an object.
#[test]
fn msvc_global_asm_does_not_go_to_cl() {
    use std::os::unix::fs::PermissionsExt;

    let Some((dir, mut cmd)) = no_core_global_asm("msvc-global-asm-cl", "x86_64-pc-windows-msvc") else { return };
    std::fs::create_dir(dir.join("My Tools")).unwrap();
    let log = dir.join("cc.log");
    let silent = |name: &str| {
        let path = dir.join("My Tools").join(name);
        std::fs::write(&path, "#!/bin/sh\necho \"$@\" >> \"$CC_LOG\"\n").unwrap();
        std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o755)).unwrap();
        path
    };
    cmd.env("FORGE_EXPERIMENTAL_WINDOWS", "1").env("CC_LOG", &log);
    cmd.env_remove("TARGET_CC").env_remove("CC").env_remove("CC_x86_64-pc-windows-msvc");
    let out = cmd.env("CC_x86_64_pc_windows_msvc", silent("cl.exe")).output().unwrap();
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
    assert!(!log.exists(), "cl ran: {}", std::fs::read_to_string(&log).unwrap());

    // Another program that does the same is named, in a failure `forge` can give to LLVM.
    let out = cmd.env("CC_x86_64_pc_windows_msvc", silent("other")).output().unwrap();
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(!out.status.success() && log.exists(), "{stderr}");
    let error = stderr.lines().find(|l| l.starts_with("error: forge failed to compile ")).unwrap_or_else(|| panic!("{stderr}"));
    assert!(error.contains("My Tools/other` succeeded without writing"), "{stderr}");
    let _ = std::fs::remove_dir_all(&dir);
}

/// Unlike global_asm!, a naked function is assembled after the CGUs are linked.
#[cfg(target_os = "macos")]
#[test]
fn darwin_merged_cgus_keep_the_rust_assembly_target() {
    let Some(plugin) = plugin() else { return };
    let dir = scratch("darwin-merged-asm");
    let src = dir.join("lib.rs");
    std::fs::write(&src, r#"
pub mod first {
    #[unsafe(naked)]
    #[unsafe(no_mangle)]
    pub extern "C" fn entry() { core::arch::naked_asm!("ret"); }
}
pub mod second {
    #[unsafe(no_mangle)]
    pub fn value() -> u32 { 42 }
}
"#).unwrap();
    let arch = std::env::consts::ARCH;
    let out = rustc()
        .arg(format!("-Zcodegen-backend={}", plugin.display()))
        .args(["--edition=2024", "--crate-type=lib", "-O", "-Ccodegen-units=2"])
        .arg("--out-dir").arg(&dir)
        .arg(&src)
        .env_remove("FORGE_NO_CRATE_OPT")
        .env("FORGE_TIME", "1")
        .env_remove("__FORGE_TIME_LOG")
        .env_remove(format!("CC_{arch}-apple-darwin"))
        .env(format!("CC_{arch}_apple_darwin"), "clang")
        .env("CC", "missing-cc")
        .output()
        .unwrap();
    let _ = std::fs::remove_dir_all(&dir);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(out.status.success() && stderr.contains("linked 2 CGUs"), "{stderr}");
}

/// Each CGU owns both its local entry point and the data that points to
/// it, including when Forge links the Rust IR into one module (#1316).
#[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
#[test]
fn global_asm_locals_across_cgus_and_crates() {
    let Some(plugin) = plugin() else { return };
    let plugin = plugin.canonicalize().unwrap();
    let dir = scratch("global-asm-locals");
    let p = if cfg!(target_vendor = "apple") { "_" } else { "" };
    let (abi, jump, add) = if cfg!(target_arch = "x86_64") {
        ("sysv64", "jmp", "lea rax, [rdi + {k}]")
    } else {
        ("C", "b", "add x0, x0, #{k}")
    };
    let local = |k| format!(r#"
core::arch::global_asm!(
    ".text", "{p}rep_enter:", ".cfi_startproc",
    "{jump} 1f", "1:", "{jump} .Ladd", ".Ladd:", "{add}", "ret", ".cfi_endproc",
    ".data", ".p2align 3", "{p}ptr:", ".quad {p}rep_enter", ".text",
    k = const {k},
);
unsafe extern "{abi}" {{
    fn rep_enter(x: u64) -> u64;
    static ptr: unsafe extern "{abi}" fn(u64) -> u64;
}}
#[inline(never)]
pub fn call(x: u64) -> u64 {{
    unsafe {{
        let y = rep_enter(x);
        assert_eq!(y, ptr(x));
        y
    }}
}}
"#);
    let lib = format!(r#"
pub mod first {{
    {}
    core::arch::global_asm!(".globl {p}published", "{p}published:", "{jump} {p}rep_enter");
}}
pub mod second {{ {} }}
"#, local(7), local(13));
    let main = format!(r#"
mod a {{
    {}
    // This local label must not capture main's call to the library.
    core::arch::global_asm!("{p}published:", "{jump} {p}rep_enter");
}}
unsafe extern "{abi}" {{ fn published(x: u64) -> u64; }}
fn main() {{
    assert_eq!(aux::first::call(1), 8);
    assert_eq!(aux::second::call(1), 14);
    assert_eq!(unsafe {{ published(1) }}, 8);
    assert_eq!(a::call(1), 12);
}}
"#, local(11));
    std::fs::write(dir.join("aux.rs"), lib).unwrap();
    std::fs::write(dir.join("main.rs"), main).unwrap();
    for opt in ["0", "2"] {
        let compile = |args: &[&str]| {
            let out = rustc().current_dir(&dir)
                .arg(format!("-Zcodegen-backend={}", plugin.display()))
                .arg(format!("-Copt-level={opt}"))
                .args(["--edition=2021", "-Ccodegen-units=16"])
                .args(args).output().unwrap();
            assert!(out.status.success(), "{args:?}: {}", String::from_utf8_lossy(&out.stderr));
        };
        compile(&["--crate-type=rlib", "aux.rs"]);
        compile(&["--extern", "aux=libaux.rlib", "main.rs"]);
        let out = Command::new(dir.join("main")).output().unwrap();
        assert!(out.status.success(), "-Copt-level={opt}: {}", String::from_utf8_lossy(&out.stderr));
    }
    let _ = std::fs::remove_dir_all(&dir);
}

/// GNU `as` before 2.41 also wants an architecture version for some
/// extensions (`dotprod`, `i8mm`, `sha3`, ...): `.arch_extension` is not enough.
fn gnu_as_before_2_41() -> bool {
    let Ok(out) = Command::new("as").arg("--version").output() else { return false };
    let text = String::from_utf8_lossy(&out.stdout);
    let Some(line) = text.lines().next().filter(|l| l.starts_with("GNU assembler")) else { return false };
    // "GNU assembler (GNU Binutils for Ubuntu) 2.42", "GNU assembler version 2.30-123.el8"
    let number = |part: &str| part.chars().take_while(char::is_ascii_digit).collect::<String>().parse::<u32>().ok();
    let mut parts = line.split_whitespace().last().unwrap_or("").split('.').map(number);
    matches!((parts.next().flatten(), parts.next().flatten()), (Some(2), Some(minor)) if minor < 41)
}

/// `asm!` blocks in functions whose target features the assembler's default
/// lacks (`tests/rust/aarch64_feature_asm.rs`, with rten-gemm's `ummla`)
/// assemble and print what LLVM's build prints; naked functions get their
/// features too, and `-Ctarget-feature` reaches `global_asm!` and every
/// function (#1198).
#[test]
fn aarch64_asm_is_assembled_with_its_target_features() {
    if !cfg!(target_arch = "aarch64") {
        eprintln!("skipped: not an aarch64 host");
        return;
    }
    let Some(plugin) = plugin() else { return };
    if cfg!(target_os = "linux") && gnu_as_before_2_41() {
        eprintln!("skipped: GNU as before 2.41");
        return;
    }
    let dir = scratch("aarch64-feature-asm");
    let compile = |forge: bool, args: &[&str]| {
        let mut cmd = rustc();
        if forge {
            cmd.arg(format!("-Zcodegen-backend={}", plugin.display()));
        }
        let out = cmd.arg("--edition=2021").args(args).output().unwrap();
        assert!(out.status.success(), "forge: {forge}, {args:?}:\n{}", String::from_utf8_lossy(&out.stderr));
    };
    let src = workspace_root().join("tests/rust/aarch64_feature_asm.rs");
    for opt in ["0", "2"] {
        let run = |forge: bool| {
            let exe = dir.join(format!("{}-{opt}", if forge { "forge" } else { "llvm" }));
            compile(forge, &[&format!("-Copt-level={opt}"), src.to_str().unwrap(), "-o", exe.to_str().unwrap()]);
            let out = Command::new(&exe).output().unwrap();
            assert!(out.status.success(), "{}: {}", exe.display(), String::from_utf8_lossy(&out.stderr));
            String::from_utf8(out.stdout).unwrap()
        };
        let (llvm, forge) = (run(false), run(true));
        assert!(!llvm.is_empty());
        assert_eq!(forge, llvm, "-Copt-level={opt}");
    }
    // Before 1.100, rustc's LLVM build lacks a naked function's features.
    let naked = r#"
#![feature(naked_functions_target_feature)]

#[target_feature(enable = "i8mm")]
#[unsafe(naked)]
pub unsafe extern "C" fn usmmla(acc: *mut u32, a: *const u8, b: *const u8) {
    core::arch::naked_asm!("ldr q0, [x0]", "ldr q1, [x1]", "ldr q2, [x2]", "usmmla v0.4s, v1.16b, v2.16b", "str q0, [x0]", "ret")
}
"#;
    let cli = r#"
core::arch::global_asm!(".text", "cli_features_ummla:", "ummla v0.4s, v1.16b, v2.16b", "ret");

pub fn plain(acc: core::arch::aarch64::uint32x4_t, a: core::arch::aarch64::uint8x16_t) -> core::arch::aarch64::uint32x4_t {
    let mut r = acc;
    unsafe { core::arch::asm!("ummla {r:v}.4s, {a:v}.16b, {a:v}.16b", r = inout(vreg) r, a = in(vreg) a, options(pure, nomem, nostack)) };
    r
}
"#;
    for (name, text, flag) in [("naked_features", naked, None), ("cli_features", cli, Some("-Ctarget-feature=+i8mm"))] {
        let (lib, obj) = (dir.join(format!("{name}.rs")), dir.join(format!("{name}.o")));
        std::fs::write(&lib, text).unwrap();
        let mut args = vec!["--crate-type=lib", "--emit=obj", lib.to_str().unwrap(), "-o", obj.to_str().unwrap()];
        args.extend(flag);
        compile(true, &args);
    }
    let _ = std::fs::remove_dir_all(&dir);
}

/// `asm!` in `#[inline(always)]` functions without target features of their
/// own, called from functions that enable them, as sha2 0.10 writes the
/// SHA-256 (`sha2`) and SHA-512 (`sha3`) intrinsics: LLVM assembles the
/// blocks inside their callers. The system assembler's default (armv8-a)
/// has neither feature, and `-Ctarget-cpu=neoverse-n1` has no `sha3`.
#[test]
fn aarch64_inline_always_asm_is_assembled_with_its_callers_target_features() {
    let Some(plugin) = plugin() else { return };
    let target = "aarch64-unknown-linux-gnu";
    // Natively, or cross with the target's `core` installed.
    let has_core = rustc()
        .args(["--print", "target-libdir", "--target", target])
        .output()
        .ok()
        .filter(|o| o.status.success())
        .and_then(|o| std::fs::read_dir(String::from_utf8_lossy(&o.stdout).trim()).ok())
        .is_some_and(|d| d.filter_map(Result::ok).any(|e| e.file_name().to_string_lossy().starts_with("libcore-")));
    if !has_core {
        eprintln!("skipped: no {target} standard library");
        return;
    }
    if cfg!(target_os = "linux") && gnu_as_before_2_41() {
        eprintln!("skipped: GNU as before 2.41");
        return;
    }
    let dir = scratch("aarch64-inline-always-asm");
    let lib = dir.join("lib.rs");
    std::fs::write(
        &lib,
        r#"
#![no_std]
use core::arch::aarch64::{uint32x4_t, uint64x2_t};
use core::arch::asm;

#[inline(always)]
unsafe fn sha256h(mut abcd: uint32x4_t, efgh: uint32x4_t, wk: uint32x4_t) -> uint32x4_t {
    asm!("SHA256H {:q}, {:q}, {:v}.4S", inout(vreg) abcd, in(vreg) efgh, in(vreg) wk, options(pure, nomem, nostack, preserves_flags));
    abcd
}

#[inline(always)]
unsafe fn sha512h(mut ef: uint64x2_t, gh: uint64x2_t, kw: uint64x2_t) -> uint64x2_t {
    asm!("SHA512H {:q}, {:q}, {:v}.2D", inout(vreg) ef, in(vreg) gh, in(vreg) kw, options(pure, nomem, nostack, preserves_flags));
    ef
}

#[target_feature(enable = "sha2")]
pub unsafe fn sha256_round(abcd: uint32x4_t, efgh: uint32x4_t, wk: uint32x4_t) -> uint32x4_t {
    sha256h(abcd, efgh, wk)
}

#[target_feature(enable = "sha3")]
pub unsafe fn sha512_round(ef: uint64x2_t, gh: uint64x2_t, kw: uint64x2_t) -> uint64x2_t {
    sha512h(ef, gh, kw)
}
"#,
    )
    .unwrap();
    let obj = dir.join("lib.o");
    for flags in [
        &["-Copt-level=0"][..],
        &["-Copt-level=2"],
        &["-Copt-level=0", "-Ctarget-cpu=neoverse-n1"],
        &["-Copt-level=2", "-Ctarget-cpu=neoverse-n1"],
    ] {
        let out = rustc()
            .arg(format!("-Zcodegen-backend={}", plugin.display()))
            .args(["--edition=2021", "--crate-type=lib", "--emit=obj", "--target", target])
            .args(flags)
            .arg(&lib)
            .arg("-o")
            .arg(&obj)
            .output()
            .unwrap();
        assert!(out.status.success(), "{flags:?}:\n{}", String::from_utf8_lossy(&out.stderr));
    }
    let _ = std::fs::remove_dir_all(&dir);
}

/// `cfg(target_feature)` for the x86-64 levels, with and without
/// `-Ctarget-feature`, is LLVM's for every feature Forge reports: the
/// AVX-512 features Forge keeps out of `cfg` are dropped from LLVM's list.
#[test]
fn x86_64_level_target_features_match_llvm() {
    let Some(plugin) = plugin() else { return };
    let features = |backend: Option<&Path>, cpu: &str, flags: &str| {
        let mut cmd = rustc();
        if let Some(plugin) = backend {
            cmd.arg(format!("-Zcodegen-backend={}", plugin.display()));
        }
        cmd.args(["--print=cfg", "--target=x86_64-unknown-linux-gnu"]).arg(format!("-Ctarget-cpu={cpu}"));
        if !flags.is_empty() {
            cmd.arg(format!("-Ctarget-feature={flags}"));
        }
        let out = cmd.env("RUSTC_BOOTSTRAP", "1").output().unwrap();
        assert!(out.status.success(), "{cpu} {flags}: {}", String::from_utf8_lossy(&out.stderr));
        let mut features: Vec<String> = String::from_utf8_lossy(&out.stdout)
            .lines()
            .filter_map(|l| l.strip_prefix("target_feature=\"")?.strip_suffix('"').map(str::to_owned))
            .collect();
        features.sort();
        features
    };
    for (cpu, flags) in [
        ("x86-64", ""),
        ("x86-64-v2", ""),
        ("x86-64-v3", ""),
        ("x86-64-v4", ""),
        ("x86-64", "+cmpxchg16b,+movbe,+f16c,+xsave"),
        ("x86-64-v3", "-f16c,-movbe,-cmpxchg16b,-xsave"),
        ("x86-64-v3", "-avx"),
    ] {
        let mut llvm = features(None, cpu, flags);
        llvm.retain(|f| !f.starts_with("avx512") || crate::X86_CFG_FEATURES.contains(&f.as_str()));
        assert_eq!(features(Some(&plugin), cpu, flags), llvm, "-Ctarget-cpu={cpu} -Ctarget-feature={flags}");
    }
}

/// `cfg(target_feature)` for AArch64 targets and CPUs, with and without
/// `-Ctarget-feature`, matches LLVM for every feature Forge reports
/// (`AARCH64_CFG_FEATURES`), keeping unlowered extensions out of `cfg`.
#[test]
fn aarch64_target_features_match_llvm() {
    let Some(plugin) = plugin() else { return };
    let features = |backend: Option<&Path>, target: &str, cpu: Option<&str>, flags: &str| {
        let mut cmd = rustc();
        if let Some(plugin) = backend {
            cmd.arg(format!("-Zcodegen-backend={}", plugin.display()));
        }
        cmd.args(["--print=cfg", &format!("--target={target}")]);
        if let Some(cpu) = cpu {
            cmd.arg(format!("-Ctarget-cpu={cpu}"));
        }
        if !flags.is_empty() {
            cmd.arg(format!("-Ctarget-feature={flags}"));
        }
        let out = cmd.env("RUSTC_BOOTSTRAP", "1").output().unwrap();
        assert!(out.status.success(), "{target} {cpu:?} {flags}: {}", String::from_utf8_lossy(&out.stderr));
        let mut features: Vec<String> = String::from_utf8_lossy(&out.stdout)
            .lines()
            .filter_map(|l| l.strip_prefix("target_feature=\"")?.strip_suffix('"').map(str::to_owned))
            .collect();
        features.sort();
        features
    };
    let forge_reported = [
        "aes", "bti", "crc", "crt-static", "dit", "dpb", "dpb2", "flagm", "flagm2", "fp16", "jsconv", "lor", "lse",
        "lse2", "neon", "paca", "pacg", "pan", "pmuv3", "ras", "rcpc", "rcpc2", "rdm", "sb", "sha2", "sha3", "ssbs",
        "vh",
    ];
    for (target, cpu, flags) in [
        ("aarch64-apple-darwin", None, ""),
        ("aarch64-apple-darwin", Some("apple-m1"), ""),
        ("aarch64-apple-darwin", Some("apple-m2"), ""),
        ("aarch64-apple-darwin", Some("apple-m4"), ""),
        ("aarch64-apple-darwin", Some("generic"), ""),
        ("aarch64-apple-darwin", None, "+jsconv"),
        ("aarch64-apple-darwin", None, "-jsconv"),
        ("aarch64-apple-darwin", None, "-sha2"),
        ("aarch64-apple-darwin", None, "-rcpc"),
        ("aarch64-unknown-linux-gnu", None, ""),
        ("aarch64-unknown-linux-gnu", Some("neoverse-n1"), ""),
        ("aarch64-unknown-linux-gnu", Some("neoverse-n2"), ""),
        ("aarch64-unknown-linux-gnu", Some("apple-m1"), ""),
        ("aarch64-unknown-linux-gnu", None, "+crc,+jsconv"),
        ("aarch64-unknown-linux-musl", None, ""),
        ("aarch64-unknown-linux-musl", Some("neoverse-n1"), ""),
    ] {
        let mut llvm = features(None, target, cpu, flags);
        llvm.retain(|f| forge_reported.contains(&f.as_str()));
        assert_eq!(
            features(Some(&plugin), target, cpu, flags),
            llvm,
            "--target={target} -Ctarget-cpu={cpu:?} -Ctarget-feature={flags}"
        );
    }
    #[cfg(all(target_arch = "aarch64", target_os = "macos"))]
    {
        let mut llvm = features(None, "aarch64-apple-darwin", Some("native"), "");
        llvm.retain(|f| forge_reported.contains(&f.as_str()));
        let forge = features(Some(&plugin), "aarch64-apple-darwin", Some("native"), "");

        let target = rustc_target::spec::Target::expect_builtin(
            &rustc_target::spec::TargetTuple::from_tuple("aarch64-apple-darwin"),
        );
        let rust_features = target.rust_target_features();
        let implied = |feature: &str| {
            rust_features.iter().find(|&&(name, ..)| name == feature).map_or(&[][..], |&(_, _, implied)| implied)
        };
        let host_native = crate::host_aarch64_native_features();
        let mut expected: Vec<String> =
            crate::aarch64_target_config_features("native", &target.features, "", &host_native, &implied)
                .into_iter()
                .filter(|&f| f != "fp-armv8")
                .map(str::to_owned)
                .collect();
        expected.sort();
        assert!(
            forge.len() > 1 && forge.iter().any(|f| f == "neon"),
            "expected non-empty superset of neon for native host, got {forge:?}"
        );
        assert!(
            forge.iter().all(|f| crate::AARCH64_CFG_FEATURES.contains(&f.as_str())),
            "unexpected feature outside AARCH64_CFG_FEATURES: {forge:?}"
        );
        assert_eq!(forge, expected, "--target=aarch64-apple-darwin -Ctarget-cpu=native");

        // Forge must always include every Forge-reported feature LLVM enables
        // for `-Ctarget-cpu=native` (`llvm ⊆ forge`), even on virtualized
        // macOS CI runners (or Apple Silicon chips unknown to LLVM) where
        // LLVM's `getHostCPUName()` falls back to `"generic"` (`["neon"]`).
        // Require exact parity when LLVM recognized the host CPU.
        for f in &llvm {
            assert!(
                forge.contains(f),
                "--target=aarch64-apple-darwin -Ctarget-cpu=native: missing LLVM feature {f} (forge={forge:?}, llvm={llvm:?})"
            );
        }
        if llvm.as_slice() != ["neon"] {
            assert_eq!(forge, llvm, "--target=aarch64-apple-darwin -Ctarget-cpu=native");
        }
    }
}

/// For every AArch64 CPU listed by `rustc --print=target-cpus` (plus LLVM's
/// Apple/Cyclone aliases), Forge's reported feature set is always a subset of
/// LLVM's (`forge ⊆ llvm`) so Forge never claims an unsupported feature.
#[test]
fn aarch64_cpu_table_is_subset_of_llvm() {
    let target_name = "aarch64-unknown-linux-gnu";
    let list = rustc()
        .args(["--print=target-cpus", &format!("--target={target_name}")])
        .env("RUSTC_BOOTSTRAP", "1")
        .output()
        .unwrap();
    assert!(list.status.success(), "--print=target-cpus failed: {}", String::from_utf8_lossy(&list.stderr));
    let mut cpus: Vec<String> = String::from_utf8_lossy(&list.stdout)
        .lines()
        .filter(|l| l.starts_with("    "))
        .filter_map(|l| l.split_whitespace().next())
        .filter(|&cpu| cpu != "native")
        .map(str::to_owned)
        .collect();
    assert!(!cpus.is_empty(), "expected non-empty AArch64 CPU list from --print=target-cpus");
    for alias in ["apple-a8", "apple-a9", "apple-m1", "apple-m2", "apple-m3", "cyclone"] {
        if !cpus.iter().any(|c| c == alias) {
            cpus.push(alias.to_owned());
        }
    }
    let target = rustc_target::spec::Target::expect_builtin(
        &rustc_target::spec::TargetTuple::from_tuple(target_name),
    );
    let rust_features = target.rust_target_features();
    let implied = |feature: &str| {
        rust_features.iter().find(|&&(name, ..)| name == feature).map_or(&[][..], |&(_, _, implied)| implied)
    };
    for cpu in &cpus {
        let out = rustc()
            .args(["--print=cfg", &format!("--target={target_name}"), &format!("-Ctarget-cpu={cpu}")])
            .env("RUSTC_BOOTSTRAP", "1")
            .output()
            .unwrap();
        assert!(out.status.success(), "{cpu}: {}", String::from_utf8_lossy(&out.stderr));
        let llvm: Vec<&str> = std::str::from_utf8(&out.stdout)
            .unwrap()
            .lines()
            .filter_map(|l| l.strip_prefix("target_feature=\"")?.strip_suffix('"'))
            .collect();
        let forge: Vec<&str> = crate::aarch64_target_config_features(cpu, &target.features, "", &[], &implied)
            .into_iter()
            .filter(|&f| f != "fp-armv8")
            .collect();
        for f in &forge {
            assert!(
                llvm.contains(f),
                "--target={target_name} -Ctarget-cpu={cpu}: Forge reported `{f}` not in LLVM ({llvm:?})"
            );
        }
    }
}

/// End-to-end `core::arch::aarch64::__jcvt` (`FJCVTZS`) lowering and NZCV
/// flag-clobber safety across O0..O3.
#[cfg(target_arch = "aarch64")]
#[test]
fn aarch64_fjcvtzs_o0_to_o3() {
    let Some(plugin) = plugin() else { return };
    if !std::arch::is_aarch64_feature_detected!("jsconv") {
        return;
    }
    let dir = scratch("aarch64-fjcvtzs");
    let src = workspace_root().join("tests/rust/aarch64_fjcvtzs.rs");
    for opt in ["0", "1", "2", "3"] {
        let bin = dir.join(format!("fjcvtzs_O{opt}"));
        let out = rustc()
            .arg(format!("-Zcodegen-backend={}", plugin.display()))
            .arg(format!("-Copt-level={opt}"))
            .arg("-Ctarget-feature=+jsconv")
            .arg(&src)
            .arg("-o")
            .arg(&bin)
            .env("RUSTC_BOOTSTRAP", "1")
            .output()
            .unwrap();
        assert!(out.status.success(), "rustc -O{opt} failed:\n{}", String::from_utf8_lossy(&out.stderr));
        let run = Command::new(&bin).output().unwrap();
        assert!(
            run.status.success(),
            "fjcvtzs -O{opt} failed:\nstdout:\n{}\nstderr:\n{}",
            String::from_utf8_lossy(&run.stdout),
            String::from_utf8_lossy(&run.stderr),
        );
    }
    let _ = std::fs::remove_dir_all(&dir);
}

/// `core::arch::x86_64::cmpxchg16b` is `lock cmpxchg16b`, not a call to
/// libatomic (which Rust programs do not link): in the intrinsic's own
/// function, and inlined where `-Ctarget-cpu=x86-64-v3` enables the feature
/// for the whole crate.
#[test]
fn x86_64_cmpxchg16b_links_and_is_atomic() {
    let Some(plugin) = plugin() else { return };
    #[cfg(all(target_arch = "x86_64", target_os = "linux"))]
    let supported = std::is_x86_feature_detected!("cmpxchg16b");
    #[cfg(not(all(target_arch = "x86_64", target_os = "linux")))]
    let supported = false;
    if !supported {
        eprintln!("skipped: not an x86-64 Linux host with CMPXCHG16B");
        return;
    }
    let dir = scratch("cmpxchg16b");
    let src = dir.join("cmpxchg16b.rs");
    std::fs::write(
        &src,
        r#"
use core::arch::x86_64::cmpxchg16b;
use core::sync::atomic::Ordering::{AcqRel, Acquire, Relaxed, SeqCst};

#[repr(align(16))]
struct Pair(core::cell::UnsafeCell<u128>);
unsafe impl Sync for Pair {}

static COUNTER: Pair = Pair(core::cell::UnsafeCell::new(0));

fn main() {
    let slot = Pair(core::cell::UnsafeCell::new(7));
    let hit = unsafe { cmpxchg16b(slot.0.get(), 7, u128::MAX - 1, SeqCst, SeqCst) };
    let miss = unsafe { cmpxchg16b(slot.0.get(), 7, 3, AcqRel, Acquire) };
    let threads: Vec<_> = (0..4)
        .map(|_| {
            std::thread::spawn(|| {
                for _ in 0..20_000 {
                    let mut old = 0;
                    loop {
                        let seen = unsafe { cmpxchg16b(COUNTER.0.get(), old, old + (1 << 64) + 1, SeqCst, Relaxed) };
                        if seen == old {
                            break;
                        }
                        old = seen;
                    }
                }
            })
        })
        .collect();
    for t in threads {
        t.join().unwrap();
    }
    let counter = unsafe { cmpxchg16b(COUNTER.0.get(), 0, 0, SeqCst, SeqCst) };
    println!("{hit:x} {miss:x} {:x} {counter:x} {}", unsafe { *slot.0.get() }, cfg!(target_feature = "cmpxchg16b"));
}
"#,
    )
    .unwrap();
    for (cpu, cfg) in [("x86-64", false), ("x86-64-v3", true)] {
        let bin = dir.join(format!("cmpxchg16b-{cpu}"));
        let out = rustc()
            .arg(format!("-Zcodegen-backend={}", plugin.display()))
            .args(["--edition=2024", "-O"])
            .arg(format!("-Ctarget-cpu={cpu}"))
            .arg("-o")
            .arg(&bin)
            .arg(&src)
            .output()
            .unwrap();
        assert!(out.status.success(), "{cpu}: {}", String::from_utf8_lossy(&out.stderr));
        let run = Command::new(&bin).output().unwrap();
        assert!(run.status.success(), "{cpu}: {}", String::from_utf8_lossy(&run.stderr));
        let max = u128::MAX - 1;
        let counter = (80_000u128 << 64) + 80_000;
        assert_eq!(String::from_utf8_lossy(&run.stdout).trim(), format!("7 {max:x} {max:x} {counter:x} {cfg}"), "{cpu}");
    }
    let _ = std::fs::remove_dir_all(&dir);
}

/// `mem::swap` and `typed_swap_nonoverlapping` swap what LLVM's build
/// swaps at every level, for values in registers and in memory: ZSTs,
/// integers and floats of every width, arrays below and above the 64-byte
/// inline copy, packed values at odd addresses, `MaybeUninit`, vectors,
/// over-aligned and owning values, and a value swapped with itself. At
/// -O0 no call to the intrinsic's fallback body is left.
#[test]
fn typed_swap_matches_llvm() {
    let Some(plugin) = plugin() else { return };
    let dir = scratch("typed-swap");
    let src = dir.join("typed_swap.rs");
    std::fs::write(
        &src,
        r#"
#![feature(core_intrinsics, portable_simd)]
#![allow(internal_features)]
use std::fmt::Debug;
use std::hint::black_box;
use std::intrinsics::typed_swap_nonoverlapping;
use std::mem::{MaybeUninit, swap};
use std::num::NonZeroU32;
use std::simd::u32x4;

#[derive(Debug, Clone, Copy, PartialEq)]
struct Zst;

#[derive(Debug, Clone, Copy, PartialEq)]
struct Pair {
    a: u8,
    b: u32,
}

#[repr(C, packed)]
#[derive(Clone, Copy)]
struct Packed {
    a: u8,
    b: u32,
    c: u16,
}

#[repr(C, packed)]
#[derive(Clone, Copy)]
struct PackedU64(u64);

#[repr(align(32))]
#[derive(Debug, Clone, Copy, PartialEq)]
struct Aligned([u64; 3]);

#[derive(Debug, Clone, Copy, PartialEq)]
enum Shape {
    Dot,
    Line(u16),
    Box(u64, u8),
}

/// Swaps `a` and `b` with `mem::swap` and the intrinsic, then swaps the
/// result with itself.
#[inline(never)]
fn check<T: Copy + Debug + PartialEq>(name: &str, a: T, b: T, self_swap: bool) {
    let (mut x, mut y) = black_box((a, b));
    swap(&mut x, &mut y);
    assert!(x == b && y == a, "{name}");
    println!("{name}: {x:?} {y:?}");
    unsafe { typed_swap_nonoverlapping(&raw mut x, &raw mut y) };
    assert!(x == a && y == b, "{name}");
    if self_swap {
        let p = black_box(&raw mut x);
        unsafe { typed_swap_nonoverlapping(p, p) };
        assert!(x == a, "{name}");
    }
    println!("{name}: {x:?} {y:?}");
}

/// The ub_checks of the fallback body reject `x == y` for values in memory
/// in an optimized build with debug assertions, LLVM's and Forge's alike.
const MEM_SELF_SWAP: bool = !cfg!(debug_checks);

fn main() {
    check("zst", Zst, Zst, true);
    check("unit", (), (), true);
    check("bool", true, false, true);
    check("u8", 1u8, 0xfe, true);
    check("u16", 0x1234u16, 0xfedc, true);
    check("u32", 0x1234_5678u32, 0x9abc_def0, true);
    check("u64", 0x0123_4567_89ab_cdefu64, !0x0123_4567_89ab_cdef, true);
    check("u128", 0x0123_4567_89ab_cdef_0011_2233_4455_6677u128, u128::MAX - 7, true);
    check("i128", i128::MIN + 3, -42i128, true);
    check("f32", 1.5f32, -0.0, true);
    check("f64", std::f64::consts::PI, f64::NEG_INFINITY, true);
    check("char", 'é', '\u{10ffff}', true);
    check("nonzero", NonZeroU32::new(7), None, true);
    check("str", "left", "right side", true);
    check("pair", Pair { a: 1, b: 0xdead_beef }, Pair { a: 0xff, b: 2 }, true);
    check("tuple", (1u64, 2u64), (u64::MAX, 0), true);
    check("simd", u32x4::from_array([1, 2, 3, 4]), u32x4::splat(9), true);
    check("enum", Shape::Line(7), Shape::Box(u64::MAX, 3), MEM_SELF_SWAP);
    check("enum-dot", Shape::Dot, Shape::Box(5, 6), MEM_SELF_SWAP);
    check("u8x3", [1u8, 2, 3], [7, 8, 9], MEM_SELF_SWAP);
    check("u8x24", std::array::from_fn::<u8, 24, _>(|i| i as u8), [0xa5; 24], MEM_SELF_SWAP);
    check("u64x16", std::array::from_fn::<u64, 16, _>(|i| i as u64 * 0x0101_0101), [!0; 16], MEM_SELF_SWAP);
    check("u8x200", [3u8; 200], [250u8; 200], MEM_SELF_SWAP);
    check("aligned", Aligned([1, 2, 3]), Aligned([4, 5, 6]), MEM_SELF_SWAP);

    // Owning values.
    let (mut s, mut t) = black_box((String::from("first"), String::from("second string")));
    swap(&mut s, &mut t);
    let (mut v, mut w) = black_box((vec![1u64, 2, 3], Box::new([9u16; 5])));
    let mut v2 = vec![7u64];
    swap(&mut v, &mut v2);
    let mut w2 = Box::new([1u16; 5]);
    swap(&mut w, &mut w2);
    println!("owned: {s} {t} {v:?} {v2:?} {w:?} {w2:?}");

    // Packed values at odd addresses (alignment 1).
    let mut buf = [0u8; 48];
    let base = buf.as_mut_ptr();
    unsafe {
        let (p, q) = (base.add(1).cast::<Packed>(), base.add(9).cast::<Packed>());
        p.write(Packed { a: 0x11, b: 0x2233_4455, c: 0x6677 });
        q.write(Packed { a: 0x88, b: 0x99aa_bbcc, c: 0xddee });
        swap(&mut *black_box(p), &mut *black_box(q));
        let (r, u) = (base.add(19).cast::<PackedU64>(), base.add(29).cast::<PackedU64>());
        r.write(PackedU64(0x0102_0304_0506_0708));
        u.write(PackedU64(0xf0e0_d0c0_b0a0_9080));
        swap(&mut *black_box(r), &mut *black_box(u));
        if MEM_SELF_SWAP {
            typed_swap_nonoverlapping(black_box(r), black_box(r));
        }
        let x = p.read();
        let (a, b, c) = (x.a, x.b, x.c);
        println!("packed: {a:x} {b:x} {c:x} {:x}", { r.read().0 });
    }
    println!("bytes: {buf:?}");

    // MaybeUninit: only the initialized bytes move with meaning.
    let mut a = MaybeUninit::new(0x1122_3344_5566_7788u64);
    let mut b = MaybeUninit::<u64>::uninit();
    swap(black_box(&mut a), black_box(&mut b));
    println!("maybeuninit u64: {:x}", unsafe { b.assume_init() });
    let mut c = MaybeUninit::<[u8; 24]>::uninit();
    unsafe { c.as_mut_ptr().cast::<u8>().write_bytes(0x5a, 10) };
    let mut d = MaybeUninit::new([0x33u8; 24]);
    swap(black_box(&mut c), black_box(&mut d));
    let head = unsafe { std::slice::from_raw_parts(d.as_ptr().cast::<u8>(), 10) };
    println!("maybeuninit [u8; 24]: {head:?} {:?}", unsafe { c.assume_init() });
    let mut e = MaybeUninit::new(Pair { a: 3, b: 4 });
    let mut f = MaybeUninit::new(Pair { a: 5, b: 6 });
    swap(black_box(&mut e), black_box(&mut f));
    println!("maybeuninit pair: {:?} {:?}", unsafe { e.assume_init() }, unsafe { f.assume_init() });
}
"#,
    )
    .unwrap();
    let configs: [(&str, &[&str]); 5] = [
        ("O0", &["-Copt-level=0"]),
        ("O1", &["-Copt-level=1"]),
        ("O2", &["-Copt-level=2"]),
        ("O3", &["-Copt-level=3"]),
        ("O2-debug", &["-Copt-level=2", "-Cdebug-assertions=on", "--cfg=debug_checks"]),
    ];
    for (name, flags) in configs {
        let run = |forge: bool| {
            let exe = dir.join(format!("{}-{name}{}", if forge { "forge" } else { "llvm" }, std::env::consts::EXE_SUFFIX));
            let mut cmd = rustc();
            if forge {
                cmd.arg(format!("-Zcodegen-backend={}", plugin.display()));
            }
            let out = cmd.arg("--edition=2024").args(flags).arg(&src).arg("-o").arg(&exe).output().unwrap();
            assert!(out.status.success(), "forge: {forge}, {name}:\n{}", String::from_utf8_lossy(&out.stderr));
            let out = Command::new(&exe).output().unwrap();
            assert!(out.status.success(), "{}: {}", exe.display(), String::from_utf8_lossy(&out.stderr));
            String::from_utf8(out.stdout).unwrap()
        };
        let (llvm, forge) = (run(false), run(true));
        assert!(llvm.contains("maybeuninit pair"), "{name}: {llvm}");
        assert_eq!(forge, llvm, "{name}");
    }
    // The fallback body's ub_checks run where LLVM's build runs them: for a
    // value in memory swapped with itself, at -O2 with debug assertions,
    // and not at -O0, where the swap is lowered in place.
    let overlap = dir.join("overlap.rs");
    std::fs::write(
        &overlap,
        r#"
#![feature(core_intrinsics)]
#![allow(internal_features)]
fn main() {
    let mut a = std::hint::black_box([1u8, 2, 3]);
    let p = std::hint::black_box(&raw mut a);
    unsafe { std::intrinsics::typed_swap_nonoverlapping(p, p) };
    println!("{a:?}");
}
"#,
    )
    .unwrap();
    for (opt, checked) in [("0", false), ("2", true)] {
        for forge in [false, true] {
            let exe = dir.join(format!("overlap-{}-{opt}{}", if forge { "forge" } else { "llvm" }, std::env::consts::EXE_SUFFIX));
            let mut cmd = rustc();
            if forge {
                cmd.arg(format!("-Zcodegen-backend={}", plugin.display()));
            }
            let out = cmd
                .args(["--edition=2024", &format!("-Copt-level={opt}"), "-Cdebug-assertions=on"])
                .arg(&overlap)
                .arg("-o")
                .arg(&exe)
                .output()
                .unwrap();
            assert!(out.status.success(), "forge: {forge}, -O{opt}:\n{}", String::from_utf8_lossy(&out.stderr));
            let out = Command::new(&exe).output().unwrap();
            let stderr = String::from_utf8_lossy(&out.stderr);
            if checked {
                assert!(!out.status.success(), "forge: {forge}, -O{opt}: the overlap went unchecked");
                assert!(stderr.contains("ptr::swap_nonoverlapping requires"), "forge: {forge}, -O{opt}: {stderr}");
            } else {
                assert!(out.status.success(), "forge: {forge}, -O{opt}: {stderr}");
                assert_eq!(String::from_utf8_lossy(&out.stdout), "[1, 2, 3]\n", "forge: {forge}, -O{opt}");
            }
        }
    }
    // -O0 lowers every swap in place: no call to the fallback body.
    let out = rustc()
        .arg(format!("-Zcodegen-backend={}", plugin.display()))
        .args(["--edition=2024", "-Copt-level=0", "-Ccodegen-units=1", "--emit=llvm-ir", "--crate-name=typed_swap"])
        .arg("--out-dir")
        .arg(&dir)
        .arg(&src)
        .output()
        .unwrap();
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
    let ir = std::fs::read_to_string(dir.join("typed_swap.ll")).unwrap();
    assert!(ir.contains("4core3mem4swap"), "no `mem::swap` in the IR");
    // rustc still hands over the fallback bodies, which the linker drops
    // unreferenced: only their definitions may name them.
    let calls: Vec<_> =
        ir.lines().filter(|l| l.contains("typed_swap_nonoverlapping") && !l.starts_with("func @")).collect();
    assert!(calls.is_empty(), "calls to the fallback body at -O0: {calls:#?}");
    let _ = std::fs::remove_dir_all(&dir);
}

/// Over-aligned locals are native stack slots: a pure `#[repr(C, align(32))]`
/// local is promoted away, and escaped `align(64)` locals stay aligned with a
/// realigned frame instead of a dynamically rounded pointer.
#[test]
fn over_aligned_locals_match_llvm_and_promote() {
    let Some(plugin) = plugin() else { return };
    let dir = scratch("over-aligned");
    let src = dir.join("over_aligned.rs");
    std::fs::write(
        &src,
        r#"
use std::hint::black_box;

#[repr(C, align(32))]
#[derive(Copy, Clone)]
struct A32 {
    lo: [u64; 2],
    hi: [u64; 2],
}

#[repr(C, align(64))]
#[derive(Copy, Clone)]
struct A64 {
    a: [u64; 4],
    b: [u64; 4],
}

#[inline(never)]
fn promoted32(seed: u64) -> u64 {
    let mut s = A32 { lo: [seed, seed.wrapping_mul(3)], hi: [seed ^ 7, seed.wrapping_add(1)] };
    let p = &mut s;
    p.lo[0] = p.hi[1].wrapping_add(7);
    p.hi[1] ^= p.lo[1];
    s.lo[0] ^ s.lo[1] ^ s.hi[0] ^ s.hi[1]
}

#[inline(never)]
extern "C" fn touch32(p: *mut A32) -> u64 {
    assert_eq!(p as usize % 32, 0);
    unsafe {
        (*p).lo[0] = (*p).lo[0].wrapping_add((*p).hi[1]);
        (*p).lo[1] ^= (*p).hi[0];
        (*p).hi[1]
    }
}

#[inline(never)]
fn local32(seed: u64) -> u64 {
    let mut s = A32 { lo: [seed, seed.wrapping_mul(5)], hi: [seed ^ 11, seed.wrapping_add(3)] };
    let r = touch32(&mut s);
    r ^ s.lo[0] ^ s.lo[1] ^ s.hi[0] ^ s.hi[1]
}

#[inline(never)]
fn escaped64(seed: u64) -> usize {
    let mut s = A64 { a: [seed; 4], b: [seed.wrapping_mul(3); 4] };
    s.a[0] = s.b[1].wrapping_add(7);
    let p = &mut s;
    p.a[1] ^= p.b[2];
    black_box(p) as *mut A64 as usize
}

fn main() {
    let x = black_box(0x1234_5678_9abc_def0u64);
    let p = escaped64(x);
    assert_eq!(p % 64, 0);
    println!("{} {} {}", promoted32(x), local32(x), p % 64);
}
"#,
    )
    .unwrap();
    for opt in ["0", "2"] {
        let run = |forge: bool| {
            let exe = dir.join(format!("{}-{opt}{}", if forge { "forge" } else { "llvm" }, std::env::consts::EXE_SUFFIX));
            let mut cmd = rustc();
            if forge {
                cmd.arg(format!("-Zcodegen-backend={}", plugin.display()));
            }
            let out = cmd
                .args(["--edition=2021", &format!("-Copt-level={opt}")])
                .arg(&src)
                .arg("-o")
                .arg(&exe)
                .output()
                .unwrap();
            assert!(out.status.success(), "forge: {forge}, -O{opt}:\n{}", String::from_utf8_lossy(&out.stderr));
            let out = Command::new(&exe).output().unwrap();
            assert!(out.status.success(), "{}: {}", exe.display(), String::from_utf8_lossy(&out.stderr));
            String::from_utf8(out.stdout).unwrap()
        };
        assert_eq!(run(true), run(false), "-O{opt}");
    }
    if cfg!(target_arch = "aarch64") {
        let obj = dir.join("over_aligned.o");
        let out = rustc()
            .arg(format!("-Zcodegen-backend={}", plugin.display()))
            .args(["--edition=2021", "-Copt-level=2", "--emit=obj"])
            .arg(&src)
            .arg("-o")
            .arg(&obj)
            .output()
            .unwrap();
        assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
        if let Ok(out) = Command::new("objdump").args(["-d", "--no-show-raw-insn"]).arg(&obj).output()
            && out.status.success()
        {
            let asm = String::from_utf8_lossy(&out.stdout);
            let func = |name: &str| {
                let mut body = String::new();
                let mut in_fn = false;
                for line in asm.lines() {
                    if line.ends_with(">:") {
                        in_fn = line.contains(name);
                    } else if in_fn {
                        body.push_str(line);
                        body.push('\n');
                    }
                }
                body
            };
            let promoted = func("promoted32");
            assert!(!promoted.is_empty(), "no promoted32:\n{asm}");
            assert!(
                !promoted.split(|c: char| !c.is_ascii_alphanumeric()).any(|t| t == "sp" || t == "and"),
                "promoted32 still has a frame or realignment:\n{promoted}"
            );
            for name in ["local32", "escaped64"] {
                let body = func(name);
                let body = body.split_whitespace().collect::<Vec<_>>().join(" ");
                assert!(body.contains("and sp,"), "{name} did not realign sp natively:\n{body}");
                assert!(!body.contains("and x"), "{name} still rounds a slot pointer at run time:\n{body}");
            }
        }
    }
    let _ = std::fs::remove_dir_all(&dir);
}

/// The iterator of `str::split(char)` and `lines()` lives in registers: the
/// `memcmp` of its needle folds only after the last `sroa` before the loop
/// transforms, and its slot is promoted by the one after them. Same results
/// as LLVM's build.
#[test]
fn str_split_iterators_are_promoted_and_match_llvm() {
    let Some(plugin) = plugin() else { return };
    let dir = scratch("split-promoted");
    let src = dir.join("split_promoted.rs");
    std::fs::write(
        &src,
        r#"
#[inline(never)]
fn split_parse(text: &str) -> i64 {
    text.split(',').map(|s| s.parse::<i64>().unwrap()).sum()
}

#[inline(never)]
fn split_count(text: &str) -> usize {
    text.split(',').count()
}

#[inline(never)]
fn lines_len(text: &str) -> usize {
    text.lines().map(|l| l.len()).sum()
}

fn main() {
    let numbers = (0..200i64).map(|i| (i * i * 7919 - 100_000).to_string()).collect::<Vec<_>>().join(",");
    println!("{}", split_parse(&numbers));
    for text in ["", ",", "a", ",a,,b,", "no comma in sixteen or more bytes", &numbers, "\u{e9},\u{20ac},\u{1f600}"] {
        println!("{}", split_count(text));
    }
    for text in ["", "\n", "a\r\nb\n\nc", "one\ntwo\r\n", &numbers.replace(',', "\n")] {
        println!("{}", lines_len(text));
    }
}
"#,
    )
    .unwrap();
    let build = |forge: bool, emit: &str, out: &Path| {
        let mut cmd = rustc();
        if forge {
            cmd.arg(format!("-Zcodegen-backend={}", plugin.display()));
        }
        let res = cmd
            .args(["--edition=2021", "-Copt-level=3", "-Ccodegen-units=1", "-Cpanic=abort", emit])
            .arg(&src)
            .arg("-o")
            .arg(out)
            .output()
            .unwrap();
        assert!(res.status.success(), "forge: {forge}, {emit}:\n{}", String::from_utf8_lossy(&res.stderr));
    };
    let run = |forge: bool| {
        let exe = dir.join(format!("{}{}", if forge { "forge" } else { "llvm" }, std::env::consts::EXE_SUFFIX));
        build(forge, "--emit=link", &exe);
        let out = Command::new(&exe).output().unwrap();
        assert!(out.status.success(), "{}: {}", exe.display(), String::from_utf8_lossy(&out.stderr));
        String::from_utf8(out.stdout).unwrap()
    };
    assert_eq!(run(true), run(false));
    if cfg!(target_arch = "aarch64") {
        let obj = dir.join("split_promoted.o");
        build(true, "--emit=obj", &obj);
        if let Ok(out) = Command::new("objdump").args(["-d", "--no-show-raw-insn"]).arg(&obj).output()
            && out.status.success()
        {
            let asm = String::from_utf8_lossy(&out.stdout);
            for name in ["split_parse", "split_count", "lines_len"] {
                let body: Vec<&str> = asm
                    .lines()
                    .skip_while(|l| !(l.ends_with(">:") && l.contains(name)))
                    .skip(1)
                    .take_while(|l| !l.ends_with(">:"))
                    .collect();
                assert!(!body.is_empty(), "no {name}:\n{asm}");
                // The frame's own register saves are pairs at both ends.
                let refs = body.iter().filter(|l| l.contains("[sp") || l.contains("[x29")).count();
                assert!(refs <= 16, "{name} keeps its iterator on the stack ({refs} accesses):\n{}", body.join("\n"));
            }
        }
    }
    let _ = std::fs::remove_dir_all(&dir);
}

/// `f32::clamp` / `f64::clamp`, the hand-written selects they become
/// (`if x < y { x } else { y }` and the like), and the oscillator loop of
/// #1248 give LLVM's bits at every level, natively and, on an Apple silicon
/// Mac, as x86-64 under Rosetta 2 (where they are `minss`/`maxss`): NaNs of
/// either sign with their payloads (a signaling one included) come back
/// unchanged, `(-0.0).clamp(0.0, 1.0)` is `-0.0`, and bounds out of order or
/// NaN panic with the same message.
#[test]
fn float_clamp_and_min_max_selects_match_llvm() {
    let Some(plugin) = plugin() else { return };
    let dir = scratch("float-clamp");
    let src = dir.join("float_clamp.rs");
    std::fs::write(
        &src,
        r#"
use std::hint::black_box;

#[inline(never)]
fn clamp32(x: f32, lo: f32, hi: f32) -> f32 {
    x.clamp(lo, hi)
}
#[inline(never)]
fn clamp64(x: f64, lo: f64, hi: f64) -> f64 {
    x.clamp(lo, hi)
}
#[inline(never)]
fn cutoff(x: f32) -> f32 {
    x.clamp(20.0, 48_000.0 * 0.45)
}
#[inline(never)]
fn unit(x: f64) -> f64 {
    x.clamp(0.0, 1.0)
}
#[inline(never)]
fn zeros(x: f32) -> f32 {
    x.clamp(-0.0, 0.0)
}
#[inline(never)] fn lt_xy32(x: f32, y: f32) -> f32 { if x < y { x } else { y } }
#[inline(never)] fn lt_yx32(x: f32, y: f32) -> f32 { if x < y { y } else { x } }
#[inline(never)] fn gt_xy32(x: f32, y: f32) -> f32 { if x > y { x } else { y } }
#[inline(never)] fn gt_yx32(x: f32, y: f32) -> f32 { if x > y { y } else { x } }
#[inline(never)] fn le_xy32(x: f32, y: f32) -> f32 { if x <= y { x } else { y } }
#[inline(never)] fn ge_yx32(x: f32, y: f32) -> f32 { if x >= y { y } else { x } }
#[inline(never)] fn lt_xy64(x: f64, y: f64) -> f64 { if x < y { x } else { y } }
#[inline(never)] fn lt_yx64(x: f64, y: f64) -> f64 { if x < y { y } else { x } }
#[inline(never)] fn gt_xy64(x: f64, y: f64) -> f64 { if x > y { x } else { y } }
#[inline(never)] fn gt_yx64(x: f64, y: f64) -> f64 { if x > y { y } else { x } }
#[inline(never)] fn le_xy64(x: f64, y: f64) -> f64 { if x <= y { x } else { y } }
#[inline(never)] fn ge_yx64(x: f64, y: f64) -> f64 { if x >= y { y } else { x } }

const SR: f32 = 48_000.0;

pub struct Voice { phase: [f32; 2], ic1: [f32; 2], ic2: [f32; 2], env: f32 }

fn blep(t: f32, dt: f32) -> f32 {
    if t < dt { let t = t / dt; t + t - t * t - 1.0 }
    else if t > 1.0 - dt { let t = (t - 1.0) / dt; t * t + t + t + 1.0 }
    else { 0.0 }
}

#[inline(never)]
pub fn voice(v: &mut Voice, freqs: [f32; 2], cutoff: f32, k: f32, out: &mut [f32]) {
    for o in out.iter_mut() {
        v.env -= v.env * 1e-4;
        let env = v.env;
        let mut s = [0.0f32; 2];
        for ((p, f), (x, (ic1, ic2))) in
            v.phase.iter_mut().zip(freqs).zip(s.iter_mut().zip(v.ic1.iter_mut().zip(v.ic2.iter_mut())))
        {
            let dt = f / SR;
            let saw = 2.0 * *p - 1.0 - blep(*p, dt);
            *p = (*p + dt).fract();
            let fc = (cutoff * (1.0 + env * 4.0)).clamp(20.0, SR * 0.45);
            let g = (std::f32::consts::PI * fc / SR).tan();
            let a1 = 1.0 / (1.0 + g * (g + k));
            let (a2, a3) = (g * a1, g * g * a1);
            let v3 = saw - *ic2;
            let v1 = a1 * *ic1 + a2 * v3;
            let v2 = *ic2 + a2 * *ic1 + a3 * v3;
            *ic1 = 2.0 * v1 - *ic1;
            *ic2 = 2.0 * v2 - *ic2;
            *x = v2;
        }
        *o += s[0] * 0.7 + s[1] * 0.3;
    }
}

fn panics(f: impl FnOnce() + std::panic::UnwindSafe) -> String {
    match std::panic::catch_unwind(f) {
        Ok(()) => "no panic".into(),
        Err(e) => e.downcast_ref::<&str>().map(|s| s.to_string()).or_else(|| e.downcast_ref::<String>().cloned()).unwrap_or_default(),
    }
}

fn main() {
    let g32: Vec<f32> = [0.0f32, -0.0, 1.0, -1.0, 0.5, 20.0, 19.999998, 21600.0, 21600.002, 3.4e38, -2.5, 1e-45, -1e-45,
        f32::MIN_POSITIVE, f32::INFINITY, f32::NEG_INFINITY]
        .into_iter()
        .chain([0x7fc0_0000u32, 0xffc0_0000, 0x7fc0_1234, 0x7f80_0001, 0xff80_0042].map(f32::from_bits))
        .collect();
    let g64: Vec<f64> = [0.0f64, -0.0, 1.0, -1.0, 0.5, 20.0, 1e300, -2.5, 5e-324, -5e-324, f64::MIN_POSITIVE,
        f64::INFINITY, f64::NEG_INFINITY]
        .into_iter()
        .chain([0x7ff8_0000_0000_0000u64, 0xfff8_0000_0000_0000, 0x7ff8_0000_0000_1234, 0x7ff0_0000_0000_0001].map(f64::from_bits))
        .collect();
    let b32 = [(20.0f32, 21600.0f32), (0.0, 1.0), (-0.0, 0.0), (0.0, -0.0), (-0.0, -0.0), (1.0, 1.0),
        (f32::NEG_INFINITY, f32::INFINITY), (-1.0, 0.0)];
    let b64 = [(20.0f64, 21600.0f64), (0.0, 1.0), (-0.0, 0.0), (0.0, -0.0), (1.0, 1.0), (f64::NEG_INFINITY, f64::INFINITY)];
    for &x in &g32 {
        let mut line = format!("{:08x}:", x.to_bits());
        for &(lo, hi) in &b32 {
            line += &format!(" {:08x}", clamp32(black_box(x), black_box(lo), black_box(hi)).to_bits());
        }
        line += &format!(" | {:08x} {:08x}", cutoff(black_box(x)).to_bits(), zeros(black_box(x)).to_bits());
        for &y in &g32 {
            let (x, y) = (black_box(x), black_box(y));
            line += &format!(" {:x},{:x},{:x},{:x},{:x},{:x}", lt_xy32(x, y).to_bits(), lt_yx32(x, y).to_bits(),
                gt_xy32(x, y).to_bits(), gt_yx32(x, y).to_bits(), le_xy32(x, y).to_bits(), ge_yx32(x, y).to_bits());
        }
        println!("{line}");
    }
    for &x in &g64 {
        let mut line = format!("{:016x}:", x.to_bits());
        for &(lo, hi) in &b64 {
            line += &format!(" {:016x}", clamp64(black_box(x), black_box(lo), black_box(hi)).to_bits());
        }
        line += &format!(" | {:016x}", unit(black_box(x)).to_bits());
        for &y in &g64 {
            let (x, y) = (black_box(x), black_box(y));
            line += &format!(" {:x},{:x},{:x},{:x},{:x},{:x}", lt_xy64(x, y).to_bits(), lt_yx64(x, y).to_bits(),
                gt_xy64(x, y).to_bits(), gt_yx64(x, y).to_bits(), le_xy64(x, y).to_bits(), ge_yx64(x, y).to_bits());
        }
        println!("{line}");
    }
    std::panic::set_hook(Box::new(|_| {}));
    for (lo, hi) in [(1.0f32, 0.0f32), (f32::NAN, 1.0), (0.0, f32::NAN), (0.0, -1.0)] {
        println!("clamp32({lo}, {hi}): {}", panics(move || { black_box(clamp32(black_box(0.5), black_box(lo), black_box(hi))); }));
    }
    for (lo, hi) in [(1.0f64, 0.0f64), (f64::NAN, 1.0), (0.0, f64::NAN)] {
        println!("clamp64({lo}, {hi}): {}", panics(move || { black_box(clamp64(black_box(0.5), black_box(lo), black_box(hi))); }));
    }
    let mut v = Voice { phase: [0.1, 0.7], ic1: [0.0; 2], ic2: [0.0; 2], env: 1.0 };
    let mut out = vec![0.0f32; 512];
    for _ in 0..4 {
        voice(black_box(&mut v), black_box([220.0, 330.5]), black_box(1200.0), black_box(0.5), black_box(&mut out));
    }
    let sum: u64 = out.iter().map(|x| u64::from(x.to_bits())).fold(0, |a, b| a.wrapping_mul(31).wrapping_add(b));
    println!("voice: {sum:x} {:x} {:x}", v.ic1[0].to_bits(), v.ic2[1].to_bits());
}
"#,
    )
    .unwrap();
    let host = rustc().arg("-vV").output().unwrap();
    let host = String::from_utf8_lossy(&host.stdout).lines().find_map(|l| l.strip_prefix("host: ").map(str::to_owned)).unwrap();
    let mut targets = vec![host];
    if cfg!(all(target_os = "macos", target_arch = "aarch64")) && rosetta_target() {
        targets.push("x86_64-apple-darwin".into());
    }
    for target in &targets {
        for opt in ["0", "1", "2", "3"] {
            let run = |forge: bool| {
                let exe = dir.join(format!("{}-{target}-{opt}{}", if forge { "forge" } else { "llvm" }, std::env::consts::EXE_SUFFIX));
                let mut cmd = rustc();
                if forge {
                    cmd.arg(format!("-Zcodegen-backend={}", plugin.display()));
                }
                let out = cmd
                    .args(["--edition=2021", &format!("-Copt-level={opt}"), "--target", target])
                    .arg(&src)
                    .arg("-o")
                    .arg(&exe)
                    .output()
                    .unwrap();
                assert!(out.status.success(), "forge: {forge}, {target} -O{opt}:\n{}", String::from_utf8_lossy(&out.stderr));
                let out = Command::new(&exe).output().unwrap();
                assert!(out.status.success(), "{}: {}", exe.display(), String::from_utf8_lossy(&out.stderr));
                String::from_utf8(out.stdout).unwrap()
            };
            let (llvm, forge) = (run(false), run(true));
            assert!(llvm.contains("min > max, or either was NaN"), "{target} -O{opt}: {llvm}");
            assert!(llvm.contains("voice: "), "{target} -O{opt}: {llvm}");
            for (l, f) in llvm.lines().zip(forge.lines()) {
                assert_eq!(f, l, "{target} -O{opt}");
            }
            assert_eq!(forge.lines().count(), llvm.lines().count(), "{target} -O{opt}");
        }
    }
    let _ = std::fs::remove_dir_all(&dir);
}

/// `core::arch::aarch64::vxarq_u64` (plus `veor3q_u64`, `vrax1q_u64`,
/// `vbcaxq_u64`) compiles without LLVM fallback, emits native `xar`, and
/// matches LLVM bit-for-bit across all lanes and edge immediates.
#[cfg(target_arch = "aarch64")]
#[test]
fn aarch64_sha3_xar_matches_llvm() {
    let Some(plugin) = plugin() else { return };
    let dir = scratch("aarch64-sha3-xar");
    let src = dir.join("main.rs");
    std::fs::write(
        &src,
        r#"
use core::arch::aarch64::{uint64x2_t, vbcaxq_u64, veor3q_u64, vld1q_u64, vrax1q_u64, vst1q_u64, vxarq_u64};
use std::hint::black_box;

#[inline(never)]
#[target_feature(enable = "sha3")]
unsafe fn xar_all(a: [u64; 2], b: [u64; 2], c: [u64; 2]) -> [[u64; 2]; 8] {
    let va: uint64x2_t = unsafe { vld1q_u64(a.as_ptr()) };
    let vb: uint64x2_t = unsafe { vld1q_u64(b.as_ptr()) };
    let vc: uint64x2_t = unsafe { vld1q_u64(c.as_ptr()) };
    let res = [
        vxarq_u64::<0>(va, vb),
        vxarq_u64::<1>(va, vb),
        vxarq_u64::<7>(va, vb),
        vxarq_u64::<32>(va, vb),
        vxarq_u64::<63>(va, vb),
        veor3q_u64(va, vb, vc),
        vrax1q_u64(va, vb),
        vbcaxq_u64(va, vb, vc),
    ];
    let mut out = [[0u64; 2]; 8];
    for i in 0..8 {
        unsafe { vst1q_u64(out[i].as_mut_ptr(), res[i]) };
    }
    out
}

fn main() {
    let pairs = [
        ([0x0123_4567_89ab_cdef, 0xfedc_ba98_7654_3210], [0x5555_5555_5555_5555, 0xaaaa_aaaa_aaaa_aaaa], [0x0f0f_0f0f_f0f0_f0f0, 0x1357_9bdf_2468_ace0]),
        ([0x8000_0000_0000_0001, 0x0000_0000_0000_0000], [0x0000_0000_0000_0001, 0x8000_0000_0000_0000], [0xffff_ffff_ffff_ffff, 0xdead_beef_cafe_babe]),
        ([0xdead_beef_cafe_babe, 0x9e37_79b9_7f4a_7c15], [0xdead_beef_cafe_babe, 0x9e37_79b9_7f4a_7c15], [0x1234_5678_9abc_def0, 0x0fed_cba9_8765_4321]),
    ];
    for (a, b, c) in pairs {
        let out = unsafe { xar_all(black_box(a), black_box(b), black_box(c)) };
        for row in out {
            println!("{:016x} {:016x}", row[0], row[1]);
        }
    }
}
"#,
    )
    .unwrap();
    for opt in ["0", "2"] {
        let build = |forge: bool| {
            let exe = dir.join(format!("{}-{opt}", if forge { "forge" } else { "llvm" }));
            let mut cmd = rustc();
            if forge {
                cmd.arg(format!("-Zcodegen-backend={}", plugin.display()));
            }
            let out = cmd.args(["--edition=2024", &format!("-Copt-level={opt}")]).arg(&src).arg("-o").arg(&exe).output().unwrap();
            assert!(out.status.success(), "forge={forge} -O{opt}:\n{}", String::from_utf8_lossy(&out.stderr));
            exe
        };
        let llvm_exe = build(false);
        let forge_exe = build(true);
        // Verify Forge emitted native `xar` instructions for every immediate.
        let obj_path = dir.join(format!("forge-{opt}.o"));
        let obj_out = rustc()
            .arg(format!("-Zcodegen-backend={}", plugin.display()))
            .args(["--edition=2024", &format!("-Copt-level={opt}"), "--emit=obj"])
            .arg(&src)
            .arg("-o")
            .arg(&obj_path)
            .output()
            .unwrap();
        assert!(obj_out.status.success(), "obj -O{opt}:\n{}", String::from_utf8_lossy(&obj_out.stderr));
        let obj_bytes = std::fs::read(&obj_path).unwrap();
        let file = object::File::parse(obj_bytes.as_slice()).unwrap();
        let words: Vec<u32> = object::Object::sections(&file)
            .filter(|s| object::ObjectSection::kind(s) == object::SectionKind::Text)
            .flat_map(|s| {
                object::ObjectSection::data(&s)
                    .unwrap()
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|c| u32::from_le_bytes(*c))
                    .collect::<Vec<_>>()
            })
            .collect();
        for imm in [0u32, 1, 7, 32, 63] {
            let expected = 0xCE80_0000 | (imm << 10);
            assert!(
                words.iter().any(|&w| (w & 0xFFE0_FC00) == expected),
                "-O{opt}: expected native xar #{imm} ({expected:#x}) in emitted code"
            );
        }
        if std::arch::is_aarch64_feature_detected!("sha3") {
            let run = |exe: &Path| {
                let out = Command::new(exe).output().unwrap();
                assert!(out.status.success(), "{}: {}", exe.display(), String::from_utf8_lossy(&out.stderr));
                String::from_utf8(out.stdout).unwrap()
            };
            assert_eq!(run(&forge_exe), run(&llvm_exe), "-O{opt}");
        }
    }
    let _ = std::fs::remove_dir_all(&dir);
}

/// `_mm256_permutevar8x32_ps` (`llvm.x86.avx2.permps`, #1334) is one native
/// `vpermps`, not eight lane copies through the stack, with a run-time index
/// vector and with the constant one of `fearless_simd`'s `deinterleave_f32x8`.
/// It moves LLVM's bits at every level: NaN payloads (signaling ones
/// included), `-0.0`, subnormals and infinities come back unchanged, and each
/// index counts only its low three bits. Natively on an x86-64 host, and
/// under Rosetta 2 on an Apple silicon Mac.
#[test]
fn x86_avx2_permps_is_one_vpermps_and_matches_llvm() {
    let Some(plugin) = plugin() else { return };
    let host = rustc().arg("-vV").output().unwrap();
    let host = String::from_utf8_lossy(&host.stdout).lines().find_map(|l| l.strip_prefix("host: ").map(str::to_owned)).unwrap();
    let target = if host.starts_with("x86_64-") {
        host
    } else if cfg!(all(target_os = "macos", target_arch = "aarch64")) && rosetta_target() {
        "x86_64-apple-darwin".to_owned()
    } else {
        eprintln!("skipped: no x86-64 target runs here");
        return;
    };
    let dir = scratch("x86-permps");
    let src = dir.join("permps.rs");
    std::fs::write(
        &src,
        r#"
use std::arch::x86_64::*;
use std::hint::black_box;

#[unsafe(no_mangle)]
#[inline(never)]
#[target_feature(enable = "avx2")]
pub unsafe fn permute_lanes(src: &[u32; 8], idx: &[i32; 8]) -> [u32; 8] {
    unsafe {
        let r = _mm256_permutevar8x32_ps(_mm256_loadu_ps(src.as_ptr().cast()), _mm256_loadu_si256(idx.as_ptr().cast()));
        std::mem::transmute(r)
    }
}

#[unsafe(no_mangle)]
#[inline(never)]
#[target_feature(enable = "avx2")]
pub unsafe fn deinterleave(src: &[u32; 8]) -> [u32; 8] {
    unsafe {
        let idx = _mm256_setr_epi32(0, 2, 4, 6, 1, 3, 5, 7);
        std::mem::transmute(_mm256_permutevar8x32_ps(_mm256_loadu_ps(src.as_ptr().cast()), idx))
    }
}

fn main() {
    if !is_x86_feature_detected!("avx2") {
        println!("no avx2");
        return;
    }
    // Quiet and signaling NaNs of both signs with payloads, -0.0 and +0.0,
    // subnormals, infinities and ordinary values.
    let srcs: [[u32; 8]; 3] = [
        [0x7fc0_1234, 0xff80_0042, 0x8000_0000, 0x0000_0001, 0x3fc0_0000, 0xff80_0000, 0x7f80_0001, 0x0000_0000],
        [0xffc0_0000, 0x7fff_ffff, 0x8000_0001, 0x7f80_0000, 0xbf80_0000, 0x807f_ffff, 0xffbf_ffff, 0x0080_0000],
        [0x9e37_79b9, 0x3c6e_f372, 0xdaa6_6d2b, 0x78dd_e6e4, 0x1715_609d, 0xb54c_da56, 0x5384_540f, 0xf1bb_cdc8],
    ];
    // Only the low three bits of each index count.
    let idxs: [[i32; 8]; 5] = [
        [0, 1, 2, 3, 4, 5, 6, 7],
        [7, 6, 5, 4, 3, 2, 1, 0],
        [8, -1, 0x7fff_fff9, i32::MIN | 2, 0x13, -4, 0x1d, -2],
        [2, 10, -6, 0x0100_0002, 0x7fff_fffa, i32::MIN | 0x12, 0x22, 0x4000_0002],
        [5, 0, 7, 7, 1, 3, 6, 2],
    ];
    for src in &srcs {
        for idx in &idxs {
            let got = unsafe { permute_lanes(black_box(src), black_box(idx)) };
            let want: [u32; 8] = std::array::from_fn(|i| src[(idx[i] & 7) as usize]);
            assert_eq!(got, want, "permute_lanes({src:08x?}, {idx:x?})");
            println!("{got:08x?}");
        }
        let got = unsafe { deinterleave(black_box(src)) };
        assert_eq!(got, [0, 2, 4, 6, 1, 3, 5, 7].map(|i| src[i]), "deinterleave({src:08x?})");
        println!("{got:08x?}");
    }
}
"#,
    )
    .unwrap();
    let compile = |forge: bool, opt: &str, emit: &str, out: &Path| {
        let mut cmd = rustc();
        if forge {
            cmd.arg(format!("-Zcodegen-backend={}", plugin.display()));
        }
        let o = cmd
            .args(["--edition=2024", &format!("-Copt-level={opt}"), "-Ccodegen-units=1", "--target", &target])
            .arg(format!("--emit={emit}"))
            .arg(&src)
            .arg("-o")
            .arg(out)
            .output()
            .unwrap();
        assert!(o.status.success(), "forge: {forge}, -O{opt} --emit={emit}:\n{}", String::from_utf8_lossy(&o.stderr));
    };
    for opt in ["0", "1", "2", "3"] {
        let ir = dir.join(format!("permps-{opt}.ll"));
        compile(true, opt, "llvm-ir", &ir);
        let ir = std::fs::read_to_string(&ir).unwrap();
        assert!(ir.contains("call @__forge_x86_vpermps_256("), "-O{opt}: no native vpermps in the Forge IR:\n{ir}");

        // Each function that permutes holds `vpermps` and no lane copy.
        let obj = dir.join(format!("permps-{opt}.o"));
        compile(true, opt, "obj", &obj);
        match Command::new("objdump").args(["-d", "-M", "intel"]).arg(&obj).output() {
            Ok(o) if o.status.success() => {
                let asm = String::from_utf8_lossy(&o.stdout).to_ascii_lowercase();
                let mut funcs: Vec<(String, Vec<String>)> = Vec::new();
                for line in asm.lines() {
                    if let Some(name) = line.trim_end().strip_suffix(">:").and_then(|l| l.split_once('<')).map(|(_, n)| n) {
                        funcs.push((name.trim_start_matches('_').to_owned(), Vec::new()));
                    } else if let Some((_, insns)) = funcs.last_mut() {
                        insns.extend(line.split_whitespace().filter(|w| w.starts_with('v')).map(str::to_owned));
                    }
                }
                let permuting: Vec<_> = funcs
                    .iter()
                    .filter(|(n, _)| n == "permute_lanes" || n == "deinterleave" || n.contains("permutevar8x32_ps"))
                    .collect();
                assert!(!permuting.is_empty(), "-O{opt}: no permuting function in:\n{asm}");
                for (name, insns) in &permuting {
                    for lane in ["vmovss", "vinsertps", "vextractps", "vpermd"] {
                        assert!(!insns.iter().any(|m| m == lane), "-O{opt}: `{lane}` in {name}:\n{asm}");
                    }
                }
                let count = |name: &str| {
                    permuting.iter().filter(|(n, _)| opt == "0" || n == name).map(|(_, i)| i.iter().filter(|m| *m == "vpermps").count()).sum::<usize>()
                };
                for name in ["permute_lanes", "deinterleave"] {
                    assert!(count(name) >= 1, "-O{opt}: no vpermps for {name}:\n{asm}");
                }
            }
            _ => eprintln!("objdump unavailable: -O{opt} disassembly not checked"),
        }

        let run = |forge: bool| {
            let exe = dir.join(format!("{}-{opt}{}", if forge { "forge" } else { "llvm" }, std::env::consts::EXE_SUFFIX));
            compile(forge, opt, "link", &exe);
            let out = Command::new(&exe).env("ROSETTA_ADVERTISE_AVX", "1").output().unwrap();
            assert!(out.status.success(), "{}: {}", exe.display(), String::from_utf8_lossy(&out.stderr));
            String::from_utf8(out.stdout).unwrap()
        };
        let (llvm, forge) = (run(false), run(true));
        assert_eq!(forge, llvm, "-O{opt}");
        if llvm.trim() == "no avx2" {
            eprintln!("no AVX2 here: -O{opt} results not run");
        } else {
            assert_eq!(llvm.lines().count(), 18, "-O{opt}: {llvm}");
        }
    }
    let _ = std::fs::remove_dir_all(&dir);
}

/// Rust's masked AVX2 dword gather uses the native pseudo-op for every
/// legal scale. The same source also exercises the lane-wise fallback.
#[cfg(target_arch = "x86_64")]
#[test]
fn x86_avx2_gather_dd_is_native_and_preserves_masked_lanes() {
    let Some(plugin) = plugin() else { return };
    let dir = scratch("x86-avx2-gather-dd");
    let src = workspace_root().join("tests/interop/avx2_gather_dd.rs");
    for native in [true, false] {
        let compile = |emit: &str, out: &Path| {
            let output = rustc()
                .arg(format!("-Zcodegen-backend={}", plugin.display()))
                .env("FORGE_NO_V256", if native { "0" } else { "1" })
                .args(["--edition=2024", "-Copt-level=3", "-Ccodegen-units=1"])
                .arg(format!("--emit={emit}"))
                .arg(&src)
                .arg("-o")
                .arg(out)
                .output()
                .unwrap();
            assert!(output.status.success(), "native={native}, {emit}: {}", String::from_utf8_lossy(&output.stderr));
        };
        let ir = dir.join("gather.ll");
        compile("llvm-ir", &ir);
        let ir = std::fs::read_to_string(&ir).unwrap();
        for shift in 0..4 {
            assert_eq!(ir.contains(&format!("call @__forge_x86_vpgatherdd_256_{shift}(")), native, "scale shift {shift}");
        }

        let exe = dir.join(format!("gather{native}{}", std::env::consts::EXE_SUFFIX));
        compile("link", &exe);
        let output = Command::new(&exe).output().unwrap();
        assert!(output.status.success(), "native={native}: {}", String::from_utf8_lossy(&output.stderr));
        let stdout = String::from_utf8(output.stdout).unwrap();
        if stdout.trim() == "no avx2" {
            eprintln!("skipped gather execution: CPU does not advertise AVX2");
        } else {
            assert_eq!(stdout.trim(), "gather checks passed");
        }
    }
    let _ = std::fs::remove_dir_all(&dir);
}

/// All 16 AVX2 gather intrinsics (128- and 256-bit integer and floating-point)
/// lower to native `__forge_x86_v*gather*` pseudo-ops across every legal scale.
/// With `FORGE_NO_V256=1`, the 8 256-bit forms fall back to the lane-wise loop
/// while the 8 128-bit forms stay native.
#[cfg(target_arch = "x86_64")]
#[test]
fn x86_avx2_gather_all_forms_are_native_and_exact() {
    let Some(plugin) = plugin() else { return };
    let dir = scratch("x86-avx2-gather-all");
    let src = workspace_root().join("tests/interop/avx2_gather_all.rs");
    let ops_128 = [
        "vpgatherdd_128",
        "vpgatherdq_128",
        "vpgatherqd_128",
        "vpgatherqq_128",
        "vgatherdps_128",
        "vgatherdpd_128",
        "vgatherqps_128",
        "vgatherqpd_128",
    ];
    let ops_256 = [
        "vpgatherdd_256",
        "vpgatherdq_256",
        "vpgatherqd_256",
        "vpgatherqq_256",
        "vgatherdps_256",
        "vgatherdpd_256",
        "vgatherqps_256",
        "vgatherqpd_256",
    ];
    for allow_v256 in [true, false] {
        let compile = |emit: &str, out: &Path| {
            let output = rustc()
                .arg(format!("-Zcodegen-backend={}", plugin.display()))
                .env("FORGE_NO_V256", if allow_v256 { "0" } else { "1" })
                .args(["--edition=2024", "-Copt-level=3", "-Ccodegen-units=1"])
                .arg(format!("--emit={emit}"))
                .arg(&src)
                .arg("-o")
                .arg(out)
                .output()
                .unwrap();
            assert!(
                output.status.success(),
                "allow_v256={allow_v256}, {emit}: {}",
                String::from_utf8_lossy(&output.stderr)
            );
        };
        let ir_path = dir.join(format!("gather_all_{allow_v256}.ll"));
        compile("llvm-ir", &ir_path);
        let ir = std::fs::read_to_string(&ir_path).unwrap();
        for name in ops_128 {
            for shift in 0..4 {
                assert!(
                    ir.contains(&format!("call @__forge_x86_{name}_{shift}(")),
                    "allow_v256={allow_v256}: missing 128-bit native gather {name}_{shift}"
                );
            }
        }
        for name in ops_256 {
            for shift in 0..4 {
                assert_eq!(
                    ir.contains(&format!("call @__forge_x86_{name}_{shift}(")),
                    allow_v256,
                    "allow_v256={allow_v256}: 256-bit gather {name}_{shift}"
                );
            }
        }

        if allow_v256
            && let Some(objdump) = find_llvm_objdump()
        {
            let obj = dir.join("gather_all.o");
            compile("obj", &obj);
            let args: &[&str] = if objdump.file_name().is_some_and(|n| n.to_string_lossy().contains("llvm-objdump")) {
                &["-d", "--x86-asm-syntax=intel"]
            } else {
                &["-d", "-M", "intel"]
            };
            let dis = Command::new(&objdump).args(args).arg(&obj).output().unwrap();
            assert!(dis.status.success(), "objdump failed: {}", String::from_utf8_lossy(&dis.stderr));
            let text = String::from_utf8_lossy(&dis.stdout).to_ascii_lowercase();
            for mnemonic in [
                "vpgatherdd",
                "vpgatherdq",
                "vpgatherqd",
                "vpgatherqq",
                "vgatherdps",
                "vgatherdpd",
                "vgatherqps",
                "vgatherqpd",
            ] {
                let has_128 = text.lines().any(|l| l.contains(mnemonic) && l.contains("xmm") && !l.contains("ymm"));
                let has_256 = text.lines().any(|l| l.contains(mnemonic) && l.contains("ymm"));
                assert!(has_128, "disassembly missing 128-bit `{mnemonic}`");
                assert!(has_256, "disassembly missing 256-bit `{mnemonic}`");
            }
        }

        let exe = dir.join(format!("gather_all_{allow_v256}{}", std::env::consts::EXE_SUFFIX));
        compile("link", &exe);
        let output = Command::new(&exe).output().unwrap();
        assert!(output.status.success(), "allow_v256={allow_v256}: {}", String::from_utf8_lossy(&output.stderr));
        let stdout = String::from_utf8(output.stdout).unwrap();
        if stdout.trim() == "no avx2" {
            eprintln!("skipped gather execution: CPU does not advertise AVX2");
        } else {
            assert_eq!(stdout.trim(), "all 16 gather forms passed");
        }
    }
    let _ = std::fs::remove_dir_all(&dir);
}

/// The F16C conversions (#1556) are one instruction each in a function with
/// the feature, from `#[target_feature]` or from the target CPU: no helper
/// call, no lane copies and no stack slot. Without the feature a cast keeps
/// the software helper, and no F16C instruction appears.
#[test]
fn x86_f16c_conversions_are_in_line() {
    use object::{Object as _, ObjectSymbol as _};
    let Some(plugin) = plugin() else { return };
    let target = "x86_64-unknown-linux-gnu";
    if !target_has_std(target) {
        eprintln!("skipped: {target} sysroot not installed");
        return;
    }
    let Some(objdump) = find_llvm_objdump() else {
        eprintln!("skipped: llvm-objdump/objdump not found");
        return;
    };
    let dir = scratch("x86-f16c");
    let src = dir.join("f16c.rs");
    std::fs::write(
        &src,
        r#"
#![feature(core_intrinsics, repr_simd, f16)]
#![allow(internal_features)]
#![no_std]
use core::arch::x86_64::*;
use core::intrinsics::simd::{simd_cast, simd_shuffle};

#[repr(simd)]
#[derive(Copy, Clone)]
pub struct H<const N: usize>([f16; N]);
#[repr(simd)]
#[derive(Copy, Clone)]
pub struct F<const N: usize>([f32; N]);
#[repr(simd)]
struct Idx<const N: usize>([u32; N]);

macro_rules! f16c {
    ($(fn $name:ident($($arg:ident: $ty:ty),*) $(-> $ret:ty)? $body:block)*) => {$(
        #[unsafe(no_mangle)]
        #[inline(never)]
        #[target_feature(enable = "f16c")]
        pub unsafe fn $name($($arg: $ty),*) $(-> $ret)? { unsafe { $body } }
    )*};
}
f16c! {
    fn decode4(src: u64, out: &mut [f32; 4]) {
        _mm_storeu_ps(out.as_mut_ptr(), _mm_cvtph_ps(_mm_cvtsi64_si128(src as i64)))
    }
    fn decode4_mem(src: &[u16; 4], out: &mut [f32; 4]) {
        _mm_storeu_ps(out.as_mut_ptr(), _mm_cvtph_ps(_mm_loadl_epi64(src.as_ptr().cast())))
    }
    fn decode8(src: &[u16; 8], out: &mut [f32; 8]) {
        _mm256_storeu_ps(out.as_mut_ptr(), _mm256_cvtph_ps(_mm_loadu_si128(src.as_ptr().cast())))
    }
    fn encode4(src: &[f32; 4]) -> u64 {
        _mm_cvtsi128_si64(_mm_cvtps_ph::<_MM_FROUND_TO_NEAREST_INT>(_mm_loadu_ps(src.as_ptr()))) as u64
    }
    fn encode4_down(src: &[f32; 4]) -> u64 {
        _mm_cvtsi128_si64(_mm_cvtps_ph::<_MM_FROUND_TO_NEG_INF>(_mm_loadu_ps(src.as_ptr()))) as u64
    }
    fn encode4_up(src: &[f32; 4]) -> u64 {
        _mm_cvtsi128_si64(_mm_cvtps_ph::<_MM_FROUND_TO_POS_INF>(_mm_loadu_ps(src.as_ptr()))) as u64
    }
    fn encode4_zero(src: &[f32; 4]) -> u64 {
        _mm_cvtsi128_si64(_mm_cvtps_ph::<_MM_FROUND_TO_ZERO>(_mm_loadu_ps(src.as_ptr()))) as u64
    }
    fn encode8(src: &[f32; 8], out: &mut [u16; 8]) {
        _mm_storeu_si128(out.as_mut_ptr().cast(), _mm256_cvtps_ph::<_MM_FROUND_TO_NEAREST_INT>(_mm256_loadu_ps(src.as_ptr())))
    }
    fn encode8_zero(src: &[f32; 8], out: &mut [u16; 8]) {
        _mm_storeu_si128(out.as_mut_ptr().cast(), _mm256_cvtps_ph::<_MM_FROUND_TO_ZERO>(_mm256_loadu_ps(src.as_ptr())))
    }
    fn cast_up4(src: &H<4>, out: &mut F<4>) { *out = simd_cast(*src) }
    fn cast_up8(src: &H<8>, out: &mut F<8>) { *out = simd_cast(*src) }
    fn cast_down4(src: &F<4>, out: &mut H<4>) { *out = simd_cast(*src) }
    fn cast_down8(src: &F<8>, out: &mut H<8>) { *out = simd_cast(*src) }
    fn low_half(src: &H<8>, out: &mut F<4>) {
        let low: H<4> = simd_shuffle(*src, *src, const { Idx([0u32, 1, 2, 3]) });
        *out = simd_cast(low)
    }
    fn high_half(src: &H<8>, out: &mut F<4>) {
        let high: H<4> = simd_shuffle(*src, *src, const { Idx([4u32, 5, 6, 7]) });
        *out = simd_cast(high)
    }
}

#[unsafe(no_mangle)]
#[inline(never)]
pub fn plain_up4(src: &H<4>, out: &mut F<4>) { *out = unsafe { simd_cast(*src) } }
#[unsafe(no_mangle)]
#[inline(never)]
pub fn plain_up8(src: &H<8>, out: &mut F<8>) { *out = unsafe { simd_cast(*src) } }
"#,
    )
    .unwrap();

    // The body of each function, with the symbols its relocations name.
    let disassemble = |tag: &str, opt: &str, cpu: Option<&str>| {
        let obj = dir.join(format!("f16c-{tag}-{opt}.o"));
        let mut cmd = rustc();
        cmd.arg(format!("-Zcodegen-backend={}", plugin.display()))
            .env("FORGE_VERIFY_EACH_PASS", "1")
            .args(["--edition=2024", "--crate-type=lib", "-Cpanic=abort", "-Ccodegen-units=1", "--emit=obj", "--target", target])
            .arg(format!("-Copt-level={opt}"))
            .args(cpu.map(|c| format!("-Ctarget-cpu={c}")))
            .arg(&src)
            .arg("-o")
            .arg(&obj);
        let out = cmd.output().unwrap();
        assert!(out.status.success(), "{tag} -O{opt}:\n{}", String::from_utf8_lossy(&out.stderr));
        let out = Command::new(&objdump).args(["-d", "-r", "-M", "intel", "--no-show-raw-insn"]).arg(&obj).output().unwrap();
        assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
        let mut funcs: std::collections::HashMap<String, String> = std::collections::HashMap::new();
        let mut cur = String::new();
        for line in String::from_utf8_lossy(&out.stdout).to_ascii_lowercase().lines() {
            if let Some((_, name)) = line.trim_end().strip_suffix(">:").and_then(|l| l.split_once('<')) {
                cur = name.to_owned();
            } else if !cur.is_empty() {
                let body = funcs.entry(cur.clone()).or_default();
                body.push_str(line);
                body.push('\n');
            }
        }
        // Equal functions share one body, shown under one of their names.
        let data = std::fs::read(&obj).unwrap();
        let file = object::File::parse(&*data).unwrap();
        let symbols: Vec<_> = file
            .symbols()
            .filter(|s| s.kind() == object::SymbolKind::Text)
            .map(|s| ((s.section_index(), s.address()), s.name().unwrap().to_ascii_lowercase()))
            .collect();
        for (at, name) in &symbols {
            if !funcs.contains_key(name)
                && let Some(body) = symbols.iter().filter(|(a, _)| a == at).find_map(|(_, n)| funcs.get(n)).cloned()
            {
                funcs.insert(name.clone(), body);
            }
        }
        funcs
    };
    // Function, instruction, its width and its rounding immediate.
    let converting: [(&str, &str, &str, Option<u8>); 15] = [
        ("decode4", "vcvtph2ps", "xmm", None),
        ("decode4_mem", "vcvtph2ps", "xmm", None),
        ("decode8", "vcvtph2ps", "ymm", None),
        ("encode4", "vcvtps2ph", "xmm", Some(0)),
        ("encode4_down", "vcvtps2ph", "xmm", Some(1)),
        ("encode4_up", "vcvtps2ph", "xmm", Some(2)),
        ("encode4_zero", "vcvtps2ph", "xmm", Some(3)),
        ("encode8", "vcvtps2ph", "ymm", Some(0)),
        ("encode8_zero", "vcvtps2ph", "ymm", Some(3)),
        ("cast_up4", "vcvtph2ps", "xmm", None),
        ("cast_up8", "vcvtph2ps", "ymm", None),
        ("cast_down4", "vcvtps2ph", "xmm", Some(0)),
        ("cast_down8", "vcvtps2ph", "ymm", Some(0)),
        ("low_half", "vcvtph2ps", "xmm", None),
        ("high_half", "vcvtph2ps", "xmm", None),
    ];
    for (tag, cpu) in [("feature", None), ("v3", Some("x86-64-v3")), ("znver4", Some("znver4"))] {
        let funcs = disassemble(tag, "3", cpu);
        let body = |name: &str| funcs.get(name).unwrap_or_else(|| panic!("{tag}: no {name} in {:?}", funcs.keys()));
        for (name, insn, width, round) in converting {
            let asm = body(name);
            let lines: Vec<&str> = asm.lines().filter(|l| l.contains(insn)).collect();
            assert_eq!(lines.len(), 1, "{tag} {name}: expected one {insn}:\n{asm}");
            assert!(lines[0].contains(width), "{tag} {name}: {insn} is not on {width}:\n{asm}");
            if let Some(round) = round {
                let imm = lines[0].rsplit(',').next().unwrap().trim();
                let imm = imm.strip_prefix("0x").map_or_else(|| imm.parse(), |h| u8::from_str_radix(h, 16));
                assert_eq!(imm, Ok(round), "{tag} {name}:\n{asm}");
            }
            for bad in ["call", "__forge_f16_", "memset", "vpextrw", "vpinsrw", "vmovddup", "rsp"] {
                assert!(!asm.contains(bad), "{tag} {name}: `{bad}` in\n{asm}");
            }
        }
        for name in ["decode4_mem", "decode8", "cast_up4", "cast_up8", "low_half"] {
            let asm = body(name);
            assert!(asm.lines().any(|l| l.contains("vcvtph2ps") && l.contains("ptr [")), "{tag} {name}: load not folded:\n{asm}");
        }
        for (name, width) in [("plain_up4", "xmm"), ("plain_up8", "ymm")] {
            let asm = body(name);
            if cpu.is_some() {
                assert!(asm.lines().any(|l| l.contains("vcvtph2ps") && l.contains(width)), "{tag} {name}:\n{asm}");
                assert!(!asm.contains("call"), "{tag} {name}:\n{asm}");
            } else {
                assert!(asm.contains("call") && asm.contains("__forge_f16_extend_"), "{tag} {name}: no helper call:\n{asm}");
                assert!(!asm.contains("vcvtph2ps"), "{tag} {name}: F16C without the feature:\n{asm}");
            }
        }
    }
    // No level calls the helper from a function with the feature.
    for opt in ["0", "1", "2", "s"] {
        let funcs = disassemble("v3", opt, Some("x86-64-v3"));
        for (name, asm) in &funcs {
            assert!(!asm.contains("__forge_f16_") && !asm.contains("vpextrw"), "-O{opt} {name}:\n{asm}");
        }
        for insn in ["vcvtph2ps", "vcvtps2ph"] {
            assert!(funcs.values().any(|asm| asm.contains(insn)), "-O{opt}: no {insn}");
        }
    }
    let _ = std::fs::remove_dir_all(&dir);
}

/// `tests/rust/simd_f16_x86.rs` gives LLVM's results: all 65,536 halves
/// through the software helper, and, where the CPU has F16C, through
/// `vcvtph2ps`, with `vcvtps2ph` in each rounding mode and casts of 1 to 32
/// lanes. Then a rounding mode known only at run time, which LLVM rejects,
/// rounds as the constant one does, and a constant that is no byte is an
/// error. Natively on an x86-64 host, and under Rosetta 2 on an Apple
/// silicon Mac.
#[test]
fn x86_f16c_conversions_match_llvm() {
    let Some(plugin) = plugin() else { return };
    let host = rustc().arg("-vV").output().unwrap();
    let host = String::from_utf8_lossy(&host.stdout).lines().find_map(|l| l.strip_prefix("host: ").map(str::to_owned)).unwrap();
    let target = if host.starts_with("x86_64-") {
        host
    } else if cfg!(all(target_os = "macos", target_arch = "aarch64")) && rosetta_target() {
        "x86_64-apple-darwin".to_owned()
    } else {
        eprintln!("skipped: no x86-64 target runs here");
        return;
    };
    let dir = scratch("x86-f16c-run");
    // Rust 1.100 replaced the "unadjusted" ABI of LLVM's intrinsics.
    let (abi, feature) = if cfg!(forge_rustc_1_100) { ("llvm-intrinsic", "") } else { ("unadjusted", ", abi_unadjusted") };
    let intrinsics = format!(
        r#"
#![feature(link_llvm_intrinsics, simd_ffi{feature})]
#![allow(internal_features)]
use std::arch::x86_64::*;

unsafe extern "{abi}" {{
    #[link_name = "llvm.x86.vcvtps2ph.128"]
    fn cvt4(a: __m128, mode: i32) -> __m128i;
    #[link_name = "llvm.x86.vcvtps2ph.256"]
    fn cvt8(a: __m256, mode: i32) -> __m128i;
}}
"#
    );
    for (mode, valid) in [(-1, false), (0, true), (255, true), (256, false)] {
        let src = dir.join("constant.rs");
        let body = r#"
#[target_feature(enable = "f16c")]
pub unsafe fn constant(a: __m128, b: __m256) -> [__m128i; 2] { unsafe { [cvt4(a, MODE), cvt8(b, MODE)] } }
"#;
        std::fs::write(&src, format!("{intrinsics}{}", body.replace("MODE", &mode.to_string()))).unwrap();
        let out = rustc()
            .arg(format!("-Zcodegen-backend={}", plugin.display()))
            .args(["--edition=2021", "--crate-type=lib", "--emit=obj", "-Copt-level=3", "--target", &target])
            .arg(&src)
            .arg("-o")
            .arg(dir.join("constant.o"))
            .output()
            .unwrap();
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert_eq!(out.status.success(), valid, "constant mode {mode}:\n{stderr}");
        assert!(valid || stderr.contains("F16C rounding mode must be an immediate byte"), "constant mode {mode}:\n{stderr}");
    }
    let run_time_mode = dir.join("mode.rs");
    std::fs::write(
        &run_time_mode,
        intrinsics + r#"
use std::hint::black_box;
use std::mem::transmute;

#[inline(never)]
#[target_feature(enable = "f16c")]
unsafe fn any4(a: __m128, mode: i32) -> __m128i { unsafe { cvt4(a, mode) } }
#[inline(never)]
#[target_feature(enable = "f16c")]
unsafe fn any8(a: __m256, mode: i32) -> __m128i { unsafe { cvt8(a, mode) } }
#[target_feature(enable = "f16c")]
unsafe fn const4(a: __m128, mode: i32) -> __m128i {
    match mode & 7 {
        0 => _mm_cvtps_ph::<0>(a),
        1 => _mm_cvtps_ph::<1>(a),
        2 => _mm_cvtps_ph::<2>(a),
        3 => _mm_cvtps_ph::<3>(a),
        _ => _mm_cvtps_ph::<4>(a),
    }
}
#[target_feature(enable = "f16c")]
unsafe fn const8(a: __m256, mode: i32) -> __m128i {
    match mode & 7 {
        0 => _mm256_cvtps_ph::<0>(a),
        1 => _mm256_cvtps_ph::<1>(a),
        2 => _mm256_cvtps_ph::<2>(a),
        3 => _mm256_cvtps_ph::<3>(a),
        _ => _mm256_cvtps_ph::<4>(a),
    }
}
fn main() {
    let x: [u32; 8] = [0x3f80_1000, 0xbf80_1000, 0x3f80_1800, 0x477f_f000, 1, 0x7f80_0001, 0xff80_0000, 0xb300_0001];
    for mode in 0..256 {
        unsafe {
            let (a, b): (__m128, __m256) = (transmute([x[0], x[1], x[2], x[3]]), transmute(x));
            let got: [[u16; 8]; 2] = [transmute(any4(a, black_box(mode))), transmute(any8(b, black_box(mode)))];
            let want: [[u16; 8]; 2] = [transmute(const4(a, mode)), transmute(const8(b, mode))];
            assert_eq!(got, want, "mode {mode}");
        }
    }
}
"#,
    )
    .unwrap();
    let differential = workspace_root().join("tests/rust/simd_f16_x86.rs");
    for opt in ["0", "3"] {
        let compile = |src: &Path, forge: bool| {
            let name = format!("{}-{}-{opt}", src.file_stem().unwrap().to_str().unwrap(), if forge { "forge" } else { "llvm" });
            let exe = dir.join(format!("{name}{}", std::env::consts::EXE_SUFFIX));
            let mut cmd = rustc();
            if forge {
                cmd.arg(format!("-Zcodegen-backend={}", plugin.display())).env("FORGE_VERIFY_EACH_PASS", "1");
            }
            let out = cmd
                .args(["--edition=2021", &format!("-Copt-level={opt}"), "--target", &target])
                .arg(src)
                .arg("-o")
                .arg(&exe)
                .output()
                .unwrap();
            assert!(out.status.success(), "{name}:\n{}", String::from_utf8_lossy(&out.stderr));
            exe
        };
        let run = |exe: &Path, args: &[&str]| {
            let out = Command::new(exe).args(args).env("ROSETTA_ADVERTISE_AVX", "1").output().unwrap();
            assert!(out.status.success(), "{} {args:?}: {}", exe.display(), String::from_utf8_lossy(&out.stderr));
            String::from_utf8(out.stdout).unwrap()
        };
        let (llvm, forge) = (compile(&differential, false), compile(&differential, true));
        assert_eq!(run(&forge, &[]), run(&llvm, &[]), "-O{opt}");
        if run(&llvm, &["features"]).trim() != "true" {
            eprintln!("no F16C here: -O{opt} instructions not run");
            continue;
        }
        assert_eq!(run(&forge, &["native"]), run(&llvm, &["native"]), "-O{opt} with F16C");
        run(&compile(&run_time_mode, true), &[]);
    }
    let _ = std::fs::remove_dir_all(&dir);
}

mod debuginfo;

#[test]
fn debuginfo_omits_reassigned_and_promoted_values() {
    use object::{Object as _, ObjectSection as _};
    let Some(plugin) = plugin() else { return };
    let dir = scratch("debug-reassigned");
    let src = dir.join("reassigned.rs");
    std::fs::write(
        &src,
        r#"#[inline(never)]
#[unsafe(no_mangle)]
pub fn probe(arg: u32) -> u32 {
    let mut rewritten = arg;
    std::hint::black_box(&rewritten);
    rewritten = rewritten.wrapping_add(1);
    std::hint::black_box(&rewritten);
    let promoted = arg.wrapping_add(2);
    rewritten.wrapping_add(promoted)
}
"#,
    )
    .unwrap();
    let obj = dir.join("reassigned.o");
    let out = rustc()
        .env("FORGE_NO_LLVM_FALLBACK", "1")
        .arg(format!("-Zcodegen-backend={}", plugin.display()))
        .args([
            "--crate-type=lib",
            "-Copt-level=2",
            "-Cdebuginfo=2",
            "-Csplit-debuginfo=off",
            "--emit=obj",
            "-o",
        ])
        .arg(&obj)
        .arg(&src)
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let bytes = std::fs::read(&obj).unwrap();
    let file = object::File::parse(&*bytes).unwrap();
    let strings = file.section_by_name(".debug_str").unwrap().data().unwrap();
    for name in [b"rewritten".as_slice(), b"promoted"] {
        assert!(!strings.split(|&b| b == 0).any(|s| s == name));
    }
    let _ = std::fs::remove_dir_all(&dir);
}

/// Regression test for debuginfo locals:
/// - Functions with an uninhabited argument do not panic at `-Copt-level=0 -Cdebuginfo=2`.
/// - Local functions keep bare DWARF names (no undocumented crate prefix), so
///   `b small_leaf` resolves. Non-full debug levels omit variable DIEs.
/// - `prologue_end` lands after prelude argument spills so breaking by function
///   name (`b small_leaf`) shows exact argument values in `lldb`.
#[test]
fn debuginfo_uninhabited_arg_bare_names_and_entry_breakpoint() {
    use object::{Object as _, ObjectSection as _};
    let Some(plugin) = plugin() else { return };
    let dir = scratch("debuginfo-locals-reg");
    let src = dir.join("vars.rs");
    std::fs::write(
        &src,
        r#"
use std::hint::black_box;

pub enum Void {}

#[unsafe(no_mangle)]
#[inline(never)]
pub fn absurd(a: u64, v: Void) -> u64 {
    let _ = v;
    a
}

#[inline(never)]
fn small_leaf(a: i64, b: i64) -> i64 {
    let x = a + b;
    x * 2
}

fn main() {
    let r = small_leaf(black_box(5), black_box(9));
    assert_eq!(r, 28);
}
"#,
    )
    .unwrap();

    // 1. Full debuginfo at -O0: uninhabited arg must compile cleanly, bare name
    //    `small_leaf` must appear in DWARF (not `vars::small_leaf`), and
    //    `b small_leaf` in lldb must show exact argument values `a = 5, b = 9`.
    let exe_o0 = dir.join("vars-o0");
    let out = rustc()
        .arg(format!("-Zcodegen-backend={}", plugin.display()))
        .args(["--edition=2024", "-Copt-level=0", "-Cdebuginfo=2", "-Csplit-debuginfo=unpacked"])
        .arg(&src)
        .arg("-o")
        .arg(&exe_o0)
        .output()
        .unwrap();
    assert!(out.status.success(), "-O0 -g2 failed:\n{}", String::from_utf8_lossy(&out.stderr));

    // Check object DWARF directly (distinct stem so unpacked `.rcgu.o` of `vars-o0` is preserved).
    let obj_o0 = dir.join("vars-o0-obj.o");
    let out = rustc()
        .arg(format!("-Zcodegen-backend={}", plugin.display()))
        .args(["--edition=2024", "-Copt-level=0", "-Cdebuginfo=2", "-Ccodegen-units=1", "--emit=obj"])
        .arg(&src)
        .arg("-o")
        .arg(&obj_o0)
        .output()
        .unwrap();
    assert!(out.status.success(), "-O0 -g2 --emit=obj failed:\n{}", String::from_utf8_lossy(&out.stderr));
    let obj_bytes = std::fs::read(&obj_o0).unwrap();
    let parsed = object::File::parse(&*obj_bytes).unwrap();
    let str_o0 = parsed
        .sections()
        .find(|s| s.name().is_ok_and(|n| n == ".debug_str" || n == "__debug_str"))
        .unwrap()
        .data()
        .unwrap();
    assert!(str_o0.windows(b"small_leaf\0".len()).any(|w| w == b"small_leaf\0"), "missing bare small_leaf in .debug_str");
    assert!(
        !str_o0.windows(b"vars::small_leaf\0".len()).any(|w| w == b"vars::small_leaf\0"),
        "unexpected crate-prefixed vars::small_leaf in .debug_str"
    );

    if Command::new("dwarfdump").arg("--version").output().is_ok_and(|o| o.status.success()) {
        let v = Command::new("dwarfdump").args(["--verify"]).arg(&obj_o0).output().unwrap();
        assert!(v.status.success(), "dwarfdump --verify failed:\n{}\n{}", String::from_utf8_lossy(&v.stdout), String::from_utf8_lossy(&v.stderr));
    }

    // 2. Limited and line-table modes keep the bare name and omit variable DIEs.
    for (label, flags) in [
        ("g1-o0", vec!["-Copt-level=0", "-Cdebuginfo=1"]),
        ("lt-o0", vec!["-Copt-level=0", "-Cdebuginfo=line-tables-only"]),
        ("g1-o2", vec!["-Copt-level=2", "-Cdebuginfo=1"]),
    ] {
        let obj = dir.join(format!("vars-{label}.o"));
        let mut cmd = rustc();
        cmd.arg(format!("-Zcodegen-backend={}", plugin.display()))
            .args(["--edition=2024", "-Ccodegen-units=1", "--emit=obj"])
            .args(&flags)
            .arg(&src)
            .arg("-o")
            .arg(&obj);
        let o = cmd.output().unwrap();
        assert!(o.status.success(), "{label} failed:\n{}", String::from_utf8_lossy(&o.stderr));
        let bytes = std::fs::read(&obj).unwrap();
        let parsed = object::File::parse(&*bytes).unwrap();
        let abbrev = parsed
            .sections()
            .find(|s| s.name().is_ok_and(|n| n == ".debug_abbrev" || n == "__debug_abbrev"))
            .unwrap()
            .data()
            .unwrap();
        // No DW_TAG_formal_parameter (0x05) or DW_TAG_variable (0x34) in abbrev.
        assert!(!abbrev.windows(3).any(|w| w == [4, 0x05, 0]), "{label}: unexpected formal_parameter abbrev");
        assert!(!abbrev.windows(3).any(|w| w == [5, 0x34, 0]), "{label}: unexpected variable abbrev");
        let strtab = parsed
            .sections()
            .find(|s| s.name().is_ok_and(|n| n == ".debug_str" || n == "__debug_str"))
            .unwrap()
            .data()
            .unwrap();
        assert!(
            !strtab.windows(b"vars::small_leaf\0".len()).any(|w| w == b"vars::small_leaf\0"),
            "{label}: unexpected crate-prefixed vars::small_leaf in .debug_str"
        );
        if label == "lt-o0" {
            // LineTablesOnly emits compact gmlt subprograms (no linkage_name, decl_file, decl_line).
            assert!(!abbrev.windows(2).any(|w| w == [0x6e, 0x0e]), "{label}: unexpected DW_AT_linkage_name");
            assert!(!abbrev.windows(2).any(|w| w == [0x3a, 0x0f]), "{label}: unexpected DW_AT_decl_file");
            assert!(!abbrev.windows(2).any(|w| w == [0x3b, 0x0f]), "{label}: unexpected DW_AT_decl_line");
        } else {
            assert!(abbrev.windows(2).any(|w| w == [0x6e, 0x0e]), "{label}: missing DW_AT_linkage_name");
        }
        if Command::new("dwarfdump").arg("--version").output().is_ok_and(|o| o.status.success()) {
            let v = Command::new("dwarfdump").args(["--verify"]).arg(&obj).output().unwrap();
            assert!(v.status.success(), "{label}: dwarfdump --verify failed:\n{}\n{}", String::from_utf8_lossy(&v.stdout), String::from_utf8_lossy(&v.stderr));
        }
    }

    // 3. Live lldb check on macOS/host: `b small_leaf` stops after argument spills.
    if cfg!(target_os = "macos") && Command::new("lldb").arg("--version").output().is_ok_and(|o| o.status.success()) {
        let lldb = Command::new("lldb")
            .args(["-b", "-o", "b small_leaf", "-o", "run", "-o", "frame variable", "-o", "continue"])
            .arg(&exe_o0)
            .output()
            .unwrap();
        let out = format!("{}\n{}", String::from_utf8_lossy(&lldb.stdout), String::from_utf8_lossy(&lldb.stderr));
        assert!(lldb.status.success(), "lldb failed:\n{out}");
        assert!(out.contains("a = 5"), "lldb missing `a = 5` on `b small_leaf`:\n{out}");
        assert!(out.contains("b = 9"), "lldb missing `b = 9` on `b small_leaf`:\n{out}");
    }

    let _ = std::fs::remove_dir_all(&dir);
}

/// `-Cdebuginfo=line-tables-only` produces valid compact DWARF (omitting
/// `DW_AT_linkage_name` / `DW_AT_decl_file` / `DW_AT_decl_line`) while keeping
/// full function paths and `file:line` frames in `RUST_BACKTRACE=1`.
#[test]
fn debuginfo_line_tables_only_compact_and_backtrace() {
    use object::{Object as _, ObjectSection as _};
    let Some(plugin) = plugin() else { return };
    let dir = scratch("debuginfo-lt-bt");
    let src = dir.join("bt.rs");
    std::fs::write(
        &src,
        r#"
#[inline(never)]
fn inner_boom(x: u64) -> u64 {
    if x == 7 {
        panic!("boom {x}");
    }
    x + 1
}

#[inline(never)]
fn outer_step(x: u64) -> u64 {
    let r = inner_boom(std::hint::black_box(x));
    std::hint::black_box(r + 1)
}

fn main() {
    let _ = outer_step(std::hint::black_box(7));
}
"#,
    )
    .unwrap();

    // 1. Compare object DWARF at line-tables-only vs limited.
    let obj_lt = dir.join("bt-lt.o");
    let obj_lim = dir.join("bt-lim.o");
    for (flag, out_path) in [("-Cdebuginfo=line-tables-only", &obj_lt), ("-Cdebuginfo=1", &obj_lim)] {
        let o = rustc()
            .arg(format!("-Zcodegen-backend={}", plugin.display()))
            .args(["--edition=2024", "-Copt-level=2", "-Ccodegen-units=1", "--emit=obj", flag])
            .arg(&src)
            .arg("-o")
            .arg(out_path)
            .output()
            .unwrap();
        assert!(o.status.success(), "{flag} failed:\n{}", String::from_utf8_lossy(&o.stderr));
    }
    let measure = |path: &std::path::Path| -> (usize, usize, Vec<u8>) {
        let bytes = std::fs::read(path).unwrap();
        let parsed = object::File::parse(&*bytes).unwrap();
        let info_len = parsed.sections().find(|s| s.name().is_ok_and(|n| n == ".debug_info" || n == "__debug_info")).unwrap().data().unwrap().len();
        let str_len = parsed.sections().find(|s| s.name().is_ok_and(|n| n == ".debug_str" || n == "__debug_str")).unwrap().data().unwrap().len();
        let abbrev = parsed.sections().find(|s| s.name().is_ok_and(|n| n == ".debug_abbrev" || n == "__debug_abbrev")).unwrap().data().unwrap().to_vec();
        (info_len, str_len, abbrev)
    };
    let (lt_info, lt_str, lt_abbrev) = measure(&obj_lt);
    let (lim_info, lim_str, lim_abbrev) = measure(&obj_lim);
    assert!(!lt_abbrev.windows(2).any(|w| w == [0x6e, 0x0e]), "line-tables-only must omit DW_AT_linkage_name");
    assert!(lim_abbrev.windows(2).any(|w| w == [0x6e, 0x0e]), "debuginfo=1 must keep DW_AT_linkage_name");
    assert!(lt_info + lt_str < lim_info + lim_str, "lt={} lim={}", lt_info + lt_str, lim_info + lim_str);

    // 2. Link & run with RUST_BACKTRACE=1 at -Cdebuginfo=line-tables-only.
    let exe = dir.join("bt-exe");
    let mut build = rustc();
    build
        .arg(format!("-Zcodegen-backend={}", plugin.display()))
        .args(["--edition=2024", "-Copt-level=2", "-Cdebuginfo=line-tables-only"])
        .arg(&src)
        .arg("-o")
        .arg(&exe);
    if cfg!(target_os = "macos") {
        build.arg("-Csplit-debuginfo=packed");
    }
    let o = build.output().unwrap();
    assert!(o.status.success(), "link failed:\n{}", String::from_utf8_lossy(&o.stderr));

    if cfg!(target_os = "macos") && Command::new("dwarfdump").arg("--version").output().is_ok_and(|o| o.status.success()) {
        let dsym = dir.join("bt-exe.dSYM");
        let v = Command::new("dwarfdump").args(["--verify"]).arg(&dsym).output().unwrap();
        assert!(v.status.success(), "dwarfdump --verify dSYM failed:\n{}\n{}", String::from_utf8_lossy(&v.stdout), String::from_utf8_lossy(&v.stderr));
    }

    let run = Command::new(&exe).env("RUST_BACKTRACE", "1").output().unwrap();
    assert!(!run.status.success(), "expected panic exit");
    let stderr = String::from_utf8_lossy(&run.stderr);
    assert!(stderr.contains("inner_boom"), "backtrace missing inner_boom:\n{stderr}");
    assert!(stderr.contains("outer_step"), "backtrace missing outer_step:\n{stderr}");
    assert!(stderr.contains("bt.rs:5"), "backtrace missing bt.rs:5:\n{stderr}");
    assert!(stderr.contains("bt.rs:12"), "backtrace missing bt.rs:12:\n{stderr}");

    let _ = std::fs::remove_dir_all(&dir);
}

/// AArch64 NEON dotprod intrinsics, inline `smmla`/`ummla`/`usmmla` lowering
/// (zero `__forge_asm_*` thunks), and out-of-line `.arch_extension` propagation
/// for `#[inline(always)]` helpers that omit `#[target_feature]`.
#[test]
fn aarch64_dotprod_and_inline_smmla_match_llvm() {
    if !cfg!(target_arch = "aarch64") {
        eprintln!("skipped: not an aarch64 host");
        return;
    }
    let Some(plugin) = plugin() else { return };
    let dir = scratch("aarch64-dotprod-smmla");
    let compile = |forge: bool, args: &[&str]| {
        let mut cmd = rustc();
        if forge {
            cmd.arg(format!("-Zcodegen-backend={}", plugin.display()));
        }
        let out = cmd.arg("--edition=2021").env("RUSTC_BOOTSTRAP", "1").args(args).output().unwrap();
        assert!(out.status.success(), "forge: {forge}, {args:?}:\n{}", String::from_utf8_lossy(&out.stderr));
    };

    // 1. Differential execution of tests/rust/aarch64_dotprod_smmla.rs at -O0 and -O2.
    let src = workspace_root().join("tests/rust/aarch64_dotprod_smmla.rs");
    for opt in ["0", "2"] {
        let run = |forge: bool| {
            let exe = dir.join(format!("{}-{opt}", if forge { "forge" } else { "llvm" }));
            compile(forge, &[&format!("-Copt-level={opt}"), src.to_str().unwrap(), "-o", exe.to_str().unwrap()]);
            let out = Command::new(&exe).output().unwrap();
            assert!(out.status.success(), "{}: {}", exe.display(), String::from_utf8_lossy(&out.stderr));
            String::from_utf8(out.stdout).unwrap()
        };
        let (llvm, forge) = (run(false), run(true));
        assert!(!llvm.is_empty());
        assert_eq!(forge, llvm, "-Copt-level={opt}");
    }

    // 2. Verify zero `__forge_asm_*` thunks in object output for inline smmla/ummla/usmmla.
    use object::{Object, ObjectSymbol};
    let obj = dir.join("inline_smmla.o");
    compile(true, &["-Copt-level=2", "-Ccodegen-units=1", "--emit=obj", src.to_str().unwrap(), "-o", obj.to_str().unwrap()]);
    let obj_bytes = std::fs::read(&obj).unwrap();
    let parsed = object::File::parse(&*obj_bytes).unwrap();
    for sym in parsed.symbols() {
        if let Ok(name) = sym.name() {
            assert!(!name.contains("__forge_asm_"), "unexpected out-of-line asm thunk: {name}");
        }
    }

    // 3. Differential execution of unstable i8mm intrinsics (vusdot*, vsudot*, vmmlaq*, vusmmlaq*).
    let i8mm_src = dir.join("i8mm_intrinsics.rs");
    std::fs::write(
        &i8mm_src,
        r#"
#![feature(stdarch_neon_i8mm)]
use core::arch::aarch64::*;
use std::arch::is_aarch64_feature_detected as has;

#[target_feature(enable = "i8mm")]
unsafe fn run() {
    let ua = vld1q_u8([255, 254, 128, 1, 0, 255, 200, 100, 255, 255, 255, 255, 10, 20, 30, 40].as_ptr());
    let ub = vld1q_u8([255, 1, 2, 3, 255, 254, 253, 252, 5, 6, 7, 8, 255, 0, 255, 128].as_ptr());
    let sa = vld1q_s8([-128, 127, -1, 1, -128, 127, -64, 63, -128, -128, -128, -128, 127, 127, 127, 127].as_ptr());
    let sb = vld1q_s8([-128, -1, 127, 2, 127, -128, 3, -5, 1, -1, 2, -2, -128, 127, -128, 127].as_ptr());
    let ua8 = vld1_u8([255, 254, 128, 1, 0, 255, 200, 100].as_ptr());
    let sb8 = vld1_s8([-128, -1, 127, 2, 127, -128, 3, -5].as_ptr());
    let sacc = vld1q_s32([i32::MAX - 10, i32::MIN + 10, -1, 42].as_ptr());
    let sacc2 = vld1_s32([i32::MAX - 5, i32::MIN + 5].as_ptr());
    let uacc = vld1q_u32([u32::MAX - 50, 0, 1234, u32::MAX].as_ptr());

    let mut out4 = [0i32; 4];
    let mut out2 = [0i32; 2];
    let mut uout4 = [0u32; 4];

    vst1q_s32(out4.as_mut_ptr(), vusdotq_s32(sacc, ua, sb));
    println!("vusdotq_s32 {out4:?}");
    vst1_s32(out2.as_mut_ptr(), vusdot_s32(sacc2, ua8, sb8));
    println!("vusdot_s32 {out2:?}");
    vst1q_s32(out4.as_mut_ptr(), vusdotq_laneq_s32::<3>(sacc, ua, sb));
    println!("vusdotq_laneq_s32 {out4:?}");
    vst1q_s32(out4.as_mut_ptr(), vsudotq_laneq_s32::<2>(sacc, sb, ua));
    println!("vsudotq_laneq_s32 {out4:?}");
    vst1q_s32(out4.as_mut_ptr(), vmmlaq_s32(sacc, sa, sb));
    println!("vmmlaq_s32 {out4:?}");
    vst1q_u32(uout4.as_mut_ptr(), vmmlaq_u32(uacc, ua, ub));
    println!("vmmlaq_u32 {uout4:?}");
    vst1q_s32(out4.as_mut_ptr(), vusmmlaq_s32(sacc, ua, sb));
    println!("vusmmlaq_s32 {out4:?}");
}

fn main() {
    if has!("i8mm") {
        unsafe { run() };
    } else {
        println!("i8mm: unavailable");
    }
}
"#,
    )
    .unwrap();
    let run_i8mm = |forge: bool| {
        let exe = dir.join(if forge { "i8mm-forge" } else { "i8mm-llvm" });
        compile(forge, &["-Copt-level=2", i8mm_src.to_str().unwrap(), "-o", exe.to_str().unwrap()]);
        let out = Command::new(&exe).output().unwrap();
        assert!(out.status.success(), "{}: {}", exe.display(), String::from_utf8_lossy(&out.stderr));
        String::from_utf8(out.stdout).unwrap()
    };
    assert_eq!(run_i8mm(true), run_i8mm(false));

    // 4. Out-of-line asm wrapper in an `#[inline(always)]` helper without `#[target_feature]`:
    //    explicit register operands force `codegen_out_of_line`, which inherits
    //    `.arch_extension i8mm` from its caller in the same CGU.
    if !(cfg!(target_os = "linux") && gnu_as_before_2_41()) {
        let ool_src = dir.join("ool_caller_i8mm.rs");
        std::fs::write(
            &ool_src,
            r#"
use core::arch::aarch64::*;
use core::arch::asm;

#[inline(always)]
unsafe fn smmla_ool(mut acc: int32x4_t, a: int8x16_t, b: int8x16_t) -> int32x4_t {
    unsafe {
        asm!(
            "smmla v0.4s, v1.16b, v2.16b",
            inout("v0") acc,
            in("v1") a,
            in("v2") b,
            options(pure, nomem, nostack),
        );
    }
    acc
}

#[target_feature(enable = "i8mm")]
pub unsafe fn caller(acc: int32x4_t, a: int8x16_t, b: int8x16_t) -> int32x4_t {
    unsafe { smmla_ool(acc, a, b) }
}
"#,
        )
        .unwrap();
        let ool_obj = dir.join("ool_caller_i8mm.o");
        compile(true, &["--crate-type=lib", "--emit=obj", ool_src.to_str().unwrap(), "-o", ool_obj.to_str().unwrap()]);
    }

    let _ = std::fs::remove_dir_all(&dir);
}

/// Multiple `extern "C"` declarations sharing a `#[link_name]` with different
/// signatures across CGUs (e.g. `fastly-sys` wasm host imports compiled for a
/// native target) must lower cleanly at both `-O0` and `-O2` when CGUs are
/// merged into one IR module.
#[test]
fn clashing_extern_call_signatures_across_cgus() {
    let Some(plugin) = plugin() else { return };
    let dir = scratch("clashing-extern-calls");
    let src = dir.join("clashing_extern.rs");
    std::fs::write(
        &src,
        r#"
#![allow(clashing_extern_declarations)]

pub mod m1 {
    extern "C" {
        #[link_name = "shared_ext_lookup"]
        fn lookup(a: u32, b: u32, c: *const u8, d: *mut u32) -> u32;
    }
    pub unsafe fn call_four(a: u32, b: u32, c: *const u8, d: *mut u32) -> u32 {
        unsafe { lookup(a, b, c, d) }
    }
}

pub mod m2 {
    extern "C" {
        #[link_name = "shared_ext_lookup"]
        fn lookup(a: *const u8, b: usize, c: u32, d: *const u8, e: *mut u32) -> u32;
    }
    pub unsafe fn call_five(a: *const u8, b: usize, c: u32, d: *const u8, e: *mut u32) -> u32 {
        unsafe { lookup(a, b, c, d, e) }
    }
}
"#,
    )
    .unwrap();

    for opt in ["0", "2"] {
        for cgus in ["1", "4"] {
            let out = rustc()
                .arg(format!("-Zcodegen-backend={}", plugin.display()))
                .args([
                    "--edition=2021",
                    "--crate-type=rlib",
                    "--crate-name=clashing_extern",
                    &format!("-Copt-level={opt}"),
                    &format!("-Ccodegen-units={cgus}"),
                    "--out-dir",
                ])
                .arg(&dir)
                .arg(&src)
                .env("FORGE_VERIFY_EACH_PASS", "1")
                .output()
                .unwrap();
            assert!(
                out.status.success(),
                "-O{opt} -Ccodegen-units={cgus} failed:\n{}",
                String::from_utf8_lossy(&out.stderr)
            );
        }
    }

    let _ = std::fs::remove_dir_all(&dir);
}

/// 3- and 4-chunk wide `simd_shuffle` (including the 64-byte -> 16-byte
/// `vld4q_u8` deinterleave pattern) lowers via vector shuffles and matches the
/// expected lanes at `-O0` and `-O2`.
#[test]
fn wide_simd_shuffle_three_and_four_chunks_run_correctly() {
    let Some(plugin) = plugin() else { return };
    let dir = scratch("wide-simd-shuffle");
    let src = dir.join("wide_shuffle.rs");
    std::fs::write(
        &src,
        r#"
#![allow(internal_features)]
#![feature(core_intrinsics, repr_simd)]

use core::intrinsics::simd::simd_shuffle;
use std::hint::black_box;

#[repr(simd)]
#[derive(Copy, Clone)]
struct U8x64([u8; 64]);

#[repr(simd)]
#[derive(Copy, Clone)]
struct U8x16([u8; 16]);

#[repr(simd)]
struct U32x16([u32; 16]);

#[inline(never)]
fn deinterleave4(a: U8x64, b: U8x64) -> ([u8; 16], [u8; 16], [u8; 16], [u8; 16]) {
    unsafe {
        const I0: U32x16 = U32x16([0, 4, 8, 12, 16, 20, 24, 28, 32, 36, 40, 44, 48, 52, 56, 60]);
        const I1: U32x16 = U32x16([1, 5, 9, 13, 17, 21, 25, 29, 33, 37, 41, 45, 49, 53, 57, 61]);
        const I2: U32x16 = U32x16([2, 6, 10, 14, 18, 22, 26, 30, 34, 38, 42, 46, 50, 54, 58, 62]);
        const I3: U32x16 = U32x16([3, 7, 11, 15, 19, 23, 27, 31, 35, 39, 43, 47, 51, 55, 59, 63]);
        let r0: U8x16 = simd_shuffle(a, b, I0);
        let r1: U8x16 = simd_shuffle(a, b, I1);
        let r2: U8x16 = simd_shuffle(a, b, I2);
        let r3: U8x16 = simd_shuffle(a, b, I3);
        (
            core::mem::transmute(r0),
            core::mem::transmute(r1),
            core::mem::transmute(r2),
            core::mem::transmute(r3),
        )
    }
}

#[inline(never)]
fn shuffle3(a: U8x64, b: U8x64) -> [u8; 16] {
    unsafe {
        // Pulls from chunks 0 (0..15), 2 (32..47), and 5 (80..95).
        const IDX: U32x16 = U32x16([0, 33, 82, 3, 36, 85, 6, 39, 88, 9, 42, 91, 12, 45, 94, 15]);
        let r: U8x16 = simd_shuffle(a, b, IDX);
        core::mem::transmute(r)
    }
}

fn main() {
    let a = black_box(U8x64(core::array::from_fn(|i| (i as u8).wrapping_mul(3).wrapping_add(1))));
    let b = black_box(U8x64(core::array::from_fn(|i| ((i + 64) as u8).wrapping_mul(3).wrapping_add(1))));
    let (r0, r1, r2, r3) = deinterleave4(a, b);
    let av: [u8; 64] = unsafe { core::mem::transmute(a) };
    let bv: [u8; 64] = unsafe { core::mem::transmute(b) };
    for i in 0..16 {
        assert_eq!(r0[i], av[i * 4]);
        assert_eq!(r1[i], av[i * 4 + 1]);
        assert_eq!(r2[i], av[i * 4 + 2]);
        assert_eq!(r3[i], av[i * 4 + 3]);
    }
    let idx = [0usize, 33, 82, 3, 36, 85, 6, 39, 88, 9, 42, 91, 12, 45, 94, 15];
    let got3 = shuffle3(a, b);
    for (k, &src) in idx.iter().enumerate() {
        let want = if src < 64 { av[src] } else { bv[src - 64] };
        assert_eq!(got3[k], want, "lane {k}");
    }
}
"#,
    )
    .unwrap();

    for opt in ["0", "2"] {
        let bin = dir.join(format!("wide_shuffle_O{opt}"));
        let ir = dir.join(format!("wide_shuffle_O{opt}.ll"));
        let out = rustc()
            .arg(format!("-Zcodegen-backend={}", plugin.display()))
            .args(["--edition=2021", &format!("-Copt-level={opt}"), "--emit=link,llvm-ir", "-o"])
            .arg(&bin)
            .arg(&src)
            .output()
            .unwrap();
        assert!(out.status.success(), "-O{opt} build failed:\n{}", String::from_utf8_lossy(&out.stderr));
        if opt == "0" {
            let ir_text = std::fs::read_to_string(&ir).unwrap();
            assert!(ir_text.contains("shuffle"), "expected vector shuffle in IR:\n{ir_text}");
        }
        let run = Command::new(&bin).output().unwrap();
        assert!(
            run.status.success(),
            "-O{opt} run failed:\nstdout: {}\nstderr: {}",
            String::from_utf8_lossy(&run.stdout),
            String::from_utf8_lossy(&run.stderr)
        );
    }

    let _ = std::fs::remove_dir_all(&dir);
}

/// `-Zunstable-options -Cpanic=immediate-abort` lowers MIR `Assert` and panic
/// calls directly to `trap` without emitting `core::panicking` calls.
#[test]
fn panic_immediate_abort_emits_trap_without_panic_calls() {
    let Some(plugin) = plugin() else { return };
    let dir = scratch("panic-immediate-abort");
    let src = dir.join("imm_abort.rs");
    std::fs::write(
        &src,
        r#"
#![no_std]

#[unsafe(no_mangle)]
pub fn idx(s: &[u8], i: usize) -> u8 {
    s[i]
}

#[unsafe(no_mangle)]
pub fn div(a: u32, b: u32) -> u32 {
    a / b
}
"#,
    )
    .unwrap();

    let ir_path = dir.join("imm_abort.ll");
    let obj_path = dir.join("imm_abort.o");
    let out = rustc()
        .arg(format!("-Zcodegen-backend={}", plugin.display()))
        .args([
            "--edition=2021",
            "--crate-type=lib",
            "--crate-name=imm_abort",
            "-Zunstable-options",
            "-Cpanic=immediate-abort",
            "-Copt-level=2",
            "--emit=llvm-ir,obj",
            "--out-dir",
        ])
        .arg(&dir)
        .arg(&src)
        .output()
        .unwrap();
    assert!(out.status.success(), "rustc failed:\n{}", String::from_utf8_lossy(&out.stderr));
    let ir = std::fs::read_to_string(&ir_path).unwrap();
    assert!(ir.contains("trap"), "expected trap in immediate-abort IR:\n{ir}");
    assert!(!ir.contains("panicking"), "unexpected panicking call in immediate-abort IR:\n{ir}");
    assert!(obj_path.is_file());

    let _ = std::fs::remove_dir_all(&dir);
}

fn has_target_core(target: &str) -> bool {
    rustc()
        .args(["--print", "target-libdir", "--target", target])
        .output()
        .ok()
        .filter(|o| o.status.success())
        .and_then(|o| std::fs::read_dir(String::from_utf8_lossy(&o.stdout).trim()).ok())
        .is_some_and(|d| d.filter_map(Result::ok).any(|e| e.file_name().to_string_lossy().starts_with("libcore-")))
}

/// Compile-time `cfg(target_feature = "avx512f")` dispatch and the newly
/// lowered exact AVX-512 intrinsics (compress-store, expand-load, masked
/// narrowing memory stores, fpclass, scalar compare/comi, scalar float/int
/// conversions, scalar min/max, and dbpsadbw) compile cleanly to x86-64
/// object code under `-Ctarget-cpu=x86-64-v4` / `znver4` and evaluate to
/// exact results in `forge-interp`.
#[test]
fn x86_64_avx512_exact_intrinsics_compile_and_evaluate() {
    let Some(plugin) = plugin() else { return };
    if !has_target_core("x86_64-unknown-linux-gnu") {
        eprintln!("skipped: x86_64-unknown-linux-gnu libcore unavailable");
        return;
    }
    let dir = scratch("x86-avx512-exact");
    let src = dir.join("avx512_exact.rs");
    std::fs::write(
        &src,
        r#"
#![no_std]
#![crate_type = "lib"]

#[cfg(not(all(
    target_feature = "avx512f",
    target_feature = "avx512bw",
    target_feature = "avx512dq",
    target_feature = "avx512vl",
)))]
compile_error!("expected x86-64-v4 AVX-512 cfg features to be enabled");

use core::arch::x86_64::*;

#[unsafe(no_mangle)]
pub unsafe extern "C" fn test_compress_store(dst: *mut i32, k: u16) {
    let v = _mm512_setr_epi32(10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120, 130, 140, 150, 160);
    _mm512_mask_compressstoreu_epi32(dst, k, v);
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn test_expand_load(src: *const i32, k: u8, out: *mut i32) {
    let base = _mm_setr_epi32(-1, -2, -3, -4);
    let r = _mm_mask_expandloadu_epi32(base, k, src);
    _mm_storeu_si128(out as *mut __m128i, r);
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn test_pmov_mem(dst_s: *mut i8, dst_us: *mut u8, k: u8) {
    let v = _mm_setr_epi32(-200, 12, 300, -5);
    _mm_mask_cvtsepi32_storeu_epi8(dst_s, k, v);
    _mm_mask_cvtusepi32_storeu_epi8(dst_us as *mut i8, k, v);
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn test_fpclass_ps(a0: f32, a1: f32, a2: f32, a3: f32) -> u32 {
    let v = _mm_setr_ps(a0, a1, a2, a3);
    let qnan = _mm_fpclass_ps_mask::<0x01>(v) as u32;
    let pzero = _mm_fpclass_ps_mask::<0x02>(v) as u32;
    let nzero = _mm_fpclass_ps_mask::<0x04>(v) as u32;
    let inf = _mm_fpclass_ps_mask::<0x18>(v) as u32;
    let neg_fin = _mm_fpclass_ps_mask::<0x40>(v) as u32;
    let denorm = _mm_fpclass_ps_mask::<0x20>(v) as u32;
    qnan | (pzero << 4) | (nzero << 8) | (inf << 12) | (neg_fin << 16) | (denorm << 20)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn test_fpclass_sd_scalar(x: f64, k: u8) -> u32 {
    let v = _mm_set_sd(x);
    _mm_mask_fpclass_sd_mask::<0x44>(k, v) as u32
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn test_scalar_cmp_and_minmax(a: f32, b: f32, k: u8) -> u32 {
    let va = _mm_set_ss(a);
    let vb = _mm_set_ss(b);
    let src = _mm_set_ss(99.0);
    let lt_mask = _mm_mask_cmp_ss_mask::<_CMP_LT_OQ>(k, va, vb) as u32;
    let comi = _mm_comi_round_ss::<_CMP_GT_OQ, _MM_FROUND_CUR_DIRECTION>(va, vb) as u32;
    let mx = _mm_cvtss_f32(_mm_mask_max_ss(src, k, va, vb));
    let mn = _mm_cvtss_f32(_mm_mask_min_ss(src, k, va, vb));
    lt_mask | (comi << 8) | (if mx == 99.0 { 1 << 16 } else { 0 }) | (if mn == a { 1 << 17 } else { 0 })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn test_scalar_cvt(x: f64, n: i64) -> i64 {
    let vd = _mm_set_sd(x);
    let vf = _mm_set_ss(x as f32);
    let i_down = _mm_cvt_roundsd_i64::<{ _MM_FROUND_TO_NEG_INF | _MM_FROUND_NO_EXC }>(vd);
    let i_trunc = _mm_cvtt_roundss_i32::<_MM_FROUND_NO_EXC>(vf) as i64;
    let back = _mm_cvtsd_f64(_mm_cvti64_sd(_mm_setzero_pd(), n));
    let promo = _mm_cvtsd_f64(_mm_mask_cvtss_sd(_mm_set_sd(0.0), 1, _mm_set_sd(0.0), vf));
    let demo = _mm_cvtss_f32(_mm_mask_cvtsd_ss(_mm_set_ss(0.0), 1, _mm_set_ss(0.0), vd));
    i_down + i_trunc + (back as i64) + (promo as i64) + (demo as i64)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn test_dbpsadbw(out: *mut u16) {
    let a = _mm_setr_epi8(1, 2, 3, 4, 10, 20, 30, 40, 5, 6, 7, 8, 9, 10, 11, 12);
    let b = _mm_setr_epi8(1, 3, 5, 7, 2, 4, 6, 8, 10, 10, 10, 10, 0, 0, 0, 0);
    // imm8 = 0b11_10_01_00 = 0xE4: identity dword order in tmp1.
    let r = _mm_dbsad_epu8::<0xE4>(a, b);
    _mm_storeu_si128(out as *mut __m128i, r);
}
"#,
    )
    .unwrap();

    for (cpu, opt) in [("x86-64-v4", "0"), ("x86-64-v4", "2"), ("znver4", "2")] {
        let obj = dir.join(format!("avx512_exact_{cpu}_O{opt}.o"));
        let ir = dir.join(format!("avx512_exact_{cpu}_O{opt}.ll"));
        let out = rustc()
            .arg(format!("-Zcodegen-backend={}", plugin.display()))
            .args([
                "--edition=2024",
                "--target=x86_64-unknown-linux-gnu",
                &format!("-Ctarget-cpu={cpu}"),
                &format!("-Copt-level={opt}"),
                "--emit=obj,llvm-ir",
                "-o",
            ])
            .arg(&obj)
            .arg(&src)
            // The IR interpreter exercises exact models, not backend
            // machine pseudo-ops. Native compression is tested separately.
            .env("FORGE_NO_V512", if cpu == "x86-64-v4" && opt == "0" { "1" } else { "0" })
            .output()
            .unwrap();
        assert!(
            out.status.success(),
            "{cpu} -O{opt} failed:\n{}",
            String::from_utf8_lossy(&out.stderr)
        );
        if cpu == "x86-64-v4" && opt == "0" {
            let ir_text = std::fs::read_to_string(&ir).unwrap();
            let module = forge_ir::parse::parse_module(&ir_text).unwrap_or_else(|e| panic!("IR parse failed: {e}"));
            forge_ir::verify::verify_module(&module).unwrap();
            let mut interp = forge_interp::Interpreter::new(&module);

            // 1. compress.store: mask 0b10110 (lanes 1, 2, 4 -> 20, 30, 50); mask 0 with null ptr must not fault.
            interp.call("test_compress_store", &[forge_interp::Val::i64(0), forge_interp::Val::i16(0)]).unwrap();
            let dst = interp.mem.malloc(64).unwrap();
            interp.call("test_compress_store", &[forge_interp::Val::i64(dst as i64), forge_interp::Val::i16(0b10110)]).unwrap();
            let got = [0u64, 4, 8].map(|o| i32::from_le_bytes(interp.mem.slice(dst + o, 4).unwrap().try_into().unwrap()));
            assert_eq!(got, [20, 30, 50]);

            // 2. expand.load: mask 0b1010 -> lanes [src0=-1, mem[0]=100, src2=-3, mem[1]=200]; mask 0 with null ptr must not fault.
            let exp_in = interp.mem.malloc(8).unwrap();
            interp.mem.slice_mut(exp_in, 4).unwrap().copy_from_slice(&100i32.to_le_bytes());
            interp.mem.slice_mut(exp_in + 4, 4).unwrap().copy_from_slice(&200i32.to_le_bytes());
            let exp_out = interp.mem.malloc(16).unwrap();
            interp
                .call(
                    "test_expand_load",
                    &[forge_interp::Val::i64(exp_in as i64), forge_interp::Val::i8(0b1010), forge_interp::Val::i64(exp_out as i64)],
                )
                .unwrap();
            let got = [0u64, 4, 8, 12].map(|o| i32::from_le_bytes(interp.mem.slice(exp_out + o, 4).unwrap().try_into().unwrap()));
            assert_eq!(got, [-1, 100, -3, 200]);
            interp
                .call(
                    "test_expand_load",
                    &[forge_interp::Val::i64(0), forge_interp::Val::i8(0), forge_interp::Val::i64(exp_out as i64)],
                )
                .unwrap();
            let got0 = [0u64, 4, 8, 12].map(|o| i32::from_le_bytes(interp.mem.slice(exp_out + o, 4).unwrap().try_into().unwrap()));
            assert_eq!(got0, [-1, -2, -3, -4]);

            // 3. pmovs/pmovus mem store: input [-200, 12, 300, -5], mask 0b1101 (lanes 0, 2, 3 written; lane 1 untouched).
            let dst_s = interp.mem.malloc(4).unwrap();
            let dst_us = interp.mem.malloc(4).unwrap();
            interp.mem.slice_mut(dst_s, 4).unwrap().copy_from_slice(&[77, 77, 77, 77]);
            interp.mem.slice_mut(dst_us, 4).unwrap().copy_from_slice(&[88, 88, 88, 88]);
            interp
                .call(
                    "test_pmov_mem",
                    &[forge_interp::Val::i64(dst_s as i64), forge_interp::Val::i64(dst_us as i64), forge_interp::Val::i8(0b1101)],
                )
                .unwrap();
            let s_bytes: Vec<i8> = interp.mem.slice(dst_s, 4).unwrap().iter().map(|&b| b as i8).collect();
            let us_bytes = interp.mem.slice(dst_us, 4).unwrap().to_vec();
            assert_eq!(s_bytes, [-128, 77, 127, -5]);
            assert_eq!(us_bytes, [255, 88, 255, 255]);

            // 4. fpclass packed & scalar: (+0.0, -0.0, -subnormal, +inf)
            let neg_denorm = f32::from_bits(0x8000_0001);
            let fp_res = interp
                .call(
                    "test_fpclass_ps",
                    &[
                        forge_interp::Val::f32(0.0),
                        forge_interp::Val::f32(-0.0),
                        forge_interp::Val::f32(neg_denorm),
                        forge_interp::Val::f32(f32::INFINITY),
                    ],
                )
                .unwrap()[0]
                .as_u64() as u32;
            assert_eq!(fp_res & 0xF, 0, "qnan");
            assert_eq!((fp_res >> 4) & 0xF, 0b0001, "+0.0");
            assert_eq!((fp_res >> 8) & 0xF, 0b0010, "-0.0");
            assert_eq!((fp_res >> 12) & 0xF, 0b1000, "+/-inf");
            assert_eq!((fp_res >> 16) & 0xF, 0b0100, "finite negative includes negative denormal");
            assert_eq!((fp_res >> 20) & 0xF, 0b0100, "denormal");
            let sd_hit = interp.call("test_fpclass_sd_scalar", &[forge_interp::Val::f64(-0.0), forge_interp::Val::i8(1)]).unwrap()[0].as_u64();
            let sd_masked = interp.call("test_fpclass_sd_scalar", &[forge_interp::Val::f64(-0.0), forge_interp::Val::i8(0)]).unwrap()[0].as_u64();
            assert_eq!((sd_hit, sd_masked), (1, 0));

            // 5. scalar cmp, comi, min/max
            let cmp_res = interp
                .call("test_scalar_cmp_and_minmax", &[forge_interp::Val::f32(1.5), forge_interp::Val::f32(3.5), forge_interp::Val::i8(1)])
                .unwrap()[0]
                .as_u64() as u32;
            assert_eq!(cmp_res & 0xFF, 1, "1.5 < 3.5");
            assert_eq!((cmp_res >> 8) & 0xFF, 0, "!(1.5 > 3.5)");
            assert_eq!((cmp_res >> 16) & 1, 0, "max(1.5, 3.5) != 99.0");
            assert_eq!((cmp_res >> 17) & 1, 1, "min(1.5, 3.5) == 1.5");

            // 6. scalar float<->int and f32<->f64 conversions
            // x = -2.25: floor=-3, trunc=-2, n=7 -> 7, promo=-2, demo=-2 -> sum = -2
            let cvt_res = interp
                .call("test_scalar_cvt", &[forge_interp::Val::f64(-2.25), forge_interp::Val::i64(7)])
                .unwrap()[0]
                .as_u64() as i64;
            assert_eq!(cvt_res, -2);

            // 7. dbpsadbw
            let sad_out = interp.mem.malloc(16).unwrap();
            interp.call("test_dbpsadbw", &[forge_interp::Val::i64(sad_out as i64)]).unwrap();
            let sad: [u16; 8] = core::array::from_fn(|i| u16::from_le_bytes(interp.mem.slice(sad_out + (i as u64) * 2, 2).unwrap().try_into().unwrap()));
            // j=0: |1-1|+|2-3|+|3-5|+|4-7| = 0+1+2+3 = 6
            // j=1: |1-3|+|2-5|+|3-7|+|4-2| = 2+3+4+2 = 11
            // j=2: |10-5|+|20-7|+|30-2|+|40-4| = 5+13+28+36 = 82
            // j=3: |10-7|+|20-2|+|30-4|+|40-6| = 3+18+26+34 = 81
            // j=4: |5-10|+|6-10|+|7-10|+|8-10| = 5+4+3+2 = 14
            // j=5: |5-10|+|6-10|+|7-10|+|8-0| = 5+4+3+8 = 20
            // j=6: |9-10|+|10-10|+|11-0|+|12-0| = 1+0+11+12 = 24
            // j=7: |9-10|+|10-0|+|11-0|+|12-0| = 1+10+11+12 = 34
            assert_eq!(sad, [6, 11, 82, 81, 14, 20, 24, 34]);
        }
    }

    let _ = std::fs::remove_dir_all(&dir);
}

/// Remaining unimplemented AVX-512 intrinsics (such as `getexp`) fail
/// compilation with a `rustc_codegen_forge` error when `avx512f` is enabled
/// via `-Ctarget-cpu=x86-64-v4`, even if `FORGE_X86_EXPOSE` masks runtime
/// detection (never silently lowering to `abort()`). That error is the
/// contract `forge` uses to retry the crate inline with LLVM
/// (`__FORGE_LLVM_CODEGEN=1`) unless `--no-llvm-fallback` is set.
#[test]
fn x86_64_unimplemented_avx512_intrinsic_triggers_clean_llvm_fallback() {
    let Some(plugin) = plugin() else { return };
    if !has_target_core("x86_64-unknown-linux-gnu") {
        eprintln!("skipped: x86_64-unknown-linux-gnu libcore unavailable");
        return;
    }
    let dir = scratch("x86-avx512-fallback");
    let src = dir.join("unimpl_avx512.rs");
    std::fs::write(
        &src,
        r#"
#![no_std]
#![crate_type = "lib"]

use core::arch::x86_64::*;

#[unsafe(no_mangle)]
pub unsafe extern "C" fn use_getexp(v: __m512) -> __m512 {
    _mm512_getexp_ps(v)
}
"#,
    )
    .unwrap();

    let run = |extra_env: &[(&str, &str)]| {
        let obj = dir.join("out.o");
        let mut cmd = rustc();
        cmd.arg(format!("-Zcodegen-backend={}", plugin.display()))
            .args(["--edition=2024", "--target=x86_64-unknown-linux-gnu", "-Ctarget-cpu=x86-64-v4", "--emit=obj", "-o"])
            .arg(&obj)
            .arg(&src)
            .env_remove("FORGE_X86_EXPOSE")
            .env_remove("__FORGE_LLVM_CODEGEN");
        for &(k, v) in extra_env {
            cmd.env(k, v);
        }
        cmd.output().unwrap()
    };

    // Default Forge attempt: fails naming `rustc_codegen_forge` so `forge-tool`
    // triggers LLVM fallback when allowed and refuses it under `--no-llvm-fallback`.
    let out = run(&[]);
    let err = String::from_utf8_lossy(&out.stderr);
    assert!(!out.status.success(), "expected unsupported-intrinsic error:\n{err}");
    assert!(err.contains("rustc_codegen_forge"), "error must name rustc_codegen_forge for fallback detection:\n{err}");
    assert!(err.contains("avx512.mask.getexp.ps.512"), "error should name the intrinsic:\n{err}");

    // Even with runtime AVX-512 masked, `-Ctarget-cpu=x86-64-v4` makes AVX-512
    // compile-time reachable, so Forge must still report an error rather than `abort()`.
    let masked = run(&[("FORGE_X86_EXPOSE", "avx,avx2,fma,ext")]);
    let masked_err = String::from_utf8_lossy(&masked.stderr);
    assert!(!masked.status.success(), "must not silently lower reachable AVX-512 intrinsic to abort():\n{masked_err}");
    assert!(masked_err.contains("rustc_codegen_forge"), "{masked_err}");

    // Inline LLVM retry (`__FORGE_LLVM_CODEGEN=1`) compiles the exact same command cleanly.
    let retry = run(&[("__FORGE_LLVM_CODEGEN", "1")]);
    assert!(
        retry.status.success(),
        "inline LLVM fallback failed:\n{}",
        String::from_utf8_lossy(&retry.stderr)
    );

    let _ = std::fs::remove_dir_all(&dir);
}

/// A change to the backend's CPU defaults can leave a green asm_target_features
/// node with the previous session's fingerprint (#1650). Ordinary functions
/// should never need that query, including generic instances from std.
#[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
#[test]
fn incremental_target_features_do_not_query_asm() {
    let Some(plugin) = plugin() else { return };
    let dir = scratch("incr-features");
    let src = dir.join("lib.rs");
    for revision in [1, 2] {
        std::fs::write(&src, format!(r#"
static INIT: std::sync::Once = std::sync::Once::new();

#[cfg_attr(target_arch = "aarch64", target_feature(enable = "dotprod"))]
#[cfg_attr(target_arch = "x86_64", target_feature(enable = "avx2"))]
pub unsafe fn run() -> u32 {{
    INIT.call_once(|| std::hint::black_box(()));
    {revision}
}}
"#)).unwrap();
        let out = rustc()
            .arg(format!("-Zcodegen-backend={}", plugin.display()))
            .args(["--crate-type=lib", "-Ccodegen-units=1", "-Zincremental-verify-ich", "-Zincremental-info"])
            .arg(format!("-Cincremental={}", dir.join("incr").display()))
            .arg("--out-dir")
            .arg(&dir)
            .arg(&src)
            .output()
            .unwrap();
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(out.status.success(), "revision {revision}: {stderr}");
        assert!(stderr.contains("codegen_fn_attrs"), "missing incremental statistics: {stderr}");
        assert!(!stderr.contains("asm_target_features"), "unexpected asm query: {stderr}");
    }
    let _ = std::fs::remove_dir_all(&dir);
}

/// Adding a new item in one module of an incremental build must not invalidate
/// unrelated CGUs (#1459). Reading `collect_and_partition_mono_items` inside
/// each CGU's `dep_graph.with_task` tied every CGU to the crate-wide partition
/// hash, forcing 100% of CGUs to re-lower whenever any item was added.
#[test]
fn incremental_cgu_reuse_survives_item_adding_edit() {
    let Some(plugin) = plugin() else { return };
    let dir = scratch("incr-cgu-reuse");
    let incr = dir.join("incr");
    let out_dir = dir.join("out");
    std::fs::create_dir_all(&out_dir).unwrap();
    let src = dir.join("lib.rs");

    let build_source = |with_extra: bool| {
        let mut s = String::new();
        for i in 0..16 {
            s.push_str(&format!(
                "pub mod m{i} {{\n    #[inline(never)]\n    pub fn f(x: u64) -> u64 {{ x.wrapping_mul({}).wrapping_add({}) }}\n",
                i + 3,
                i + 1,
            ));
            if with_extra && i == 0 {
                s.push_str("    #[inline(never)]\n    pub fn extra_item(x: u64) -> u64 { x.wrapping_add(99) }\n");
            }
            s.push_str("}\n");
        }
        s
    };

    let compile = || {
        let out = rustc()
            .arg(format!("-Zcodegen-backend={}", plugin.display()))
            .args(["--edition=2021", "--crate-type=lib", "--crate-name=incr_cgu_fixture", "-Cpanic=abort"])
            .arg("-C")
            .arg(format!("incremental={}", incr.display()))
            .arg("--out-dir")
            .arg(&out_dir)
            .arg(&src)
            .env("FORGE_TIME", "1")
            .env_remove("__FORGE_TIME_LOG")
            .output()
            .unwrap();
        let stderr = String::from_utf8_lossy(&out.stderr).into_owned();
        assert!(out.status.success(), "rustc failed:\n{stderr}");
        stderr
    };

    let count_lowered = |stderr: &str| {
        stderr
            .lines()
            .filter(|l| l.contains("cgu ") && l.contains(": MIR->IR"))
            .count()
    };

    // Cold incremental build: all 16 module CGUs are lowered.
    std::fs::write(&src, build_source(false)).unwrap();
    let cold_stderr = compile();
    let cold_cgus = count_lowered(&cold_stderr);
    assert!(
        cold_cgus >= 16,
        "expected at least 16 CGUs on cold incremental build, got {cold_cgus}:\n{cold_stderr}"
    );

    // Add a new `pub fn extra_item` in `m0` only and rebuild incrementally.
    std::fs::write(&src, build_source(true)).unwrap();
    let add_stderr = compile();
    let add_cgus = count_lowered(&add_stderr);
    assert!(
        (1..=2).contains(&add_cgus),
        "expected 1..=2 CGUs re-lowered after adding an item to m0, got {add_cgus} (cold had {cold_cgus}):\n{add_stderr}"
    );

    // Removing `extra_item` from `m0` should likewise keep unrelated CGUs green.
    std::fs::write(&src, build_source(false)).unwrap();
    let remove_stderr = compile();
    let remove_cgus = count_lowered(&remove_stderr);
    assert!(
        (1..=2).contains(&remove_cgus),
        "expected 1..=2 CGUs re-lowered after removing an item from m0, got {remove_cgus} (cold had {cold_cgus}):\n{remove_stderr}"
    );

    let _ = std::fs::remove_dir_all(&dir);
}

/// An edit of a crate attribute that codegen does not read leaves every unit
/// as it is. `#![no_builtins]`, which it reads, compiles them all again.
#[test]
fn incremental_cgu_reuse_survives_crate_attribute_edit() {
    let Some(plugin) = plugin() else { return };
    let dir = scratch("incr-crate-attr");
    std::fs::create_dir_all(dir.join("out")).unwrap();
    let src = dir.join("lib.rs");
    let lowered = |attribute: &str| {
        let mut s = format!("#![{attribute}]\n");
        for i in 0..8 {
            s.push_str(&format!("pub mod m{i} {{ #[inline(never)] pub fn f(x: u64) -> u64 {{ x.wrapping_mul({}) }} }}\n", i + 3));
        }
        std::fs::write(&src, s).unwrap();
        let out = rustc()
            .arg(format!("-Zcodegen-backend={}", plugin.display()))
            .args(["--edition=2021", "--crate-type=lib", "--crate-name=incr_attr_fixture", "-Cpanic=abort"])
            .arg(format!("-Cincremental={}", dir.join("incr").display()))
            .arg("--out-dir")
            .arg(dir.join("out"))
            .arg(&src)
            .env("FORGE_TIME", "1")
            .env_remove("__FORGE_TIME_LOG")
            .output()
            .unwrap();
        let stderr = String::from_utf8_lossy(&out.stderr).into_owned();
        assert!(out.status.success(), "rustc failed:\n{stderr}");
        stderr.lines().filter(|l| l.contains("cgu ") && l.contains(": MIR->IR")).count()
    };
    let cold = lowered("allow(unused)");
    assert!(cold >= 8, "{cold} units lowered by the first build");
    assert_eq!(lowered("allow(unused_mut)"), 0);
    assert_eq!(lowered("no_builtins"), cold);
    assert_eq!(lowered("allow(unused)"), cold);
    let _ = std::fs::remove_dir_all(&dir);
}

/// Per-CGU codegen joins `forge_ir::threads` (`threads: 0`) so straggler CGUs
/// can fan out across free jobserver tokens (#1459). Compiling an incremental
/// multi-function 2-CGU crate with `FORGE_CODEGEN_THREADS=1` vs `=8` must
/// produce byte-for-byte identical `.o` and `.rlib` outputs, while crossing
/// `compile_functions_with_layout`'s `> 2000` IR-instruction threshold so the
/// parallel worker path genuinely runs under `=8`.
#[test]
fn per_cgu_parallel_codegen_is_deterministic_across_thread_counts() {
    let Some(plugin) = plugin() else { return };
    let dir = scratch("per-cgu-parallel-det");
    let incr = dir.join("incr");
    let out_dir = dir.join("out");
    let src = dir.join("lib.rs");

    // Two modules -> two CGUs in an incremental build. Each module holds 48
    // `#[inline(never)]` functions with enough branches and arithmetic that
    // each CGU stays well above the 2000-instruction parallel threshold even
    // after `-Copt-level=1` optimization.
    let mut source = String::new();
    for (mod_idx, mod_name) in ["a", "b"].into_iter().enumerate() {
        source.push_str(&format!("pub mod {mod_name} {{\n"));
        for i in 0..48u64 {
            let k1 = (mod_idx as u64 + 1).wrapping_mul(0x9e37_79b9_7f4a_7c15u64).wrapping_add(i * 2 + 1);
            let k2 = (mod_idx as u64 + 3).wrapping_mul(0xbf58_476d_1ce4_e5b9u64).wrapping_add(i * 4 + 3);
            let k3 = (mod_idx as u64 + 5).wrapping_mul(0x94d0_49bb_1331_11ebu64).wrapping_add(i * 6 + 5);
            source.push_str(&format!(
                r#"
    #[inline(never)]
    pub fn f_{i}(mut x: u64, mut y: u64, slice: &[u64; 8]) -> u64 {{
        let mut acc = x.wrapping_mul({k1}) ^ y.wrapping_add({k2});
        let mut idx = 0usize;
        while idx < 8 {{
            let v = slice[idx];
            if (acc ^ v) & 1 != 0 {{
                x = x.rotate_left(((idx as u32) + 7) & 31).wrapping_add(v.wrapping_mul({k3}));
                acc = acc.wrapping_mul({k1}).wrapping_add(x ^ (y >> 3));
            }} else {{
                y = y.rotate_right(((idx as u32) + 11) & 31).wrapping_sub(v ^ {k2});
                acc = (acc ^ y).wrapping_add(x.wrapping_mul({k3}));
            }}
            if (acc & 6) == 2 {{
                acc ^= x.wrapping_add(y).rotate_left(13);
            }} else if (acc & 6) == 4 {{
                acc = acc.wrapping_sub(x ^ y.rotate_right(9));
            }} else {{
                acc = acc.wrapping_add((x & y).wrapping_mul({k1}));
            }}
            idx += 1;
        }}
        acc ^ x.rotate_left(17) ^ y.rotate_right(19)
    }}
"#
            ));
        }
        source.push_str("}\n");
    }
    std::fs::write(&src, source).unwrap();

    let run = |opt_flag: &str, incremental: bool, threads: &str| {
        let _ = std::fs::remove_dir_all(&incr);
        let _ = std::fs::remove_dir_all(&out_dir);
        std::fs::create_dir_all(&out_dir).unwrap();
        let mut cmd = rustc();
        cmd.arg(format!("-Zcodegen-backend={}", plugin.display()))
            .args([
                "--edition=2021",
                "--crate-type=rlib",
                "--crate-name=per_cgu_det",
                "-Ccodegen-units=2",
                "-Cpanic=abort",
                "--emit=link,llvm-ir",
            ])
            .arg(format!("-Copt-level={opt_flag}"));
        if incremental {
            cmd.arg("-C").arg(format!("incremental={}", incr.display()));
        }
        let out = cmd
            .arg("--out-dir")
            .arg(&out_dir)
            .arg(&src)
            // Clear inherited jobserver variables so `FORGE_CODEGEN_THREADS`
            // directly controls `forge_ir::threads::limit()`.
            .env_remove("CARGO_MAKEFLAGS")
            .env_remove("MAKEFLAGS")
            .env_remove("MFLAGS")
            .env_remove("FORGE_NO_JOBSERVER_THREADS")
            .env_remove("FORGE_OPT")
            .env_remove("__FORGE_TIME_LOG")
            .env("FORGE_TIME", "1")
            .env("FORGE_CODEGEN_THREADS", threads)
            .output()
            .unwrap();
        let stderr = String::from_utf8_lossy(&out.stderr).into_owned();
        assert!(out.status.success(), "-O{opt_flag} incr={incremental} threads={threads} failed:\n{stderr}");

        let mut irs: Vec<(String, String)> = Vec::new();
        let mut rlib: Option<Vec<u8>> = None;
        for entry in std::fs::read_dir(&out_dir).unwrap() {
            let path = entry.unwrap().path();
            let name = path.file_name().unwrap().to_string_lossy().into_owned();
            match path.extension().and_then(|e| e.to_str()) {
                Some("ll") => irs.push((name, std::fs::read_to_string(&path).unwrap())),
                Some("rlib") => rlib = Some(std::fs::read(&path).unwrap()),
                _ => {}
            }
        }
        irs.sort_by(|a, b| a.0.cmp(&b.0));
        let rlib = rlib.expect("expected .rlib output");

        // Extract every per-CGU `.o` object from the rlib archive. In
        // incremental builds rustc names CGU objects
        // `<crate>.<cgu>.<session_disambiguator>.rcgu.o`, so normalize the
        // key to `<crate>.<cgu>` when matching across fresh incremental dirs.
        let archive = object::read::archive::ArchiveFile::parse(&*rlib).unwrap();
        let mut objs: Vec<(String, Vec<u8>)> = Vec::new();
        for member in archive.members() {
            let member = member.unwrap();
            let name = String::from_utf8_lossy(member.name()).into_owned();
            if name.ends_with(".o") {
                let key = if incremental {
                    let mut parts = name.split('.');
                    let krate = parts.next().unwrap_or("");
                    let cgu = parts.next().unwrap_or("");
                    format!("{krate}.{cgu}")
                } else {
                    name
                };
                objs.push((key, member.data(&*rlib).unwrap().to_vec()));
            }
        }
        objs.sort_by(|a, b| a.0.cmp(&b.0));
        (objs, rlib, irs, stderr)
    };

    // Incremental -O0 and -O1 (per-CGU `.o` objects), plus non-incremental -O0
    // (full `.rlib` + `.o` objects, without rustc's random incremental session
    // disambiguator in member filenames).
    for (opt_flag, opt_level, incremental) in [
        ("0", forge::OptLevel::O0, true),
        ("1", forge::OptLevel::O1, true),
        ("0", forge::OptLevel::O0, false),
    ] {
        let (objs_1, rlib_1, irs_1, stderr_1) = run(opt_flag, incremental, "1");
        let (objs_8, rlib_8, _irs_8, stderr_8) = run(opt_flag, incremental, "8");

        let min_cgus = if incremental { 2 } else { 1 };
        let cgu_count = stderr_1.lines().filter(|l| l.contains("cgu ") && l.contains("backend ")).count();
        assert!(
            cgu_count >= min_cgus,
            "-O{opt_flag} incr={incremental}: expected at least {min_cgus} CGUs, got {cgu_count}:\n{stderr_1}"
        );
        assert!(
            objs_1.len() >= min_cgus,
            "-O{opt_flag} incr={incremental}: expected at least {min_cgus} per-CGU .o members in rlib, got {}",
            objs_1.len()
        );

        // Verify that at least one CGU exceeds `compile_functions_with_layout`'s
        // 2000-instruction threshold (even after optimization) so `=8` genuinely
        // enters the parallel worker path (`1 + total / 2000 > 1`).
        let mut max_cgu_insts = 0usize;
        let mut max_cgu_funcs = 0usize;
        for (_name, ir_text) in &irs_1 {
            let mut m = forge_ir::parse::parse_module(ir_text).unwrap();
            forge::optimize_module(&mut m, opt_level);
            let funcs = m.defined_funcs().count();
            let insts: usize = m.defined_funcs().map(|(_, f)| f.num_live_insts()).sum();
            if insts > max_cgu_insts {
                max_cgu_insts = insts;
                max_cgu_funcs = funcs;
            }
        }
        assert!(
            max_cgu_insts > 2000 && max_cgu_funcs >= 2,
            "-O{opt_flag} incr={incremental}: expected a CGU with >2000 live IR insts and >=2 funcs to trigger parallel codegen, got max_cgu_insts={max_cgu_insts}, max_cgu_funcs={max_cgu_funcs}"
        );

        assert_eq!(
            objs_1.len(),
            objs_8.len(),
            "-O{opt_flag} incr={incremental}: object file count mismatch between threads=1 and threads=8"
        );
        for ((name_1, bytes_1), (name_8, bytes_8)) in objs_1.iter().zip(objs_8.iter()) {
            assert_eq!(name_1, name_8, "-O{opt_flag} incr={incremental}: object CGU key mismatch");
            assert_eq!(
                bytes_1, bytes_8,
                "-O{opt_flag} incr={incremental}: object {name_1} differed between FORGE_CODEGEN_THREADS=1 and =8\nstderr_1:\n{stderr_1}\nstderr_8:\n{stderr_8}"
            );
        }
        if !incremental {
            assert_eq!(
                rlib_1, rlib_8,
                "-O{opt_flag}: rlib differed between FORGE_CODEGEN_THREADS=1 and =8"
            );
        }
    }

    let _ = std::fs::remove_dir_all(&dir);
}

/// Opt-in per-CGU function opt/codegen cache (`FORGE_CGU_CACHE=1` and
/// `FORGE_CGU_CACHE=verify`) for incremental O1+ builds:
/// - Build 1 populates `<cache>/cgu/<key>.{early,bodies,codegen}`.
/// - A new function reuses every other one.
/// - Editing one function body reuses unchanged functions from the cache and
///   produces byte-for-byte identical `.o` output to a fresh no-cache build.
/// - `FORGE_CGU_CACHE=verify` validates cached output against fresh compile.
/// - Changing `FORGE_OPT`, opt-level, or debuginfo never falsely hits an old
///   cache entry, and `-O0` skips the per-CGU cache.
#[test]
fn per_cgu_body_cache_reuses_unchanged_functions_and_matches_fresh_bytes() {
    let Some(plugin) = plugin() else { return };
    let dir = scratch("cgu-body-cache");
    let src = dir.join("lib.rs");
    let cache_dir = dir.join("lto-cache");
    std::fs::create_dir_all(&cache_dir).unwrap();

    // Generate 20 non-trivial exported functions in a single module/CGU so
    // each exceeds the 32-instruction cache floor even after O1 optimization.
    // Editing only the last function keeps earlier functions' source lines
    // unchanged, allowing debuginfo=2 builds to hit unchanged functions too.
    let write_source_with = |added: &str, last_bias: u64| {
        let mut s = format!("#![allow(dead_code)]\n{added}");
        for idx in 0..20usize {
            let bias = if idx == 19 { last_bias } else { (idx as u64).wrapping_mul(17).wrapping_add(1) };
            s.push_str(&format!(
                r#"
#[inline(never)]
pub fn work_{idx}(mut x: u64, mut y: u64, n: usize) -> u64 {{
    let mut acc = {bias}u64;
    for i in 0..n {{
        let k = (i as u64).wrapping_add({idx}u64);
        x = x.wrapping_mul(0x9e37_79b9_7f4a_7c15).wrapping_add(y ^ k);
        y = y.rotate_left(((i + {idx}) & 31) as u32).wrapping_add(x);
        if (x ^ y) & 1 != 0 {{
            acc = acc.wrapping_add(x ^ y.rotate_right(7));
        }} else {{
            acc = acc.wrapping_sub(y ^ x.rotate_left(11));
        }}
        acc ^= acc >> 17;
    }}
    acc ^ x.rotate_left(13) ^ y.rotate_right(19)
}}
"#
            ));
        }
        std::fs::write(&src, s).unwrap();
    };
    let write_source = |last_bias: u64| write_source_with("", last_bias);

    let parse_cache_stats = |stderr: &str| -> Option<[(usize, usize); 3]> {
        for line in stderr.lines() {
            let Some(rest) = line.split("cgu-cache ").nth(1) else {
                continue;
            };
            let mut parts = rest.split_whitespace();
            let mut phases = [(0usize, 0usize); 3];
            for (slot, label) in phases.iter_mut().zip(["early", "bodies", "codegen"]) {
                assert_eq!(parts.next(), Some(label), "unexpected cgu-cache line: {line}");
                let frac = parts.next().unwrap_or_else(|| panic!("missing fraction in: {line}"));
                let (h, t) = frac.split_once('/').unwrap_or_else(|| panic!("bad fraction in: {line}"));
                *slot = (h.parse().unwrap(), t.parse().unwrap());
            }
            return Some(phases);
        }
        None
    };

    let extract_objs = |rlib: &[u8]| -> Vec<(String, Vec<u8>)> {
        let archive = object::read::archive::ArchiveFile::parse(rlib).unwrap();
        let mut objs = Vec::new();
        for member in archive.members() {
            let member = member.unwrap();
            let name = String::from_utf8_lossy(member.name()).into_owned();
            if name.ends_with(".o") {
                let mut parts = name.split('.');
                let krate = parts.next().unwrap_or("");
                let cgu = parts.next().unwrap_or("");
                objs.push((format!("{krate}.{cgu}"), member.data(rlib).unwrap().to_vec()));
            }
        }
        objs.sort_by(|a, b| a.0.cmp(&b.0));
        objs
    };

    let compile = |tag: &str, opt: &str, debuginfo: Option<&str>, incr_dir: &Path, cgu_cache: Option<&str>, forge_opt: Option<&str>| {
        let out_dir = dir.join(format!("out-{tag}"));
        let _ = std::fs::remove_dir_all(&out_dir);
        std::fs::create_dir_all(&out_dir).unwrap();
        let mut cmd = rustc();
        for (k, _) in std::env::vars_os() {
            if k.to_str().is_none_or(|s| s.starts_with("FORGE_") || s.starts_with("__FORGE_")) {
                cmd.env_remove(k);
            }
        }
        cmd.arg(format!("-Zcodegen-backend={}", plugin.display()))
            .args([
                "--edition=2021",
                "--crate-type=rlib",
                "--crate-name=cgu_cache_demo",
                "-Ccodegen-units=1",
                "-Cpanic=abort",
            ])
            .arg(format!("-Copt-level={opt}"))
            .arg(format!("-Cincremental={}", incr_dir.display()))
            .arg("--out-dir")
            .arg(&out_dir)
            .arg(&src)
            .env("FORGE_TIME", "1")
            .env("__FORGE_LTO_CACHE", &cache_dir)
            .env("__FORGE_LTO_CACHE_ID", "test-cgu-cache-id-v1");
        if let Some(dbg) = debuginfo {
            cmd.arg(format!("-Cdebuginfo={dbg}"));
        }
        if let Some(mode) = cgu_cache {
            cmd.env("FORGE_CGU_CACHE", mode);
        }
        if let Some(fo) = forge_opt {
            cmd.env("FORGE_OPT", fo);
        }
        let out = cmd.output().unwrap();
        let stderr = String::from_utf8_lossy(&out.stderr).into_owned();
        assert!(out.status.success(), "{tag} failed:\n{stderr}");
        let rlib = std::fs::read(out_dir.join("libcgu_cache_demo.rlib")).unwrap();
        let objs = extract_objs(&rlib);
        assert!(!objs.is_empty(), "{tag}: expected .o member in rlib");
        (objs, stderr)
    };

    // 1. Cold O1 build populates `<cache>/cgu/*.{early,bodies,codegen}`.
    let incr_cached = dir.join("incr-cached");
    write_source(101);
    let (_, cold_stderr) = compile("o1-cold", "1", None, &incr_cached, Some("1"), None);
    let cold_stats = parse_cache_stats(&cold_stderr)
        .unwrap_or_else(|| panic!("expected cgu-cache stats on cold O1 build:\n{cold_stderr}"));
    for (phase, (hits, total)) in ["early", "bodies", "codegen"].into_iter().zip(cold_stats) {
        assert_eq!(hits, 0, "cold O1 {phase} should have 0 hits:\n{cold_stderr}");
        assert!(total >= 16, "cold O1 {phase} expected >= 16 cached functions, got {total}:\n{cold_stderr}");
    }
    let cgu_dir = cache_dir.join("cgu");
    assert!(cgu_dir.is_dir(), "expected {} directory to be created", cgu_dir.display());
    let has_ext = |ext: &str| {
        std::fs::read_dir(&cgu_dir)
            .unwrap()
            .filter_map(Result::ok)
            .any(|e| e.path().extension().and_then(|x| x.to_str()) == Some(ext))
    };
    assert!(has_ext("early") && has_ext("bodies") && has_ext("codegen"), "expected .early/.bodies/.codegen snapshots under {}", cgu_dir.display());

    // 2. Edit 1 function body -> warm O1 build hits unchanged functions and
    //    produces byte-identical `.o` output to a fresh no-cache compile.
    write_source(202);
    let (warm_objs, warm_stderr) = compile("o1-warm", "1", None, &incr_cached, Some("1"), None);
    let warm_stats = parse_cache_stats(&warm_stderr)
        .unwrap_or_else(|| panic!("expected cgu-cache stats on warm O1 build:\n{warm_stderr}"));
    for (phase, (hits, total)) in ["early", "bodies", "codegen"].into_iter().zip(warm_stats) {
        assert!(
            hits >= 15 && hits < total,
            "warm O1 {phase} expected >= 15 hits and at least 1 miss for edited fn, got {hits}/{total}:\n{warm_stderr}"
        );
    }

    let incr_fresh = dir.join("incr-fresh");
    let (fresh_objs, fresh_stderr) = compile("o1-fresh", "1", None, &incr_fresh, Some("0"), None);
    assert!(parse_cache_stats(&fresh_stderr).is_none(), "FORGE_CGU_CACHE=0 must stay off:\n{fresh_stderr}");
    assert_eq!(warm_objs, fresh_objs, "cached O1 .o output must be byte-identical to fresh compile");

    // 3. `FORGE_CGU_CACHE=verify` compiles cached + fresh and asserts byte parity.
    let incr_verify = dir.join("incr-verify");
    write_source(303);
    let (verify_objs, verify_stderr) = compile("o1-verify", "1", None, &incr_verify, Some("verify"), None);
    let verify_stats = parse_cache_stats(&verify_stderr)
        .unwrap_or_else(|| panic!("expected cgu-cache stats on verify O1 build:\n{verify_stderr}"));
    assert!(
        verify_stats.iter().all(|&(h, t)| h >= 15 && h < t),
        "verify O1 expected warm hits on unchanged fns, got {verify_stats:?}:\n{verify_stderr}"
    );
    let incr_verify_fresh = dir.join("incr-verify-fresh");
    let (verify_fresh_objs, _) = compile("o1-verify-fresh", "1", None, &incr_verify_fresh, Some("0"), None);
    assert_eq!(verify_objs, verify_fresh_objs);

    //    A new function, with a static and a callee of its own, changes no
    //    other function: it is the only one to compile.
    write_source_with(
        "static ADDED: [u64; 4] = [3, 5, 7, 11];\nextern \"C\" { fn added_callee(x: u64) -> u64; }\n\
         #[inline(never)]\npub fn added(x: u64, i: usize) -> u64 { unsafe { added_callee(x) ^ ADDED[i & 3] } }\n",
        303,
    );
    let (added_objs, added_stderr) = compile("o1-added", "1", None, &incr_verify, Some("verify"), None);
    let added_stats = parse_cache_stats(&added_stderr)
        .unwrap_or_else(|| panic!("expected cgu-cache stats after a new function:\n{added_stderr}"));
    for (phase, ((hits, total), (_, before))) in ["early", "bodies", "codegen"].into_iter().zip(added_stats.into_iter().zip(verify_stats)) {
        assert!(hits == before && total <= before + 1, "{phase} after a new function: {hits}/{total}, {before} before:\n{added_stderr}");
    }
    let (added_fresh_objs, _) = compile("o1-added-fresh", "1", None, &dir.join("incr-added-fresh"), Some("0"), None);
    assert_eq!(added_objs, added_fresh_objs);
    write_source(303);

    // 4. Unknown `FORGE_*` knob (`FORGE_OPT`) disables `cache_root()` automatically.
    let incr_forge_opt = dir.join("incr-forge-opt");
    let (_, forge_opt_stderr) = compile("forge-opt", "1", None, &incr_forge_opt, Some("1"), Some("2"));
    assert!(
        parse_cache_stats(&forge_opt_stderr).is_none(),
        "FORGE_OPT must disable per-CGU cache via cache_root():\n{forge_opt_stderr}"
    );

    // 5. `-O0` uses its own per-CGU cache scope (0 hits against O1), hits
    //    unchanged functions on a warm edit, and matches fresh `-O0` output.
    let incr_o0 = dir.join("incr-o0");
    let (o0_cold_objs, o0_cold_stderr) = compile("o0-cold", "0", None, &incr_o0, Some("1"), None);
    let o0_cold_stats = parse_cache_stats(&o0_cold_stderr)
        .unwrap_or_else(|| panic!("expected cgu-cache stats on cold -O0 build:\n{o0_cold_stderr}"));
    assert_eq!(o0_cold_stats[0], (0, 0), "-O0 has no early opt cache phase:\n{o0_cold_stderr}");
    assert_eq!(o0_cold_stats[1], (0, 0), "-O0 has no late bodies cache phase:\n{o0_cold_stderr}");
    assert_eq!(o0_cold_stats[2].0, 0, "-O0 cold run must not hit O1 cache:\n{o0_cold_stderr}");
    assert!(
        o0_cold_stats[2].1 >= 16,
        "-O0 cold run expected >= 16 codegen entries, got {:?}:\n{o0_cold_stderr}",
        o0_cold_stats[2]
    );
    write_source(404);
    let (o0_warm_objs, o0_warm_stderr) = compile("o0-warm", "0", None, &incr_o0, Some("verify"), None);
    let o0_warm_stats = parse_cache_stats(&o0_warm_stderr)
        .unwrap_or_else(|| panic!("expected cgu-cache stats on warm -O0 build:\n{o0_warm_stderr}"));
    assert!(
        o0_warm_stats[2].0 >= 15 && o0_warm_stats[2].0 < o0_warm_stats[2].1,
        "warm -O0 codegen expected >= 15 hits and at least 1 miss for edited fn, got {:?}:\n{o0_warm_stderr}",
        o0_warm_stats[2]
    );
    let (o0_fresh_objs, _) = compile("o0-fresh", "0", None, &dir.join("incr-o0-fresh"), Some("0"), None);
    assert_eq!(o0_warm_objs, o0_fresh_objs, "cached -O0 .o output must match fresh -O0");
    let _ = o0_cold_objs;
    write_source(303);

    // 6. Changing opt-level (`-O2`) gets its own scope key (0 hits against O1)
    //    and matches a fresh O2 compile byte-for-byte.
    let incr_o2 = dir.join("incr-o2");
    let (o2_cached, o2_stderr) = compile("o2-cached", "2", None, &incr_o2, Some("1"), None);
    let o2_stats = parse_cache_stats(&o2_stderr)
        .unwrap_or_else(|| panic!("expected cgu-cache stats on O2 build:\n{o2_stderr}"));
    assert!(
        o2_stats.iter().all(|&(h, t)| h == 0 && t >= 16),
        "O2 must not hit O1 cache, got {o2_stats:?}:\n{o2_stderr}"
    );
    let incr_o2_fresh = dir.join("incr-o2-fresh");
    let (o2_fresh, _) = compile("o2-fresh", "2", None, &incr_o2_fresh, Some("0"), None);
    assert_eq!(o2_cached, o2_fresh, "cached O2 .o must match fresh O2");

    // 7. Changing debuginfo (`-Cdebuginfo=2`) gets its own scope key (0 hits
    //    against debuginfo=0), then a 1-fn edit hits and passes `verify`.
    let incr_dbg = dir.join("incr-dbg");
    let (_, dbg_cold_stderr) = compile("dbg-cold", "1", Some("2"), &incr_dbg, Some("1"), None);
    let dbg_cold_stats = parse_cache_stats(&dbg_cold_stderr)
        .unwrap_or_else(|| panic!("expected cgu-cache stats on debuginfo=2 build:\n{dbg_cold_stderr}"));
    assert!(
        dbg_cold_stats.iter().all(|&(h, t)| h == 0 && t >= 16),
        "debuginfo=2 must not hit debuginfo=0 cache, got {dbg_cold_stats:?}:\n{dbg_cold_stderr}"
    );
    write_source(404);
    let (_, dbg_warm_stderr) = compile("dbg-warm", "1", Some("2"), &incr_dbg, Some("verify"), None);
    let dbg_warm_stats = parse_cache_stats(&dbg_warm_stderr)
        .unwrap_or_else(|| panic!("expected cgu-cache stats on warm debuginfo=2 verify build:\n{dbg_warm_stderr}"));
    assert!(
        dbg_warm_stats.iter().all(|&(h, t)| h >= 15 && h < t),
        "warm debuginfo=2 verify build expected >= 15 hits, got {dbg_warm_stats:?}:\n{dbg_warm_stderr}"
    );

    let _ = std::fs::remove_dir_all(&dir);
}

/// Hardening test for `FORGE_CGU_CACHE=verify` across multi-CGU O1 and O2
/// builds with a 1-function edit, plus cache isolation when changing `FORGE_OPT`,
/// target features (`-Ctarget-feature`), or debuginfo (`-Cdebuginfo`).
#[test]
fn per_cgu_body_cache_multi_cgu_verify_and_target_features_isolation() {
    let Some(plugin) = plugin() else { return };
    let dir = scratch("cgu-body-cache-multi");
    let src = dir.join("lib.rs");
    let cache_dir = dir.join("lto-cache");
    std::fs::create_dir_all(&cache_dir).unwrap();

    // Two distinct submodules, each with 18 non-trivial functions, compiled with
    // `-Ccodegen-units=4` so multiple CGUs cross the 16-function cache floor.
    let write_multi_source = |mod_b_bias: u64| {
        let mut s = String::from("#![allow(dead_code)]\n");
        for (mod_name, is_edited) in [("alpha", false), ("beta", true)] {
            s.push_str(&format!("pub mod {mod_name} {{\n"));
            for idx in 0..18usize {
                let bias = if is_edited && idx == 17 {
                    mod_b_bias
                } else {
                    (idx as u64).wrapping_mul(31).wrapping_add(if is_edited { 7 } else { 3 })
                };
                s.push_str(&format!(
                    r#"
#[inline(never)]
pub fn calc_{idx}(mut a: u64, mut b: u64, n: usize) -> u64 {{
    let mut acc = {bias}u64;
    for i in 0..n {{
        let k = (i as u64).wrapping_add({idx}u64);
        a = a.wrapping_mul(0x9e37_79b9_7f4a_7c15).wrapping_add(b ^ k);
        b = b.rotate_left(((i + {idx}) & 31) as u32).wrapping_add(a);
        if (a ^ b) & 1 != 0 {{
            acc = acc.wrapping_add(a ^ b.rotate_right(5));
        }} else {{
            acc = acc.wrapping_sub(b ^ a.rotate_left(9));
        }}
        acc ^= acc >> 13;
    }}
    acc ^ a.rotate_left(11) ^ b.rotate_right(17)
}}
"#
                ));
            }
            s.push_str("}\n");
        }
        std::fs::write(&src, s).unwrap();
    };

    let parse_all_cache_stats = |stderr: &str| -> Vec<[(usize, usize); 3]> {
        let mut out = Vec::new();
        for line in stderr.lines() {
            let Some(rest) = line.split("cgu-cache ").nth(1) else {
                continue;
            };
            let mut parts = rest.split_whitespace();
            let mut phases = [(0usize, 0usize); 3];
            for (slot, label) in phases.iter_mut().zip(["early", "bodies", "codegen"]) {
                assert_eq!(parts.next(), Some(label), "unexpected cgu-cache line: {line}");
                let frac = parts.next().unwrap_or_else(|| panic!("missing fraction in: {line}"));
                let (h, t) = frac.split_once('/').unwrap_or_else(|| panic!("bad fraction in: {line}"));
                *slot = (h.parse().unwrap(), t.parse().unwrap());
            }
            out.push(phases);
        }
        out
    };

    let extract_objs = |rlib: &[u8]| -> Vec<(String, Vec<u8>)> {
        let archive = object::read::archive::ArchiveFile::parse(rlib).unwrap();
        let mut objs = Vec::new();
        for member in archive.members() {
            let member = member.unwrap();
            let name = String::from_utf8_lossy(member.name()).into_owned();
            if name.ends_with(".o") {
                let mut parts = name.split('.');
                let krate = parts.next().unwrap_or("");
                let cgu = parts.next().unwrap_or("");
                objs.push((format!("{krate}.{cgu}"), member.data(rlib).unwrap().to_vec()));
            }
        }
        objs.sort_by(|a, b| a.0.cmp(&b.0));
        objs
    };

    let compile = |tag: &str,
                   opt: &str,
                   debuginfo: Option<&str>,
                   target_feature: Option<&str>,
                   incr_dir: &Path,
                   cgu_cache: Option<&str>,
                   forge_opt: Option<&str>| {
        let out_dir = dir.join(format!("out-{tag}"));
        let _ = std::fs::remove_dir_all(&out_dir);
        std::fs::create_dir_all(&out_dir).unwrap();
        let mut cmd = rustc();
        for (k, _) in std::env::vars_os() {
            if k.to_str().is_none_or(|s| s.starts_with("FORGE_") || s.starts_with("__FORGE_")) {
                cmd.env_remove(k);
            }
        }
        cmd.arg(format!("-Zcodegen-backend={}", plugin.display()))
            .args([
                "--edition=2021",
                "--crate-type=rlib",
                "--crate-name=cgu_cache_multi",
                "-Ccodegen-units=4",
                "-Cpanic=abort",
            ])
            .arg(format!("-Copt-level={opt}"))
            .arg(format!("-Cincremental={}", incr_dir.display()))
            .arg("--out-dir")
            .arg(&out_dir)
            .arg(&src)
            .env("FORGE_TIME", "1")
            .env("__FORGE_LTO_CACHE", &cache_dir)
            .env("__FORGE_LTO_CACHE_ID", "test-multi-cgu-cache-id-v1");
        if let Some(dbg) = debuginfo {
            cmd.arg(format!("-Cdebuginfo={dbg}"));
        }
        if let Some(tf) = target_feature {
            cmd.arg(format!("-Ctarget-feature={tf}"));
        }
        if let Some(mode) = cgu_cache {
            cmd.env("FORGE_CGU_CACHE", mode);
        }
        if let Some(fo) = forge_opt {
            cmd.env("FORGE_OPT", fo);
        }
        let out = cmd.output().unwrap();
        let stderr = String::from_utf8_lossy(&out.stderr).into_owned();
        assert!(out.status.success(), "{tag} failed:\n{stderr}");
        let rlib = std::fs::read(out_dir.join("libcgu_cache_multi.rlib")).unwrap();
        let objs = extract_objs(&rlib);
        assert!(objs.len() >= 2, "{tag}: expected multiple CGU .o members, got {}", objs.len());
        (objs, stderr)
    };

    // 1. Multi-CGU O1 and O2: cold populate -> 1-function edit -> `FORGE_CGU_CACHE=verify`
    //    produces 0 byte mismatches and matches fresh `FORGE_CGU_CACHE=0` byte-for-byte.
    for opt in ["1", "2"] {
        let incr_dir = dir.join(format!("incr-o{opt}"));
        write_multi_source(100);
        let (_, cold_stderr) = compile(&format!("o{opt}-cold"), opt, None, None, &incr_dir, Some("1"), None);
        let cold_stats = parse_all_cache_stats(&cold_stderr);
        assert!(
            cold_stats.len() >= 2,
            "O{opt} cold: expected >= 2 cached CGUs, got {cold_stats:?}:\n{cold_stderr}"
        );
        assert!(
            cold_stats.iter().all(|cgu| cgu.iter().all(|&(h, t)| h == 0 && t >= 16)),
            "O{opt} cold: expected 0 hits across all CGUs, got {cold_stats:?}:\n{cold_stderr}"
        );

        // Edit 1 function in `beta`, run `FORGE_CGU_CACHE=verify`.
        write_multi_source(200);
        let (verify_objs, verify_stderr) =
            compile(&format!("o{opt}-verify"), opt, None, None, &incr_dir, Some("verify"), None);
        assert!(
            !verify_stderr.contains("FORGE_CGU_CACHE=verify mismatch"),
            "O{opt} verify reported byte mismatch:\n{verify_stderr}"
        );
        let verify_stats = parse_all_cache_stats(&verify_stderr);
        assert!(
            verify_stats.iter().any(|cgu| cgu.iter().all(|&(h, _)| h >= 15)),
            "O{opt} verify: expected warm hits on unchanged functions, got {verify_stats:?}:\n{verify_stderr}"
        );

        let incr_fresh = dir.join(format!("incr-o{opt}-fresh"));
        let (fresh_objs, _) = compile(&format!("o{opt}-fresh"), opt, None, None, &incr_fresh, Some("0"), None);
        assert_eq!(verify_objs, fresh_objs, "O{opt} multi-CGU verify output must match fresh compile");
    }

    // 2. Changing target features must never hit the baseline cache key.
    let extra_feature = if cfg!(target_arch = "aarch64") {
        "+crc"
    } else if cfg!(target_arch = "x86_64") {
        "+popcnt"
    } else {
        ""
    };
    if !extra_feature.is_empty() {
        let incr_tf = dir.join("incr-tf");
        let (tf_objs, tf_stderr) =
            compile("o2-tf", "2", None, Some(extra_feature), &incr_tf, Some("verify"), None);
        let tf_stats = parse_all_cache_stats(&tf_stderr);
        assert!(
            tf_stats.len() >= 2 && tf_stats.iter().all(|cgu| cgu.iter().all(|&(h, _)| h == 0)),
            "target-feature={extra_feature} must not hit baseline O2 cache, got {tf_stats:?}:\n{tf_stderr}"
        );
        let incr_tf_fresh = dir.join("incr-tf-fresh");
        let (tf_fresh, _) =
            compile("o2-tf-fresh", "2", None, Some(extra_feature), &incr_tf_fresh, Some("0"), None);
        assert_eq!(tf_objs, tf_fresh, "target-feature={extra_feature} output must match fresh");
    }

    // 3. Changing `FORGE_OPT` disables cache_root() automatically (never returns stale body).
    let incr_fopt = dir.join("incr-fopt");
    let (_, fopt_stderr) = compile("o2-fopt", "2", None, None, &incr_fopt, Some("verify"), Some("1"));
    assert!(
        parse_all_cache_stats(&fopt_stderr).is_empty(),
        "FORGE_OPT must disable per-CGU cache:\n{fopt_stderr}"
    );

    // 4. Changing `-Cdebuginfo=2` gets a fresh scope key (0 hits against debuginfo=0).
    let incr_dbg = dir.join("incr-dbg");
    let (_, dbg_stderr) = compile("o2-dbg", "2", Some("2"), None, &incr_dbg, Some("verify"), None);
    let dbg_stats = parse_all_cache_stats(&dbg_stderr);
    assert!(
        dbg_stats.len() >= 2 && dbg_stats.iter().all(|cgu| cgu.iter().all(|&(h, _)| h == 0)),
        "debuginfo=2 must not hit debuginfo=0 cache, got {dbg_stats:?}:\n{dbg_stderr}"
    );

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn core_prefetch_intrinsics_lower_to_x86_64_hints() {
    let Some(plugin) = plugin() else { return };
    let Some(target) = [
        "x86_64-apple-darwin",
        "x86_64-unknown-linux-gnu",
        "x86_64-pc-windows-msvc",
        "x86_64-pc-windows-gnu",
    ]
    .into_iter()
    .find(|t| has_target_core(t)) else {
        eprintln!("skipped: no x86_64 core sysroot installed");
        return;
    };
    let dir = scratch("core-prefetch-x86");
    let src = dir.join("probe.rs");
    std::fs::write(
        &src,
        r#"
#![no_std]
#![feature(core_intrinsics, hint_prefetch)]
#![allow(internal_features)]

use core::hint::{self, Locality};
use core::intrinsics;

#[unsafe(no_mangle)]
pub extern "C" fn read_l0(p: *const u8) -> u32 { intrinsics::prefetch_read_data::<u8, 0>(p); 1 }
#[unsafe(no_mangle)]
pub extern "C" fn read_l1(p: *const u8) -> u32 { intrinsics::prefetch_read_data::<u8, 1>(p); 2 }
#[unsafe(no_mangle)]
pub extern "C" fn read_l2(p: *const u8) -> u32 { intrinsics::prefetch_read_data::<u8, 2>(p); 3 }
#[unsafe(no_mangle)]
pub extern "C" fn read_l3(p: *const u8) -> u32 { intrinsics::prefetch_read_data::<u8, 3>(p); 4 }

#[unsafe(no_mangle)]
pub extern "C" fn write_l0(p: *const u64) -> u32 { intrinsics::prefetch_write_data::<u64, 0>(p); 5 }
#[unsafe(no_mangle)]
pub extern "C" fn write_l1(p: *const u64) -> u32 { intrinsics::prefetch_write_data::<u64, 1>(p); 6 }
#[unsafe(no_mangle)]
pub extern "C" fn write_l2(p: *const u64) -> u32 { intrinsics::prefetch_write_data::<u64, 2>(p); 7 }
#[unsafe(no_mangle)]
pub extern "C" fn write_l3(p: *const u64) -> u32 { intrinsics::prefetch_write_data::<u64, 3>(p); 8 }

#[unsafe(no_mangle)]
pub extern "C" fn icache_read(p: *const ()) -> u32 { intrinsics::prefetch_read_instruction::<(), 3>(p); 9 }
#[unsafe(no_mangle)]
pub extern "C" fn icache_write(p: *const ()) -> u32 { intrinsics::prefetch_write_instruction::<(), 2>(p); 10 }

#[unsafe(no_mangle)]
pub extern "C" fn invalid_locality(p: *const u8) -> u32 {
    intrinsics::prefetch_read_data::<u8, -1>(p);
    intrinsics::prefetch_read_data::<u8, 4>(p);
    intrinsics::prefetch_write_data::<u8, 99>(p);
    intrinsics::prefetch_read_instruction::<u8, -5>(p);
    intrinsics::prefetch_write_instruction::<u8, 7>(p);
    11
}

#[unsafe(no_mangle)]
pub extern "C" fn hint_read_l1(p: *const u8) -> u32 { hint::prefetch_read(p, Locality::L1); 12 }
#[unsafe(no_mangle)]
pub extern "C" fn hint_read_l2(p: *const u8) -> u32 { hint::prefetch_read(p, Locality::L2); 13 }
#[unsafe(no_mangle)]
pub extern "C" fn hint_read_l3(p: *const u8) -> u32 { hint::prefetch_read(p, Locality::L3); 14 }
#[unsafe(no_mangle)]
pub extern "C" fn hint_read_nta(p: *const u8) -> u32 { hint::prefetch_read_non_temporal(p, Locality::L1); 15 }
#[unsafe(no_mangle)]
pub extern "C" fn hint_write_l1(p: *mut u8) -> u32 { hint::prefetch_write(p, Locality::L1); 16 }
#[unsafe(no_mangle)]
pub extern "C" fn hint_write_nta(p: *const u8) -> u32 { hint::prefetch_write_non_temporal(p, Locality::L2); 17 }
#[unsafe(no_mangle)]
pub extern "C" fn hint_icache(p: *const u8) -> u32 { hint::prefetch_read_instruction(p, Locality::L1); 18 }
"#,
    )
    .unwrap();
    let out = rustc()
        .env("RUSTC_BOOTSTRAP", "1")
        .arg(format!("-Zcodegen-backend={}", plugin.display()))
        .args([
            "--edition=2021",
            "--crate-type=lib",
            "--crate-name=probe",
            "--target",
            target,
            "-Copt-level=2",
            "-Ccodegen-units=1",
            "--emit=llvm-ir,obj",
        ])
        .arg("--out-dir")
        .arg(&dir)
        .arg(&src)
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "{target} compile failed:\n{}",
        String::from_utf8_lossy(&out.stderr)
    );

    let ir = std::fs::read_to_string(dir.join("probe.ll")).unwrap();
    let mut ir_funcs: std::collections::HashMap<String, String> = std::collections::HashMap::new();
    let mut cur_ir: Option<String> = None;
    for line in ir.lines() {
        if let Some(rest) = line.strip_prefix("func @") {
            let name = rest.split('(').next().unwrap_or("").trim_start_matches('_').to_owned();
            cur_ir = Some(name);
        } else if line == "}" {
            cur_ir = None;
        } else if let Some(ref name) = cur_ir {
            let entry = ir_funcs.entry(name.clone()).or_default();
            entry.push_str(line);
            entry.push('\n');
        }
    }
    for name in [
        "read_l0", "read_l1", "read_l2", "read_l3", "write_l0", "write_l1", "write_l2", "write_l3",
        "icache_read", "icache_write", "hint_read_l1", "hint_read_l2", "hint_read_l3",
        "hint_read_nta", "hint_write_l1", "hint_write_nta", "hint_icache",
    ] {
        let body = ir_funcs.get(name).unwrap_or_else(|| panic!("missing {name} in Forge IR:\n{ir}"));
        assert!(
            body.contains("@__forge_x86_prefetch("),
            "{name}: expected @__forge_x86_prefetch in Forge IR:\n{body}"
        );
    }
    let invalid_ir = ir_funcs.get("invalid_locality").unwrap_or_else(|| panic!("missing invalid_locality in Forge IR:\n{ir}"));
    assert!(
        !invalid_ir.contains("@__forge_x86_prefetch("),
        "invalid_locality must ignore out-of-range locality hints:\n{invalid_ir}"
    );

    if let Some(objdump) = find_llvm_objdump() {
        let obj = dir.join("probe.o");
        let args: &[&str] = if objdump.file_name().is_some_and(|n| n.to_string_lossy().contains("llvm-objdump")) {
            &["-d", "--x86-asm-syntax=intel"]
        } else {
            &["-d", "-M", "intel"]
        };
        let dis = Command::new(&objdump).args(args).arg(&obj).output().unwrap();
        assert!(dis.status.success(), "{}", String::from_utf8_lossy(&dis.stderr));
        let asm = String::from_utf8_lossy(&dis.stdout).to_ascii_lowercase();
        let mut funcs: std::collections::HashMap<String, String> = std::collections::HashMap::new();
        let mut cur: Option<String> = None;
        for line in asm.lines() {
            if let Some(name) = line.trim_end().strip_suffix(">:").and_then(|l| l.split_once('<')).map(|(_, n)| n) {
                cur = Some(name.trim_start_matches('_').to_owned());
            } else if let Some(ref name) = cur {
                let entry = funcs.entry(name.clone()).or_default();
                entry.push_str(line);
                entry.push('\n');
            }
        }
        for (name, expected) in [
            ("read_l0", "prefetchnta"),
            ("read_l1", "prefetcht2"),
            ("read_l2", "prefetcht1"),
            ("read_l3", "prefetcht0"),
            ("write_l0", "prefetchnta"),
            ("write_l1", "prefetcht2"),
            ("write_l2", "prefetcht1"),
            ("write_l3", "prefetcht0"),
            ("hint_read_l1", "prefetcht0"),
            ("hint_read_l2", "prefetcht1"),
            ("hint_read_l3", "prefetcht2"),
            ("hint_read_nta", "prefetchnta"),
            ("hint_write_l1", "prefetcht0"),
            ("hint_write_nta", "prefetchnta"),
        ] {
            let body = funcs.get(name).unwrap_or_else(|| panic!("missing {name} in disassembly:\n{asm}"));
            assert!(
                body.contains(expected),
                "{name}: expected `{expected}` in disassembly:\n{body}"
            );
            assert!(
                !body.contains("\tcall"),
                "{name}: unexpected call instruction in disassembly:\n{body}"
            );
        }
        for name in ["icache_read", "icache_write", "hint_icache", "invalid_locality"] {
            let body = funcs.get(name).unwrap_or_else(|| panic!("missing {name} in disassembly:\n{asm}"));
            assert!(
                !body.contains("prefetch"),
                "{name}: unexpected prefetch instruction in disassembly:\n{body}"
            );
            assert!(
                !body.contains("\tcall"),
                "{name}: unexpected call instruction in disassembly:\n{body}"
            );
        }
    }
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn core_prefetch_intrinsics_run_without_faulting_and_keep_side_effects() {
    let Some(plugin) = plugin() else { return };
    let host = rustc().arg("-vV").output().unwrap();
    let host = String::from_utf8_lossy(&host.stdout)
        .lines()
        .find_map(|l| l.strip_prefix("host: ").map(str::to_owned))
        .unwrap();
    let mut targets = vec![host];
    if cfg!(all(target_os = "macos", target_arch = "aarch64")) && rosetta_target() {
        targets.push("x86_64-apple-darwin".into());
    }
    let dir = scratch("core-prefetch-run");
    let src = dir.join("run.rs");
    std::fs::write(
        &src,
        r#"
#![feature(core_intrinsics, hint_prefetch)]
#![allow(internal_features)]

use std::hint::{self, Locality, black_box};
use std::intrinsics;

#[inline(never)]
fn track(calls: &mut usize, p: *const u8) -> *const u8 {
    *calls += 1;
    black_box(p)
}

fn main() {
    let data = [19u8; 128];
    let mut calls = 0usize;
    let ptrs = [
        std::ptr::null(),
        1usize as *const u8,
        usize::MAX as *const u8,
        data.as_ptr(),
        unsafe { data.as_ptr().add(63) },
    ];
    for p in ptrs {
        intrinsics::prefetch_read_data::<u8, 0>(track(&mut calls, p));
        intrinsics::prefetch_read_data::<u8, 1>(track(&mut calls, p));
        intrinsics::prefetch_read_data::<u8, 2>(track(&mut calls, p));
        intrinsics::prefetch_read_data::<u8, 3>(track(&mut calls, p));
        intrinsics::prefetch_write_data::<u8, 0>(track(&mut calls, p));
        intrinsics::prefetch_write_data::<u8, 1>(track(&mut calls, p));
        intrinsics::prefetch_write_data::<u8, 2>(track(&mut calls, p));
        intrinsics::prefetch_write_data::<u8, 3>(track(&mut calls, p));
        intrinsics::prefetch_read_instruction::<u8, 0>(track(&mut calls, p));
        intrinsics::prefetch_read_instruction::<u8, 3>(track(&mut calls, p));
        intrinsics::prefetch_write_instruction::<u8, 0>(track(&mut calls, p));
        intrinsics::prefetch_write_instruction::<u8, 3>(track(&mut calls, p));
        // Out-of-range locality must still evaluate pointer side effects and never fault.
        intrinsics::prefetch_read_data::<u8, -1>(track(&mut calls, p));
        intrinsics::prefetch_write_data::<u8, 4>(track(&mut calls, p));
        hint::prefetch_read(track(&mut calls, p), Locality::L1);
        hint::prefetch_read(track(&mut calls, p), Locality::L2);
        hint::prefetch_read(track(&mut calls, p), Locality::L3);
        hint::prefetch_read_non_temporal(track(&mut calls, p), Locality::L1);
        hint::prefetch_write(track(&mut calls, p).cast_mut(), Locality::L1);
        hint::prefetch_write_non_temporal(track(&mut calls, p), Locality::L2);
        hint::prefetch_read_instruction(track(&mut calls, p), Locality::L3);
    }
    assert_eq!(calls, ptrs.len() * 21);
    assert_eq!(data.iter().copied().map(u64::from).sum::<u64>(), 19 * 128);
}
"#,
    )
    .unwrap();
    for target in targets {
        for opt in ["0", "2"] {
            let bin = dir.join(format!("run-{target}-O{opt}"));
            let compile = rustc()
                .env("RUSTC_BOOTSTRAP", "1")
                .arg(format!("-Zcodegen-backend={}", plugin.display()))
                .args(["--edition=2021", "--target", &target])
                .arg(format!("-Copt-level={opt}"))
                .arg(&src)
                .arg("-o")
                .arg(&bin)
                .output()
                .unwrap();
            assert!(
                compile.status.success(),
                "{target} O{opt} compile failed:\n{}",
                String::from_utf8_lossy(&compile.stderr)
            );
            let run = Command::new(&bin).output().unwrap();
            assert!(
                run.status.success(),
                "{target} O{opt} run failed:\nstdout: {}\nstderr: {}",
                String::from_utf8_lossy(&run.stdout),
                String::from_utf8_lossy(&run.stderr)
            );
        }
    }
    let _ = std::fs::remove_dir_all(&dir);
}

/// Whole-program LTO preserves `-O3` speed optimizations on hot dependency
/// crates when the root binary is compiled with `-C opt-level=z`, while keeping
/// the root crate's own functions at `-Oz` and leaving pure `-Oz` builds
/// unchanged.
#[test]
fn mixed_profile_lto_preserves_hot_o3_dep_under_oz_root() {
    let Some(plugin) = plugin() else { return };
    let dir = scratch("mixed-profile-lto");
    let lib_src = dir.join("hot_dep.rs");
    let bin_src = dir.join("main.rs");

    std::fs::write(
        &lib_src,
        r#"
#[inline(never)]
#[unsafe(no_mangle)]
pub extern "C" fn mixed_lto_hot_kernel(xs: *const u32, n: usize, d: u64) -> u64 {
    let mut sum: u32 = 0;
    let mut i = 0;
    while i < n {
        sum = sum.wrapping_add(unsafe { *xs.add(i) }.wrapping_mul(3).wrapping_add(1));
        i += 1;
    }
    (sum as u64).wrapping_add(d / 7)
}

#[inline(never)]
#[unsafe(no_mangle)]
pub extern "C" fn mixed_lto_hot_unroll(mut x: u64) -> u64 {
    let mut i = 0u64;
    while i < 8 {
        x = x.wrapping_mul(6364136223846793005).wrapping_add(i ^ 1);
        i += 1;
    }
    x
}
"#,
    )
    .unwrap();

    std::fs::write(
        &bin_src,
        r#"
#[inline(never)]
#[unsafe(no_mangle)]
pub extern "C" fn mixed_lto_root_cold(xs: *const u32, n: usize, d: u64) -> u64 {
    let mut sum: u32 = 0;
    let mut i = 0;
    while i < n {
        sum = sum.wrapping_add(unsafe { *xs.add(i) }.wrapping_mul(3).wrapping_add(1));
        i += 1;
    }
    (sum as u64).wrapping_add(d / 7)
}

fn main() {
    let data: Vec<u32> = (0u32..64).collect();
    let d = std::hint::black_box(1_000_003u64);
    let hot = hot_dep::mixed_lto_hot_kernel(std::hint::black_box(data.as_ptr()), std::hint::black_box(data.len()), d);
    let cold = mixed_lto_root_cold(std::hint::black_box(data.as_ptr()), std::hint::black_box(data.len()), d);
    let unrolled = hot_dep::mixed_lto_hot_unroll(std::hint::black_box(42));
    assert_eq!(hot, cold);
    println!("{hot} {unrolled}");
}
"#,
    )
    .unwrap();

    let extract_fn_ir = |stderr: &str, name: &str| -> String {
        let needle = format!("func @{name}(");
        let start = stderr
            .rfind(&needle)
            .unwrap_or_else(|| panic!("missing printed IR for `{name}` in stderr:\n{stderr}"));
        let rest = &stderr[start..];
        let end = rest.find("\n}\n").map_or(rest.len(), |i| i + 3);
        rest[..end].to_string()
    };

    let build_and_run = |tag: &str, dep_opt: &str, root_opt: &str| -> (String, String) {
        let out_dir = dir.join(tag);
        let _ = std::fs::remove_dir_all(&out_dir);
        std::fs::create_dir_all(&out_dir).unwrap();

        let mut lib_cmd = rustc();
        for (k, _) in std::env::vars_os() {
            if k.to_str().is_none_or(|s| s.starts_with("FORGE_") || s.starts_with("__FORGE_")) {
                lib_cmd.env_remove(k);
            }
        }
        let lib_out = lib_cmd
            .arg(format!("-Zcodegen-backend={}", plugin.display()))
            .args([
                "--edition=2024",
                "--crate-type=rlib",
                "--crate-name=hot_dep",
                "-Ccodegen-units=1",
                "-Clinker-plugin-lto",
            ])
            .arg(format!("-Copt-level={dep_opt}"))
            .arg("--out-dir")
            .arg(&out_dir)
            .arg(&lib_src)
            .env("FORGE_LTO", "1")
            .output()
            .unwrap();
        assert!(
            lib_out.status.success(),
            "{tag}: hot_dep failed:\n{}",
            String::from_utf8_lossy(&lib_out.stderr)
        );
        let rlib = out_dir.join("libhot_dep.rlib");
        let sidecar = out_dir.join("libhot_dep.forge-lto");
        assert!(sidecar.is_file(), "{tag}: expected LTO sidecar at {}", sidecar.display());

        let exe = out_dir.join(if cfg!(windows) { "app.exe" } else { "app" });
        let mut bin_cmd = rustc();
        for (k, _) in std::env::vars_os() {
            if k.to_str().is_none_or(|s| s.starts_with("FORGE_") || s.starts_with("__FORGE_")) {
                bin_cmd.env_remove(k);
            }
        }
        let bin_out = bin_cmd
            .arg(format!("-Zcodegen-backend={}", plugin.display()))
            .args([
                "--edition=2024",
                "--crate-type=bin",
                "--crate-name=app",
                "-Ccodegen-units=1",
                "-Clto=fat",
            ])
            .arg(format!("-Copt-level={root_opt}"))
            .arg("--extern")
            .arg(format!("hot_dep={}", rlib.display()))
            .arg("-L")
            .arg(format!("dependency={}", out_dir.display()))
            .arg("-o")
            .arg(&exe)
            .arg(&bin_src)
            .env("FORGE_LTO", "1")
            .env("FORGE_TIME", "1")
            .env("FORGE_PRINT_AFTER", "layout")
            .env("FORGE_PRINT_FUNC", "mixed_lto_")
            .output()
            .unwrap();
        let stderr = String::from_utf8_lossy(&bin_out.stderr).into_owned();
        assert!(bin_out.status.success(), "{tag}: app link failed:\n{stderr}");
        assert!(
            stderr.contains("whole program of 2 crates"),
            "{tag}: expected whole-program LTO merge of 2 crates:\n{stderr}"
        );

        let run = Command::new(&exe).output().unwrap();
        assert!(
            run.status.success(),
            "{tag}: app execution failed:\n{}",
            String::from_utf8_lossy(&run.stderr)
        );
        (stderr, String::from_utf8_lossy(&run.stdout).trim().to_string())
    };

    // 1. Mixed profile: -O3 dependency linked into -Oz root binary.
    let (mixed_stderr, mixed_stdout) = build_and_run("mixed-oz-o3", "3", "z");
    let hot_kernel_ir = extract_fn_ir(&mixed_stderr, "mixed_lto_hot_kernel");
    let hot_unroll_ir = extract_fn_ir(&mixed_stderr, "mixed_lto_hot_unroll");
    let root_cold_ir = extract_fn_ir(&mixed_stderr, "mixed_lto_root_cold");

    assert!(
        !hot_kernel_ir.contains("opt_size") && !hot_kernel_ir.contains("opt_cap"),
        "hot -O3 dep must keep OptSize::None and uncapped O3:\n{hot_kernel_ir}"
    );
    assert!(
        hot_kernel_ir.contains("v128"),
        "hot -O3 dep loop must auto-vectorize under -Oz root:\n{hot_kernel_ir}"
    );
    assert!(
        !hot_kernel_ir.contains("udiv"),
        "hot -O3 dep constant division must expand to multiply under -Oz root:\n{hot_kernel_ir}"
    );
    assert!(
        !hot_unroll_ir.contains("opt_size") && !hot_unroll_ir.contains("opt_cap"),
        "hot -O3 unroll fn must stay uncapped O3:\n{hot_unroll_ir}"
    );
    assert!(
        !hot_unroll_ir.contains("brif "),
        "hot -O3 fixed-trip loop must fully unroll at O3:\n{hot_unroll_ir}"
    );

    assert!(
        root_cold_ir.contains("opt_size z"),
        "root -Oz function must keep explicit opt_size z:\n{root_cold_ir}"
    );
    assert!(
        root_cold_ir.contains("opt_cap 2"),
        "root -Oz function must stay capped at O2:\n{root_cold_ir}"
    );
    assert!(
        root_cold_ir.contains("udiv"),
        "root -Oz function must keep scalar udiv by non-pow2 const:\n{root_cold_ir}"
    );
    assert!(
        !root_cold_ir.contains("v128"),
        "root -Oz function must not vectorize:\n{root_cold_ir}"
    );

    // 2. Pure -Oz build: both crates stay compact and root/dep are untouched.
    let (pure_stderr, pure_stdout) = build_and_run("pure-oz", "z", "z");
    let pure_hot_kernel_ir = extract_fn_ir(&pure_stderr, "mixed_lto_hot_kernel");
    let pure_hot_unroll_ir = extract_fn_ir(&pure_stderr, "mixed_lto_hot_unroll");
    let pure_root_cold_ir = extract_fn_ir(&pure_stderr, "mixed_lto_root_cold");

    assert_eq!(mixed_stdout, pure_stdout, "mixed and pure -Oz binaries must compute identical results");
    assert!(
        !pure_hot_kernel_ir.contains("v128"),
        "pure -Oz dep must not vectorize:\n{pure_hot_kernel_ir}"
    );
    assert!(
        pure_hot_unroll_ir.contains("brif "),
        "pure -Oz dep must not run O3 unroll:\n{pure_hot_unroll_ir}"
    );
    assert!(
        !pure_root_cold_ir.contains("v128") && !pure_root_cold_ir.contains("opt_cap"),
        "pure -Oz root must stay compact and untouched:\n{pure_root_cold_ir}"
    );

    let _ = std::fs::remove_dir_all(&dir);
}

/// Compiles `text` as C in `dir` and returns the linker argument for it.
fn native_object(dir: &Path, text: &str) -> String {
    let (source, object) = (dir.join("native.c"), dir.join("native.o"));
    std::fs::write(&source, text).unwrap();
    let cc = std::env::var_os("CC").unwrap_or_else(|| "cc".into());
    let out = Command::new(cc).args(["-O1", "-fexceptions", "-c", "-o"]).arg(&object).arg(&source).output().unwrap();
    assert!(out.status.success(), "native.c:\n{}", String::from_utf8_lossy(&out.stderr));
    format!("-Clink-arg={}", object.display())
}

/// Builds `dir/<source>.rs` in the whole-program mode, as a library other
/// crates find in `dir` or (`program`) as the executable `dir/<source>`.
fn build_whole_program(plugin: &Path, dir: &Path, source: &str, program: bool, args: &[&str]) -> String {
    let out = whole_program_rustc(plugin, dir, source, program, args).output().unwrap();
    let stderr = String::from_utf8_lossy(&out.stderr).into_owned();
    assert!(out.status.success(), "{source} {args:?}:\n{stderr}");
    stderr
}

/// The command of [`build_whole_program`].
fn whole_program_rustc(plugin: &Path, dir: &Path, source: &str, program: bool, args: &[&str]) -> Command {
    let mut cmd = rustc();
    for (k, _) in std::env::vars_os() {
        if k.to_str().is_none_or(|s| s.starts_with("FORGE_") || s.starts_with("__FORGE_")) {
            cmd.env_remove(k);
        }
    }
    cmd.arg(format!("-Zcodegen-backend={}", plugin.display()))
        .args(["--edition=2024", "-Copt-level=3", "-Ccodegen-units=1"])
        .args(if program { ["--crate-type=bin", "-Clto=fat"] } else { ["--crate-type=rlib", "-Clinker-plugin-lto"] })
        .arg("-L")
        .arg(dir)
        .arg("--out-dir")
        .arg(dir)
        .args(args)
        .arg(dir.join(format!("{source}.rs")))
        .env("FORGE_LTO", "1")
        .env("FORGE_TIME", "1");
    cmd
}

/// `FORGE_CGU_CACHE=verify` on a whole program whose object is in the
/// store: it compiles the program again, with the function cache and
/// without, rather than taking the stored object. It stores the object only
/// once both compiles and the stored object agree; when they differ, it
/// fails and removes the function snapshots and the object, so the next
/// build starts over.
#[test]
fn whole_program_cache_verify_compiles_over_the_stored_object() {
    let Some(plugin) = plugin() else { return };
    let dir = scratch("whole-program-verify");
    let store = dir.join("store");
    std::fs::create_dir_all(&store).unwrap();
    std::fs::write(dir.join("dep.rs"), "#[inline(never)]\npub fn seed(x: u64) -> u64 {\n    x.wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ (x >> 7)\n}\n").unwrap();
    // Enough functions for the whole-program function cache to open.
    let mut app = String::new();
    for i in 0..600u32 {
        app += &format!(
            "#[inline(never)]\nfn f{i}(x: u64) -> u64 {{\n    let mut y = x ^ {i};\n    for k in 0..(x & 7) {{\n        y = y.rotate_left(k as u32 + {}).wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ (y >> {});\n        if y & {} != 0 {{ y = y.wrapping_add({i}) }} else {{ y ^= x << 3 }}\n    }}\n    y.wrapping_sub(x.count_ones() as u64)\n}}\n",
            i % 13,
            i % 29 + 1,
            1u64 << (i % 17),
        );
    }
    let table: Vec<String> = (0..600).map(|i| format!("f{i}")).collect();
    app += &format!(
        "static TABLE: [fn(u64) -> u64; 600] = [{}];\nfn main() {{\n    let mut acc = dep::seed(std::hint::black_box(3));\n    for f in std::hint::black_box(&TABLE) {{\n        acc = f(acc);\n    }}\n    println!(\"whole-program-verify {{acc}}\");\n}}\n",
        table.join(", ")
    );
    std::fs::write(dir.join("app.rs"), app).unwrap();
    build_whole_program(&plugin, &dir, "dep", false, &[]);
    let build = |mode: Option<&str>| {
        let mut cmd = whole_program_rustc(&plugin, &dir, "app", true, &["--extern", "dep"]);
        cmd.env("__FORGE_LTO_CACHE", &store).env("__FORGE_LTO_CACHE_ID", "whole-program-verify-v1");
        if let Some(mode) = mode {
            cmd.env("FORGE_CGU_CACHE", mode);
        }
        let _ = std::fs::remove_file(dir.join("app"));
        let out = cmd.output().unwrap();
        let stderr = String::from_utf8_lossy(&out.stderr).into_owned();
        (out.status.success(), stderr, std::fs::read(dir.join("app")).unwrap_or_default())
    };
    let files = |ext: &str| -> Vec<PathBuf> {
        let mut found = Vec::new();
        let mut dirs = vec![store.clone()];
        while let Some(d) = dirs.pop() {
            for entry in std::fs::read_dir(&d).unwrap().flatten() {
                let p = entry.path();
                if p.is_dir() {
                    dirs.push(p);
                } else if p.extension().is_some_and(|e| e == ext) {
                    found.push(p);
                }
            }
        }
        found
    };
    let run = || String::from_utf8(Command::new(dir.join("app")).output().unwrap().stdout).unwrap();

    // 1. A plain build compiles the program and stores it with its snapshots.
    let (ok, cold, exe) = build(None);
    assert!(ok && !cold.contains("from the store"), "cold build:\n{cold}");
    let expected = run();
    assert!(expected.starts_with("whole-program-verify "), "{expected}");
    let objects = files("o");
    assert_eq!(objects.len(), 1, "one stored object: {objects:?}");
    let object = &objects[0];
    let snapshots: Vec<PathBuf> = ["early", "bodies", "codegen"].iter().flat_map(|e| files(e)).collect();
    assert_eq!(snapshots.len(), 3, "{snapshots:?}\n{cold}");
    let (ok, warm, _) = build(None);
    assert!(ok && warm.contains("whole program from the store"), "a plain build takes the stored object:\n{warm}");

    // 2. `verify` compiles over the stored object: same program, the
    //    function cache's hits, and the object still stored.
    let (ok, verified, verified_exe) = build(Some("verify"));
    assert!(ok, "verify build:\n{verified}");
    assert!(!verified.contains("from the store"), "verify must not take the stored object:\n{verified}");
    assert!(verified.contains("whole-program cache early "), "verify reports the function cache:\n{verified}");
    assert_eq!(verified_exe, exe, "verify links the same program");
    assert!(object.exists());

    // 3. A stored object that differs from the fresh compile (here edited
    //    under a valid checksum): `verify` fails and removes the object and
    //    the snapshots instead of keeping or overwriting either.
    let mut bytes = std::fs::read(object).unwrap();
    bytes.truncate(bytes.len() - 32);
    let at = bytes.windows(21).position(|w| w == b"whole-program-verify ").expect("marker in the stored object");
    bytes[at] = b'W';
    let digest = *blake3::hash(&bytes).as_bytes();
    bytes.extend_from_slice(&digest);
    std::fs::write(object, &bytes).unwrap();
    let (ok, mismatch, _) = build(Some("verify"));
    assert!(!ok && mismatch.contains("FORGE_CGU_CACHE=verify mismatch"), "edited object:\n{mismatch}");
    assert!(!object.exists(), "the stored object is removed:\n{mismatch}");
    assert!(snapshots.iter().all(|p| !p.exists()), "the snapshots are removed:\n{mismatch}");

    // 4. The next `verify` build starts over and stores the program again.
    let (ok, rebuilt, rebuilt_exe) = build(Some("verify"));
    assert!(ok, "verify after the purge:\n{rebuilt}");
    assert_eq!(rebuilt_exe, exe);
    assert_eq!(run(), expected);
    assert!(object.exists(), "stored once the compiles agree");
    let (ok, warm, warm_exe) = build(None);
    assert!(ok && warm.contains("whole program from the store"), "{warm}");
    assert_eq!(warm_exe, exe);
    let _ = std::fs::remove_dir_all(&dir);
}

/// A crate may declare a native function `extern "C"` (its own calls never
/// unwind) and another one `extern "C-unwind"`: the whole-program merge, or
/// one codegen unit with both, must keep the landing pads of the second, so
/// that a panic crossing the function runs `Drop` and reaches `catch_unwind`.
/// Likewise when the function is a Rust `extern "C-unwind"` definition that
/// the other crate imports as `extern "C"`.
#[test]
fn clashing_c_and_c_unwind_declarations_keep_landing_pads() {
    let Some(plugin) = plugin() else { return };
    let dir = scratch("clashing-c-unwind");
    let write = |name: &str, text: &str| std::fs::write(dir.join(name), text).unwrap();
    let native = native_object(&dir, "void native_call(void (*cb)(void *), void *arg) {\n    cb(arg);\n    __asm__ volatile(\"\");\n}\n");
    write(
        "quiet.rs",
        r#"
unsafe extern "C" {
    fn native_call(cb: extern "C" fn(*mut u8), arg: *mut u8);
    fn rust_call(fail: bool);
}
extern "C" fn bump(p: *mut u8) {
    unsafe { *p += 1 }
}
#[inline(never)]
pub fn quiet(mut n: u8) -> u8 {
    unsafe {
        native_call(bump, &mut n);
        rust_call(n == 0);
    }
    n
}
"#,
    );
    write(
        "loud.rs",
        r#"
use std::sync::atomic::{AtomicU32, Ordering};

pub static DROPS: AtomicU32 = AtomicU32::new(0);
struct Guard;
impl Drop for Guard {
    fn drop(&mut self) {
        DROPS.fetch_add(1, Ordering::Relaxed);
    }
}
unsafe extern "C-unwind" {
    fn native_call(cb: extern "C-unwind" fn(*mut u8), arg: *mut u8);
}
extern "C-unwind" fn throw(p: *mut u8) {
    rust_call(unsafe { *p } != 0)
}
#[unsafe(no_mangle)]
#[inline(never)]
pub extern "C-unwind" fn rust_call(fail: bool) {
    if fail {
        std::panic::resume_unwind(Box::new(7u32))
    }
}
#[inline(never)]
pub fn through_native(mut fail: u8) -> bool {
    std::panic::catch_unwind(move || {
        let _guard = Guard;
        unsafe { native_call(throw, &mut fail) }
    })
    .is_err()
}
#[inline(never)]
pub fn through_rust(fail: bool) -> bool {
    std::panic::catch_unwind(move || {
        let _guard = Guard;
        rust_call(fail)
    })
    .is_err()
}
"#,
    );
    let main = r#"
fn main() {
    use std::hint::black_box;
    let quiet = quiet::quiet(black_box(4));
    let caught = match std::env::args().nth(1).as_deref() {
        Some("native") => (loud::through_native(black_box(0)), loud::through_native(black_box(1))),
        _ => (loud::through_rust(black_box(false)), loud::through_rust(black_box(true))),
    };
    println!("{quiet} {caught:?} {:?}", loud::DROPS);
}
"#;
    // Each crate in turn is the program itself, merged before its
    // dependencies; the last program has both declarations in one unit.
    for (program, dependency) in [("quiet", Some("loud")), ("loud", Some("quiet")), ("both", None)] {
        let modules: String =
            ["loud", "quiet"].iter().filter(|&&m| dependency != Some(m)).map(|m| format!("mod {m};\n")).collect();
        let exe = format!("{program}_main");
        write(&format!("{exe}.rs"), &(modules + main));
        let mut args = vec!["-Cpanic=unwind", native.as_str()];
        if let Some(dependency) = dependency {
            build_whole_program(&plugin, &dir, dependency, false, &["-Cpanic=unwind"]);
            args.extend(["--extern", dependency]);
        }
        let stderr = build_whole_program(&plugin, &dir, &exe, true, &args);
        assert!(
            dependency.is_none() || stderr.contains("whole program of 2 crates"),
            "{program}: expected a whole-program merge:\n{stderr}"
        );
        for through in ["native", "rust"] {
            let run = Command::new(dir.join(&exe)).arg(through).output().unwrap();
            assert_eq!(
                String::from_utf8_lossy(&run.stdout).trim(),
                "5 (false, true) 2",
                "{program}, through {through}: {}\n{}",
                run.status,
                String::from_utf8_lossy(&run.stderr)
            );
        }
    }
    let _ = std::fs::remove_dir_all(&dir);
}

/// A crate may declare `-> !` a native function that it only calls to exit,
/// and another one the same function returning: the merge must not make the
/// calls of the second `noreturn`, or what they wrote is not read back.
#[test]
fn clashing_noreturn_declarations_keep_the_effects_of_calls_that_return() {
    let Some(plugin) = plugin() else { return };
    let dir = scratch("clashing-noreturn");
    let native = native_object(
        &dir,
        "#include <stdlib.h>\nvoid add_or_exit(int *p, int code) {\n    if (code) exit(code);\n    *p += 41;\n}\n",
    );
    let write = |name: &str, text: &str| std::fs::write(dir.join(name), text).unwrap();
    write(
        "stops.rs",
        r#"
unsafe extern "C" {
    fn add_or_exit(p: *mut i32, code: i32) -> !;
}
#[inline(never)]
pub fn stop(code: i32) -> ! {
    let mut unused = 0;
    unsafe { add_or_exit(&mut unused, code) }
}
"#,
    );
    write(
        "adds.rs",
        r#"
unsafe extern "C" {
    fn add_or_exit(p: *mut i32, code: i32);
}
#[inline(never)]
fn relay(p: &mut i32) {
    unsafe { add_or_exit(p, std::hint::black_box(0)) }
}
#[inline(never)]
pub fn add(n: i32) -> i32 {
    let mut sum = n;
    relay(&mut sum);
    sum
}
"#,
    );
    let main = r#"
fn main() {
    println!("{}", adds::add(std::hint::black_box(1)));
    stops::stop(std::hint::black_box(3))
}
"#;
    for (program, dependency) in [("adds", Some("stops")), ("stops", Some("adds")), ("both", None)] {
        let modules: String =
            ["stops", "adds"].iter().filter(|&&m| dependency != Some(m)).map(|m| format!("mod {m};\n")).collect();
        let exe = format!("{program}_main");
        write(&format!("{exe}.rs"), &(modules + main));
        let mut args = vec!["-Cpanic=abort", native.as_str()];
        if let Some(dependency) = dependency {
            build_whole_program(&plugin, &dir, dependency, false, &["-Cpanic=abort"]);
            args.extend(["--extern", dependency]);
        }
        build_whole_program(&plugin, &dir, &exe, true, &args);
        let run = Command::new(dir.join(&exe)).output().unwrap();
        assert_eq!(String::from_utf8_lossy(&run.stdout).trim(), "42", "{program}: {}", run.status);
        assert_eq!(run.status.code(), Some(3), "{program}");
    }
    let _ = std::fs::remove_dir_all(&dir);
}

/// Two functions with the same body keep their own address, and their own
/// name and line in a backtrace, at `opt-level` 0 and 1. From 2 on (and at
/// `s` and `z`) they share one body. Both as with LLVM. With fat LTO the
/// root's `opt-level=1` still counts when a dependency is built at 3.
#[test]
fn identical_functions_keep_their_names_in_backtraces_at_opt_level_1() {
    let Some(plugin) = plugin() else { return };
    let dir = scratch("identical-functions");
    let write = |name: &str, text: &str| std::fs::write(dir.join(name), text).unwrap();
    write(
        "dep.rs",
        r#"
#[inline(never)]
pub fn sum(n: u64) -> u64 {
    (0..std::hint::black_box(n)).fold(0, |s, i| s.wrapping_mul(31).wrapping_add(i))
}
"#,
    );
    let program = r#"use std::backtrace::Backtrace;
use std::hint::black_box;

#[inline(never)]
fn first() {
    let trace = Backtrace::force_capture();
    println!("{trace}");
    black_box(&trace);
}

#[inline(never)]
fn second() {
    let trace = Backtrace::force_capture();
    println!("{trace}");
    black_box(&trace);
}

fn main() {
    first();
    second();
    black_box(());
"#;
    write("single.rs", &format!("{program}    println!(\"same address: {{}}\", black_box(first as fn()) == black_box(second as fn()));\n}}\n"));
    write("linked.rs", &format!("{program}    black_box(dep::sum(9));\n}}\n"));

    let mut debug = vec!["-Cdebuginfo=line-tables-only"];
    if cfg!(target_os = "macos") {
        debug.push("-Csplit-debuginfo=packed");
    }
    // The frames of `first` and `second`, with the line each one is at.
    let frames = |exe: &Path| -> (Vec<(String, String)>, String) {
        let run = Command::new(exe).output().unwrap();
        assert!(run.status.success(), "{}: {}", exe.display(), run.status);
        let out = String::from_utf8(run.stdout).unwrap();
        let lines: Vec<&str> = out.lines().collect();
        let found = lines
            .windows(2)
            .filter_map(|w| {
                let name = w[0].rsplit([':', ' ']).next().filter(|n| ["first", "second"].contains(n))?;
                Some((name.to_owned(), w[1].rsplit(".rs:").next()?.split(':').next()?.to_owned()))
            })
            .collect();
        (found, out)
    };
    let pairs = |v: [(&str, &str); 2]| v.map(|(name, line)| (name.to_owned(), line.to_owned())).to_vec();
    let distinct = pairs([("first", "6"), ("second", "13")]);
    let folded = pairs([("first", "6"), ("first", "6")]);

    for (level, folds) in [("0", false), ("1", false), ("2", true), ("3", true), ("s", true), ("z", true)] {
        let exe = dir.join(format!("single-{level}"));
        let build = rustc()
            .arg(format!("-Zcodegen-backend={}", plugin.display()))
            .args(["--edition=2024", "--crate-name=single", &format!("-Copt-level={level}")])
            .args(&debug)
            .arg(dir.join("single.rs"))
            .arg("-o")
            .arg(&exe)
            .output()
            .unwrap();
        assert!(build.status.success(), "opt-level={level}:\n{}", String::from_utf8_lossy(&build.stderr));
        let (found, out) = frames(&exe);
        assert_eq!(&found, if folds { &folded } else { &distinct }, "opt-level={level}:\n{out}");
        assert!(out.contains(&format!("same address: {folds}")), "opt-level={level}:\n{out}");
    }

    for (root, dep, folds) in [("1", "1", false), ("1", "3", false), ("2", "3", true), ("3", "3", true)] {
        build_whole_program(&plugin, &dir, "dep", false, &[&format!("-Copt-level={dep}")]);
        let level = format!("-Copt-level={root}");
        let mut args = vec![level.as_str(), "--extern", "dep"];
        args.extend(&debug);
        let log = build_whole_program(&plugin, &dir, "linked", true, &args);
        assert!(log.contains("whole program of "), "root {root}, dep {dep}: no LTO:\n{log}");
        let (found, out) = frames(&dir.join("linked"));
        assert_eq!(&found, if folds { &folded } else { &distinct }, "fat LTO, root {root}, dep {dep}:\n{out}");
    }
    let _ = std::fs::remove_dir_all(&dir);
}

/// With `FORGE_PGO_USE`, every `<f>.cold.<N>` of a program has a function
/// `<f>`, and only `<f>` enters it: instantiations that share their cold
/// code, and private functions whose symbol a whole program shortens
/// (#1572). The cold code still runs, and panics in it still unwind.
#[cfg(unix)]
#[test]
fn pgo_cold_fragments_belong_to_one_live_function() {
    use forge_ir::cold_fragment_name;
    use object::{Object as _, ObjectSection as _, ObjectSymbol as _};

    let Some(plugin) = plugin() else { return };
    let dir = scratch("pgo-cold-fragments");
    let write = |name: &str, text: &str| std::fs::write(dir.join(name), text).unwrap();
    write(
        "fragdep.rs",
        r#"
use std::hint::black_box;

pub struct Guard(pub u64);
impl Drop for Guard {
    #[inline(never)]
    fn drop(&mut self) {
        black_box(self.0);
    }
}

macro_rules! cold_code {
    ($x:expr, $k:expr) => {{
        let x: u64 = $x;
        let mut v = x.wrapping_mul(0x9e37_79b9);
        v = v.wrapping_add(17) ^ (v >> 7);
        v = v.wrapping_mul(0xbf58_476d) ^ (v >> 13);
        v = v.wrapping_add(x.rotate_left(9));
        v = v.wrapping_mul(0x94d0_49bb) ^ (v >> 11);
        v = v.wrapping_add(black_box(v));
        if v & 4 == 0 {
            panic!("cold {v}");
        }
        v.wrapping_add($k)
    }};
}

// The instantiations have the same cold code and other hot code.
#[inline(never)]
pub fn generic<T: Copy + Into<u64>>(t: T, fail: bool) -> u64 {
    let x: u64 = t.into();
    if fail {
        return cold_code!(x, 3);
    }
    black_box(x).wrapping_mul(31)
}

#[inline(never)]
pub fn lone<T: Copy + Into<u64>>(t: T, fail: bool) -> u64 {
    let x: u64 = t.into();
    let _guard = Guard(x);
    if fail {
        return cold_code!(x, 12345) ^ 5;
    }
    black_box(x).rotate_left(5)
}

#[inline(never)]
pub fn single<T: Copy + Into<u64>>(t: T, fail: bool) -> u64 {
    let x: u64 = t.into();
    if fail {
        return cold_code!(x, 21).rotate_left(3);
    }
    black_box(x).wrapping_add(8)
}

#[inline(always)]
pub fn inlined(x: u64, fail: bool) -> u64 {
    if fail {
        return cold_code!(x ^ 77, 7) | 1;
    }
    black_box(x).wrapping_sub(3)
}
"#,
    );
    write(
        "fragmain.rs",
        r#"
use fragdep::{generic, inlined, lone, single};
use std::hint::black_box;

#[inline(never)]
fn outer_a(x: u64, fail: bool) -> u64 {
    inlined(x, fail) + 1
}

#[inline(never)]
fn outer_b(x: u64, fail: bool) -> u64 {
    inlined(x, fail) ^ 0x55
}

fn main() {
    let fail = std::env::args().len() > 1;
    std::panic::set_hook(Box::new(|_| {}));
    let (mut sum, mut panics) = (0u64, 0);
    for i in 0..400u64 {
        let calls: [fn(u64, bool) -> u64; 7] = [
            |x, fail| generic(x as u16, fail),
            |x, fail| generic(x as u32, fail),
            generic::<u64>,
            lone::<u64>,
            single::<u64>,
            outer_a,
            outer_b,
        ];
        for call in calls {
            match std::panic::catch_unwind(|| black_box(call)(black_box(i), black_box(fail))) {
                Ok(v) => sum = sum.wrapping_mul(3).wrapping_add(v),
                Err(_) => panics += 1,
            }
        }
    }
    println!("{sum} {panics}");
}
"#,
    );
    let profile = dir.join("profile");
    let build = |out: &str, lto: bool, env: &str| {
        let out = dir.join(out);
        std::fs::create_dir_all(&out).unwrap();
        for (source, program) in [("fragdep", false), ("fragmain", true)] {
            let mut cmd = rustc();
            for (k, _) in std::env::vars_os() {
                if k.to_str().is_none_or(|s| s.starts_with("FORGE_") || s.starts_with("__FORGE_")) {
                    cmd.env_remove(k);
                }
            }
            cmd.arg(format!("-Zcodegen-backend={}", plugin.display()))
                .args(["--edition=2024", "-Copt-level=3", "-Ccodegen-units=1", "-Csave-temps"])
                .arg(if program { "--crate-type=bin" } else { "--crate-type=rlib" })
                .arg("-L")
                .arg(&out)
                .arg("--out-dir")
                .arg(&out)
                .arg(dir.join(format!("{source}.rs")))
                .env("FORGE_LTO", if lto { "1" } else { "0" })
                .env("FORGE_TIME", "1")
                .env(env, &profile);
            if program {
                cmd.arg("--extern").arg(format!("fragdep={}", out.join("libfragdep.rlib").display()));
            }
            if lto {
                cmd.arg(if program { "-Clto=fat" } else { "-Clinker-plugin-lto" });
            }
            let built = cmd.output().unwrap();
            let stderr = String::from_utf8_lossy(&built.stderr);
            assert!(built.status.success(), "{source} lto={lto} {env}:\n{stderr}");
            assert!(!lto || !program || stderr.contains("whole program of 2 crates"), "{stderr}");
        }
        out
    };
    let run = |out: &Path, args: &[&str]| {
        let run = Command::new(out.join("fragmain")).args(args).output().unwrap();
        assert!(run.status.success(), "{args:?}: {}\n{}", run.status, String::from_utf8_lossy(&run.stderr));
        String::from_utf8_lossy(&run.stdout).trim().to_string()
    };
    let symbol = |name: &str| if cfg!(target_os = "macos") { name.strip_prefix('_').unwrap_or(name).to_string() } else { name.to_string() };

    for lto in [true, false] {
        let _ = std::fs::remove_dir_all(&profile);
        let instrumented = build(&format!("gen-{lto}"), lto, "FORGE_PGO_GEN");
        let hot = run(&instrumented, &[]);
        assert!(hot.ends_with(" 0"), "{hot}");
        let used = build(&format!("use-{lto}"), lto, "FORGE_PGO_USE");
        assert_eq!(run(&used, &[]), hot, "lto={lto}");
        // Not a training run: the profile is read already.
        let cold = run(&instrumented, &["fail"]);
        assert!(!cold.ends_with(" 0"), "{cold}");
        assert_eq!(run(&used, &["fail"]), cold, "lto={lto}");

        let nm = Command::new("nm").arg("-P").arg(used.join("fragmain")).output().unwrap();
        assert!(nm.status.success(), "{}", String::from_utf8_lossy(&nm.stderr));
        let nm = String::from_utf8_lossy(&nm.stdout);
        let linked: Vec<String> = nm.lines().filter_map(|l| l.split_whitespace().next()).map(symbol).collect();
        let fragments: Vec<_> = linked.iter().filter_map(|n| cold_fragment_name(n).map(|(parent, _)| (n, parent))).collect();
        for (name, parent) in &fragments {
            assert!(linked.iter().any(|n| n == parent), "lto={lto}: {name} has no parent in the executable");
        }
        // `single` and `lone` have cold code of their own (in `lone`, only a
        // whole program knows that the drop does not unwind). The instantiations
        // of `generic` share theirs, and so do the functions `inlined` went into.
        for own in if lto { &["6single", "4lone"][..] } else { &["6single"] } {
            assert!(fragments.iter().any(|(n, _)| n.contains(own)), "lto={lto}: {own}: {fragments:?}");
        }
        for shared in ["7generic", "7outer_"] {
            assert!(linked.iter().any(|n| n.contains(shared) && n.contains(".forge_cold.")), "lto={lto}: {shared}");
        }

        for path in std::fs::read_dir(&used).unwrap().map(|e| e.unwrap().path()) {
            if path.extension().is_none_or(|e| e != "o") {
                continue;
            }
            let bytes = std::fs::read(&path).unwrap();
            let Ok(obj) = object::File::parse(&*bytes) else { continue };
            let functions: Vec<_> = obj
                .symbols()
                .filter(|s| !matches!(s.kind(), object::SymbolKind::Section | object::SymbolKind::File))
                .filter_map(|s| {
                    let sec = obj.section_by_index(s.section_index()?).ok()?;
                    sec.name().ok()?.contains("text").then(|| (symbol(s.name().unwrap()), sec.index(), s.address()))
                })
                .collect();
            for from in obj.sections().filter(|s| s.name().is_ok_and(|n| n.contains("text"))) {
                for (at, r) in from.relocations() {
                    let object::RelocationTarget::Symbol(target) = r.target() else { continue };
                    let target = obj.symbol_by_index(target).unwrap();
                    let target_name = symbol(target.name().unwrap_or(""));
                    let Some((parent, _)) = cold_fragment_name(&target_name) else { continue };
                    let at = at + from.address();
                    let source = functions.iter().filter(|f| f.1 == from.index() && f.2 <= at).max_by_key(|f| f.2).unwrap();
                    assert_eq!(source.0, parent, "lto={lto}: {target_name} is entered from {} ({})", source.0, path.display());
                }
            }
        }
    }
    let _ = std::fs::remove_dir_all(&dir);
}

/// The allocator settings the wrapper gives rustc do not reach the crate:
/// neither its `option_env!` nor the dep-info Cargo compares with its own
/// environment. Settings of the user's do.
#[test]
fn allocator_settings_of_the_wrapper_stay_out_of_the_crate() {
    let Some(plugin) = plugin() else { return };
    let dir = scratch("allocator-settings");
    let src = dir.join("probe.rs");
    std::fs::write(&src, "fn main() {\n    println!(\"{:?}\", option_env!(\"MALLOC_CONF\"));\n}\n").unwrap();
    let exe = dir.join("probe");
    for (ours, printed, dep) in [(true, "None\n", "# env-dep:MALLOC_CONF\n"), (false, "Some(\"narenas:4\")\n", "# env-dep:MALLOC_CONF=narenas:4\n")] {
        let mut cmd = rustc();
        cmd.env("MALLOC_CONF", "narenas:4").env_remove("__FORGE_MALLOC_CONF");
        if ours {
            cmd.env("__FORGE_MALLOC_CONF", "1");
        }
        let out = cmd
            .arg(format!("-Zcodegen-backend={}", plugin.display()))
            .args(["--edition=2024", "-O", "--emit=dep-info,link", "--out-dir"])
            .arg(&dir).arg(&src).output().unwrap();
        assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
        let info = std::fs::read_to_string(dir.join("probe.d")).unwrap();
        assert!(info.contains(dep), "{info}");
        assert_eq!(String::from_utf8_lossy(&Command::new(&exe).output().unwrap().stdout), printed);
    }
    let _ = std::fs::remove_dir_all(&dir);
}

/// A whole program with debug information uses the function cache. Lines
/// added above its functions, a new source file and an edited function leave
/// the entries of the other functions valid, and `FORGE_CGU_CACHE=verify`
/// finds the object, line tables and variables included, to be what a compile
/// without the cache gives.
#[test]
fn whole_program_cache_covers_debug_info() {
    use std::fmt::Write as _;
    let Some(plugin) = plugin() else { return };
    for debug in ["1", "2"] {
        let dir = scratch(&format!("whole-program-debug-{debug}"));
        let store = dir.join("store");
        std::fs::create_dir_all(&store).unwrap();
        let dep = "#[inline]\npub fn mix(x: u64, k: u64) -> u64 {\n    let y = x ^ (x >> 29);\n    let z = y.wrapping_mul(0xbf58_476d_1ce4_e5b9);\n    if z & 64 != 0 {\n        z.rotate_left(k as u32)\n    } else {\n        z ^ k\n    }\n}\n";
        // No bounds checks: the location a panic reports is data the function
        // reads, so a moved line changes its key with or without debug info.
        let mut app = String::new();
        for i in 0..520u32 {
            writeln!(
                app,
                "#[inline(never)]\nfn f{i}(x: u64) -> u64 {{\n    let mut y = x ^ {i};\n    let mut seen = [x; 3];\n    for k in 0..(x & 7) {{\n        y = dep::mix(y, k + {})\n            .wrapping_add({});\n        if y & 1 == 0 {{ seen[0] = y }} else {{ seen[1] = y }}\n    }}\n    std::hint::black_box(&mut seen);\n    y ^ seen[0].wrapping_sub(seen[2])\n}}",
                i % 13,
                i * 7 + 1,
            )
            .unwrap();
        }
        let table: Vec<String> = (0..520).map(|i| format!("f{i}")).collect();
        write!(
            app,
            "static TABLE: [fn(u64) -> u64; 520] = [{}];\nfn main() {{\n    let mut acc = std::hint::black_box(3);\n    for f in std::hint::black_box(&TABLE) {{\n        acc = f(acc);\n    }}\n    println!(\"{{acc}}\");\n}}\n",
            table.join(", ")
        )
        .unwrap();
        let level = format!("-Cdebuginfo={debug}");
        let build = |dep: &str, app: &str, mode: Option<&str>| {
            std::fs::write(dir.join("dep.rs"), dep).unwrap();
            std::fs::write(dir.join("app.rs"), app).unwrap();
            build_whole_program(&plugin, &dir, "dep", false, &[&level]);
            let mut cmd = whole_program_rustc(&plugin, &dir, "app", true, &[&level, "--extern", "dep"]);
            cmd.env("__FORGE_LTO_CACHE", &store).env("__FORGE_LTO_CACHE_ID", "whole-program-debug-v1");
            if let Some(mode) = mode {
                cmd.env("FORGE_CGU_CACHE", mode);
            }
            let out = cmd.output().unwrap();
            let text = String::from_utf8_lossy(&out.stderr).into_owned();
            assert!(out.status.success(), "debug={debug}:\n{text}");
            text
        };
        // `early 1/2 bodies 3/4 codegen 5/6`: the hits and the lookups.
        let counts = |text: &str| -> Vec<(usize, usize)> {
            let line = text.lines().find_map(|l| l.split_once("whole-program cache ")).unwrap_or_else(|| panic!("no cache, debug={debug}:\n{text}")).1;
            line.split(' ').filter_map(|w| w.split_once('/')).map(|(h, t)| (h.parse().unwrap(), t.parse().unwrap())).collect()
        };
        assert!(counts(&build(dep, &app, None)).iter().all(|&(_, lookups)| lookups > 0));

        std::fs::write(dir.join("extra.rs"), "#[inline(never)]\npub fn extra(x: u64) -> u64 {\n    std::hint::black_box(x) ^ 5\n}\n").unwrap();
        let moved = format!("// one\n// two\n\nmod extra;\n{app}").replace("black_box(3)", "black_box(extra::extra(3))");
        let edited = moved.replace("x ^ 100;", "x ^ 100100;");
        assert_ne!(edited, moved);
        let moved_dep = format!("// one\n{dep}");
        for (what, dep, app) in [("lines and a file added", moved_dep.as_str(), &moved), ("one function edited", dep, &edited)] {
            let text = build(dep, app, Some("verify"));
            for (hits, lookups) in counts(&text) {
                assert!(hits * 100 >= lookups * 95, "debug={debug}, {what}: {hits} hits of {lookups}:\n{text}");
            }
        }
        let _ = std::fs::remove_dir_all(&dir);
    }
}

/// `FORGE_CGU_CACHE=verify` and a whole-program object:
/// - It compiles and compares even when the store has the object.
/// - After a mismatch the store has nothing left of it: no object, no list of
///   dropped symbols next to it, and none of the functions it came from.
#[test]
fn verify_checks_a_stored_whole_program_object_and_stores_no_mismatch() {
    use std::fmt::Write as _;
    const MAGIC: u32 = 0x2bd1_e995;
    let Some(plugin) = plugin() else { return };
    let dir = scratch("verify-whole-program");
    let store = dir.join("lto-cache");
    std::fs::create_dir_all(&store).unwrap();
    std::fs::write(dir.join("dep.rs"), "#[inline(never)]\npub fn dep(x: u64) -> u64 { std::hint::black_box(x) ^ 3 }\n").unwrap();
    // Enough functions for the cache, and one large enough to be in it.
    let mut plug = format!(
        "extern crate dep;\n#[unsafe(no_mangle)]\npub extern \"C\" fn large(mut x: u64, n: u64) -> u64 {{\n    let mut a = dep::dep(x);\n    for i in 0..n {{\n        \
         x = x.wrapping_mul(a | 1) ^ {MAGIC};\n        a = a.rotate_left((x & 31) as u32).wrapping_add(x ^ i);\n        \
         if (x ^ a) & 4 != 0 {{ a ^= x.rotate_right(7) }} else {{ a = a.wrapping_sub(i.rotate_left(11)) }}\n        a ^= a >> 17;\n    }}\n    a ^ x\n}}\n"
    );
    for i in 0..520 {
        writeln!(plug, "#[unsafe(no_mangle)]\npub extern \"C\" fn small_{i}(x: u64) -> u64 {{ x.wrapping_mul({}) }}", 2 * i + 3).unwrap();
    }
    std::fs::write(dir.join("plug.rs"), plug).unwrap();

    let build = |source: &str, kind: &str, mode: Option<&str>| {
        let mut cmd = rustc();
        for (k, _) in std::env::vars_os() {
            if k.to_str().is_none_or(|s| s.starts_with("FORGE_") || s.starts_with("__FORGE_")) {
                cmd.env_remove(k);
            }
        }
        cmd.arg(format!("-Zcodegen-backend={}", plugin.display()))
            .args(["--edition=2024", "-O", "-Cprefer-dynamic", "-Ccodegen-units=1", "--crate-type", kind, "-L"])
            .arg(&dir)
            .arg("--out-dir")
            .arg(&dir)
            .arg(dir.join(source))
            .envs([("FORGE_LTO", "1"), ("FORGE_DYLIB_LTO", "1"), ("FORGE_TIME", "1")])
            .env("__FORGE_LTO_CACHE", &store)
            .env("__FORGE_LTO_CACHE_ID", "test-verify-whole-program-v1");
        if let Some(mode) = mode {
            cmd.env("FORGE_CGU_CACHE", mode);
        }
        let out = cmd.output().unwrap();
        (out.status.success(), String::from_utf8_lossy(&out.stderr).into_owned())
    };
    // The files of the whole-program step in the store, by extension.
    let stored = || {
        let mut files = std::collections::BTreeMap::new();
        for sub in std::fs::read_dir(&store).unwrap().map(|e| e.unwrap().path()).filter(|p| p.is_dir()) {
            for file in std::fs::read_dir(sub).unwrap().map(|e| e.unwrap().path()) {
                if let Some(ext) = file.extension().and_then(|e| e.to_str()).filter(|e| ["o", "linked-drop", "early", "bodies", "codegen"].contains(e)) {
                    assert!(files.insert(ext.to_string(), file.clone()).is_none(), "two .{ext} files");
                }
            }
        }
        files
    };
    const FROM_STORE: &str = "whole program from the store";

    let (ok, text) = build("dep.rs", "rlib", None);
    assert!(ok, "{text}");
    let (ok, text) = build("plug.rs", "dylib", None);
    assert!(ok && text.contains(": whole program of "), "{text}");
    assert_eq!(stored().len(), 5, "{:?}\n{text}", stored());
    let (ok, text) = build("plug.rs", "dylib", None);
    assert!(ok && text.contains(FROM_STORE), "{text}");
    let (ok, text) = build("plug.rs", "dylib", Some("verify"));
    let hits = text.lines().find_map(|l| l.split_once("whole-program cache early ")).map(|(_, counts)| counts);
    assert!(ok && !text.contains(FROM_STORE) && hits.is_some_and(|counts| !counts.contains("0/")), "{text}");

    for object_stored in [true, false] {
        // Another constant in the saved body of `large`.
        let files = stored();
        assert_eq!(files.len(), 5, "{files:?}");
        let saved = std::fs::read(&files["bodies"]).unwrap();
        let mut payload = saved[32..].to_vec();
        let constant = (2 * MAGIC).to_le_bytes();
        let at: Vec<usize> = (0..payload.len() - 4).filter(|&i| payload[i..i + 4] == constant).collect();
        assert!(!at.is_empty(), "no constant in {} bytes", payload.len());
        at.iter().for_each(|&i| payload[i] ^= 4);
        std::fs::write(&files["bodies"], [blake3::hash(&payload).as_bytes().as_slice(), &payload].concat()).unwrap();
        std::fs::remove_file(&files["codegen"]).unwrap();
        if !object_stored {
            std::fs::remove_file(&files["o"]).unwrap();
            std::fs::remove_file(&files["linked-drop"]).unwrap();
        }
        let (ok, text) = build("plug.rs", "dylib", Some("verify"));
        assert!(!ok && text.contains("FORGE_CGU_CACHE=verify mismatch for "), "{text}");
        assert!(stored().is_empty(), "left after a mismatch: {:?}\n{text}", stored());

        // `verify` stores what it found right.
        let (ok, text) = build("plug.rs", "dylib", Some("verify"));
        assert!(ok, "{text}");
        let (ok, text) = build("plug.rs", "dylib", None);
        assert!(ok && text.contains(FROM_STORE), "{text}");
    }
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn x86_fractional_power_of_two_remainder_vectorizes() {
    use object::{Object, ObjectSymbol};
    let Some(plugin) = plugin() else { return };
    if !cfg!(all(target_arch = "x86_64", target_os = "linux")) {
        return;
    }

    let dir = scratch("fractional-power-of-two-remainder");
    let src = dir.join("phase.rs");
    let obj = dir.join("phase.o");
    for (feat, ty, rhs, want_libcall) in [
        ("+avx2", "f32", "0.25", false),
        ("+avx2", "f64", "-0.000030517578125", false),
        ("-avx2", "f32", "0.25", true),
        ("+avx2", "f32", "0.3", true),
        ("+avx2", "f32", "0.0000152587890625", true),
        ("+avx2", "f32", "divisor", true),
    ] {
        std::fs::write(
            &src,
            format!(
                r#"#![no_std]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn phase(src: *const {ty}, dst: *mut {ty}, n: usize, _divisor: {ty}) {{
    for i in 0..n {{
        unsafe {{ dst.add(i).write(src.add(i).read() % {}); }}
    }}
}}
"#,
                if rhs == "divisor" { "_divisor" } else { rhs }
            ),
        )
        .unwrap();
        let output = rustc()
            .args(["--edition=2024", "--crate-type=lib", "--emit=obj", "-Copt-level=3", "-Cpanic=abort"])
            .arg(format!("-Ctarget-feature={feat}"))
            .arg(format!("-Zcodegen-backend={}", plugin.display()))
            .env("FORGE_NO_LLVM_FALLBACK", "1")
            .arg(&src)
            .arg("-o")
            .arg(&obj)
            .output()
            .unwrap();
        assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stderr));
        let bytes = std::fs::read(&obj).unwrap();
        let file = object::File::parse(bytes.as_slice()).unwrap();
        let has_libcall = file.symbols().any(|s| s.is_undefined() && s.name().is_ok_and(|n| matches!(n, "fmodf" | "fmod")));
        assert_eq!(has_libcall, want_libcall, "{feat}, {ty} % {rhs}");
        if !want_libcall && let Some(objdump) = find_llvm_objdump() {
            let output = Command::new(objdump).arg("-d").arg(&obj).output().unwrap();
            assert!(output.status.success());
            let listing = String::from_utf8_lossy(&output.stdout);
            let op = if ty == "f32" { "vroundps" } else { "vroundpd" };
            assert!(listing.contains(op), "expected {op} for {ty} % {rhs}:\n{listing}");
        }
    }
    let _ = std::fs::remove_dir_all(&dir);
}

/// The actual stdarch memory-store intrinsic selects the native dword opcode
/// and writes exactly popcount(mask) contiguous lanes, even beside a guard page.
#[cfg(all(target_arch = "x86_64", target_os = "linux"))]
#[test]
fn x86_avx512_compress_store_uses_native_dword_op() {
    let Some(plugin) = plugin() else { return };
    let Some(objdump) = find_llvm_objdump() else { return };
    let src = workspace_root().join("tests/interop/avx512_compress_store.rs");
    let dir = scratch("x86-avx512-compress-store");
    for fallback in [false, true] {
        let bin = dir.join(if fallback { "fallback" } else { "native" });
        let out = rustc()
            .args(["--edition=2024", "-Copt-level=3", "-Cpanic=abort", "-Ctarget-feature=+popcnt"])
            .arg(format!("-Zcodegen-backend={}", plugin.display()))
            .arg(&src).arg("-o").arg(&bin)
            .env("FORGE_NO_LLVM_FALLBACK", "1")
            .env("FORGE_NO_V512", if fallback { "1" } else { "0" })
            .output()
            .unwrap();
        assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
        let out = Command::new(&objdump).arg("-d").arg(&bin).output().unwrap();
        assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
        let asm = String::from_utf8_lossy(&out.stdout);
        let (_, body) = asm.split_once("<compress_block>:").expect("compress_block symbol");
        let body = body.split("\n\n").next().unwrap();
        assert_eq!(body.contains("vpcompressd"), !fallback, "{body}");
        if !fallback {
            let (_, positive) = asm.split_once("<compress_positive>:").expect("compress_positive symbol");
            let positive = positive.split("\n\n").next().unwrap();
            assert!(positive.contains("vpcompressd") && positive.contains("popcnt"), "{positive}");
            assert_eq!(positive.matches("kmovw").count(), 1, "{positive}");
            assert!(!positive.contains("movzx"), "{positive}");
        }
        if std::arch::is_x86_feature_detected!("avx512f") && std::arch::is_x86_feature_detected!("popcnt") {
            let out = Command::new(&bin).output().unwrap();
            assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
        }
    }
    let _ = std::fs::remove_dir_all(dir);
}

#[test]
fn aarch64_fractional_power_of_two_remainder_vectorizes() {
    use object::{Object, ObjectSymbol};
    let Some(plugin) = plugin() else { return };
    let target = if cfg!(target_os = "macos") { "aarch64-apple-darwin" } else { "aarch64-unknown-linux-gnu" };
    let has_core = rustc()
        .args(["--print", "target-libdir", "--target", target])
        .output()
        .ok()
        .filter(|o| o.status.success())
        .and_then(|o| std::fs::read_dir(String::from_utf8_lossy(&o.stdout).trim()).ok())
        .is_some_and(|d| d.filter_map(Result::ok).any(|e| e.file_name().to_string_lossy().starts_with("libcore-")));
    if !has_core {
        eprintln!("skipped: no {target} standard library");
        return;
    }
    let dir = scratch("aarch64-fractional-power-of-two-remainder");
    let src = dir.join("phase.rs");
    let obj = dir.join("phase.o");
    for (ty, rhs, want_libcall) in [
        ("f32", "0.25", false),
        ("f64", "-0.000030517578125", false),
        ("f32", "0.3", true),
        ("f32", "0.0000152587890625", true),
        ("f32", "_divisor", true),
    ] {
        std::fs::write(
            &src,
            format!(
                r#"#![no_std]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn phase(src: *const {ty}, dst: *mut {ty}, n: usize, _divisor: {ty}) {{
    for i in 0..n {{
        unsafe {{ dst.add(i).write(src.add(i).read() % {rhs}); }}
    }}
}}
"#,
            ),
        )
        .unwrap();
        let output = rustc()
            .args(["--target", target, "--edition=2024", "--crate-type=lib", "--emit=obj", "-Copt-level=3", "-Cpanic=abort"])
            .arg(format!("-Zcodegen-backend={}", plugin.display()))
            .env("FORGE_NO_LLVM_FALLBACK", "1")
            .arg(&src)
            .arg("-o")
            .arg(&obj)
            .output()
            .unwrap();
        assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stderr));
        let bytes = std::fs::read(&obj).unwrap();
        let file = object::File::parse(bytes.as_slice()).unwrap();
        let has_libcall = file.symbols().any(|s| s.is_undefined()
            && s.name().is_ok_and(|n| matches!(n, "fmodf" | "fmod" | "_fmodf" | "_fmod")));
        assert_eq!(has_libcall, want_libcall, "{ty} % {rhs}");
        if !want_libcall
            && let Some(objdump) = find_llvm_objdump()
            && objdump.file_name().is_some_and(|n| n.to_string_lossy().starts_with("llvm-objdump"))
        {
            let output = Command::new(objdump).arg("-d").arg(&obj).output().unwrap();
            assert!(output.status.success());
            let listing = String::from_utf8_lossy(&output.stdout);
            let shape = if ty == "f32" { ".4s" } else { ".2d" };
            assert!(
                listing.lines().any(|line| line.contains("frintz") && line.contains(shape)),
                "expected packed frintz{shape} for {ty} % {rhs}:\n{listing}"
            );
        }
    }
    let _ = std::fs::remove_dir_all(dir);
}

#[test]
fn aarch64_fractional_power_of_two_remainder_matches_fmod() {
    let Some(plugin) = plugin() else { return };
    if !cfg!(target_arch = "aarch64") {
        return;
    }
    let dir = scratch("aarch64-fractional-power-of-two-remainder-exec");
    let src = dir.join("rem_values.rs");
    let bin = dir.join("rem_values");
    std::fs::write(
        &src,
        r#"
use std::hint::black_box;

unsafe extern "C" {
    fn fmodf(x: f32, y: f32) -> f32;
    fn fmod(x: f64, y: f64) -> f64;
}

#[inline(never)]
fn rem_f32_pos_quarter(src: &[f32], dst: &mut [f32]) {
    for (o, &x) in dst.iter_mut().zip(src.iter()) {
        *o = x % 0.25f32;
    }
}

#[inline(never)]
fn rem_f32_neg_pow15(src: &[f32], dst: &mut [f32]) {
    for (o, &x) in dst.iter_mut().zip(src.iter()) {
        *o = x % -0.000030517578125f32;
    }
}

#[inline(never)]
fn rem_f64_pos_quarter(src: &[f64], dst: &mut [f64]) {
    for (o, &x) in dst.iter_mut().zip(src.iter()) {
        *o = x % 0.25f64;
    }
}

#[inline(never)]
fn rem_f64_neg_pow15(src: &[f64], dst: &mut [f64]) {
    for (o, &x) in dst.iter_mut().zip(src.iter()) {
        *o = x % -0.000030517578125f64;
    }
}

fn check_f32(label: &str, d: f32, k: u32, f: fn(&[f32], &mut [f32])) {
    let d_abs = d.abs();
    let boundary = f32::from_bits(((127 + 23 - k) << 23) as u32);
    let inputs: [f32; 29] = [
        0.0,
        -0.0,
        f32::from_bits(1),
        -f32::from_bits(1),
        f32::from_bits(0x0040_0000),
        -f32::from_bits(0x0040_0000),
        f32::from_bits(0x007f_ffff),
        -f32::from_bits(0x007f_ffff),
        d_abs * 0.5,
        -d_abs * 0.5,
        d_abs.next_down(),
        -d_abs.next_down(),
        d_abs,
        -d_abs,
        d_abs.next_up(),
        -d_abs.next_up(),
        1.375,
        -1.375,
        boundary.next_down(),
        -boundary.next_down(),
        boundary,
        -boundary,
        boundary.next_up(),
        -boundary.next_up(),
        f32::MAX,
        -f32::MAX,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::from_bits(0x7fc0_0001),
    ];
    let mut all = inputs.to_vec();
    all.push(f32::from_bits(0xffc0_0042));
    all.push(f32::from_bits(0x7f80_0001));
    let mut out = vec![0.0f32; all.len()];
    black_box(f)(black_box(&all), black_box(&mut out));
    for (i, (&x, &got)) in all.iter().zip(out.iter()).enumerate() {
        let want = unsafe { fmodf(black_box(x), black_box(d)) };
        if want.is_nan() {
            assert!(got.is_nan(), "{label}[{i}] x={x:#x}: got={got:#x} expected NaN", x = x.to_bits(), got = got.to_bits());
            assert_ne!(got.to_bits() & 0x0040_0000, 0, "{label}[{i}] expected quiet NaN, got={:#x}", got.to_bits());
        } else {
            assert_eq!(
                got.to_bits(),
                want.to_bits(),
                "{label}[{i}] x={x:?} ({:#010x}) d={d:?}: got={got:?} ({:#010x}) want={want:?} ({:#010x})",
                x.to_bits(),
                got.to_bits(),
                want.to_bits()
            );
        }
    }
    // Also exercise the single-element scalar tail path.
    for (i, &x) in all.iter().enumerate() {
        let mut single = [0.0f32; 1];
        black_box(f)(black_box(&[x]), black_box(&mut single));
        let want = unsafe { fmodf(black_box(x), black_box(d)) };
        let got = single[0];
        if want.is_nan() {
            assert!(got.is_nan(), "{label} scalar[{i}]");
            assert_ne!(got.to_bits() & 0x0040_0000, 0, "{label} scalar[{i}] quiet NaN");
        } else {
            assert_eq!(got.to_bits(), want.to_bits(), "{label} scalar[{i}] x={x:?}");
        }
    }
}

fn check_f64(label: &str, d: f64, k: u64, f: fn(&[f64], &mut [f64])) {
    let d_abs = d.abs();
    let boundary = f64::from_bits((1023 + 52 - k) << 52);
    let inputs: [f64; 29] = [
        0.0,
        -0.0,
        f64::from_bits(1),
        -f64::from_bits(1),
        f64::from_bits(0x0008_0000_0000_0000),
        -f64::from_bits(0x0008_0000_0000_0000),
        f64::from_bits(0x000f_ffff_ffff_ffff),
        -f64::from_bits(0x000f_ffff_ffff_ffff),
        d_abs * 0.5,
        -d_abs * 0.5,
        d_abs.next_down(),
        -d_abs.next_down(),
        d_abs,
        -d_abs,
        d_abs.next_up(),
        -d_abs.next_up(),
        1.375,
        -1.375,
        boundary.next_down(),
        -boundary.next_down(),
        boundary,
        -boundary,
        boundary.next_up(),
        -boundary.next_up(),
        f64::MAX,
        -f64::MAX,
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::from_bits(0x7ff8_0000_0000_0001),
    ];
    let mut all = inputs.to_vec();
    all.push(f64::from_bits(0xfff8_0000_0000_0042));
    all.push(f64::from_bits(0x7ff0_0000_0000_0001));
    let mut out = vec![0.0f64; all.len()];
    black_box(f)(black_box(&all), black_box(&mut out));
    for (i, (&x, &got)) in all.iter().zip(out.iter()).enumerate() {
        let want = unsafe { fmod(black_box(x), black_box(d)) };
        if want.is_nan() {
            assert!(got.is_nan(), "{label}[{i}] x={:#x}: got={:#x} expected NaN", x.to_bits(), got.to_bits());
            assert_ne!(got.to_bits() & 0x0008_0000_0000_0000, 0, "{label}[{i}] expected quiet NaN, got={:#x}", got.to_bits());
        } else {
            assert_eq!(
                got.to_bits(),
                want.to_bits(),
                "{label}[{i}] x={x:?} ({:#018x}) d={d:?}: got={got:?} ({:#018x}) want={want:?} ({:#018x})",
                x.to_bits(),
                got.to_bits(),
                want.to_bits()
            );
        }
    }
    for (i, &x) in all.iter().enumerate() {
        let mut single = [0.0f64; 1];
        black_box(f)(black_box(&[x]), black_box(&mut single));
        let want = unsafe { fmod(black_box(x), black_box(d)) };
        let got = single[0];
        if want.is_nan() {
            assert!(got.is_nan(), "{label} scalar[{i}]");
            assert_ne!(got.to_bits() & 0x0008_0000_0000_0000, 0, "{label} scalar[{i}] quiet NaN");
        } else {
            assert_eq!(got.to_bits(), want.to_bits(), "{label} scalar[{i}] x={x:?}");
        }
    }
}

fn main() {
    check_f32("f32 % 2^-2", 0.25, 2, rem_f32_pos_quarter);
    check_f32("f32 % -2^-15", -0.000030517578125, 15, rem_f32_neg_pow15);
    check_f64("f64 % 2^-2", 0.25, 2, rem_f64_pos_quarter);
    check_f64("f64 % -2^-15", -0.000030517578125, 15, rem_f64_neg_pow15);
}
"#,
    )
    .unwrap();
    let output = rustc()
        .args(["--edition=2024", "--crate-type=bin", "-Copt-level=3"])
        .arg(format!("-Zcodegen-backend={}", plugin.display()))
        .env("FORGE_NO_LLVM_FALLBACK", "1")
        .arg(&src)
        .arg("-o")
        .arg(&bin)
        .output()
        .unwrap();
    assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stderr));
    let run = Command::new(&bin).output().unwrap();
    assert!(
        run.status.success(),
        "stdout: {}\nstderr: {}",
        String::from_utf8_lossy(&run.stdout),
        String::from_utf8_lossy(&run.stderr)
    );
    let _ = std::fs::remove_dir_all(dir);
}

/// Builds `counting_alloc`, a global allocator that counts calls, and aborts
/// on an invalid free and on a write next to a buffer.
///
/// A crate of its own, so `__rust_alloc`/`__rust_dealloc` stay canonical
/// imports while the program that uses it is optimized.
fn counting_alloc(plugin: &Path, dir: &Path, target: Option<&str>) -> PathBuf {
    let src = dir.join("counting_alloc.rs");
    let rlib = dir.join("libcounting_alloc.rlib");
    std::fs::write(
        &src,
        r#"
use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};

pub static ALLOCS: AtomicUsize = AtomicUsize::new(0);
pub static FREES: AtomicUsize = AtomicUsize::new(0);

const MARK: usize = 0x5eed_b10c_c0de_f00d_u64 as usize;

const GUARD: usize = 16;

fn padded(l: Layout) -> (Layout, usize) {
    let front = l.align().max(16);
    (Layout::from_size_align(l.size() + front + GUARD, front).unwrap(), front)
}

pub struct CheckingAlloc;

unsafe impl GlobalAlloc for CheckingAlloc {
    unsafe fn alloc(&self, l: Layout) -> *mut u8 {
        ALLOCS.fetch_add(1, Relaxed);
        let (full, front) = padded(l);
        unsafe {
            let p = System.alloc(full);
            if p.is_null() {
                return p;
            }
            p.write_bytes(0xa5, full.size());
            p.cast::<usize>().write(l.size() ^ MARK);
            p.add(front)
        }
    }

    unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
        FREES.fetch_add(1, Relaxed);
        let (full, front) = padded(l);
        unsafe {
            let base = p.sub(front);
            if base.cast::<usize>().read() != l.size() ^ MARK {
                eprintln!("invalid free of non-heap pointer for {} bytes", l.size());
                std::process::abort();
            }
            let untouched = |at: *const u8, n: usize| (0..n).all(|k| at.add(k).read() == 0xa5);
            if !untouched(base.add(8), front - 8) || !untouched(p.add(l.size()), GUARD) {
                eprintln!("write outside a buffer of {} bytes", l.size());
                std::process::abort();
            }
            base.cast::<usize>().write(0);
            System.dealloc(base, full);
        }
    }
}

#[global_allocator]
static GLOBAL: CheckingAlloc = CheckingAlloc;

pub fn counts() -> (usize, usize) {
    (ALLOCS.load(Relaxed), FREES.load(Relaxed))
}
"#,
    )
    .unwrap();
    let build = rustc()
        .args(["--edition=2021", "--crate-type=rlib", "--crate-name=counting_alloc", "-Copt-level=2", "-Cdebuginfo=0"])
        .args(target.map(|t| format!("--target={t}")))
        .arg(format!("-Zcodegen-backend={}", plugin.display()))
        .arg(&src)
        .arg("-o")
        .arg(&rlib)
        .output()
        .unwrap();
    assert!(build.status.success(), "counting_alloc build failed:\n{}", String::from_utf8_lossy(&build.stderr));
    rlib
}

#[test]
fn vec_from_elem_bounded_heap2stack_end_to_end() {
    let Some(plugin) = plugin() else { return };
    if cfg!(target_pointer_width = "32") {
        return;
    }
    let dir = scratch("vec-from-elem-heap2stack");
    let alloc_rlib = counting_alloc(&plugin, &dir, None);
    let main_src = dir.join("main.rs");
    let main_bin = dir.join("main");

    std::fs::write(
        &main_src,
        r#"
use std::collections::VecDeque;
use std::hint::black_box;
use std::panic::{AssertUnwindSafe, catch_unwind};

// Non-trivial Clone wrapper so `vec![Wrap(usize::MAX); n]` exercises the
// general `Vec::from_elem` / `extend_with` -> `self.reserve(n)` path across
// all rustc versions.
#[derive(Copy, Eq, PartialEq)]
pub struct Wrap(usize);
impl Clone for Wrap {
    #[inline]
    fn clone(&self) -> Self {
        Wrap(self.0)
    }
}

#[inline(never)]
#[no_mangle]
pub fn fill_and_sum(n: usize, seed: usize) -> usize {
    let mut parent = vec![usize::MAX; n];
    if n > 0 {
        parent[0] = seed;
        for i in 1..n {
            parent[i] = parent[i - 1].wrapping_add(i);
        }
    }
    parent.iter().copied().fold(0usize, usize::wrapping_add)
}

#[inline(never)]
#[no_mangle]
pub fn fill_and_sum_custom_clone(n: usize, seed: usize) -> usize {
    let mut parent = vec![Wrap(usize::MAX); n];
    if n > 0 {
        parent[0] = Wrap(seed);
        for i in 1..n {
            parent[i] = Wrap(parent[i - 1].0.wrapping_add(i));
        }
    }
    parent.iter().fold(0usize, |s, x| s.wrapping_add(x.0))
}

#[inline(never)]
#[no_mangle]
pub fn traverse_graph(edges: &[&[usize]], start: usize, goal: usize) -> usize {
    let mut parent = vec![usize::MAX; edges.len()];
    let mut queue = VecDeque::new();
    if start < edges.len() {
        parent[start] = start;
        queue.push_back(start);
    }
    while let Some(u) = queue.pop_front() {
        if u == goal {
            let mut steps = 0usize;
            let mut cur = goal;
            while cur != start {
                cur = parent[cur];
                steps += 1;
            }
            return steps;
        }
        for &v in edges[u] {
            if parent[v] == usize::MAX {
                parent[v] = u;
                queue.push_back(v);
            }
        }
    }
    usize::MAX
}

#[inline(never)]
#[no_mangle]
pub fn vec_then_push(n: usize) -> usize {
    let mut v = vec![usize::MAX; n];
    v.push(1);
    v.iter().copied().fold(0usize, usize::wrapping_add)
}

#[inline(never)]
#[no_mangle]
pub fn vec_custom_then_push(n: usize) -> usize {
    let mut v = vec![Wrap(usize::MAX); n];
    v.push(Wrap(1));
    v.iter().fold(0usize, |s, x| s.wrapping_add(x.0))
}

#[inline(never)]
#[no_mangle]
pub fn oob_panic(n: usize, idx: usize) -> usize {
    let mut v = vec![usize::MAX; n];
    v[idx] = 42;
    v.iter().copied().fold(0usize, usize::wrapping_add)
}

#[inline(never)]
#[no_mangle]
pub fn oob_panic_custom(n: usize, idx: usize) -> usize {
    let mut v = vec![Wrap(usize::MAX); n];
    v[idx] = Wrap(42);
    v.iter().fold(0usize, |s, x| s.wrapping_add(x.0))
}

fn reference_sum(n: usize, seed: usize) -> usize {
    if n == 0 {
        return 0;
    }
    let mut cur = seed;
    let mut total = cur;
    for i in 1..n {
        cur = cur.wrapping_add(i);
        total = total.wrapping_add(cur);
    }
    total
}

fn measure<R>(f: impl FnOnce() -> R) -> (R, usize, usize) {
    let (a0, f0) = counting_alloc::counts();
    let r = f();
    let (a1, f1) = counting_alloc::counts();
    (r, a1 - a0, f1 - f0)
}

fn main() {
    for &n in &[0usize, 1, 16, 99, 128, 129, 512] {
        let want = reference_sum(n, 7);
        let expect_allocs = usize::from(n > 128);

        let (got, a, f) = measure(|| fill_and_sum(black_box(n), black_box(7)));
        assert_eq!(got, want, "fill_and_sum({n})");
        assert_eq!((a, f), (expect_allocs, expect_allocs), "fill_and_sum({n}) allocs");

        let (got, a, f) = measure(|| fill_and_sum_custom_clone(black_box(n), black_box(7)));
        assert_eq!(got, want, "fill_and_sum_custom_clone({n})");
        assert_eq!((a, f), (expect_allocs, expect_allocs), "fill_and_sum_custom_clone({n}) allocs");

        let want_push = usize::MAX.wrapping_mul(n).wrapping_add(1);
        let (got, a, f) = measure(|| vec_then_push(black_box(n)));
        assert_eq!(got, want_push, "vec_then_push({n})");
        assert!(a >= 1 && a == f, "vec_then_push({n}) balanced heap allocs: {a}/{f}");

        let (got, a, f) = measure(|| vec_custom_then_push(black_box(n)));
        assert_eq!(got, want_push, "vec_custom_then_push({n})");
        assert!(a >= 1 && a == f, "vec_custom_then_push({n}) balanced heap allocs: {a}/{f}");
    }

    // Graph traversal with VecDeque + `vec![usize::MAX; edges.len()]`:
    // when start == edges.len() (no queue growth), `parent` is the only Vec.
    let empty_adj: &[usize] = &[];
    let small_graph = vec![empty_adj; 64];
    let (got, a, f) = measure(|| traverse_graph(black_box(&small_graph), black_box(64), black_box(0)));
    assert_eq!(got, usize::MAX);
    assert_eq!((a, f), (0, 0), "traverse_graph small parent should use stack");

    let large_graph = vec![empty_adj; 256];
    let (got, a, f) = measure(|| traverse_graph(black_box(&large_graph), black_box(256), black_box(0)));
    assert_eq!(got, usize::MAX);
    assert_eq!((a, f), (1, 1), "traverse_graph large parent should use heap");

    let g0: &[usize] = &[1, 2];
    let g1: &[usize] = &[2, 3];
    let g2: &[usize] = &[3];
    let g3: &[usize] = &[];
    let graph: [&[usize]; 4] = [g0, g1, g2, g3];
    assert_eq!(traverse_graph(black_box(&graph), black_box(0), black_box(3)), 2);

    // Unwind safety: out-of-bounds panic frees only heap allocations.
    // Warm up one-time panic/stderr initialization, then drop the caught
    // `Result` inside `measure` so panic payload allocations are balanced.
    assert_eq!(oob_panic(black_box(32), black_box(0)), usize::MAX.wrapping_mul(31).wrapping_add(42));
    assert_eq!(oob_panic_custom(black_box(32), black_box(0)), usize::MAX.wrapping_mul(31).wrapping_add(42));
    let _ = catch_unwind(AssertUnwindSafe(|| oob_panic(black_box(1), black_box(1))));

    let (ok32, a32, f32) = measure(|| catch_unwind(AssertUnwindSafe(|| oob_panic(black_box(32), black_box(32)))).is_err());
    assert!(ok32, "oob_panic(32, 32) must panic");
    assert_eq!(a32, f32, "oob_panic(32, 32) leaked or double-freed: {a32}/{f32}");
    let (ok256, a256, f256) = measure(|| catch_unwind(AssertUnwindSafe(|| oob_panic(black_box(256), black_box(256)))).is_err());
    assert!(ok256, "oob_panic(256, 256) must panic");
    assert_eq!(a256, f256, "oob_panic(256, 256) leaked or double-freed: {a256}/{f256}");
    assert_eq!(a256, a32 + 1, "expected 1 extra heap alloc on unwind for n=256 vs n=32 ({a256} vs {a32})");

    let (okc32, ac32, fc32) = measure(|| catch_unwind(AssertUnwindSafe(|| oob_panic_custom(black_box(32), black_box(32)))).is_err());
    assert!(okc32, "oob_panic_custom(32, 32) must panic");
    assert_eq!(ac32, fc32, "oob_panic_custom(32, 32) leaked or double-freed: {ac32}/{fc32}");
    let (okc256, ac256, fc256) = measure(|| catch_unwind(AssertUnwindSafe(|| oob_panic_custom(black_box(256), black_box(256)))).is_err());
    assert!(okc256, "oob_panic_custom(256, 256) must panic");
    assert_eq!(ac256, fc256, "oob_panic_custom(256, 256) leaked or double-freed: {ac256}/{fc256}");
    assert_eq!(ac256, ac32 + 1, "expected 1 extra heap alloc on unwind for custom n=256 vs n=32 ({ac256} vs {ac32})");

    // Capacity overflow still panics cleanly.
    let r = catch_unwind(AssertUnwindSafe(|| fill_and_sum(black_box(usize::MAX), black_box(0))));
    assert!(r.is_err(), "capacity overflow must panic");
}
"#,
    )
    .unwrap();

    let build_main = rustc()
        .args(["--edition=2021", "--crate-name=main", "-Copt-level=3", "-Cdebuginfo=0"])
        .arg(format!("-Zcodegen-backend={}", plugin.display()))
        .arg("--extern")
        .arg(format!("counting_alloc={}", alloc_rlib.display()))
        .env("FORGE_VERIFY_EACH_PASS", "1")
        .env("FORGE_PRINT_AFTER", "compact")
        .arg(&main_src)
        .arg("-o")
        .arg(&main_bin)
        .output()
        .unwrap();
    let stderr = String::from_utf8_lossy(&build_main.stderr);
    assert!(build_main.status.success(), "main build failed under FORGE_VERIFY_EACH_PASS=1:\n{stderr}");

    // Keep the final `compact` dump for each function (after `run_bounded_module`).
    let mut ir_funcs: std::collections::HashMap<String, String> = std::collections::HashMap::new();
    let mut cur: Option<String> = None;
    for line in stderr.lines() {
        if let Some(rest) = line.strip_prefix("func @") {
            let name = rest.split('(').next().unwrap_or("").to_owned();
            ir_funcs.insert(name.clone(), String::new());
            cur = Some(name);
        } else if line == "}" {
            cur = None;
        } else if let Some(ref name) = cur {
            let entry = ir_funcs.entry(name.clone()).or_default();
            entry.push_str(line);
            entry.push('\n');
        }
    }
    for name in ["fill_and_sum", "fill_and_sum_custom_clone", "traverse_graph", "oob_panic", "oob_panic_custom"] {
        let body = ir_funcs.get(name).unwrap_or_else(|| panic!("missing {name} in Forge IR"));
        assert!(!body.contains("do_reserve_and_handle"), "{name} kept dead reserve:\n{body}");
        assert!(body.contains("slot 1024 align 16"), "{name} did not promote to bounded stack slot:\n{body}");
    }
    for name in ["vec_then_push", "vec_custom_then_push"] {
        let body = ir_funcs.get(name).unwrap_or_else(|| panic!("missing {name} in Forge IR"));
        assert!(!body.contains("slot 1024"), "{name} must stay on heap because it pushes:\n{body}");
    }

    let run = Command::new(&main_bin).env("RUST_BACKTRACE", "0").output().unwrap();
    assert!(
        run.status.success(),
        "main run failed:\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&run.stdout),
        String::from_utf8_lossy(&run.stderr)
    );
    let _ = std::fs::remove_dir_all(&dir);
}

/// How `name` fills its buffer after the pass `after` (the first or the last
/// time it ran on it), read from the dumps of `FORGE_PRINT_AFTER=all`: the
/// most vector stores of one repeated word to that buffer in one block of a
/// loop. The buffer is what `__rust_alloc` returned or the bounded slot.
fn vector_fill_stores<'a>(dumps: &'a str, name: &str, after: &str, last: bool) -> (usize, &'a str) {
    let head = format!("func @{name}(");
    let mut found = dumps
        .split("; after ")
        .filter(|d| d.split_once('\n').is_some_and(|(pass, rest)| pass.trim() == after && rest.trim_start().starts_with(&head)));
    let body = if last { found.last() } else { found.next() };
    let body = body.unwrap_or_else(|| panic!("{name} is not in the dumps after {after}"));
    // Blocks by name, with their lines, and the params of all of them.
    let mut blocks: Vec<(&str, Vec<&str>)> = Vec::new();
    let mut params: Vec<(&str, &str, usize)> = Vec::new();
    for line in body.lines() {
        if line.starts_with("block") {
            let block = line.split(['(', ':']).next().unwrap();
            let list = line.split_once('(').and_then(|(_, l)| l.split_once(')')).map_or("", |(l, _)| l);
            params.extend(list.split(", ").enumerate().map(|(k, p)| (p.split(':').next().unwrap(), block, k)));
            blocks.push((block, Vec::new()));
        } else if line == "}" {
            break;
        } else if let Some((_, lines)) = blocks.last_mut() {
            lines.push(line.trim());
        }
    }
    let successors = |b: &str| -> Vec<&str> {
        let lines = blocks.iter().find(|x| x.0 == b).map_or(&[][..], |x| &x.1);
        let end = lines.last().copied().unwrap_or_default();
        end.split(|c: char| !c.is_ascii_alphanumeric()).filter(|w| blocks.iter().any(|x| x.0 == *w)).collect()
    };
    let in_loop = |b: &str| {
        let (mut seen, mut work) = (Vec::new(), successors(b));
        while let Some(x) = work.pop() {
            if !seen.contains(&x) {
                seen.push(x);
                work.extend(successors(x));
            }
        }
        seen.contains(&b)
    };
    let lines = || blocks.iter().flat_map(|(_, lines)| lines.iter().copied());
    let def = |v: &str| lines().find_map(|l| l.strip_prefix(v)?.strip_prefix(" = "));
    let repeated = |v: &str| {
        let twice = |c: &str| c.split_once(", ").is_some_and(|(x, y)| x == y);
        def(v).is_some_and(|d| d.starts_with("splat.i64x2 ") || d.strip_prefix("vconst ").is_some_and(twice))
    };
    // Follows an address through sums, `nonnull` and params to its origin.
    let in_buffer = |addr: &'a str| {
        let (mut seen, mut work) = (Vec::new(), vec![addr]);
        while let Some(v) = work.pop() {
            if seen.contains(&v) {
                continue;
            }
            seen.push(v);
            if let Some(d) = def(v) {
                let slot = d.strip_prefix("stack_addr ").is_some_and(|s| body.contains(&format!("  {s} = slot 1024 align 16\n")));
                if slot || d.starts_with("call @") && d.contains("__rust_alloc(") {
                    return true;
                }
                let args = ["iadd ", "nonnull.i64 "].iter().find_map(|op| d.strip_prefix(op));
                work.extend(args.into_iter().flat_map(|a| a.split(", ")));
            } else if let Some(&(_, block, k)) = params.iter().find(|p| p.0 == v) {
                let edge = format!("{block}(");
                let edges = lines().flat_map(|l| l.match_indices(&edge).map(|(at, _)| &l[at + edge.len()..]));
                work.extend(edges.filter_map(|args| args.split(')').next()?.split(", ").nth(k)));
            }
        }
        false
    };
    let fills = |l: &&'a str| {
        let Some((value, addr)) = l.strip_prefix("store ").and_then(|l| l.split_once(", ")) else { return false };
        repeated(value.split(' ').next_back().unwrap()) && in_buffer(addr.split(['+', '-', ' ']).next().unwrap())
    };
    let stores = blocks.iter().filter(|(b, _)| in_loop(b)).map(|(_, lines)| lines.iter().filter(|l| fills(l)).count());
    (stores.max().unwrap_or(0), body)
}

/// The loop that writes the elements of `vec![elem; n]` stores vectors, also
/// where the buffer is a stack slot, and writes exactly those elements.
#[test]
fn vec_from_elem_fill_loops_are_vectorized_end_to_end() {
    let Some(plugin) = plugin() else { return };
    if cfg!(target_pointer_width = "32") {
        return;
    }
    let source = r#"
use std::hint::black_box;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};

const PATTERN: usize = 0x0102_0304_0506_0708;
const SIZES: [usize; 18] = [0, 1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 98, 99, 100, 127, 128, 129];

// With a `Clone` of its own every version of std runs the general loop of
// `Vec::from_elem`, which counts the clones and the length.
#[derive(Copy, Debug, Eq, PartialEq)]
pub struct Wrap(usize);
impl Clone for Wrap {
    #[inline]
    fn clone(&self) -> Self {
        Wrap(self.0)
    }
}
impl From<Wrap> for usize {
    #[inline(always)]
    fn from(x: Wrap) -> usize {
        x.0
    }
}

/// Depends on the number of elements, on each of them and on its place.
#[inline(always)]
fn digest<T: Into<usize>>(v: impl ExactSizeIterator<Item = T>) -> usize {
    let n = v.len();
    v.fold(n, |s, x| s.rotate_left(7) ^ x.into())
}

fn measure<R>(f: impl FnOnce() -> R) -> (R, usize, usize) {
    let (a0, f0) = counting_alloc::counts();
    let r = f();
    let (a1, f1) = counting_alloc::counts();
    (r, a1 - a0, f1 - f0)
}

macro_rules! fills {
    ($($local:ident $keep:ident: $ty:ty = |$val:ident| $elem:expr;)*) => {
        $(
            #[inline(never)]
            #[no_mangle]
            pub fn $local(n: usize, $val: usize) -> usize {
                digest::<$ty>(vec![$elem; n].iter().copied())
            }

            #[inline(never)]
            #[no_mangle]
            pub fn $keep(n: usize, $val: usize) -> Vec<$ty> {
                vec![$elem; n]
            }
        )*

        fn check_fills(n: usize, val: usize, slots: bool) {
            $({
                let $val = val;
                let want: $ty = $elem;
                let name = stringify!($local);
                let (got, a, f) = measure(|| $local(black_box(n), black_box(val)));
                assert_eq!(got, digest((0..n).map(|_| black_box(want))), "{name}({n}, {val:#x})");
                let heap = usize::from(if slots { n > 128 } else { n > 0 });
                assert_eq!((a, f), (heap, heap), "{name}({n}, {val:#x}) allocs");

                let name = stringify!($keep);
                let (v, a, f) = measure(|| $keep(black_box(n), black_box(val)));
                let heap = usize::from(n > 0);
                assert_eq!((a, f), (heap, 0), "{name}({n}, {val:#x}) allocs");
                assert_eq!((v.len(), v.capacity()), (n, n), "{name}({n}, {val:#x})");
                assert!(v.iter().all(|&x| black_box(x) == want), "{name}({n}, {val:#x}): {v:x?}");
                // The guard bytes of the allocator are checked here.
                let ((), a, f) = measure(|| drop(black_box(v)));
                assert_eq!((a, f), (0, heap), "{name}({n}, {val:#x}) frees");
            })*
        }
    };
}

fills! {
    elem_local_zero elem_keep_zero: usize = |_val| 0;
    elem_local_max elem_keep_max: usize = |_val| usize::MAX;
    elem_local_pattern elem_keep_pattern: usize = |_val| PATTERN;
    elem_local_any elem_keep_any: usize = |val| val;
    elem_local_wrap_zero elem_keep_wrap_zero: Wrap = |_val| Wrap(0);
    elem_local_wrap_max elem_keep_wrap_max: Wrap = |_val| Wrap(usize::MAX);
    elem_local_wrap_pattern elem_keep_wrap_pattern: Wrap = |_val| Wrap(PATTERN);
    elem_local_wrap_any elem_keep_wrap_any: Wrap = |val| Wrap(val);
}

#[inline(never)]
#[no_mangle]
pub fn elem_pick(n: usize, k: usize) -> usize {
    vec![usize::MAX; n][k]
}

#[inline(never)]
#[no_mangle]
pub fn elem_pick_wrap(n: usize, k: usize) -> usize {
    vec![Wrap(usize::MAX); n][k].0
}

// (Direct calls all along: a function whose address is taken may be entered
// again while it runs, and gets no slot.)
macro_rules! check_panics {
    ($($call:expr, $want:expr;)*) => {$(
        let (r, a, f) = measure(|| catch_unwind(AssertUnwindSafe(|| $call)).ok());
        let want: Option<usize> = $want;
        assert_eq!(r, want, "{}", stringify!($call));
        assert_eq!(a, f, "{} allocs", stringify!($call));
    )*};
}

static CLONES: AtomicUsize = AtomicUsize::new(0);
static DROPS: AtomicUsize = AtomicUsize::new(0);
static FAIL_AT: AtomicUsize = AtomicUsize::new(0);

pub struct Counted(usize);
impl Clone for Counted {
    #[inline]
    fn clone(&self) -> Self {
        if CLONES.fetch_add(1, Relaxed) + 1 == FAIL_AT.load(Relaxed) {
            panic!("clone");
        }
        Counted(self.0)
    }
}
impl Drop for Counted {
    #[inline]
    fn drop(&mut self) {
        assert_eq!(self.0, PATTERN);
        DROPS.fetch_add(1, Relaxed);
    }
}

#[inline(never)]
fn counted(n: usize) -> usize {
    vec![Counted(PATTERN); n].iter().fold(0, |s, x| s ^ x.0)
}

fn main() {
    let slots = std::env::args().nth(1).as_deref() == Some("slots");
    // Prints failed checks only, not the panics the checks ask for.
    std::panic::set_hook(Box::new(|info| {
        if info.payload().downcast_ref::<String>().is_some_and(|s| s.starts_with("assertion")) {
            eprintln!("{info}");
        }
    }));
    // The first panic allocates what later ones reuse.
    let _ = catch_unwind(|| elem_pick(black_box(1), black_box(1)));

    for n in SIZES {
        for val in [0, usize::MAX, PATTERN, black_box(0x1f2e_3d4c_5b6a_7988)] {
            check_fills(n, val, slots);
        }
        for k in [0, n / 2, n.wrapping_sub(1), n, n + 1, usize::MAX] {
            let want = (k < n).then_some(usize::MAX);
            check_panics! {
                elem_pick(black_box(n), black_box(k)), want;
                elem_pick_wrap(black_box(n), black_box(k)), want;
            }
        }
        // The k-th clone panics: the clones before it and the original go.
        for k in [0, 1, 2, n / 2, n.saturating_sub(1), n] {
            CLONES.store(0, Relaxed);
            DROPS.store(0, Relaxed);
            FAIL_AT.store(k, Relaxed);
            let (r, a, f) = measure(|| catch_unwind(|| counted(black_box(n))).is_ok());
            let fails = (1..n).contains(&k);
            assert_eq!(r, !fails, "counted({n}), clone {k}");
            assert_eq!(CLONES.load(Relaxed), if fails { k } else { n.saturating_sub(1) }, "counted({n}), clone {k}");
            assert_eq!(DROPS.load(Relaxed), if fails { k } else { n.max(1) }, "counted({n}), clone {k}");
            assert_eq!(a, f, "counted({n}), clone {k}");
        }
    }
    for n in [usize::MAX, usize::MAX / 8, usize::MAX / 8 + 1, isize::MAX as usize / 8 + 1] {
        check_panics! {
            elem_local_max(black_box(n), black_box(1)), None;
            elem_local_any(black_box(n), black_box(1)), None;
            elem_local_wrap_max(black_box(n), black_box(1)), None;
            elem_keep_max(black_box(n), black_box(1)).len(), None;
        }
    }
}
"#;
    let build = |target: Option<&str>, level: u32, slots: bool| {
        let what = format!("{}-O{level}-{}", target.unwrap_or("host"), if slots { "slots" } else { "heap" });
        let dir = scratch(&format!("vec-from-elem-fill-{what}"));
        let alloc = counting_alloc(&plugin, &dir, target);
        let (src, bin) = (dir.join("main.rs"), dir.join("main"));
        std::fs::write(&src, source).unwrap();
        let mut cmd = rustc();
        cmd.args(["--edition=2021", "--crate-name=main", "-Cdebuginfo=0"])
            .arg(format!("-Copt-level={level}"))
            .args(target.map(|t| format!("--target={t}")))
            .arg(format!("-Zcodegen-backend={}", plugin.display()))
            .arg("--extern")
            .arg(format!("counting_alloc={}", alloc.display()))
            .env("FORGE_VERIFY_EACH_PASS", "1")
            .env("FORGE_PRINT_AFTER", "all")
            .env("FORGE_PRINT_FUNC", "elem_")
            .env_remove("FORGE_NO_BOUNDED_SLOTS");
        if !slots {
            cmd.env("FORGE_NO_BOUNDED_SLOTS", "1");
        }
        let output = cmd.arg(&src).arg("-o").arg(&bin).output().unwrap();
        let dumps = String::from_utf8_lossy(&output.stderr);
        let lines: Vec<&str> = dumps.lines().collect();
        assert!(output.status.success(), "{what}: build failed:\n{}", lines[lines.len().saturating_sub(60)..].join("\n"));

        for elem in ["max", "pattern", "any", "wrap_zero", "wrap_max", "wrap_pattern", "wrap_any"] {
            for place in ["local", "keep"] {
                let name = format!("elem_{place}_{elem}");
                for (pass, last) in [("loop_vectorize", false), ("compact", true)] {
                    // The path that allocates and fills may be a function of
                    // its own at the end (`fastpath`).
                    let slow = format!("{name}.slow");
                    let split = last && dumps.contains(&format!("func @{slow}("));
                    let (stores, body) = vector_fill_stores(&dumps, if split { &slow } else { &name }, pass, last);
                    // Newer versions of std fill with equal bytes themselves.
                    let bytes = elem == "max" && body.contains("  memset ");
                    assert!(stores >= 2 || bytes, "{what}: {name} is filled word by word after {pass}:\n{body}");
                }
                let (_, body) = vector_fill_stores(&dumps, &name, "compact", true);
                assert_eq!(body.contains("slot 1024 align 16"), slots && place == "local", "{what}: {name}\n{body}");
            }
        }

        let run = Command::new(&bin).arg(if slots { "slots" } else { "heap" }).output().unwrap();
        assert!(run.status.success(), "{what}: {:?}\n{}", run.status, String::from_utf8_lossy(&run.stderr));
        let _ = std::fs::remove_dir_all(&dir);
    };
    let mut targets = vec![None];
    if cfg!(all(target_os = "macos", target_arch = "aarch64")) && rosetta_target() {
        targets.push(Some("x86_64-apple-darwin"));
    }
    std::thread::scope(|s| {
        for &target in &targets {
            for level in [2, 3] {
                for slots in [true, false] {
                    let build = &build;
                    s.spawn(move || build(target, level, slots));
                }
            }
        }
    });
}

/// A `Handle` read only when the option is `Some`: `raw` may hold zero when
/// every option is `None`. `licm` moves the read and its `nonnull` out of
/// the loop, which `unroll` then removes, so nothing around the comparison
/// shows that the zero test is still needed.
#[test]
fn a_guarded_nonzero_read_in_an_unrolled_loop_keeps_its_zero_test() {
    let Some(plugin) = plugin() else { return };
    let dir = scratch("guarded-nonzero-read");
    let src = dir.join("probe.rs");
    std::fs::write(&src, r#"
use std::hint::black_box as bb;
use std::num::NonZeroU32;

#[derive(Clone, Copy, PartialEq)]
struct Handle(NonZeroU32);

#[inline(never)]
fn looped_read_array(opts: &[Option<Handle>; 4], raw: &u32) -> u32 {
    let mut n = 0u32;
    for &opt in opts {
        if let Some(o) = opt {
            let p = unsafe { *(raw as *const u32 as *const Handle) };
            if o == p {
                n = n.wrapping_mul(3).wrapping_add(1);
                continue;
            }
        }
        n = n.wrapping_mul(5).wrapping_add(2);
    }
    n
}

fn main() {
    let h = |x| NonZeroU32::new(x).map(Handle);
    println!("{}", looped_read_array(bb(&[None; 4]), bb(&0)));
    println!("{}", looped_read_array(bb(&[None, h(4), None, h(9)]), bb(&4)));
}
"#).unwrap();
    for level in ["0", "1", "2", "3"] {
        let exe = dir.join(if cfg!(windows) { "probe.exe" } else { "probe" });
        let out = rustc().env("FORGE_NO_LLVM_FALLBACK", "1")
            .arg(format!("-Zcodegen-backend={}", plugin.display()))
            .args(["--edition=2024", &format!("-Copt-level={level}"), "-o"])
            .arg(&exe).arg(&src).output().unwrap();
        assert!(out.status.success(), "O{level}: {}", String::from_utf8_lossy(&out.stderr));
        let run = Command::new(&exe).output().unwrap();
        assert_eq!(String::from_utf8_lossy(&run.stdout).lines().collect::<Vec<_>>(), ["312", "187"], "O{level}");
    }
    let _ = std::fs::remove_dir_all(&dir);
}

/// `opt == Some(p)` for a `NonZero` argument `p` is one comparison: `p` is
/// nonzero for the whole call, so `opt == 0` already fails it.
#[test]
fn an_option_equality_with_a_nonzero_argument_is_one_comparison() {
    let Some(plugin) = plugin() else { return };
    let dir = scratch("option-equality");
    let src = dir.join("probe.rs");
    std::fs::write(&src, r#"
use std::num::NonZeroU32;

#[derive(Clone, Copy, PartialEq)]
pub struct Handle(NonZeroU32);

#[unsafe(no_mangle)]
pub fn option_equality(opt: Option<Handle>, p: Handle, f: fn(u32) -> u32) -> u32 {
    if opt == Some(p) { f(1) } else { f(2) }
}
"#).unwrap();
    for level in ["2", "3"] {
        let out = rustc().env("FORGE_NO_LLVM_FALLBACK", "1")
            .env("FORGE_PRINT_AFTER", "layout")
            .env("FORGE_PRINT_FUNC", "option_equality")
            .arg(format!("-Zcodegen-backend={}", plugin.display()))
            .args(["--edition=2024", "--crate-type=lib", &format!("-Copt-level={level}"), "--emit=obj", "-o"])
            .arg(dir.join("probe.o")).arg(&src).output().unwrap();
        assert!(out.status.success(), "O{level}: {}", String::from_utf8_lossy(&out.stderr));
        let ir = String::from_utf8_lossy(&out.stderr);
        let ir = ir.split("func @option_equality(").nth(1).unwrap().split("\n}").next().unwrap();
        assert_eq!((ir.matches("brif ").count(), ir.matches("icmp ").count()), (1, 1), "O{level}: {ir}");
    }
    let _ = std::fs::remove_dir_all(&dir);
}

/// Two functions with the same code share one body, but not what rustc
/// promises about the arguments of one of them: a copy between two `&mut`
/// may move both words at once, a copy between `&Cell`s that overlap may
/// not.
#[test]
fn a_copy_between_cells_does_not_inherit_noalias_from_a_merge() {
    let Some(plugin) = plugin() else { return };
    let dir = scratch("merged-copy");
    let src = dir.join("probe.rs");
    std::fs::write(&src, r#"
#![forbid(unsafe_code)]
use std::cell::Cell;
use std::hint::black_box as bb;

// (The merge keeps the body whose name comes first.)
#[cold]
fn copy_a_mut(dst: &mut [u64; 2], src: &mut [u64; 2]) {
    dst[0] = src[0];
    dst[1] = src[1];
}

#[cold]
fn copy_b_ref(dst: &[Cell<u64>; 2], src: &[Cell<u64>; 2]) {
    dst[0].set(src[0].get());
    dst[1].set(src[1].get());
}

fn main() {
    let (mut a, mut b) = ([0u64; 2], [5u64, 6]);
    copy_a_mut(bb(&mut a), bb(&mut b));
    let m = [Cell::new(1u64), Cell::new(2), Cell::new(3)];
    copy_b_ref(bb(m[1..].try_into().unwrap()), bb(m[..2].try_into().unwrap()));
    println!("{a:?} {:?}", m.map(Cell::into_inner));
}
"#).unwrap();
    for level in ["0", "1", "2", "3", "s"] {
        let exe = dir.join(if cfg!(windows) { "probe.exe" } else { "probe" });
        let out = rustc().env("FORGE_NO_LLVM_FALLBACK", "1")
            .arg(format!("-Zcodegen-backend={}", plugin.display()))
            .args(["--edition=2024", &format!("-Copt-level={level}"), "-o"])
            .arg(&exe).arg(&src).output().unwrap();
        assert!(out.status.success(), "O{level}: {}", String::from_utf8_lossy(&out.stderr));
        let run = Command::new(&exe).output().unwrap();
        assert_eq!(String::from_utf8_lossy(&run.stdout).trim_end(), "[5, 6] [1, 1, 1]", "O{level}");
    }
    let _ = std::fs::remove_dir_all(&dir);
}

/// Wide `std::simd` (>16 B, including 32 B, 64 B, and 128 B `Simd<f32, 32>` /
/// `Simd<u32, 32>`): Mandelbrot kernel, wide integer `simd_mul`,
/// `simd_relaxed_fma`, unary float/int ops, and all `simd_reduce_*` intrinsics
/// match LLVM bit-for-bit across SSE2, AVX, AVX2+FMA, `FORGE_NO_V256=1`, and
/// `FORGE_NO_WIDE_SIMD=1`.
#[test]
fn wide_std_simd_ops_and_reductions_match_llvm() {
    let Some(plugin) = plugin() else { return };
    let dir = scratch("wide-std-simd-parity");
    let src = dir.join("probe.rs");
    std::fs::write(&src, r#"
#![feature(portable_simd, core_intrinsics)]
#![allow(internal_features)]
use std::hint::black_box as bb;
use std::intrinsics::simd::{
    simd_reduce_add_ordered, simd_reduce_add_unordered, simd_reduce_all, simd_reduce_and,
    simd_reduce_any, simd_reduce_max, simd_reduce_min, simd_reduce_mul_ordered,
    simd_reduce_mul_unordered, simd_reduce_or, simd_reduce_xor, simd_relaxed_fma,
    simd_round, simd_round_ties_even,
};
use std::simd::cmp::SimdPartialOrd;
use std::simd::num::{SimdFloat, SimdUint};
use std::simd::{Mask, Select, Simd, StdFloat};

#[inline(never)]
fn mandelbrot_32(cx: Simd<f32, 32>, cy: Simd<f32, 32>, max_iter: u32) -> Simd<u32, 32> {
    let mut zx = cx;
    let mut zy = cy;
    let mut counts = Simd::<u32, 32>::splat(0);
    let four = Simd::<f32, 32>::splat(4.0);
    let two = Simd::<f32, 32>::splat(2.0);
    let one = Simd::<u32, 32>::splat(1);
    for _ in 0..max_iter {
        let x2 = zx * zx;
        let y2 = zy * zy;
        let inside = (x2 + y2).simd_le(four);
        if !inside.any() {
            break;
        }
        counts = inside.select(counts + one, counts);
        let xy = zx * zy;
        zy = xy * two + cy;
        zx = x2 - y2 + cx;
    }
    counts
}

#[inline(never)]
fn mandelbrot_32_fma(cx: Simd<f32, 32>, cy: Simd<f32, 32>, max_iter: u32) -> Simd<u32, 32> {
    let mut zx = cx;
    let mut zy = cy;
    let mut counts = Simd::<u32, 32>::splat(0);
    let four = Simd::<f32, 32>::splat(4.0);
    let two = Simd::<f32, 32>::splat(2.0);
    let one = Simd::<u32, 32>::splat(1);
    for _ in 0..max_iter {
        let x2 = zx * zx;
        let y2 = zy * zy;
        let inside = (x2 + y2).simd_le(four);
        if !inside.any() {
            break;
        }
        counts = inside.select(counts + one, counts);
        let xy = zx * zy;
        zy = xy.mul_add(two, cy);
        zx = x2 - y2 + cx;
    }
    counts
}

#[inline(never)]
fn wide_mul_i8x32(a: Simd<i8, 32>, b: Simd<i8, 32>) -> Simd<i8, 32> { a * b }
#[inline(never)]
fn wide_mul_u16x16(a: Simd<u16, 16>, b: Simd<u16, 16>) -> Simd<u16, 16> { a * b }
#[inline(never)]
fn wide_mul_i32x8(a: Simd<i32, 8>, b: Simd<i32, 8>) -> Simd<i32, 8> { a * b }
#[inline(never)]
fn wide_mul_i32x16(a: Simd<i32, 16>, b: Simd<i32, 16>) -> Simd<i32, 16> { a * b }
#[inline(never)]
fn wide_mul_u32x32(a: Simd<u32, 32>, b: Simd<u32, 32>) -> Simd<u32, 32> { a * b }
#[inline(never)]
fn wide_mul_i64x4(a: Simd<i64, 4>, b: Simd<i64, 4>) -> Simd<i64, 4> { a * b }
#[inline(never)]
fn wide_mul_u64x16(a: Simd<u64, 16>, b: Simd<u64, 16>) -> Simd<u64, 16> { a * b }

#[inline(never)]
fn wide_relaxed_fma_f32x8(a: Simd<f32, 8>, b: Simd<f32, 8>, c: Simd<f32, 8>) -> Simd<f32, 8> {
    unsafe { simd_relaxed_fma(a, b, c) }
}
#[inline(never)]
fn wide_relaxed_fma_f32x32(a: Simd<f32, 32>, b: Simd<f32, 32>, c: Simd<f32, 32>) -> Simd<f32, 32> {
    unsafe { simd_relaxed_fma(a, b, c) }
}
#[inline(never)]
fn wide_relaxed_fma_f64x8(a: Simd<f64, 8>, b: Simd<f64, 8>, c: Simd<f64, 8>) -> Simd<f64, 8> {
    unsafe { simd_relaxed_fma(a, b, c) }
}

#[inline(never)]
fn wide_unary_f32x32(x: Simd<f32, 32>) -> [Simd<f32, 32>; 8] {
    [
        -x,
        x.abs(),
        x.abs().sqrt(),
        x.ceil(),
        x.floor(),
        x.trunc(),
        unsafe { simd_round_ties_even(x) },
        unsafe { simd_round(x) },
    ]
}

#[inline(never)]
fn wide_unary_f64x8(x: Simd<f64, 8>) -> [Simd<f64, 8>; 7] {
    [
        -x,
        x.abs(),
        x.abs().sqrt(),
        x.ceil(),
        x.floor(),
        x.trunc(),
        unsafe { simd_round_ties_even(x) },
    ]
}

#[inline(never)]
fn wide_neg_i32x32(x: Simd<i32, 32>) -> Simd<i32, 32> { -x }

fn f32_bits_slice<const N: usize>(v: Simd<f32, N>) -> Vec<u32> {
    v.to_array().into_iter().map(|x| if x.is_nan() { 0x7fc0_0000 } else { x.to_bits() }).collect()
}

fn f64_bits_slice<const N: usize>(v: Simd<f64, N>) -> Vec<u64> {
    v.to_array().into_iter().map(|x| if x.is_nan() { 0x7ff8_0000_0000_0000 } else { x.to_bits() }).collect()
}

fn main() {
    // 1. Mandelbrot 32-lane (128 B Simd<f32, 32> + Simd<u32, 32>).
    let cx = Simd::<f32, 32>::from_array(std::array::from_fn(|i| -2.0 + (i as f32) * 0.125));
    let cy = Simd::<f32, 32>::from_array(std::array::from_fn(|i| -1.0 + ((i % 8) as f32) * 0.25));
    let mc = mandelbrot_32(bb(cx), bb(cy), bb(64));
    println!("mandelbrot32={:?} sum={}", mc.to_array(), mc.reduce_sum());
    // Exact power-of-2 inputs where fused and unfused FMA are bit-identical.
    let cx2 = Simd::<f32, 32>::from_array(std::array::from_fn(|i| ((i as i32 - 16) as f32) * 0.125));
    let cy2 = Simd::<f32, 32>::from_array(std::array::from_fn(|i| ((i % 4) as f32 - 1.5) * 0.25));
    let mf = mandelbrot_32_fma(bb(cx2), bb(cy2), bb(8));
    println!("mandelbrot32_fma={:?}", mf.to_array());

    // 2. Wide integer simd_mul across 32 B, 64 B, 128 B and all widths.
    let a8 = Simd::<i8, 32>::from_array(std::array::from_fn(|i| (i as i8).wrapping_mul(11).wrapping_sub(50)));
    let b8 = Simd::<i8, 32>::from_array(std::array::from_fn(|i| (i as i8).wrapping_mul(7).wrapping_add(3)));
    println!("mul_i8x32={:?}", wide_mul_i8x32(bb(a8), bb(b8)).to_array());

    let a16 = Simd::<u16, 16>::from_array(std::array::from_fn(|i| (i as u16).wrapping_mul(1001).wrapping_add(7)));
    let b16 = Simd::<u16, 16>::from_array(std::array::from_fn(|i| (i as u16).wrapping_mul(313).wrapping_add(9)));
    println!("mul_u16x16={:?}", wide_mul_u16x16(bb(a16), bb(b16)).to_array());

    let a32_8 = Simd::<i32, 8>::from_array([-7, 13, i32::MAX, i32::MIN, 0, -1, 100_000, -999_999]);
    let b32_8 = Simd::<i32, 8>::from_array([3, -5, 2, -1, 42, -1, 50_000, 17]);
    println!("mul_i32x8={:?}", wide_mul_i32x8(bb(a32_8), bb(b32_8)).to_array());

    let a32_16 = Simd::<i32, 16>::from_array(std::array::from_fn(|i| (i as i32 - 8) * 100_003));
    let b32_16 = Simd::<i32, 16>::from_array(std::array::from_fn(|i| (i as i32) * 7919 - 30_000));
    println!("mul_i32x16={:?}", wide_mul_i32x16(bb(a32_16), bb(b32_16)).to_array());

    let a32_32 = Simd::<u32, 32>::from_array(std::array::from_fn(|i| (i as u32).wrapping_mul(0x9e37_79b1).wrapping_add(1)));
    let b32_32 = Simd::<u32, 32>::from_array(std::array::from_fn(|i| (i as u32).wrapping_mul(0x85eb_ca6b).wrapping_add(3)));
    println!("mul_u32x32={:?}", wide_mul_u32x32(bb(a32_32), bb(b32_32)).to_array());

    let a64_4 = Simd::<i64, 4>::from_array([i64::MAX, i64::MIN, -123_456_789_012, 0x1_0000_0003]);
    let b64_4 = Simd::<i64, 4>::from_array([3, -1, 987_654_321, 0x2_0000_0005]);
    println!("mul_i64x4={:?}", wide_mul_i64x4(bb(a64_4), bb(b64_4)).to_array());

    let a64_16 = Simd::<u64, 16>::from_array(std::array::from_fn(|i| (i as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15).wrapping_add(5)));
    let b64_16 = Simd::<u64, 16>::from_array(std::array::from_fn(|i| (i as u64).wrapping_mul(0xbf58_476d_1ce4_e5b9).wrapping_add(7)));
    println!("mul_u64x16={:?}", wide_mul_u64x16(bb(a64_16), bb(b64_16)).to_array());

    // 3. Wide simd_relaxed_fma (exact inputs for bit parity + rounding check).
    let fa8 = Simd::<f32, 8>::from_array([1.5, -2.0, 0.25, -0.0, 4.0, f32::INFINITY, f32::NAN, 8.0]);
    let fb8 = Simd::<f32, 8>::from_array([2.0, 3.5, -4.0, 1.0, -0.5, 2.0, 1.0, 0.125]);
    let fc8 = Simd::<f32, 8>::from_array([0.5, 1.0, 2.0, -0.0, 3.0, 1.0, 2.0, -1.0]);
    println!("rfma_f32x8={:?}", f32_bits_slice(wide_relaxed_fma_f32x8(bb(fa8), bb(fb8), bb(fc8))));

    let fa32 = Simd::<f32, 32>::from_array(std::array::from_fn(|i| ((i as i32 - 16) as f32) * 0.5));
    let fb32 = Simd::<f32, 32>::from_array(std::array::from_fn(|i| ((i % 7) as f32 - 3.0) * 0.25));
    let fc32 = Simd::<f32, 32>::from_array(std::array::from_fn(|i| (i as f32) * 0.125 - 2.0));
    println!("rfma_f32x32={:?}", f32_bits_slice(wide_relaxed_fma_f32x32(bb(fa32), bb(fb32), bb(fc32))));

    let da8 = Simd::<f64, 8>::from_array([1.5, -2.0, 0.25, -0.0, 4.0, f64::NEG_INFINITY, f64::NAN, 16.0]);
    let db8 = Simd::<f64, 8>::from_array([2.0, 3.5, -4.0, 1.0, -0.5, 2.0, 1.0, 0.0625]);
    let dc8 = Simd::<f64, 8>::from_array([0.5, 1.0, 2.0, -0.0, 3.0, 1.0, 2.0, -1.0]);
    println!("rfma_f64x8={:?}", f64_bits_slice(wide_relaxed_fma_f64x8(bb(da8), bb(db8), bb(dc8))));

    // Rounding-sensitive check: each lane must equal either fused or unfused.
    let rs_a = Simd::<f32, 32>::splat(1.0 + f32::EPSILON);
    let rs_b = Simd::<f32, 32>::splat(1.0 - f32::EPSILON);
    let rs_c = Simd::<f32, 32>::splat(-1.0);
    let fused = (1.0f32 + f32::EPSILON).mul_add(1.0 - f32::EPSILON, -1.0).to_bits();
    let unfused = ((1.0f32 + f32::EPSILON) * (1.0 - f32::EPSILON) + -1.0).to_bits();
    for x in wide_relaxed_fma_f32x32(bb(rs_a), bb(rs_b), bb(rs_c)).to_array() {
        let b = x.to_bits();
        assert!(b == fused || b == unfused, "unexpected relaxed_fma bits {b:#x}");
    }

    // 4. Wide unary float & int ops (32 B, 64 B, 128 B) including edge cases.
    let edge_f32: [f32; 32] = [
        -0.0, 0.0, 0.5, -0.5, 1.5, -1.5, 2.5, -2.5,
        3.7, -3.7, 4.2, -4.2, 9.0, 16.25, 0.0625, 100.0,
        f32::INFINITY, f32::NEG_INFINITY, f32::NAN, -1.0, 1.0, 1e-6, -1e-6, 8388607.5,
        -8388607.5, 8388608.0, -8388608.0, 0.25, -0.25, 0.75, -0.75, 42.0,
    ];
    for (k, v) in wide_unary_f32x32(bb(Simd::from_array(edge_f32))).into_iter().enumerate() {
        println!("unary_f32x32[{k}]={:?}", f32_bits_slice(v));
    }
    let edge_f64: [f64; 8] = [-0.0, 0.5, -1.5, 2.5, -3.7, f64::INFINITY, f64::NAN, 9.0];
    for (k, v) in wide_unary_f64x8(bb(Simd::from_array(edge_f64))).into_iter().enumerate() {
        println!("unary_f64x8[{k}]={:?}", f64_bits_slice(v));
    }
    println!("neg_i32x32={:?}", wide_neg_i32x32(bb(Simd::from_array(std::array::from_fn(|i| if i == 0 { i32::MIN } else { i as i32 - 16 })))).to_array());

    // 5. Wide simd_reduce_* across 32 B, 64 B, 128 B (int & float + masks).
    unsafe {
        // any / all for masks of width 32 B, 64 B, 128 B across lane widths i8/i16/i32/i64.
        for pos in [None, Some(0usize), Some(7), Some(15), Some(16), Some(31)] {
            let mut arr = [false; 32];
            if let Some(p) = pos { arr[p] = true; }
            let m32 = Mask::<i32, 32>::from_array(arr);
            let m8 = Mask::<i8, 32>::from_array(arr);
            let all_true_except = Mask::<i32, 32>::from_array(std::array::from_fn(|i| Some(i) != pos));
            let all_true_i8_except = Mask::<i8, 32>::from_array(std::array::from_fn(|i| Some(i) != pos));
            let all_true_i16_except = Mask::<i16, 32>::from_array(std::array::from_fn(|i| Some(i) != pos));
            println!(
                "mask32[{pos:?}]={:?}",
                [
                    simd_reduce_any(bb(m32.to_simd())),
                    simd_reduce_all(bb(m32.to_simd())),
                    simd_reduce_any(bb(m8.to_simd())),
                    simd_reduce_all(bb(m8.to_simd())),
                    simd_reduce_any(bb(all_true_except.to_simd())),
                    simd_reduce_all(bb(all_true_except.to_simd())),
                    simd_reduce_all(bb(all_true_i8_except.to_simd())),
                    simd_reduce_all(bb(all_true_i16_except.to_simd())),
                ]
            );
        }
        for pos in [None, Some(0usize), Some(3), Some(7), Some(15)] {
            let m64 = Mask::<i64, 16>::from_array(std::array::from_fn(|i| Some(i) == pos));
            let m64_inv = Mask::<i64, 16>::from_array(std::array::from_fn(|i| Some(i) != pos));
            println!(
                "mask64[{pos:?}]={:?}",
                [
                    simd_reduce_any(bb(m64.to_simd())),
                    simd_reduce_all(bb(m64.to_simd())),
                    simd_reduce_any(bb(m64_inv.to_simd())),
                    simd_reduce_all(bb(m64_inv.to_simd())),
                ]
            );
        }

        // Integer reductions (add/mul ordered+unordered, and/or/xor, min/max signed+unsigned).
        let vi8 = bb(a8);
        println!(
            "red_i8x32={:?}",
            (
                simd_reduce_add_ordered::<_, i8>(vi8, 5),
                simd_reduce_add_unordered::<_, i8>(vi8),
                simd_reduce_mul_ordered::<_, i8>(vi8, 3),
                simd_reduce_mul_unordered::<_, i8>(vi8),
                simd_reduce_and::<_, i8>(vi8),
                simd_reduce_or::<_, i8>(vi8),
                simd_reduce_xor::<_, i8>(vi8),
                simd_reduce_min::<_, i8>(vi8),
                simd_reduce_max::<_, i8>(vi8),
            )
        );
        let vu16 = bb(a16);
        println!(
            "red_u16x16={:?}",
            (
                simd_reduce_add_ordered::<_, u16>(vu16, 17),
                simd_reduce_mul_ordered::<_, u16>(vu16, 5),
                simd_reduce_and::<_, u16>(vu16),
                simd_reduce_or::<_, u16>(vu16),
                simd_reduce_xor::<_, u16>(vu16),
                simd_reduce_min::<_, u16>(vu16),
                simd_reduce_max::<_, u16>(vu16),
            )
        );
        let vi32 = bb(a32_32.cast::<i32>());
        let vu32 = bb(a32_32);
        println!(
            "red_i32x32={:?}",
            (
                simd_reduce_add_ordered::<_, i32>(vi32, -99),
                simd_reduce_add_unordered::<_, i32>(vi32),
                simd_reduce_mul_ordered::<_, i32>(vi32, 7),
                simd_reduce_mul_unordered::<_, i32>(vi32),
                simd_reduce_and::<_, i32>(vi32),
                simd_reduce_or::<_, i32>(vi32),
                simd_reduce_xor::<_, i32>(vi32),
                simd_reduce_min::<_, i32>(vi32),
                simd_reduce_max::<_, i32>(vi32),
                simd_reduce_min::<_, u32>(vu32),
                simd_reduce_max::<_, u32>(vu32),
            )
        );
        let vi64 = bb(a64_16.cast::<i64>());
        let vu64 = bb(a64_16);
        println!(
            "red_i64x16={:?}",
            (
                simd_reduce_add_ordered::<_, i64>(vi64, 12345),
                simd_reduce_mul_ordered::<_, i64>(vi64, 9),
                simd_reduce_mul_unordered::<_, i64>(vi64),
                simd_reduce_and::<_, i64>(vi64),
                simd_reduce_or::<_, i64>(vi64),
                simd_reduce_xor::<_, i64>(vi64),
                simd_reduce_min::<_, i64>(vi64),
                simd_reduce_max::<_, i64>(vi64),
                simd_reduce_min::<_, u64>(vu64),
                simd_reduce_max::<_, u64>(vu64),
            )
        );

        // Float reductions: strict left-to-right ordered + signed zero + NaN + unordered exact.
        let non_assoc_f32_8 = bb(Simd::<f32, 8>::from_array([1e8, 1.0, -1e8, 1.0, 1e8, 2.0, -1e8, 3.0]));
        let non_assoc_f32_32 = bb(Simd::<f32, 32>::from_array(std::array::from_fn(|i| match i % 4 {
            0 => 1e8,
            1 => (i as f32) + 1.0,
            2 => -1e8,
            _ => 0.5,
        })));
        let neg_zeros_32 = bb(Simd::<f32, 32>::splat(-0.0));
        let mut one_pos_zero = [-0.0f32; 32];
        one_pos_zero[19] = 0.0;
        let one_pos_zero = bb(Simd::<f32, 32>::from_array(one_pos_zero));
        let mul_f32_32 = bb(Simd::<f32, 32>::from_array(std::array::from_fn(|i| if i % 2 == 0 { 1.5 } else { 0.5 })));
        let exact_f32_32 = bb(Simd::<f32, 32>::from_array(std::array::from_fn(|i| (i as f32) * 0.25)));
        let exact_f64_16 = bb(Simd::<f64, 16>::from_array(std::array::from_fn(|i| (i as f64) * 0.125 - 0.5)));
        let mut nan_f32_32 = [1.0f32; 32];
        nan_f32_32[27] = f32::NAN;
        let nan_f32_32 = bb(Simd::<f32, 32>::from_array(nan_f32_32));

        println!(
            "red_f32_ord={:#x} {:#x} {:#x} {:#x} {:#x} {:#x}",
            simd_reduce_add_ordered::<_, f32>(non_assoc_f32_8, -0.0).to_bits(),
            simd_reduce_add_ordered::<_, f32>(non_assoc_f32_32, -0.0).to_bits(),
            simd_reduce_add_ordered::<_, f32>(neg_zeros_32, -0.0).to_bits(),
            simd_reduce_add_ordered::<_, f32>(one_pos_zero, -0.0).to_bits(),
            simd_reduce_mul_ordered::<_, f32>(mul_f32_32, 1.0).to_bits(),
            simd_reduce_mul_ordered::<_, f32>(mul_f32_32, -2.0).to_bits(),
        );
        println!(
            "red_f_unord={:#x} {:#x} {:#x} {:#x} nan={}",
            simd_reduce_add_unordered::<_, f32>(exact_f32_32).to_bits(),
            simd_reduce_mul_unordered::<_, f32>(mul_f32_32).to_bits(),
            simd_reduce_add_unordered::<_, f64>(exact_f64_16).to_bits(),
            simd_reduce_add_ordered::<_, f64>(exact_f64_16, -0.0).to_bits(),
            simd_reduce_add_unordered::<_, f32>(nan_f32_32).is_nan()
                && simd_reduce_mul_unordered::<_, f32>(nan_f32_32).is_nan()
                && simd_reduce_add_ordered::<_, f32>(nan_f32_32, 0.0).is_nan()
                && simd_reduce_mul_ordered::<_, f32>(nan_f32_32, 1.0).is_nan(),
        );
    }

    // 6. Wide 128 B bitmask, cast, extract, insert.
    let bm = Mask::<i32, 32>::from_array(std::array::from_fn(|i| i % 3 == 0 || i == 31));
    let mut ins = bb(a32_32);
    ins[19] = 0xdead_beef;
    println!("bitmask32={:#x} extr={:#x} cast={:?}", bb(bm).to_bitmask(), bb(ins)[19], bb(a32_32).cast::<f32>()[13].to_bits());
}
"#).unwrap();

    let run_build = |tag: &str, forge: bool, extra_args: &[&str], envs: &[(&str, &str)]| -> String {
        let exe = dir.join(format!("probe-{tag}{}", std::env::consts::EXE_SUFFIX));
        let mut cmd = rustc();
        if forge {
            cmd.arg(format!("-Zcodegen-backend={}", plugin.display()))
                .env("FORGE_NO_LLVM_FALLBACK", "1");
        }
        for &(k, v) in envs {
            cmd.env(k, v);
        }
        cmd.args(["--edition=2024"]).args(extra_args).arg("-o").arg(&exe).arg(&src);
        let out = cmd.output().unwrap();
        assert!(out.status.success(), "{tag} compile failed:\n{}", String::from_utf8_lossy(&out.stderr));
        let run = Command::new(&exe).output().unwrap();
        assert!(
            run.status.success(),
            "{tag} run failed:\nstdout: {}\nstderr: {}",
            String::from_utf8_lossy(&run.stdout),
            String::from_utf8_lossy(&run.stderr)
        );
        String::from_utf8(run.stdout).unwrap()
    };

    struct Config<'a> {
        tag: &'a str,
        args: &'a [&'a str],
        envs: &'a [(&'a str, &'a str)],
    }

    let llvm = run_build("llvm", false, &["-Copt-level=2"], &[]);
    #[cfg_attr(not(target_arch = "x86_64"), allow(unused_mut))]
    let mut configs = vec![
        Config { tag: "forge-o0", args: &["-Copt-level=0"], envs: &[] },
        Config { tag: "forge-o2", args: &["-Copt-level=2"], envs: &[] },
        Config { tag: "forge-no-v256", args: &["-Copt-level=2"], envs: &[("FORGE_NO_V256", "1")] },
        Config { tag: "forge-no-wide", args: &["-Copt-level=2"], envs: &[("FORGE_NO_WIDE_SIMD", "1")] },
    ];
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx") {
            configs.push(Config { tag: "forge-avx", args: &["-Copt-level=2", "-Ctarget-feature=+avx"], envs: &[] });
        }
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma") {
            configs.push(Config {
                tag: "forge-avx2-fma",
                args: &["-Copt-level=2", "-Ctarget-feature=+avx2,+fma"],
                envs: &[],
            });
            configs.push(Config {
                tag: "forge-avx2-no-v256",
                args: &["-Copt-level=2", "-Ctarget-feature=+avx2,+fma"],
                envs: &[("FORGE_NO_V256", "1")],
            });
            configs.push(Config {
                tag: "forge-avx2-no-wide",
                args: &["-Copt-level=2", "-Ctarget-feature=+avx2,+fma"],
                envs: &[("FORGE_NO_WIDE_SIMD", "1")],
            });
        }
    }
    for cfg in &configs {
        let got = run_build(cfg.tag, true, cfg.args, cfg.envs);
        assert_eq!(got, llvm, "output mismatch for {}", cfg.tag);
    }
    let _ = std::fs::remove_dir_all(&dir);
}

/// Verifies that wide `std::simd` kernels (including 128 B `Simd<f32, 32>` /
/// `Simd<u32, 32>` Mandelbrot, wide integer `simd_mul`, `simd_relaxed_fma`,
/// unary float ops, and wide reductions) emit vector IR at the target's widest
/// chunk width (128-bit under SSE2, 256-bit under AVX2, 512-bit under AVX-512),
/// with zero scalar SIMD emulation logs and zero libm `fmaf`/`fma` calls.
#[cfg(target_arch = "x86_64")]
#[test]
fn wide_std_simd_emits_chunked_vector_ir_without_libm_or_scalar_fallbacks() {
    let Some(plugin) = plugin() else { return };
    let dir = scratch("wide-std-simd-ir");
    let src = dir.join("probe.rs");
    std::fs::write(&src, r#"
#![feature(portable_simd, core_intrinsics)]
#![allow(internal_features)]
use std::intrinsics::simd::{
    simd_reduce_add_ordered, simd_reduce_add_unordered, simd_reduce_all, simd_reduce_and,
    simd_reduce_any, simd_reduce_max, simd_reduce_mul_unordered, simd_reduce_or,
    simd_relaxed_fma, simd_round_ties_even,
};
use std::simd::cmp::SimdPartialOrd;
use std::simd::num::SimdFloat;
use std::simd::{Mask, Select, Simd, StdFloat};

#[unsafe(no_mangle)]
pub fn probe_mandelbrot_32(cx: &Simd<f32, 32>, cy: &Simd<f32, 32>, max_iter: u32, out: &mut Simd<u32, 32>) {
    let mut zx = *cx;
    let mut zy = *cy;
    let mut counts = Simd::<u32, 32>::splat(0);
    let four = Simd::<f32, 32>::splat(4.0);
    let two = Simd::<f32, 32>::splat(2.0);
    let one = Simd::<u32, 32>::splat(1);
    for _ in 0..max_iter {
        let x2 = zx * zx;
        let y2 = zy * zy;
        let inside = (x2 + y2).simd_le(four);
        if !inside.any() {
            break;
        }
        counts = inside.select(counts + one, counts);
        let xy = zx * zy;
        zy = unsafe { simd_relaxed_fma(xy, two, *cy) };
        zx = x2 - y2 + *cx;
    }
    *out = counts;
}

#[unsafe(no_mangle)]
pub fn probe_mul_i32x16(a: &Simd<i32, 16>, b: &Simd<i32, 16>, out: &mut Simd<i32, 16>) {
    *out = *a * *b;
}

#[unsafe(no_mangle)]
pub fn probe_mul_u16x64(a: &Simd<u16, 64>, b: &Simd<u16, 64>, out: &mut Simd<u16, 64>) {
    *out = *a * *b;
}

#[unsafe(no_mangle)]
pub fn probe_relaxed_fma_f32x32(a: &Simd<f32, 32>, b: &Simd<f32, 32>, c: &Simd<f32, 32>, out: &mut Simd<f32, 32>) {
    *out = unsafe { simd_relaxed_fma(*a, *b, *c) };
}

#[unsafe(no_mangle)]
pub fn probe_fma_f32x32(a: &Simd<f32, 32>, b: &Simd<f32, 32>, c: &Simd<f32, 32>, out: &mut Simd<f32, 32>) {
    *out = a.mul_add(*b, *c);
}

#[unsafe(no_mangle)]
pub fn probe_unary_f32x32(a: &Simd<f32, 32>, out: &mut Simd<f32, 32>) {
    let x = a.abs().sqrt().floor().ceil().trunc();
    *out = unsafe { simd_round_ties_even(-x) };
}

#[unsafe(no_mangle)]
pub fn probe_reduces_32(a: &Simd<f32, 32>, b: &Simd<i32, 32>, m: &Mask<i32, 32>) -> (f32, f32, i32, bool, bool) {
    unsafe {
        let f_unord: f32 = simd_reduce_add_unordered(*a);
        let f_ord: f32 = simd_reduce_add_ordered(*a, -0.0);
        let i_comb: i32 = simd_reduce_and::<_, i32>(*b)
            ^ simd_reduce_or::<_, i32>(*b)
            ^ simd_reduce_max::<_, i32>(*b)
            ^ simd_reduce_mul_unordered::<_, i32>(*b);
        let any = simd_reduce_any(m.to_simd());
        let all = simd_reduce_all(m.to_simd());
        (f_unord, f_ord, i_comb, any, all)
    }
}
"#).unwrap();

    let compile_ir = |tag: &str, features: &str, envs: &[(&str, &str)]| -> String {
        let mut cmd = rustc();
        cmd.arg(format!("-Zcodegen-backend={}", plugin.display()))
            .env("FORGE_NO_LLVM_FALLBACK", "1")
            .env("FORGE_DUMP_IR", "1")
            .env("FORGE_DUMP_FILTER", "probe_")
            .env("FORGE_SIMD_LOG", "1")
            .args([
                "--edition=2024",
                "--crate-type=lib",
                "-Copt-level=3",
                "-Cpanic=abort",
                "--emit=obj",
                "-o",
            ])
            .arg(dir.join(format!("{tag}.o")))
            .arg(&src);
        if !features.is_empty() {
            cmd.arg(format!("-Ctarget-feature={features}"));
        }
        for &(k, v) in envs {
            cmd.env(k, v);
        }
        let out = cmd.output().unwrap();
        assert!(out.status.success(), "{tag} failed:\n{}", String::from_utf8_lossy(&out.stderr));
        String::from_utf8(out.stderr).unwrap()
    };

    fn func_ir<'a>(ir: &'a str, name: &str) -> &'a str {
        ir.split(&format!("func @{name}("))
            .nth(1)
            .unwrap_or_else(|| panic!("missing {name} in IR:\n{ir}"))
            .split("\n}")
            .next()
            .unwrap()
    }

    // 1. SSE2 baseline: 128-bit vector ops, zero emulated SIMD intrinsics except strict `simd_fma`, zero libm fmaf in relaxed FMA/Mandelbrot.
    let sse2 = compile_ir("sse2", "", &[]);
    for line in sse2.lines().filter(|l| l.contains("forge: emulated SIMD intrinsic")) {
        assert!(line.contains("simd_fma("), "unexpected emulated SIMD on SSE2: {line}");
    }
    let m_sse2 = func_ir(&sse2, "probe_mandelbrot_32");
    assert!(m_sse2.contains("vfmul.f32x4") && m_sse2.contains("vfcmp.f32x4"), "{m_sse2}");
    assert!(!m_sse2.contains("@fmaf") && !m_sse2.contains("memop copy"), "{m_sse2}");
    assert!(func_ir(&sse2, "probe_mul_i32x16").contains("vimul.i32x4"));
    let rfma_sse2 = func_ir(&sse2, "probe_relaxed_fma_f32x32");
    assert!(rfma_sse2.contains("vfmul.f32x4") && rfma_sse2.contains("vfadd.f32x4") && !rfma_sse2.contains("@fmaf"), "{rfma_sse2}");
    let un_sse2 = func_ir(&sse2, "probe_unary_f32x32");
    assert!(un_sse2.contains("vsqrt.f32x4") && un_sse2.contains("vfloor.f32x4") && un_sse2.contains("vnearest.f32x4"), "{un_sse2}");

    // 2. AVX2 + FMA: 256-bit chunking for 64 B and 128 B vectors, native 256-bit FMA, zero libm fmaf.
    let avx2 = compile_ir("avx2", "+avx2,+fma", &[]);
    assert!(!avx2.contains("forge: emulated SIMD intrinsic"), "AVX2 had emulated SIMD:\n{avx2}");
    let m_avx2 = func_ir(&avx2, "probe_mandelbrot_32");
    assert!(
        m_avx2.contains("vfmul.f32x8")
            && m_avx2.contains("vfcmp.f32x8")
            && m_avx2.contains("viadd.i32x8")
            && m_avx2.contains("__forge_x86_vfmadd_ps_256"),
        "{m_avx2}"
    );
    assert!(!m_avx2.contains("@fmaf") && !m_avx2.contains("memop copy"), "{m_avx2}");
    assert!(func_ir(&avx2, "probe_mul_i32x16").contains("vimul.i32x8"));
    let rfma_avx2 = func_ir(&avx2, "probe_relaxed_fma_f32x32");
    assert_eq!(rfma_avx2.matches("__forge_x86_vfmadd_ps_256").count(), 4, "{rfma_avx2}");
    assert_eq!(func_ir(&avx2, "probe_fma_f32x32").matches("__forge_x86_vfmadd_ps_256").count(), 4);
    let un_avx2 = func_ir(&avx2, "probe_unary_f32x32");
    assert!(un_avx2.contains("vsqrt.f32x8") && un_avx2.contains("vfloor.f32x8") && un_avx2.contains("vnearest.f32x8"), "{un_avx2}");

    // 3. AVX-512 (F + BW): 512-bit chunking for 128 B vectors, including word mul with BW.
    let avx512 = compile_ir("avx512", "+avx512f,+avx512bw", &[]);
    assert!(!avx512.contains("forge: emulated SIMD intrinsic"), "AVX-512 had emulated SIMD:\n{avx512}");
    let m_512 = func_ir(&avx512, "probe_mandelbrot_32");
    assert!(
        m_512.contains("vfmul.f32x16")
            && m_512.contains("vfcmp.f32x16")
            && m_512.contains("viadd.i32x16")
            && m_512.contains("__forge_x86_vfmaddps_512"),
        "{m_512}"
    );
    assert!(!m_512.contains("@fmaf") && !m_512.contains("memop copy"), "{m_512}");
    assert!(func_ir(&avx512, "probe_mul_u16x64").contains("vimul.i16x32"));
    assert_eq!(func_ir(&avx512, "probe_relaxed_fma_f32x32").matches("__forge_x86_vfmaddps_512").count(), 2);
    assert_eq!(func_ir(&avx512, "probe_fma_f32x32").matches("__forge_x86_vfmaddps_512").count(), 2);

    // Without AVX512BW, word ops drop cleanly to 256-bit chunks while 32-bit float stays 512-bit.
    let avx512f_only = compile_ir("avx512f", "+avx512f,-avx512bw", &[]);
    assert!(func_ir(&avx512f_only, "probe_mul_u16x64").contains("vimul.i16x16"));
    assert!(func_ir(&avx512f_only, "probe_mandelbrot_32").contains("vfmul.f32x16"));

    // 4. FORGE_NO_V256=1 on AVX2+FMA: no v256 ops, still vectorized with v128 FMA (no libm fmaf).
    let no_v256 = compile_ir("no_v256", "+avx2,+fma", &[("FORGE_NO_V256", "1")]);
    let m_no256 = func_ir(&no_v256, "probe_mandelbrot_32");
    assert!(
        !m_no256.contains(".v256")
            && !m_no256.contains("f32x8")
            && !m_no256.contains("i32x8")
            && !m_no256.contains("_256")
            && m_no256.contains("__forge_x86_vfmadd_ps_128")
            && !m_no256.contains("@fmaf"),
        "{m_no256}"
    );

    // 5. FORGE_NO_V512=1 on AVX-512: no v512 ops, cleanly falls back to v256 chunks.
    let no_v512 = compile_ir("no_v512", "+avx512f,+avx512bw", &[("FORGE_NO_V512", "1")]);
    let m_no512 = func_ir(&no_v512, "probe_mandelbrot_32");
    assert!(
        !m_no512.contains(".v512")
            && !m_no512.contains("f32x16")
            && !m_no512.contains("i32x16")
            && !m_no512.contains("_512")
            && m_no512.contains("vfmul.f32x8"),
        "{m_no512}"
    );

    // 6. Post-opt IR on AVX2+FMA: SROA promotes every 128 B local in `probe_mandelbrot_32`
    //    into live `v256` registers (zero surviving stack slots, zero memop copies).
    let opt_out = rustc()
        .arg(format!("-Zcodegen-backend={}", plugin.display()))
        .env("FORGE_NO_LLVM_FALLBACK", "1")
        .env("FORGE_PRINT_AFTER", "layout")
        .env("FORGE_PRINT_FUNC", "probe_mandelbrot_32")
        .args([
            "--edition=2024",
            "--crate-type=lib",
            "-Copt-level=3",
            "-Cpanic=abort",
            "-Ctarget-feature=+avx2,+fma",
            "--emit=obj",
            "-o",
        ])
        .arg(dir.join("mandelbrot_opt.o"))
        .arg(&src)
        .output()
        .unwrap();
    assert!(opt_out.status.success(), "{}", String::from_utf8_lossy(&opt_out.stderr));
    let opt_ir = String::from_utf8(opt_out.stderr).unwrap();
    let m_opt = func_ir(&opt_ir, "probe_mandelbrot_32");
    assert!(
        !m_opt.contains("slot ")
            && !m_opt.contains("memop ")
            && !m_opt.contains("@fmaf")
            && m_opt.contains("vfmul.f32x8")
            && m_opt.contains("__forge_x86_vfmadd_ps_256"),
        "{m_opt}"
    );

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn compiler_fence_lowers_to_singlethread_fence_without_hardware_barrier() {
    let Some(plugin) = plugin() else { return };
    let dir = scratch("compiler-fence");
    let src = dir.join("probe.rs");
    std::fs::write(&src, r#"
use core::sync::atomic::{compiler_fence, fence, Ordering};

#[unsafe(no_mangle)]
pub extern "C" fn cf_seqcst(p: *mut u64) -> u64 {
    unsafe {
        let a = p.read();
        compiler_fence(Ordering::SeqCst);
        let b = p.read();
        a.wrapping_add(b)
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn cf_acquire() -> u64 {
    compiler_fence(Ordering::Acquire);
    1
}

#[unsafe(no_mangle)]
pub extern "C" fn cf_release() -> u64 {
    compiler_fence(Ordering::Release);
    2
}

#[unsafe(no_mangle)]
pub extern "C" fn cf_acqrel() -> u64 {
    compiler_fence(Ordering::AcqRel);
    3
}

#[unsafe(no_mangle)]
pub extern "C" fn cf_hw_seqcst() -> u64 {
    fence(Ordering::SeqCst);
    4
}
"#).unwrap();
    let obj = dir.join("probe.o");
    let out = rustc().env("FORGE_NO_LLVM_FALLBACK", "1")
        .env("FORGE_PRINT_AFTER", "layout")
        .env("FORGE_PRINT_FUNC", "cf_")
        .arg(format!("-Zcodegen-backend={}", plugin.display()))
        .args(["--edition=2024", "--crate-type=lib", "-Copt-level=3", "-Cpanic=abort", "--emit=obj", "-o"])
        .arg(&obj).arg(&src).output().unwrap();
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
    let ir = String::from_utf8_lossy(&out.stderr);
    let body_of = |name: &str| {
        ir.split(&format!("func @{name}("))
            .nth(1)
            .unwrap_or_else(|| panic!("missing {name} in IR:\n{ir}"))
            .split("\n}")
            .next()
            .unwrap()
    };
    let cf_ir = body_of("cf_seqcst");
    assert!(cf_ir.contains("fence singlethread seqcst"), "expected singlethread seqcst in IR:\n{cf_ir}");
    assert_eq!(cf_ir.matches("load.i64").count(), 2, "compiler_fence must prevent CSE of loads:\n{cf_ir}");
    for (name, order) in [
        ("cf_acquire", "acquire"),
        ("cf_release", "release"),
        ("cf_acqrel", "acqrel"),
    ] {
        let b = body_of(name);
        assert!(b.contains(&format!("fence singlethread {order}")), "{name}: expected singlethread {order} in IR:\n{b}");
    }
    let hw_ir = body_of("cf_hw_seqcst");
    assert!(hw_ir.contains("fence seqcst") && !hw_ir.contains("fence singlethread"), "expected hardware fence in IR:\n{hw_ir}");

    if let Some(objdump) = find_llvm_objdump() {
        let dis = Command::new(&objdump).args(["-d"]).arg(&obj).output().unwrap();
        assert!(dis.status.success(), "{}", String::from_utf8_lossy(&dis.stderr));
        let asm = String::from_utf8_lossy(&dis.stdout).to_ascii_lowercase();
        let mut funcs: std::collections::HashMap<String, String> = std::collections::HashMap::new();
        let mut cur: Option<String> = None;
        for line in asm.lines() {
            if let Some(name) = line.trim_end().strip_suffix(">:").and_then(|l| l.split_once('<')).map(|(_, n)| n) {
                cur = Some(name.trim_start_matches('_').to_owned());
            } else if let Some(ref name) = cur {
                let entry = funcs.entry(name.clone()).or_default();
                entry.push_str(line);
                entry.push('\n');
            }
        }
        for name in ["cf_seqcst", "cf_acquire", "cf_release", "cf_acqrel"] {
            let body = funcs.get(name).unwrap_or_else(|| panic!("missing {name} in disasm:\n{asm}"));
            assert!(
                !body.contains("mfence") && !body.contains("lock") && !body.contains("dmb"),
                "{name} must not emit a hardware fence:\n{body}"
            );
        }
        let hw_body = funcs.get("cf_hw_seqcst").unwrap_or_else(|| panic!("missing cf_hw_seqcst in disasm:\n{asm}"));
        assert!(
            hw_body.contains("lock") || hw_body.contains("mfence") || hw_body.contains("dmb"),
            "cf_hw_seqcst must emit a hardware fence:\n{hw_body}"
        );
    }
    let _ = std::fs::remove_dir_all(&dir);
}

/// All 14 SSE4.2 packed string-compare intrinsics lower directly to
/// `__forge_x86_pcmp*` pseudo-ops (not the 16-iteration emulation loop), emit
/// single hardware instructions (`pcmp{e,i}str{m,i}` / `vpcmp*` under AVX
/// without `vzeroupper`), and produce exact hardware results.
#[test]
fn sse42_pcmpstr_intrinsics_lower_natively_and_emit_hardware_instructions() {
    if !cfg!(target_arch = "x86_64") {
        return;
    }
    let Some(plugin) = plugin() else { return };
    let dir = scratch("sse42-pcmpstr");
    let lib_src = dir.join("probe_lib.rs");
    std::fs::write(&lib_src, r#"
use core::arch::x86_64::*;

#[unsafe(no_mangle)]
#[target_feature(enable = "sse4.2")]
pub unsafe fn pcmp_sse42_all(a: __m128i, la: i32, b: __m128i, lb: i32, out_m: *mut __m128i) -> i32 {
    const IMM: i32 = _SIDD_UBYTE_OPS | _SIDD_CMP_EQUAL_ORDERED | _SIDD_UNIT_MASK;
    unsafe {
        out_m.write(_mm_cmpistrm::<IMM>(a, b));
        out_m.add(1).write(_mm_cmpestrm::<IMM>(a, la, b, lb));
    }
    _mm_cmpistri::<IMM>(a, b)
        + _mm_cmpistrz::<IMM>(a, b)
        + _mm_cmpistrc::<IMM>(a, b)
        + _mm_cmpistrs::<IMM>(a, b)
        + _mm_cmpistro::<IMM>(a, b)
        + _mm_cmpistra::<IMM>(a, b)
        + _mm_cmpestri::<IMM>(a, la, b, lb)
        + _mm_cmpestrz::<IMM>(a, la, b, lb)
        + _mm_cmpestrc::<IMM>(a, la, b, lb)
        + _mm_cmpestrs::<IMM>(a, la, b, lb)
        + _mm_cmpestro::<IMM>(a, la, b, lb)
        + _mm_cmpestra::<IMM>(a, la, b, lb)
}

#[unsafe(no_mangle)]
#[target_feature(enable = "sse4.2,avx")]
pub unsafe fn pcmp_avx_all(a: __m128i, la: i32, b: __m128i, lb: i32, out_m: *mut __m128i) -> i32 {
    const IMM: i32 = _SIDD_UBYTE_OPS | _SIDD_CMP_RANGES;
    unsafe {
        out_m.write(_mm_cmpistrm::<IMM>(a, b));
        out_m.add(1).write(_mm_cmpestrm::<IMM>(a, la, b, lb));
    }
    _mm_cmpistri::<IMM>(a, b) + _mm_cmpestri::<IMM>(a, la, b, lb)
}
"#).unwrap();
    let obj = dir.join("probe_lib.o");
    let out = rustc()
        .env("FORGE_NO_LLVM_FALLBACK", "1")
        .env("FORGE_PRINT_AFTER", "layout")
        .env("FORGE_PRINT_FUNC", "pcmp_")
        .arg(format!("-Zcodegen-backend={}", plugin.display()))
        .args(["--edition=2024", "--crate-type=lib", "-Copt-level=2", "--emit=obj", "-o"])
        .arg(&obj)
        .arg(&lib_src)
        .output()
        .unwrap();
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
    let ir = String::from_utf8_lossy(&out.stderr);
    let sse_ir = ir.split("func @pcmp_sse42_all(").nth(1).unwrap().split("\n}").next().unwrap();
    for sym in [
        "@__forge_x86_pcmpistrm_76(",
        "@__forge_x86_pcmpistri_76(",
        "@__forge_x86_pcmpistrz_76(",
        "@__forge_x86_pcmpistrc_76(",
        "@__forge_x86_pcmpistrs_76(",
        "@__forge_x86_pcmpistro_76(",
        "@__forge_x86_pcmpistra_76(",
        "@__forge_x86_pcmpestrm_76(",
        "@__forge_x86_pcmpestri_76(",
        "@__forge_x86_pcmpestrz_76(",
        "@__forge_x86_pcmpestrc_76(",
        "@__forge_x86_pcmpestrs_76(",
        "@__forge_x86_pcmpestro_76(",
        "@__forge_x86_pcmpestra_76(",
    ] {
        assert!(sse_ir.contains(sym), "missing {sym} in:\n{sse_ir}");
    }
    assert!(!sse_ir.contains("vbitmask") && !sse_ir.contains("extractlane"), "unexpected emulation loop:\n{sse_ir}");

    if let Ok(dis) = Command::new("objdump").args(["-d", "-M", "intel"]).arg(&obj).output()
        && dis.status.success()
    {
        let text = String::from_utf8_lossy(&dis.stdout);
        let sse_asm = text.split("<pcmp_sse42_all>:").nth(1).unwrap().split("\n\n").next().unwrap();
        for mn in ["pcmpistrm", "pcmpestrm", "pcmpistri", "pcmpestri"] {
            assert!(sse_asm.contains(mn), "missing {mn} in:\n{sse_asm}");
        }
        let avx_asm = text.split("<pcmp_avx_all>:").nth(1).unwrap().split("\n\n").next().unwrap();
        for mn in ["vpcmpistrm", "vpcmpestrm", "vpcmpistri", "vpcmpestri"] {
            assert!(avx_asm.contains(mn), "missing {mn} in:\n{avx_asm}");
        }
        assert!(!avx_asm.contains("vzeroupper"), "unexpected vzeroupper in VEX.128 pcmpstr:\n{avx_asm}");
    }

    // Also compile and run the full SDM differential suite `tests/rust/sse42_strings_x86.rs`
    // at O0 and O2 with FORGE_NO_LLVM_FALLBACK=1.
    let strings_src = workspace_root().join("tests/rust/sse42_strings_x86.rs");
    for level in ["0", "2"] {
        let exe = dir.join(if cfg!(windows) { format!("strings_O{level}.exe") } else { format!("strings_O{level}") });
        let out = rustc()
            .env("FORGE_NO_LLVM_FALLBACK", "1")
            .arg(format!("-Zcodegen-backend={}", plugin.display()))
            .args(["--edition=2021", &format!("-Copt-level={level}"), "-o"])
            .arg(&exe)
            .arg(&strings_src)
            .output()
            .unwrap();
        assert!(out.status.success(), "O{level}: {}", String::from_utf8_lossy(&out.stderr));
        let run = Command::new(&exe).arg("native").output().unwrap();
        assert!(
            run.status.success(),
            "O{level} run failed:\nstdout: {}\nstderr: {}",
            String::from_utf8_lossy(&run.stdout),
            String::from_utf8_lossy(&run.stderr)
        );
        let stdout = String::from_utf8_lossy(&run.stdout);
        assert!(stdout.starts_with("sse42 strings: ") && !stdout.contains("0000000000000000"), "O{level}: {stdout}");
    }
    let _ = std::fs::remove_dir_all(&dir);
}

/// Loops using scalar `f32::mul_add` / `f64::mul_add` lower to first-class IR
/// `fma` and auto-vectorize to `vfma` (`vfmadd*` on x86-64 `+fma,+avx2`,
/// NEON `fmla` on AArch64) with exact single-rounded IEEE-754 results.
#[test]
fn scalar_mul_add_loops_auto_vectorize_to_vfma() {
    let Some(plugin) = plugin() else { return };
    let dir = scratch("vectorize-scalar-fma");
    let src = dir.join("probe.rs");
    std::fs::write(
        &src,
        r#"
use std::hint::black_box as bb;

#[unsafe(no_mangle)]
#[inline(never)]
pub fn fma3_f32(a: &[f32], b: &[f32], c: &[f32], out: &mut [f32]) {
    let n = a.len().min(b.len()).min(c.len()).min(out.len());
    for i in 0..n {
        out[i] = a[i].mul_add(b[i], c[i]);
    }
}

#[unsafe(no_mangle)]
#[inline(never)]
pub fn fma3_f64(a: &[f64], b: &[f64], c: &[f64], out: &mut [f64]) {
    let n = a.len().min(b.len()).min(c.len()).min(out.len());
    for i in 0..n {
        out[i] = a[i].mul_add(b[i], c[i]);
    }
}

#[unsafe(no_mangle)]
#[inline(never)]
pub fn axpy_f32(alpha: f32, x: &[f32], y: &mut [f32]) {
    let n = x.len().min(y.len());
    for i in 0..n {
        y[i] = alpha.mul_add(x[i], y[i]);
    }
}

fn main() {
    let eps32 = f32::from_bits(0x3580_0000); // 2^-20
    let a32 = vec![1.0f32 + eps32; 41];
    let b32 = vec![1.0f32 - eps32; 41];
    let c32 = vec![-1.0f32; 41];
    let mut o32 = vec![0.0f32; 41];
    fma3_f32(bb(&a32), bb(&b32), bb(&c32), bb(&mut o32));
    let want32 = -f32::from_bits(0x2b80_0000); // -2^-40
    assert!(o32.iter().all(|&v| v.to_bits() == want32.to_bits()));

    let mut y32 = vec![-1.0f32; 41];
    axpy_f32(bb(1.0f32 + eps32), bb(&b32), bb(&mut y32));
    assert!(y32.iter().all(|&v| v.to_bits() == want32.to_bits()));

    let eps64 = 2.0f64.powi(-30);
    let a64 = vec![1.0f64 + eps64; 41];
    let b64 = vec![1.0f64 - eps64; 41];
    let c64 = vec![-1.0f64; 41];
    let mut o64 = vec![0.0f64; 41];
    fma3_f64(bb(&a64), bb(&b64), bb(&c64), bb(&mut o64));
    let want64 = -2.0f64.powi(-60);
    assert!(o64.iter().all(|&v| v.to_bits() == want64.to_bits()));
    println!("ok");
}
"#,
    )
    .unwrap();

    let extra: &[&str] = if cfg!(target_arch = "x86_64") { &["-Ctarget-feature=+fma,+avx2"] } else { &[] };

    // 1. Check post-opt Forge IR emits `vfma` for all three kernels.
    for (func, want) in [
        ("fma3_f32", if cfg!(target_arch = "x86_64") { "vfma.f32x8" } else { "vfma.f32x4" }),
        ("fma3_f64", if cfg!(target_arch = "x86_64") { "vfma.f64x4" } else { "vfma.f64x2" }),
        ("axpy_f32", if cfg!(target_arch = "x86_64") { "vfma.f32x8" } else { "vfma.f32x4" }),
    ] {
        let out = rustc()
            .env("FORGE_NO_LLVM_FALLBACK", "1")
            .env("FORGE_PRINT_AFTER", "layout")
            .env("FORGE_PRINT_FUNC", func)
            .arg(format!("-Zcodegen-backend={}", plugin.display()))
            .args(["--edition=2024", "-Copt-level=3", "--emit=obj", "-o"])
            .arg(dir.join(format!("{func}.o")))
            .args(extra)
            .arg(&src)
            .output()
            .unwrap();
        assert!(out.status.success(), "{func}: {}", String::from_utf8_lossy(&out.stderr));
        let ir = String::from_utf8_lossy(&out.stderr);
        assert!(ir.contains(want), "{func}: expected `{want}` in IR:\n{ir}");
    }

    // 2. Link & run on hardware when the host supports the target features.
    #[cfg(target_arch = "x86_64")]
    let can_run = std::arch::is_x86_feature_detected!("fma") && std::arch::is_x86_feature_detected!("avx2");
    #[cfg(not(target_arch = "x86_64"))]
    let can_run = true;
    if can_run {
        let exe = dir.join(if cfg!(windows) { "probe.exe" } else { "probe" });
        let out = rustc()
            .env("FORGE_NO_LLVM_FALLBACK", "1")
            .arg(format!("-Zcodegen-backend={}", plugin.display()))
            .args(["--edition=2024", "-Copt-level=3", "-o"])
            .arg(&exe)
            .args(extra)
            .arg(&src)
            .output()
            .unwrap();
        assert!(out.status.success(), "link: {}", String::from_utf8_lossy(&out.stderr));
        let run = Command::new(&exe).output().unwrap();
        assert!(run.status.success(), "run: {}", String::from_utf8_lossy(&run.stderr));
        assert_eq!(String::from_utf8_lossy(&run.stdout).trim(), "ok");
    }
    let _ = std::fs::remove_dir_all(&dir);
}

/// Stable `f32::algebraic_add` / `f32::algebraic_mul` (and `f64`) preserve
/// reassociation/contraction semantics through Forge IR, vectorize with 4x
/// multi-accumulator SIMD and FMA (`vfmadd231ps`/`vfmadd231pd` on x86-64
/// `+avx2,+fma`), while strict IEEE `+` / `*` stay ordered.
#[test]
fn algebraic_fp_dot_product_vectorizes_with_multi_accumulators_and_fma() {
    let Some(plugin) = plugin() else { return };
    let dir = scratch("algebraic-fp-dot");
    let src = dir.join("probe.rs");
    std::fs::write(
        &src,
        r#"
#[unsafe(no_mangle)]
#[inline(never)]
pub fn dot_f32_alg(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).fold(0.0f32, |acc, (&x, &y)| acc.algebraic_add(x.algebraic_mul(y)))
}

#[unsafe(no_mangle)]
#[inline(never)]
pub fn dot_f64_alg(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).fold(0.0f64, |acc, (&x, &y)| acc.algebraic_add(x.algebraic_mul(y)))
}

#[unsafe(no_mangle)]
#[inline(never)]
pub fn sum_f32_alg(s: &[f32]) -> f32 {
    s.iter().fold(0.0f32, |acc, &x| acc.algebraic_add(x))
}

#[unsafe(no_mangle)]
#[inline(never)]
pub fn dot_f32_strict(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).fold(0.0f32, |acc, (&x, &y)| acc + x * y)
}

fn main() {
    let a32: Vec<f32> = (0..100).map(|i| ((i % 9) as f32) - 4.0).collect();
    let b32: Vec<f32> = (0..100).map(|i| ((i % 7) as f32) - 3.0).collect();
    let a64: Vec<f64> = (0..100).map(|i| ((i % 9) as f64) - 4.0).collect();
    let b64: Vec<f64> = (0..100).map(|i| ((i % 7) as f64) - 3.0).collect();
    for n in [0usize, 1, 7, 8, 15, 16, 31, 32, 33, 100] {
        let expect_dot32: f32 = a32[..n].iter().zip(&b32[..n]).map(|(&x, &y)| x * y).sum();
        let expect_dot64: f64 = a64[..n].iter().zip(&b64[..n]).map(|(&x, &y)| x * y).sum();
        let expect_sum32: f32 = a32[..n].iter().copied().sum();
        assert_eq!(dot_f32_alg(&a32[..n], &b32[..n]), expect_dot32, "dot_f32_alg n={n}");
        assert_eq!(dot_f64_alg(&a64[..n], &b64[..n]), expect_dot64, "dot_f64_alg n={n}");
        assert_eq!(sum_f32_alg(&a32[..n]), expect_sum32, "sum_f32_alg n={n}");
        assert_eq!(dot_f32_strict(&a32[..n], &b32[..n]), expect_dot32, "dot_f32_strict n={n}");
    }
    println!("ok");
}
"#,
    )
    .unwrap();

    let obj = dir.join("probe.o");
    let mut cmd = rustc();
    cmd.env("FORGE_NO_LLVM_FALLBACK", "1")
        .env("FORGE_PRINT_AFTER", "layout")
        .env("FORGE_PRINT_FUNC", "dot_f32_")
        .arg(format!("-Zcodegen-backend={}", plugin.display()))
        .args([
            "--edition=2024",
            "--crate-type=lib",
            "-Copt-level=3",
            "-Cpanic=abort",
            "--emit=obj",
            "-o",
        ])
        .arg(&obj);
    #[cfg(target_arch = "x86_64")]
    cmd.arg("-Ctarget-feature=+avx2,+fma");
    let out = cmd.arg(&src).output().unwrap();
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let ir = String::from_utf8_lossy(&out.stderr);
    let alg_ir = ir
        .split("func @dot_f32_alg(")
        .nth(1)
        .unwrap()
        .split("\n}")
        .next()
        .unwrap();
    let strict_ir = ir
        .split("func @dot_f32_strict(")
        .nth(1)
        .unwrap()
        .split("\n}")
        .next()
        .unwrap();

    #[cfg(target_arch = "x86_64")]
    {
        assert!(
            alg_ir.contains("vfmul_fast.f32x8"),
            "expected vfmul_fast.f32x8:\n{alg_ir}"
        );
        assert!(
            alg_ir.contains("vfadd_fast.f32x8"),
            "expected vfadd_fast.f32x8:\n{alg_ir}"
        );
        assert!(
            alg_ir.contains("vreduce_fadd_fast.f32x8"),
            "expected vreduce_fadd_fast.f32x8:\n{alg_ir}"
        );
        assert!(
            !alg_ir.contains("extractlane"),
            "algebraic dot must not extract lanes:\n{alg_ir}"
        );
        assert!(
            strict_ir.contains("extractlane"),
            "strict dot must stay ordered:\n{strict_ir}"
        );
        assert!(
            !strict_ir.contains("vreduce_fadd_fast"),
            "strict dot must not emit vreduce_fadd_fast:\n{strict_ir}"
        );

        if let Ok(od) = Command::new("objdump")
            .args(["-d", "-M", "intel"])
            .arg(&obj)
            .output()
            && od.status.success()
        {
            let asm = String::from_utf8_lossy(&od.stdout).to_ascii_lowercase();
            let alg_asm = asm
                .split("<dot_f32_alg>:")
                .nth(1)
                .or_else(|| asm.split("<_dot_f32_alg>:").nth(1))
                .unwrap()
                .split("\n\n")
                .next()
                .unwrap();
            let fma_count = alg_asm.matches("vfmadd231ps").count();
            assert!(
                fma_count >= 4,
                "expected >= 4 vfmadd231ps in dot_f32_alg:\n{alg_asm}"
            );
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        assert!(
            alg_ir.contains("vfmul_fast.f32x4"),
            "expected vfmul_fast.f32x4:\n{alg_ir}"
        );
        assert!(
            alg_ir.contains("vfadd_fast.f32x4"),
            "expected vfadd_fast.f32x4:\n{alg_ir}"
        );
        assert!(
            alg_ir.contains("vreduce_fadd_fast.f32x4"),
            "expected vreduce_fadd_fast.f32x4:\n{alg_ir}"
        );
        assert!(
            !alg_ir.contains("extractlane"),
            "algebraic dot must not extract lanes:\n{alg_ir}"
        );
        assert!(
            strict_ir.contains("extractlane"),
            "strict dot must stay ordered:\n{strict_ir}"
        );
    }

    // Build and run natively when the host supports the requested features.
    let run_host = {
        #[cfg(target_arch = "x86_64")]
        {
            std::arch::is_x86_feature_detected!("avx2")
                && std::arch::is_x86_feature_detected!("fma")
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            true
        }
    };
    if run_host {
        let exe = dir.join(if cfg!(windows) { "probe.exe" } else { "probe" });
        let mut run_cmd = rustc();
        run_cmd
            .env("FORGE_NO_LLVM_FALLBACK", "1")
            .arg(format!("-Zcodegen-backend={}", plugin.display()))
            .args(["--edition=2024", "-Copt-level=3", "-o"])
            .arg(&exe);
        #[cfg(target_arch = "x86_64")]
        run_cmd.arg("-Ctarget-feature=+avx2,+fma");
        let build = run_cmd.arg(&src).output().unwrap();
        assert!(
            build.status.success(),
            "{}",
            String::from_utf8_lossy(&build.stderr)
        );
        let run = Command::new(&exe).output().unwrap();
        assert!(
            run.status.success(),
            "{}",
            String::from_utf8_lossy(&run.stderr)
        );
        assert_eq!(String::from_utf8_lossy(&run.stdout).trim_end(), "ok");
    }
    let _ = std::fs::remove_dir_all(&dir);
}

/// An arithmetic shift of an `i8` or an `i16` next to the left shift of the
/// same bits in a `u32` is no rotation: it copies the sign.
#[test]
fn a_narrow_arithmetic_shift_is_no_rotation() {
    let Some(plugin) = plugin() else { return };
    let dir = scratch("narrow-sshr");
    let src = dir.join("probe.rs");
    std::fs::write(&src, r#"
use std::hint::black_box as bb;

#[inline(never)]
fn sign8(x: u8) -> u8 {
    (((x as i8 >> 3) as u8 as u32) | ((x as u32) << 5)) as u8
}

#[inline(never)]
fn sign16(x: u16) -> u16 {
    (((x as i16 >> 5) as u16 as u32) | ((x as u32) << 11)) as u16
}

#[inline(never)]
fn zero8(x: u8) -> u8 {
    (((x >> 3) as u32) | ((x as u32) << 5)) as u8
}

fn main() {
    println!("{:02x} {:04x} {:02x}", sign8(bb(0x80)), sign16(bb(0x8000)), zero8(bb(0x80)));
    // Against a division that rounds down, for every value.
    for x in 0..=u16::MAX {
        let b = x as u8;
        assert_eq!(sign8(bb(b)), bb(i32::from(b as i8).div_euclid(8)) as u8 | bb(b).wrapping_mul(32), "{b:02x}");
        assert_eq!(sign16(bb(x)), bb(i32::from(x as i16).div_euclid(32)) as u16 | bb(x).wrapping_mul(2048), "{x:04x}");
        assert_eq!(zero8(bb(b)), b.rotate_right(bb(3)), "{b:02x}");
    }
}
"#).unwrap();
    for level in ["0", "1", "2", "3", "s"] {
        let exe = dir.join(if cfg!(windows) { "probe.exe" } else { "probe" });
        let out = rustc().env("FORGE_NO_LLVM_FALLBACK", "1")
            .arg(format!("-Zcodegen-backend={}", plugin.display()))
            .args(["--edition=2024", &format!("-Copt-level={level}"), "-o"])
            .arg(&exe).arg(&src).output().unwrap();
        assert!(out.status.success(), "O{level}: {}", String::from_utf8_lossy(&out.stderr));
        let run = Command::new(&exe).output().unwrap();
        assert_eq!(String::from_utf8_lossy(&run.stdout).trim_end(), "f0 fc00 10", "O{level}: {}", String::from_utf8_lossy(&run.stderr));
        assert!(run.status.success(), "O{level}: {}", String::from_utf8_lossy(&run.stderr));
    }
    let _ = std::fs::remove_dir_all(&dir);
}

/// Every i128 division stays an IR operation for instcombine and
/// legalization: by a divisor that fits a sign-extended 64-bit `iconst`, by
/// another constant (`1 << 64`, `i128::MIN`) and by a variable.
#[test]
fn i128_division_stays_an_ir_operation() {
    let Some(plugin) = plugin() else { return };
    let targets = ["x86_64-unknown-linux-gnu", "aarch64-unknown-linux-gnu", "x86_64-apple-darwin", "aarch64-apple-darwin"];
    let dir = scratch("i128-const-div");
    let src = dir.join("divs.rs");
    std::fs::write(&src, r#"
#[unsafe(no_mangle)] pub fn udiv10(a: u128) -> u128 { a / 10 }
#[unsafe(no_mangle)] pub fn urem_max(a: u128) -> u128 { const K: u128 = u128::MAX - 1; a % K }
#[unsafe(no_mangle)] pub fn sdiv_neg2(a: i128) -> i128 { a / -2 }
#[unsafe(no_mangle)] pub fn srem_i64_min(a: i128) -> i128 { const K: i128 = i64::MIN as i128; a % K }
#[unsafe(no_mangle)] pub fn udiv_2_64(a: u128) -> u128 { const K: u128 = 1 << 64; a / K }
#[unsafe(no_mangle)] pub fn srem_i128_min(a: i128) -> i128 { a % i128::MIN }
#[unsafe(no_mangle)] pub fn udiv_var(a: u128, b: u128) -> u128 { a / b }
"#).unwrap();
    let expect = [
        ("udiv10", "= udiv "),
        ("urem_max", "= urem "),
        ("sdiv_neg2", "= sdiv "),
        ("srem_i64_min", "= srem "),
        ("udiv_2_64", "= udiv "),
        ("srem_i128_min", "= srem "),
        ("udiv_var", "= udiv "),
    ];
    for target in targets.into_iter().filter(|t| target_has_std(t)) {
        let ll = dir.join(format!("{target}.ll"));
        let out = rustc()
            .arg(format!("-Zcodegen-backend={}", plugin.display()))
            .args(["--edition=2021", "--crate-type=lib", "-Copt-level=0", "--emit=llvm-ir", "--target", target, "-o"])
            .arg(&ll)
            .arg(&src)
            .output()
            .unwrap();
        assert!(out.status.success(), "{target}: {}", String::from_utf8_lossy(&out.stderr));
        let text = std::fs::read_to_string(&ll).unwrap();
        for (name, want) in expect {
            let start = text.find(&format!("func @{name}(")).unwrap_or_else(|| panic!("{target}: no {name} in {text}"));
            let body = &text[start..start + text[start..].find("\n}\n").unwrap()];
            assert!(body.contains(want), "{target}: {name} lacks `{want}`:\n{body}");
            let ops = ["= udiv ", "= sdiv ", "= urem ", "= srem "].iter().filter(|op| body.contains(**op)).count();
            let calls = ["@__udivti3(", "@__divti3(", "@__umodti3(", "@__modti3("].iter().filter(|c| body.contains(**c)).count();
            assert_eq!(ops + calls, 1, "{target}: {name}:\n{body}");
        }
    }
    let _ = std::fs::remove_dir_all(&dir);
}

/// A full-width reciprocal costs much more code than a tail call on x86-64.
#[test]
fn x86_i128_div_rem_by_ten_use_helpers_for_size() {
    use object::{Object, ObjectSection, ObjectSymbol, RelocationTarget};
    let Some(plugin) = plugin() else { return };
    let target = "x86_64-unknown-linux-gnu";
    if !target_has_std(target) {
        return;
    }
    let dir = scratch("i128-div-size");
    let src = dir.join("divs.rs");
    let obj = dir.join("divs.o");
    std::fs::write(&src, r#"
#[unsafe(no_mangle)] pub fn udiv10(x: u128) -> u128 { x / 10 }
#[unsafe(no_mangle)] pub fn urem10(x: u128) -> u128 { x % 10 }
#[unsafe(no_mangle)] pub fn sdiv10(x: i128) -> i128 { x / 10 }
#[unsafe(no_mangle)] pub fn srem10(x: i128) -> i128 { x % 10 }
#[unsafe(no_mangle)] pub fn sdiv_nonneg(x: u128) -> i128 { ((x >> 1) as i128) / 10 }
#[unsafe(no_mangle)] pub fn srem_nonneg(x: u128) -> i128 { ((x >> 1) as i128) % 10 }
"#).unwrap();
    for level in ["s", "z", "2", "3"] {
        let out = rustc()
            .arg(format!("-Zcodegen-backend={}", plugin.display()))
            .args(["--edition=2024", "--crate-type=lib", "--emit=obj", "-Cpanic=abort", "--target", target])
            .arg(format!("-Copt-level={level}"))
            .arg(&src)
            .arg("-o")
            .arg(&obj)
            .output()
            .unwrap();
        assert!(out.status.success(), "O{level}: {}", String::from_utf8_lossy(&out.stderr));
        let bytes = std::fs::read(&obj).unwrap();
        let file = object::File::parse(bytes.as_slice()).unwrap();
        for (name, helper) in [
            ("udiv10", "__udivti3"),
            ("urem10", "__umodti3"),
            ("sdiv10", "__divti3"),
            ("srem10", "__modti3"),
            // A nonnegative signed dividend can use the unsigned expansion.
            ("sdiv_nonneg", "__udivti3"),
            ("srem_nonneg", "__umodti3"),
        ] {
            let sym = file.symbol_by_name(name).unwrap();
            let text = file.section_by_index(sym.section_index().unwrap()).unwrap();
            let range = sym.address()..sym.address() + sym.size();
            let call = text.relocations().find_map(|(offset, r)| {
                let RelocationTarget::Symbol(id) = r.target() else { return None };
                if !range.contains(&(text.address() + offset)) {
                    return None;
                }
                let callee = file.symbol_by_index(id).unwrap();
                callee.is_undefined().then(|| callee.name().unwrap())
            });
            if matches!(level, "s" | "z") {
                assert_eq!(call, Some(helper), "O{level}: {name}");
                assert!((1..=32).contains(&sym.size()), "O{level}: {name} grew to {} bytes", sym.size());
            } else if matches!(helper, "__udivti3" | "__umodti3") {
                assert_eq!(call, None, "O{level}: expected inline arithmetic in {name}");
            }
        }
    }
    let _ = std::fs::remove_dir_all(dir);
}
