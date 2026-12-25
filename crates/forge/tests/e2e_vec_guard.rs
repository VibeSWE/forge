//! Bounds-checked slice loops (0xtlt/forge#191, and #1598 where the slice is reloaded every iteration): packed float ops
//! on x86-64 and AArch64, and panics after the same stores.

mod common;

use std::process::Command;
use std::sync::atomic::{AtomicUsize, Ordering};

/// `for i in 0..buf.len() { buf[i] = first[i] + s * (second[i] - first[i]) }` as rustc lowers it, `s` = `buf[i]` (`alpha`) or 0.375.
fn kernel(ty: &str, alpha: bool) -> String {
    let (sh, d) = match ty {
        "f64" => (3, "fconst.f64 0x3fd8000000000000"),
        _ => (2, "fconst.f32 0x3ec00000"),
    };
    let scale = if alpha { format!("load.{ty} notrap pd") } else { d.to_string() };
    format!(
        r#"
decl @panic_bounds(i64, i64) import
func @kernel(i64, i64, i64, i64, i64, i64) export {{
  noalias_args 0 2 4
block0(buf: i64, nbuf: i64, a: i64, na: i64, b: i64, nb: i64):
  zero = iconst.i64 0
  jump block1(zero)
block1(i: i64):
  go = icmp ugt nbuf, i
  brif go, block4, block5
block2:
  sh = iconst.i64 {sh}
  off = ishl i, sh
  pa = iadd a, off
  x = load.{ty} notrap pa
  okb = icmp ugt nb, i
  brif okb, block3, block6
block3:
  pb = iadd b, off
  y = load.{ty} notrap pb
  pd = iadd buf, off
  diff = fsub y, x
  s = {scale}
  m = fmul s, diff
  r = fadd x, m
  store notrap r, pd
  jump block1(next)
block4:
  one = iconst.i64 1
  next = iadd i, one
  oka = icmp ugt na, i
  brif oka, block2, block7
block5:
  return
block6: cold
  call @panic_bounds(i, nb)
  trap 1
block7: cold
  call @panic_bounds(i, na)
  trap 1
}}
"#
    )
}

fn llvm_objdump() -> Option<String> {
    let ok = |p: &str| Command::new(p).arg("--version").output().is_ok_and(|o| o.status.success());
    if ok("llvm-objdump") {
        return Some("llvm-objdump".into());
    }
    let sysroot = Command::new("rustc").args(["--print", "sysroot"]).output().ok()?;
    let p = format!("{}/lib/rustlib/{}/bin/llvm-objdump", String::from_utf8(sysroot.stdout).ok()?.trim(), forge::Triple::host().text);
    ok(&p).then_some(p)
}

/// The disassembly of `ir` compiled at O3 for `triple` (empty without `llvm-objdump`).
fn disassemble(ir: &str, triple: &str) -> String {
    let m = forge::ir::parse::parse_module(ir).unwrap();
    let opts =
        forge::CompileOptions { triple: triple.into(), opt_level: forge::OptLevel::O3, verify: true, threads: 1, ..Default::default() };
    let obj = forge::compile_module(m, &opts).unwrap_or_else(|e| panic!("{triple}: {e}"));
    let Some(od) = llvm_objdump() else {
        eprintln!("skipping the disassembly checks: no llvm-objdump");
        return String::new();
    };
    // Tests run in parallel: a file for each call.
    static CALLS: AtomicUsize = AtomicUsize::new(0);
    let call = CALLS.fetch_add(1, Ordering::Relaxed);
    let path = common::tmpdir().join(format!("vec-guard-{}-{call}-{triple}.o", std::process::id()));
    std::fs::write(&path, obj).unwrap();
    let out = Command::new(od).args(["-d", "--no-show-raw-insn"]).arg(&path).output().unwrap();
    let _ = std::fs::remove_file(&path);
    String::from_utf8_lossy(&out.stdout).into_owned()
}

/// Asserts that `ir` computes on two `f64` lanes: `add`, `sub` and `mul` on x86-64 and AArch64.
fn assert_packed_f64(ir: &str) {
    for (triple, ops) in [
        ("x86_64-unknown-linux-gnu", ["addpd", "subpd", "mulpd"]),
        ("aarch64-unknown-linux-gnu", ["fadd", "fsub", "fmul"]),
        ("aarch64-apple-darwin", ["fadd", "fsub", "fmul"]),
    ] {
        let dis = disassemble(ir, triple);
        for op in ops {
            // `fadd.2d v0, v1, v2` (Mach-O) or `fadd v0.2d, v1.2d, v2.2d` (ELF).
            let packed = |l: &str| {
                let m = l.split_whitespace().nth(1).unwrap_or_default();
                m == op && (op.ends_with("pd") || l.contains(".2d")) || m == format!("v{op}") || m == format!("{op}.2d")
            };
            assert!(dis.is_empty() || dis.lines().any(packed), "{triple} {op}:\n{dis}");
        }
    }
}

#[test]
fn bounds_checked_lerp_emits_packed_float_ops_on_x86_64_and_aarch64() {
    for (ty, x86, arm) in [("f64", ["subpd", "mulpd", "addpd"], ".2d"), ("f32", ["subps", "mulps", "addps"], ".4s")] {
        for alpha in [false, true] {
            let ir = kernel(ty, alpha);
            let dis = disassemble(&ir, "x86_64-unknown-linux-gnu");
            if !dis.is_empty() {
                for op in x86 {
                    let packed = |l: &str| l.split_whitespace().nth(1).is_some_and(|m| m == op || m == format!("v{op}"));
                    assert!(dis.lines().any(packed), "{ty} {op}:\n{dis}");
                }
            }
            let dis = disassemble(&ir, "aarch64-unknown-linux-gnu");
            if !dis.is_empty() {
                for op in ["fsub", "fmul", "fadd"] {
                    assert!(dis.lines().any(|l| l.contains(op) && l.contains(arm)), "{ty} {op}{arm}:\n{dis}");
                }
            }
        }
    }
}

const DRIVER: &str = r#"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
// `long long`, not `long`: the kernel takes i64s, and `long` is 32 bits on Windows.
void kernel(double *buf, long long nbuf, const double *a, long long na, const double *b, long long nb);
static double buf[64], a[64], b[64];
static long long cur;
static void dump(void) {
  for (long long k = 0; k < cur; k++) { unsigned long long u; memcpy(&u, &buf[k], 8); printf(" %016llx", u); }
  printf("\n");
}
void panic_bounds(long long i, long long n) { printf("panic %lld %lld:", i, n); dump(); exit(0); }
int main(int argc, char **argv) {
  long long n = atoll(argv[1]), na = atoll(argv[2]), nb = atoll(argv[3]);
  for (long long k = 0; k < 64; k++) { buf[k] = (k % 3) * 0.5; a[k] = 2.0 + k * 0.25; b[k] = 4.0 - k; }
  if (argc > 4) { buf[0] = 0.0; buf[1] = 0.5; buf[2] = 1.0; a[0] = a[1] = a[2] = 2.0; b[0] = b[1] = 4.0; }
  cur = n;
  kernel(buf, n, a, na, b, nb);
  printf("ok:"); dump();
  return 0;
}
"#;

/// What the scalar loop prints for `(n, na, nb)`: the buffer when it returns or when the first failing check panics.
fn expected(n: usize, na: usize, nb: usize, medic: bool) -> String {
    let mut buf: Vec<f64> = (0..64).map(|k| (k % 3) as f64 * 0.5).collect();
    let mut a: Vec<f64> = (0..64).map(|k| 2.0 + k as f64 * 0.25).collect();
    let mut b: Vec<f64> = (0..64).map(|k| 4.0 - k as f64).collect();
    if medic {
        buf[..3].copy_from_slice(&[0.0, 0.5, 1.0]);
        a[..3].copy_from_slice(&[2.0; 3]);
        b[..2].copy_from_slice(&[4.0; 2]);
    }
    let dump = |buf: &[f64]| buf[..n].iter().map(|x| format!(" {:016x}", x.to_bits())).collect::<String>();
    for i in 0..n {
        if i >= na || i >= nb {
            return format!("panic {i} {}:{}\n", if i >= na { na } else { nb }, dump(&buf));
        }
        buf[i] = a[i] + buf[i] * (b[i] - a[i]);
    }
    format!("ok:{}\n", dump(&buf))
}

#[test]
fn a_failing_bounds_check_panics_after_the_same_stores() {
    require_cc!();
    if !common::native() {
        return;
    }
    let driver = common::build_driver("vec_guard", &kernel("f64", true), DRIVER, forge::OptLevel::O3, "c");
    // buffer = [0.0, 0.5, 1.0], first = [2.0; 3], second = [4.0; 2]: the panic at 2 leaves [2.0, 3.0, 1.0].
    let out = driver.run(&["3", "3", "2", "medic"]);
    assert_eq!(out, format!("panic 2 2: {:016x} {:016x} {:016x}\n", 2.0f64.to_bits(), 3.0f64.to_bits(), 1.0f64.to_bits()));
    assert_eq!(out, expected(3, 3, 2, true));
    for n in [0usize, 1, 2, 3, 4, 5, 7, 8, 9, 16, 17, 33, 63] {
        let short = n.saturating_sub(1);
        for (na, nb) in [(n, n), (64, 64), (n, short), (short, n), (0, n), (n, 0), (64, n / 2), (n / 2 + 1, 64)] {
            let args = [n.to_string(), na.to_string(), nb.to_string()];
            let args: Vec<&str> = args.iter().map(String::as_str).collect();
            assert_eq!(driver.run(&args), expected(n, na, nb, false), "{args:?}");
        }
    }
}

/// `for i in C..n - C { v[i] = 0.99 * (v[i] + (8.0 * dx + 8.0 * dz)) }` with `twice = 2.0 * y[i]`,
/// `dx = y[i - 1] + y[i + 1] - twice` and `dz = y[i - C] + y[i + C] - twice`, as rustc lowers it for an opaque
/// `y: &Vec<f64>`: the pointer and the length are read from `header` every iteration.
fn stencil(c: i64) -> String {
    format!(
        r#"
decl @panic_bounds(i64, i64) import
func @kernel(i64, i64, i64, i64) export {{
block0(v: i64, nv: i64, header: i64, n: i64):
  c = iconst.i64 {c}
  mc = iconst.i64 -{c}
  end = iadd n, mc
  jump block1(c)
block1(i: i64):
  go = icmp ult i, end
  brif go, block2, block7
block2:
  one = iconst.i64 1
  next = iadd i, one
  y = load.i64 notrap aligned header+8
  ny = load.i64 notrap aligned header+16
  ok0 = icmp ult i, ny
  brif ok0, block3, block8
block3:
  sh = iconst.i64 3
  off = ishl i, sh
  p = iadd y, off
  x = load.f64 notrap aligned p
  twice = fadd x, x
  left = load.f64 notrap aligned p-8
  ok1 = icmp ult next, ny
  brif ok1, block4, block9
block4:
  right = load.f64 notrap aligned p+8
  lr = fadd left, right
  dx = fsub lr, twice
  up = load.f64 notrap aligned p-{bytes}
  far = iadd i, c
  ok2 = icmp ult far, ny
  brif ok2, block5, block10
block5:
  down = load.f64 notrap aligned p+{bytes}
  ud = fadd up, down
  dz = fsub ud, twice
  ok3 = icmp ult i, nv
  brif ok3, block6, block11
block6:
  q = iadd v, off
  old = load.f64 notrap aligned q
  eight = fconst.f64 0x4020000000000000
  dx8 = fmul dx, eight
  dz8 = fmul dz, eight
  sum = fadd dx8, dz8
  moved = fadd old, sum
  k = fconst.f64 0x3fefae147ae147ae
  new = fmul k, moved
  store notrap aligned new, q
  jump block1(next)
block7:
  return
block8: cold
  call @panic_bounds(i, ny)
  trap 1
block9: cold
  call @panic_bounds(next, ny)
  trap 1
block10: cold
  call @panic_bounds(far, ny)
  trap 1
block11: cold
  call @panic_bounds(i, nv)
  trap 1
}}
"#,
        bytes = 8 * c
    )
}

#[test]
fn a_stencil_that_reloads_its_slice_emits_packed_f64_ops() {
    for c in [1, 5, 109] {
        assert_packed_f64(&stencil(c));
    }
}

const STENCIL_DRIVER: &str = r#"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
struct header { long long cap; double *ptr; long long len; };
void kernel(double *v, long long nv, const struct header *y, long long n);
static double mem[1024];
static void dump(void) {
  unsigned long long h = 0, u;
  for (int k = 0; k < 1024; k++) { memcpy(&u, &mem[k], 8); h = (h << 5 | h >> 59) ^ u; }
  printf(" %016llx\n", h);
}
void panic_bounds(long long i, long long n) { printf("panic %lld %lld", i, n); dump(); exit(0); }
int main(int argc, char **argv) {
  long long at = atoll(argv[1]), nv = atoll(argv[2]), ny = atoll(argv[3]), n = atoll(argv[4]);
  static const unsigned long long odd[4] = {0x8000000000000000ull, 0x7ff0000000000000ull, 1, 0x7fefffffffffffffull};
  for (int k = 0; k < 1024; k++) mem[k] = (k % 37) * 0.25 - 4.0;
  if (argc > 5) for (int k = 0; k < 1024; k += 41) memcpy(&mem[k], &odd[k % 4], 8);
  struct header y = {ny, mem, ny};
  kernel(mem + at, nv, &y, n);
  printf("ok"); dump();
  return 0;
}
"#;

/// What the scalar loop prints: `y` is `mem[..ny]` and `v` is `mem[at..at + nv]`, which may overlap.
fn stencil_expected(c: usize, [at, nv, ny, n]: [usize; 4], odd: bool) -> String {
    let mut mem: Vec<f64> = (0..1024).map(|k| (k % 37) as f64 * 0.25 - 4.0).collect();
    if odd {
        for k in (0..1024).step_by(41) {
            mem[k] = [-0.0, f64::INFINITY, f64::from_bits(1), f64::MAX][k % 4];
        }
    }
    let dump = |mem: &[f64]| mem.iter().fold(0u64, |h, x| h.rotate_left(5) ^ x.to_bits());
    for i in c..n - c {
        for (index, len) in [(i, ny), (i + 1, ny), (i + c, ny), (i, nv)] {
            if index >= len {
                return format!("panic {index} {len} {:016x}\n", dump(&mem));
            }
        }
        let twice = 2.0 * mem[i];
        let dx = mem[i - 1] + mem[i + 1] - twice;
        let dz = mem[i - c] + mem[i + c] - twice;
        mem[at + i] = 0.99 * (mem[at + i] + (8.0 * dx + 8.0 * dz));
    }
    format!("ok {:016x}\n", dump(&mem))
}

#[test]
fn a_stencil_that_reloads_its_slice_matches_the_scalar_loop_bit_for_bit() {
    require_cc!();
    if !common::native() {
        return;
    }
    for c in [1usize, 109] {
        let name = format!("vec_stencil_{c}");
        let driver = common::build_driver(&name, &stencil(c as i64), STENCIL_DRIVER, forge::OptLevel::O3, "c");
        let check = |run: [usize; 4], odd: bool| {
            let mut args: Vec<String> = run.iter().map(usize::to_string).collect();
            args.extend(odd.then(|| "odd".to_string()));
            let args: Vec<&str> = args.iter().map(String::as_str).collect();
            assert_eq!(driver.run(&args), stencil_expected(c, run, odd), "C = {c}: {args:?}");
        };
        // Trip counts around the vector width, then each slice too short: the panic keeps the stores made before it.
        for trips in [0usize, 1, 2, 3, 4, 5, 7, 8, 9, 31, 64] {
            let n = 2 * c + trips;
            check([512, n, n, n], false);
            for short in [1, 2, 5, trips / 2 + 1].into_iter().filter(|&s| s <= trips) {
                check([512, n - c - short, n, n], false);
                check([512, n, n - short, n], false);
            }
        }
        // `v` starts `at` elements into `y`: the stores reach later loads.
        for at in [0usize, 1, 2, 3, 4, c, c + 1, 2 * c, 200] {
            check([at, 400, 400, 400], false);
        }
        // Signed zeros, infinities, subnormals and overflow (a NaN made by the loop is the host's default one, here and there).
        check([512, 2 * c + 33, 2 * c + 33, 2 * c + 33], true);
    }
}
