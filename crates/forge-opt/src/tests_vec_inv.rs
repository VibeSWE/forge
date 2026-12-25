//! Loops that reload a pointer, a length or a scalar from a fixed address
//! every iteration (`v[i] = y[i - 1] + y[i + 1]` with `y: &Vec<f64>`, see
//! `vectorize::InvLoad`): the vector loop keeps the values its guard read.
//!
//! The kernels run before and after the pass in the interpreter, which traps
//! on an access outside its objects: a guard that makes a load the program
//! does not make shows up, as does a store into a header that goes unseen.

use forge_interp::progen::Rng;
use forge_interp::{Interpreter, LogEntry, Trap, Val};
use forge_ir::parse::parse_module;
use forge_ir::verify::{verify_function, verify_module};
use forge_ir::*;
use std::fmt::Write;

use crate::*;

const ARCHS: [&str; 3] = ["", "aarch64", "x86_64"];

/// `loop_vectorize` on `kernel` for `arch`, then `after` on every function.
fn vectorize(src: &str, arch: &str, after: &[&str]) -> (Module, Module, bool) {
    let orig = parse_module(src).unwrap_or_else(|e| panic!("{e}\n{src}"));
    verify_module(&orig).unwrap_or_else(|e| panic!("{e}\n{src}"));
    let mut opt = orig.clone();
    opt.decls.x86_64 = arch == "x86_64";
    opt.decls.aarch64 = arch == "aarch64";
    let decls = opt.decls.clone();
    let cx = PassCtx { decls: &decls, level: OptLevel::O3, attrs: None };
    let body = opt.bodies[decls.func_by_name("kernel").unwrap().index()].as_mut().unwrap();
    let changed = run_pass("loop_vectorize", body, &cx);
    for pass in std::iter::once(&"loop_vectorize").chain(after) {
        if *pass != "loop_vectorize" {
            run_pass(pass, body, &cx);
        }
        verify_function(body, Some(&decls)).unwrap_or_else(|e| panic!("{pass}: {e}\n{body}\n{src}"));
    }
    (orig, opt, changed)
}

fn kernel(m: &Module) -> &Function {
    m.body(m.decls.func_by_name("kernel").unwrap()).unwrap()
}

fn count(m: &Module, is: impl Fn(&InstData) -> bool) -> usize {
    let f = kernel(m);
    f.layout_insts().filter(|&(_, i)| is(f.inst(i))).count()
}

/// What a run shows: its result, its calls, the final buffer; and its steps.
struct Run {
    result: Result<Vec<Val>, Trap>,
    log: Vec<LogEntry>,
    arena: Vec<u8>,
    steps: u64,
}

fn run(m: &Module, args: &[i64]) -> Run {
    let mut it = Interpreter::new(m);
    it.step_limit = 1_000_000;
    let args: Vec<Val> = args.iter().map(|&a| Val::i64(a)).collect();
    let result = it.call(m.decls.func_by_name("drive").unwrap(), &args);
    let arena = m.decls.datas.iter().position(|d| d.name == "arena").unwrap();
    Run { result, arena: it.data_bytes(DataId::new(arena)).to_vec(), steps: it.steps, log: it.log }
}

/// Runs both modules. `None` if the original has undefined behavior, else
/// whether the optimized one took fewer steps (it ran the vector loop).
fn refines(orig: &Module, opt: &Module, args: &[i64]) -> Option<bool> {
    let a = run(orig, args);
    if a.result.as_ref().is_err_and(|t| t.is_ub() || matches!(t, Trap::StepLimit)) {
        return None;
    }
    let b = run(opt, args);
    let same = a.result == b.result && a.log == b.log && a.arena == b.arena;
    assert!(same, "drive({args:?}): {:?} {:?}, then {:?} {:?}\n{orig}\n{opt}", a.result, a.log, b.result, b.log);
    Some(b.steps < a.steps)
}

/// `for i in C..y.len() - C { v[i] = 0.99 * (v[i] + (y[i-1] + y[i+1] - 2y[i]) + (y[i-C] + y[i+C] - 2y[i])) }`
/// with `y` behind a pointer the function knows nothing about, as rustc and
/// the scalar passes leave it (`y[i - 1]` and `y[i - C]` need no check of
/// their own). `drive(v, nv, header, y, ny, n)` takes byte offsets into one
/// buffer; a negative `header` is a pointer that must not be read.
fn wave(ty: &str, c: i64) -> String {
    let (size, sh) = if ty == "f64" { (8, 3) } else { (4, 2) };
    format!(
        r#"
data @arena local data align 16 zero 8192
decl @panic_bounds(i64, i64) import
func @kernel(i64, i64, i64, i64) local {{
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
  yp = nonnull.i64 y
  ny = load.i64 notrap aligned header+16
  ok0 = icmp ult i, ny
  brif ok0, block3, block8
block3:
  sh = iconst.i64 {sh}
  off = ishl i, sh
  p = iadd yp, off
  x = load.{ty} notrap aligned p
  twice = fadd x, x
  left = load.{ty} notrap aligned p-{size}
  ok1 = icmp ult next, ny
  brif ok1, block4, block9
block4:
  off1 = ishl next, sh
  p1 = iadd yp, off1
  right = load.{ty} notrap aligned p1
  lr = fadd left, right
  dx = fsub lr, twice
  up = load.{ty} notrap aligned p-{up}
  far = iadd i, c
  ok2 = icmp ugt ny, far
  brif ok2, block5, block10
block5:
  off2 = ishl far, sh
  p2 = iadd yp, off2
  down = load.{ty} notrap aligned p2
  ud = fadd up, down
  dz = fsub ud, twice
  ok3 = icmp ugt nv, i
  brif ok3, block6, block11
block6:
  q = iadd v, off
  old = load.{ty} notrap aligned q
  sum = fadd dx, dz
  moved = fadd old, sum
  k = fconst.{ty} {decay}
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
  trap 2
block10: cold
  call @panic_bounds(far, ny)
  trap 3
block11: cold
  call @panic_bounds(i, nv)
  trap 4
}}
func @drive(i64, i64, i64, i64, i64, i64) export {{
block0(dv: i64, nv: i64, dh: i64, dy: i64, ny: i64, n: i64):
  arena = symbol_addr @arena
  zero = iconst.i64 0
  one = iconst.i64 1
  mul = iconst.i64 37
  three = iconst.i64 3
  cells = iconst.i64 {cells}
  sh = iconst.i64 {sh}
  jump block1(zero)
block1(i: i64):
  go = icmp ult i, cells
  brif go, block2, block3
block2:
  a = imul i, mul
  b = ushr a, three
  b2 = trunc.i8 b
  x = stof.{ty} b2
  off = ishl i, sh
  p = iadd arena, off
  store x, p
  ni = iadd i, one
  jump block1(ni)
block3:
  v = iadd arena, dv
  y = iadd arena, dy
  bad = icmp slt dh, zero
  brif bad, block5(dh), block4
block4:
  header = iadd arena, dh
  store y, header+8
  store ny, header+16
  jump block5(header)
block5(h: i64):
  call @kernel(v, nv, h, n)
  return
}}
"#,
        up = size * c,
        cells = 8192 / size,
        decay = if ty == "f64" { "0x3fefae147ae147ae" } else { "0x3f7d70a4" },
    )
}

/// The header in front of the buffers, `y` at 64, `v` behind it.
const Y: i64 = 64;
const V: i64 = 4096;

#[test]
fn a_stencil_over_a_reloaded_slice_vectorizes() {
    for ty in ["f64", "f32"] {
        for c in [1, 5, 109] {
            let src = wave(ty, c);
            for arch in ARCHS {
                let (orig, opt, changed) = vectorize(&src, arch, &[]);
                assert!(changed, "{ty} {c} {arch}");
                for op in [BinaryOp::Fadd, BinaryOp::Fsub, BinaryOp::Fmul] {
                    assert!(count(&opt, |d| matches!(*d, InstData::VBinary { op: o, .. } if o == op)) > 0, "{op:?}\n{opt}");
                }
                // The scalar loop's two, and those of the guard: the vector loop has none.
                assert_eq!(count(&opt, |d| matches!(d, InstData::Load { ty: Type::I64, .. })), 4, "{opt}");
                let mut vector_runs = 0;
                for n in (2 * c..2 * c + 20).chain([2 * c + 33, 2 * c + 100]) {
                    vector_runs += usize::from(refines(&orig, &opt, &[V, n, 0, Y, n, n]).unwrap());
                    // Each check fails at some iteration: the same stores come before the same panic.
                    for short in [1, 2, 3, 7, c, c + 1, n / 2, n - c, n] {
                        let m = (n - short).max(0);
                        refines(&orig, &opt, &[V, n, 0, Y, m, n]).unwrap();
                        refines(&orig, &opt, &[V, m, 0, Y, n, n]).unwrap();
                    }
                }
                assert!(vector_runs >= 10, "{ty} {c} {arch}: the vector loop ran {vector_runs} times");
            }
        }
    }
}

#[test]
fn stores_that_reach_the_header_or_the_source_run_the_scalar_loop() {
    for ty in ["f64", "f32"] {
        let src = wave(ty, 5);
        let size = if ty == "f64" { 8 } else { 4 };
        for arch in ARCHS {
            let (orig, opt, changed) = vectorize(&src, arch, &[]);
            assert!(changed);
            // `v` next to `y`, or over it, at every distance around the stencil's reach.
            for d in -40..40 {
                refines(&orig, &opt, &[2048 + d * size, 40, 0, 2048, 40, 40]).unwrap();
            }
            // A header in the range `v` is stored to, or at either end of it. Most
            // of these runs read through a pointer the loop made up; not all:
            // a length that a store made huge passes the checks.
            let (mut defined, mut vector_runs) = (0, 0);
            for at in -8..60 {
                for nv in [12, 40] {
                    if let Some(vector) = refines(&orig, &opt, &[2048, nv, 2048 + 8 * at, 1024, 40, nv.max(16)]) {
                        defined += 1;
                        vector_runs += usize::from(vector);
                    }
                }
            }
            assert!(defined > vector_runs && vector_runs > 20, "{defined} {vector_runs}");
        }
    }
}

#[test]
fn a_header_is_read_only_if_the_first_iteration_reads_it() {
    let src = wave("f64", 5);
    for arch in ARCHS {
        let (orig, opt, changed) = vectorize(&src, arch, &[]);
        assert!(changed);
        // No iteration: `header` points nowhere.
        for n in [5, 8, 10] {
            assert!(refines(&orig, &opt, &[V, 64, -64, Y, 64, n]).is_some());
        }
        // One, and it is not defined: the test above is not vacuous.
        assert!(refines(&orig, &opt, &[V, 64, -64, Y, 64, 11]).is_none());
    }
}

/// `for i in 0..n { v[i] = (*a)[i] + (*b)[i] }`, with `i + extra < a.len` tested
/// after `b` is read. `drive(a.len, b.len, bad_b, n)`; `bad_b`: `b` points nowhere.
fn two_sources(extra: bool) -> String {
    let last = if extra {
        "  over = iadd i, one\n  ok2 = icmp ult over, na\n  brif ok2, block5, block8\n"
    } else {
        "  jump block5\n"
    };
    format!(
        r#"
data @arena local data align 16 zero 4096
decl @panic_bounds(i64, i64) import
func @kernel(i64, i64, i64, i64) local {{
block0(v: i64, a: i64, b: i64, n: i64):
  zero = iconst.i64 0
  jump block1(zero)
block1(i: i64):
  go = icmp ult i, n
  brif go, block2, block6
block2:
  one = iconst.i64 1
  three = iconst.i64 3
  pa = load.i64 notrap a
  na = load.i64 notrap a+8
  oka = icmp ult i, na
  brif oka, block3, block7
block3:
  off = ishl i, three
  qa = iadd pa, off
  x = load.i64 notrap qa
  pb = load.i64 notrap b
  nb = load.i64 notrap b+8
  okb = icmp ult i, nb
  brif okb, block4, block7
block4:
  qb = iadd pb, off
  y = load.i64 notrap qb
{last}block5:
  sum = iadd x, y
  q = iadd v, off
  store notrap sum, q
  next = iadd i, one
  jump block1(next)
block6:
  return
block7: cold
  call @panic_bounds(i, na)
  trap 1
block8: cold
  call @panic_bounds(i, na)
  trap 2
}}
func @drive(i64, i64, i64, i64) export {{
block0(na: i64, nb: i64, bad: i64, n: i64):
  arena = symbol_addr @arena
  eight = iconst.i64 8
  a = iadd arena, eight
  k32 = iconst.i64 32
  good = iadd arena, k32
  k1024 = iconst.i64 1024
  k2048 = iconst.i64 2048
  xs = iadd arena, k1024
  ys = iadd arena, k2048
  store xs, a
  store na, a+8
  store ys, good
  store nb, good+8
  k64 = iconst.i64 64
  v = iadd arena, k64
  b = select bad, eight, good
  call @kernel(v, a, b, n)
  return
}}
"#
    )
}

#[test]
fn a_later_header_waits_for_the_checks_before_it() {
    for extra in [false, true] {
        let src = two_sources(extra);
        for arch in ARCHS {
            let (orig, opt, changed) = vectorize(&src, arch, &[]);
            assert!(changed, "{arch}");
            // The trip count, then the check of `a`, then the rest.
            let vectors = |b: &Block| kernel(&opt).block_insts(*b).iter().any(|&i| matches!(kernel(&opt).inst(i), InstData::Store { .. }));
            assert!(kernel(&opt).layout.iter().filter(|b| vectors(b)).count() == 2);
            let mut ran = false;
            for n in [0, 1, 3, 4, 5, 8, 9, 31, 64] {
                for na in [0, 1, 2, n - 1, n, n + 1, 100] {
                    for nb in [0, n / 2, n, 100] {
                        ran |= refines(&orig, &opt, &[na.max(0), nb, 0, n]).unwrap();
                    }
                    // `b` points nowhere. The loop reads it once `i < a.len` holds, and only
                    // then: with `extra`, the later check implies that one but cannot replace it.
                    let defined = refines(&orig, &opt, &[na.max(0), 100, 1, n]).is_some();
                    assert_eq!(defined, n == 0 || na <= 0, "n {n}, a.len {na}");
                }
            }
            assert!(ran);
        }
    }
}

/// `v[i] = x + scale` over `a`, with `{BEFORE}` at the start of the body and `{AFTER}` after the store.
const SCALED: &str = r#"
data @arena local data align 16 zero 4096
func @kernel(i64, i64, i64, i64) local {
block0(v: i64, a: i64, s: i64, n: i64):
  zero = iconst.i64 0
  one = iconst.i64 1
  three = iconst.i64 3
  jump block1(zero)
block1(i: i64):
  go = icmp ult i, n
  brif go, block2, block3
block2:
{BEFORE}
  off = ishl i, three
  p = iadd a, off
  q = iadd v, off
  x = load.i64 notrap p
  y = iadd x, scale
  store notrap y, q{AT}
  next = iadd i, one
  jump block1(next)
block3:
  return
}
func @drive(i64, i64, i64, i64) export {
block0(dv: i64, da: i64, ds: i64, n: i64):
  arena = symbol_addr @arena
  zero = iconst.i64 0
  one = iconst.i64 1
  three = iconst.i64 3
  cells = iconst.i64 256
  jump block1(zero)
block1(i: i64):
  go = icmp ult i, cells
  brif go, block2, block3
block2:
  x = imul i, i
  off = ishl i, three
  p = iadd arena, off
  store x, p
  ni = iadd i, one
  jump block1(ni)
block3:
  v = iadd arena, dv
  a = iadd arena, da
  s = iadd arena, ds
  store s, arena+2048
  k = iconst.i64 2040
  end = iadd arena, k
  store s, end
  call @kernel(v, a, s, n)
  return
}
"#;

fn scaled(before: &str, at: &str) -> String {
    SCALED.replace("{BEFORE}", before).replace("{AT}", at)
}

#[test]
fn a_reloaded_scalar_is_splatted_unless_a_store_reaches_it() {
    let src = scaled("  scale = load.i64 notrap s", "");
    for arch in ARCHS {
        let (orig, opt, changed) = vectorize(&src, arch, &[]);
        assert!(changed);
        assert!(count(&opt, |d| matches!(d, InstData::Splat { .. })) > 0, "{opt}");
        let mut ran = [0, 0];
        for n in [0, 1, 4, 5, 8, 17] {
            // `s` around both ends of the stores `v[0..n]`, and unaligned on them.
            for ds in (960..1200).step_by(4) {
                let inside = ds + 8 > 1024 && ds < 1024 + 8 * (n & -4);
                let vector = refines(&orig, &opt, &[1024, 256, ds, n]).unwrap();
                assert!(!(inside && vector), "s at {ds}, n {n}");
                ran[usize::from(inside)] += usize::from(vector);
            }
        }
        assert!(ran[0] > 50 && ran[1] == 0, "{ran:?}");
    }
}

#[test]
fn loads_the_first_iteration_may_not_make_first_stay_in_the_loop() {
    let one = "  scale = load.i64 notrap s";
    assert!(vectorize(&scaled(one, ""), "aarch64", &[]).2);
    for (why, before) in [
        ("may trap", "  scale = load.i64 s"),
        ("volatile", "  scale = load.i64 volatile notrap s"),
        ("atomic", "  scale = atomic_load.i64 relaxed s"),
        // What a store of the same iteration may write is not what the guard reads.
        ("after a store", "  w = iadd a, off0\n  store notrap i, w\n  scale = load.i64 notrap s"),
        ("a call", "  call @panic_bounds(i, n)\n  scale = load.i64 notrap s"),
    ] {
        let before = before.replace("  w = iadd", "  off0 = ishl i, three\n  w = iadd");
        let mut src = scaled(&before, "");
        if why == "a call" {
            src = src.replacen("func @kernel", "decl @panic_bounds(i64, i64) import\nfunc @kernel", 1);
        }
        assert!(!vectorize(&src, "aarch64", &[]).2, "{why}");
    }
    // A pointer read from memory that is read through: both loads, in order.
    let (orig, opt, changed) = vectorize(&scaled("  t = load.i64 notrap s\n  scale = load.i64 notrap t", ""), "aarch64", &[]);
    assert!(changed);
    for n in [0, 1, 4, 9, 40] {
        // `arena+2040` holds the address of itself; the other holds none.
        assert!(refines(&orig, &opt, &[0, 1024, 2040, n]).is_some());
        assert_eq!(refines(&orig, &opt, &[0, 1024, 512, n]).is_some(), n == 0);
    }
}

#[test]
fn known_distances_decide_the_header_check() {
    // `s` is `v`: the first store writes it. `v[i + 1]` from `v[0]` never does.
    let here = "  scale = load.i64 notrap v";
    assert!(!vectorize(&scaled(here, ""), "aarch64", &[]).2);
    let checks = |m: &Module| count(m, |d| matches!(d, InstData::Icmp { cc: IntCC::Ule, .. }));
    let (orig, opt, changed) = vectorize(&scaled(here, "+8"), "aarch64", &[]);
    assert!(changed);
    // `a` against `v`, and nothing for `v[0]`.
    assert_eq!(checks(&opt), 2, "{opt}");
    for n in [0, 1, 4, 5, 9, 40] {
        refines(&orig, &opt, &[512, 1024, 0, n]).unwrap();
    }
    // The pointer and the length of one slice share a check; scalars far apart do not.
    // The count, the stored range and each range of loads must not wrap either.
    let near = "  t = load.i64 notrap s+8\n  u = load.i64 notrap s+16\n  scale = iadd t, u";
    assert_eq!(checks(&vectorize(&scaled(near, ""), "aarch64", &[]).1), 4 + 3);
    let far = near.replace("s+16", "s+256");
    assert_eq!(checks(&vectorize(&scaled(&far, ""), "aarch64", &[]).1), 6 + 4);
}

#[test]
fn guards_stay_implied_only_by_those_of_their_stage() {
    // Without a second header, `i + 1 < len` implies `i < len`: one check left.
    let src = two_sources(true);
    let room = |m: &Module| count(m, |d| matches!(d, InstData::Icmp { cc: IntCC::Ult, .. }));
    let staged = room(&vectorize(&src, "aarch64", &[]).1);
    let moved = src
        .replace("  pb = load.i64 notrap b\n  nb = load.i64 notrap b+8\n", "")
        .replace("  na = load.i64 notrap a+8\n", "  na = load.i64 notrap a+8\n  pb = load.i64 notrap b\n  nb = load.i64 notrap b+8\n");
    let (orig, opt, changed) = vectorize(&moved, "aarch64", &[]);
    assert!(changed);
    assert_eq!(room(&opt) + 2, staged);
    for n in [0, 1, 4, 5, 9, 40] {
        for na in [0, n / 2, n, n + 1] {
            refines(&orig, &opt, &[na, 64, 0, n]).unwrap();
        }
    }
}

/// `for i in 0.. { if i >= *s { break } *p.add(i) = value }` over raw pointers, or with `flag`
/// `for i in 0..n { if *s != 0 { break } *p.add(i) = value }`. `iv` is the type of `i` (and of `*s`
/// as a bound), `cell` that of the stores (and of `*s` as a flag).
#[derive(Copy, Clone, Debug)]
struct RawFill {
    ptr32: bool,
    iv: &'static str,
    cell: &'static str,
    value: u8,
    flag: bool,
}

/// Bytes of the buffer, and where in it `p` points to.
const RAW: usize = 4096;
const P: usize = 1024;

impl RawFill {
    fn size(ty: &str) -> usize {
        ty[1..].parse::<usize>().unwrap() / 8
    }

    /// The type of `*s`.
    fn stop(&self) -> &'static str {
        if self.flag { self.cell } else { self.iv }
    }

    /// `drive(stop, at, n)` fills the buffer with cells of `value ^ 1`, then runs the loop with `*s = stop` at `p + at`.
    fn source(&self) -> String {
        let RawFill { ptr32, iv, cell, value, flag } = *self;
        let pt = if ptr32 { "i32" } else { "i64" };
        let size = Self::size(cell);
        let cast = |to: &str, v: &str| if to == "i64" { format!("iadd {v}, zero") } else { format!("trunc.{to} {v}") };
        let test = if flag {
            format!("  go = icmp ult i, n\n  brif go, block2, block4\nblock2:\n  stop = load.{cell} notrap s\n  none = iconst.{cell} 0\n  more = icmp eq stop, none\n  brif more, block3, block4\n")
        } else {
            format!("  stop = load.{iv} notrap s\n  go = icmp ult i, stop\n  brif go, block3, block4\n")
        };
        // An index as wide as a pointer scales to the offset; another runs next to the pointer.
        let (extra, at, next) = if iv == pt {
            ("", format!("  sh = iconst.{pt} {}\n  off = ishl i, sh\n  q = iadd p, off\n", size.trailing_zeros()), "")
        } else {
            (", q: PT", format!("  size = iconst.{pt} {size}\n  nq = iadd q, size\n"), ", nq")
        };
        format!(
            r#"
{target}data @arena local data align 16 zero {RAW}
func @kernel({pt}, {pt}, {iv}) local {{
block0(p: {pt}, s: {pt}, n: {iv}):
  zero = iconst.{iv} 0
  top = iconst.{iv} -1
  jump block1(zero{init})
block1(i: {iv}{extra}):
{test}block3:
{at}  x = iconst.{cell} {value}
  store notrap x, q
  one = iconst.{iv} 1
  next = iadd i, one
  jump block1(next{next})
block4:
  return
}}
func @drive(i64, i64, i64) export {{
block0(stop: i64, at: i64, n: i64):
  arena = symbol_addr @arena
  zero = iconst.i64 0
  one = iconst.i64 1
  size = iconst.i64 {size}
  cells = iconst.i64 {cells}
  fill = iconst.{cell} {fill}
  jump block1(zero)
block1(i: i64):
  go = icmp ult i, cells
  brif go, block2, block3
block2:
  off = imul i, size
  o = {off}
  c = iadd arena, o
  store fill, c
  next = iadd i, one
  jump block1(next)
block3:
  dp = iconst.{pt} {P}
  p = iadd arena, dp
  ds = {at_cast}
  s = iadd p, ds
  x = {stop}
  store x, s
  bound = {bound}
  call @kernel(p, s, bound)
  return
}}
"#,
            target = if ptr32 { "ptr32\nwasm_simd\n" } else { "" },
            init = if extra.is_empty() { "" } else { ", p" },
            extra = extra.replace("PT", pt),
            cells = RAW / size,
            fill = value ^ 1,
            off = cast(pt, "off"),
            at_cast = cast(pt, "at"),
            stop = cast(self.stop(), "stop"),
            bound = cast(iv, "n"),
        )
    }

    /// The buffer after `drive(stop, at, n)`, from the bytes of `p` on, and how many cells the loop stored.
    fn model(&self, stop: i64, at: usize, n: u64) -> (Vec<u8>, usize) {
        let (size, wide) = (Self::size(self.cell), Self::size(self.stop()));
        let cell = |v: u8| (0..size).map(move |b| if b == 0 { v } else { 0 });
        let mut mem: Vec<u8> = (0..(RAW - P) / size).flat_map(|_| cell(self.value ^ 1)).collect();
        mem[at..at + wide].copy_from_slice(&stop.to_le_bytes()[..wide]);
        let mut i = 0usize;
        loop {
            let stop = mem[at..at + wide].iter().rev().fold(0, |v, &b| v << 8 | u64::from(b));
            let done = if self.flag { i as u64 >= n || stop != 0 } else { i as u64 >= stop };
            if done {
                return (mem, i);
            }
            for (b, v) in cell(self.value).enumerate() {
                mem[i * size + b] = v;
            }
            i += 1;
        }
    }
}

#[test]
fn a_loop_that_overwrites_its_huge_bound_or_its_flag_stops_there() {
    // The guard sees the bound or the flag of the first iteration, so a count of iterations that
    // never run: the bytes they would store may wrap around the address space.
    let fill = |ptr32, iv, cell, value| RawFill { ptr32, iv, cell, value, flag: false };
    let flag = |ptr32, iv, cell| RawFill { ptr32, iv, cell, value: 1, flag: true };
    let cases: &[(RawFill, &[i64])] = &[
        (fill(false, "i64", "i64", 1), &[-1, i64::MAX, 1 << 61, 1 << 60, 1 << 62]),
        (fill(false, "i64", "i32", 0), &[-1, i64::MAX, 1 << 62]),
        (fill(false, "i64", "i16", 0), &[-1, i64::MAX, 1 << 62]),
        // The length fits a pointer here, the end of the range does not.
        (fill(false, "i64", "i8", 0), &[-1, i64::MAX]),
        (flag(false, "i64", "i64"), &[0]),
        (flag(false, "i64", "i32"), &[0]),
        (flag(false, "i64", "i8"), &[0]),
        // Counts narrower than a pointer.
        (fill(false, "i32", "i64", 1), &[-1, 1 << 29]),
        (fill(false, "i32", "i8", 0), &[-1]),
        (flag(false, "i32", "i64"), &[0]),
        // 32-bit pointers, with counts as wide and then wider.
        (fill(true, "i32", "i64", 1), &[0x1fff_ffff, -1, 1 << 29]),
        (fill(true, "i32", "i32", 1), &[0x3fff_ffff, -1, 1 << 30]),
        (fill(true, "i32", "i8", 0), &[-1, i32::MAX as i64]),
        (flag(true, "i32", "i64"), &[0]),
        (flag(true, "i32", "i8"), &[0]),
        (fill(true, "i64", "i64", 1), &[0x1fff_ffff, -1, 1 << 29, 1 << 61]),
        (fill(true, "i64", "i8", 0), &[0xffff_ffff, -1]),
        (flag(true, "i64", "i64"), &[0]),
        (flag(true, "i64", "i8"), &[0]),
    ];
    for &(k, stops) in cases {
        let src = k.source();
        // `n` as an argument, and as the constant `usize::MAX`: the pass also simplifies the latter.
        let constant = src.replace("icmp ult i, n\n", "icmp ult i, top\n");
        for (src, n_is_max) in [(src, false), (constant, true)].iter().take(1 + usize::from(k.flag)) {
            for arch in if k.ptr32 { &ARCHS[..1] } else { &ARCHS[..] } {
                let (orig, opt, changed) = vectorize(src, arch, &[]);
                assert!(changed, "{k:?} {arch}");
                let size = RawFill::size(k.cell);
                for &stop in stops {
                    for turn in [10, 0, 1, 2, 7, 15, 16, 17, 31, 32, 33, 63, 64, 65, 100] {
                        let (want, stored) = k.model(stop, turn * size, u64::MAX);
                        let args = [stop, (turn * size) as i64, -1];
                        let got = run(&opt, &args);
                        assert_eq!(got.result, Ok(vec![]), "{k:?} {arch} {stop:#x} at {turn}\n{opt}");
                        assert!(got.arena[P..] == want, "{k:?} {arch} {stop:#x} at {turn}\n{opt}");
                        let vector = refines(&orig, &opt, &args).unwrap();
                        assert!(*n_is_max || !vector, "{k:?} {arch} {stop:#x} at {turn}");
                        if turn == 10 && k.value == 1 {
                            // Turn 10 ends the loop: `[1, 1, ..., 0, 0]`.
                            let cells: Vec<u8> = got.arena[P..].iter().step_by(size).take(16).copied().collect();
                            assert_eq!((stored, cells), (11, vec![1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0]));
                        }
                    }
                }
                if *n_is_max {
                    continue;
                }
                // Out of the way of the stores, at either end of them, the vector loop runs.
                let stop = if k.flag { 0 } else { 64 };
                for at in [-16, 64 * size as i64] {
                    assert_eq!(refines(&orig, &opt, &[stop, at, 64]), Some(true), "{k:?} {arch} at {at}");
                }
            }
        }
    }
}

/// A random loop over `v` and up to three headers `{pointer, length, scalar}`
/// in one buffer: which fields it reads, in what order, the offsets it
/// indexes with, and where it checks and stores.
fn random_kernel(seed: u64) -> String {
    let mut r = Rng::new(seed);
    let (ty, sh) = *r.pick(&[("i64", 3), ("f64", 3), ("i32", 2), ("f32", 2), ("i16", 1)]);
    let int = ty.starts_with('i');
    let heads = 1 + r.below(3);
    let mut s = String::from("data @arena local data align 16 zero 4096\ndecl @panic_bounds(i64, i64) import\n");
    s.push_str("func @kernel(i64, i64, i64, i64, i64, i64, i64) local {\n");
    s.push_str("block0(v: i64, nv: i64, i0: i64, end: i64, h0: i64, h1: i64, h2: i64):\n");
    writeln!(s, "  sh = iconst.i64 {sh}\n  one = iconst.i64 1\n  jump block1(i0)\nblock1(i: i64):").unwrap();
    // `while i < h.len()`
    if r.chance(1, 4) {
        writeln!(s, "  bound = load.i64 notrap h{}+8\n  go = icmp ult i, bound", r.below(heads)).unwrap();
    } else {
        s.push_str("  go = icmp ult i, end\n");
    }
    s.push_str("  brif go, block2, block99\nblock2:\n");
    let mut block = 2;
    let mut panics = String::new();
    let mut check = |s: &mut String, idx: &str, len: &str| {
        block += 1;
        let (a, b, cc) = if block % 2 == 0 { (idx, len, "ult") } else { (len, idx, "ugt") };
        writeln!(s, "  ok{block} = icmp {cc} {a}, {b}\n  brif ok{block}, block{block}, block{}\nblock{block}:", 100 + block).unwrap();
        writeln!(panics, "block{}: cold\n  call @panic_bounds({idx}, {len})\n  trap {block}", 100 + block).unwrap();
    };
    let mut acc: Option<String> = None;
    let mut mix = |r: &mut Rng, s: &mut String, x: String, k: u64| {
        let Some(a) = acc.take() else {
            acc = Some(x);
            return;
        };
        let op = if int { *r.pick(&["iadd", "isub", "imul", "bxor"]) } else { *r.pick(&["fadd", "fsub", "fmul"]) };
        writeln!(s, "  acc{k} = {op} {a}, {x}").unwrap();
        acc = Some(format!("acc{k}"));
    };
    let reads = 1 + r.below(3);
    for k in 0..reads {
        let h = r.below(heads);
        if r.chance(1, 12) {
            // A store in front of a header's loads.
            writeln!(s, "  eo{k} = ishl i, sh\n  ep{k} = iadd v, eo{k}\n  ez{k} = load.{ty} notrap ep{k}\n  store notrap ez{k}, ep{k}").unwrap();
        }
        let fields = [format!("  p{k} = load.i64 notrap h{h}\n"), format!("  n{k} = load.i64 notrap h{h}+8\n")];
        let first = r.below(2) as usize;
        s.push_str(&fields[first]);
        s.push_str(&fields[1 - first]);
        let idx = match r.below(7) as i64 - 3 {
            0 => "i".to_string(),
            c => {
                writeln!(s, "  c{k} = iconst.i64 {c}\n  i{k}x = iadd i, c{k}").unwrap();
                format!("i{k}x")
            }
        };
        check(&mut s, &idx, &format!("n{k}"));
        writeln!(s, "  o{k} = ishl {idx}, sh\n  a{k} = iadd p{k}, o{k}\n  x{k} = load.{ty} notrap a{k}").unwrap();
        mix(&mut r, &mut s, format!("x{k}"), 2 * k);
        if r.chance(1, 3) {
            writeln!(s, "  s{k} = load.{ty} notrap h{h}+16").unwrap();
            mix(&mut r, &mut s, format!("s{k}"), 2 * k + 1);
        }
    }
    // `v` by itself, or behind a header too.
    let (v, nv) = if r.chance(1, 3) {
        let h = r.below(heads);
        writeln!(s, "  vp = load.i64 notrap h{h}\n  vn = load.i64 notrap h{h}+8").unwrap();
        ("vp", "vn")
    } else {
        ("v", "nv")
    };
    check(&mut s, "i", nv);
    writeln!(s, "  vo = ishl i, sh\n  va = iadd {v}, vo").unwrap();
    if r.chance(1, 2) {
        writeln!(s, "  old = load.{ty} notrap va").unwrap();
        mix(&mut r, &mut s, "old".into(), 90);
    }
    writeln!(s, "  store notrap {}, va\n  next = iadd i, one\n  jump block1(next)", acc.unwrap()).unwrap();
    writeln!(s, "block99:\n  return\n{panics}}}").unwrap();
    // drive(v, nv, i0, end, [header, pointer, length] * 3)
    let cells = 4096 >> sh;
    let conv = match ty {
        "i64" => "  x = iadd b, one\n".to_string(),
        "f64" | "f32" => format!("  b8 = trunc.i8 b\n  x = stof.{ty} b8\n"),
        t => format!("  x = trunc.{t} b\n"),
    };
    s.push_str("func @drive(i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64) export {\n");
    s.push_str("block0(dv: i64, nv: i64, i0: i64, end: i64, h0: i64, p0: i64, n0: i64, h1: i64, p1: i64, n1: i64, h2: i64, p2: i64, n2: i64):\n");
    write!(
        s,
        "  arena = symbol_addr @arena\n  zero = iconst.i64 0\n  one = iconst.i64 1\n  sh = iconst.i64 {sh}\n  cells = iconst.i64 {cells}\n  jump block1(zero)\n\
         block1(i: i64):\n  go = icmp ult i, cells\n  brif go, block2, block3\n\
         block2:\n  k = iconst.i64 11\n  seven = iconst.i64 7\n  a = imul i, k\n  b = band a, seven\n{conv}  off = ishl i, sh\n  p = iadd arena, off\n  store x, p\n  ni = iadd i, one\n  jump block1(ni)\n\
         block3:\n  v = iadd arena, dv\n"
    )
    .unwrap();
    for k in 0..3 {
        // A header below the buffer is one nothing may read.
        let (b, o) = (10 + 2 * k, 11 + 2 * k);
        write!(
            s,
            "  bad{k} = icmp slt h{k}, zero\n  brif bad{k}, block{o}(h{k}), block{b}\n\
             block{b}:\n  ha{k} = iadd arena, h{k}\n  pa{k} = iadd arena, p{k}\n  store pa{k}, ha{k}\n  store n{k}, ha{k}+8\n  jump block{o}(ha{k})\n\
             block{o}(q{k}: i64):\n"
        )
        .unwrap();
    }
    s.push_str("  call @kernel(v, nv, i0, end, q0, q1, q2)\n  return\n}\n");
    s
}

fn random_args(r: &mut Rng) -> Vec<i64> {
    // Lengths no buffer has, one time in six: the loop is defined if a store overwrites one in time.
    let huge = r.chance(1, 6);
    let len = |r: &mut Rng| if huge { *r.pick(&[-1, i64::MAX, 1 << 61, 1 << 62]) } else { *r.pick(&[0, 1, 2, 5, 9, 16, 17, 33, 40, 64, 64, 64, 64]) };
    // Three buffers in the middle, the headers apart from them or across.
    let place = |r: &mut Rng| 1024 + 8 * r.below(192) as i64;
    let mut a = vec![place(r), len(r), r.below(5) as i64, *r.pick(&[0, 3, 4, 8, 13, 24, 31, 60])];
    for k in 0..3 {
        let header = match r.below(8) {
            0 => -64,
            // At an end of `v`, or in it.
            1 => a[0] - 32 + 8 * r.below(8) as i64,
            2 => a[0] + 8 * r.below(40) as i64,
            _ => 8 + 64 * k,
        };
        let pointer = if r.chance(1, 4) { a[0] + 8 * r.below(9) as i64 - 32 } else { place(r) };
        a.extend([header, pointer, len(r)]);
    }
    a
}

/// Returns the kernels vectorized, the defined runs of those, and how many of them ran vectors.
fn fuzz(seeds: std::ops::Range<u64>) -> [usize; 3] {
    let mut seen = [0; 3];
    for seed in seeds {
        let src = random_kernel(seed);
        let after: &[&str] = if seed % 3 == 0 { &["instcombine", "cse", "licm", "dce", "cfg_simplify"] } else { &[] };
        let (orig, opt, changed) = vectorize(&src, ARCHS[(seed % 3) as usize], after);
        if !changed {
            continue;
        }
        seen[0] += 1;
        let mut r = Rng::new(seed ^ 0x1598);
        for _ in 0..40 {
            if let Some(vector) = refines(&orig, &opt, &random_args(&mut r)) {
                seen[1] += 1;
                seen[2] += usize::from(vector);
            }
        }
    }
    seen
}

#[test]
fn fuzz_reloaded_headers() {
    let [kernels, defined, vector] = fuzz(0..300);
    assert!(kernels > 150 && defined > 3000 && vector > 300, "{kernels} kernels, {defined} runs, {vector} with vectors");
}

#[test]
#[ignore]
fn fuzz_reloaded_headers_long() {
    let n: u64 = std::env::var("FORGE_FUZZ_SEEDS").ok().and_then(|s| s.parse().ok()).unwrap_or(5000);
    let start: u64 = std::env::var("FORGE_FUZZ_START").ok().and_then(|s| s.parse().ok()).unwrap_or(100_000);
    let [kernels, defined, vector] = fuzz(start..start + n);
    eprintln!("{kernels} of {n} kernels vectorized, {defined} defined runs, {vector} with vectors");
}
