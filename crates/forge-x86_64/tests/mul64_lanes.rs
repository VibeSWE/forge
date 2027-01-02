//! 64-bit lane products with no 64-bit SIMD multiply (`lower_mul64`): a
//! splat constant `2^k`, `2^k + 1`, `2^k - 1` or `2^64 - 1` is a shift
//! and an add or a subtract, any other constant below `2^32` two
//! `pmuludq`, and everything else three (`Wave29Mul64.lower_correct`).
//! Every case runs in SSE2, AVX and AVX2 code on edge-value lanes and
//! must equal `wrapping_mul` (on x86-64 Linux / macOS a failure to build or
//! run fails the test).

mod common;

use std::fmt::Write as _;
use std::path::Path;
use std::process::Command;

use forge_codegen::{CompiledFunction, Triple};

fn compile(ir: &str) -> CompiledFunction {
    let module = forge_ir::parse::parse_module(ir).unwrap_or_else(|e| panic!("{e}\n{ir}"));
    forge_ir::verify::verify_module(&module).unwrap_or_else(|e| panic!("{e}\n{ir}"));
    let (_, body) = module.defined_funcs().next().unwrap();
    let isa = forge_x86_64::isa(Triple::parse("x86_64-unknown-linux-gnu").unwrap());
    isa.compile_function(&module.decls, body, &mut Default::default()).unwrap_or_else(|e| panic!("{e:?}\n{ir}"))
}

/// `pmuludq` / `vpmuludq` (66 0F F4 or VEX.66.0F F4).
fn pmuludq(f: &CompiledFunction) -> usize {
    let legacy = f.code.windows(3).filter(|w| w == &[0x66, 0x0f, 0xf4]).count();
    let vex2 = f.code.windows(3).filter(|w| w[0] == 0xc5 && w[1] & 0x03 == 0x01 && w[2] == 0xf4).count();
    legacy + vex2
}

/// `imul r64, r/m64` (REX.W 0F AF): the lane-by-lane fallback.
fn scalar_imul(f: &CompiledFunction) -> usize {
    f.code.windows(3).filter(|w| w[0] & 0xf8 == 0x48 && w[1] == 0x0f && w[2] == 0xaf).count()
}

const SALT: [u64; 4] = [0, 0xffff_ffff_0000_0001, 0x8000_0000_8000_0000, 0x0123_4567_89ab_cdef];
const MIX: u64 = 0x0000_0100_0000_01b3;

fn lanes_of(x: u64, lanes: usize) -> Vec<u64> {
    (0..lanes).map(|k| x ^ SALT[k]).collect()
}

fn fold(products: &[u64]) -> u64 {
    products.iter().fold(0u64, |acc, &p| acc.wrapping_mul(MIX) ^ p)
}

/// `f(x, y)`: lane `k` of the left operand is `x ^ SALT[k]`, of the right
/// one the splat constant `c` or, with none, `y ^ SALT[k]`; returns the
/// lanes of the product folded by `fold`.
fn ir(lanes: usize, features: &str, c: Option<u64>, constant_left: bool) -> String {
    ir_op(lanes, features, c, constant_left, "vimul")
}

/// [`ir`] with `op` in place of the multiply.
fn ir_op(lanes: usize, features: &str, c: Option<u64>, constant_left: bool, op: &str) -> String {
    let shape = if lanes == 2 { "i64x2" } else { "i64x4" };
    let attrs = if features.is_empty() { String::new() } else { format!(" target_features \"{features}\"") };
    let salt = |name: &str| {
        if lanes == 2 {
            format!("  {name} = vconst {}, {}\n", SALT[0], SALT[1])
        } else {
            format!("  {name}l = vconst {}, {}\n  {name}h = vconst {}, {}\n  {name} = vconcat {name}l, {name}h\n", SALT[0], SALT[1], SALT[2], SALT[3])
        }
    };
    let mut body = String::new();
    body += &salt("sx");
    writeln!(body, "  xs = splat.{shape} x\n  xv = vbxor.{shape} xs, sx").unwrap();
    match c {
        Some(c) => writeln!(body, "  c = iconst.i64 {}\n  yv = splat.{shape} c", c as i64).unwrap(),
        None => {
            body += &salt("sy");
            writeln!(body, "  ys = splat.{shape} y\n  yv = vbxor.{shape} ys, sy").unwrap();
        }
    }
    if constant_left {
        writeln!(body, "  p = {op}.{shape} yv, xv").unwrap();
    } else {
        writeln!(body, "  p = {op}.{shape} xv, yv").unwrap();
    }
    writeln!(body, "  m = iconst.i64 {}\n  a0 = iconst.i64 0", MIX as i64).unwrap();
    for k in 0..lanes {
        writeln!(body, "  l{k} = extractlane.{shape} p, {k}\n  s{k} = imul a{k}, m\n  a{} = bxor s{k}, l{k}", k + 1).unwrap();
    }
    format!("func @f(i64, i64) -> i64 export{attrs} {{\nblock0(x: i64, y: i64):\n{body}  return a{lanes}\n}}\n")
}

fn probes() -> Vec<u64> {
    let mut v = vec![0, 1, 2, 3, u64::MAX, u64::MAX - 1, 0x8000_0000_0000_0000, 0x7fff_ffff_ffff_ffff, 0x9e37_79b9_7f4a_7c15];
    for k in [16, 31, 32, 33, 48, 63] {
        v.push(1u64 << k);
        v.push((1u64 << k) - 1);
        v.push((1u64 << k).wrapping_add(1));
    }
    v
}

type Runs = Vec<(CompiledFunction, Vec<(u64, u64, u64)>)>;

/// Runs each function (two i64 arguments) on its cases.
fn run(name: &str, funcs: &Runs) {
    let mut asm = String::from(".text\n");
    let mut c = String::from("#include <stdio.h>\n#include <stdint.h>\n");
    let mut main = String::from("int main(void) {\n int bad = 0;\n");
    for (i, (f, cases)) in funcs.iter().enumerate() {
        assert!(f.relocs.is_empty(), "relocations are not linked here");
        let sym = if cfg!(target_os = "macos") { format!("_f{i}") } else { format!("f{i}") };
        let bytes: Vec<_> = common::image(f).iter().map(|b| b.to_string()).collect();
        writeln!(asm, ".globl {sym}\n.p2align 5\n{sym}: .byte {}", bytes.join(",")).unwrap();
        writeln!(c, "uint64_t f{i}(uint64_t, uint64_t);\nstatic const uint64_t t{i}[][3] = {{").unwrap();
        for (x, y, r) in cases {
            writeln!(c, "{{{x}u, {y}u, {r}u}},").unwrap();
        }
        writeln!(c, "}};").unwrap();
        writeln!(
            main,
            " for (int k = 0; k < {}; k++) {{ uint64_t r = f{i}(t{i}[k][0], t{i}[k][1]); if (r != t{i}[k][2]) {{ bad = 1;\n\
             printf(\"f{i}(%llx, %llx) = %llx, not %llx\\n\", (long long)t{i}[k][0], (long long)t{i}[k][1], (long long)r, (long long)t{i}[k][2]); }} }}",
            cases.len()
        )
        .unwrap();
    }
    c += &main;
    c += " if (!bad) puts(\"ok\");\n return bad;\n}\n";
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR"));
    let [s, o, exe] = ["s", "c", "exe"].map(|e| dir.join(format!("x64-mul64-{name}.{e}")));
    std::fs::write(&s, asm).unwrap();
    std::fs::write(&o, c).unwrap();
    let arch: &[&str] = if cfg!(target_os = "macos") {
        &["-arch", "x86_64"]
    } else if cfg!(all(target_os = "linux", target_arch = "x86_64")) {
        &[]
    } else {
        eprintln!("x86-64 programs do not run here: {name} only compiled");
        return;
    };
    #[cfg(target_arch = "x86_64")]
    let avx2 = std::is_x86_feature_detected!("avx2");
    #[cfg(not(target_arch = "x86_64"))]
    let avx2 = false;
    if name.contains("avx") && !avx2 {
        eprintln!("no AVX2 here: {name} only compiled");
        return;
    }
    let built = Command::new("cc").args(arch).arg("-w").arg(&s).arg(&o).arg("-o").arg(&exe).output().expect("cc");
    assert!(built.status.success(), "cc failed: {}\n{}", built.status, String::from_utf8_lossy(&built.stderr));
    let out = Command::new(&exe).output().expect("running the test program");
    let text = String::from_utf8_lossy(&out.stdout);
    assert!(out.status.success() && text == "ok\n", "{}\n{text}{}", out.status, String::from_utf8_lossy(&out.stderr));
    for f in [s, o, exe] {
        let _ = std::fs::remove_file(f);
    }
}

/// `(pmuludq count, constant)` for the plan of each constant.
const CONSTANTS: [(usize, u64); 26] = [
    (0, 1),
    (0, 2),
    (0, 8),
    (0, 1 << 32),
    (0, 1 << 63),
    (0, 3),
    (0, 5),
    (0, 9),
    (0, 17),
    (0, (1 << 32) + 1),
    (0, (1 << 63) + 1),
    (0, 7),
    (0, 15),
    (0, 31),
    (0, 63),
    (0, (1 << 33) - 1),
    (0, (1 << 63) - 1),
    (0, u64::MAX),
    (2, 0),
    (2, 6),
    (2, 0x9e37_79b1),
    (2, 0xffff_fffe),
    (3, 0xffff_ffff_ffff_fffe),
    (3, 0x9e37_79b9_7f4a_7c15),
    (3, (1 << 32) + 3),
    (3, 0x8000_0000_0000_0003),
];

fn cases(lanes: usize, c: Option<u64>) -> Vec<(u64, u64, u64)> {
    let mut out = vec![];
    for x in probes() {
        for y in if c.is_some() { vec![0] } else { probes() } {
            let left = lanes_of(x, lanes);
            let right: Vec<u64> = match c {
                Some(c) => vec![c; lanes],
                None => lanes_of(y, lanes),
            };
            let products: Vec<u64> = left.iter().zip(&right).map(|(a, b)| a.wrapping_mul(*b)).collect();
            out.push((x, y, fold(&products)));
        }
    }
    out
}

fn check_all(lanes: usize, features: &str, name: &str) {
    // The lanes' fold alone, without a multiply: its scalar `imul`s.
    let fold_imuls = scalar_imul(&compile(&ir_op(lanes, features, None, false, "vbxor")));
    let mut runs: Runs = vec![];
    for (muls, c) in CONSTANTS {
        for left in [false, true] {
            let f = compile(&ir(lanes, features, Some(c), left));
            assert_eq!((pmuludq(&f), scalar_imul(&f)), (muls, fold_imuls), "{name} {c:#x}: {:02x?}", f.code);
            runs.push((f, cases(lanes, Some(c))));
        }
    }
    let f = compile(&ir(lanes, features, None, false));
    assert_eq!((pmuludq(&f), scalar_imul(&f)), (3, fold_imuls), "{name} general: {:02x?}", f.code);
    runs.push((f, cases(lanes, None)));
    run(name, &runs);
}

#[test]
fn sse2_lanes_equal_wrapping_mul() {
    check_all(2, "", "sse2");
}

#[test]
fn avx_lanes_equal_wrapping_mul() {
    check_all(2, "avx2", "avx128");
}

#[test]
fn avx2_lanes_equal_wrapping_mul() {
    check_all(4, "avx2", "avx256");
}
