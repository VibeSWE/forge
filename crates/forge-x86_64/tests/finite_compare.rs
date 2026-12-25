//! `abs(x) < inf` with AVX2 is an integer test of the exponent when `x` is a
//! parameter or loaded. The functions run on both zeros, subnormals, the
//! largest finite values, both infinities and NaNs of every kind (on x86-64
//! Linux / macOS a failure to build or run fails the test), next to the
//! `ucomis` form that code without AVX2 keeps.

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

/// One floating type: its name in the IR and in C, the bits of infinity and
/// the immediate its integer test compares with.
struct Float {
    ir: &'static str,
    c: &'static str,
    bits: u32,
    inf: u64,
    limit: u32,
}

const FLOATS: [Float; 2] = [
    Float { ir: "f32", c: "float", bits: 32, inf: 0x7f80_0000, limit: 0xff00_0000 },
    Float { ir: "f64", c: "double", bits: 64, inf: 0x7ff0_0000_0000_0000, limit: 0xffe0_0000 },
];

/// Bit patterns of both signs around every limit of the encoding.
fn probes(t: &Float) -> Vec<u64> {
    let (sign, inf) = (1u64 << (t.bits - 1), t.inf);
    let quiet = inf | inf >> 1 & !inf;
    let first_normal = 1u64 << if t.bits == 32 { 23 } else { 52 };
    let one = inf >> 1 & inf;
    let mut v = vec![
        0,
        1,
        first_normal - 1,
        first_normal,
        one,
        // The largest finite value, and values that share its high half.
        inf - 1,
        inf - first_normal,
        inf,
        // NaNs: signalling with the smallest and the largest payload, quiet
        // with none and with all of it.
        inf + 1,
        quiet - 1,
        quiet,
        sign - 1,
    ];
    if t.bits == 64 {
        // Only one half of the payload is set.
        v.extend([0xffff_ffff, inf - (1 << 32), inf | 0xffff_ffff, inf | 0x8000_0000, inf | 1 << 32]);
    }
    let negative: Vec<u64> = v.iter().map(|x| x | sign).collect();
    v.extend(negative);
    v
}

/// What the function must return: Rust's comparison, which has to agree with
/// the encoding (an exponent of all ones is an infinity or a NaN).
fn finite(t: &Float, x: u64) -> bool {
    let r = if t.bits == 32 { f32::from_bits(x as u32).abs() < f32::INFINITY } else { f64::from_bits(x).abs() < f64::INFINITY };
    assert_eq!(r, x & t.inf != t.inf, "{x:#x}");
    r
}

/// Functions of a pointer to `x` and `x` itself: `(name, IR, negated)`.
fn functions(t: &Float, features: &str) -> Vec<(String, String, bool)> {
    let (ty, inf) = (t.ir, t.inf);
    let mut out = vec![];
    for (order, cmp) in [("lt", "fcmp lt abs, inf"), ("gt", "fcmp gt inf, abs")] {
        for (from, load) in [("param", ""), ("load", "  y = load.TY p\n")] {
            let x = if load.is_empty() { "x" } else { "y" };
            let head = format!(
                "func @f(i64, TY) -> i8 export{features} {{\nblock0(p: i64, x: TY):\n{load}  abs = fabs.TY {x}\n  inf = fconst.TY {inf:#x}\n  cmp = {cmp}\n"
            );
            let arms = |a: u8, b: u8| format!("  brif cmp, block1, block2\nblock1:\n  a = iconst.i8 {a}\n  return a\nblock2:\n  b = iconst.i8 {b}\n  return b\n}}\n");
            for (form, tail, negated) in [
                ("value", "  return cmp\n}\n".to_string(), false),
                ("not", "  o = iconst.i8 1\n  n = bxor cmp, o\n  return n\n}\n".to_string(), true),
                ("branch", arms(1, 0), false),
                ("branch-not", arms(0, 1), true),
            ] {
                out.push((format!("{ty} {order} {from} {form}"), format!("{head}{tail}").replace("TY", ty), negated));
            }
        }
    }
    out
}

#[test]
fn finite_compares_run_on_every_kind_of_value() {
    let mut asm = String::from(".text\n");
    let mut c = String::from("#include <stdio.h>\n#include <stdint.h>\n#include <string.h>\n");
    let mut main = String::from("int main(void) {\n int bad = 0;\n if (!__builtin_cpu_supports(\"avx2\")) { puts(\"no avx2\"); return 0; }\n");
    let mut n = 0;
    for t in &FLOATS {
        let xs = probes(t);
        let rows: Vec<_> = xs.iter().map(|&x| format!("{{{x:#x}u, {}}}", u8::from(finite(t, x)))).collect();
        writeln!(c, "static const struct {{ uint{}_t x; int finite; }} {}s[] = {{{}}};", t.bits, t.ir, rows.join(",")).unwrap();
        for features in [" target_features \"avx2\"", ""] {
            for (name, ir, negated) in functions(t, features) {
                let f = compile(&ir);
                assert!(f.relocs.is_empty());
                // The `ucomis` form is not what these run, nor the integer
                // test what the functions without AVX2 do.
                let integer = f.code.windows(4).any(|w| w == t.limit.to_le_bytes());
                assert_eq!(integer, !features.is_empty(), "{name}: {:02x?}", f.code);
                assert!(features.is_empty() || f.constants.is_empty(), "{name}: loads a constant");
                let sym = if cfg!(target_os = "macos") { format!("_f{n}") } else { format!("f{n}") };
                let bytes: Vec<_> = common::image(&f).iter().map(|b| b.to_string()).collect();
                writeln!(asm, ".globl {sym}\n.p2align 4\n{sym}: .byte {}", bytes.join(",")).unwrap();
                writeln!(c, "uint8_t f{n}(const void *, {});", t.c).unwrap();
                writeln!(
                    main,
                    " for (unsigned k = 0; k < sizeof {ty}s / sizeof *{ty}s; k++) {{ {c} x; memcpy(&x, &{ty}s[k].x, sizeof x);\n\
                     int r = f{n}(&x, x), want = {ty}s[k].finite ^ {neg};\n\
                     if (r != want) {{ bad = 1; printf(\"{name}{features}: %#llx gives %d, not %d\\n\", (long long){ty}s[k].x, r, want); }} }}",
                    ty = t.ir,
                    c = t.c,
                    neg = u8::from(negated),
                    features = features.replace('"', "'"),
                )
                .unwrap();
                n += 1;
            }
        }
    }
    c += &main;
    c += " if (!bad) puts(\"ok\");\n return bad;\n}\n";
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR"));
    let [s, o, exe] = ["s", "c", "exe"].map(|e| dir.join(format!("x64-finite-compare.{e}")));
    std::fs::write(&s, asm).unwrap();
    std::fs::write(&o, c).unwrap();
    let arch: &[&str] = if cfg!(target_os = "macos") {
        &["-arch", "x86_64"]
    } else if cfg!(all(target_os = "linux", target_arch = "x86_64")) {
        &[]
    } else {
        eprintln!("x86-64 programs do not run here: only compiled");
        return;
    };
    let built = Command::new("cc").args(arch).arg("-w").arg(&s).arg(&o).arg("-o").arg(&exe).output().expect("cc");
    assert!(built.status.success(), "cc failed: {}\n{}", built.status, String::from_utf8_lossy(&built.stderr));
    let out = Command::new(&exe).output().expect("running the test program");
    let text = String::from_utf8_lossy(&out.stdout);
    if out.status.success() && text == "no avx2\n" {
        eprintln!("no AVX2 here: only compiled");
    } else {
        assert!(out.status.success() && text == "ok\n", "{}\n{text}{}", out.status, String::from_utf8_lossy(&out.stderr));
    }
    for f in [s, o, exe] {
        let _ = std::fs::remove_file(f);
    }
}
