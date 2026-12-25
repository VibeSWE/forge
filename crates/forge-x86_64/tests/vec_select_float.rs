//! x86-64 float `vselect` lowering: strict comparison-of-its-own-arms
//! becomes one `minps`/`maxps` (`minpd`/`maxpd`), and a select against a
//! zero vector becomes a compare mask plus `andps`. Covers 128-bit and
//! 256-bit, F32 and F64, both arm orders, NaN payloads, zero signs, and
//! the single-use versus reused condition cases.

mod common;

use std::fmt::Write as _;
use std::path::Path;
use std::process::Command;

use forge_codegen::{CompiledFunction, Triple};

fn compile(ir: &str) -> CompiledFunction {
    let m = forge_ir::parse::parse_module(ir).unwrap_or_else(|e| panic!("IR parse failed: {e}\n{ir}"));
    forge_ir::verify::verify_module(&m).unwrap_or_else(|e| panic!("IR verify failed: {e}\n{ir}"));
    let (_, f) = m.defined_funcs().next().expect("no defined function");
    let isa = forge_x86_64::isa(Triple::parse("x86_64-unknown-linux-gnu").unwrap());
    isa.compile_function(&m.decls, f, &mut Default::default()).unwrap_or_else(|e| panic!("{e:?}\n{ir}"))
}

/// Disassembles machine code through clang + objdump (AT&T syntax), when both
/// are available on the host.
fn disasm(tag: &str, code: &[u8]) -> Option<String> {
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR"));
    let s = dir.join(format!("x64-vsf-{tag}.s"));
    let o = dir.join(format!("x64-vsf-{tag}.o"));
    let mut src = String::from(".text\n.globl fn_start\nfn_start:\n");
    for chunk in code.chunks(16) {
        let list = chunk.iter().map(|b| format!("{b:#04x}")).collect::<Vec<_>>().join(", ");
        writeln!(src, "\t.byte {list}").unwrap();
    }
    std::fs::write(&s, &src).ok()?;
    let cc = Command::new("clang")
        .args(["--target=x86_64-unknown-linux-gnu", "-c", "-x", "assembler"])
        .arg(&s)
        .arg("-o")
        .arg(&o)
        .output()
        .ok()?;
    let _ = std::fs::remove_file(&s);
    if !cc.status.success() {
        let _ = std::fs::remove_file(&o);
        return None;
    }
    let mut out = None;
    for tool in ["objdump", "llvm-objdump"] {
        if let Ok(od) = Command::new(tool).args(["-d"]).arg(&o).output()
            && od.status.success()
        {
            out = Some(String::from_utf8_lossy(&od.stdout).to_ascii_lowercase());
            break;
        }
    }
    let _ = std::fs::remove_file(&o);
    out
}

fn is_f64(shape: &str) -> bool {
    shape.starts_with("f64")
}

/// Any float compare pseudo-op (`cmpps`, `vcmpltps`, `cmpeqpd`, ...).
fn has_cmp(asm: &str) -> bool {
    [
        "cmpps", "cmppd", "cmpeqps", "cmpeqpd", "cmpltps", "cmpltpd", "cmpleps", "cmplepd",
        "cmpneqps", "cmpneqpd", "cmpnltps", "cmpnltpd", "cmpnleps", "cmpnlepd", "cmpordps",
        "cmpordpd", "cmpunordps", "cmpunordpd",
    ]
    .iter()
    .any(|m| asm.contains(m))
}

/// Bitwise select logic (`pand*`/`por`/`vpand*`/`vpor`) as whole mnemonics,
/// not the `cmpordps`/`cmpunordps` substring.
fn has_select_logic(asm: &str) -> bool {
    asm.split_whitespace().any(|t| matches!(t, "pand" | "pandn" | "por" | "vpand" | "vpandn" | "vpor"))
}

/// u64 words in one vector: F32x4/F64x2 are 128-bit (2), F32x8/F64x4 256-bit (4).
fn words(shape: &str) -> usize {
    if matches!(shape, "f32x4" | "f64x2") { 2 } else { 4 }
}

/// The same scalar result in every lane, packed into one 64-bit word.
fn splat_word(shape: &str, bits: u64) -> u64 {
    if is_f64(shape) {
        bits
    } else {
        let b = bits as u32;
        u64::from(b) | (u64::from(b) << 32)
    }
}

fn float_grid(f64: bool) -> Vec<u64> {
    if f64 {
        [0.0f64, -0.0, 1.0, -1.0, 20.0, 1e300, -2.5, f64::MIN_POSITIVE / 2.0, f64::INFINITY, f64::NEG_INFINITY]
            .iter()
            .map(|v| v.to_bits())
            .chain([0x7ff8_0000_0000_0000, 0xfff8_0000_0000_0001, 0x7ff0_0000_0000_0001])
            .collect()
    } else {
        [0.0f32, -0.0, 1.0, -1.0, 20.0, 3e38, -2.5, f32::MIN_POSITIVE / 2.0, f32::INFINITY, f32::NEG_INFINITY]
            .iter()
            .map(|v| u64::from(v.to_bits()))
            .chain([0x7fc0_0000, 0xffc0_0001, 0x7f80_0001])
            .collect()
    }
}

/// The ordered/unordered float predicate on raw bits, as the IR `vfcmp`
/// computes it (`x` and `y` are the compared operands).
fn float_cmp(f64: bool, cc: &str, x: u64, y: u64) -> bool {
    if f64 {
        let (x, y) = (f64::from_bits(x), f64::from_bits(y));
        let ord = !x.is_nan() && !y.is_nan();
        match cc {
            "eq" => x == y,
            "ne" => x != y,
            "lt" => x < y,
            "le" => x <= y,
            "gt" => x > y,
            "ge" => x >= y,
            "ord" => ord,
            "uno" => !ord,
            _ => unreachable!(),
        }
    } else {
        let (x, y) = (f32::from_bits(x as u32), f32::from_bits(y as u32));
        let ord = !x.is_nan() && !y.is_nan();
        match cc {
            "eq" => x == y,
            "ne" => x != y,
            "lt" => x < y,
            "le" => x <= y,
            "gt" => x > y,
            "ge" => x >= y,
            "ord" => ord,
            "uno" => !ord,
            _ => unreachable!(),
        }
    }
}

/// `cond ? a : b` in raw bits, as the `vselect` computes it.
fn select_bits(f64: bool, cc: &str, x: u64, y: u64, a: u64, b: u64) -> u64 {
    if float_cmp(f64, cc, x, y) { a } else { b }
}

fn float_prep(shape: &str) -> &'static str {
    if is_f64(shape) {
        "  xf = bitcast.f64 a\n  yf = bitcast.f64 b\n"
    } else {
        "  ai = trunc.i32 a\n  bi = trunc.i32 b\n  xf = bitcast.f32 ai\n  yf = bitcast.f32 bi\n"
    }
}

fn zero_decl(shape: &str) -> &'static str {
    if matches!(shape, "f32x4" | "f64x2") {
        "  z = vconst 0x0, 0x0\n"
    } else {
        "  z0 = vconst 0x0, 0x0\n  z = vconcat z0, z0\n"
    }
}

/// `x < y ? x : y` etc. on splatted scalar inputs, stored to `out`.
fn minmax_ir(shape: &str, cc: &str, a: &str, b: &str, feat: &str) -> String {
    let prep = float_prep(shape);
    format!(
        "func @f(i64, i64, i64) export{feat} {{\nblock0(a: i64, b: i64, out: i64):\n{prep}  x = splat.{shape} xf\n  y = splat.{shape} yf\n  c = vfcmp.{shape} {cc} x, y\n  m = vselect c, {a}, {b}\n  store m, out\n  return\n}}\n"
    )
}

/// `c = vfcmp cc x, rhs; m = vselect c, a, b`, with `z` the zero vector.
fn zero_ir(shape: &str, cc: &str, rhs: &str, a: &str, b: &str, feat: &str) -> String {
    let prep = float_prep(shape);
    let z = zero_decl(shape);
    format!(
        "func @f(i64, i64, i64) export{feat} {{\nblock0(a: i64, b: i64, out: i64):\n{prep}  x = splat.{shape} xf\n  y = splat.{shape} yf\n{z}  c = vfcmp.{shape} {cc} x, {rhs}\n  m = vselect c, {a}, {b}\n  store m, out\n  return\n}}\n"
    )
}

/// The audio clamp: NaN -> 0, then clamp to [-1, 1], in vector form.
fn clamp_ir(shape: &str, feat: &str) -> String {
    let prep = float_prep(shape);
    let z = zero_decl(shape);
    format!(
        "func @f(i64, i64, i64) export{feat} {{\nblock0(a: i64, b: i64, out: i64):\n{prep}  x = splat.{shape} xf\n  y = splat.{shape} yf\n{z}  lof = fconst.f32 0xbf800000\n  lo = splat.{shape} lof\n  hif = fconst.f32 0x3f800000\n  hi = splat.{shape} hif\n  nan = vfcmp.{shape} ne x, x\n  xz = vselect nan, z, x\n  c1 = vfcmp.{shape} lt xz, lo\n  t = vselect c1, lo, xz\n  c2 = vfcmp.{shape} gt t, hi\n  r = vselect c2, hi, t\n  store r, out\n  return\n}}\n"
    )
}

type SplatTest = (CompiledFunction, &'static str, Vec<(u64, u64, u64)>);

/// Runs test functions `(x_bits, y_bits, out_ptr)` under the host's x86-64
/// execution (native Linux x86-64, or Rosetta via `cc -arch x86_64` on macOS)
/// and checks every output word against the splatted expected scalar.
fn run_splat(name: &str, funcs: &[SplatTest]) {
    let mut asm = String::from(".text\n");
    let mut c = String::from("#include <stdio.h>\n#include <stdint.h>\n");
    let mut main = String::from("int main(void) {\n int bad = 0;\n");
    for (i, (f, shape, cases)) in funcs.iter().enumerate() {
        let sym = if cfg!(target_os = "macos") { format!("_f{i}") } else { format!("f{i}") };
        let bytes: Vec<_> = common::image(f).iter().map(|b| b.to_string()).collect();
        writeln!(asm, ".globl {sym}\n.p2align 4\n{sym}: .byte {}", bytes.join(",")).unwrap();
        writeln!(c, "extern void f{i}(uint64_t, uint64_t, uint64_t *);").unwrap();
        writeln!(c, "static const uint64_t t{i}[][3] = {{").unwrap();
        for &(x, y, want) in cases {
            writeln!(c, "{{{x}ull, {y}ull, {want}ull}},").unwrap();
        }
        writeln!(c, "}};").unwrap();
        writeln!(main, " for (int k = 0; k < {}; k++) {{ uint64_t out[4] = {{0}}; f{i}(t{i}[k][0], t{i}[k][1], out);", cases.len()).unwrap();
        for w in 0..words(shape) {
            writeln!(main, "  if (out[{w}] != t{i}[k][2]) {{ bad = 1; printf(\"f{i} case %d word {w} = %llx, want %llx\\n\", k, (long long)out[{w}], (long long)t{i}[k][2]); break; }}").unwrap();
        }
        writeln!(main, " }}").unwrap();
    }
    c += &main;
    c += " if (!bad) puts(\"ok\");\n return bad;\n}\n";
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR"));
    let [s, src, exe] = ["s", "c", "exe"].map(|e| dir.join(format!("x64-vsf-{name}.{e}")));
    std::fs::write(&s, asm).unwrap();
    std::fs::write(&src, c).unwrap();
    let arch: &[&str] = if cfg!(target_os = "macos") {
        &["-arch", "x86_64"]
    } else if cfg!(all(target_os = "linux", target_arch = "x86_64")) {
        &[]
    } else {
        return;
    };
    let built = Command::new("cc").args(arch).arg("-w").arg(&s).arg(&src).arg("-o").arg(&exe).output();
    if built.is_ok_and(|b| b.status.success())
        && let Ok(out) = Command::new(&exe).output()
    {
        let text = String::from_utf8_lossy(&out.stdout);
        assert!(out.status.success() && text == "ok\n", "{}\n{text}{}", out.status, String::from_utf8_lossy(&out.stderr));
    } else {
        eprintln!("x86-64 programs do not run here: {name} only compiled");
    }
    for f in [s, src, exe] {
        let _ = std::fs::remove_file(f);
    }
}

#[test]
fn vector_strict_min_max_selects_fuse() {
    let mut funcs = Vec::new();
    for (shape, feat) in [
        ("f32x4", ""),
        ("f32x4", " target_features \"avx\""),
        ("f64x2", ""),
        ("f64x2", " target_features \"avx\""),
        ("f32x8", " target_features \"avx2\""),
        ("f64x4", " target_features \"avx2\""),
    ] {
        let f64 = is_f64(shape);
        let grid = float_grid(f64);
        for cc in ["lt", "gt"] {
            for swap in [false, true] {
                let (a, b) = if swap { ("y", "x") } else { ("x", "y") };
                let f = compile(&minmax_ir(shape, cc, a, b, feat));
                let want_max = (cc == "gt") != swap;
                if let Some(asm) = disasm(&format!("minmax-{shape}-{cc}-{swap}"), &f.code) {
                    let (min, max) = if f64 { ("minpd", "maxpd") } else { ("minps", "maxps") };
                    let (want, other) = if want_max { (max, min) } else { (min, max) };
                    assert!(asm.contains(want), "{shape} {cc} swap={swap}: expected {want} in:\n{asm}");
                    assert!(!asm.contains(other), "{shape} {cc} swap={swap}: unexpected {other} in:\n{asm}");
                    assert!(!has_cmp(&asm), "{shape} {cc} swap={swap}: comparison was not folded:\n{asm}");
                    assert!(!has_select_logic(&asm), "{shape} {cc} swap={swap}: select expanded:\n{asm}");
                }
                let mut cases = Vec::new();
                for &x in &grid {
                    for &y in &grid {
                        let (va, vb) = if swap { (y, x) } else { (x, y) };
                        let want = select_bits(f64, cc, x, y, va, vb);
                        cases.push((x, y, splat_word(shape, want)));
                    }
                }
                funcs.push((f, shape, cases));
            }
        }
    }
    // The 256-bit float ops are AVX1; an `avx`-only function must not pick up
    // AVX2-only integer encodings (the old select expansion used `vpand*`).
    for shape in ["f32x8", "f64x4"] {
        let f = compile(&minmax_ir(shape, "lt", "x", "y", " target_features \"avx\""));
        if let Some(asm) = disasm(&format!("minmax-avx1-{shape}"), &f.code) {
            let min = if is_f64(shape) { "minpd" } else { "minps" };
            assert!(asm.contains(&format!("v{min}")), "{shape} avx-only: expected v{min} in:\n{asm}");
            assert!(!has_select_logic(&asm), "{shape} avx-only: select expanded:\n{asm}");
        }
    }
    run_splat("vec-minmax", &funcs);
}

#[test]
fn vector_zero_arm_selects_use_cmp_mask_and_and() {
    let mut funcs = Vec::new();
    for (shape, feat) in [
        ("f32x4", ""),
        ("f32x4", " target_features \"avx\""),
        ("f64x2", ""),
        ("f64x2", " target_features \"avx\""),
        ("f32x8", " target_features \"avx2\""),
        ("f64x4", " target_features \"avx2\""),
    ] {
        let f64 = is_f64(shape);
        let grid = float_grid(f64);
        // (cc, rhs, arms, zero_is_a, uses_second_input)
        let variants: &[(&str, &str, &str, &str, &str, bool, bool)] = &[
            ("ne_z_x", "ne", "x", "z", "x", true, false),
            ("eq_x_z", "eq", "x", "x", "z", false, false),
            ("ord_x_z", "ord", "x", "x", "z", false, false),
            ("uno_z_x", "uno", "x", "z", "x", true, false),
            ("ne_x_z", "ne", "x", "x", "z", false, false),
            ("ord_z_x", "ord", "x", "z", "x", true, false),
            ("gt_x_z", "gt", "y", "x", "z", false, true),
        ];
        for &(name, cc, rhs, a, b, zero_a, uses_y) in variants {
            let f = compile(&zero_ir(shape, cc, rhs, a, b, feat));
            if let Some(asm) = disasm(&format!("zero-{shape}-{name}"), &f.code) {
                let (cmp, and) = if f64 { ("cmppd", "andps") } else { ("cmpps", "andps") };
                assert!(has_cmp(&asm), "{shape} {name}: expected {cmp} in:\n{asm}");
                assert!(asm.contains(and), "{shape} {name}: expected {and} in:\n{asm}");
                assert!(!has_select_logic(&asm), "{shape} {name}: select expanded:\n{asm}");
                assert!(!asm.contains("blend"), "{shape} {name}: unexpected blend:\n{asm}");
            }
            let mut cases = Vec::new();
            if uses_y {
                for &x in &grid {
                    for &y in &grid {
                        let want = select_bits(f64, cc, x, y, x, 0);
                        cases.push((x, y, splat_word(shape, want)));
                    }
                }
            } else {
                for &x in &grid {
                    let (va, vb) = if zero_a { (0, x) } else { (x, 0) };
                    let want = select_bits(f64, cc, x, x, va, vb);
                    cases.push((x, 0, splat_word(shape, want)));
                }
            }
            funcs.push((f, shape, cases));
        }
    }
    run_splat("vec-zero", &funcs);
}

#[test]
fn vector_clamp_lowers_to_llvm_sequence_and_matches_scalar() {
    let mut funcs = Vec::new();
    for (shape, feat) in [("f32x4", ""), ("f32x8", " target_features \"avx2\"")] {
        let grid = float_grid(false);
        let f = compile(&clamp_ir(shape, feat));
        if let Some(asm) = disasm(&format!("clamp-{shape}"), &f.code) {
            for want in ["minps", "maxps", "andps"] {
                assert!(asm.contains(want), "{shape}: expected {want} in:\n{asm}");
            }
            assert!(has_cmp(&asm), "{shape}: expected a compare mask in:\n{asm}");
            assert!(!has_select_logic(&asm), "{shape}: select expanded:\n{asm}");
            assert!(!asm.contains("blend"), "{shape}: unexpected blend:\n{asm}");
        }
        let mut cases = Vec::new();
        for &x in &grid {
            let xv = f32::from_bits(x as u32);
            let want = if xv.is_nan() { 0.0f32.to_bits() } else { xv.clamp(-1.0, 1.0).to_bits() };
            cases.push((x, 0, splat_word(shape, u64::from(want))));
        }
        funcs.push((f, shape, cases));
    }
    run_splat("vec-clamp", &funcs);
}

#[test]
fn reused_comparison_is_not_fused_into_min_max() {
    // The mask has a second use, so `fusable` must refuse: the comparison is
    // materialized and the select keeps its generic lowering.
    let ir = "func @f(i64, i64, i64) export target_features \"avx2\" {\nblock0(a: i64, b: i64, out: i64):\n  ai = trunc.i32 a\n  bi = trunc.i32 b\n  xf = bitcast.f32 ai\n  yf = bitcast.f32 bi\n  x = splat.f32x8 xf\n  y = splat.f32x8 yf\n  c = vfcmp.f32x8 lt x, y\n  m = vselect c, x, y\n  store m, out\n  store c, out+32\n  return\n}\n";
    let f = compile(ir);
    if let Some(asm) = disasm("reused-cmp", &f.code) {
        assert!(has_cmp(&asm), "reused mask must still be computed:\n{asm}");
        assert!(has_select_logic(&asm), "unfused select should keep its mask logic:\n{asm}");
    }
}
