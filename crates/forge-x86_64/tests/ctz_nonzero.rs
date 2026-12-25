//! `ctz` of a value that cannot be zero (known so, or a narrow one with a
//! bit set above it) is one scan with no fix-up: `bsf`, or with BMI1
//! `tzcnt`, which does not wait for the old value of its destination
//! (`docs/proofs/ctz_nonzero_tzcnt.lean`). What it emits, and what the code
//! computes, with garbage above narrow values. A CPU without BMI1 runs
//! `tzcnt` as `bsf`, right here too: the programs run on any x86-64.

use std::fmt::Write as _;
use std::path::Path;
use std::process::Command;

use forge_codegen::{CompiledFunction, Triple};

fn compile(ir: &str) -> CompiledFunction {
    let module = forge_ir::parse::parse_module(ir).unwrap_or_else(|e| panic!("{e}\n{ir}"));
    forge_ir::verify::verify_module(&module).unwrap_or_else(|e| panic!("{e}\n{ir}"));
    let (_, body) = module.defined_funcs().next().unwrap();
    let isa = forge_x86_64::isa(Triple::parse("x86_64-unknown-linux-gnu").unwrap());
    let f = isa.compile_function(&module.decls, body, &mut Default::default()).unwrap_or_else(|e| panic!("{e:?}\n{ir}"));
    assert!(f.relocs.is_empty());
    f
}

/// The `(bsf, tzcnt)` of a function: `0f bc`, after `f3` and maybe a REX.
fn scans(f: &CompiledFunction) -> (usize, usize) {
    let c = &f.code;
    let (mut bsf, mut tzcnt) = (0, 0);
    for i in (0..c.len() - 1).filter(|&i| c[i..i + 2] == [0x0f, 0xbc]) {
        let rex = i > 0 && c[i - 1] & 0xf0 == 0x40;
        match c[..i - usize::from(rex)].last() {
            Some(0xf3) => tzcnt += 1,
            _ => bsf += 1,
        }
    }
    (bsf, tzcnt)
}

/// Runs functions (System V, the argument in rdi, the result in rax) in one
/// program and compares their results. Skipped without a C compiler for the
/// target or a way to run its programs.
fn run(funcs: &[(CompiledFunction, Vec<(u64, u64)>)]) {
    let arch: &[&str] = if cfg!(target_os = "macos") {
        &["-arch", "x86_64"]
    } else if cfg!(all(target_os = "linux", target_arch = "x86_64")) {
        &[]
    } else {
        return;
    };
    let mut asm = String::from(".text\n");
    let mut c = String::from("#include <stdio.h>\n#include <stdint.h>\n");
    let mut main = String::from("int main(void) {\n int bad = 0;\n");
    for (i, (f, cases)) in funcs.iter().enumerate() {
        let sym = if cfg!(target_os = "macos") { format!("_f{i}") } else { format!("f{i}") };
        let bytes: Vec<_> = f.code.iter().map(|b| b.to_string()).collect();
        writeln!(asm, ".globl {sym}\n.p2align 4\n{sym}: .byte {}", bytes.join(",")).unwrap();
        writeln!(c, "uint64_t f{i}(uint64_t);\nstatic const uint64_t t{i}[][2] = {{").unwrap();
        for (x, y) in cases {
            writeln!(c, "{{{x}u, {y}u}},").unwrap();
        }
        writeln!(c, "}};").unwrap();
        writeln!(
            main,
            " for (int k = 0; k < {}; k++) {{ uint64_t y = f{i}(t{i}[k][0]); if (y != t{i}[k][1]) {{ bad = 1;\n\
             printf(\"f{i}(%llx) = %llx, not %llx\\n\", (long long)t{i}[k][0], (long long)y, (long long)t{i}[k][1]); }} }}",
            cases.len()
        )
        .unwrap();
    }
    c += &main;
    c += " if (!bad) puts(\"ok\");\n return bad;\n}\n";
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR"));
    let [s, o, exe] = ["s", "c", "exe"].map(|e| dir.join(format!("x64-ctz-nonzero.{e}")));
    std::fs::write(&s, asm).unwrap();
    std::fs::write(&o, c).unwrap();
    let built = Command::new("cc").args(arch).arg("-w").arg(&s).arg(&o).arg("-o").arg(&exe).output();
    if built.is_ok_and(|b| b.status.success())
        && let Ok(out) = Command::new(&exe).output()
    {
        let text = String::from_utf8_lossy(&out.stdout);
        assert!(out.status.success() && text == "ok\n", "{}\n{text}{}", out.status, String::from_utf8_lossy(&out.stderr));
    } else {
        eprintln!("x86-64 programs do not run here: only compiled");
    }
    for f in [s, o, exe] {
        let _ = std::fs::remove_file(f);
    }
}

#[test]
fn a_scan_that_never_sees_zero_is_a_tzcnt_with_bmi1() {
    let mut xs: Vec<u64> = (0..300).collect();
    for k in 0..64 {
        let b = 1u64 << k;
        xs.extend([b, b | 1 << 63, b.wrapping_neg(), b - 1, b | 0xdead_0000_0000_0000]);
    }
    let mut all = Vec::new();
    for (ty, bits) in [("i8", 8u32), ("i16", 16), ("i32", 32), ("i64", 64)] {
        // `set`: a bit that `bor` sets, so the operand is known nonzero. A
        // narrow type also takes any value, zero included.
        for set in [Some(bits - 1), Some(3), None] {
            if set.is_none() && bits >= 32 {
                continue;
            }
            for bmi1 in [false, true] {
                let features = if bmi1 { " target_features \"bmi1\"" } else { "" };
                let or = set.map_or(0, |b| 1u64 << b);
                let narrow = if bits == 64 { " v = bor n, n".to_string() } else { format!(" v = trunc.{ty} n") };
                let (operand, x) = match set {
                    Some(_) => (format!(" k = iconst.{ty} {}\n x = bor v, k\n", or as i64), "x"),
                    None => (String::new(), "v"),
                };
                let ret = if bits == 64 { " return c".to_string() } else { " r = uext.i64 c\n return r".to_string() };
                let f = compile(&format!(
                    "func @f(i64) -> i64 export{features} {{\nblock0(n: i64):\n{narrow}\n{operand} c = ctz.{ty} {x}\n{ret}\n}}\n"
                ));
                // `rep bsf` is `tzcnt` with BMI1 and `bsf` without: the same on a nonzero operand.
                assert_eq!(scans(&f), (0, 1), "{ty} {set:?}: {:02x?}", f.code);
                let want = |n: u64| u64::from((n | or).trailing_zeros().min(bits));
                all.push((f, xs.iter().map(|&n| (n, want(n))).collect()));
            }
        }
    }
    run(&all);
}
