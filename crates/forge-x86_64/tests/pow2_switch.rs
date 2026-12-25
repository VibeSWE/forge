//! A switch whose keys are powers of two goes on their exponents: a table
//! or a bitmap, not a tree of compares. On `1 << n`, on `n` modulo the
//! width; on another value with six keys or more, on its trailing zeros
//! (`bsf`, baseline x86-64) when it has a single bit set. What it emits,
//! and what the code computes: run (under Rosetta on an Apple host) against
//! a model, with counts past the width, values of no or several bits and
//! garbage above narrow selectors.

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
    let f = isa.compile_function(&module.decls, body, &mut Default::default()).unwrap_or_else(|e| panic!("{e:?}\n{ir}"));
    assert!(f.relocs.is_empty());
    f
}

fn has(code: &[u8], bytes: &[u8]) -> bool {
    code.windows(bytes.len()).any(|w| w == bytes)
}

/// `bsf` (`0f bc` without the `f3` of `tzcnt`).
fn bsfs(f: &CompiledFunction) -> usize {
    (1..f.code.len()).filter(|&i| f.code[i - 1] == 0x0f && f.code[i] == 0xbc && f.code[i.saturating_sub(3)..i - 1].iter().all(|&b| b != 0xf3)).count()
}

/// `and r32, imm8` with this mask.
fn has_and_mask(f: &CompiledFunction, mask: u8) -> bool {
    f.code.windows(3).any(|w| w[0] == 0x83 && w[1] & 0xf8 == 0xe0 && w[2] == mask)
}

/// A jump table (an indirect jump) or a bit test: no tree of compares.
fn dispatches(f: &CompiledFunction) -> bool {
    f.code.windows(2).any(|w| w[0] == 0xff && w[1] & 0xf8 == 0xe0) || has(&f.code, &[0x0f, 0xa3])
}

/// Conditional jumps (`7x rel8` / `0f 8x rel32`), roughly: the opcode
/// bytes, which immediates and displacements may also contain.
fn cond_branches(f: &CompiledFunction) -> usize {
    f.code.windows(2).filter(|w| w[0] == 0x0f && w[1] & 0xf0 == 0x80).count()
}

type Runs = Vec<(CompiledFunction, Vec<(u64, u64)>)>;

/// Runs functions (System V, the integer argument in rdi, an integer
/// result) in one program and compares their results. Quietly skipped
/// without a C compiler for the target or a way to run its programs.
fn run(name: &str, funcs: &Runs) {
    let mut asm = String::from(".text\n");
    let mut c = String::from("#include <stdio.h>\n#include <stdint.h>\n");
    let mut main = String::from("int main(void) {\n int bad = 0;\n");
    for (i, (f, cases)) in funcs.iter().enumerate() {
        let sym = if cfg!(target_os = "macos") { format!("_f{i}") } else { format!("f{i}") };
        let bytes: Vec<_> = common::image(f).iter().map(|b| b.to_string()).collect();
        writeln!(asm, ".globl {sym}\n.p2align 4\n{sym}: .byte {}", bytes.join(",")).unwrap();
        writeln!(c, "uint64_t f{i}(uint64_t, uint64_t);\nstatic const uint64_t t{i}[][2] = {{").unwrap();
        for (x, y) in cases {
            writeln!(c, "{{{x}u, {y}u}},").unwrap();
        }
        writeln!(c, "}};").unwrap();
        writeln!(
            main,
            " for (int k = 0; k < {}; k++) {{ uint64_t y = f{i}(t{i}[k][0], 0x5a5a5a5a5a5a5a5au); if (y != t{i}[k][1]) {{ bad = 1;\n\
             printf(\"f{i}(%llx) = %llx, not %llx\\n\", (long long)t{i}[k][0], (long long)y, (long long)t{i}[k][1]); }} }}",
            cases.len()
        )
        .unwrap();
    }
    c += &main;
    c += " if (!bad) puts(\"ok\");\n return bad;\n}\n";
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR"));
    let [s, o, exe] = ["s", "c", "exe"].map(|e| dir.join(format!("x64-pow2-{name}.{e}")));
    std::fs::write(&s, asm).unwrap();
    std::fs::write(&o, c).unwrap();
    let arch: &[&str] = if cfg!(target_os = "macos") {
        &["-arch", "x86_64"]
    } else if cfg!(all(target_os = "linux", target_arch = "x86_64")) {
        &[]
    } else {
        return;
    };
    let built = Command::new("cc").args(arch).arg("-w").arg(&s).arg(&o).arg("-o").arg(&exe).output();
    if built.is_ok_and(|b| b.status.success())
        && let Ok(out) = Command::new(&exe).output()
    {
        let text = String::from_utf8_lossy(&out.stdout);
        assert!(out.status.success() && text == "ok\n", "{}\n{text}{}", out.status, String::from_utf8_lossy(&out.stderr));
    } else {
        eprintln!("x86-64 programs do not run here: {name} only compiled");
    }
    for f in [s, o, exe] {
        let _ = std::fs::remove_file(f);
    }
}

/// Arms that make observable work (`y ^ y + 100 * arm`), so that the
/// switch is not a lookup of constants. `sel` makes the selector `s`
/// from `n: i64`; case `i` takes arm `i + 1`, the default arm 99 (or a
/// trap).
fn ir(sel: &str, keys: &[u64], trap_default: bool) -> String {
    let list: Vec<_> = keys.iter().enumerate().map(|(i, k)| format!("{k}: block{}", i + 2)).collect();
    let mut ir = format!(
        "{}func @f(i64, i64) -> i64 export {{\nblock0(n: i64, y: i64):\n{sel}\n switch s, block1 [{}]\n",
        if trap_default { "unreachable_traps\n" } else { "" },
        list.join(", ")
    );
    if trap_default {
        ir += "block1:\n trap 1\n";
    } else {
        ir += "block1:\n k1 = iconst.i64 9900\n z1 = bxor y, y\n r1 = iadd z1, k1\n return r1\n";
    }
    for i in 0..keys.len() {
        let a = i + 2;
        writeln!(ir, "block{a}:\n k{a} = iconst.i64 {}\n z{a} = bxor y, y\n r{a} = iadd z{a}, k{a}\n return r{a}", (i + 1) * 100).unwrap();
    }
    ir + "}\n"
}

fn want(keys: &[u64], s: u64) -> u64 {
    keys.iter().position(|&k| k == s).map_or(9900, |i| (i as u64 + 1) * 100)
}

fn mask(bits: u32) -> u64 {
    u64::MAX >> (64 - bits)
}

/// Counts and values around every bit, with garbage above narrow types.
fn probes() -> Vec<u64> {
    let mut xs: Vec<u64> = (0..300).collect();
    for k in 0..64 {
        let b = 1u64 << k;
        xs.extend([b, b | 1, b | 1 << 63, b.wrapping_neg(), b - 1, b | 0xdead_0000_0000_0000, b | 0xbeef_0000_0000_0000 >> 8]);
    }
    xs.extend([u64::MAX, 0xdead_beef_5a5a_a5a5, 1 << 40, 0xffff_ff1f, 0xffff_ff00, 0xffff_0000]);
    xs.sort_unstable();
    xs.dedup();
    xs
}

const TYPES: [(&str, u32); 4] = [("i8", 8), ("i16", 16), ("i32", 32), ("i64", 64)];

fn trunc(ty: &str, v: &str, out: &str) -> String {
    if ty == "i64" { format!(" {out} = bor {v}, {v}") } else { format!(" {out} = trunc.{ty} {v}") }
}

#[test]
fn a_switch_on_one_shifted_left_dispatches_on_the_count() {
    let mut all = Runs::new();
    for (ty, bits) in TYPES {
        for keys in [
            (0..bits.min(9)).map(|k| 1u64 << k).collect::<Vec<_>>(),
            (0..bits.min(9)).rev().map(|k| 1u64 << k).collect(),
            ((bits - 6)..bits).map(|k| 1u64 << k).collect(),
            // Duplicates (the first wins) and a key outside the type.
            vec![1 << 5, 2, 8, 2, 4, 1 << 5, 1],
        ] {
            let mut keys = keys;
            if bits < 64 {
                keys.push(1 << bits);
            }
            let sel = format!("{}\n one = iconst.{ty} 1\n s = ishl one, c", trunc(ty, "n", "c"));
            let f = compile(&ir(&sel, &keys, false));
            assert!(has_and_mask(&f, bits as u8 - 1) && dispatches(&f) && bsfs(&f) == 0, "{ty} {keys:x?}: {:02x?}", f.code);
            let runs = probes().into_iter().map(|n| (n, want(&keys, 1u64 << (n % u64::from(bits))))).collect();
            all.push((f, runs));
        }
    }
    run("count", &all);
}

#[test]
fn many_power_of_two_keys_dispatch_on_trailing_zeros() {
    let mut all = Runs::new();
    for (ty, bits) in TYPES {
        let top = bits - 1;
        for keys in [
            (0..bits.min(18)).map(|k| 1u64 << k).collect::<Vec<_>>(),
            ((bits - 6)..bits).map(|k| 1u64 << k).collect(),
            vec![1 << top, 1 << (top - 1), 1 << (top - 3), 1 << (top - 4), 1 << (top - 5), 1 << (top - 6)],
            (1..7).map(|k| 1u64 << k).collect(),
        ] {
            let f = compile(&ir(&trunc(ty, "n", "s"), &keys, false));
            assert!(bsfs(&f) == 1 && dispatches(&f), "{ty} {keys:x?}: {:02x?}", f.code);
            assert!(cond_branches(&f) <= 3, "{ty} {keys:x?}: {:02x?}", f.code);
            let runs = probes().into_iter().map(|x| (x, want(&keys, x & mask(bits)))).collect();
            all.push((f, runs));
        }
    }
    run("ctz", &all);
}

#[test]
fn bit_31_and_bit_63_select_their_arms() {
    let mut all = Runs::new();
    for (ty, bits, keys) in [
        ("i32", 32, (26..32).map(|k| 1u64 << k).collect::<Vec<_>>()),
        ("i64", 64, (58..64).map(|k| 1u64 << k).collect()),
        ("i64", 64, (27..33).map(|k| 1u64 << k).collect()),
    ] {
        let f = compile(&ir(&trunc(ty, "n", "s"), &keys, false));
        assert_eq!(bsfs(&f), 1, "{ty} {keys:x?}: {:02x?}", f.code);
        let mut xs = probes();
        xs.extend([1 << 31, 1 << 63, 3 << 30, 3 << 62, 1 << 32 | 1 << 31]);
        all.push((f, xs.into_iter().map(|x| (x, want(&keys, x & mask(bits)))).collect()));
    }
    run("top", &all);
}

#[test]
fn arms_with_block_arguments() {
    // Two keys share a join block with different arguments; the default
    // passes one too.
    let mut all = Runs::new();
    for (ty, bits) in TYPES {
        let keys: Vec<u64> = (0..7.min(bits)).map(|k| 1u64 << k).collect();
        let src = format!(
            "func @f(i64, i64) -> i64 export {{
block0(n: i64, y: i64):
{}
 a = iconst.i64 7
 b = iconst.i64 11
 d = iconst.i64 13
 switch s, block9(d) [{}]
block9(v: i64):
 z = bxor y, y
 r = iadd z, v
 return r
block2:
 k2 = iconst.i64 200
 z2 = bxor y, y
 r2 = iadd z2, k2
 return r2
}}
",
            trunc(ty, "n", "s"),
            keys.iter().enumerate().map(|(i, k)| match i % 3 {
                0 => format!("{k}: block9(a)"),
                1 => format!("{k}: block9(b)"),
                _ => format!("{k}: block2"),
            }).collect::<Vec<_>>().join(", ")
        );
        let f = compile(&src);
        assert_eq!(bsfs(&f), 1, "{ty}: {:02x?}", f.code);
        let runs = probes()
            .into_iter()
            .map(|x| {
                let s = x & mask(bits);
                let y = keys.iter().position(|&k| k == s).map_or(13, |i| [7, 11, 200][i % 3]);
                (x, y)
            })
            .collect();
        all.push((f, runs));
    }
    run("args", &all);
}

#[test]
fn few_or_mixed_keys_keep_their_switch() {
    // Five powers of two: compares, not the single-bit test.
    let keys = [1, 2, 4, 8, 16];
    let f = compile(&ir(&trunc("i32", "n", "s"), &keys, false));
    assert_eq!(bsfs(&f), 0, "{:02x?}", f.code);
    // A key that is no power of two.
    let keys = [1, 2, 4, 8, 16, 32, 64, 24];
    let g = compile(&ir(&trunc("i32", "n", "s"), &keys, false));
    assert_eq!(bsfs(&g), 0, "{:02x?}", g.code);
    // Exponents too far apart for a table.
    let keys = [1, 1 << 30, 1 << 62];
    let sel = " c = bor n, n\n one = iconst.i64 1\n s = ishl one, c";
    let h = compile(&ir(sel, &keys, false));
    assert!(!has_and_mask(&h, 63), "{:02x?}", h.code);
    let runs = |keys: &[u64]| probes().into_iter().map(|x| (x, want(keys, x & mask(32)))).collect();
    run("keep", &vec![(f, runs(&[1, 2, 4, 8, 16])), (g, runs(&[1, 2, 4, 8, 16, 32, 64, 24]))]);
}

#[test]
fn an_exhaustive_switch_on_powers_of_two_is_a_bare_bsf() {
    let mut all = Runs::new();
    for (ty, bits) in TYPES {
        let keys: Vec<u64> = (0..8.min(bits)).map(|k| 1u64 << k).collect();
        let f = compile(&ir(&trunc(ty, "n", "s"), &keys, true));
        assert_eq!(bsfs(&f), 1, "{ty}: {:02x?}", f.code);
        // No `cmov` and no range check: only valid keys come here.
        assert!(!f.code.windows(2).any(|w| w[0] == 0x0f && w[1] & 0xf0 == 0x40), "{ty}: {:02x?}", f.code);
        assert_eq!(cond_branches(&f), 0, "{ty}: {:02x?}", f.code);
        let runs = keys.iter().enumerate().map(|(i, &k)| (k | (0xdead_beef_0000_0000u64 << bits.min(63)) & !mask(bits) | k, (i as u64 + 1) * 100)).collect();
        all.push((f, runs));
    }
    run("exhaustive", &all);
}

/// With BMI1 a `ctz` of a nonzero value is a `tzcnt`, but the scan of a
/// switch stays a `bsf`: its ZF is read, and `tzcnt` sets ZF for 1 (which
/// would go to the default) and not for 0.
#[test]
fn bmi1_keeps_the_bsf_of_a_switch() {
    let mut all = Runs::new();
    for (ty, bits) in TYPES {
        let keys: Vec<u64> = (0..8).map(|k| 1u64 << k).collect();
        for trap_default in [false, true] {
            let src = ir(&trunc(ty, "n", "s"), &keys, trap_default).replace(" export {", " export target_features \"bmi1\" {");
            assert!(src.contains("bmi1"));
            let f = compile(&src);
            assert_eq!(bsfs(&f), 1, "{ty}: {:02x?}", f.code);
            let runs = if trap_default {
                keys.iter().map(|&k| (k, want(&keys, k))).collect()
            } else {
                probes().into_iter().map(|x| (x, want(&keys, x & mask(bits)))).collect()
            };
            all.push((f, runs));
        }
    }
    run("bmi1", &all);
}
