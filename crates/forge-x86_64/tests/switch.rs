//! Switch lowering: every selector takes the arm the IR says. The compiled
//! functions run (under Rosetta on an Apple host) where that is possible;
//! their shape is checked everywhere.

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

/// `bt r32, r32` / `bt r64, r64`.
fn has_bt(f: &CompiledFunction) -> bool {
    has(&f.code, &[0x0f, 0xa3])
}

/// The indirect jump of a jump table.
fn has_jump_table(f: &CompiledFunction) -> bool {
    f.code.windows(2).any(|w| w[0] == 0xff && w[1] & 0xf8 == 0xe0)
}

type Runs = Vec<(CompiledFunction, Vec<(u64, u64)>)>;

/// Runs functions (System V, one integer argument, an integer result) in
/// one program and compares their results. Quietly skipped without a C compiler for the
/// target or a way to run its programs.
fn run(name: &str, funcs: &Runs) {
    let mut asm = String::from(".text\n");
    let mut c = String::from("#include <stdio.h>\n#include <stdint.h>\n");
    let mut main = String::from("int main(void) {\n int bad = 0;\n");
    for (i, (f, cases)) in funcs.iter().enumerate() {
        let sym = if cfg!(target_os = "macos") { format!("_f{i}") } else { format!("f{i}") };
        let bytes: Vec<_> = common::image(f).iter().map(|b| b.to_string()).collect();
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
    let [s, o, exe] = ["s", "c", "exe"].map(|e| dir.join(format!("x64-switch-{name}.{e}")));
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

/// Selectors at and around the cases, and the extremes of the type.
fn probes(bits: u32, keys: impl Iterator<Item = u64>) -> Vec<u64> {
    let mask = u64::MAX >> (64 - bits);
    let mut v: Vec<u64> = (0..140).chain([63, 64, 127, 128, 255, 256, 1 << 16, 1 << 31, 1 << 32, mask, mask >> 1, (mask >> 1) + 1]).collect();
    for k in keys {
        v.extend([k.wrapping_sub(1), k, k.wrapping_add(1), k ^ (1 << (bits - 1)), k.wrapping_add(32), k.wrapping_add(64)]);
    }
    for x in &mut v {
        *x &= mask;
    }
    v.sort_unstable();
    v.dedup();
    v
}

/// A selector in a register whose bits above the type are garbage.
fn dirty(bits: u32, x: u64) -> u64 {
    if bits == 64 { x } else { x | 0xdead_beef_5a5a_a5a5 << bits }
}

/// `switch` over `i<bits>` whose arms make observable work (`x * mul +
/// add`), so that the dispatch itself is what is tested.
fn dispatch_ir(bits: u32, cases: &[(u64, usize)], arms: usize, trap_default: bool) -> String {
    let ty = format!("i{bits}");
    let list: Vec<_> = cases.iter().map(|(k, a)| format!("{k}: block{}", a + 1)).collect();
    let mut ir = format!("func @f({ty}, i64) -> i64 export {{\nblock0(x: {ty}, y: i64):\n switch x, block{} [{}]\n", arms + 1, list.join(", "));
    for a in 1..=arms + 1 {
        if a == arms + 1 && trap_default {
            writeln!(ir, "block{a}:\n trap 1").unwrap();
        } else {
            // y is whatever rsi holds: keep the result independent of it
            // without letting the arm look like a constant.
            writeln!(ir, "block{a}:\n k{a} = iconst.i64 {}\n z{a} = bxor y, y\n r{a} = iadd z{a}, k{a}\n return r{a}", a * 100).unwrap();
        }
    }
    ir + "}\n"
}

fn check_dispatch(all: &mut Runs, bits: u32, cases: &[(u64, usize)], arms: usize) -> CompiledFunction {
    let f = compile(&dispatch_ir(bits, cases, arms, false));
    let runs = probes(bits, cases.iter().map(|c| c.0))
        .into_iter()
        .map(|x| {
            let arm = cases.iter().find(|c| c.0 == x).map_or(arms, |c| c.1);
            (dirty(bits, x), (arm as u64 + 1) * 100)
        })
        .collect();
    all.push((f.clone(), runs));
    f
}

/// Two arms over every key of `lo..=hi`: the bit test's clear bits are the
/// second arm, which no selector outside the range may reach.
#[test]
fn bitmaps_with_two_arms_reject_selectors_outside_the_range() {
    let mut all = Runs::new();
    for bits in [8, 16, 32, 64] {
        for (lo, hi) in [(0u64, 2u64), (1, 3), (1, 31), (1, 32), (5, 40), (2, 63), (60, 70), (100, 127)] {
            let cases: Vec<_> = (lo..=hi).map(|k| (k, usize::from(k % 3 == (lo + 1) % 3 || k == lo + 7))).collect();
            let f = check_dispatch(&mut all, bits, &cases, 2);
            assert!(has_bt(&f) && !has_jump_table(&f), "{bits} {lo}..{hi}: {:02x?}", f.code);
            // `cmp` with the number of keys, not the last key, when `lo` is
            // subtracted: 0 is below the range and must wrap above it.
            if lo == 1 && hi == 3 {
                assert!(f.code.windows(2).any(|w| w[0] & 0xf8 == 0xf8 && w[1] == 2), "{:02x?}", f.code);
            }
        }
    }
    run("bitmaps_with_two_arms_reject_selectors_outside_the_range", &all);
}

#[test]
fn bitmaps_with_one_arm_need_no_subtraction() {
    let mut all = Runs::new();
    for bits in [8, 32, 64] {
        for keys in [&[1u64, 3, 5][..], &[9, 10, 13, 32], &[0, 31, 32, 63], &[33, 47, 92], &[70, 72, 74, 120]] {
            let cases: Vec<_> = keys.iter().map(|&k| (k, 0)).collect();
            let f = check_dispatch(&mut all, bits, &cases, 1);
            assert!(has_bt(&f), "{:02x?}", f.code);
        }
    }
    // Far from zero: only the index gets below 64.
    let top = u64::MAX - 10;
    check_dispatch(&mut all, 64, &[(top, 0), (top + 2, 0), (top + 5, 0), (u64::MAX, 0)], 1);
    run("bitmaps_with_one_arm_need_no_subtraction", &all);
}

#[test]
fn unreachable_defaults_need_no_bounds_check() {
    let ir = dispatch_ir(32, &[(1, 0), (2, 1), (3, 0)], 2, true);
    let mut module = forge_ir::parse::parse_module(&ir).unwrap();
    module.decls.unreachable_traps = true;
    let (_, body) = module.defined_funcs().next().unwrap();
    let isa = forge_x86_64::isa(Triple::parse("x86_64-unknown-linux-gnu").unwrap());
    let f = isa.compile_function(&module.decls, body, &mut Default::default()).unwrap();
    // `bt r32, edi` with the mask 0b1010, and no comparison.
    let bt = f.code.windows(2).position(|w| w == [0x0f, 0xa3]).unwrap();
    assert!(has(&f.code[..bt], &[0b1010, 0, 0, 0]) && !has(&f.code, &[0x83, 0xff]), "{:02x?}", f.code);
    run("unreachable", &vec![(f, vec![(1, 100), (2, 200), (3, 100)])]);
}

#[test]
fn ranges_and_jump_tables() {
    let mut all = Runs::new();
    for bits in [8, 16, 32, 64] {
        // One range: a subtraction and a comparison.
        let digits: Vec<_> = (48..58).map(|k| (k, 0)).collect();
        let f = check_dispatch(&mut all, bits, &digits, 1);
        assert!(!has_bt(&f) && !has_jump_table(&f), "{:02x?}", f.code);
        let many: Vec<_> = (3..30).filter(|k| k % 7 != 0).map(|k| (k, (k % 5) as usize)).collect();
        let table = check_dispatch(&mut all, bits, &many, 5);
        assert!(has_jump_table(&table) && has(&table.code, &[0x0f, 0xbf]));
        let sparse: Vec<_> = [0, 1, 2, 60, 61, 90, 110, 127].iter().enumerate().map(|(i, &k)| (k, i / 2)).collect();
        check_dispatch(&mut all, bits, &sparse, 4);
    }
    let wide: Vec<_> = [1u64 << 40, (1 << 40) + 1, (1 << 40) + 2, 1 << 63, u64::MAX].into_iter().enumerate().map(|(i, k)| (k, i % 3)).collect();
    check_dispatch(&mut all, 64, &wide, 3);
    run("ranges_and_jump_tables", &all);
}

#[test]
fn literals_do_not_push_a_jump_table_out_of_reach() {
    let cases: Vec<_> = (0..32).map(|k| (k, (k % 5) as usize)).collect();
    // The adds fit in 32 KiB, with the literals they would not: only code
    // is between the arms and the table, in reach of 16-bit offsets.
    let mut body = String::from(" t0 = bitcast.f64 y\n");
    for i in 1..=2150 {
        writeln!(body, " c{i} = fconst.f64 {:#x}\n t{i} = fadd t{}, c{i}", (i as f64 + 0.25).to_bits(), i - 1).unwrap();
    }
    body += " v = bitcast.i64 t2150\n z1 = bxor v, v";
    let ir = dispatch_ir(64, &cases, 5, false).replace(" z1 = bxor y, y", &body);
    let f = compile(&ir);
    assert!(f.code.len() < i16::MAX as usize && common::image(&f).len() > i16::MAX as usize);
    assert!(has_jump_table(&f) && has(&f.code, &[0x0f, 0xbf]));
    run("table_after_literals", &vec![(f, vec![(0, 100), (4, 500), (31, 200), (32, 600)])]);
}

#[test]
fn distant_switch_arms_keep_wide_offsets() {
    let cases: Vec<_> = (0..32).map(|k| (k, (k % 5) as usize)).collect();
    let mut body = String::from(" t0 = iconst.i64 17\n");
    for i in 1..=6000 {
        writeln!(body, " m{i} = imul t{}, y\n t{i} = iadd m{i}, y", i - 1).unwrap();
    }
    body += " z1 = bxor t6000, t6000";
    let ir = dispatch_ir(64, &cases, 5, false).replace(" z1 = bxor y, y", &body);
    let f = compile(&ir);
    assert!(f.code.len() > i16::MAX as usize && has_jump_table(&f));
    assert!(!has(&f.code, &[0x0f, 0xbf]));
    run("wide_offsets", &vec![(f, vec![(0, 100), (4, 500), (31, 200), (32, 600)])]);
}

/// Arms that jump to a join with a constant (or return it), by case.
struct Values {
    bits: u32,
    ret: u32,
    cases: Vec<(u64, i64)>,
    default: i64,
    direct: bool,
    join: bool,
}

impl Values {
    fn ir(&self) -> String {
        let (ty, rt) = (format!("i{}", self.bits), format!("i{}", self.ret));
        let list: Vec<_> = (0..self.cases.len())
            .map(|i| if self.direct { format!("{}: block99(c{i}, x)", self.cases[i].0) } else { format!("{}: block{}", self.cases[i].0, i + 1) })
            .collect();
        let mut ir = format!("func @f({ty}) -> {rt} export {{\nblock0(x: {ty}):\n");
        if self.direct {
            for (i, (_, v)) in self.cases.iter().enumerate() {
                writeln!(ir, " c{i} = iconst.{rt} {v}").unwrap();
            }
        }
        writeln!(ir, " switch x, block98 [{}]", list.join(", ")).unwrap();
        if !self.direct {
            for (i, (_, v)) in self.cases.iter().enumerate() {
                let exit = if self.join { format!("jump block99(v{i}, x)") } else { format!("return v{i}") };
                writeln!(ir, "block{}:\n v{i} = iconst.{rt} {v}\n {exit}", i + 1).unwrap();
            }
        }
        writeln!(ir, "block98:\n d = iconst.{rt} {}", self.default).unwrap();
        ir += if self.join || self.direct { " jump block99(d, x)\n" } else { " return d\n" };
        if self.join || self.direct {
            // The second parameter is the same on every edge.
            writeln!(ir, "block99(r: {rt}, w: {ty}):\n m = bxor w, x\n n = iconst.{ty} 0\n o = icmp eq m, n\n t = select o, r, r\n return t").unwrap();
        }
        ir + "}\n"
    }

    fn check(&self, all: &mut Runs) -> CompiledFunction {
        let f = compile(&self.ir());
        let mask = u64::MAX >> (64 - self.ret);
        let runs = probes(self.bits, self.cases.iter().map(|c| c.0))
            .into_iter()
            .map(|x| (dirty(self.bits, x), self.cases.iter().find(|c| c.0 == x).map_or(self.default, |c| c.1) as u64 & mask))
            .collect();
        // Bits above the result type are undefined.
        push_masked(all, &f, runs, mask);
        f
    }
}

/// For a result of fewer than 64 bits: a wrapper masks it.
fn push_masked(all: &mut Runs, f: &CompiledFunction, runs: Vec<(u64, u64)>, mask: u64) {
    if mask == u64::MAX {
        return all.push((f.clone(), runs));
    }
    // call f; mov rcx, mask; and rax, rcx; ret; then f itself.
    let mut code = vec![0x48, 0x83, 0xec, 8, 0xe8, 0, 0, 0, 0, 0x48, 0x83, 0xc4, 8, 0x48, 0xb9];
    code.extend_from_slice(&mask.to_le_bytes());
    code.extend_from_slice(&[0x48, 0x21, 0xc8, 0xc3]);
    code.resize(code.len().next_multiple_of(16), 0xcc);
    let rel = code.len() as i32 - 9;
    code[5..9].copy_from_slice(&rel.to_le_bytes());
    code.extend_from_slice(&common::image(f));
    all.push((CompiledFunction { code, constants: Vec::new(), ..f.clone() }, runs));
}

#[test]
fn constant_arms_load_from_the_narrowest_table() {
    let mut all = Runs::new();
    let sets: [(&str, &[i64], u32); 9] = [
        ("u8", &[3, 250, 17, 9, 200, 0, 1, 77], 1),
        ("s8", &[-3, 100, -128, 127, 5, 6, -1, 0], 1),
        ("u16", &[300, 2, 65535, 4, 999, 12, 1, 0], 2),
        ("s16", &[-300, 2, -32768, 4, 999, 12, 1, 0], 2),
        ("u32", &[300, 2, 4_000_000_000, 4, 999, 12, 1, 0], 4),
        ("s32", &[300, -2_000_000_000, 5, 4, 999, 12, 1, 0], 4),
        ("x64", &[300, 1 << 50, 5, 4, 999, 12, 1, -9], 8),
        ("bool", &[1, 0, 0, 1, 1, 0, 1, 1], 0),
        ("dup", &[4, 4, 9, 9, 4, 7, 7, 9], 1),
    ];
    for (tag, set, width) in sets {
        for bits in [8, 32, 64] {
            for ret in [8, 16, 32, 64] {
                let half = 1i64 << (ret - 1).min(62);
                if ret < 64 && set.iter().any(|&v| v < -half || v >= 2 * half) {
                    continue;
                }
                for (direct, join) in [(false, true), (true, true), (false, false)] {
                    for lo in [0u64, 2, 40, 100] {
                        let cases: Vec<_> = set.iter().enumerate().map(|(i, &v)| (lo + i as u64, v)).collect();
                        let v = Values { bits, ret, cases, default: 1, direct, join };
                        let f = v.check(&mut all);
                        // Wide tables may cost more than the arms.
                        if width <= 4 {
                            assert!(!has_jump_table(&f), "{tag} {bits} {ret} {lo}: {:02x?}", f.code);
                            assert_eq!(has_bt(&f), width == 0, "{tag} {bits} {ret} {lo}: {:02x?}", f.code);
                        }
                    }
                }
            }
        }
    }
    run("constant_arms_load_from_the_narrowest_table", &all);
}

#[test]
fn holes_take_the_default_value() {
    let mut all = Runs::new();
    for default in [5, -70000] {
        let cases: Vec<_> = (4..20u64).filter(|k| k % 3 != 0).map(|k| (k, (k * 7 % 50) as i64)).collect();
        let v = Values { bits: 32, ret: 64, cases, default, direct: false, join: true };
        let f = v.check(&mut all);
        assert!(!has_jump_table(&f), "{:02x?}", f.code);
    }
    // Membership as a value.
    let cases: Vec<_> = [9u64, 10, 13, 32, 47].into_iter().map(|k| (k, 1)).collect();
    let v = Values { bits: 8, ret: 8, cases, default: 0, direct: false, join: true };
    let f = v.check(&mut all);
    assert!(has_bt(&f), "{:02x?}", f.code);
    // Eight 64-bit elements: an aligned array outside the code.
    let cases: Vec<_> = (0..8u64).map(|k| (k, 0x0123_4567_89ab_cdef_i64.wrapping_mul(k as i64 | 1))).collect();
    let v = Values { bits: 32, ret: 64, cases: cases.clone(), default: 7, direct: false, join: true };
    let f = v.check(&mut all);
    if !has_jump_table(&f) {
        let [table] = &f.constants[..] else { panic!("{:?}", f.constants) };
        let values: Vec<u8> = cases.iter().flat_map(|c| c.1.to_le_bytes()).collect();
        assert_eq!((&table.bytes, table.align, table.refs.len()), (&values, 8, 1));
    }
    run("holes_take_the_default_value", &all);
}

/// An arm that another block also jumps to keeps its code; one that does
/// not only make constants keeps the jump table.
#[test]
fn shared_and_computing_arms() {
    let arms: String = (1..=6).map(|i| format!("block{i}:\n v{i} = iconst.i64 {}\n jump block9(v{i})\n", i * 11)).collect();
    let cases: Vec<_> = (0..6).map(|i| format!("{i}: block{}", i + 1)).collect();
    let cases = cases.join(", ");
    let ir = format!(
        "func @f(i64) -> i64 export {{\nblock0(x: i64):\n h = iconst.i64 100\n c = icmp ugt x, h\n brif c, block3, block7\n\
         block7:\n switch x, block8 [{cases}]\n{arms}block8:\n d = imul x, x\n jump block9(d)\n\
         block9(r: i64):\n return r\n}}"
    );
    let f = compile(&ir);
    assert!(!has_jump_table(&f), "{:02x?}", f.code);
    let want = |x: u64| if x > 100 { 33 } else if x < 6 { (x + 1) * 11 } else { x * x };
    run("shared-arm", &vec![(f, probes(64, 0..6).into_iter().map(|x| (x, want(x))).collect())]);

    let ir = ir.replace("v2 = iconst.i64 22\n jump", "w2 = iconst.i64 22\n v2 = iadd w2, x\n jump");
    assert!(has_jump_table(&compile(&ir)));
}

/// Two constants and one value that every edge passes along; identical
/// arrays are stored once.
#[test]
fn several_join_arguments() {
    let arms: String = (1..=8)
        .map(|i| format!("block{i}:\n a{i} = iconst.i64 {}\n b{i} = iconst.i32 {}\n jump block10(a{i}, y, b{i})\n", i * 13 % 101, i * 29 % 211))
        .collect();
    let cases: Vec<_> = (0..8).map(|i| format!("{}: block{}", i + 20, i + 1)).collect();
    let ir = format!(
        "func @f(i32) -> i64 export {{\nblock0(x: i32):\n k = iconst.i32 3\n z = imul x, k\n y = uext.i64 z\n switch x, block9 [{}]\n{arms}\
         block9:\n d = iconst.i64 1\n e = iconst.i32 2\n jump block10(d, y, e)\n\
         block10(p: i64, q: i64, s: i32):\n t = uext.i64 s\n u = iadd p, q\n v = iadd u, t\n return v\n}}",
        cases.join(", ")
    );
    let f = compile(&ir);
    assert!(!has_jump_table(&f), "{:02x?}", f.code);
    let want = |x: u64| {
        let y = u64::from((x as u32).wrapping_mul(3));
        if (20..28).contains(&x) { y + (x - 19) * 13 % 101 + (x - 19) * 29 % 211 } else { y + 3 }
    };
    run("several", &vec![(f, probes(32, 20..28).into_iter().map(|x| (dirty(32, x), want(x))).collect())]);

    let twice = (1..=8).fold(ir, |ir, i| ir.replace(&format!("b{i} = iconst.i32 {}\n", i * 29 % 211), &format!("b{i} = iconst.i32 {}\n", i * 13 % 101)));
    let g = compile(&twice);
    let array: Vec<u8> = (1..=8).map(|i| (i * 13 % 101) as u8).collect();
    let [table] = &g.constants[..] else { panic!("{:?}", g.constants) };
    assert_eq!((&table.bytes, table.refs.len()), (&array, 2));
}

/// Counts `cmp r32/r64, imm8` instructions (`0x83 /7 imm8`) comparing against `imm`.
fn count_cmp_imm8(code: &[u8], imm: u8) -> usize {
    code.windows(3).filter(|w| w[0] == 0x83 && (w[1] & 0xf8) == 0xf8 && w[2] == imm).count()
}

/// Sparse ASCII `match c` (NoteCraft `markdown::inline` / `Literal::widths` shape),
/// mixed ranges + singletons, 3-way sparse switches, 64-bit boundary pivots, and
/// block-argument switches: zero duplicate pivot compares and exact runtime results.
#[test]
fn binary_tree_switches_have_no_duplicate_pivot_compares() {
    let mut all = Runs::new();
    let ascii_keys: [u64; 12] = (*b"!#&*<>[\\]_`~").map(u64::from);
    let ascii_cases: Vec<(u64, usize)> = ascii_keys.iter().enumerate().map(|(i, &k)| (k, i)).collect();

    for bits in [8, 16, 32, 64] {
        let f = check_dispatch(&mut all, bits, &ascii_cases, ascii_cases.len());
        assert!(!has_bt(&f) && !has_jump_table(&f), "bits={bits}: {:02x?}", f.code);
        for &k in &ascii_keys {
            assert_eq!(
                count_cmp_imm8(&f.code, k as u8),
                1,
                "bits={bits} key=0x{k:02x} compared != 1 time: {:02x?}",
                f.code
            );
        }
    }

    // 3-way sparse singleton switch on i8, i32, i64.
    let triple_keys: [u64; 3] = [10, 60, 120];
    let triple_cases: Vec<(u64, usize)> = triple_keys.iter().enumerate().map(|(i, &k)| (k, i)).collect();
    for bits in [8, 32, 64] {
        let f = check_dispatch(&mut all, bits, &triple_cases, 3);
        assert!(!has_bt(&f) && !has_jump_table(&f), "triple bits={bits}: {:02x?}", f.code);
        for &k in &triple_keys {
            assert_eq!(count_cmp_imm8(&f.code, k as u8), 1, "triple bits={bits} key={k}: {:02x?}", f.code);
        }
    }

    // Mixed multi-value ranges and singletons (tests Below, BelowEq, CmpBr3, and InRange).
    let mut mixed = Vec::new();
    for k in 0..=2 {
        mixed.push((k, 0));
    }
    mixed.push((10, 1));
    for k in 20..=25 {
        mixed.push((k, 2));
    }
    mixed.push((40, 3));
    for k in 60..=65 {
        mixed.push((k, 4));
    }
    mixed.push((90, 5));
    for k in 110..=115 {
        mixed.push((k, 6));
    }
    mixed.push((127, 7));
    for bits in [8, 16, 32, 64] {
        let f = check_dispatch(&mut all, bits, &mixed, 8);
        assert!(!has_bt(&f) && !has_jump_table(&f), "mixed bits={bits}: {:02x?}", f.code);
        for k in [10u8, 40, 90, 127] {
            assert_eq!(count_cmp_imm8(&f.code, k), 1, "mixed bits={bits} key={k}: {:02x?}", f.code);
        }
    }

    // 64-bit boundary values including pivots outside signed imm32 (i64::MIN, i64::MAX, 1<<40).
    let boundary_keys: [u64; 9] = [
        0,
        1,
        0x7fff_ffff,
        0x8000_0000,
        1u64 << 40,
        i64::MAX as u64,
        i64::MIN as u64,
        u64::MAX - 1,
        u64::MAX,
    ];
    let boundary_cases: Vec<(u64, usize)> = boundary_keys.iter().enumerate().map(|(i, &k)| (k, i)).collect();
    let f = check_dispatch(&mut all, 64, &boundary_cases, boundary_cases.len());
    assert!(!has_bt(&f) && !has_jump_table(&f), "boundary: {:02x?}", f.code);

    // Block-argument binary-tree switch (phi moves on pivot match, leaves, and default).
    let mut ir = String::from("func @f(i8, i64) -> i64 export {\nblock0(x: i8, y: i64):\n");
    for (i, _) in ascii_keys.iter().enumerate() {
        writeln!(ir, " k{i} = iconst.i64 {}", (i + 1) * 17).unwrap();
        writeln!(ir, " v{i} = bxor y, y").unwrap();
        writeln!(ir, " a{i} = iadd v{i}, k{i}").unwrap();
    }
    writeln!(ir, " kd = iconst.i64 999").unwrap();
    writeln!(ir, " vd = bxor y, y").unwrap();
    writeln!(ir, " ad = iadd vd, kd").unwrap();
    let list: Vec<_> = ascii_keys.iter().enumerate().map(|(i, &k)| format!("{k}: block1(a{i})")).collect();
    writeln!(ir, " switch x, block1(ad) [{}]", list.join(", ")).unwrap();
    writeln!(ir, "block1(res: i64):\n return res\n}}").unwrap();
    let f_args = compile(&ir);
    for &k in &ascii_keys {
        assert_eq!(count_cmp_imm8(&f_args.code, k as u8), 1, "block-arg key=0x{k:02x}: {:02x?}", f_args.code);
    }
    let arg_runs = probes(8, ascii_keys.iter().copied())
        .into_iter()
        .map(|x| {
            let want = ascii_keys.iter().position(|&k| k == x).map_or(999, |i| (i as u64 + 1) * 17);
            (dirty(8, x), want)
        })
        .collect();
    all.push((f_args, arg_runs));

    run("binary_tree_pivots", &all);
}

#[test]
fn dense_cluster_with_sparse_outlier_uses_jump_table() {
    // 16 dense cases [1..=20] plus one sparse outlier 255 (like bytecode dispatch).
    let keys: Vec<u64> = [1, 3, 4, 5, 6, 7, 8, 10, 11, 12, 14, 15, 16, 18, 19, 20, 255].to_vec();
    let cases: Vec<(u64, usize)> = keys.iter().enumerate().map(|(i, &k)| (k, i)).collect();
    let mut all = Runs::new();
    let f = check_dispatch(&mut all, 8, &cases, cases.len());
    assert!(has_jump_table(&f), "expected jump table for dense [1..=20] cluster despite 255 outlier: {:02x?}", f.code);
    run("dense_cluster_outlier", &all);
}

#[test]
fn jump_table_alignment_padding_uses_int3() {
    let mut saw_padding = false;
    for arms in 5..=12 {
        let cases: Vec<(u64, usize)> = (0..arms).map(|k| (k as u64, k)).collect();
        let f = compile(&dispatch_ir(64, &cases, arms, false));
        // `lea r11, [rip + disp32]` is 4C 8D 1D <rel32>.
        let lea = f.code.windows(3).position(|w| w == [0x4C, 0x8D, 0x1D]).expect("expected jump-table lea r11");
        let disp = i32::from_le_bytes(f.code[lea + 3..lea + 7].try_into().unwrap());
        let jt_base = (lea as isize + 7 + disp as isize) as usize;
        assert_eq!(jt_base % 4, 0, "jump table base {jt_base} must be 4-byte aligned");
        // Walk backwards from `jt_base` across any alignment padding before the last `ret` (0xC3).
        let code_end = f.code[..jt_base].iter().rposition(|&b| b == 0xC3).expect("expected ret before jump table") + 1;
        let pad = &f.code[code_end..jt_base];
        assert!(pad.len() < 4, "unexpected gap {pad:02x?} before jump table");
        if !pad.is_empty() {
            saw_padding = true;
            assert!(pad.iter().all(|&b| b == 0xCC), "expected int3 padding before jump table, got {pad:02x?}");
        }
    }
    assert!(saw_padding, "test variants should cover non-zero jump table alignment padding");
}
