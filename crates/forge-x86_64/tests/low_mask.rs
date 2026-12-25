//! `x & (2^n - 1)` for 32 < n < 63 (a mask no immediate holds) is
//! `shl; shr` when the constant's only use is such a mask (or at most
//! two such masks when optimizing for size): NaN-boxed pointers' 48-bit payloads.
//! When `x` has other uses (the shifts would need a copy of it), it is
//! `movabs t, m; and t, x` instead.
//! Other widths (63 included), masks that are not low bits, a reused constant
//! in speed mode or a constant with other uses keep
//! `movabs; and`; flag readers after the mask see its result. Every case
//! runs (on x86-64 Linux / macOS a failure to build or run fails the test).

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

/// `shl r64, imm8` / `shr r64, imm8` (REX.W C1 /4 ib, /5 ib) by `amt`
fn shifts(f: &CompiledFunction, amt: u8) -> (usize, usize) {
    let n = |ext: u8| f.code.windows(4).filter(|w| w[0] & 0xf8 == 0x48 && w[1] == 0xc1 && w[2] & 0xf8 == 0xc0 | ext << 3 && w[3] == amt).count();
    (n(4), n(5))
}

/// `movabs r64, imm64` (REX.W B8+r)
fn movabs(f: &CompiledFunction) -> usize {
    f.code.windows(2).filter(|w| w[0] & 0xf8 == 0x48 && w[1] & 0xf8 == 0xb8).count()
}

fn mask(n: u32) -> u64 {
    if n == 64 { u64::MAX } else { (1u64 << n) - 1 }
}

fn probes() -> Vec<u64> {
    let mut v = vec![0, 1, u64::MAX, 0x8000_0000_0000_0000, 0xfffb_1234_5678_9abc, 0x0000_8000_0000_0000, 0x0001_0000_0000_0000];
    for k in [31, 32, 33, 47, 48, 62, 63] {
        v.push(1u64 << k);
        v.push((1u64 << k) - 1);
        v.push(!((1u64 << k) - 1));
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
        let sym = if cfg!(target_os = "macos") { format!("_f{i}") } else { format!("f{i}") };
        let bytes: Vec<_> = common::image(f).iter().map(|b| b.to_string()).collect();
        writeln!(asm, ".globl {sym}\n.p2align 4\n{sym}: .byte {}", bytes.join(",")).unwrap();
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
    let [s, o, exe] = ["s", "c", "exe"].map(|e| dir.join(format!("x64-lowmask-{name}.{e}")));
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
    let built = Command::new("cc").args(arch).arg("-w").arg(&s).arg(&o).arg("-o").arg(&exe).output().expect("cc");
    assert!(built.status.success(), "cc failed: {}\n{}", built.status, String::from_utf8_lossy(&built.stderr));
    let out = Command::new(&exe).output().expect("running the test program");
    let text = String::from_utf8_lossy(&out.stdout);
    assert!(out.status.success() && text == "ok\n", "{}\n{text}{}", out.status, String::from_utf8_lossy(&out.stderr));
    for f in [s, o, exe] {
        let _ = std::fs::remove_file(f);
    }
}

/// One `band x, m` (and nothing else of `m`).
fn one_mask(m: u64) -> CompiledFunction {
    compile(&format!("func @f(i64, i64) -> i64 export {{\nblock0(x: i64, y: i64):\n m = iconst.i64 {}\n r = band x, m\n return r\n}}\n", m as i64))
}

/// `band x, m` where `x` lives on: the tag in the top bits is read too.
#[test]
fn a_source_that_lives_on_gets_movabs_and() {
    let f = compile("func @f(i64, i64) -> i64 export {\nblock0(x: i64, y: i64):\n m = iconst.i64 281474976710655\n p = band x, m\n k = iconst.i64 48\n t = ushr x, k\n r = iadd p, t\n return r\n}\n");
    assert_eq!((shifts(&f, 16), movabs(&f)), ((0, 0), 1), "movabs; and: {:02x?}", f.code);
    // No copy of `x` (`mov r64, r64`: REX.W 89/8B with a register ModRM).
    let copies = f.code.windows(3).filter(|w| w[0] & 0xf8 == 0x48 && (w[1] == 0x89 || w[1] == 0x8b) && w[2] >= 0xc0).count();
    assert_eq!(copies, 0, "{:02x?}", f.code);
    run("lives-on", &vec![(f, probes().into_iter().map(|x| (x, 0, (x & mask(48)).wrapping_add(x >> 48))).collect())]);
}

/// `x` read again later in the block by a block argument, a `select` after a compare of the mask, or a `brif`
/// argument after a zero test of it, at each width: `movabs; and`, whose flags are those of a `test` of the result.
#[test]
fn sources_read_again_by_any_later_instruction_get_movabs_and() {
    let mut runs: Runs = vec![];
    for n in [33, 47, 48, 56, 62] {
        let m = mask(n);
        let jump = compile(&format!(
            "func @f(i64, i64) -> i64 export {{\nblock0(x: i64, y: i64):\n m = iconst.i64 {}\n p = band x, m\n brif y, block1(p, x), block2\nblock2:\n jump block1(y, y)\nblock1(a: i64, b: i64):\n r = bxor a, b\n return r\n}}\n",
            m as i64
        ));
        let select = compile(&format!(
            "func @f(i64, i64) -> i64 export {{\nblock0(x: i64, y: i64):\n m = iconst.i64 {}\n a = band x, m\n c = icmp ult a, y\n r = select c, a, x\n return r\n}}\n",
            m as i64
        ));
        let brif = compile(&format!(
            "func @f(i64, i64) -> i64 export {{\nblock0(x: i64, y: i64):\n m = iconst.i64 {}\n a = band x, m\n z = iconst.i64 0\n c = icmp eq a, z\n brif c, block1(x), block2(a)\nblock1(u: i64):\n return u\nblock2(v: i64):\n k = iconst.i64 1\n w = iadd v, k\n return w\n}}\n",
            m as i64
        ));
        for (f, what) in [(&jump, "jump"), (&select, "select"), (&brif, "brif")] {
            assert_eq!((shifts(f, (64 - n) as u8), movabs(f)), ((0, 0), 1), "{n} bits, {what}: movabs; and, {:02x?}", f.code);
        }
        let p = probes();
        runs.push((jump, p.iter().flat_map(|&x| [(x, 0, 0), (x, 1, (x & m) ^ x)]).collect()));
        runs.push((select, p.iter().flat_map(|&x| p.iter().map(move |&y| (x, y, if x & m < y { x & m } else { x }))).collect()));
        runs.push((brif, p.iter().map(|&x| (x, 0, if x & m == 0 { x } else { (x & m) + 1 })).collect()));
    }
    run("read-again", &runs);
}

/// `x` read only before the mask, only in another block, or with the function optimized for size: `shl; shr`.
#[test]
fn sources_not_read_again_in_the_block_keep_shifts() {
    let m = mask(48);
    let before = compile(&format!(
        "func @f(i64, i64) -> i64 export {{\nblock0(x: i64, y: i64):\n k = iconst.i64 48\n t = ushr x, k\n m = iconst.i64 {}\n p = band x, m\n r = iadd p, t\n return r\n}}\n",
        m as i64
    ));
    let elsewhere = compile(&format!(
        "func @f(i64, i64) -> i64 export {{\nblock0(x: i64, y: i64):\n m = iconst.i64 {}\n p = band x, m\n brif y, block1, block2\nblock1:\n r = bxor p, x\n return r\nblock2:\n return p\n}}\n",
        m as i64
    ));
    let size = compile("func @f(i64, i64) -> i64 export {\n opt_size s\nblock0(x: i64, y: i64):\n m = iconst.i64 281474976710655\n p = band x, m\n k = iconst.i64 48\n t = ushr x, k\n r = iadd p, t\n return r\n}\n");
    for (f, what) in [(&before, "read before"), (&elsewhere, "read in another block"), (&size, "size mode")] {
        assert_eq!((shifts(f, 16), movabs(f)), ((1, 1), 0), "{what}: shl; shr, {:02x?}", f.code);
    }
    let p = probes();
    let cb = p.iter().map(|&x| (x, 0, (x & m).wrapping_add(x >> 48))).collect();
    let ce = p.iter().flat_map(|&x| [(x, 0, x & m), (x, 1, (x & m) ^ x)]).collect();
    let cs = p.iter().map(|&x| (x, 0, (x & m).wrapping_add(x >> 48))).collect();
    run("not-read-again", &vec![(before, cb), (elsewhere, ce), (size, cs)]);
}

#[test]
fn masks_of_every_width() {
    let mut runs: Runs = vec![];
    for n in [0, 1, 31, 32, 33, 47, 48, 62, 63, 64] {
        let m = mask(n);
        let f = one_mask(m);
        let amt = (64 - n.min(63)) as u8;
        if (33..=62).contains(&n) {
            assert_eq!((shifts(&f, amt), movabs(&f)), ((1, 1), 0), "mask of {n} bits: shl; shr, {:02x?}", f.code);
        } else if n == 63 {
            // Single-bit clear `btr r64, 63` (5B, no `shl 1; shr 1`, no 10B `movabs`).
            assert_eq!((shifts(&f, 1), movabs(&f)), ((0, 0), 0), "mask of 63 bits: {:02x?}", f.code);
            assert!(f.code.windows(2).any(|w| w == [0x0f, 0xba]), "mask of 63 bits should emit btr: {:02x?}", f.code);
        } else {
            assert_eq!(shifts(&f, amt), (0, 0), "mask of {n} bits: no shifts, {:02x?}", f.code);
            assert_eq!(movabs(&f), 0, "mask of {n} bits: an immediate or none, {:02x?}", f.code);
        }
        runs.push((f, probes().into_iter().map(|x| (x, 0, x & m)).collect()));
    }
    run("widths", &runs);
}

#[test]
fn masks_that_are_not_low_bits_keep_movabs() {
    let mut runs: Runs = vec![];
    for m in [0x0000_ffff_0000_ffffu64, 0xffff_ffff_ffff_0000, 0x0001_ffff_ffff_fffe, 0x00ff_ffff_ffff_fff0, 0x8000_ffff_ffff_ffff] {
        let f = one_mask(m);
        for amt in 1..64 {
            assert_eq!(shifts(&f, amt), (0, 0), "{m:#x}: no shift pair, {:02x?}", f.code);
        }
        runs.push((f, probes().into_iter().map(|x| (x, 0, x & m)).collect()));
    }
    run("not-low", &runs);
}

#[test]
fn two_masks_use_a_register_unless_optimizing_for_size() {
    // Two masks: one shared immediate and two ANDs in speed mode, but two shift pairs in size mode.
    // Three masks: one constant and three ANDs in both modes.
    let m = mask(48);
    let ir = format!(
        "func @f(i64, i64) -> i64 export {{\nblock0(x: i64, y: i64):\n m = iconst.i64 {}\n a = band x, m\n b = band y, m\n r = bxor a, b\n return r\n}}\n",
        m as i64
    );
    let two = compile(&ir);
    assert_eq!((shifts(&two, 16), movabs(&two)), ((0, 0), 1), "two masks: shared constant, {:02x?}", two.code);
    let size = compile(&ir.replace("block0(", " opt_size s\nblock0("));
    assert_eq!((shifts(&size, 16), movabs(&size)), ((2, 2), 0), "size mode: shifts, {:02x?}", size.code);
    let three = compile(&format!(
        "func @f(i64, i64) -> i64 export {{\nblock0(x: i64, y: i64):\n m = iconst.i64 {}\n a = band x, m\n b = band y, m\n s = iadd x, y\n c = band s, m\n t = bxor a, b\n r = bxor t, c\n return r\n}}\n",
        m as i64
    ));
    assert_eq!((shifts(&three, 16), movabs(&three)), ((0, 0), 1), "three masks: the constant in a register, {:02x?}", three.code);
    let p = probes();
    let c2: Vec<_> = p.iter().zip(p.iter().rev()).map(|(&x, &y)| (x, y, (x & m) ^ (y & m))).collect();
    let c3 = p.iter().zip(p.iter().rev()).map(|(&x, &y)| (x, y, (x & m) ^ (y & m) ^ (x.wrapping_add(y) & m))).collect();
    run("reused", &vec![(two, c2.clone()), (size, c2), (three, c3)]);
}

#[test]
fn a_mask_constant_with_other_uses_keeps_movabs() {
    // The constant is materialized for its other use: the mask is a register `and` (3 bytes), not shifts.
    let m = mask(48);
    let add = compile(&format!(
        "func @f(i64, i64) -> i64 export {{\nblock0(x: i64, y: i64):\n m = iconst.i64 {}\n a = band x, m\n s = iadd y, m\n r = bxor a, s\n return r\n}}\n",
        m as i64
    ));
    let ret = compile(&format!(
        "func @f(i64, i64) -> i64 export {{\nblock0(x: i64, y: i64):\n m = iconst.i64 {}\n a = band x, m\n z = iconst.i64 0\n c = icmp eq a, z\n brif c, block1, block2\nblock1:\n return m\nblock2:\n return a\n}}\n",
        m as i64
    ));
    for (f, what) in [(&add, "add"), (&ret, "return")] {
        assert_eq!(shifts(f, 16), (0, 0), "mask and {what}: no shifts, {:02x?}", f.code);
        assert!(movabs(f) >= 1, "mask and {what}: the constant, {:02x?}", f.code);
    }
    let p = probes();
    let ca = p.iter().zip(p.iter().rev()).map(|(&x, &y)| (x, y, (x & m) ^ y.wrapping_add(m))).collect();
    let cr = p.iter().map(|&x| (x, 0, if x & m == 0 { m } else { x & m })).collect();
    run("mixed", &vec![(add, ca), (ret, cr)]);
}

#[test]
fn flags_after_the_mask_are_its_results() {
    // `x & m == 0` branches, and an unsigned compare of the masked value: CF of the `shr` must not stand for the
    // comparison's.
    let m = mask(48);
    let branch = compile(&format!(
        "func @f(i64, i64) -> i64 export {{\nblock0(x: i64, y: i64):\n m = iconst.i64 {}\n a = band x, m\n z = iconst.i64 0\n c = icmp eq a, z\n brif c, block1, block2\nblock1:\n k1 = iconst.i64 1\n return k1\nblock2:\n k2 = iconst.i64 2\n return k2\n}}\n",
        m as i64
    ));
    let select = compile(&format!(
        "func @f(i64, i64) -> i64 export {{\nblock0(x: i64, y: i64):\n m = iconst.i64 {}\n a = band x, m\n c = icmp ult a, y\n r = select c, a, y\n return r\n}}\n",
        m as i64
    ));
    let signed = compile(&format!(
        "func @f(i64, i64) -> i64 export {{\nblock0(x: i64, y: i64):\n m = iconst.i64 {}\n a = band x, m\n z = iconst.i64 0\n c = icmp sgt a, z\n r = select c, x, y\n return r\n}}\n",
        m as i64
    ));
    let p = probes();
    let br = p.iter().map(|&x| (x, 0, if x & m == 0 { 1 } else { 2 })).collect();
    let sel = p.iter().flat_map(|&x| p.iter().map(move |&y| (x, y, if x & m < y { x & m } else { y }))).collect();
    let sg = p.iter().map(|&x| (x, 7, if (x & m) as i64 > 0 { x } else { 7 })).collect();
    run("flags", &vec![(branch, br), (select, sel), (signed, sg)]);
}

/// `acc = (x & m) + (acc & m)`, `y` times (at least once), with `m` placed by `def` ("out": before the loop, "in": in its
/// body); when `outer`, `x & m` is computed once before the loop (two masks: one outside, one inside); when `alias`,
/// the loop's masks read `n = nonnull.i64 m`, defined in the loop body.
fn loop_mask(m: u64, def: &str, outer: bool, alias: bool) -> CompiledFunction {
    let k = format!(" m = iconst.i64 {}\n", m as i64);
    let (top, mut body) = if def == "out" { (k, String::new()) } else { (String::new(), k) };
    let mv = if alias {
        body += " n = nonnull.i64 m\n";
        "n"
    } else {
        "m"
    };
    let (pre, a) = if outer { (" o = band x, m\n".to_string(), String::new()) } else { (String::new(), format!(" a = band x, {mv}\n")) };
    let sum = if outer { "o" } else { "a" };
    compile(&format!(
        "func @f(i64, i64) -> i64 export {{\nblock0(x: i64, y: i64):\n{top}{pre} z = iconst.i64 0\n jump block1(z, z)\n\
         block1(i: i64, acc: i64):\n{body}{a} b = band acc, {mv}\n s = iadd {sum}, b\n one = iconst.i64 1\n i1 = iadd i, one\n\
         c = icmp ult i1, y\n brif c, block1(i1, s), block2\nblock2:\n return s\n}}\n"
    ))
}

fn loop_cases(m: u64) -> Vec<(u64, u64, u64)> {
    let p = probes();
    let mut v = vec![];
    for &x in &p {
        for y in [0, 1, 2, 5] {
            let mut acc = 0u64;
            for _ in 0..y.max(1) {
                acc = (x & m).wrapping_add(acc & m);
            }
            v.push((x, y, acc));
        }
    }
    v
}

#[test]
fn a_mask_in_a_deeper_loop_than_its_constant_keeps_movabs() {
    // Shifts in the loop would put two serial instructions on the chain through `acc` where the hoisted constant
    // gives one `and`; with a use before the loop too, rewriting only that use would not save the constant's load.
    let m = mask(48);
    let hoisted = loop_mask(m, "out", false, false);
    let in_body = loop_mask(m, "in", false, false);
    let both = loop_mask(m, "out", true, false);
    for (f, what) in [(&hoisted, "constant before the loop"), (&in_body, "constant hoisted from the body"), (&both, "one mask before the loop, one in it")] {
        assert_eq!(shifts(f, 16), (0, 0), "{what}: no shifts, {:02x?}", f.code);
        assert_eq!(movabs(f), 1, "{what}: one constant, {:02x?}", f.code);
    }
    run("loop", &vec![(hoisted, loop_cases(m)), (in_body, loop_cases(m)), (both, loop_cases(m))]);
}

#[test]
fn a_nonnull_alias_of_a_looped_mask_keeps_movabs() {
    // `nonnull` is a register alias of the constant: the loop guard follows it to the constant and to where that is
    // materialized (before the loop, or the preheader it is hoisted to), so the loop keeps one register `and` per mask.
    let m = mask(48);
    let before = loop_mask(m, "out", false, true);
    let hoisted = loop_mask(m, "in", false, true);
    let both = loop_mask(m, "out", true, true);
    for (f, what) in [(&before, "constant before the loop"), (&hoisted, "constant hoisted from the body"), (&both, "one mask before the loop, one in it")] {
        assert_eq!(shifts(f, 16), (0, 0), "alias in the loop, {what}: no shifts, {:02x?}", f.code);
        assert_eq!(movabs(f), 1, "alias in the loop, {what}: one constant, {:02x?}", f.code);
    }
    run("loop-alias", &vec![(before, loop_cases(m)), (hoisted, loop_cases(m)), (both, loop_cases(m))]);
}

#[test]
fn masks_through_nonnull_aliases_count_on_their_constant() {
    // One alias and one mask: shifts, and neither the alias nor the constant is materialized. Masks through two
    // aliases of one constant are four masks of it, and a mask through an alias of a constant also added keeps the
    // constant's register: one `movabs`, no shifts.
    let m = mask(48);
    let one = compile(&format!(
        "func @f(i64, i64) -> i64 export {{\nblock0(x: i64, y: i64):\n m = iconst.i64 {}\n n = nonnull.i64 m\n r = band x, n\n return r\n}}\n",
        m as i64
    ));
    assert_eq!((shifts(&one, 16), movabs(&one)), ((1, 1), 0), "one mask through an alias: shl; shr, {:02x?}", one.code);
    let four = compile(&format!(
        "func @f(i64, i64) -> i64 export {{\nblock0(x: i64, y: i64):\n m = iconst.i64 {}\n n1 = nonnull.i64 m\n n2 = nonnull.i64 m\n\
         a = band x, n1\n b = band y, n1\n s = iadd x, y\n c = band s, n2\n t = bxor x, y\n d = band t, n2\n\
         u = bxor a, b\n v = bxor c, d\n r = bxor u, v\n return r\n}}\n",
        m as i64
    ));
    let add = compile(&format!(
        "func @f(i64, i64) -> i64 export {{\nblock0(x: i64, y: i64):\n m = iconst.i64 {}\n n = nonnull.i64 m\n a = band x, n\n s = iadd y, m\n r = bxor a, s\n return r\n}}\n",
        m as i64
    ));
    for (f, what) in [(&four, "four masks through two aliases"), (&add, "a mask through an alias and an add")] {
        assert_eq!(shifts(f, 16), (0, 0), "{what}: no shifts, {:02x?}", f.code);
        assert_eq!(movabs(f), 1, "{what}: one constant, {:02x?}", f.code);
    }
    let p = probes();
    let c1 = p.iter().map(|&x| (x, 0, x & m)).collect();
    let c4 = p
        .iter()
        .zip(p.iter().rev())
        .map(|(&x, &y)| (x, y, (x & m) ^ (y & m) ^ (x.wrapping_add(y) & m) ^ ((x ^ y) & m)))
        .collect();
    let ca = p.iter().zip(p.iter().rev()).map(|(&x, &y)| (x, y, (x & m) ^ y.wrapping_add(m))).collect();
    run("alias", &vec![(one, c1), (four, c4), (add, ca)]);
}

#[test]
fn a_mask_outside_the_loop_of_a_looping_function_is_shifts() {
    let m = mask(48);
    let f = compile(&format!(
        "func @f(i64, i64) -> i64 export {{\nblock0(x: i64, y: i64):\n z = iconst.i64 0\n jump block1(z, x)\n\
         block1(i: i64, acc: i64):\n s = bxor acc, i\n one = iconst.i64 1\n i1 = iadd i, one\n c = icmp ult i1, y\n\
         brif c, block1(i1, s), block2\nblock2:\n m = iconst.i64 {}\n r = band s, m\n return r\n}}\n",
        m as i64
    ));
    assert_eq!((shifts(&f, 16), movabs(&f)), ((1, 1), 0), "after the loop: shl; shr, {:02x?}", f.code);
    let mut cases = vec![];
    for &x in &probes() {
        for y in [0u64, 1, 2, 5] {
            let mut acc = x;
            for i in 0..y.max(1) {
                acc ^= i;
            }
            cases.push((x, y, acc & m));
        }
    }
    run("after-loop", &vec![(f, cases)]);
}

/// A mask constant and an argument, each behind `n` `nonnull` aliases, chained (each an alias of the one before) or
/// not (each an alias of the constant or the argument), and one `band` of the last two, compiled on a 256 KiB stack.
fn aliases(n: usize, chained: bool) -> (CompiledFunction, std::time::Duration) {
    let mut ir = format!("func @f(i64, i64) -> i64 export {{\nblock0(x: i64, y: i64):\n m = iconst.i64 {}\n n0 = nonnull.i64 m\n p0 = nonnull.i64 y\n", mask(48) as i64);
    for i in 1..n {
        let (a, b) = if chained { (format!("n{}", i - 1), format!("p{}", i - 1)) } else { ("m".into(), "y".into()) };
        writeln!(ir, " n{i} = nonnull.i64 {a}\n p{i} = nonnull.i64 {b}").unwrap();
    }
    writeln!(ir, " r = band p{}, n{}\n return r\n}}", n - 1, n - 1).unwrap();
    let start = std::time::Instant::now();
    let f = std::thread::Builder::new().stack_size(256 << 10).spawn(move || compile(&ir)).unwrap().join().unwrap();
    (f, start.elapsed())
}

#[test]
fn masks_through_twenty_thousand_aliases_compile_on_a_small_stack() {
    // Chains of 20,000 aliases fit a 256 KiB stack and compile about as fast as as many aliases of depth one: each
    // root is found by a loop, once per value. Resolving each alias by recursion overflows this stack, and resolving
    // each on its own costs n^2 / 2 steps a chain: hundreds of times the aliases of depth one.
    const N: usize = 20_000;
    let m = mask(48);
    let (flat, flat_time) = aliases(N, false);
    let (chain, chain_time) = aliases(N, true);
    assert!(
        chain_time < flat_time * 20 + std::time::Duration::from_millis(100),
        "20,000 chained aliases compiled in {chain_time:?}, 20,000 of depth one in {flat_time:?}"
    );
    for (f, what) in [(&flat, "aliases of depth one"), (&chain, "a chain of aliases")] {
        assert_eq!((shifts(f, 16), movabs(f)), ((1, 1), 0), "one mask through 20,000 {what}: shl; shr, {:02x?}", f.code);
    }
    let cases = || probes().into_iter().map(|y| (0, y, y & m)).collect();
    run("alias-chain", &vec![(flat, cases()), (chain, cases())]);
}

/// One `band` of an argument and a mask constant, each read through `n` value aliases (`ValueDef::Alias`, as
/// `replace_uses` leaves them): chained (each an alias of the next, the last of the argument or the constant) or not
/// (each an alias of the argument or the constant itself). With `resolved`, `resolve_all_aliases` then rewrites the
/// operands and the chains stay as definitions only. Compiled on a 256 KiB stack.
fn value_aliases(n: usize, chained: bool, resolved: bool) -> (CompiledFunction, std::time::Duration) {
    use forge_ir::{BinaryOp, InstData, Type};
    let ir = format!("func @f(i64, i64) -> i64 export {{\nblock0(x: i64, y: i64):\n m = iconst.i64 {}\n r = band y, m\n return r\n}}\n", mask(48) as i64);
    let module = forge_ir::parse::parse_module(&ir).unwrap_or_else(|e| panic!("{e}\n{ir}"));
    let mut f = module.defined_funcs().next().unwrap().1.clone();
    let (band, args) = f
        .layout_insts()
        .find_map(|(_, i)| match *f.inst(i) {
            InstData::Binary { op: BinaryOp::Band, args } => Some((i, args)),
            _ => None,
        })
        .unwrap();
    let mut heads = args;
    for (head, target) in heads.iter_mut().zip(args) {
        let vals: Vec<_> = (0..n)
            .map(|_| {
                let i = f.make_inst(InstData::Iconst { ty: Type::I64, imm: 0 }, &[Type::I64]);
                f.first_result(i)
            })
            .collect();
        if chained {
            for pair in vals.windows(2) {
                f.replace_uses(pair[0], pair[1]);
            }
            f.replace_uses(vals[n - 1], target);
        } else {
            for &v in &vals {
                f.replace_uses(v, target);
            }
        }
        *head = vals[0];
    }
    *f.inst_mut(band) = InstData::Binary { op: BinaryOp::Band, args: heads };
    if resolved {
        f.resolve_all_aliases();
    }
    forge_ir::verify::verify_function(&f, None).unwrap_or_else(|e| panic!("{e}"));
    let start = std::time::Instant::now();
    let c = std::thread::Builder::new()
        .stack_size(256 << 10)
        .spawn(move || {
            let isa = forge_x86_64::isa(Triple::parse("x86_64-unknown-linux-gnu").unwrap());
            isa.compile_function(&module.decls, &f, &mut Default::default()).unwrap_or_else(|e| panic!("{e:?}"))
        })
        .unwrap()
        .join()
        .unwrap();
    (c, start.elapsed())
}

#[test]
fn masks_through_twenty_thousand_value_aliases_compile_in_linear_time() {
    // `replace_uses` chains of 20,000 value aliases fit a 256 KiB stack and compile about as fast as as many aliases
    // of depth one, before or after `resolve_all_aliases` (which keeps the definitions): the constant roots step
    // through each value alias once. Resolving every value on its own walks each chain n^2 / 2 steps.
    const N: usize = 20_000;
    let m = mask(48);
    let (flat, flat_time) = value_aliases(N, false, false);
    let (chain, chain_time) = value_aliases(N, true, false);
    let (kept, kept_time) = value_aliases(N, true, true);
    for (time, what) in [(chain_time, "chained"), (kept_time, "chained, operands resolved,")] {
        assert!(
            time < flat_time * 20 + std::time::Duration::from_millis(100),
            "20,000 {what} value aliases compiled in {time:?}, 20,000 of depth one in {flat_time:?}"
        );
    }
    for (f, what) in [(&flat, "aliases of depth one"), (&chain, "a chain of aliases"), (&kept, "a resolved chain")] {
        assert_eq!((shifts(f, 16), movabs(f)), ((1, 1), 0), "one mask through 20,000 value {what}: shl; shr, {:02x?}", f.code);
    }
    let cases = || probes().into_iter().map(|y| (0, y, y & m)).collect();
    run("value-alias-chain", &vec![(flat, cases()), (chain, cases()), (kept, cases())]);
}

#[test]
fn high_bits_zero_comparisons_match_shift_semantics() {
    let mut runs = vec![];
    for n in [0u32, 1, 28, 31, 32, 47, 48, 56, 62, 63, 64, 127] {
        for zext in [false, true] {
            for eq in [false, true] {
                let source = if zext { " q = trunc.i32 x\n v = uext.i64 q\n" } else { "" };
                let v = if zext { "v" } else { "x" };
                let cc = if eq { "eq" } else { "ne" };
                let f = compile(&format!("func @f(i64, i64) -> i64 export {{\nblock0(x: i64, y: i64):\n{source} n = iconst.i64 {n}\n z = iconst.i64 0\n m = ushr {v}, n\n c = icmp {cc} m, z\n r = uext.i64 c\n return r\n}}\n"));
                let cases = probes().into_iter().map(|x| {
                    let selected = if zext { x & u64::from(u32::MAX) } else { x };
                    let is_zero = selected.wrapping_shr(n) == 0;
                    (x, 0, u64::from(is_zero == eq))
                }).collect();
                runs.push((f, cases));
            }
        }
    }
    run("high-bits", &runs);
}
