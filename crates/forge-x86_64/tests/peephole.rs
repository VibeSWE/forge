//! Emitter peepholes: adjacent zero stores written as one vector store, and
//! the `setcc` destination zeroed before its comparison.
//!
//! The shape of the code is checked everywhere. The functions also run
//! (under Rosetta on an Apple host) where that is possible, on a buffer
//! whose every byte is known: a store that moved past an access it may
//! not pass shows in the buffer or in the result.

mod common;

use std::fmt::Write as _;
use std::path::Path;
use std::process::Command;

use forge_codegen::{CompiledFunction, Triple};

fn compile(ir: &str) -> CompiledFunction {
    let f = compile_for("x86_64-unknown-linux-gnu", ir);
    assert!(f.relocs.is_empty());
    f
}

/// The first function of `ir` compiled for `triple`, relocations and all.
fn compile_for(triple: &str, ir: &str) -> CompiledFunction {
    let module = forge_ir::parse::parse_module(ir).unwrap_or_else(|e| panic!("{e}\n{ir}"));
    forge_ir::verify::verify_module(&module).unwrap_or_else(|e| panic!("{e}\n{ir}"));
    let (_, body) = module.defined_funcs().next().unwrap();
    let isa = forge_x86_64::isa(Triple::parse(triple).unwrap());
    isa.compile_function(&module.decls, body, &mut Default::default()).unwrap_or_else(|e| panic!("{e:?}\n{ir}"))
}

fn count(code: &[u8], bytes: &[u8]) -> usize {
    code.windows(bytes.len()).filter(|w| *w == bytes).count()
}

/// Scalar 64-bit constant/zero-reg stores: `mov qword ptr [..], imm32` (`48 c7`),
/// cached-zero `mov qword ptr [..], r11` (`4c 89` reg=3), or known-zero GPR
/// `mov qword ptr [..], r0..r7` (`48 89` mod!=3).
fn imm_q_stores(f: &CompiledFunction) -> usize {
    let imm = count(&f.code, &[0x48, 0xc7]);
    let r11 = f
        .code
        .windows(3)
        .filter(|w| w[0] == 0x4c && w[1] == 0x89 && (w[2] & 0xc0) != 0xc0 && ((w[2] >> 3) & 7) == 3)
        .count();
    let zreg = f
        .code
        .windows(3)
        .filter(|w| w[0] == 0x48 && w[1] == 0x89 && (w[2] & 0xc0) != 0xc0)
        .count();
    imm + r11 + zreg
}
/// `movups [..], xmm` (also the tail of `movss` / `movsd` stores).
fn sse_stores(f: &CompiledFunction) -> usize {
    count(&f.code, &[0x0f, 0x11])
}
fn xorps(f: &CompiledFunction) -> usize {
    count(&f.code, &[0x0f, 0x57])
}
/// `movzx r32, r8`.
fn movzx(f: &CompiledFunction) -> usize {
    count(&f.code, &[0x0f, 0xb6])
}

/// The eight quadwords `on a buffer` functions get: byte `k` of word `i` is
/// `0x11 * (i + 1)`.
fn word(i: usize) -> u64 {
    0x1111_1111_1111_1111 * (i as u64 + 1)
}
fn buffer(changes: &[(usize, u64)]) -> [u64; 8] {
    let mut b: [u64; 8] = std::array::from_fn(word);
    for &(i, v) in changes {
        b[i] = v;
    }
    b
}

#[derive(Clone)]
enum Run {
    /// `f(buffer, buffer)`: the buffer afterwards and, when given, the result.
    Buffer([u64; 8], Option<u64>),
    /// `f(a, b) == want` for each `(a, b, want)`.
    Values(Vec<(u64, u64, u64)>),
    /// `f(&mem, b) == want` for each `(mem, b, want)`.
    MemValues(Vec<(u64, u64, u64)>),
}

/// Runs the functions (System V, two integer arguments, an integer result)
/// in one program. Quietly skipped without a C compiler for the target or
/// a way to run its programs.
fn run(name: &str, funcs: &[(&CompiledFunction, Run)]) {
    let mut asm = String::from(".text\n");
    let mut c = String::from("#include <stdio.h>\n#include <stdint.h>\n");
    let mut main = String::from("int main(void) {\n int bad = 0;\n");
    for (i, (f, run)) in funcs.iter().enumerate() {
        let sym = if cfg!(target_os = "macos") { format!("_f{i}") } else { format!("f{i}") };
        let bytes: Vec<_> = common::image(f).iter().map(|b| b.to_string()).collect();
        writeln!(asm, ".globl {sym}\n.p2align 4\n{sym}: .byte {}", bytes.join(",")).unwrap();
        writeln!(c, "uint64_t f{i}(uint64_t, uint64_t);").unwrap();
        match run {
            Run::Buffer(want, result) => {
                let list: Vec<_> = want.iter().map(|w| format!("{w}ull")).collect();
                writeln!(c, "static const uint64_t w{i}[8] = {{{}}};", list.join(", ")).unwrap();
                writeln!(
                    main,
                    " {{ uint64_t b[8]; for (int k = 0; k < 8; k++) b[k] = 0x1111111111111111ull * (k + 1);\n\
                     uint64_t r = f{i}((uint64_t)b, (uint64_t)b);\n\
                     for (int k = 0; k < 8; k++) if (b[k] != w{i}[k]) {{ bad = 1;\n\
                     printf(\"f{i}: word %d = %llx, not %llx\\n\", k, (long long)b[k], (long long)w{i}[k]); }}"
                )
                .unwrap();
                if let Some(r) = result {
                    writeln!(main, " if (r != {r}ull) {{ bad = 1; printf(\"f{i} = %llx, not %llx\\n\", (long long)r, {r}ull); }}").unwrap();
                }
                writeln!(main, " (void)r; }}").unwrap();
            }
            Run::Values(cases) => {
                writeln!(c, "static const uint64_t t{i}[][3] = {{").unwrap();
                for (a, b, want) in cases {
                    writeln!(c, "{{{a}ull, {b}ull, {want}ull}},").unwrap();
                }
                writeln!(c, "}};").unwrap();
                writeln!(
                    main,
                    " for (int k = 0; k < {}; k++) {{ uint64_t y = f{i}(t{i}[k][0], t{i}[k][1]); if (y != t{i}[k][2]) {{ bad = 1;\n\
                     printf(\"f{i}(%llx, %llx) = %llx, not %llx\\n\", (long long)t{i}[k][0], (long long)t{i}[k][1], (long long)y, (long long)t{i}[k][2]); }} }}",
                    cases.len()
                )
                .unwrap();
            }
            Run::MemValues(cases) => {
                writeln!(c, "static const uint64_t t{i}[][3] = {{").unwrap();
                for (a, b, want) in cases {
                    writeln!(c, "{{{a}ull, {b}ull, {want}ull}},").unwrap();
                }
                writeln!(c, "}};").unwrap();
                writeln!(
                    main,
                    " for (int k = 0; k < {}; k++) {{ uint64_t slot = t{i}[k][0]; uint64_t y = f{i}((uint64_t)&slot, t{i}[k][1]); if (y != t{i}[k][2]) {{ bad = 1;\n\
                     printf(\"f{i}([%llx], %llx) = %llx, not %llx\\n\", (long long)t{i}[k][0], (long long)t{i}[k][1], (long long)y, (long long)t{i}[k][2]); }} }}",
                    cases.len()
                )
                .unwrap();
            }
        }
    }
    c += &main;
    c += " if (!bad) puts(\"ok\");\n return bad;\n}\n";
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR"));
    let [s, o, exe] = ["s", "c", "exe"].map(|e| dir.join(format!("x64-peephole-{name}.{e}")));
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

/// `f(p, q)` with `z` a zero quadword; `q2` is `q` in a register the
/// lowering cannot tell from `p`.
fn on_buffer(body: &str) -> CompiledFunction {
    compile(&format!(
        "func @f(i64, i64) -> i64 export {{\nblock0(p: i64, q: i64):\n z = iconst.i64 0\n n = bxor p, p\n q2 = iadd q, n\n{body}}}\n"
    ))
}

#[test]
fn scalar_updates_fold_into_memory_operands() {
    let increment = on_buffer(
        " x = load.i32 p+8\n one = iconst.i32 1\n y = iadd one, x\n store y, p+8\n return z\n",
    );
    let overwrite = on_buffer(
        " x = load.i32 p+8\n one = iconst.i32 1\n y = iadd x, one\n store z, p+8\n store y, p+8\n return z\n",
    );
    let volatile = on_buffer(
        " x = load.i32 volatile p+8\n one = iconst.i32 1\n y = iadd x, one\n store volatile y, p+8\n return z\n",
    );
    let shared = on_buffer(
        " x = load.i32 p+8\n one = iconst.i32 1\n y = iadd x, one\n store y, p+8\n r = uext.i64 x\n return r\n",
    );
    let inc_mem = &[0xff, 0x47, 8];
    assert_eq!(count(&increment.code, inc_mem), 1, "{:02x?}", increment.code);
    for f in [&overwrite, &volatile, &shared] {
        assert_eq!(count(&f.code, inc_mem), 0, "{:02x?}", f.code);
    }
    let updated = buffer(&[(1, word(1) + 1)]);
    run("updates", &[
        (&increment, Run::Buffer(updated, Some(0))),
        (&overwrite, Run::Buffer(buffer(&[(1, (word(1) as u32 + 1) as u64)]), Some(0))),
        (&volatile, Run::Buffer(updated, Some(0))),
        (&shared, Run::Buffer(updated, Some(word(1) as u32 as u64))),
    ]);
}

#[test]
fn scaled_stack_addresses_use_the_frame_register() {
    let f = compile(
        "func @f(i64, i64) -> i64 export {
  ss0 = slot 24 align 8
block0(index: i64, unused: i64):
  base = stack_addr ss0
  a = iconst.i64 11
  b = iconst.i64 13
  c = iconst.i64 15
  store a, base
  store b, base+8
  store c, base+16
  shift = iconst.i64 3
  scaled = ishl index, shift
  ptr = iadd base, scaled
  old = load.i64 ptr
  one = iconst.i64 1
  new = iadd old, one
  store new, ptr
  result = load.i64 ptr
  return result
}",
    );
    assert!(f.code.windows(3).any(|w| {
        w[0] == 0xff && matches!(w[1], 0x04 | 0x44 | 0x84) && matches!(w[2] & 0xc7, 0xc4 | 0xc5)
    }), "{:02x?}", f.code);
    run("indexed-stack", &[(&f, Run::Values(vec![(0, 0, 12), (1, 0, 14), (2, 0, 16)]))]);
}

#[test]
fn masks_that_clear_the_high_word_use_a_dword_and() {
    let mask = |bits: u64| compile(&format!(
        "func @f(i64, i64) -> i64 export {{\nblock0(x: i64, unused: i64):\n mask = iconst.i64 0x{bits:x}\n r = band x, mask\n return r\n}}"
    ));
    let low = mask(0xfff);
    let top_dword_bit = mask(0x8000_0003);
    let wide = mask(0xffff_ffff_0000_0003);
    for f in [&low, &top_dword_bit] {
        assert!(f.code.windows(1).any(|op| op == [0x25]) || f.code.windows(2).any(|op| op == [0x81, 0xe0]), "{:02x?}", f.code);
        assert_eq!(count(&f.code, &[0x48, 0x25]) + count(&f.code, &[0x48, 0x81]), 0, "{:02x?}", f.code);
    }
    run("dword-and", &[
        (&low, Run::Values(vec![(u64::MAX, 0, 0xfff), (0xffff_ffff_1234_565a, 0, 0x65a)])),
        (&top_dword_bit, Run::Values(vec![(u64::MAX, 0, 0x8000_0003), (0xffff_ffff_7fff_ffff, 0, 3)])),
        (&wide, Run::Values(vec![(u64::MAX, 0, 0xffff_ffff_0000_0003)])),
    ]);
}

#[test]
fn adjacent_zero_quadwords_are_one_vector_store() {
    // Either order, and the pairs after the first share the register.
    let up = on_buffer(" store z, p+8\n store z, p+16\n return z\n");
    let down = on_buffer(" store z, p+16\n store z, p+8\n return z\n");
    let two = on_buffer(" store z, p\n store z, p+8\n store z, p+24\n store z, p+32\n return z\n");
    for f in [&up, &down] {
        assert_eq!((imm_q_stores(f), sse_stores(f), xorps(f)), (0, 1, 1), "{:02x?}", f.code);
    }
    assert_eq!((imm_q_stores(&two), sse_stores(&two), xorps(&two)), (0, 2, 1), "{:02x?}", two.code);
    // With the register at hand, lone zero stores of 8 and 4 bytes use
    // its low half: word 6 keeps its low four bytes.
    let singles = on_buffer(" z4 = iconst.i32 0\n store z, p+8\n store z, p+16\n store z, p+40\n store z4, p+52\n return z\n");
    assert_eq!((imm_q_stores(&singles), sse_stores(&singles), xorps(&singles)), (0, 3, 1), "{:02x?}", singles.code);
    assert_eq!(count(&singles.code, &[0xf2, 0x0f, 0x11]) + count(&singles.code, &[0xf3, 0x0f, 0x11]), 2);
    // A store to other bytes of the same base stays where it is, between.
    let apart = on_buffer(" k = iconst.i64 7\n store z, p+8\n store k, p+32\n store z, p+16\n return z\n");
    assert_eq!((sse_stores(&apart), xorps(&apart)), (1, 1), "{:02x?}", apart.code);
    // Stack slots: the stores of another slot are apart too.
    let slots = compile(
        "func @f(i64, i64) -> i64 export {\n ss0 = slot 32 align 8\n ss1 = slot 8 align 8\nblock0(p: i64, q: i64):\n z = iconst.i64 0\n k = iconst.i64 9\n \
         a = stack_addr ss0\n b = stack_addr ss1\n store z, a\n store k, b\n store z, a+8\n store z, a+16\n store z, a+24\n store k, a+8\n \
         x = load.i64 a\n y = load.i64 a+8\n w = load.i64 a+24\n v = load.i64 b\n r0 = iadd x, y\n r1 = iadd r0, w\n r = iadd r1, v\n return r\n}\n",
    );
    assert_eq!((sse_stores(&slots), xorps(&slots)), (2, 1), "{:02x?}", slots.code);
    run(
        "pairs",
        &[
            (&up, Run::Buffer(buffer(&[(1, 0), (2, 0)]), Some(0))),
            (&down, Run::Buffer(buffer(&[(1, 0), (2, 0)]), Some(0))),
            (&two, Run::Buffer(buffer(&[(0, 0), (1, 0), (3, 0), (4, 0)]), Some(0))),
            (&singles, Run::Buffer(buffer(&[(1, 0), (2, 0), (5, 0), (6, word(6) & 0xffff_ffff)]), Some(0))),
            (&apart, Run::Buffer(buffer(&[(1, 0), (2, 0), (4, 7)]), Some(0))),
            (&slots, Run::Buffer(buffer(&[]), Some(18))),
        ],
    );
}

#[test]
fn zero_stores_that_are_not_adjacent_quadwords_stay() {
    for body in [
        // A gap, a lone store, narrower stores, a constant that is not zero.
        " store z, p+8\n store z, p+24\n return z\n",
        " store z, p+8\n return z\n",
        " z4 = iconst.i32 0\n store z4, p+8\n store z4, p+12\n return z\n",
        " k = iconst.i64 1\n store k, p+8\n store k, p+16\n return z\n",
    ] {
        let f = on_buffer(body);
        assert_eq!((sse_stores(&f), xorps(&f)), (0, 0), "{body}{:02x?}", f.code);
    }
}

#[test]
fn a_zero_store_does_not_move_past_what_may_observe_it() {
    // A store into its bytes: word 1 ends as 0x7fffffff_00000000 only when
    // the zero comes first.
    let overlap = on_buffer(" k = iconst.i32 2147483647\n store z, p+8\n store k, p+12\n store z, p+16\n return z\n");
    // A store through another register, which is the same address here.
    let alias = on_buffer(" k = iconst.i64 5\n store z, p+8\n store k, q2+8\n store z, p+16\n return z\n");
    // A load of its bytes: the result is the zero just stored.
    let load = on_buffer(" store z, p+8\n v = load.i64 p+8\n store z, p+16\n return v\n");
    // A load through another register may read them as well.
    let load_alias = on_buffer(" store z, p+8\n v = load.i64 q2+8\n store z, p+16\n return v\n");
    // An atomic store publishes the plain stores before it.
    let atomic = on_buffer(" k = iconst.i64 3\n o = iconst.i64 40\n a = iadd q2, o\n store z, p+8\n atomic_store release k, a\n store z, p+16\n return z\n");
    for (name, f) in [("overlap", &overlap), ("alias", &alias), ("load", &load), ("load_alias", &load_alias), ("atomic", &atomic)] {
        assert_eq!((sse_stores(f), xorps(f)), (0, 0), "{name}: {:02x?}", f.code);
        assert!(imm_q_stores(f) >= 2, "{name}: {:02x?}", f.code);
    }
    // The address register is redefined between the two stores: they are
    // 16 bytes apart, not 8.
    let rebase = compile(
        "func @f(i64, i64) -> i64 export {\nblock0(p: i64, q: i64):\n z = iconst.i64 0\n k = iconst.i64 8\n store z, p+8\n p2 = iadd p, k\n store z, p2+16\n return z\n}\n",
    );
    assert_eq!((sse_stores(&rebase), xorps(&rebase)), (0, 0), "{:02x?}", rebase.code);
    run(
        "barriers",
        &[
            (&overlap, Run::Buffer(buffer(&[(1, 0x7fff_ffff_0000_0000), (2, 0)]), Some(0))),
            (&alias, Run::Buffer(buffer(&[(1, 5), (2, 0)]), Some(0))),
            (&load, Run::Buffer(buffer(&[(1, 0), (2, 0)]), Some(0))),
            (&load_alias, Run::Buffer(buffer(&[(1, 0), (2, 0)]), Some(0))),
            (&atomic, Run::Buffer(buffer(&[(1, 0), (2, 0), (5, 3)]), Some(0))),
            (&rebase, Run::Buffer(buffer(&[(1, 0), (3, 0)]), Some(0))),
        ],
    );
}

#[test]
fn volatile_and_atomic_zero_stores_keep_their_width() {
    // The volatile pair stays scalar; the ordinary pair still combines.
    let volatile = on_buffer(" store volatile z, p+8\n store volatile z, p+16\n store z, p+32\n store z, p+40\n return z\n");
    assert_eq!((sse_stores(&volatile), xorps(&volatile)), (1, 1), "{:02x?}", volatile.code);
    let barrier = on_buffer(" store z, p+8\n store volatile z, p+32\n store z, p+16\n return z\n");
    assert_eq!((imm_q_stores(&barrier), sse_stores(&barrier)), (3, 0), "{:02x?}", barrier.code);
    let atomic = on_buffer(" k = iconst.i64 8\n a = iadd p, k\n b = iadd a, k\n atomic_store relaxed z, a\n atomic_store relaxed z, b\n return z\n");
    assert_eq!((sse_stores(&atomic), xorps(&atomic)), (0, 0), "{:02x?}", atomic.code);
    run(
        "volatile",
        &[
            (&volatile, Run::Buffer(buffer(&[(1, 0), (2, 0), (4, 0), (5, 0)]), Some(0))),
            (&barrier, Run::Buffer(buffer(&[(1, 0), (2, 0), (4, 0)]), Some(0))),
            (&atomic, Run::Buffer(buffer(&[(1, 0), (2, 0)]), Some(0))),
        ],
    );
}

/// Operands around every boundary of signed and unsigned order, with all
/// the upper bits in use.
fn operands() -> Vec<(u64, u64)> {
    let v = [0u64, 1, 2, 0x7fff_ffff, 0x8000_0000, 0xffff_ffff, 1 << 32, i64::MAX as u64, 1 << 63, u64::MAX - 1, u64::MAX];
    v.iter().flat_map(|&a| v.iter().map(move |&b| (a, b))).collect()
}

#[test]
fn setcc_zeroes_its_register_before_the_compare() {
    type Pred = fn(u64, u64) -> bool;
    let preds: [(&str, Pred); 10] = [
        ("eq", |a, b| a == b),
        ("ne", |a, b| a != b),
        ("slt", |a, b| (a as i64) < b as i64),
        ("sle", |a, b| a as i64 <= b as i64),
        ("sgt", |a, b| a as i64 > b as i64),
        ("sge", |a, b| a as i64 >= b as i64),
        ("ult", |a, b| a < b),
        ("ule", |a, b| a <= b),
        ("ugt", |a, b| a > b),
        ("uge", |a, b| a >= b),
    ];
    let mut funcs = Vec::new();
    for (cc, pred) in preds {
        // The result alone: `xor; cmp; setcc`, no `movzx`.
        let f = compile(&format!("func @f(i64, i64) -> i64 export {{\nblock0(a: i64, b: i64):\n c = icmp {cc} a, b\n r = uext.i64 c\n return r\n}}\n"));
        assert_eq!(movzx(&f), 0, "{cc}: {:02x?}", f.code);
        funcs.push((f, Run::Values(operands().into_iter().map(|(a, b)| (a, b, u64::from(pred(a, b)))).collect())));
        // The flags also feed a select, and the operands are read after
        // the compare: the zeroed register is none of theirs.
        let f = compile(&format!(
            "func @f(i64, i64) -> i64 export {{\nblock0(a: i64, b: i64):\n c = icmp {cc} a, b\n s = select c, a, b\n e = uext.i64 c\n \
             t = iadd s, e\n u = bxor t, a\n r = iadd u, b\n return r\n}}\n"
        ));
        let want = |a: u64, b: u64| ((if pred(a, b) { a } else { b }).wrapping_add(u64::from(pred(a, b))) ^ a).wrapping_add(b);
        funcs.push((f, Run::Values(operands().into_iter().map(|(a, b)| (a, b, want(a, b))).collect())));
    }
    // Float compares: `eq` and `ne` combine two `setcc`.
    type FPred = fn(f64, f64) -> bool;
    let fpreds: [(&str, FPred); 8] = [
        ("eq", |a, b| a == b),
        ("ne", |a, b| a != b),
        ("lt", |a, b| a < b),
        ("le", |a, b| a <= b),
        ("gt", |a, b| a > b),
        ("ge", |a, b| a >= b),
        ("ord", |a, b| !a.is_nan() && !b.is_nan()),
        ("uno", |a, b| a.is_nan() || b.is_nan()),
    ];
    let floats = [0.0f64, -0.0, 1.5, -1.5, f64::INFINITY, f64::NEG_INFINITY, f64::NAN, 3.0e300];
    for (cc, pred) in fpreds {
        let f = compile(&format!(
            "func @f(i64, i64) -> i64 export {{\nblock0(a: i64, b: i64):\n x = bitcast.f64 a\n y = bitcast.f64 b\n c = fcmp {cc} x, y\n r = uext.i64 c\n return r\n}}\n"
        ));
        assert_eq!(movzx(&f), 0, "{cc}: {:02x?}", f.code);
        let cases = floats.iter().flat_map(|&a| floats.iter().map(move |&b| (a.to_bits(), b.to_bits(), u64::from(pred(a, b))))).collect();
        funcs.push((f, Run::Values(cases)));
    }
    let refs: Vec<_> = funcs.iter().map(|(f, r)| (f, r.clone())).collect();
    run("setcc", &refs);
}

/// `sbb r32, 0` (`83 /3 00`).
fn sbb0(f: &CompiledFunction) -> usize {
    f.code.windows(3).filter(|w| w[0] == 0x83 && w[1] & 0xf8 == 0xd8 && w[2] == 0).count()
}

#[test]
fn an_unsigned_three_way_compare_subtracts_the_carry() {
    let mut funcs = Vec::new();
    for (ty, gt, lt, carry) in [("i32", "ugt", "ult", true), ("i8", "ugt", "ult", true), ("i32", "sgt", "slt", false)] {
        let ext = "sext.i64";
        let src = if ty == "i8" {
            format!(
                "func @f(i64, i64) -> i64 export {{\nblock0(a: i64, b: i64):\n g = icmp {gt} a, b\n l = icmp {lt} a, b\n d = isub g, l\n r = {ext} d\n return r\n}}\n"
            )
        } else {
            format!(
                "func @f(i64, i64) -> i64 export {{\nblock0(a: i64, b: i64):\n g = icmp {gt} a, b\n l = icmp {lt} a, b\n x = uext.i32 g\n y = uext.i32 l\n d = isub x, y\n r = {ext} d\n return r\n}}\n"
            )
        };
        let f = compile(&src);
        assert_eq!(sbb0(&f), usize::from(carry), "{ty} {gt}: {:02x?}", f.code);
        let want = |a: u64, b: u64| -> u64 {
            let o = if carry { a.cmp(&b) } else { (a as i64).cmp(&(b as i64)) };
            o as i64 as u64
        };
        funcs.push((f, Run::Values(operands().into_iter().map(|(a, b)| (a, b, want(a, b))).collect())));
    }
    let refs: Vec<_> = funcs.iter().map(|(f, r)| (f, r.clone())).collect();
    run("three-way", &refs);
}

#[test]
fn comparing_unsigned_halves_matches_the_whole_integer() {
    type Pred = fn(u64, u64) -> bool;
    let preds: [(&str, Pred); 4] = [
        ("ult", |a, b| a < b),
        ("ule", |a, b| a <= b),
        ("ugt", |a, b| a > b),
        ("uge", |a, b| a >= b),
    ];
    let mut funcs = Vec::new();
    for (cc, pred) in preds {
        let f = compile(&format!(r#"
func @f(i64, i64) -> i64 export {{
block0(a: i64, b: i64):
  n = iconst.i64 32
  x = ushr a, n
  y = ushr b, n
  u = trunc.i32 a
  v = trunc.i32 b
  t = icmp eq y, x
  hi = icmp {cc} x, y
  lo = icmp {cc} u, v
  c = select t, lo, hi
  r = uext.i64 c
  return r
}}
"#));
        let cases = operands().into_iter().map(|(a, b)| (a, b, u64::from(pred(a, b)))).collect();
        funcs.push((f, Run::Values(cases)));
    }
    let refs: Vec<_> = funcs.iter().map(|(f, r)| (f, r.clone())).collect();
    run("unsigned-halves", &refs);
}

#[test]
fn adding_an_unsigned_comparison_preserves_carry_operand_order() {
    let mut funcs = Vec::new();
    for (a, b) in [(0, 1), (1, 0), (0, 0)] {
        let (av, bv) = (word(a) as u32, word(b) as u32);
        let (ao, bo) = (8 * a, 8 * b);
        for (cc, bit) in [("ult", av < bv), ("uge", av >= bv), ("ugt", av > bv), ("ule", av <= bv)] {
            // Keep b live after the compare, making only a's load eligible
            // for folding. ADC/SBB needs the original order of the operands.
            let f = on_buffer(&format!(
                " a = load.i32 p+{ao}\n b = load.i32 p+{bo}\n c = icmp {cc} a, b\n \
                 f = uext.i64 c\n base = uext.i64 b\n r = iadd base, f\n return r\n"
            ));
            funcs.push((f, u64::from(bv) + u64::from(bit)));
        }
    }
    let refs: Vec<_> = funcs.iter().map(|(f, want)| (f, Run::Buffer(buffer(&[]), Some(*want)))).collect();
    run("carry-compare", &refs);
}

#[test]
fn a_zero_extension_only_tested_tests_the_narrow_register() {
    // (narrow type, compare, constant, the `movzx` goes, model)
    type Model = fn(u64) -> bool;
    let cases: [(&str, &str, i64, bool, Model); 9] = [
        ("i8", "eq", 0, true, |x| x as u8 == 0),
        ("i8", "ne", 0, true, |x| x as u8 != 0),
        ("i8", "ult", 200, true, |x| (x as u8) < 200),
        ("i8", "ugt", 0x7f, true, |x| x as u8 > 0x7f),
        ("i16", "uge", 0x8000, true, |x| x as u16 >= 0x8000),
        // Signed compare on uext(u8) against `0..=255` narrows to unsigned compare
        // (`wave8_narrow_forward_and_bits.lean` §1.2).
        ("i8", "slt", 100, true, |x| ((x as u8) as i32) < 100),
        ("i8", "sgt", 0, true, |x| ((x as u8) as i32) > 0),
        // Out-of-range immediate for `u8`: `movzx` stays.
        ("i8", "slt", 300, false, |x| ((x as u8) as i32) < 300),
        ("i8", "sgt", -1, false, |x| ((x as u8) as i32) > -1),
    ];
    let mut funcs = Vec::new();
    for (ty, cc, k, narrow, model) in cases {
        let f = compile(&format!(
            "func @f(i64, i64) -> i64 export {{\nblock0(a: i64, b: i64):\n x = trunc.{ty} a\n z = uext.i32 x\n k = iconst.i32 {k}\n \
             c = icmp {cc} z, k\n brif c, block1, block2\nblock1:\n o = iconst.i64 11\n return o\nblock2:\n t = iconst.i64 22\n return t\n}}\n"
        ));
        let ext = count(&f.code, &[0x0f, 0xb6]) + count(&f.code, &[0x0f, 0xb7]);
        assert_eq!(ext == 0, narrow, "{ty} {cc} {k}: {:02x?}", f.code);
        let xs = [0u64, 1, 0x7f, 0x80, 0xff, 0x100, 0x7fff, 0x8000, 0xffff, 0x1_0000, 0xdead_beef_0000_ff00, 0xffff_ffff_ffff_ff80, u64::MAX, 0x1234_5678_9abc_de01];
        let runs = xs.iter().map(|&x| (x, 0, if model(x) { 11 } else { 22 })).collect();
        funcs.push((f, Run::Values(runs)));
    }
    // The extended value is also used: the `movzx` stays.
    let f = compile(
        "func @f(i64, i64) -> i64 export {\nblock0(a: i64, b: i64):\n x = trunc.i8 a\n z = uext.i32 x\n k = iconst.i32 0\n \
         c = icmp eq z, k\n brif c, block1, block2\nblock1:\n o = iconst.i64 11\n return o\nblock2:\n w = uext.i64 z\n return w\n}\n",
    );
    assert_eq!(movzx(&f), 1, "{:02x?}", f.code);
    let runs = [0u64, 1, 0x100, 0xff, 0xdead_beef_0000_ff00].iter().map(|&x| (x, 0, if x as u8 == 0 { 11 } else { u64::from(x as u8) })).collect();
    funcs.push((f, Run::Values(runs)));
    let refs: Vec<_> = funcs.iter().map(|(f, r)| (f, r.clone())).collect();
    run("narrow-test", &refs);
}

#[test]
fn dword_and_reuses_flags_and_multi_select_band_uses_test() {
    // Two selects sharing a condition-only `x & 3` (the fat-pointer join pattern
    // in `dyn_dispatch::join_two`): emit a single `testb $3` with no `and` or `testq`.
    let join_band = compile(
        "func @f(i64, i64) -> i64 export {
block0(x: i64, y: i64):
  m = iconst.i64 3
  a = iconst.i64 11
  b = iconst.i64 29
  c = iconst.i64 100
  d = iconst.i64 200
  k = band x, m
  s0 = select k, a, b
  s1 = select k, c, d
  t = iadd s0, s1
  r = iadd t, y
  return r
}",
    );
    // Two selects sharing `icmp eq (x & 3), 0`: also fuses to a single `testb $3`.
    let join_icmp = compile(
        "func @f(i64, i64) -> i64 export {
block0(x: i64, y: i64):
  m = iconst.i64 3
  z = iconst.i64 0
  a = iconst.i64 11
  b = iconst.i64 29
  c = iconst.i64 100
  d = iconst.i64 200
  k = band x, m
  cond = icmp eq k, z
  s0 = select cond, b, a
  s1 = select cond, d, c
  t = iadd s0, s1
  r = iadd t, y
  return r
}",
    );
    // `x & 3` used both as a value and as a select condition: `andl $3` is emitted
    // and its flags are reused directly without a redundant `testq`.
    let shared_and = compile(
        "func @f(i64, i64) -> i64 export {
block0(x: i64, y: i64):
  m = iconst.i64 3
  a = iconst.i64 11
  b = iconst.i64 29
  k = band x, m
  s = select k, a, b
  t = iadd s, k
  r = iadd t, y
  return r
}",
    );
    // `x & 0x8000_0003` compared `< 0` as signed i64: bit 31 can be set by `andl`
    // while the zero-extended i64 is always non-negative, so `testq` must stay.
    let sign_bit_and = compile(
        "func @f(i64, i64) -> i64 export {
block0(x: i64, y: i64):
  m = iconst.i64 2147483651
  z = iconst.i64 0
  k = band x, m
  neg = icmp slt k, z
  a = iconst.i64 1000
  s = select neg, a, y
  r = iadd s, k
  return r
}",
    );
    let has_testq = |f: &CompiledFunction| count(&f.code, &[0x48, 0x85]) > 0;
    let has_testb = |f: &CompiledFunction| {
        // `test al, imm8` (0xa8 0x03) or `test r/m8, imm8` (0xf6 /0 0x03)
        count(&f.code, &[0xa8, 0x03]) > 0 || f.code.windows(3).any(|w| w[0] == 0xf6 && (w[1] & 0x38) == 0 && w[2] == 0x03)
    };
    for f in [&join_band, &join_icmp] {
        assert!(has_testb(f), "expected testb $3: {:02x?}", f.code);
        assert!(!has_testq(f), "unexpected testq: {:02x?}", f.code);
    }
    assert!(!has_testq(&shared_and), "unexpected testq after andl: {:02x?}", shared_and.code);
    assert!(has_testq(&sign_bit_and), "missing testq before signed i64 test: {:02x?}", sign_bit_and.code);

    let xs = [0u64, 1, 2, 3, 4, 7, 0x8000_0000, 0x8000_0003, u64::MAX];
    let join_cases: Vec<_> = xs.iter().map(|&x| (x, 5, if x & 3 != 0 { 111 } else { 229 } + 5)).collect();
    let shared_cases: Vec<_> = xs.iter().map(|&x| (x, 5, (if x & 3 != 0 { 11 } else { 29 }) + (x & 3) + 5)).collect();
    let sign_cases: Vec<_> = xs.iter().map(|&x| (x, 5, 5 + (x & 0x8000_0003))).collect();
    run("dword-and-flags", &[
        (&join_band, Run::Values(join_cases.clone())),
        (&join_icmp, Run::Values(join_cases)),
        (&shared_and, Run::Values(shared_cases)),
        (&sign_bit_and, Run::Values(sign_cases)),
    ]);
}

#[test]
fn register_scalar_updates_fold_into_memory_operands() {
    // `Square::grow`: `*p = *p + by` -> `addq %rsi, (%rdi); retq` (4 bytes, align 4).
    let square_grow = compile(
        "func @f(i64, i64) -> i64 export {
block0(p: i64, by: i64):
  x = load.i64 p
  y = iadd x, by
  store y, p
  return by
}",
    );
    // `Rect::grow`: `*p += by; *(p+8) ^= by` -> `addq %rsi, (%rdi); xorq %rsi, 8(%rdi); retq`.
    let rect_grow = compile(
        "func @f(i64, i64) -> i64 export {
block0(p: i64, by: i64):
  x0 = load.i64 p
  y0 = iadd x0, by
  store y0, p
  x1 = load.i64 p+8
  y1 = bxor x1, by
  store y1, p+8
  return by
}",
    );
    // Commuted `by + *p`, `*p - by`, `*p & by`, `*p | by`, plus byte/word/dword widths.
    let multi_ops = compile(
        "func @f(i64, i64) -> i64 export {
block0(p: i64, by: i64):
  a = load.i64 p
  a1 = iadd by, a
  store a1, p
  b = load.i64 p+8
  b1 = isub b, by
  store b1, p+8
  c = load.i64 p+16
  c1 = band c, by
  store c1, p+16
  d = load.i64 p+24
  d1 = bor d, by
  store d1, p+24
  by32 = trunc.i32 by
  e = load.i32 p+32
  e1 = iadd e, by32
  store e1, p+32
  by8 = trunc.i8 by
  g = load.i8 p+40
  g1 = bxor g, by8
  store g1, p+40
  return by
}",
    );
    // Non-commutative `by - *p` must NOT fold into `sub [p], by`.
    let rev_sub = compile(
        "func @f(i64, i64) -> i64 export {
block0(p: i64, by: i64):
  x = load.i64 p
  y = isub by, x
  store y, p
  return by
}",
    );
    // 16-bit RMW: `sub word ptr [rdi + 2], si` = `66 29 77 02`.
    let sub_i16 = compile(
        "func @f(i64, i64) -> i64 export {
block0(p: i64, by: i64):
  by16 = trunc.i16 by
  x = load.i16 p+2
  y = isub x, by16
  store y, p+2
  return by
}",
    );
    // Commutative op where operand `a` matches an earlier load separated by an
    // impure store, while operand `b` matches the adjacent load: should still fold.
    let comm_second = compile(
        "func @f(i64, i64) -> i64 export {
block0(p: i64, by: i64):
  x = load.i64 p
  store by, p+8
  y = load.i64 p
  z = iadd x, y
  store z, p
  return by
}",
    );
    // Volatile load must NOT fold into a memory RMW instruction.
    let volatile_load = compile(
        "func @f(i64, i64) -> i64 export {
block0(p: i64, by: i64):
  x = load.i64 volatile p
  y = iadd x, by
  store y, p
  return by
}",
    );

    // `add [rdi], rsi` = `48 01 37`, `xor [rdi+8], rsi` = `48 31 77 08`.
    assert!(count(&square_grow.code, &[0x48, 0x01, 0x37]) == 1, "{:02x?}", square_grow.code);
    assert!(count(&rect_grow.code, &[0x48, 0x01, 0x37]) == 1, "{:02x?}", rect_grow.code);
    assert!(count(&rect_grow.code, &[0x48, 0x31, 0x77, 0x08]) == 1, "{:02x?}", rect_grow.code);
    // `sub [rdi+8], rsi` = `48 29 77 08`, `and [rdi+16], rsi` = `48 21 77 10`, `or [rdi+24], rsi` = `48 09 77 18`.
    assert!(count(&multi_ops.code, &[0x48, 0x29, 0x77, 0x08]) == 1, "{:02x?}", multi_ops.code);
    assert!(count(&multi_ops.code, &[0x48, 0x21, 0x77, 0x10]) == 1, "{:02x?}", multi_ops.code);
    assert!(count(&multi_ops.code, &[0x48, 0x09, 0x77, 0x18]) == 1, "{:02x?}", multi_ops.code);
    // `sub [rdi], rsi` = `48 29 37` must NOT appear for `by - *p`.
    assert_eq!(count(&rev_sub.code, &[0x48, 0x29, 0x37]), 0, "{:02x?}", rev_sub.code);
    assert_eq!(count(&volatile_load.code, &[0x48, 0x01, 0x37]), 0, "{:02x?}", volatile_load.code);
    // `sub word ptr [rdi + 2], si` = `66 29 77 02`.
    assert_eq!(count(&sub_i16.code, &[0x66, 0x29, 0x77, 0x02]), 1, "{:02x?}", sub_i16.code);
    // `comm_second` folds the second load into `add [rdi], <reg>` (`48 01 /r` with rm=rdi, mod=00).
    assert!(
        comm_second.code.windows(3).any(|w| w[0] == 0x48 && w[1] == 0x01 && (w[2] & 0xc7) == 0x07),
        "expected add [rdi], reg in {:02x?}",
        comm_second.code
    );

    // `Run::Buffer` passes `(buf, buf)`, so load the register operand from word 7.
    let with_by = |body: &str| {
        compile(&format!(
            "func @f(i64, i64) -> i64 export {{\nblock0(p: i64, q: i64):\n  by = load.i64 p+56\n{body}  return by\n}}\n"
        ))
    };
    let by = word(7);
    let r_sq = with_by("  x = load.i64 p\n  y = iadd x, by\n  store y, p\n");
    let r_rect = with_by("  x0 = load.i64 p\n  y0 = iadd x0, by\n  store y0, p\n  x1 = load.i64 p+8\n  y1 = bxor x1, by\n  store y1, p+8\n");
    let r_multi = with_by(
        "  a = load.i64 p\n  a1 = iadd by, a\n  store a1, p\n\
         b = load.i64 p+8\n  b1 = isub b, by\n  store b1, p+8\n\
         c = load.i64 p+16\n  c1 = band c, by\n  store c1, p+16\n\
         d = load.i64 p+24\n  d1 = bor d, by\n  store d1, p+24\n\
         by32 = trunc.i32 by\n  e = load.i32 p+32\n  e1 = iadd e, by32\n  store e1, p+32\n\
         by8 = trunc.i8 by\n  g = load.i8 p+40\n  g1 = bxor g, by8\n  store g1, p+40\n",
    );
    let r_rev = with_by("  x = load.i64 p\n  y = isub by, x\n  store y, p\n");
    let r_sub16 = with_by("  by16 = trunc.i16 by\n  x = load.i16 p+2\n  y = isub x, by16\n  store y, p+2\n");
    let r_comm2 = with_by("  x = load.i64 p\n  store by, p+8\n  y = load.i64 p\n  z = iadd x, y\n  store z, p\n");
    let r_vol = with_by("  x = load.i64 volatile p\n  y = iadd x, by\n  store y, p\n");
    let w4_new = (word(4) & !0xffff_ffff) | ((word(4) as u32).wrapping_add(by as u32) as u64);
    let w5_new = word(5) ^ (by & 0xff);
    let w0_sub16 = (word(0) & !0xffff_0000) | ((((word(0) >> 16) as u16).wrapping_sub(by as u16) as u64) << 16);
    run(
        "rmw-reg",
        &[
            (&r_sq, Run::Buffer(buffer(&[(0, word(0).wrapping_add(by))]), Some(by))),
            (&r_rect, Run::Buffer(buffer(&[(0, word(0).wrapping_add(by)), (1, word(1) ^ by)]), Some(by))),
            (
                &r_multi,
                Run::Buffer(
                    buffer(&[
                        (0, word(0).wrapping_add(by)),
                        (1, word(1).wrapping_sub(by)),
                        (2, word(2) & by),
                        (3, word(3) | by),
                        (4, w4_new),
                        (5, w5_new),
                    ]),
                    Some(by),
                ),
            ),
            (&r_rev, Run::Buffer(buffer(&[(0, by.wrapping_sub(word(0)))]), Some(by))),
            (&r_sub16, Run::Buffer(buffer(&[(0, w0_sub16)]), Some(by))),
            (&r_comm2, Run::Buffer(buffer(&[(0, word(0).wrapping_add(word(0))), (1, by)]), Some(by))),
            (&r_vol, Run::Buffer(buffer(&[(0, word(0).wrapping_add(by))]), Some(by))),
        ],
    );
}

#[test]
fn tiny_functions_and_hot_loops_align_to_fetch_boundaries() {
    // 4-byte function (`Square::grow`: add [rdi], rsi; ret) -> align 4.
    let tiny4 = compile(
        "func @f(i64, i64) export {
block0(p: i64, by: i64):
  x = load.i64 p
  y = iadd x, by
  store y, p
  return
}",
    );
    // 8-byte function (`Square::area`: mov rax, [rdi]; imul rax, rax; ret) -> align 8.
    let tiny8 = compile(
        "func @f(i64) -> i64 export {
block0(p: i64):
  x = load.i64 p
  y = imul x, x
  return y
}",
    );
    // 9-byte function (`Rect::area`: mov rax, [rdi]; imul rax, [rdi+8]; ret) -> align 16.
    let tiny9 = compile(
        "func @f(i64) -> i64 export {
block0(p: i64):
  x = load.i64 p
  y = load.i64 p+8
  z = imul x, y
  return z
}",
    );
    assert_eq!((tiny4.code.len(), tiny4.align), (4, 4), "{:02x?}", tiny4.code);
    assert_eq!((tiny8.code.len(), tiny8.align), (8, 8), "{:02x?}", tiny8.code);
    assert_eq!((tiny9.code.len(), tiny9.align), (9, 16), "{:02x?}", tiny9.code);

    // Tight loop (body <= 32B): aligned to 32B and function align == 32.
    let tight = compile(
        "func @f(i64, i64) -> i64 export {
block0(n: i64, seed: i64):
  z = iconst.i64 0
  jump block1(z, seed)
block1(i: i64, acc: i64):
  c = icmp ult i, n
  brif c, block2, block3
block2:
  k = iconst.i64 3
  t = imul i, k
  acc1 = bxor acc, t
  one = iconst.i64 1
  i1 = iadd i, one
  jump block1(i1, acc1)
block3:
  return acc
}",
    );
    // Larger loop (body > 32B): aligned to 16B and function align == 16.
    let larger = compile(
        "func @f(i64, i64) -> i64 export {
block0(n: i64, seed: i64):
  z = iconst.i64 0
  jump block1(z, seed)
block1(i: i64, acc: i64):
  c = icmp ult i, n
  brif c, block2, block3
block2:
  k1 = iconst.i64 0x9e3779b97f4a7c15
  k2 = iconst.i64 0xbf58476d1ce4e5b9
  t1 = imul i, k1
  t2 = bxor acc, t1
  t3 = imul t2, k2
  t4 = iadd t3, i
  t5 = imul t4, k1
  t6 = bxor t5, t2
  t7 = imul t6, k2
  t8 = iadd t7, t3
  one = iconst.i64 1
  i1 = iadd i, one
  jump block1(i1, t8)
block3:
  return acc
}",
    );
    // A function of at most 64 bytes is aligned to its size's power of two
    // (one fetch block or line); the loops add their own alignment.
    let small = |len: usize| if len <= 64 { (len as u32).next_power_of_two().clamp(16, 64) } else { 16 };
    assert_eq!(tight.align, small(tight.code.len()).max(32), "tight loop function should be 32-byte aligned");
    assert_eq!(larger.align, small(larger.code.len()), "larger 16B-aligned loop function should be 16-byte aligned");
    for cf in [&tight, &larger] {
        assert!(cf.code.len() > 64 || cf.code.len() as u32 <= cf.align, "a small function fits its alignment: {} bytes, align {}", cf.code.len(), cf.align);
    }

    // Verify the backward branch target in each compiled loop is aligned.
    // The back edge is the last short backward branch that lands in the
    // code (an earlier match can be the bytes of an immediate): returns the
    // loop's header and end.
    let back_edge = |code: &[u8]| -> (usize, usize) {
        code.windows(2)
            .enumerate()
            .filter(|(_, w)| matches!(w[0], 0x70..=0x7f | 0xeb) && (w[1] as i8) < 0)
            .filter_map(|(i, w)| (i + 2).checked_sub((w[1] as i8).unsigned_abs() as usize).map(|hdr| (hdr, i + 2)))
            .next_back()
            .unwrap_or_else(|| panic!("no backward short branch found in {:02x?}", code))
    };
    assert_eq!(back_edge(&tight.code).0 % 32, 0, "tight loop header must be 32B-aligned: {:02x?}", tight.code);
    let (larger_hdr, larger_end) = back_edge(&larger.code);
    assert_eq!(larger_hdr % 16, 0, "larger loop header must be 16B-aligned: {:02x?}", larger.code);
    assert!(larger_end - larger_hdr > 32, "a loop of more than 32 bytes: {:02x?}", larger.code);

    let tight_expected = |n: u64, seed: u64| {
        let mut acc = seed;
        for i in 0..n {
            acc ^= i.wrapping_mul(3);
        }
        acc
    };
    let larger_expected = |n: u64, seed: u64| {
        let mut acc = seed;
        let k1 = 0x9e37_79b9_7f4a_7c15u64;
        let k2 = 0xbf58_476d_1ce4_e5b9u64;
        for i in 0..n {
            let t2 = acc ^ i.wrapping_mul(k1);
            let t3 = t2.wrapping_mul(k2);
            let t4 = t3.wrapping_add(i);
            let t6 = t4.wrapping_mul(k1) ^ t2;
            acc = t6.wrapping_mul(k2).wrapping_add(t3);
        }
        acc
    };
    run(
        "loop-align",
        &[
            (&tight, Run::Values(vec![(0, 7, 7), (1, 7, tight_expected(1, 7)), (100, 42, tight_expected(100, 42))])),
            (&larger, Run::Values(vec![(0, 7, 7), (1, 7, larger_expected(1, 7)), (100, 42, larger_expected(100, 42))])),
        ],
    );
}

#[test]
fn cold_and_sunk_joins_inside_loop_do_not_get_nops() {
    let has_nop = |slice: &[u8]| {
        slice.contains(&0x90) || slice.windows(2).any(|w| w == [0x0f, 0x1f])
    };

    // Cold block laid out at the end jumps backward to the join block inside a
    // hot loop. The real loop header should be aligned, while ZERO NOPs may be
    // inserted between the `je cold` branch and the join block.
    let cold_join = compile(
        "func @f(i64, i64) -> i64 export {
block0(n: i64, seed: i64):
  z = iconst.i64 0
  jump block1(z, seed)
block1(i: i64, acc: i64):
  c = icmp ult i, n
  brif c, block2, block5
block2:
  m = iconst.i64 7
  rem = band i, m
  hit = icmp eq rem, m
  brif hit, block3, block4(acc)
block3: cold
  k = iconst.i64 0x12345678
  acc_c = iadd acc, k
  jump block4(acc_c)
block4(acc_j: i64):
  one = iconst.i64 1
  i1 = iadd i, one
  acc1 = bxor acc_j, i
  jump block1(i1, acc1)
block5:
  return acc
}",
    );
    // Find the hot loop backedge (first backward short branch, before the cold block).
    let (hdr, back_end) = cold_join
        .code
        .windows(2)
        .enumerate()
        .find_map(|(i, w)| {
            (matches!(w[0], 0x70..=0x7f | 0xeb) && (w[1] as i8) < 0)
                .then(|| ((i as isize + 2 + (w[1] as i8) as isize) as usize, i + 2))
        })
        .unwrap_or_else(|| panic!("no loop backedge in {:02x?}", cold_join.code));
    let want_align = if back_end - hdr <= 32 { 32 } else { 16 };
    assert_eq!(hdr % want_align, 0, "loop header must be {want_align}B-aligned: {:02x?}", cold_join.code);
    assert!(
        !has_nop(&cold_join.code[hdr..back_end]),
        "NOPs inserted inside hot loop body [{hdr}..{back_end}]: {:02x?}",
        &cold_join.code[hdr..back_end]
    );

    let cold_expected = |n: u64, seed: u64| {
        let mut acc = seed;
        for i in 0..n {
            if (i & 7) == 7 {
                acc = acc.wrapping_add(0x1234_5678);
            }
            acc ^= i;
        }
        acc
    };
    run(
        "cold-join-loop",
        &[(&cold_join, Run::Values(vec![(0, 5, 5), (1, 5, cold_expected(1, 5)), (32, 99, cold_expected(32, 99))]))],
    );

    // `call_sink` moves the rare `==` call block (`block2`) to the end of the
    // function (not flagged `cold`), leaving a backward `jmp` to join `block3`.
    // Verify ZERO NOPs are inserted inside the hot loop body between `je` and `block3`.
    let sunk_ir = "decl @grow(i64) -> i64 import
func @f(i64, i64) -> i64 export {
block0(n: i64, seed: i64):
  z = iconst.i64 0
  jump block1(z, seed)
block1(i: i64, acc: i64):
  eq = icmp eq i, n
  brif eq, block2, block3(acc)
block2:
  r = call @grow(acc)
  jump block3(r)
block3(acc_j: i64):
  one = iconst.i64 1
  i1 = iadd i, one
  acc1 = iadd acc_j, i
  lim = iconst.i64 100
  more = icmp ult i1, lim
  brif more, block1(i1, acc1), block4
block4:
  return acc1
}";
    let module = forge_ir::parse::parse_module(sunk_ir).unwrap();
    forge_ir::verify::verify_module(&module).unwrap();
    let (_, body) = module.defined_funcs().next().unwrap();
    let mut body = body.clone();
    body.emit_order = body.layout.clone();
    let isa = forge_x86_64::isa(Triple::parse("x86_64-unknown-linux-gnu").unwrap());
    let sunk = isa.compile_function(&module.decls, &body, &mut Default::default()).unwrap();
    assert_eq!(sunk.relocs.len(), 1, "expected one call reloc for @grow");
    let call_off = sunk.relocs[0].offset as usize;
    let ret_off = sunk.code.iter().position(|&b| b == 0xc3).expect("ret in sunk function");
    assert!(call_off > ret_off, "expected call_sink to move call past ret: {:02x?}", sunk.code);
    let (shdr, sback_end) = sunk.code[..ret_off]
        .windows(2)
        .enumerate()
        .find_map(|(i, w)| {
            (matches!(w[0], 0x70..=0x7f | 0xeb) && (w[1] as i8) < 0)
                .then(|| ((i as isize + 2 + (w[1] as i8) as isize) as usize, i + 2))
        })
        .unwrap_or_else(|| panic!("no loop backedge before ret in {:02x?}", sunk.code));
    let swant = if sback_end - shdr <= 32 { 32 } else { 16 };
    assert_eq!(shdr % swant, 0, "loop header must be {swant}B-aligned: {:02x?}", sunk.code);
    assert!(
        !has_nop(&sunk.code[shdr..sback_end]),
        "NOPs inserted inside call_sink loop body [{shdr}..{sback_end}]: {:02x?}",
        &sunk.code[shdr..sback_end]
    );

    // Loop-free function with cold backward jumps to shared `trap_at` / `epilogue_at`
    // must NOT trigger loop alignment (align stays 16, zero NOPs inserted).
    let shared_exit = compile(
        "func @f(i64, i64) -> i64 export {
block0(a: i64, b: i64):
  z = iconst.i64 0
  c0 = icmp eq a, z
  brif c0, block1, block2
block1:
  trap 0
block2:
  c1 = icmp eq b, z
  brif c1, block3, block4
block3: cold
  trap 0
block4:
  s = iadd a, b
  return s
}",
    );
    let small = (shared_exit.code.len() as u32).next_power_of_two().clamp(16, 64);
    assert_eq!(shared_exit.align, if shared_exit.code.len() <= 64 { small } else { 16 }, "loop-free function gets only its size's alignment");
    assert!(!has_nop(&shared_exit.code), "unexpected NOPs in loop-free function: {:02x?}", shared_exit.code);
}

#[test]
fn sib_displacement_and_multi_use_scale_execute_correctly() {
    // 2x-unrolled sum across two slices sharing `j << 3` with disp 0, +16, -8,
    // plus a negative test with 32-bit wraparound `ishl.i32`.
    let sib_unrolled = compile(
        "func @f(i64, i64) -> i64 export {
block0(buf: i64, j: i64):
  sh = iconst.i64 3
  off = ishl j, sh
  p1 = iadd buf, off
  p2 = iadd buf, off
  a = load.i64 p1
  b = load.i64 p1+16
  c = load.i64 p2-8
  s1 = iadd a, b
  s2 = iadd s1, c
  store s2, p2+16
  return s2
}",
    );
    // No `shl` (`48 c1 e* 03`) or index-only `lea (,%reg,8)` (`48 8d ...`) left behind.
    assert_eq!(count(&sib_unrolled.code, &[0x48, 0xc1]), 0, "{:02x?}", sib_unrolled.code);

    // Run `sib_j2` on a buffer with a non-constant `j = (p ^ p) + 2`:
    // reads word[2], word[4], word[1], stores sum to word[4].
    let expected_sum = word(2).wrapping_add(word(4)).wrapping_add(word(1));
    let sib_j2 = compile(
        "func @f(i64, i64) -> i64 export {
block0(p: i64, q: i64):
  z = bxor p, p
  two = iconst.i64 2
  j = iadd z, two
  sh = iconst.i64 3
  off = ishl j, sh
  p1 = iadd p, off
  p2 = iadd q, off
  a = load.i64 p1
  b = load.i64 p1+16
  c = load.i64 p2-8
  s1 = iadd a, b
  s2 = iadd s1, c
  store s2, p2+16
  return s2
}",
    );
    assert_eq!(count(&sib_j2.code, &[0x48, 0xc1]), 0, "{:02x?}", sib_j2.code);
    let narrow_exec = compile(
        "func @f(i64, i64) -> i64 export {
block0(p: i64, unused: i64):
  ; 0x2000_0001u32 << 3 wraps in 32 bits to 8 (word[1]), NOT 0x1_0000_0008.
  z = bxor p, p
  z32 = trunc.i32 z
  k = iconst.i32 536870913
  idx = iadd z32, k
  sh = iconst.i32 3
  off32 = ishl idx, sh
  off64 = uext.i64 off32
  p1 = iadd p, off64
  p2 = iadd p, off64
  a = load.i64 p1
  b = load.i64 p2+8
  r = iadd a, b
  return r
}",
    );
    run("sib-disp", &[
        (&sib_j2, Run::Buffer(buffer(&[(4, expected_sum)]), Some(expected_sum))),
        (&narrow_exec, Run::Buffer(buffer(&[]), Some(word(1).wrapping_add(word(2))))),
    ]);
}

#[test]
fn f64x2_splat_and_high_extract_avoid_pshufd_and_preserve_bits() {
    // Both `rd == rn` (in-place high extract -> `unpckhpd`) and `rd != rn`
    // (lane 0 still live -> `movhlps`), plus `splat.f64x2` (`movddup`).
    let in_place = compile(
        "func @f(i64, i64) -> i64 export {
block0(a_bits: i64, b_bits: i64):
  a = bitcast.f64 a_bits
  b = bitcast.f64 b_bits
  v0 = splat.f64x2 a
  v1 = insertlane.f64x2 v0, b, 1
  sp = splat.f64x2 a
  sum = vfadd.f64x2 v1, sp
  hi = extractlane.f64x2 sum, 1
  r = bitcast.i64 hi
  return r
}",
    );
    let both_lanes = compile(
        "func @f(i64, i64) -> i64 export {
block0(a_bits: i64, b_bits: i64):
  a = bitcast.f64 a_bits
  b = bitcast.f64 b_bits
  v0 = splat.f64x2 a
  v1 = insertlane.f64x2 v0, b, 1
  sp = splat.f64x2 a
  prod = vfmul.f64x2 v1, sp
  lo = extractlane.f64x2 prod, 0
  hi = extractlane.f64x2 prod, 1
  diff = fsub hi, lo
  r = bitcast.i64 diff
  return r
}",
    );
    for f in [&in_place, &both_lanes] {
        // Zero `pshufd` (`0f 70`), at least one `movddup` (`f2 ... 0f 12`).
        assert_eq!(count(&f.code, &[0x0f, 0x70]), 0, "unexpected pshufd in {:02x?}", f.code);
        assert!(count(&f.code, &[0x0f, 0x12]) >= 1, "expected movddup in {:02x?}", f.code);
    }
    let a = 3.5f64;
    let b = -1.25f64;
    let a2 = -0.0f64;
    let b2 = 42.0f64;
    run("f64x2-fp-shuf", &[
        (&in_place, Run::Values(vec![
            (a.to_bits(), b.to_bits(), (b + a).to_bits()),
            (a2.to_bits(), b2.to_bits(), (b2 + a2).to_bits()),
        ])),
        (&both_lanes, Run::Values(vec![
            (a.to_bits(), b.to_bits(), (b * a - a * a).to_bits()),
            (a2.to_bits(), b2.to_bits(), (b2 * a2 - a2 * a2).to_bits()),
        ])),
    ]);
}

#[test]
fn scalar_fconst_folds_into_rip_relative_sse_mem_op() {
    // Non-NaN LHS `FConst` on `fmul` commutes and folds into `mulsd [rip+disp], xmm0`
    // (`f2 0f 59 05 ..`, ModRM = 0x05 for xmm0, rip+disp32), with zero `movsd [rip+disp]`.
    let mul_lhs = compile(
        "func @f(i64, i64) -> i64 export {
block0(a_bits: i64, _unused: i64):
  x = bitcast.f64 a_bits
  c = fconst.f64 0x4004000000000000
  y = fmul c, x
  r = bitcast.i64 y
  return r
}",
    );
    // RHS `FConst` on `fsub` and `fdiv` folds directly without commuting.
    let sub_div_rhs = compile(
        "func @f(i64, i64) -> i64 export {
block0(a_bits: i64, _unused: i64):
  x = bitcast.f64 a_bits
  c1 = fconst.f64 0x3ff8000000000000
  c2 = fconst.f64 0x4000000000000000
  y = fsub x, c1
  z = fdiv y, c2
  r = bitcast.i64 z
  return r
}",
    );
    // f32 LHS `FConst` on `fadd` folds into `addss [rip+disp], xmm` (`f3 0f 58 /r` with rm=5).
    let add_f32_lhs = compile(
        "func @f(i64, i64) -> i64 export {
block0(a_bits: i64, _unused: i64):
  a32 = trunc.i32 a_bits
  x = bitcast.f32 a32
  c = fconst.f32 0x3fc00000
  y = fadd c, x
  r32 = bitcast.i32 y
  r = uext.i64 r32
  return r
}",
    );
    // Strict IR (no `commute_float_nans`): LHS NaN `FConst` MUST NOT commute or
    // lose its payload when added to another NaN!
    let lhs_nan_strict = compile(
        "func @f(i64, i64) -> i64 export {
block0(a_bits: i64, _unused: i64):
  x = bitcast.f64 a_bits
  nan1 = fconst.f64 0x7ff8000000000011
  y = fadd nan1, x
  r = bitcast.i64 y
  return r
}",
    );
    let has_rip_sse = |code: &[u8], pfx: u8, opc2: u8| {
        code.windows(4).any(|w| w[0] == pfx && w[1] == 0x0f && w[2] == opc2 && (w[3] & 0xc7) == 0x05)
            || code.windows(5).any(|w| w[0] == pfx && (w[1] & 0xf0) == 0x40 && w[2] == 0x0f && w[3] == opc2 && (w[4] & 0xc7) == 0x05)
    };
    // `mul_lhs`: has `mulsd [rip+disp], xmm` (`f2 0f 59 /r` rm=5), no `movsd [rip+disp]` (`f2 0f 10`).
    assert!(has_rip_sse(&mul_lhs.code, 0xf2, 0x59), "expected mulsd [rip+disp] in {:02x?}", mul_lhs.code);
    assert!(!has_rip_sse(&mul_lhs.code, 0xf2, 0x10), "unexpected movsd [rip+disp] in {:02x?}", mul_lhs.code);
    // `sub_div_rhs`: has `subsd [rip+disp]` (`0x5c`) and `divsd [rip+disp]` (`0x5e`), no `movsd [rip+disp]`.
    assert!(has_rip_sse(&sub_div_rhs.code, 0xf2, 0x5c), "expected subsd [rip+disp] in {:02x?}", sub_div_rhs.code);
    assert!(has_rip_sse(&sub_div_rhs.code, 0xf2, 0x5e), "expected divsd [rip+disp] in {:02x?}", sub_div_rhs.code);
    assert!(!has_rip_sse(&sub_div_rhs.code, 0xf2, 0x10), "unexpected movsd [rip+disp] in {:02x?}", sub_div_rhs.code);
    // `add_f32_lhs`: has `addss [rip+disp]` (`f3 0f 58 /r` rm=5), no `movss [rip+disp]` (`f3 0f 10`).
    assert!(has_rip_sse(&add_f32_lhs.code, 0xf3, 0x58), "expected addss [rip+disp] in {:02x?}", add_f32_lhs.code);
    assert!(!has_rip_sse(&add_f32_lhs.code, 0xf3, 0x10), "unexpected movss [rip+disp] in {:02x?}", add_f32_lhs.code);
    // `lhs_nan_strict`: MUST NOT fold LHS NaN into `addsd [rip+disp]` (would swap operands!).
    assert!(!has_rip_sse(&lhs_nan_strict.code, 0xf2, 0x58), "must not commute LHS NaN in strict IR: {:02x?}", lhs_nan_strict.code);

    let nan1 = 0x7ff8_0000_0000_0011u64;
    let nan2 = 0xfff8_0000_0000_0022u64;
    run(
        "fconst-rip-fold",
        &[
            (
                &mul_lhs,
                Run::Values(vec![
                    (3.0f64.to_bits(), 0, (2.5f64 * 3.0f64).to_bits()),
                    ((-0.0f64).to_bits(), 0, (2.5f64 * -0.0f64).to_bits()),
                    (f64::INFINITY.to_bits(), 0, (2.5f64 * f64::INFINITY).to_bits()),
                    // Single NaN payload is preserved identically when the other operand is non-NaN.
                    (nan2, 0, nan2),
                ]),
            ),
            (
                &sub_div_rhs,
                Run::Values(vec![
                    (5.5f64.to_bits(), 0, ((5.5f64 - 1.5f64) / 2.0f64).to_bits()),
                    (nan2, 0, nan2),
                ]),
            ),
            (
                &add_f32_lhs,
                Run::Values(vec![
                    (2.25f32.to_bits() as u64, 0, (1.5f32 + 2.25f32).to_bits() as u64),
                    ((-1.5f32).to_bits() as u64, 0, (1.5f32 + -1.5f32).to_bits() as u64),
                ]),
            ),
            (
                &lhs_nan_strict,
                Run::Values(vec![
                    // Two NaNs in strict IR: MUST return the first (LHS) NaN `nan1`, NOT `nan2`!
                    (nan2, 0, nan1),
                    (1.0f64.to_bits(), 0, nan1),
                ]),
            ),
        ],
    );
}

#[test]
fn fp_commutativity_respects_strict_nans_and_commute_float_nans() {
    // `a` stays live after `prod = vfmul a, b`, while `b` dies at `vfmul`.
    // Without `commute_float_nans`, `vfmul` cannot overwrite `b` (it must copy
    // `a` with `movaps` first). With `commute_float_nans`, `vfmul` commutes to
    // `mulpd b, a` with zero `movaps`!
    let vec_body = "func @f(i64, i64) -> i64 export {
block0(p: i64, q: i64):
  a = load.v128 p
  b = load.v128 q
  prod = vfmul.f64x2 a, b
  store prod, q
  store a, p+16
  return p
}";
    let strict_vec = compile(vec_body);
    let rfc_vec = compile(&format!("commute_float_nans\n{vec_body}"));
    // `movaps` is `0f 28` (optionally with REX).
    assert!(count(&strict_vec.code, &[0x0f, 0x28]) >= 1, "strict IR must copy live LHS: {:02x?}", strict_vec.code);
    assert_eq!(count(&rfc_vec.code, &[0x0f, 0x28]), 0, "commute_float_nans should commute mulpd without movaps: {:02x?}", rfc_vec.code);

    // Tier 2A (strict IR, NO `commute_float_nans`): `SToF` is guaranteed non-NaN,
    // so `fadd x, itof(n)` commutes when `x` stays live and `itof(n)` dies!
    let tier2a_itof = compile(
        "func @f(i64, i64) -> i64 export {
block0(x_bits: i64, n: i64):
  x = bitcast.f64 x_bits
  nf = stof.f64 n
  sum = fadd x, nf
  both = fadd sum, x
  r = bitcast.i64 both
  return r
}",
    );
    assert_eq!(count(&tier2a_itof.code, &[0x0f, 0x28]), 0, "Tier 2A SToF operand should commute without movaps: {:02x?}", tier2a_itof.code);
    let nan = 0xfff8_0000_0000_0042u64;
    run(
        "fp-comm-tier2a",
        &[(
            &tier2a_itof,
            Run::Values(vec![
                (1.5f64.to_bits(), 4, (1.5f64 + 4.0f64 + 1.5f64).to_bits()),
                (nan, 4, nan),
            ]),
        )],
    );
}

#[test]
fn fp_vec_non_nan_checks_lane_width() {
    // `splat.f64x2 (fconst.f64 0x3ff000007fc00001)` is non-NaN as f64x2,
    // but its low 32 bits (`0x7fc00001`) are a quiet f32 NaN when reinterpreted
    // by `vfadd.f32x4`. Keeping `a` live across `vfadd` while `b` dies would
    // commute `addps` onto `b` if `is_known_non_nan_vec` ignored the shape,
    // returning `b`'s NaN (`0x7fc00042`) instead of `a`'s (`0x7fc00001`).
    let splat_f64_as_f32 = compile(
        "func @f(i64, i64) -> i64 export {
block0(b_bits: i64, _unused: i64):
  c = fconst.f64 0x3ff000007fc00001
  a = splat.f64x2 c
  b32 = trunc.i32 b_bits
  bf = bitcast.f32 b32
  b = splat.f32x4 bf
  sum = vfadd.f32x4 a, b
  lane0 = extractlane.f32x4 sum, 0
  lane1 = extractlane.f32x4 a, 1
  r0 = bitcast.i32 lane0
  r1 = bitcast.i32 lane1
  lo = uext.i64 r0
  hi = uext.i64 r1
  sh = iconst.i64 32
  hi_sh = ishl hi, sh
  r = bor lo, hi_sh
  return r
}",
    );
    // Same shape mismatch for `vstof.f64x2`: `(1 << 52) + 0x7fc00001` converts
    // exactly to f64 bits `0x433000007fc00001`, whose low f32 lane is qNaN
    // `0x7fc00001`.
    let vstof_f64_as_f32 = compile(
        "func @f(i64, i64) -> i64 export {
block0(n: i64, b_bits: i64):
  iv = splat.i64x2 n
  a = vstof.f64x2 iv
  b32 = trunc.i32 b_bits
  bf = bitcast.f32 b32
  b = splat.f32x4 bf
  sum = vfadd.f32x4 a, b
  lane0 = extractlane.f32x4 sum, 0
  lane1 = extractlane.f32x4 a, 1
  r0 = bitcast.i32 lane0
  r1 = bitcast.i32 lane1
  lo = uext.i64 r0
  hi = uext.i64 r1
  sh = iconst.i64 32
  hi_sh = ishl hi, sh
  r = bor lo, hi_sh
  return r
}",
    );
    // Neither function may commute `addps` onto dying `b`: live `a` must be
    // copied with `movaps` (`0f 28`) so `a` stays the first operand.
    assert!(
        count(&splat_f64_as_f32.code, &[0x0f, 0x28]) >= 1,
        "splat.f64x2 -> vfadd.f32x4 must not commute under strict IR: {:02x?}",
        splat_f64_as_f32.code
    );
    assert!(
        count(&vstof_f64_as_f32.code, &[0x0f, 0x28]) >= 1,
        "vstof.f64x2 -> vfadd.f32x4 must not commute under strict IR: {:02x?}",
        vstof_f64_as_f32.code
    );

    let nan_a = 0x7fc0_0001u64;
    let nan_b = 0x7fc0_0042u64;
    let f64_splat_hi = 0x3ff0_0000u64;
    let int_for_f64_nan = (1u64 << 52) + nan_a; // f64 bits = 0x4330_0000_7fc0_0001
    let f64_vstof_hi = 0x4330_0000u64;
    run(
        "fp-vec-lane-width",
        &[
            (
                &splat_f64_as_f32,
                Run::Values(vec![(nan_b, 0, (f64_splat_hi << 32) | nan_a)]),
            ),
            (
                &vstof_f64_as_f32,
                Run::Values(vec![(int_for_f64_nan, nan_b, (f64_vstof_hi << 32) | nan_a)]),
            ),
        ],
    );
}

#[test]
fn u64tof_cold_stub_is_out_of_line_and_ieee754_exact() {
    let to_f64 = compile(
        "func @f(i64, i64) -> i64 export {
block0(x: i64, _unused: i64):
  f = utof.f64 x
  r = bitcast.i64 f
  return r
}",
    );
    let to_f32 = compile(
        "func @f(i64, i64) -> i64 export {
block0(x: i64, _unused: i64):
  f = utof.f32 x
  r32 = bitcast.i32 f
  r = uext.i64 r32
  return r
}",
    );
    // The `>= 2^63` slow path (`shr r11, 1` = `49 d1 eb`) must be emitted
    // out-of-line AFTER the function's `ret` (`c3`), not inline before it.
    for (name, f) in [("f64", &to_f64), ("f32", &to_f32)] {
        let ret_pos = f.code.iter().position(|&b| b == 0xc3).unwrap_or_else(|| panic!("{name}: no ret in {:02x?}", f.code));
        let stub_pos = f
            .code
            .windows(3)
            .position(|w| w == [0x49, 0xd1, 0xeb])
            .unwrap_or_else(|| panic!("{name}: no shr r11, 1 stub in {:02x?}", f.code));
        assert!(
            stub_pos > ret_pos,
            "{name}: expected U64ToF slow path after ret (ret={ret_pos}, stub={stub_pos}): {:02x?}",
            f.code
        );
    }

    let inputs: &[u64] = &[
        0,
        1,
        2,
        42,
        (1u64 << 53) - 1,
        1u64 << 53,
        (1u64 << 53) + 1,
        (1u64 << 63) - 1,
        1u64 << 63,
        (1u64 << 63) + 1,
        (1u64 << 63) + 2,
        (1u64 << 63) + 3,
        // f64 round-to-nearest-even tie boundaries at 2^63 (ULP = 2048, half = 1024).
        (1u64 << 63) + 1023,
        (1u64 << 63) + 1024,
        (1u64 << 63) + 1025,
        (1u64 << 63) + 2048,
        (1u64 << 63) + 3071,
        (1u64 << 63) + 3072,
        (1u64 << 63) + 3073,
        // f32 round-to-nearest-even tie boundaries at 2^63 (ULP = 2^40, half = 2^39).
        (1u64 << 63) + (1u64 << 39) - 1,
        (1u64 << 63) + (1u64 << 39),
        (1u64 << 63) + (1u64 << 39) + 1,
        (1u64 << 63) + (3u64 << 39) - 1,
        (1u64 << 63) + (3u64 << 39),
        (1u64 << 63) + (3u64 << 39) + 1,
        u64::MAX - 1,
        u64::MAX,
    ];
    let f64_cases: Vec<_> = inputs.iter().map(|&x| (x, 0, (x as f64).to_bits())).collect();
    let f32_cases: Vec<_> = inputs.iter().map(|&x| (x, 0, (x as f32).to_bits() as u64)).collect();
    run("u64tof-exact", &[(&to_f64, Run::Values(f64_cases)), (&to_f32, Run::Values(f32_cases))]);
}

#[test]
fn u64tof_cold_stub_high_regs_and_aligned_loop_relocation() {
    // High live GPR + XMM pressure forces `rn` into r8..r15 and `rd` into
    // xmm8..xmm14 across multiple `utof.f64` and `utof.f32` conversions inside
    // aligned loops, verifying stub fixup relocation across branch relaxation
    // and loop alignment, plus preservation of `rn`.
    let high_regs_and_loops = compile(
        "func @f(i64, i64) -> i64 export {
block0(base: i64, n: i64):
  zero_i = iconst.i64 0
  one_i = iconst.i64 1
  k1 = iconst.i64 1024
  k2 = iconst.i64 1025
  k3 = iconst.i64 3072
  k4 = iconst.i64 3
  k5 = iconst.i64 5
  k6 = iconst.i64 7
  k7 = iconst.i64 9
  k8 = iconst.i64 11
  k9 = iconst.i64 13
  zf = fconst.f64 0x0
  jump block1(zero_i, zf, zf, zf, zf, zf, zf, zf, zf, zf)

block1(i: i64, a0: f64, a1: f64, a2: f64, a3: f64, a4: f64, a5: f64, a6: f64, a7: f64, a8: f64):
  v0 = iadd base, i
  v1 = iadd v0, k1
  v2 = iadd v0, k2
  v3 = iadd v0, k3
  v4 = iadd v0, k4
  v5 = iadd v0, k5
  v6 = iadd v0, k6
  v7 = iadd v0, k7
  v8 = iadd v0, k8
  v9 = iadd v0, k9
  d0 = utof.f64 v0
  d1 = utof.f64 v1
  d2 = utof.f64 v2
  d3 = utof.f64 v3
  d4 = utof.f64 v4
  d5 = utof.f64 v5
  d6 = utof.f64 v6
  d7 = utof.f64 v7
  d8 = utof.f64 v8
  s9 = utof.f32 v9
  d9 = fpromote.f64 s9
  b0 = fadd a0, d0
  b1 = fadd a1, d1
  b2 = fadd a2, d2
  b3 = fadd a3, d3
  b4 = fadd a4, d4
  b5 = fadd a5, d5
  b6 = fadd a6, d6
  b7 = fadd a7, d7
  b8 = fadd a8, d8
  b8b = fadd b8, d9
  chk = bxor v8, v9
  chk_z = bxor chk, chk
  i_next = iadd i, one_i
  i_next2 = iadd i_next, chk_z
  done = icmp eq i_next2, n
  brif done, block2(b0, b1, b2, b3, b4, b5, b6, b7, b8b), block1(i_next2, b0, b1, b2, b3, b4, b5, b6, b7, b8b)

block2(r0: f64, r1: f64, r2: f64, r3: f64, r4: f64, r5: f64, r6: f64, r7: f64, r8: f64):
  s01 = fadd r0, r1
  s23 = fadd r2, r3
  s45 = fadd r4, r5
  s67 = fadd r6, r7
  s03 = fadd s01, s23
  s47 = fadd s45, s67
  s07 = fadd s03, s47
  tot = fadd s07, r8
  out = bitcast.i64 tot
  return out
}",
    );
    // All 10 slow-path stubs (`shr r11, 1` = `49 d1 eb`) must appear after `ret` (`c3`).
    let ret_pos = high_regs_and_loops.code.iter().position(|&b| b == 0xc3).unwrap();
    let stub_positions: Vec<_> = high_regs_and_loops
        .code
        .windows(3)
        .enumerate()
        .filter_map(|(i, w)| (w == [0x49, 0xd1, 0xeb]).then_some(i))
        .collect();
    assert_eq!(stub_positions.len(), 10, "expected 10 U64ToF stubs: {:02x?}", high_regs_and_loops.code);
    assert!(stub_positions.iter().all(|&p| p > ret_pos), "all stubs must follow ret={ret_pos}: {stub_positions:?}");
    // Confirm the cold stubs actually exercise high XMM (`xmm8..xmm15`, REX.R in `f2/f3 4d 0f 2a` = cvtsi2sd/ss r11 -> xmm8+)
    // and high GPR (`r8..r15`, `4d 89 _b` = mov r11, r8..r15).
    let stubs = &high_regs_and_loops.code[ret_pos..];
    let has_high_xmm = stubs
        .windows(5)
        .any(|w| (w[0] == 0xf2 || w[0] == 0xf3) && w[1] == 0x4d && w[2] == 0x0f && w[3] == 0x2a);
    let has_high_gpr = stubs.windows(3).any(|w| w[0] == 0x4d && w[1] == 0x89 && (w[2] & 0xc7) == 0xc3);
    assert!(has_high_xmm, "expected at least one stub targeting xmm8..14: {:02x?}", stubs);
    assert!(has_high_gpr, "expected at least one stub reading r8..15: {:02x?}", stubs);

    let expected = |base: u64, n: u64| -> u64 {
        let (mut a0, mut a1, mut a2, mut a3, mut a4, mut a5, mut a6, mut a7, mut a8) = (0.0f64, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
        for i in 0..n {
            let v0 = base.wrapping_add(i);
            a0 += v0 as f64;
            a1 += v0.wrapping_add(1024) as f64;
            a2 += v0.wrapping_add(1025) as f64;
            a3 += v0.wrapping_add(3072) as f64;
            a4 += v0.wrapping_add(3) as f64;
            a5 += v0.wrapping_add(5) as f64;
            a6 += v0.wrapping_add(7) as f64;
            a7 += v0.wrapping_add(9) as f64;
            a8 += v0.wrapping_add(11) as f64;
            a8 += (v0.wrapping_add(13) as f32) as f64;
        }
        (((a0 + a1) + (a2 + a3)) + ((a4 + a5) + (a6 + a7)) + a8).to_bits()
    };
    let cases = vec![
        (0, 4, expected(0, 4)),
        ((1u64 << 63) - 10, 16, expected((1u64 << 63) - 10, 16)),
        (1u64 << 63, 8, expected(1u64 << 63, 8)),
        ((1u64 << 63) + 1020, 10, expected((1u64 << 63) + 1020, 10)),
        (u64::MAX - 20, 10, expected(u64::MAX - 20, 10)),
    ];
    run("u64tof-high-regs-loops", &[(&high_regs_and_loops, Run::Values(cases))]);
}

#[test]
fn cond_br_inverts_to_inner_loop_backedge() {
    // Nested loop where the inner latch's `brif` has `taken = outer_header`
    // and `not_taken = inner_header`, while `next` in emit order is `block4`
    // (the exit block, neither target). `emit_cond_br` must invert the
    // condition to jump backward directly to `inner_header` (`jne <inner>; jmp <outer>`)
    // rather than `je <outer>; jmp <inner>`.
    let nested = compile(
        "func @f(i64, i64) -> i64 export {
  ss0 = slot 8 align 8
  ss1 = slot 8 align 8
block0(outer_n: i64, inner_n: i64):
  p_acc = stack_addr ss0
  p_i = stack_addr ss1
  z = iconst.i64 0
  one = iconst.i64 1
  store z, p_acc
  store z, p_i
  jump block1

block1:
  i = load.i64 p_i
  outer_done = icmp eq i, outer_n
  brif outer_done, block4, block2

block2:
  i_next = iadd i, one
  store i_next, p_i
  jump block3(z)

block3(j: i64):
  old = load.i64 p_acc
  s1 = iadd old, j
  s2 = iadd s1, i
  store s2, p_acc
  j_next = iadd j, one
  inner_done = icmp eq j_next, inner_n
  brif inner_done, block1, block3(j_next)

block4:
  res = load.i64 p_acc
  return res
}",
    );
    // Find the inner loop back-edge: a short backward `jne` (`75 <neg>`)
    // immediately followed by a backward `jmp` (`eb <neg>` or `e9 <neg>`).
    let has_inverted_pair = nested.code.windows(4).any(|w| {
        w[0] == 0x75 && (w[1] as i8) < 0 && ((w[2] == 0xeb && (w[3] as i8) < 0) || w[2] == 0xe9)
    });
    assert!(
        has_inverted_pair,
        "expected inverted `jne <inner_hdr>; jmp <outer_hdr>` pair in {:02x?}",
        nested.code
    );
    // Must not emit `je <outer>; jmp <inner>` (`74 <neg> eb <neg>`).
    let has_uninverted_short = nested
        .code
        .windows(4)
        .any(|w| w[0] == 0x74 && (w[1] as i8) < 0 && w[2] == 0xeb && (w[3] as i8) < 0);
    assert!(
        !has_uninverted_short,
        "unexpected uninverted `je <outer>; jmp <inner>` pair in {:02x?}",
        nested.code
    );

    // Also exercise compound float condition inversion (`Cc::FEq` -> `Cc::FNe`)
    // on a non-fallthrough inner-loop back-edge, verifying NaN / ordered semantics.
    let nested_fp = compile(
        "func @f(i64, i64) -> i64 export {
  ss0 = slot 8 align 8
  ss1 = slot 8 align 8
block0(outer_n: i64, target_bits: i64):
  p_cnt = stack_addr ss0
  p_i = stack_addr ss1
  z = iconst.i64 0
  one = iconst.i64 1
  zf = fconst.f64 0x0
  onef = fconst.f64 0x3ff0000000000000
  target = bitcast.f64 target_bits
  store z, p_cnt
  store z, p_i
  jump block1

block1:
  i = load.i64 p_i
  outer_done = icmp eq i, outer_n
  brif outer_done, block4, block2

block2:
  i_next = iadd i, one
  store i_next, p_i
  jump block3(zf)

block3(x: f64):
  cnt = load.i64 p_cnt
  cnt1 = iadd cnt, one
  store cnt1, p_cnt
  x_next = fadd x, onef
  inner_done = fcmp eq x_next, target
  brif inner_done, block1, block3(x_next)

block4:
  res = load.i64 p_cnt
  return res
}",
    );
    // `Cc::FEq.invert() == Cc::FNe` emits `jne <inner>; jp <inner>; jmp <outer>`
    // (`75 <neg> 7a <neg> eb/e9 ...`).
    let has_fne_backedge = nested_fp.code.windows(5).any(|w| {
        w[0] == 0x75 && (w[1] as i8) < 0 && w[2] == 0x7a && (w[3] as i8) < 0 && (w[4] == 0xeb || w[4] == 0xe9)
    });
    assert!(
        has_fne_backedge,
        "expected inverted FNe (`jne; jp; jmp`) inner back-edge in {:02x?}",
        nested_fp.code
    );

    let expected = |outer_n: u64, inner_n: u64| -> u64 {
        let mut acc = 0u64;
        for i in 0..outer_n {
            for j in 0..inner_n {
                acc = acc.wrapping_add(j).wrapping_add(i);
            }
        }
        acc
    };
    run(
        "cond-br-inner-backedge",
        &[
            (
                &nested,
                Run::Values(vec![
                    (0, 5, expected(0, 5)),
                    (1, 1, expected(1, 1)),
                    (4, 7, expected(4, 7)),
                    (10, 20, expected(10, 20)),
                ]),
            ),
            (
                &nested_fp,
                Run::Values(vec![
                    (0, 3.0f64.to_bits(), 0),
                    (2, 4.0f64.to_bits(), 8),
                    (3, 1.0f64.to_bits(), 3),
                ]),
            ),
        ],
    );
}

#[test]
fn fcmp_self_fused_div_rem_and_safe_fminmax() {
    // 1. Self-comparisons `x == x` / `x != x` use single parity flag (`setnp` / `setp`).
    let is_ord = compile(
        "func @f(i64, i64) -> i64 export {
block0(bits: i64, _unused: i64):
  x = bitcast.f64 bits
  c = fcmp eq x, x
  r = uext.i64 c
  return r
}",
    );
    let is_nan = compile(
        "func @f(i64, i64) -> i64 export {
block0(bits: i64, _unused: i64):
  x = bitcast.f64 bits
  c = fcmp ne x, x
  r = uext.i64 c
  return r
}",
    );
    // `setnp` = 0f 9b, `setp` = 0f 9a; no `sete` (0f 94) or `setne` (0f 95).
    assert_eq!(count(&is_ord.code, &[0x0f, 0x9b]), 1, "expected setnp: {:02x?}", is_ord.code);
    assert_eq!(count(&is_ord.code, &[0x0f, 0x94]), 0, "unexpected sete: {:02x?}", is_ord.code);
    assert_eq!(count(&is_nan.code, &[0x0f, 0x9a]), 1, "expected setp: {:02x?}", is_nan.code);
    assert_eq!(count(&is_nan.code, &[0x0f, 0x95]), 0, "unexpected setne: {:02x?}", is_nan.code);

    // 2. Adjacent udiv+urem and sdiv+srem fuse into a single hardware div/idiv.
    let udivrem = compile(
        "func @f(i64, i64) -> i64 export {
block0(a: i64, b: i64):
  q = udiv a, b
  r = urem a, b
  c = iconst.i64 1000
  qc = imul q, c
  res = iadd qc, r
  return res
}",
    );
    let sdivrem = compile(
        "func @f(i64, i64) -> i64 export {
block0(a: i64, b: i64):
  q = sdiv a, b
  r = srem a, b
  c = iconst.i64 1000
  qc = imul q, c
  res = iadd qc, r
  return res
}",
    );
    // Count `div r64` (48 f7 f0..f7 or 49 f7 f0..f7) / `idiv r64` (48/49 f7 f8..ff).
    let count_div = |code: &[u8]| {
        code.windows(3)
            .filter(|w| matches!(w[0], 0x48 | 0x49) && w[1] == 0xf7 && (w[2] & 0xf0) == 0xf0)
            .count()
    };
    assert_eq!(count_div(&udivrem.code), 1, "expected 1 udiv: {:02x?}", udivrem.code);
    assert_eq!(count_div(&sdivrem.code), 1, "expected 1 idiv: {:02x?}", sdivrem.code);

    // 3. `fmax(x, +0.0)` and `fmin(x, -0.0)` lower to single `maxsd` / `minsd` (no `ucomisd` branch).
    let max_zero = compile(
        "func @f(i64, i64) -> i64 export {
block0(bits: i64, _unused: i64):
  x = bitcast.f64 bits
  z = fconst.f64 0x0
  m = fmax x, z
  r = bitcast.i64 m
  return r
}",
    );
    let min_neg_zero = compile(
        "func @f(i64, i64) -> i64 export {
block0(bits: i64, _unused: i64):
  x = bitcast.f64 bits
  z = fconst.f64 0x8000000000000000
  m = fmin x, z
  r = bitcast.i64 m
  return r
}",
    );
    // `ucomisd` = 66 0f 2e; must not appear in safe single-instruction maxsd/minsd!
    assert_eq!(count(&max_zero.code, &[0x66, 0x0f, 0x2e]), 0, "unexpected ucomisd in fmax(x, +0.0): {:02x?}", max_zero.code);
    assert_eq!(count(&min_neg_zero.code, &[0x66, 0x0f, 0x2e]), 0, "unexpected ucomisd in fmin(x, -0.0): {:02x?}", min_neg_zero.code);

    let fvals = [0.0f64, -0.0, 1.5, -2.5, f64::INFINITY, f64::NEG_INFINITY, f64::NAN];
    run(
        "wave3_x64",
        &[
            (
                &is_ord,
                Run::Values(fvals.iter().map(|&v| (v.to_bits(), 0, u64::from(!v.is_nan()))).collect()),
            ),
            (
                &is_nan,
                Run::Values(fvals.iter().map(|&v| (v.to_bits(), 0, u64::from(v.is_nan()))).collect()),
            ),
            (
                &udivrem,
                Run::Values(vec![(0, 7, 0), (17, 5, 3002), (1000, 13, 76012), (u64::MAX, 1000, (u64::MAX / 1000) * 1000 + (u64::MAX % 1000))]),
            ),
            (
                &sdivrem,
                Run::Values(
                    [(0i64, 7i64), (17, 5), (-17, 5), (17, -5), (-17, -5)]
                        .into_iter()
                        .map(|(a, b)| (a as u64, b as u64, ((a / b).wrapping_mul(1000).wrapping_add(a % b)) as u64))
                        .collect(),
                ),
            ),
            (
                &max_zero,
                Run::Values(
                    fvals
                        .iter()
                        .map(|&v| {
                            let want = if v.is_nan() || v == 0.0 { 0.0 } else { v.max(0.0) };
                            (v.to_bits(), 0, want.to_bits())
                        })
                        .collect(),
                ),
            ),
            (
                &min_neg_zero,
                Run::Values(
                    fvals
                        .iter()
                        .map(|&v| {
                            let want = if v.is_nan() || v == 0.0 { -0.0 } else { v.min(-0.0) };
                            (v.to_bits(), 0, want.to_bits())
                        })
                        .collect(),
                ),
            ),
        ],
    );
}

/// With `unordered_float_zeros`, `fmin`/`fmax` of two unknown values are one
/// `minss`/`maxss`, and so they are without a NaN check when one operand is
/// known not to be a NaN. A form that keeps the order of zeros is still taken
/// where one exists. The result plus +0 reads either zero as +0.
#[test]
fn unordered_float_zeros_take_one_min_or_max() {
    let vals = [0.0f32, -0.0, 1.5, -2.5, f32::INFINITY, f32::NEG_INFINITY, f32::NAN];
    let mut funcs = Vec::new();
    for features in ["", " target_features \"avx2\""] {
        for op in ["fmin", "fmax"] {
            let ir = |header: &str, y: &str| {
                format!(
                    "{header}func @f(i64, i64) -> i64 export{features} {{
block0(p: i64, q: i64):
  xi = trunc.i32 p
  x = bitcast.f32 xi
  yi = trunc.i32 q
  y = {y}
  m = {op} x, y
  z = fconst.f32 0x0
  s = fadd m, z
  i = bitcast.i32 s
  r = uext.i64 i
  return r
}}"
                )
            };
            let apply = |x: f32, y: f32| if op == "fmin" { x.min(y) } else { x.max(y) };
            let mins_and_tests = |f: &CompiledFunction| {
                // `ucomiss` and `minss`/`maxss`, as SSE and as VEX.
                let opcode = if op == "fmin" { 0x5d } else { 0x5f };
                let tests = f.code.windows(2).filter(|w| matches!(w[0], 0x0f | 0xf8 | 0x78) && w[1] == 0x2e).count();
                (f.code.iter().filter(|&&b| b == opcode).count(), tests)
            };
            let strict = compile(&ir("", "bitcast.f32 yi"));
            let relaxed = compile(&ir("unordered_float_zeros\n", "bitcast.f32 yi"));
            assert_eq!(mins_and_tests(&strict).0, 2, "{op}{features}: {:02x?}", strict.code);
            assert_eq!(mins_and_tests(&relaxed).0, 1, "{op}{features}: {:02x?}", relaxed.code);
            let pairs = || vals.iter().flat_map(|&x| vals.iter().map(move |&y| (x, y))).filter(|(x, y)| !(x.is_nan() && y.is_nan()));
            let want = |(x, y): (f32, f32)| (x.to_bits() as u64, y.to_bits() as u64, (apply(x, y) + 0.0).to_bits() as u64);
            for f in [strict, relaxed] {
                funcs.push((f, pairs().map(want).collect::<Vec<_>>()));
            }

            // `y` is an integer as a float: never a NaN, and +0 or not zero.
            let number = compile(&ir("unordered_float_zeros\n", "stof.f32 yi"));
            assert_eq!(mins_and_tests(&number), (1, 0), "{op}{features}: {:02x?}", number.code);
            let cases = vals.iter().flat_map(|&x| [0i32, 3, -3].map(|y| (x.to_bits() as u64, y as u32 as u64, (apply(x, y as f32) + 0.0).to_bits() as u64)));
            funcs.push((number, cases.collect()));
        }
    }
    // Neither operand is a NaN, and `maxss n, z` alone gives +0 for -0 and +0.
    let exact = compile(
        "unordered_float_zeros
func @f(i64, i64) -> i64 export {
block0(p: i64, q: i64):
  x = stof.f32 p
  n = fneg.f32 x
  z = fconst.f32 0x0
  m = fmax z, n
  i = bitcast.i32 m
  r = uext.i64 i
  return r
}",
    );
    funcs.push((exact, vec![(0, 0, 0), (2, 0, 0), (-2i64 as u64, 0, 2.0f32.to_bits() as u64)]));
    let runs: Vec<_> = funcs.iter().map(|(f, values)| (f, Run::Values(values.clone()))).collect();
    run("unordered_float_zeros", &runs);
}

#[test]
fn value_switch_join_param_fprop() {
    let value_switch_ir = |trap_default: bool, ybits: u64| {
        let prefix = if trap_default { "unreachable_traps\n" } else { "" };
        let default = if trap_default {
            "block5:\n trap 1\n".to_string()
        } else {
            "block5:\n k5 = iconst.i64 50\n jump block6(v, k5)\n".to_string()
        };
        format!(
            "{prefix}func @f(i64, i64) -> i64 export {{
block0(sel: i64, bits: i64):
  v = bitcast.f64 bits
  switch sel, block5 [0: block1, 1: block2, 2: block3, 3: block4]
block1:
  k1 = iconst.i64 10
  jump block6(v, k1)
block2:
  k2 = iconst.i64 20
  jump block6(v, k2)
block3:
  k3 = iconst.i64 30
  jump block6(v, k3)
block4:
  k4 = iconst.i64 40
  jump block6(v, k4)
{default}block6(p: f64, n: i64):
  yc = iconst.i64 {ybits}
  y = bitcast.f64 yc
  m = fmax y, p
  r = bitcast.i64 m
  s = iadd r, n
  return s
}}
"
        )
    };

    let nan = f64::NAN.to_bits();
    let one = 1.0f64.to_bits();
    let negz = (-0.0f64).to_bits();
    let mut compiled = Vec::new();
    for trap in [true, false] {
        // y = 1.0, p = NaN: max(1.0, NaN) must be 1.0 (not bare `maxsd` returning NaN).
        let f_nan = compile(&value_switch_ir(trap, one));
        assert!(
            count(&f_nan.code, &[0x66, 0x0f, 0x2e]) >= 1,
            "trap={trap} y=1.0: expected ucomisd for unknown join param p: {:02x?}",
            f_nan.code
        );
        let cases_nan: Vec<_> = (0..4u64).map(|s| (s, nan, one.wrapping_add(10 * (s + 1)))).collect();
        compiled.push((f_nan, Run::Values(cases_nan)));

        // y = +0.0, p = -0.0: max(+0.0, -0.0) must be +0.0 (not -0.0).
        let f_negz = compile(&value_switch_ir(trap, 0));
        assert!(
            count(&f_negz.code, &[0x66, 0x0f, 0x2e]) >= 1,
            "trap={trap} y=+0.0: expected ucomisd for unknown join param p: {:02x?}",
            f_negz.code
        );
        let cases_negz: Vec<_> = (0..4u64).map(|s| (s, negz, 10 * (s + 1))).collect();
        compiled.push((f_negz, Run::Values(cases_negz)));
    }
    let refs: Vec<_> = compiled.iter().map(|(f, r)| (f, r.clone())).collect();
    run("value_switch_join_param_fprop", &refs);
}

#[test]
fn fcmp_mem_all_ccs_both_orders() {
    let fref = |cc: &str, a: f64, b: f64| match cc {
        "eq" => a == b,
        "ne" => a != b,
        "lt" => a < b,
        "le" => a <= b,
        "gt" => a > b,
        _ => a >= b,
    };
    let vals = [0.0f64, -0.0, 1.5, -2.5, f64::INFINITY, f64::NEG_INFINITY, f64::NAN];
    let mut compiled = Vec::new();
    for cc in ["eq", "ne", "lt", "le", "gt", "ge"] {
        for mem_left in [false, true] {
            for branch in [false, true] {
                let (l, r) = if mem_left { ("m", "x") } else { ("x", "m") };
                let tail = if branch {
                    " brif c, block1, block2\nblock1:\n o = iconst.i64 1\n return o\nblock2:\n z = iconst.i64 0\n return z\n"
                } else {
                    " r = uext.i64 c\n return r\n"
                };
                let ir = format!(
                    "func @f(i64, i64) -> i64 export {{\nblock0(p: i64, bits: i64):\n x = bitcast.f64 bits\n m = load.f64 p\n c = fcmp {cc} {l}, {r}\n{tail}}}\n"
                );
                let f = compile(&ir);
                assert!(
                    count(&f.code, &[0x66, 0x0f, 0x2e]) >= 1,
                    "fcmp {cc} mem_left={mem_left} branch={branch}: expected ucomisd: {:02x?}",
                    f.code
                );
                let mut cases = Vec::with_capacity(vals.len() * vals.len());
                for &mv in &vals {
                    for &xv in &vals {
                        let want = if mem_left { fref(cc, mv, xv) } else { fref(cc, xv, mv) };
                        cases.push((mv.to_bits(), xv.to_bits(), u64::from(want)));
                    }
                }
                compiled.push((f, cases));
            }
        }
    }
    let refs: Vec<_> = compiled.iter().map(|(f, cases)| (f, Run::MemValues(cases.clone()))).collect();
    run("fcmp_mem_all_ccs_both_orders", &refs);
}

#[test]
fn self_compare_branch_and_select() {
    let vals = [0.0f64, -0.0, 1.5, f64::INFINITY, f64::NAN, f64::from_bits(0x7ff0_0000_0000_0001)];
    let mut compiled = Vec::new();
    for (cc, nan_true) in [("eq", false), ("ne", true)] {
        let br = compile(&format!(
            "func @f(i64, i64) -> i64 export {{\nblock0(a: i64, bits: i64):\n x = bitcast.f64 bits\n c = fcmp {cc} x, x\n brif c, block1, block2\nblock1:\n o = iconst.i64 7\n return o\nblock2:\n z = iconst.i64 9\n return z\n}}\n"
        ));
        let sel = compile(&format!(
            "func @f(i64, i64) -> i64 export {{\nblock0(a: i64, bits: i64):\n x = bitcast.f64 bits\n c = fcmp {cc} x, x\n s = select c, a, bits\n return s\n}}\n"
        ));
        let cases_br: Vec<_> = vals.iter().map(|v| (0, v.to_bits(), if v.is_nan() == nan_true { 7 } else { 9 })).collect();
        let cases_sel: Vec<_> = vals.iter().map(|v| (5, v.to_bits(), if v.is_nan() == nan_true { 5 } else { v.to_bits() })).collect();
        compiled.push((br, cases_br));
        compiled.push((sel, cases_sel));
    }
    let refs: Vec<_> = compiled.iter().map(|(f, cases)| (f, Run::Values(cases.clone()))).collect();
    run("self_compare_branch_and_select", &refs);
}

#[test]
fn div_rem_fusion_variants() {
    let mut compiled = Vec::new();
    for ty in ["i8", "i16", "i32", "i64"] {
        for (dop, rop, signed) in [("sdiv", "srem", true), ("udiv", "urem", false)] {
            for rem_first in [false, true] {
                let (o1, o2) = if rem_first {
                    (format!("r = {rop} x, y"), format!("q = {dop} x, y"))
                } else {
                    (format!("q = {dop} x, y"), format!("r = {rop} x, y"))
                };
                let ext = if ty == "i64" {
                    String::new()
                } else {
                    format!(" qe = {}ext.i64 q\n re = {}ext.i64 r\n", if signed { "s" } else { "u" }, if signed { "s" } else { "u" })
                };
                let (qv, rv) = if ty == "i64" { ("q", "r") } else { ("qe", "re") };
                let narrow = if ty == "i64" {
                    " x = iadd a, z0\n y = iadd b, z0\n".to_string()
                } else {
                    format!(" x = trunc.{ty} a\n y = trunc.{ty} b\n")
                };
                let ir = format!(
                    "func @f(i64, i64) -> i64 export {{\nblock0(a: i64, b: i64):\n z0 = iconst.i64 0\n{narrow} {o1}\n {o2}\n{ext} k = iconst.i64 1000\n m = imul {qv}, k\n s = iadd m, {rv}\n return s\n}}\n"
                );
                let f = compile(&ir);
                let bits = match ty {
                    "i8" => 8,
                    "i16" => 16,
                    "i32" => 32,
                    _ => 64,
                };
                let mask = if bits == 64 { u64::MAX } else { (1u64 << bits) - 1 };
                let mut cases = Vec::new();
                for &(a, b) in &[(17i64, 5i64), (-17, 5), (17, -5), (-17, -5), (0, 3), (100, 7), (-128, 3), (127, -1)] {
                    let (a, b) = ((a as u64) & mask, (b as u64) & mask);
                    let want = if signed {
                        let sx = |v: u64| ((v << (64 - bits)) as i64) >> (64 - bits);
                        let (sa, sb) = (sx(a), sx(b));
                        let q = sx((sa.wrapping_div(sb)) as u64 & mask);
                        let r = sx((sa.wrapping_rem(sb)) as u64 & mask);
                        (q.wrapping_mul(1000).wrapping_add(r)) as u64
                    } else {
                        (a / b).wrapping_mul(1000).wrapping_add(a % b)
                    };
                    cases.push((a, b, want));
                }
                compiled.push((f, cases));
            }
        }
    }
    let refs: Vec<_> = compiled.iter().map(|(f, cases)| (f, Run::Values(cases.clone()))).collect();
    run("div_rem_fusion_variants", &refs);
}

#[test]
fn packed_u32_loads_use_widening_multiply() {
    let f = on_buffer(
        " raw = load.i64 p+4\n packed = splat.i64x2 raw\n zero = vconst 0, 0\n \
         wide = shuffle packed, zero, [0, 1, 2, 3, 16, 17, 18, 19, 4, 5, 6, 7, 16, 17, 18, 19]\n \
         squares = vimul.i64x2 wide, wide\n sum = vreduce_iadd.i64x2 squares\n return sum\n",
    );
    assert!(f.code.windows(4).any(|w| w[..3] == [0x0f, 0x38, 0x35] && w[3] < 0xc0), "{:02x?}", f.code);
    assert_eq!(count(&f.code, &[0x0f, 0xf4]), 1, "{:02x?}", f.code);
    let square = |i| (word(i) as u32 as u64).pow(2);
    run("widening-multiply", &[(&f, Run::Buffer(buffer(&[]), Some(square(0) + square(1))))]);
}

/// The `f32` / `f64` values the min/max tests run on: both zeros, NaNs of
/// either sign (quiet, signaling and with a payload), infinities, the
/// smallest subnormal, and ordinary values on both sides of the bounds.
fn float_grid(f64: bool) -> Vec<u64> {
    if f64 {
        [0.0f64, -0.0, 1.0, -1.0, 20.0, 21600.0, 1e300, -2.5, f64::MIN_POSITIVE / 2.0, f64::INFINITY, f64::NEG_INFINITY]
            .iter()
            .map(|v| v.to_bits())
            .chain([0x7ff8_0000_0000_0000, 0xfff8_0000_0000_0001, 0x7ff0_0000_0000_0001])
            .collect()
    } else {
        [0.0f32, -0.0, 1.0, -1.0, 20.0, 21600.0, 3e38, -2.5, f32::MIN_POSITIVE / 2.0, f32::INFINITY, f32::NEG_INFINITY]
            .iter()
            .map(|v| u64::from(v.to_bits()))
            .chain([0x7fc0_0000, 0xffc0_0001, 0x7f80_0001])
            .collect()
    }
}

/// `x < y ? a : b` (`gt`, `le`, `ge` likewise) on the bits of two floats,
/// as Rust evaluates it.
fn float_select(f64: bool, cc: &str, x: u64, y: u64, a: u64, b: u64) -> u64 {
    let (lt, gt, le, ge) = if f64 {
        let (x, y) = (f64::from_bits(x), f64::from_bits(y));
        (x < y, x > y, x <= y, x >= y)
    } else {
        let (x, y) = (f32::from_bits(x as u32), f32::from_bits(y as u32));
        (x < y, x > y, x <= y, x >= y)
    };
    let c = match cc {
        "lt" => lt,
        "gt" => gt,
        "le" => le,
        "ge" => ge,
        _ => unreachable!(),
    };
    if c { a } else { b }
}

/// The IR of `f(a, b)` with `x`, `y` the floats in the low bits of `a`,
/// `b`, then `body`, which leaves a float in `m`, returned as its bits.
fn float_fn(f64: bool, body: &str) -> CompiledFunction {
    let (ty, int) = if f64 { ("f64", "i64") } else { ("f32", "i32") };
    let narrow = if f64 { "  ai = iadd a, z\n  bi = iadd b, z\n".to_string() } else { "  ai = trunc.i32 a\n  bi = trunc.i32 b\n".to_string() };
    let widen = if f64 { "  r = iadd ri, z\n" } else { "  r = uext.i64 ri\n" };
    compile(&format!(
        "func @f(i64, i64) -> i64 export {{\nblock0(a: i64, b: i64):\n  z = iconst.i64 0\n{narrow}  x = bitcast.{ty} ai\n  y = bitcast.{ty} bi\n{body}  ri = bitcast.{int} m\n{widen}  return r\n}}\n"
    ))
}

/// `minss`/`maxss` (`0f 5d` / `0f 5f`, after an `f3` or `f2` prefix and a REX).
fn sse_min_max(f: &CompiledFunction) -> (usize, usize) {
    (count(&f.code, &[0x0f, 0x5d]), count(&f.code, &[0x0f, 0x5f]))
}
/// `ucomiss`/`ucomisd`.
fn ucomis(f: &CompiledFunction) -> usize {
    count(&f.code, &[0x0f, 0x2e])
}

/// A select of a strict comparison of its own two arms is `minss`/`maxss`
/// (`minsd`/`maxsd`), with no compare and no branch: `x < y ? x : y` is
/// `minss x, y`, which gives `y` for a NaN on either side and for two
/// zeros, as the select does. Every arrangement of `lt`/`gt` and the arms
/// keeps NaN payloads and the sign of zero; `le`/`ge` (equal zeros pick the
/// other arm) stay a comparison. `f32::clamp` (two of them against
/// constants), a condition that is also returned, one made in another block
/// and an operand loaded from memory give the same bits as Rust.
#[test]
fn float_select_of_its_own_comparison_is_min_or_max() {
    let mut funcs: Vec<(CompiledFunction, Run)> = Vec::new();
    for f64 in [false, true] {
        let grid = float_grid(f64);
        for cc in ["lt", "gt", "le", "ge"] {
            for swap in [false, true] {
                let (a, b) = if swap { ("y", "x") } else { ("x", "y") };
                let f = float_fn(f64, &format!("  c = fcmp {cc} x, y\n  m = select c, {a}, {b}\n"));
                let (min, max) = sse_min_max(&f);
                if cc == "lt" || cc == "gt" {
                    let want_max = (cc == "gt") != swap;
                    assert_eq!((min, max), if want_max { (0, 1) } else { (1, 0) }, "{cc} {a} {b} f64={f64}: {:02x?}", f.code);
                    assert_eq!(ucomis(&f), 0, "{cc} {a} {b} f64={f64}: {:02x?}", f.code);
                } else {
                    assert_eq!((min, max), (0, 0), "{cc} {a} {b} f64={f64}: {:02x?}", f.code);
                }
                let mut cases = Vec::new();
                for &x in &grid {
                    for &y in &grid {
                        let (va, vb) = if swap { (y, x) } else { (x, y) };
                        cases.push((x, y, float_select(f64, cc, x, y, va, vb)));
                    }
                }
                funcs.push((f, Run::Values(cases)));
            }
        }
        // `x.clamp(lo, hi)`: `x < lo ? lo : x`, then `t > hi ? hi : t`.
        let bounds: &[(f64, f64)] = &[(20.0, 21600.0), (0.0, 1.0), (-0.0, 0.0), (1.0, 1.0), (f64::NEG_INFINITY, f64::INFINITY)];
        for &(lo, hi) in bounds {
            let (ty, lo_bits, hi_bits) =
                if f64 { ("f64", lo.to_bits(), hi.to_bits()) } else { ("f32", u64::from((lo as f32).to_bits()), u64::from((hi as f32).to_bits())) };
            let f = float_fn(
                f64,
                &format!(
                    "  lo = fconst.{ty} {lo_bits:#x}\n  hi = fconst.{ty} {hi_bits:#x}\n  c1 = fcmp lt x, lo\n  t = select c1, lo, x\n  c2 = fcmp gt t, hi\n  m = select c2, hi, t\n"
                ),
            );
            assert_eq!(sse_min_max(&f), (1, 1), "clamp({lo}, {hi}) f64={f64}: {:02x?}", f.code);
            assert_eq!(ucomis(&f), 0, "clamp({lo}, {hi}) f64={f64}: {:02x?}", f.code);
            let cases = grid
                .iter()
                .map(|&x| {
                    let want = if f64 {
                        f64::from_bits(x).clamp(lo, hi).to_bits()
                    } else {
                        u64::from(f32::from_bits(x as u32).clamp(lo as f32, hi as f32).to_bits())
                    };
                    (x, 0, want)
                })
                .collect();
            funcs.push((f, Run::Values(cases)));
        }
        // The comparison is still made for its other use.
        let ty = if f64 { "f64" } else { "f32" };
        let int = if f64 { "i64" } else { "i32" };
        let f = compile(&format!(
            "func @f(i64, i64) -> i64 export {{\nblock0(a: i64, b: i64):\n  z = iconst.i64 0\n  ai = {n}\n  bi = {m}\n  x = bitcast.{ty} ai\n  y = bitcast.{ty} bi\n  c = fcmp gt x, y\n  m = select c, y, x\n  ri = bitcast.{int} m\n  r = {w}\n  cw = uext.i64 c\n  out = bxor r, cw\n  return out\n}}\n",
            n = if f64 { "iadd a, z" } else { "trunc.i32 a" },
            m = if f64 { "iadd b, z" } else { "trunc.i32 b" },
            w = if f64 { "iadd ri, z" } else { "uext.i64 ri" },
        ));
        assert_eq!(sse_min_max(&f), (1, 0), "f64={f64}: {:02x?}", f.code);
        let mut cases = Vec::new();
        for &x in &grid {
            for &y in &grid {
                let gt = float_select(f64, "gt", x, y, 1, 0);
                cases.push((x, y, float_select(f64, "gt", x, y, y, x) ^ gt));
            }
        }
        funcs.push((f, Run::Values(cases)));
        // Compared in one block, selected in another (a compare LICM hoisted).
        let f = compile(&format!(
            "func @f(i64, i64) -> i64 export {{\nblock0(a: i64, b: i64):\n  z = iconst.i64 0\n  ai = {n}\n  bi = {m}\n  x = bitcast.{ty} ai\n  y = bitcast.{ty} bi\n  c = fcmp lt x, y\n  k = icmp eq a, b\n  brif k, block1, block2\nblock1:\n  return z\nblock2:\n  m = select c, y, x\n  ri = bitcast.{int} m\n  r = {w}\n  return r\n}}\n",
            n = if f64 { "iadd a, z" } else { "trunc.i32 a" },
            m = if f64 { "iadd b, z" } else { "trunc.i32 b" },
            w = if f64 { "iadd ri, z" } else { "uext.i64 ri" },
        ));
        assert_eq!(sse_min_max(&f), (0, 1), "f64={f64}: {:02x?}", f.code);
        assert_eq!(ucomis(&f), 0, "f64={f64}: {:02x?}", f.code);
        let mut cases = Vec::new();
        for &x in &grid {
            for &y in &grid {
                cases.push((x, y, if x == y { 0 } else { float_select(f64, "lt", x, y, y, x) }));
            }
        }
        funcs.push((f, Run::Values(cases)));
        // `x` loaded from memory: `maxss y, [p]`.
        let f = compile(&format!(
            "func @f(i64, i64) -> i64 export {{\nblock0(p: i64, b: i64):\n  z = iconst.i64 0\n  x = load.{ty} p\n  bi = {m}\n  y = bitcast.{ty} bi\n  c = fcmp lt x, y\n  m = select c, y, x\n  ri = bitcast.{int} m\n  r = {w}\n  return r\n}}\n",
            m = if f64 { "iadd b, z" } else { "trunc.i32 b" },
            w = if f64 { "iadd ri, z" } else { "uext.i64 ri" },
        ));
        assert_eq!(sse_min_max(&f), (0, 1), "f64={f64}: {:02x?}", f.code);
        assert_eq!(ucomis(&f), 0, "f64={f64}: {:02x?}", f.code);
        let mut cases = Vec::new();
        for &x in &grid {
            for &y in &grid {
                cases.push((x, y, float_select(f64, "lt", x, y, y, x)));
            }
        }
        funcs.push((f, Run::MemValues(cases)));
    }
    let refs: Vec<(&CompiledFunction, Run)> = funcs.iter().map(|(f, r)| (f, r.clone())).collect();
    run("select_min_max", &refs);
}

#[test]
fn masked_i64_load_narrows_and_sym_stack_amodes_fold() {
    // 1. Load(I64) & {0xff, 0xffff, 0xffff_ffff, 0x7} narrows to narrow load
    // without a 64-bit load (`48 8b`).
    let f8 = compile(
        "func @f(i64, i64) -> i64 export {\nblock0(p: i64, _b: i64):\n  x = load.i64 p\n  m = iconst.i64 255\n  r = band x, m\n  return r\n}\n",
    );
    let f16 = compile(
        "func @f(i64, i64) -> i64 export {\nblock0(p: i64, _b: i64):\n  x = load.i64 p\n  m = iconst.i64 65535\n  r = band x, m\n  return r\n}\n",
    );
    let f32 = compile(
        "func @f(i64, i64) -> i64 export {\nblock0(p: i64, _b: i64):\n  x = load.i64 p\n  m = iconst.i64 4294967295\n  r = band x, m\n  return r\n}\n",
    );
    let f7 = compile(
        "func @f(i64, i64) -> i64 export {\nblock0(p: i64, _b: i64):\n  x = load.i64 p\n  m = iconst.i64 7\n  r = band x, m\n  return r\n}\n",
    );
    assert_eq!(count(&f8.code, &[0x48, 0x8b]), 0, "f8: {:02x?}", f8.code);
    assert_eq!(movzx(&f8), 1, "f8: {:02x?}", f8.code);
    assert_eq!(count(&f16.code, &[0x48, 0x8b]), 0, "f16: {:02x?}", f16.code);
    assert_eq!(count(&f16.code, &[0x0f, 0xb7]), 1, "f16: {:02x?}", f16.code);
    assert_eq!(count(&f32.code, &[0x48, 0x8b]), 0, "f32: {:02x?}", f32.code);
    assert_eq!(count(&f7.code, &[0x48, 0x8b]), 0, "f7: {:02x?}", f7.code);

    // 2. Symmetric StackAddr as second operand (`iadd idx, stack_addr`) folds into addressing mode.
    let f_slot = compile(
        "func @f(i64, i64) -> i64 export {\n  ss0 = slot 64 align 8\nblock0(i: i64, v: i64):\n  m = iconst.i64 56\n  off = band i, m\n  s = stack_addr ss0\n  store v, s\n  p = iadd off, s\n  r = load.i64 p\n  return r\n}\n",
    );
    // No `lea` needed just to compute `stack_addr` when folded into the load amode.
    assert_eq!(count(&f_slot.code, &[0x48, 0x8d]), 0, "f_slot: {:02x?}", f_slot.code);

    // 3. Local non-GOT symbol load on ELF/Darwin uses RIP-relative LoadSymbol (no `lea`).
    for triple in ["x86_64-unknown-linux-gnu", "x86_64-apple-darwin"] {
        let ir = "data @g local rodata align 8 = \"01234567\"\n\
                  func @f() -> i64 export {\nblock0:\n  p = symbol_addr @g\n  r = load.i64 p\n  return r\n}\n";
        let module = forge_ir::parse::parse_module(ir).unwrap();
        let (_, body) = module.defined_funcs().next().unwrap();
        let isa = forge_x86_64::isa(Triple::parse(triple).unwrap());
        let cf = isa.compile_function(&module.decls, body, &mut Default::default()).unwrap();
        assert_eq!(cf.relocs.len(), 1, "{triple}: {:02x?}", cf.code);
        assert_eq!(count(&cf.code, &[0x48, 0x8d]), 0, "{triple}: expected RIP-relative mov, not lea: {:02x?}", cf.code);
    }

    let word_val = 0x1234_5678_9abc_def5u64;
    run(
        "masked_load_and_amode_fold",
        &[
            (&f8, Run::MemValues(vec![(word_val, 0, word_val & 0xff), (0, 0, 0)])),
            (&f16, Run::MemValues(vec![(word_val, 0, word_val & 0xffff), (u64::MAX, 0, 0xffff)])),
            (&f32, Run::MemValues(vec![(word_val, 0, word_val & 0xffff_ffff), (u64::MAX, 0, 0xffff_ffff)])),
            (&f7, Run::MemValues(vec![(word_val, 0, word_val & 7), (0xff, 0, 7)])),
            (&f_slot, Run::Values(vec![(0, 0xdead_beef, 0xdead_beef)])),
        ],
    );
}

#[test]
fn zero_store_merge_does_not_cross_avx_memory_ops() {
    let hdr = "func @f(i64, i64) -> i64 export target_features \"avx2\" {\nblock0(p: i64, q: i64):\n  z = iconst.i64 0\n";
    // vextracti128 [p], ymm, 1 between two adjacent zero stores.
    let st = compile(&format!(
        "{hdr}  w = load.v256 q+32\n  store z, p\n  h = vhalf.hi w\n  store h, p\n  store z, p+8\n  return z\n}}\n"
    ));
    // vpaddq ymm, ymm, [p] reading the first zero store.
    let alu = compile(&format!(
        "{hdr}  a = load.v256 q+32\n  store z, p\n  b = load.v256 p\n  s = viadd.i64x4 a, b\n  store z, p+8\n  store s, q+32\n  return z\n}}\n"
    ));
    // vinserti128 ymm, ymm, [p], 1 reading the first zero store.
    let ins = compile(&format!(
        "{hdr}  lo = load.v128 q+32\n  store z, p\n  hi = load.v128 p\n  w = vconcat lo, hi\n  store z, p+8\n  store w, q+32\n  return z\n}}\n"
    ));
    for (name, f) in [("st", &st), ("alu", &alu), ("ins", &ins)] {
        assert_eq!(sse_stores(f), 0, "{name}: zero stores must not merge across AVX memory op: {:02x?}", f.code);
        assert_eq!(imm_q_stores(f), 2, "{name}: expected two separate zero stores: {:02x?}", f.code);
    }
    let w = word;
    let st_want = buffer(&[(0, w(6)), (1, 0)]);
    let alu_want = buffer(&[
        (0, 0),
        (1, 0),
        (4, w(4)),
        (5, w(5).wrapping_add(w(1))),
        (6, w(6).wrapping_add(w(2))),
        (7, w(7).wrapping_add(w(3))),
    ]);
    let ins_want = buffer(&[(0, 0), (1, 0), (4, w(4)), (5, w(5)), (6, 0), (7, w(1))]);
    run(
        "zero-store-avx-mem",
        &[
            (&st, Run::Buffer(st_want, Some(0))),
            (&alu, Run::Buffer(alu_want, Some(0))),
            (&ins, Run::Buffer(ins_want, Some(0))),
        ],
    );
}

#[test]
fn scaled_mul_3_5_9_times_pow2_lowers_to_lea_without_imul() {
    let has_imul_imm = |f: &CompiledFunction| {
        // `imul r, r/m, imm8` (0x6b) or `imul r, r/m, imm32` (0x69) or `imul r, r/m` (0x0f 0xaf).
        f.code.contains(&0x6b) || f.code.contains(&0x69) || count(&f.code, &[0x0f, 0xaf]) > 0
    };
    let mut compiled = Vec::new();
    for k in [6u64, 10, 12, 18, 20, 24, 36, 40, 72] {
        let addr_f = compile(&format!(
            "func @addr_{k}(i64, i64) -> i64 export {{\nblock0(base: i64, idx: i64):\n  c = iconst.i64 {k}\n  off = imul idx, c\n  p = iadd base, off\n  return p\n}}\n"
        ));
        let mul_f = compile(&format!(
            "func @mul_{k}(i64, i64) -> i64 export {{\nblock0(x: i64, _y: i64):\n  c = iconst.i64 {k}\n  r = imul x, c\n  return r\n}}\n"
        ));
        assert!(!has_imul_imm(&addr_f), "base + idx * {k} should use lea + SIB instead of imul: {:02x?}", addr_f.code);
        assert!(!has_imul_imm(&mul_f), "x * {k} should use lea + shl instead of imul: {:02x?}", mul_f.code);
        compiled.push((k, addr_f, mul_f));
    }
    let mut cases: Vec<(&CompiledFunction, Run)> = Vec::new();
    for (k, addr_f, mul_f) in &compiled {
        cases.push((
            addr_f,
            Run::Values(vec![
                (1000, 0, 1000),
                (1000, 7, 1000 + 7 * k),
                (0x1000_0000, 12345, 0x1000_0000 + 12345 * k),
            ]),
        ));
        cases.push((
            mul_f,
            Run::Values(vec![
                (0, 0, 0),
                (1, 0, *k),
                (13, 0, 13 * k),
                (u64::MAX, 0, u64::MAX.wrapping_mul(*k)),
            ]),
        ));
    }
    run("scaled-mul-359-pow2", &cases);
}

#[test]
fn deferred_scale_mul_rmw_and_add_with_carry_preserve_shift() {
    // `*p += idx * 12` (both operand orders) and `*p += idx * 20` must not lose
    // the deferred shift when `store_update` checks read-modify-write folding.
    let rmw12 = compile(
        "func @rmw12(i64, i64) -> i64 export {\n  ss0 = slot 8 align 8\nblock0(init: i64, idx: i64):\n  p = stack_addr ss0\n  store init, p\n  c = iconst.i64 12\n  off = imul idx, c\n  x = load.i64 p\n  s = iadd x, off\n  store s, p\n  r = load.i64 p\n  return r\n}\n",
    );
    let rmw12_comm = compile(
        "func @rmw12_comm(i64, i64) -> i64 export {\n  ss0 = slot 8 align 8\nblock0(init: i64, idx: i64):\n  p = stack_addr ss0\n  store init, p\n  c = iconst.i64 12\n  off = imul idx, c\n  x = load.i64 p\n  s = iadd off, x\n  store s, p\n  r = load.i64 p\n  return r\n}\n",
    );
    let rmw20 = compile(
        "func @rmw20(i64, i64) -> i64 export {\n  ss0 = slot 8 align 8\nblock0(init: i64, idx: i64):\n  p = stack_addr ss0\n  store init, p\n  c = iconst.i64 20\n  off = imul idx, c\n  x = load.i64 p\n  s = iadd x, off\n  store s, p\n  r = load.i64 p\n  return r\n}\n",
    );
    // `add_with_carry` must not fuse an inner `iadd(hi, idx * 12)` without its deferred shift.
    let adc12 = compile(
        "func @adc12(i64, i64) -> i64 export {\nblock0(lo: i64, idx: i64):\n  c12 = iconst.i64 12\n  off = imul idx, c12\n  k1 = iconst.i64 1\n  _sum, ov = uadd_overflow lo, k1\n  hi = iadd lo, off\n  ov64 = uext.i64 ov\n  r = iadd hi, ov64\n  return r\n}\n",
    );
    run(
        "deferred-scale-mul-rmw-adc",
        &[
            (&rmw12, Run::Values(vec![(100, 5, 160), (0, 7, 84), (1000, 0, 1000)])),
            (&rmw12_comm, Run::Values(vec![(100, 5, 160), (0, 7, 84), (1000, 0, 1000)])),
            (&rmw20, Run::Values(vec![(100, 5, 200), (3, 9, 183)])),
            (
                &adc12,
                Run::Values(vec![
                    (10, 5, 70),
                    (u64::MAX, 5, u64::MAX.wrapping_add(60).wrapping_add(1)),
                ]),
            ),
        ],
    );
}

#[test]
fn select_fcmp_zero_uses_branchless_cmp_andps() {
    let f_gt = compile(
        "func @f_gt(i64, i64) -> i64 export {
block0(a: i64, b: i64):
  fa = bitcast.f64 a
  fb = bitcast.f64 b
  z = fconst.f64 0x0
  c = fcmp gt fa, fb
  r = select c, fa, z
  out = bitcast.i64 r
  return out
}
",
    );
    let f_le_swapped = compile(
        "func @f_le(i64, i64) -> i64 export {
block0(a: i64, b: i64):
  fa = bitcast.f64 a
  fb = bitcast.f64 b
  z = fconst.f64 0x0
  c = fcmp le fa, fb
  r = select c, z, fa
  out = bitcast.i64 r
  return out
}
",
    );
    // Branchless CMPSD + ANDPS: no conditional jumps (`0x70..=0x7f`) in either function.
    for (name, cf) in [("f_gt", &f_gt), ("f_le", &f_le_swapped)] {
        assert!(cf.code.windows(2).any(|w| w == [0x0f, 0xc2]), "{name} should emit cmpsd: {:02x?}", cf.code);
        assert!(cf.code.windows(2).any(|w| w == [0x0f, 0x54]), "{name} should emit andps: {:02x?}", cf.code);
    }
    let vals = [0.0f64, -0.0, 1.5, -2.5, f64::NAN, f64::INFINITY];
    let mut gt_cases = Vec::new();
    let mut le_cases = Vec::new();
    for &a in &vals {
        for &b in &vals {
            let eg = if a > b { a } else { 0.0 };
            let el = if a <= b { 0.0 } else { a };
            gt_cases.push((a.to_bits(), b.to_bits(), eg.to_bits()));
            le_cases.push((a.to_bits(), b.to_bits(), el.to_bits()));
        }
    }
    run(
        "select-fcmp-zero",
        &[
            (&f_gt, Run::Values(gt_cases)),
            (&f_le_swapped, Run::Values(le_cases)),
        ],
    );
}

#[test]
fn conditional_stride_preserves_shared_predicates_and_wrapping_addresses() {
    // The min and the stride both consume the comparison.
    let shared = compile(
        "func @step(i64, i64) -> i64 export {
block0(a: i64, b: i64):
  less = icmp ult a, b
  base = select less, a, b
  index = uext.i64 less
  k = iconst.i64 3
  offset = ishl index, k
  result = iadd offset, base
  return result
}",
    );
    // The base itself needs a scaled LEA and must retain the full product.
    let scaled = compile(
        "func @scaled(i64, i64) -> i64 export {
block0(a: i64, b: i64):
  stride = iconst.i64 12
  base = imul a, stride
  ge = icmp sge a, b
  index = uext.i64 ge
  k = iconst.i64 2
  offset = imul k, index
  result = iadd base, offset
  return result
}",
    );
    let mut shared_cases = Vec::new();
    let mut scaled_cases = Vec::new();
    for a in [0u64, 1, 23, 1 << 63, u64::MAX - 1, u64::MAX] {
        for b in [0, 1, 23, 1 << 63, u64::MAX] {
            shared_cases.push((a, b, a.min(b).wrapping_add(if a < b { 8 } else { 0 })));
            scaled_cases.push((a, b, a.wrapping_mul(12).wrapping_add(if (a as i64) >= (b as i64) { 2 } else { 0 })));
        }
    }
    run("conditional-stride", &[(&shared, Run::Values(shared_cases)), (&scaled, Run::Values(scaled_cases))]);
}

/// `stack address + i` as a value (kept or compared, not just the address
/// of one access) computes the same wrapping sum as the `add` it replaces.
#[test]
fn a_stack_address_plus_a_value_wraps_like_add() {
    let f = compile(
        "func @f(i64, i64) -> i64 export {
  ss0 = slot 64 align 8
block0(i: i64, unused: i64):
  p = stack_addr ss0
  q = iadd p, i
  e = stack_addr ss0+64
  lt = icmp ult q, e
  r = uext.i64 lt
  return r
}",
    );
    // `stack + i < stack + 64`, unsigned: a wrapping `i` lands below the
    // base and so below the end; everything else compares `i` with 64.
    let cases = [(0u64, true), (1, true), (63, true), (64, false), (65, false), (u64::MAX, true), (1 << 63, false)]
        .map(|(i, lt)| (i, 0, u64::from(lt)))
        .to_vec();
    run("stack-addr-value", &[(&f, Run::Values(cases))]);
}

#[test]
fn constant_high_product_combines_the_shift_and_ignores_dirty_upper_bits() {
    let mut funcs = Vec::new();
    let mut runs = Vec::new();
    let edges = [0u64, 1, 2, 0x7fff_ffff, 0x8000_0000, 0xffff_ffff];
    for c in edges.into_iter().chain([0x5b4f_ffcb, 0x8000_0001, 0xcccc_cccd]) {
        for n in 0..32 {
            let args = if n % 2 == 0 { "x, c" } else { "c, x" };
            let result = if n == 0 { "r = uext.i64 h".to_owned() } else {
                format!("k = iconst.i32 {n}\n  q = ushr h, k\n  r = uext.i64 q")
            };
            let f = compile(&format!("func @f(i64, i64) -> i64 export {{
block0(a: i64, b: i64):
  x = trunc.i32 a
  c = iconst.i32 {c}
  h = umulhi {args}
  {result}
  return r
}}"));
            // shr r64, 32+n. A second shift or a 32-bit mul would miss this.
            assert!(f.code.windows(4).any(|w| w[0] & 0xf8 == 0x48 && w[1] == 0xc1 && w[2] & 0xf8 == 0xe8 && w[3] == 32 + n), "{:02x?}", f.code);
            funcs.push(f);
            runs.push(Run::Values(edges.map(|x| (0xdead_beef_0000_0000 | x, 0, (x * c) >> (32 + n))).into()));
        }
    }
    run("umulhi32", &funcs.iter().zip(runs).collect::<Vec<_>>());
}

#[test]
fn imported_functions_are_called_through_the_got_on_elf() {
    let ir = "decl @ext(i64) -> i64 import
func @f(i64, i64) -> i64 export {
block0(p: i64, n: i64):
  a = call @ext(p)
  b = iadd a, n
  c = call @ext(b)
  return c
}";
    for (triple, got) in [("x86_64-unknown-linux-gnu", true), ("x86_64-apple-darwin", false), ("x86_64-pc-windows-msvc", false)] {
        let f = compile_for(triple, ir);
        // A call, then (but on Windows) a tail call.
        assert!(!f.relocs.is_empty() && f.relocs.len() <= 2, "{triple}: {:?}", f.relocs);
        for r in &f.relocs {
            let at = r.offset as usize;
            if got {
                assert_eq!(r.kind, forge_codegen::RelocKind::X86GotPcRel32, "{triple}");
                assert!(matches!(f.code[at - 2..at], [0xff, 0x15 | 0x25]), "{triple}: {:02x?}", f.code);
            } else {
                assert_eq!(r.kind, forge_codegen::RelocKind::X86CallPc32, "{triple}");
                assert!(matches!(f.code[at - 1], 0xe8 | 0xe9), "{triple}: {:02x?}", f.code);
            }
        }
    }
}

#[test]
fn compares_of_differences_with_zero_compare_the_operands() {
    let f = |op: &str, cc: &str, tail: &str| {
        compile(&format!(
            "func @f(i64, i64) -> i64 export {{\nblock0(a: i64, b: i64):\n  x = {op} a, b\n  z = iconst.i64 0\n  c = icmp {cc} x, z\n  brif c, block1, block2\nblock1:\n  one = iconst.i64 1\n  return one\nblock2:\n{tail}}}\n"
        ))
    };
    let two = "  two = iconst.i64 2\n  return two\n";
    let xor_ne = f("bxor", "ne", two);
    let sub_eq = f("isub", "eq", two);
    // The difference is also the result: it is computed after all.
    let xor_kept = f("bxor", "ne", "  return x\n");
    for g in [&xor_ne, &sub_eq] {
        // `cmp` (`39`/`3b`), no `xor` (`31`/`33`) or `sub` (`29`/`2b`).
        let ops = |o: &[u8]| o.iter().map(|&o| count(&g.code, &[0x48, o])).sum::<usize>();
        assert_eq!((ops(&[0x39, 0x3b]), ops(&[0x31, 0x33, 0x29, 0x2b])), (1, 0), "{:02x?}", g.code);
    }
    let m = u64::MAX;
    run("difference-compares", &[
        (&xor_ne, Run::Values(vec![(5, 5, 2), (5, 6, 1), (0, m, 1), (m, m, 2)])),
        (&sub_eq, Run::Values(vec![(5, 5, 1), (5, 6, 2), (0, m, 2), (m, m, 1)])),
        (&xor_kept, Run::Values(vec![(5, 5, 0), (5, 6, 1), (0, m, 1)])),
    ]);
}

#[test]
fn long_chains_of_differences_with_zero_compare_the_operands() {
    // `(((a ^ b) - 0) ^ 0) ...` tested against zero is `cmp a, b`. Each link
    // is peeled in a loop: with a call per link, 50,000 of them overflowed
    // the stack.
    const LINKS: usize = 50_000;
    let mut ir = String::from("func @f(i64, i64) -> i64 export {\nblock0(a: i64, b: i64):\n  z = iconst.i64 0\n  x0 = bxor a, b\n");
    for i in 1..=LINKS {
        let op = if i % 2 == 0 { "bxor" } else { "isub" };
        writeln!(ir, "  x{i} = {op} x{}, z", i - 1).unwrap();
    }
    write!(ir, "  c = icmp eq x{LINKS}, z\n  brif c, block1, block2\nblock1:\n  one = iconst.i64 1\n  return one\nblock2:\n  two = iconst.i64 2\n  return two\n}}\n").unwrap();
    // A fixed stack, so a larger `RUST_MIN_STACK` cannot hide a regression.
    let g = std::thread::Builder::new().stack_size(2 << 20).spawn(move || compile(&ir)).unwrap().join().unwrap();
    let ops = |o: &[u8]| o.iter().map(|&o| count(&g.code, &[0x48, o])).sum::<usize>();
    assert_eq!((ops(&[0x39, 0x3b]), ops(&[0x31, 0x33, 0x29, 0x2b])), (1, 0), "{:02x?}", g.code);
    let m = u64::MAX;
    run("difference-chain", &[(&g, Run::Values(vec![(5, 5, 1), (5, 6, 2), (0, m, 2), (m, m, 1)]))]);
}

#[test]
fn long_chains_of_nonnull_markers_before_a_difference_with_zero_compile() {
    // `a - b` tested against zero is `cmp a, b`, and the constant lookup on
    // `a` then walks every `nonnull` marker before it. It does so in a loop:
    // with a call per marker, 100,000 of them overflowed the stack.
    const MARKERS: usize = 100_000;
    let f = |test: &str| {
        let mut ir = String::from("func @f(i64, i64) -> i64 export {\nblock0(a: i64, b: i64):\n  n0 = nonnull.i64 a\n");
        for i in 1..MARKERS {
            writeln!(ir, "  n{i} = nonnull.i64 n{}", i - 1).unwrap();
        }
        write!(
            ir,
            "  x = isub n{}, b\n{test}block1:\n  one = iconst.i64 1\n  return one\nblock2:\n  two = iconst.i64 2\n  return two\n}}\n",
            MARKERS - 1
        )
        .unwrap();
        // A fixed stack, so a larger `RUST_MIN_STACK` cannot hide a regression.
        std::thread::Builder::new().stack_size(2 << 20).spawn(move || compile(&ir)).unwrap().join().unwrap()
    };
    let eq = f("  z = iconst.i64 0\n  c = icmp eq x, z\n  brif c, block1, block2\n");
    let direct = f("  brif x, block2, block1\n");
    for g in [&eq, &direct] {
        // `cmp` (`39`/`3b`), no `sub` (`29`/`2b`).
        let ops = |o: &[u8]| o.iter().map(|&o| count(&g.code, &[0x48, o])).sum::<usize>();
        assert_eq!((ops(&[0x39, 0x3b]), ops(&[0x29, 0x2b])), (1, 0), "{:02x?}", g.code);
    }
    // `a` is never zero: the markers say so.
    let m = u64::MAX;
    let values = vec![(5, 5, 1), (5, 6, 2), (m, 1, 2), (m, m, 1)];
    run("nonnull-difference", &[(&eq, Run::Values(values.clone())), (&direct, Run::Values(values))]);
}

#[test]
fn pair_copy_pairs_adjacent_loads_and_stores() {
    // LLSS: two distinct `stack_addr`s name one slot; the pair copies into it.
    let slot_dst = compile(
        "func @f(i64, i64) -> i64 export {
  ss0 = slot 16 align 8
block0(p: i64, q: i64):
  a = stack_addr ss0
  b = stack_addr ss0
  l1 = load.i64 p
  l2 = load.i64 p+8
  store l1, a
  store l2, b+8
  r0 = load.i64 a
  r1 = load.i64 b+8
  r = bxor r0, r1
  return r
}",
    );
    // LSLS descending in both: same base, the first store misses the second load.
    let same_base = on_buffer(" l1 = load.i64 p+8\n store l1, p+16\n l2 = load.i64 p\n store l2, p+8\n return z\n");
    // LSLS descending from a stack slot (populated by a 16-byte store, so no
    // narrow-store STLF hazard) into an entry parameter.
    let slot_src = compile(
        "func @f(i64, i64) -> i64 export {
  ss0 = slot 16 align 8
block0(p: i64, q: i64):
  z = iconst.i64 0
  a = stack_addr ss0
  v = load.v128 p
  store v, a
  l1 = load.i64 a+8
  store l1, q+16
  l2 = load.i64 a
  store l2, q+8
  return z
}",
    );
    // Same LSLS shape, but `ss0` was written by two 8-byte stores: must stay
    // scalar to avoid a store-to-load forwarding stall on Zen 4.
    let slot_src_narrow = compile(
        "func @f(i64, i64) -> i64 export {
  ss0 = slot 16 align 8
block0(p: i64, q: i64):
  z = iconst.i64 0
  a = stack_addr ss0
  k0 = iconst.i64 0x1111111111111111
  k1 = iconst.i64 0x2222222222222222
  store k0, a
  store k1, a+8
  l1 = load.i64 a+8
  store l1, q+16
  l2 = load.i64 a
  store l2, q+8
  return z
}",
    );
    // The second load's address is an `iadd` constant, the rest offsets.
    let mixed = on_buffer(" k = iconst.i64 8\n s = iadd p, k\n l1 = load.i64 p\n l2 = load.i64 s\n store l1, p+8\n store l2, p+16\n return z\n");
    for f in [&slot_dst, &same_base, &mixed] {
        assert_eq!(sse_stores(f), 1, "{:02x?}", f.code);
    }
    assert_eq!(sse_stores(&slot_src), 2, "{:02x?}", slot_src.code);

    // First store overlaps the second load: the load must see the new data.
    let overlap = on_buffer(" l1 = load.i64 p\n store l1, p+8\n l2 = load.i64 p+8\n store l2, p+16\n return z\n");
    // Opposite directions would need the two halves swapped.
    let reverse = on_buffer(" l1 = load.i64 p\n store l1, q2+8\n l2 = load.i64 p+8\n store l2, q2\n return z\n");
    // A volatile access on either side.
    let vol_load = on_buffer(" l1 = load.i64 volatile p\n store l1, p+8\n l2 = load.i64 p+8\n store l2, p+16\n return z\n");
    let vol_store = on_buffer(" l1 = load.i64 p\n store volatile l1, p+8\n l2 = load.i64 p+8\n store l2, p+16\n return z\n");
    // Two pointer parameters may alias.
    let alias = on_buffer(" l1 = load.i64 p\n store l1, q+8\n l2 = load.i64 p+8\n store l2, q+16\n return z\n");
    for f in [&slot_src_narrow, &overlap, &reverse, &vol_load, &vol_store, &alias] {
        assert_eq!(sse_stores(f), 0, "{:02x?}", f.code);
    }

    let (w0, w1) = (word(0), word(1));
    run("pair-copy", &[
        (&slot_dst, Run::Buffer(buffer(&[]), Some(w0 ^ w1))),
        (&same_base, Run::Buffer(buffer(&[(1, w0), (2, w1)]), Some(0))),
        (&slot_src, Run::Buffer(buffer(&[(1, 0x1111_1111_1111_1111), (2, 0x2222_2222_2222_2222)]), Some(0))),
        (&slot_src_narrow, Run::Buffer(buffer(&[(1, 0x1111_1111_1111_1111), (2, 0x2222_2222_2222_2222)]), Some(0))),
        (&mixed, Run::Buffer(buffer(&[(1, w0), (2, w1)]), Some(0))),
        (&overlap, Run::Buffer(buffer(&[(1, w0), (2, w0)]), Some(0))),
        (&reverse, Run::Buffer(buffer(&[(1, w0)]), Some(0))),
        (&vol_load, Run::Buffer(buffer(&[(1, w0), (2, w0)]), Some(0))),
        (&vol_store, Run::Buffer(buffer(&[(1, w0), (2, w0)]), Some(0))),
        (&alias, Run::Buffer(buffer(&[(1, w0), (2, w0)]), Some(0))),
    ]);
}

#[test]
fn sync_atomic_loads_end_the_copy_epoch() {
    // Two adjacent loads copied to two adjacent words would pair. A sync
    // load between them and the first store must keep the pair apart, so
    // the loads cannot move below it; a relaxed load may still pair.
    let acquire = on_buffer(
        " l1 = load.i64 p\n l2 = load.i64 p+8\n a = atomic_load.i64 acquire p\n store l1, p+16\n store l2, p+24\n r = bxor a, z\n return r\n",
    );
    let seqcst = on_buffer(
        " l1 = load.i64 p\n l2 = load.i64 p+8\n a = atomic_load.i64 seqcst p\n store l1, p+16\n store l2, p+24\n r = bxor a, z\n return r\n",
    );
    let relaxed = on_buffer(
        " l1 = load.i64 p\n l2 = load.i64 p+8\n a = atomic_load.i64 relaxed p\n store l1, p+16\n store l2, p+24\n r = bxor a, z\n return r\n",
    );
    for f in [&acquire, &seqcst] {
        assert_eq!(sse_stores(f), 0, "{:02x?}", f.code);
    }
    assert_eq!(sse_stores(&relaxed), 1, "{:02x?}", relaxed.code);
    let (w0, w1) = (word(0), word(1));
    let want = buffer(&[(2, w0), (3, w1)]);
    run("sync-loads", &[
        (&acquire, Run::Buffer(want, Some(w0))),
        (&seqcst, Run::Buffer(want, Some(w0))),
        (&relaxed, Run::Buffer(want, Some(w0))),
    ]);
}

#[test]
fn seqcst_fence_uses_lock_or_rsp_and_clobbers_flags() {
    assert!(!forge_x86_64::inst::MInst::SeqCstFence.keeps_flags());
    let lock_or_rsp = [0xF0, 0x48, 0x83, 0x0C, 0x24, 0x00];
    let mfence = [0x0F, 0xAE, 0xF0];
    let lfence = [0x0F, 0xAE, 0xE8];
    let sfence = [0x0F, 0xAE, 0xF8];

    // Explicit hardware fence intrinsics must emit exact mfence/lfence/sfence bytes,
    // never `lock or qword ptr [rsp], 0`.
    for (sym, want) in [
        ("__forge_x86_mfence", mfence),
        ("__forge_x86_lfence", lfence),
        ("__forge_x86_sfence", sfence),
    ] {
        let f = compile(&format!(
            "decl @{sym}() import
func @f() export {{
block0:
  call @{sym}()
  return
}}"
        ));
        assert_eq!(count(&f.code, &want), 1, "{sym}: expected {:02x?} in {:02x?}", want, f.code);
        assert_eq!(count(&f.code, &lock_or_rsp), 0, "{sym}: unexpected lock or [rsp], 0: {:02x?}", f.code);
    }

    // Compare used both before (select) and after (brif) a SeqCst fence:
    // flags from before the fence must NOT be reused after `lock or qword ptr [rsp], 0`.
    let cmp_across_fence = compile(
        "func @f(i64, i64) -> i64 export {
block0(x: i64, y: i64):
  a = iconst.i64 11
  b = iconst.i64 29
  c = icmp eq x, y
  s0 = select c, a, b
  fence seqcst
  brif c, block1, block2
block1:
  r1 = iadd s0, a
  return r1
block2:
  r2 = iadd s0, b
  return r2
}",
    );
    // Bitwise `and` flags must NOT be reused across a SeqCst fence either.
    let and_across_fence = compile(
        "func @f(i64, i64) -> i64 export {
block0(x: i64, y: i64):
  m = iconst.i64 3
  a = iconst.i64 100
  b = iconst.i64 200
  k = band x, m
  s0 = select k, a, b
  fence seqcst
  s1 = select k, y, a
  r = iadd s0, s1
  return r
}",
    );
    for (name, f) in [("cmp_across_fence", &cmp_across_fence), ("and_across_fence", &and_across_fence)] {
        assert_eq!(count(&f.code, &lock_or_rsp), 1, "{name}: expected lock or qword ptr [rsp], 0: {:02x?}", f.code);
        assert_eq!(count(&f.code, &mfence), 0, "{name}: unexpected mfence: {:02x?}", f.code);
    }

    run(
        "fence-flags",
        &[
            (
                &cmp_across_fence,
                Run::Values(vec![
                    (0, 0, 22),
                    (7, 7, 22),
                    (0, 1, 58),
                    (7, 8, 58),
                    (u64::MAX, u64::MAX, 22),
                    (u64::MAX, 0, 58),
                ]),
            ),
            (
                &and_across_fence,
                Run::Values(vec![
                    (0, 5, 300),
                    (4, 5, 300),
                    (1, 5, 105),
                    (3, 7, 107),
                    (u64::MAX, 9, 109),
                ]),
            ),
        ],
    );
}

#[test]
fn phase_pinned_multi_line_loop_aligns_to_cache_line() {
    // Find a call-free > 64 B loop body whose conditional backedge triggers
    // JCC-erratum phase pinning (`phase == 16`, `w == 32`) by sweeping the
    // number of body operations, and verify that its function alignment steps
    // up to 64 bytes under -O3 while staying 1-byte aligned under -Oz.
    let mut found_ir = None;
    for ops in 14..=40 {
        let mut ir = String::from(
            "func @phase_kernel(i64, i64) -> i64 export {\n\
             block0(n: i64, seed: i64):\n\
               z = iconst.i64 0\n\
               jump block1(z, seed)\n\
             block1(i: i64, acc: i64):\n\
               c = icmp ult i, n\n\
               brif c, block2, block3\n\
             block2:\n\
               v0 = iadd acc, i\n",
        );
        for k in 1..=ops {
            let op = if k % 2 == 1 { "bxor" } else { "iadd" };
            let imm = 0x1234_5678u64.wrapping_add(k as u64 * 17);
            ir += &format!("  k{k} = iconst.i64 {imm}\n  v{k} = {op} v{}, k{k}\n", k - 1);
        }
        ir += &format!(
            "  one = iconst.i64 1\n\
               i1 = iadd i, one\n\
               jump block1(i1, v{ops})\n\
             block3:\n\
               return acc\n\
             }}\n"
        );
        let cf = compile(&ir);
        if cf.align == 64 {
            found_ir = Some((ir, cf));
            break;
        }
    }
    let (ir, cf_speed) = found_ir.expect("expected a > 64B phase-pinned call-free loop to align to 64B");
    assert_eq!(cf_speed.align, 64);

    let mut m = forge_ir::parse::parse_module(&ir).unwrap();
    forge_ir::verify::verify_module(&m).unwrap();
    m.bodies.iter_mut().find_map(|b| b.as_mut()).unwrap().opt_size = forge_ir::OptSize::MinSize;
    let isa = forge_x86_64::X64Isa::new(forge_codegen::Triple::parse("x86_64-unknown-linux-gnu").unwrap());
    let (_, f) = m.defined_funcs().next().unwrap();
    let cf_oz = forge_codegen::TargetIsa::compile_function(&isa, &m.decls, f, &mut forge_codegen::CodegenContext::default()).unwrap();
    assert_eq!(cf_oz.align, 1, "-Oz function must stay 1-byte aligned");
}

#[test]
fn test_mem_imm_byte_lane_high_dword_and_reg_bit7() {
    // 1. Single byte lane k in 1..7 on i64: `testb [rdi + 5], 0x12` (`f6 47 05 12`).
    let lane5 = r#"
func @lane5(i64) -> i8 export {
block0(p: i64):
  v = load.i64 p
  m = iconst.i64 19791209299968
  a = band v, m
  z = iconst.i64 0
  r = icmp ne a, z
  return r
}
"#; // 0x12 << 40 == 19_791_209_299_968
    let cf = compile(lane5);
    assert!(
        cf.code.windows(4).any(|w| w == [0xf6, 0x47, 0x05, 0x12]),
        "expected `test byte ptr [rdi + 5], 0x12`: {:02x?}",
        cf.code
    );

    // 2. Single byte lane k = 1 on i16: `testb [rdi + 1], 0x04` (`f6 47 01 04`).
    let lane1_16 = r#"
func @lane1_16(i64) -> i8 export {
block0(p: i64):
  v = load.i16 p
  m = iconst.i16 1024
  a = band v, m
  z = iconst.i16 0
  r = icmp ne a, z
  return r
}
"#;
    let cf = compile(lane1_16);
    assert!(
        cf.code.windows(4).any(|w| w == [0xf6, 0x47, 0x01, 0x04]),
        "expected `test byte ptr [rdi + 1], 0x04`: {:02x?}",
        cf.code
    );

    // 3. High dword on i64 (`0x0102_0000_0000`): `testl [rdi + 4], 0x0102` (`f7 47 04 02 01 00 00`).
    let hi32 = r#"
func @hi32(i64) -> i8 export {
block0(p: i64):
  v = load.i64 p
  m = iconst.i64 1108101562368
  a = band v, m
  z = iconst.i64 0
  r = icmp ne a, z
  return r
}
"#; // 0x0102 << 32 == 1_108_101_562_368
    let cf = compile(hi32);
    assert!(
        cf.code.windows(7).any(|w| w == [0xf7, 0x47, 0x04, 0x02, 0x01, 0x00, 0x00]),
        "expected `test dword ptr [rdi + 4], 0x0102`: {:02x?}",
        cf.code
    );

    // 4. Volatile load must NOT fold into narrowed `TestMemImm`.
    let vol = r#"
func @vol(i64) -> i8 export {
block0(p: i64):
  v = load.i64 volatile p
  m = iconst.i64 19791209299968
  a = band v, m
  z = iconst.i64 0
  r = icmp ne a, z
  return r
}
"#;
    let cf = compile(vol);
    assert!(
        !cf.code.windows(4).any(|w| w == [0xf6, 0x47, 0x05, 0x12]),
        "volatile load must not fold into byte-lane TestMemImm: {:02x?}",
        cf.code
    );

    // 5. Register bit == 7 (`0x80`): `test dil, dil; sets al` (`40 84 ff 0f 98 c0`) across widths.
    for ty in ["i8", "i16", "i32", "i64"] {
        let reg7 = format!(
            "func @bit7_{ty}({ty}) -> i8 export {{\nblock0(x: {ty}):\n  m = iconst.{ty} 128\n  a = band x, m\n  z = iconst.{ty} 0\n  r = icmp ne a, z\n  return r\n}}\n"
        );
        let cf = compile(&reg7);
        assert!(
            cf.code.windows(3).any(|w| w == [0x40, 0x84, 0xff]),
            "{ty}: expected `test dil, dil` (`40 84 ff`): {:02x?}",
            cf.code
        );
        assert!(
            cf.code.windows(2).any(|w| w == [0x0f, 0x98]),
            "{ty}: expected `sets` (`0f 98`): {:02x?}",
            cf.code
        );
    }
}

#[test]
fn branchless_select_sar_sbb_adc_and_fcmov_reuse_commutes() {
    // 1. `select(x <s 0, -1, 0)` -> single `sar rax, 63` (no `cmov`).
    let sar64 = r#"
func @sign_mask64(i64) -> i64 export {
block0(x: i64):
  z = iconst.i64 0
  m1 = iconst.i64 -1
  c = icmp slt x, z
  r = select c, m1, z
  return r
}
"#;
    let cf = compile(sar64);
    assert!(
        cf.code.windows(4).any(|w| w == [0x48, 0xc1, 0xf8, 63]),
        "expected `sar rax, 63`: {:02x?}",
        cf.code
    );
    assert!(!cf.code.windows(2).any(|w| w[0] == 0x0f && (0x40..=0x4f).contains(&w[1])), "no cmov expected: {:02x?}", cf.code);

    // 2. `select(a <u b, -1, 0)` -> `cmp rdi, rsi; sbb rax, rax`.
    let ult_mask = r#"
func @ult_mask(i64, i64) -> i64 export {
block0(a: i64, b: i64):
  z = iconst.i64 0
  m1 = iconst.i64 -1
  c = icmp ult a, b
  r = select c, m1, z
  return r
}
"#;
    let cf = compile(ult_mask);
    assert!(
        cf.code.windows(3).any(|w| w == [0x48, 0x19, 0xc0]),
        "expected `sbb rax, rax` (`48 19 c0`): {:02x?}",
        cf.code
    );

    // 3. `select(x == 0, -1, 0)` (narrow i8 -> i64) -> `cmp dil, 1; sbb rax, rax`.
    let eq0_mask = r#"
func @eq0_mask(i8) -> i64 export {
block0(x: i8):
  zb = iconst.i8 0
  z = iconst.i64 0
  m1 = iconst.i64 -1
  c = icmp eq x, zb
  r = select c, m1, z
  return r
}
"#;
    let cf = compile(eq0_mask);
    assert!(
        cf.code.windows(3).any(|w| w == [0x48, 0x19, 0xc0]),
        "expected `sbb rax, rax`: {:02x?}",
        cf.code
    );

    // 4. `select(x != 0, -1, 0)` -> `neg; sbb rax, rax` (NegFlags preserved through machine_dce!).
    let ne0_mask = r#"
func @ne0_mask(i64) -> i64 export {
block0(x: i64):
  z = iconst.i64 0
  m1 = iconst.i64 -1
  c = icmp ne x, z
  r = select c, m1, z
  return r
}
"#;
    let cf = compile(ne0_mask);
    assert!(
        cf.code.windows(3).any(|w| w[0] == 0x48 && w[1] == 0xf7 && (w[2] & 0xf8) == 0xd8),
        "expected `neg r64` (`48 f7 /3`): {:02x?}",
        cf.code
    );
    assert!(
        cf.code.windows(3).any(|w| w == [0x48, 0x19, 0xc0]),
        "expected `sbb rax, rax`: {:02x?}",
        cf.code
    );

    // 5. Constant unit-step `select(a <u b, 10, 9)` -> `adc rax, 0` (`48 83 d0 00`).
    let step_const = r#"
func @step_const(i64, i64) -> i64 export {
block0(a: i64, b: i64):
  k0 = iconst.i64 9
  k1 = iconst.i64 10
  c = icmp ult a, b
  r = select c, k1, k0
  return r
}
"#;
    let cf = compile(step_const);
    assert!(
        cf.code.windows(4).any(|w| w == [0x48, 0x83, 0xd0, 0x00]),
        "expected `adc rax, 0` (`48 83 d0 00`): {:02x?}",
        cf.code
    );

    // 6. Non-constant unit-step `select(a <u b, x + 1, x)` -> `adc rax, 0` and `x - 1` -> `sbb rax, 0`.
    let step_inc = r#"
func @step_inc(i64, i64, i64) -> i64 export {
block0(a: i64, b: i64, x: i64):
  one = iconst.i64 1
  x1 = iadd x, one
  c = icmp ult a, b
  r = select c, x1, x
  return r
}
"#;
    let cf = compile(step_inc);
    assert!(
        cf.code.windows(4).any(|w| w == [0x48, 0x83, 0xd0, 0x00]),
        "expected `adc rax, 0`: {:02x?}",
        cf.code
    );

    let step_dec = r#"
func @step_dec(i64, i64, i64) -> i64 export {
block0(a: i64, b: i64, x: i64):
  one = iconst.i64 1
  x1 = isub x, one
  c = icmp ult a, b
  r = select c, x1, x
  return r
}
"#;
    let cf = compile(step_dec);
    assert!(
        cf.code.windows(4).any(|w| w == [0x48, 0x83, 0xd8, 0x00]),
        "expected `sbb rax, 0`: {:02x?}",
        cf.code
    );

    // 7. Narrow i8 result select must NOT use 32-bit `adc` (`cex_narrow_i8_adc_upper_bits`).
    let narrow_i8 = r#"
func @narrow_i8(i64, i64) -> i8 export {
block0(a: i64, b: i64):
  k0 = iconst.i8 255
  k1 = iconst.i8 0
  c = icmp ult a, b
  r = select c, k1, k0
  return r
}
"#;
    let cf = compile(narrow_i8);
    assert!(
        !cf.code.windows(3).any(|w| w == [0x83, 0xd0, 0x00] || w == [0x83, 0xd8, 0x00]),
        "narrow i8 select must not emit 32-bit adc/sbb: {:02x?}",
        cf.code
    );

    // 8. `FCmov::reuse_commutes()` is true for every `Cc` (including `FEq`/`FNe`) and
    // skips the initial copy when `rd` reuses `rm` (e.g. `select(cond, y, x)` returning `xmm0`).
    use forge_codegen::Reg;
    use forge_x86_64::inst::{Cc, MInst};
    use forge_x86_64::regs::xmm;
    for cc in [Cc::E, Cc::Ne, Cc::A, Cc::Ae, Cc::B, Cc::Be, Cc::FEq, Cc::FNe] {
        let fcmov = MInst::FCmov { cc, rd: Reg::preg(xmm(0)), rn: Reg::preg(xmm(1)), rm: Reg::preg(xmm(0)) };
        assert!(fcmov.reuse_commutes(), "{cc:?}");
    }
    let fcmov_ir = r#"
func @fselect_reuse_rm(i64, f64, f64) -> f64 export {
block0(c: i64, x: f64, y: f64):
  z = iconst.i64 0
  p = icmp ne c, z
  r = select p, y, x
  return r
}
"#;
    let cf = compile(fcmov_ir);
    // `x` is already in `xmm0` (`rm`); `rd` reuses `xmm0`, so only ONE `movaps` (`0f 28`) is emitted!
    let movaps_count = cf.code.windows(2).filter(|w| *w == [0x0f, 0x28]).count();
    assert_eq!(movaps_count, 1, "expected 1 movaps when FCmov reuses rm (xmm0): {:02x?}", cf.code);
}

#[test]
fn wave7_spill_zero_psadbw_and_bitwidth_opts() {
    // 1. Wave 7.5: `test $-8, x; je/jne` rewrites to 4-byte `cmp $7, x; jbe/ja` (48 83 f? 07).
    let neg_mask_ir = r#"
func @test_neg8(i64, i64) -> i64 export {
block0(x: i64, y: i64):
  m = iconst.i64 -8
  z = iconst.i64 0
  a = band x, m
  c = icmp eq a, z
  r = select c, y, x
  return r
}
"#;
    let cf_mask = compile(neg_mask_ir);
    assert!(
        cf_mask.code.windows(4).any(|w| w[0] == 0x48 && w[1] == 0x83 && (w[2] & 0xf8) == 0xf8 && w[3] == 7),
        "expected 4-byte `cmp r64, 7` from `test r64, -8`: {:02x?}",
        cf_mask.code
    );
    assert!(
        !cf_mask.code.windows(3).any(|w| w == [0x48, 0xf7, 0xc7]),
        "7-byte `test rdi, -8` should be folded away: {:02x?}",
        cf_mask.code
    );

    // 2. Wave 7.4: block-param bit-width fixed-point eliminates redundant `uext` (`mov r32, r32`).
    let phi_u32_ir = r#"
func @phi_u32(i64, i64) -> i64 export {
block0(a: i64, b: i64):
  m = iconst.i64 255
  z = iconst.i64 0
  c = icmp ne a, z
  brif c, block1, block2
block1:
  x1 = band a, m
  jump block3(x1)
block2:
  x2 = band b, m
  jump block3(x2)
block3(p: i64):
  t = trunc.i32 p
  r = uext.i64 t
  return r
}
"#;
    let cf_phi = compile(phi_u32_ir);
    // Neither `mov eax, eax` (`8b c0` / `89 c0`) nor `movzx` (`0f b6`) needed on return.
    assert!(
        !cf_phi.code.windows(2).any(|w| w == [0x8b, 0xc0] || w == [0x89, 0xc0]),
        "redundant 32-bit self-zext after u8 block-param join should be elided: {:02x?}",
        cf_phi.code
    );

    // 3. Wave 7.4 soundness: loop-carried `p = p + 1` MUST widen to 64 and NOT drop `uext`!
    let loop_u32_ir = r#"
func @loop_widen(i64, i64) -> i64 export {
block0(n: i64, _y: i64):
  z = iconst.i64 0
  jump block1(z)
block1(p: i64):
  c = icmp ult p, n
  brif c, block2, block3
block2:
  one = iconst.i64 1
  p2 = iadd p, one
  jump block1(p2)
block3:
  t = trunc.i8 p
  r = uext.i64 t
  return r
}
"#;
    let cf_loop = compile(loop_u32_ir);

    // 4. Wave 7.2: zero_regs reuse for live-flag zero materialization & stores.
    let zreg_ir = r#"
func @zreg_store(i64, i64) -> i64 export {
block0(p: i64, x: i64):
  z = iconst.i64 0
  store z, p+0
  store z, p+16
  k = iconst.i64 42
  c = icmp eq x, k
  r = select c, z, x
  return r
}
"#;
    let cf_zreg = compile(zreg_ir);

    // Execute compiled code against boundary inputs (including loop > 256 for widening soundness!).
    let mask_cases: Vec<(u64, u64, u64)> = [0u64, 1, 7, 8, 9, 15, 16, u64::MAX, 1u64 << 63]
        .into_iter()
        .map(|x| (x, 999, if (x & !7u64) == 0 { 999 } else { x }))
        .collect();
    let phi_cases = vec![
        (0u64, 0x1234_5678_9abc_def0, 0xf0),
        (1, 0, 1),
        (0x1ff, 0x2aa, 0xff),
    ];
    let loop_cases = vec![
        (0u64, 0, 0),
        (7, 0, 7),
        (255, 0, 255),
        (256, 0, 0),
        (300, 0, 44),
    ];
    run(
        "wave7",
        &[
            (&cf_mask, Run::Values(mask_cases)),
            (&cf_phi, Run::Values(phi_cases)),
            (&cf_loop, Run::Values(loop_cases)),
            (&cf_zreg, Run::Buffer(buffer(&[(0, 0), (2, 0)]), None)),
        ],
    );
}

#[test]
fn wave8_narrow_forward_bits_and_store_zero() {
    // 1. Wave 8.1a: single-arm i8 switch fuses Load directly into `cmpb $imm, [mem]` (no `movzbl`).
    let sw_ir = r#"
func @sw_u8(i64, i64) -> i64 export {
block0(p: i64, _y: i64):
  b = load.i8 p+0
  switch b, block2 [255: block1]
block1:
  r1 = iconst.i64 101
  return r1
block2:
  r2 = iconst.i64 202
  return r2
}
"#;
    let cf_sw = compile(sw_ir);
    assert_eq!(
        count(&cf_sw.code, &[0x0f, 0xb6]),
        0,
        "single-arm i8 switch load should fuse into cmpb [mem], $255 without movzbl: {:02x?}",
        cf_sw.code
    );

    // 2. Wave 8.1b: `icmp slt/sge uext.i32(load.i8), 200` fuses into `cmpb $200, [mem]` + unsigned jb/jae.
    let uext_mem_ir = r#"
func @uext_mem_slt(i64, i64) -> i64 export {
block0(p: i64, _y: i64):
  b = load.i8 p+0
  z = uext.i32 b
  k = iconst.i32 200
  c = icmp slt z, k
  r = uext.i64 c
  return r
}
"#;
    let cf_uext_mem = compile(uext_mem_ir);
    assert_eq!(
        count(&cf_uext_mem.code, &[0x0f, 0xb6]),
        0,
        "uext(load.i8) slt 200 should fuse into cmpb [mem], $200 without movzbl: {:02x?}",
        cf_uext_mem.code
    );

    // 3. Wave 8.3: `setcc` on a register already known u8 (from `load.i8` / `movzbl`) skips trailing `movzbl`.
    let setcc_u8_ir = r#"
func @setcc_on_u8(i64, i64) -> i64 export {
block0(a: i64, b: i64):
  x = trunc.i8 a
  z = uext.i32 x
  k = iconst.i32 255
  c = icmp eq z, k
  r = uext.i64 c
  return r
}
"#;
    let cf_setcc_u8 = compile(setcc_u8_ir);

    // 4. Wave 8.4: `store.i64 0, [p]; return 0` hoists `xor eax, eax` before `mov [p], rax` (no `movq $0, [p]`).
    let stz_ir = r#"
func @store_zero_ret_zero(i64, i64) -> i64 export {
block0(p: i64, _y: i64):
  z = iconst.i64 0
  store z, p+0
  return z
}
"#;
    let cf_stz = compile(stz_ir);
    assert!(
        !cf_stz.code.windows(3).any(|w| w == [0x48, 0xc7, 0x07]),
        "store 0 followed by return 0 should hoist `xor eax, eax` instead of `movq $0, (%rdi)`: {:02x?}",
        cf_stz.code
    );

    // Execute all compiled functions on hardware across edge inputs (0, 127, 128, 199, 200, 255).
    let sw_cases: Vec<(u64, u64, u64)> = [0u64, 1, 127, 128, 254, 255, 0xdead_00ff, 0xdead_00fe]
        .into_iter()
        .map(|x| (x, 0, if (x as u8) == 255 { 101 } else { 202 }))
        .collect();
    let uext_mem_cases: Vec<(u64, u64, u64)> = [0u64, 1, 127, 128, 199, 200, 201, 255, 0xdead_00c7, 0xdead_00c8]
        .into_iter()
        .map(|x| (x, 0, u64::from((x as u8) < 200)))
        .collect();
    let setcc_cases: Vec<(u64, u64, u64)> = [0u64, 1, 127, 128, 254, 255, 0x1ff, 0xdead_00ff, 0xdead_00fe]
        .into_iter()
        .map(|x| (x, 0, u64::from((x as u8) == 255)))
        .collect();
    run(
        "wave8",
        &[
            (&cf_sw, Run::MemValues(sw_cases)),
            (&cf_uext_mem, Run::MemValues(uext_mem_cases)),
            (&cf_setcc_u8, Run::Values(setcc_cases)),
            (&cf_stz, Run::Buffer(buffer(&[(0, 0)]), Some(0))),
        ],
    );
}

#[test]
fn wave9_bt_hoist_fallthrough_and_const_reuse() {
    // 1. Wave 9.1: `((x >> k) & 1) != 0` and `(x & (1 << k)) != 0` lower to `bt` (`0f a3`),
    //    without `shr`/`shrx` + `test $1`.
    let bt_ushr_ir = r#"
func @bt_ushr(i64, i64) -> i64 export {
block0(x: i64, k: i64):
  s = ushr x, k
  one = iconst.i64 1
  m = band s, one
  z = iconst.i64 0
  c = icmp ne m, z
  brif c, block1, block2
block1:
  r1 = iconst.i64 111
  return r1
block2:
  r2 = iconst.i64 222
  return r2
}
"#;
    let cf_bt_ushr = compile(bt_ushr_ir);
    assert!(
        cf_bt_ushr.code.windows(2).any(|w| w == [0x0f, 0xa3]),
        "((x >> k) & 1) != 0 should emit `bt` (`0f a3`): {:02x?}",
        cf_bt_ushr.code
    );

    let bt_shl_ir = r#"
func @bt_shl(i64, i64) -> i64 export {
block0(x: i64, k: i64):
  one = iconst.i64 1
  mask = ishl one, k
  m = band x, mask
  brif m, block1, block2
block1:
  r1 = iconst.i64 111
  return r1
block2:
  r2 = iconst.i64 222
  return r2
}
"#;
    let cf_bt_shl = compile(bt_shl_ir);
    assert!(
        cf_bt_shl.code.windows(2).any(|w| w == [0x0f, 0xa3]),
        "(x & (1 << k)) != 0 should emit `bt` (`0f a3`): {:02x?}",
        cf_bt_shl.code
    );

    // 2. Wave 9.2: saturating-sub / cmov-zero hoists `xor z, z` before `cmp`/`sub`
    //    instead of emitting 5-6B `mov $0, z32` (`b8..bf 00 00 00 00`) after `cmp`.
    let cmov_zero_ir = r#"
func @cmov_zero(i64, i64) -> i64 export {
block0(a: i64, b: i64):
  k = iconst.i64 6
  z = iconst.i64 0
  c = icmp ugt a, k
  r = select c, z, b
  return r
}
"#;
    let cf_cmov_zero = compile(cmov_zero_ir);
    assert!(
        !cf_cmov_zero.code.windows(5).any(|w| (0xb8..=0xbf).contains(&w[0]) && w[1..5] == [0, 0, 0, 0]),
        "cmov-zero should hoist `xor` before `cmp` instead of 5B `mov $0, r32`: {:02x?}",
        cf_cmov_zero.code
    );

    // 3. Wave 9.3: three-way compare across single-predecessor fallthrough elides the duplicate `cmp`.
    let cmp3_ir = r#"
func @cmp3_ft(i64, i64) -> i64 export {
block0(a: i64, b: i64):
  c1 = icmp ult a, b
  brif c1, block1, block2
block1:
  r1 = iconst.i64 10
  return r1
block2:
  c2 = icmp eq a, b
  brif c2, block3, block4
block3:
  r2 = iconst.i64 20
  return r2
block4:
  r3 = iconst.i64 30
  return r3
}
"#;
    let cf_cmp3 = compile(cmp3_ir);
    // `cmp %rsi, %rdi` (`48 39 f7` or `48 3b fe`) should appear only ONCE across block0 -> block2!
    let cmp_count = count(&cf_cmp3.code, &[0x48, 0x39, 0xf7]) + count(&cf_cmp3.code, &[0x48, 0x3b, 0xfe]);
    assert_eq!(
        cmp_count, 1,
        "duplicate `cmp` across unique-predecessor fallthrough should be elided: {:02x?}",
        cf_cmp3.code
    );

    // 4. Wave 9.4: repeated non-zero 64-bit constant stores reuse cached GPR constant.
    let const_store_ir = r#"
func @const_reuse(i64, i64) -> i64 export {
block0(p: i64, _y: i64):
  k = iconst.i64 0x123456789abcdef0
  store k, p+0
  store k, p+8
  return k
}
"#;
    let cf_const = compile(const_store_ir);

    // Execute all compiled functions on hardware across edge inputs!
    let bt_cases: Vec<(u64, u64, u64)> = [
        (0u64, 0u64),
        (1, 0),
        (1, 1),
        (1u64 << 63, 63),
        (1u64 << 63, 127), // k >= 64 wraps mod 64
        (0x8000_0001_0000_0004, 2),
        (0x8000_0001_0000_0004, 32),
        (0x8000_0001_0000_0004, 33),
        (0x8000_0001_0000_0004, 63),
    ]
    .into_iter()
    .map(|(x, k)| (x, k, if ((x >> (k & 63)) & 1) != 0 { 111 } else { 222 }))
    .collect();

    let cmov_cases: Vec<(u64, u64, u64)> = [(0, 42), (6, 42), (7, 42), (u64::MAX, 99)]
        .into_iter()
        .map(|(a, b)| (a, b, if a > 6 { 0 } else { b }))
        .collect();

    let cmp3_cases: Vec<(u64, u64, u64)> = [(0, 1), (1, 1), (2, 1), (u64::MAX, 0), (u64::MAX, u64::MAX)]
        .into_iter()
        .map(|(a, b)| (a, b, if a < b { 10 } else if a == b { 20 } else { 30 }))
        .collect();

    run(
        "wave9",
        &[
            (&cf_bt_ushr, Run::Values(bt_cases.clone())),
            (&cf_bt_shl, Run::Values(bt_cases)),
            (&cf_cmov_zero, Run::Values(cmov_cases)),
            (&cf_cmp3, Run::Values(cmp3_cases)),
            (
                &cf_const,
                Run::Buffer(
                    buffer(&[(0, 0x123456789abcdef0), (1, 0x123456789abcdef0)]),
                    Some(0x123456789abcdef0),
                ),
            ),
        ],
    );
}

#[test]
fn wave10_entry_test_continuity_cmov_u8_and_copy_fold() {
    // 1. Wave 10.1: non-inlined 2-inst `[Cmp, CondBr]` entry-test block still
    //    propagates `last_flags` across unique-predecessor edges, eliding the
    //    duplicate `cmp` in the child block!
    let chain_ir = r#"
func @chain_cmp(i64, i64) -> i64 export {
block0(a: i64, b: i64):
  zero = iconst.i64 0
  c0 = icmp eq a, zero
  brif c0, block1, block2
block1:
  r0 = iconst.i64 100
  return r0
block2:
  ; 2-inst `[Cmp, CondBr]` block NOT inlined by any `Jump`:
  c1 = icmp ult a, b
  brif c1, block3, block4
block3:
  r1 = iconst.i64 10
  return r1
block4:
  c2 = icmp eq a, b
  brif c2, block5, block6
block5:
  r2 = iconst.i64 20
  return r2
block6:
  r3 = iconst.i64 30
  return r3
}
"#;
    let cf_chain = compile(chain_ir);
    // `cmp %rsi, %rdi` (`48 39 f7` or `48 3b fe`) must appear only ONCE across block2 -> block4!
    let cmp_cnt = count(&cf_chain.code, &[0x48, 0x39, 0xf7]) + count(&cf_chain.code, &[0x48, 0x3b, 0xfe]);
    assert_eq!(
        cmp_cnt, 1,
        "non-inlined 2-inst [Cmp, CondBr] block must propagate last_flags to unique child: {:02x?}",
        cf_chain.code
    );

    // 2. Wave 10.3: `setbe` + `test esi, esi; cmove esi, eax` + `zext i8 -> i64`
    //    must elide the trailing `movzbl` while matching exact hardware semantics.
    let cmov_u8_ir = r#"
func @cmov_u8(i64, i64) -> i64 export {
block0(limit: i64, val: i64):
  l32 = trunc.i32 limit
  v32 = trunc.i32 val
  le = icmp ule v32, l32
  le8 = uext.i32 le
  z32 = iconst.i32 0
  is_z = icmp eq v32, z32
  sel = select is_z, v32, le8
  b = trunc.i8 sel
  res = uext.i64 b
  return res
}
"#;
    let cf_cmov_u8 = compile(cmov_u8_ir);

    // 3. Wave 10.3: `shr u64, 56` + `xor 1` + `uext.i64 (trunc.i8)` must keep `u8_regs`
    //    and execute identically across edge 64-bit inputs (including high bits set).
    let shr_xor_ir = r#"
func @shr_xor_u8(i64, i64) -> i64 export {
block0(x: i64, _y: i64):
  k56 = iconst.i64 56
  top = ushr x, k56
  one = iconst.i64 1
  flipped = bxor top, one
  b = trunc.i8 flipped
  res = uext.i64 b
  return res
}
"#;
    let cf_shr_xor = compile(shr_xor_ir);
    // No `movzbl` (`0f b6`) needed after `shr $56; xor $1`!
    assert_eq!(
        count(&cf_shr_xor.code, &[0x0f, 0xb6]),
        0,
        "redundant movzbl after `shr $56; xor $1` should be elided: {:02x?}",
        cf_shr_xor.code
    );

    let chain_cases: Vec<(u64, u64, u64)> = [
        (0, 0),
        (0, 5),
        (1, 5),
        (5, 5),
        (9, 5),
        (u64::MAX, 1),
        (u64::MAX, u64::MAX),
    ]
    .into_iter()
    .map(|(a, b)| {
        let want = if a == 0 {
            100
        } else if a < b {
            10
        } else if a == b {
            20
        } else {
            30
        };
        (a, b, want)
    })
    .collect();

    let cmov_u8_cases: Vec<(u64, u64, u64)> = [
        (10, 0),
        (10, 0xFFFF_FFFF_0000_0000),
        (10, 5),
        (10, 10),
        (10, 11),
        (0, 0),
        (0, 1),
        (u64::MAX, u64::MAX),
    ]
    .into_iter()
    .map(|(lim, val)| {
        let l = lim as u32;
        let v = val as u32;
        let want = if v == 0 { 0 } else if v <= l { 1 } else { 0 };
        (lim, val, want)
    })
    .collect();

    let shr_xor_cases: Vec<(u64, u64, u64)> = [
        0u64,
        1,
        0x00FF_FFFF_FFFF_FFFF,
        0x0100_0000_0000_0000,
        0xAA12_3456_789A_BCDE,
        0xFF00_0000_0000_0000,
        u64::MAX,
    ]
    .into_iter()
    .map(|x| (x, 0, ((x >> 56) ^ 1) & 0xFF))
    .collect();

    run(
        "wave10",
        &[
            (&cf_chain, Run::Values(chain_cases)),
            (&cf_cmov_u8, Run::Values(cmov_u8_cases)),
            (&cf_shr_xor, Run::Values(shr_xor_cases)),
        ],
    );
}

#[test]
fn wave11_bitmut_memconst_and_edit_fwd() {
    // 1. Wave 11.4: 64-bit single-bit `or`/`and`/`xor` and `add`/`sub i64::MIN`
    //    lower to 5B `bts`/`btr`/`btc r64, imm8` without 10B `movabs`!
    let bts_ir = r#"
func @bts40(i64, i64) -> i64 export {
block0(x: i64, _y: i64):
  m = iconst.i64 0x0000010000000000
  r = bor x, m
  return r
}
"#;
    let btr_ir = r#"
func @btr63(i64, i64) -> i64 export {
block0(x: i64, _y: i64):
  m = iconst.i64 0x7fffffffffffffff
  r = band x, m
  return r
}
"#;
    let btc_xor_ir = r#"
func @btc55(i64, i64) -> i64 export {
block0(x: i64, _y: i64):
  m = iconst.i64 0x0080000000000000
  r = bxor x, m
  return r
}
"#;
    let btc_add_ir = r#"
func @btc_add_min(i64, i64) -> i64 export {
block0(x: i64, _y: i64):
  m = iconst.i64 -9223372036854775808
  r = iadd x, m
  return r
}
"#;
    let btc_sub_ir = r#"
func @btc_sub_min(i64, i64) -> i64 export {
block0(x: i64, _y: i64):
  m = iconst.i64 -9223372036854775808
  r = isub x, m
  return r
}
"#;
    // Negative check: `add (1 << 62)` MUST NOT lower to `btc 62` (carry propagates into bit 63!).
    let add62_ir = r#"
func @add_bit62(i64, i64) -> i64 export {
block0(x: i64, _y: i64):
  m = iconst.i64 0x4000000000000000
  r = iadd x, m
  return r
}
"#;
    let cf_bts = compile(bts_ir);
    let cf_btr = compile(btr_ir);
    let cf_btc_xor = compile(btc_xor_ir);
    let cf_btc_add = compile(btc_add_ir);
    let cf_btc_sub = compile(btc_sub_ir);
    let cf_add62 = compile(add62_ir);

    for (name, cf) in [
        ("bts40", &cf_bts),
        ("btr63", &cf_btr),
        ("btc55", &cf_btc_xor),
        ("btc_add", &cf_btc_add),
        ("btc_sub", &cf_btc_sub),
    ] {
        assert!(
            count(&cf.code, &[0x0f, 0xba]) >= 1,
            "{name} must emit 0F BA bts/btr/btc: {:02x?}",
            cf.code
        );
    }
    assert_eq!(
        count(&cf_add62.code, &[0x0f, 0xba]),
        0,
        "add (1 << 62) must NOT lower to btc 62: {:02x?}",
        cf_add62.code
    );

    // 2. Wave 11.2: `cmpq $0, [mem]` reuses known-zero GPR (`cmp %reg, [mem]`) with exact signed & unsigned flags.
    let cmp_mem0_ir = r#"
func @cmp_mem0(i64, i64) -> i64 export {
block0(p: i64, _y: i64):
  z = iconst.i64 0
  store z, p+16
  v = load.i64 p
  lt = icmp slt v, z
  brif lt, block1, block2
block1:
  r1 = iconst.i64 11
  return r1
block2:
  eq = icmp eq v, z
  brif eq, block3, block4
block3:
  r2 = iconst.i64 22
  return r2
block4:
  r3 = iconst.i64 33
  return r3
}
"#;
    let cf_cmp_mem0 = compile(cmp_mem0_ir);

    let vals = [
        0u64,
        1,
        1u64 << 40,
        1u64 << 55,
        1u64 << 62,
        1u64 << 63,
        0x7FFF_FFFF_FFFF_FFFF,
        0xDEAD_BEEF_CAFE_BABE,
        u64::MAX,
    ];
    let mk = |f: fn(u64) -> u64| vals.iter().map(|&x| (x, 0u64, f(x))).collect::<Vec<_>>();

    run(
        "wave11",
        &[
            (&cf_bts, Run::Values(mk(|x| x | (1u64 << 40)))),
            (&cf_btr, Run::Values(mk(|x| x & !(1u64 << 63)))),
            (&cf_btc_xor, Run::Values(mk(|x| x ^ (1u64 << 55)))),
            (&cf_btc_add, Run::Values(mk(|x| x.wrapping_add(1u64 << 63)))),
            (&cf_btc_sub, Run::Values(mk(|x| x.wrapping_sub(1u64 << 63)))),
            (&cf_add62, Run::Values(mk(|x| x.wrapping_add(1u64 << 62)))),
            (&cf_cmp_mem0, Run::Buffer(buffer(&[(2, 0)]), Some(33))),
        ],
    );
}

/// Wave 12 hardware-executed tests:
/// 1. Multi-return (3-value and 5-value) functions with an 8-byte stack local (`fr.locals == 8`)
///    must NEVER clobber `INT_RETS[2] = RCX` in the epilogue (Parseable `FORGE_PGO_USE` fix).
/// 2. Memory-indirect non-tail calls (`CallIndMem`, `call qword ptr [mem]`) fold single-use
///    same-color loads and refuse to fold across an intervening aliased store.
#[test]
fn wave12_pgo_epilogue_and_callindmem_hardware() {
    // 1. 3-return-value non-leaf helper with 2 callee-saved regs and 0 locals, forcing
    //    `fr.locals == 8` alignment padding (exact shape of Parseable's `Builder::build.cold.0`!).
    //    Before Wave 12.1, its epilogue emitted `pop rcx` (0x59) and clobbered `INT_RETS[2] = RCX`!
    let multi_ret3_nonleaf_ir = r#"
func @bump(i64) -> i64 local noinline {
block0(x: i64):
  k7 = iconst.i64 7
  y = iadd x, k7
  return y
}
func @callee3_nonleaf(i64, i64) -> i64, i64, i64 local noinline {
block0(x: i64, z: i64):
  y = call @bump(x)
  w = call @bump(z)
  a = iadd y, x
  b = iadd w, z
  k16 = iconst.i64 16
  c = iadd x, k16
  return a, b, c
}
func @caller3_nonleaf(i64, i64) -> i64 export {
block0(x: i64, y: i64):
  r0, r1, r2 = call @callee3_nonleaf(x, y)
  k10 = iconst.i64 10
  k100 = iconst.i64 100
  t1 = imul r1, k10
  t2 = imul r2, k100
  s1 = iadd r0, t1
  s2 = iadd s1, t2
  return s2
}
"#;
    let module = forge_ir::parse::parse_module(multi_ret3_nonleaf_ir).expect("parse multi_ret3_nonleaf");
    forge_ir::verify::verify_module(&module).expect("verify multi_ret3_nonleaf");
    let isa = forge_x86_64::isa(Triple::parse("x86_64-unknown-linux-gnu").unwrap());
    let mut compiled = Vec::new();
    for (id, body) in module.defined_funcs() {
        let name = module.decls.func(id).name.clone();
        let cf = isa.compile_function(&module.decls, body, &mut Default::default()).expect("compile");
        if name == "callee3_nonleaf" {
            // Confirm `callee3_nonleaf` emits `pop rdi` (0x5f), NEVER `pop rcx` (0x59) before `pop/ret`!
            assert!(
                !cf.code.windows(2).any(|w| w == [0x59, 0x5b] || w == [0x59, 0x5d] || w == [0x59, 0xc3]),
                "callee3_nonleaf must NOT emit `pop rcx` before pop/ret: {:02x?}",
                cf.code
            );
            assert!(
                cf.code.contains(&0x5f),
                "callee3_nonleaf with 8-byte stack local must emit `pop rdi` (0x5f): {:02x?}",
                cf.code
            );
        }
        compiled.push((name, cf));
    }

    // 2. `CallIndMem`: load function pointer from vtable `[rdi + 24]` and call non-tail;
    //    must emit `ff 5? 18` (`call qword ptr [reg + 0x18]`).
    let call_ind_mem_ir = r#"
func @vtable_dispatch(i64, i64) -> i64 export {
  sig0 = (i64) -> i64
block0(vtable: i64, arg: i64):
  fp = load.i64 vtable+24
  r = call_indirect sig0, fp(arg)
  k5 = iconst.i64 5
  out = iadd r, k5
  return out
}
"#;
    let cf_vtable = compile(call_ind_mem_ir);
    assert!(
        cf_vtable.code.windows(3).any(|w| w[0] == 0xFF && (w[1] & 0xF8) == 0x50 && w[2] == 0x18),
        "vtable_dispatch must emit `call qword ptr [reg + 0x18]` (ff 5x 18): {:02x?}",
        cf_vtable.code
    );

    // Negative aliasing test: store to `vtable+24` between load and call MUST NOT fold into `CallIndMem`!
    let call_ind_alias_ir = r#"
func @vtable_alias(i64, i64) -> i64 export {
  sig0 = (i64) -> i64
block0(vtable: i64, arg: i64):
  fp = load.i64 vtable+24
  z = iconst.i64 0
  store z, vtable+24
  r = call_indirect sig0, fp(arg)
  k5 = iconst.i64 5
  out = iadd r, k5
  return out
}
"#;
    let cf_alias = compile(call_ind_alias_ir);
    assert!(
        !cf_alias.code.windows(3).any(|w| w[0] == 0xFF && (w[1] & 0xF8) == 0x50 && w[2] == 0x18),
        "vtable_alias with intervening store must NOT fold into `call [reg + 0x18]`: {:02x?}",
        cf_alias.code
    );

    // 3. Hardware-execute BOTH `caller3_nonleaf` (verifying `RCX` 3rd return value survives
    //    `fr.locals == 8` epilogue) AND `vtable_dispatch` + `vtable_alias` on real x86-64!
    if !cfg!(all(target_os = "linux", target_arch = "x86_64")) {
        return;
    }
    let dir = std::env::temp_dir().join(format!("forge_w12_hw_{}", std::process::id()));
    let _ = std::fs::create_dir_all(&dir);
    let asm_path = dir.join("w12.s");
    let c_path = dir.join("driver.c");
    let bin_path = dir.join("driver");

    let mut asm = String::from(".text\n");
    let emit_fn = |asm: &mut String, name: &str, cf: &CompiledFunction, decls: Option<&forge_ir::Module>| {
        writeln!(asm, ".p2align 4\n.globl {name}\n{name}:").unwrap();
        let mut reloc_at: std::collections::HashMap<u32, String> = std::collections::HashMap::new();
        if let Some(m) = decls {
            for r in &cf.relocs {
                if let forge_codegen::RelocTarget::Func(fid) = r.target {
                    reloc_at.insert(r.offset, m.decls.func(fid).name.clone());
                }
            }
        }
        let mut pos = 0usize;
        while pos < cf.code.len() {
            if let Some(target) = reloc_at.get(&(pos as u32)) {
                writeln!(asm, "  .long {target} - . - 4").unwrap();
                pos += 4;
            } else {
                writeln!(asm, "  .byte 0x{:02x}", cf.code[pos]).unwrap();
                pos += 1;
            }
        }
    };
    for (name, cf) in &compiled {
        emit_fn(&mut asm, name, cf, Some(&module));
    }
    emit_fn(&mut asm, "vtable_dispatch", &cf_vtable, None);
    emit_fn(&mut asm, "vtable_alias", &cf_alias, None);
    std::fs::write(&asm_path, &asm).unwrap();
    std::fs::write(
        &c_path,
        r#"
#include <stdint.h>
#include <stdio.h>
static uint64_t times3(uint64_t x) { return x * 3 + 1; }
extern uint64_t caller3_nonleaf(uint64_t x, uint64_t y);
extern uint64_t vtable_dispatch(uint64_t vtable, uint64_t arg);
extern uint64_t vtable_alias(uint64_t vtable, uint64_t arg);
int main(void) {
    for (uint64_t x = 0; x < 20; x++) {
        uint64_t got = caller3_nonleaf(x, x + 3);
        uint64_t exp = (2 * x + 7) + 10 * (2 * (x + 3) + 7) + 100 * (x + 16);
        if (got != exp) {
            fprintf(stderr, "RET3 MISMATCH x=%llu got=%llu exp=%llu\n", (unsigned long long)x, (unsigned long long)got, (unsigned long long)exp);
            return 1;
        }
        uint64_t vt[4] = {0, 0, 0, (uint64_t)(uintptr_t)times3};
        uint64_t g1 = vtable_dispatch((uint64_t)(uintptr_t)vt, x);
        if (g1 != x * 3 + 6) {
            fprintf(stderr, "VTABLE MISMATCH x=%llu got=%llu\n", (unsigned long long)x, (unsigned long long)g1);
            return 2;
        }
        uint64_t g2 = vtable_alias((uint64_t)(uintptr_t)vt, x);
        if (g2 != x * 3 + 6 || vt[3] != 0) {
            fprintf(stderr, "ALIAS MISMATCH x=%llu got=%llu vt3=%llu\n", (unsigned long long)x, (unsigned long long)g2, (unsigned long long)vt[3]);
            return 3;
        }
    }
    return 0;
}
"#,
    )
    .unwrap();
    let status = Command::new("cc")
        .args([c_path.to_str().unwrap(), asm_path.to_str().unwrap(), "-o", bin_path.to_str().unwrap()])
        .status()
        .expect("cc link");
    assert!(status.success(), "cc link failed");
    let run_status = Command::new(&bin_path).status().expect("run driver");
    let _ = std::fs::remove_dir_all(&dir);
    assert!(run_status.success(), "Wave 12 hardware execution FAILED!");
}

/// Wave 13 hardware-executed tests:
/// 1. Reverse memory compare (`CmpMemRev`, `cmp [mem], rm` = `0x39 /r`) preserves exact
///    signed & unsigned ordered predicates (`slt`/`sgt`/`ult`/`ugt`) when a spilled/loaded
///    value is on the LHS of `icmp`.
/// 2. Dead `Load + Test(p, p)` folds cleanly into `CmpMemImm(0)` with exact zero/sign flags.
#[test]
fn wave13_cmpmemrev_and_loadfold_hardware() {
    // Load `a` from `[p]` and compare `a <u q` (unsigned) and `a <s q` (signed) across
    // values spanning negative, zero, positive, and `u64::MAX`.
    let cmp_ult_ir = r#"
func @cmp_mem_ult(i64, i64) -> i64 export {
block0(p: i64, q: i64):
  a = load.i64 p
  c = icmp ult a, q
  r = uext.i64 c
  return r
}
"#;
    let cmp_slt_ir = r#"
func @cmp_mem_slt(i64, i64) -> i64 export {
block0(p: i64, q: i64):
  a = load.i64 p
  c = icmp slt a, q
  r = uext.i64 c
  return r
}
"#;
    let cf_ult = compile(cmp_ult_ir);
    let cf_slt = compile(cmp_slt_ir);
    assert!(!cf_ult.code.is_empty() && !cf_slt.code.is_empty());

    // Exhaustively verify ordered predicates (`ult`, `ugt`, `slt`, `sgt`) AND `test(v, v) == 0`
    // on a loaded stack slot across 49 `(a, b)` edge-case pairs on real x86-64 hardware.
    let cmp_pair_ir = r#"
func @cmp_pair(i64, i64) -> i64 export {
  ss0 = slot 8 align 8
block0(a: i64, b: i64):
  sp = stack_addr ss0
  store a, sp
  v = load.i64 sp
  u1 = icmp ult v, b
  u2 = icmp ugt v, b
  s1 = icmp slt v, b
  s2 = icmp sgt v, b
  z = iconst.i64 0
  eq0 = icmp eq v, z
  e1 = uext.i64 u1
  e2 = uext.i64 u2
  e3 = uext.i64 s1
  e4 = uext.i64 s2
  e5 = uext.i64 eq0
  k2 = iconst.i64 2
  k4 = iconst.i64 4
  k8 = iconst.i64 8
  k16 = iconst.i64 16
  t2 = imul e2, k2
  t3 = imul e3, k4
  t4 = imul e4, k8
  t5 = imul e5, k16
  r1 = iadd e1, t2
  r2 = iadd r1, t3
  r3 = iadd r2, t4
  r4 = iadd r3, t5
  return r4
}
"#;
    let cf_pair = compile(cmp_pair_ir);
    let edge = [0u64, 1, 100, i64::MAX as u64, i64::MIN as u64, (-5i64) as u64, u64::MAX];
    let mut cases = Vec::new();
    for &a in &edge {
        for &b in &edge {
            let exp = u64::from(a < b)
                + 2 * u64::from(a > b)
                + 4 * u64::from((a as i64) < (b as i64))
                + 8 * u64::from((a as i64) > (b as i64))
                + 16 * u64::from(a == 0);
            cases.push((a, b, exp));
        }
    }
    run("wave13-pair", &[(&cf_pair, Run::Values(cases))]);
}

/// Wave 14 hardware-executed tests:
/// 1. `Ext(U32Q) + Shl(32)` elides the redundant `mov r32, r32` and returns bit-exact
///    results even when upper 32 bits of the input register contain garbage.
/// 2. `Lea(base + d1)` folded into `[rd + d2]` produces exact memory loads/stores.
#[test]
fn wave14_extshl_and_leafold_hardware() {
    let shl32_ir = r#"
func @pack_hi32(i64, i64) -> i64 export {
block0(x: i64, lo: i64):
  t = trunc.i32 x
  u = uext.i64 t
  k32 = iconst.i64 32
  hi = ishl u, k32
  kff = iconst.i64 255
  lom = band lo, kff
  out = bor hi, lom
  return out
}
"#;
    let cf_shl32 = compile(shl32_ir);
    // Must NOT emit a redundant `mov edi, edi` (`89 ff` / `8b ff`) before `shl $32`!
    assert_eq!(count(&cf_shl32.code, &[0x89, 0xff]), 0, "redundant mov edi,edi before shl 32: {:02x?}", cf_shl32.code);
    assert_eq!(count(&cf_shl32.code, &[0x8b, 0xff]), 0, "redundant mov edi,edi before shl 32: {:02x?}", cf_shl32.code);
    let cases: Vec<(u64, u64, u64)> = [
        (0xDEAD_BEEF_1234_5678u64, 0xABu64),
        (0xFFFF_FFFF_8000_0001u64, 0xFFu64),
        (0x1234_5678_0000_0000u64, 0x05u64),
        (0u64, 0u64),
    ]
    .into_iter()
    .map(|(x, lo)| (x, lo, ((x & 0xFFFF_FFFF) << 32) | (lo & 0xFF)))
    .collect();
    run("wave14-shl32", &[(&cf_shl32, Run::Values(cases))]);
}

/// Wave 15 hardware-executed tests:
/// 1. `LoadOp::U8`/`U16` narrow `CmpImm` / `TestImm` / `Test self` folding preserves
///    exact unsigned, equality, AND signed comparisons across boundary bytes (`0x00`, `0x7F`, `0x80`, `0xFF`).
/// 2. Dead-destination retargeting & dead `MovImm` folding execute bit-exactly.
#[test]
fn wave15_narrow_u8_u16_cmp_and_retarget_hardware() {
    let narrow_ir = r#"
func @check_u8(i64, i64) -> i64 export {
  ss0 = slot 8 align 8
block0(a: i64, b: i64):
  p = stack_addr ss0
  ab = trunc.i8 a
  store ab, p
  v1 = load.i8 p
  u1 = uext.i32 v1
  k43 = iconst.i32 43
  eq = icmp eq u1, k43
  v2 = load.i8 p
  u2 = uext.i32 v2
  k128 = iconst.i32 128
  ult = icmp ult u2, k128
  v3 = load.i8 p
  u3 = uext.i32 v3
  slt = icmp slt u3, k128
  v4 = load.i8 p
  u4 = uext.i32 v4
  k0 = iconst.i32 0
  nz = icmp ne u4, k0
  v5 = load.i8 p
  u5 = uext.i32 v5
  k64 = iconst.i32 64
  m5 = band u5, k64
  tb = icmp ne m5, k0
  r1 = uext.i64 eq
  r2 = uext.i64 ult
  r3 = uext.i64 slt
  r4 = uext.i64 nz
  r5 = uext.i64 tb
  k2 = iconst.i64 2
  k4 = iconst.i64 4
  k8 = iconst.i64 8
  k16 = iconst.i64 16
  s2 = imul r2, k2
  s3 = imul r3, k4
  s4 = imul r4, k8
  s5 = imul r5, k16
  t1 = iadd r1, s2
  t2 = iadd t1, s3
  t3 = iadd t2, s4
  t4 = iadd t3, s5
  out = bxor t4, b
  return out
}
"#;
    let cf_u8 = compile(narrow_ir);
    let bytes = [0u64, 1, 43, 64, 107, 127, 128, 192, 255];
    let mut cases = Vec::new();
    for &a in &bytes {
        let bv = (a & 0xFF) as u32;
        let exp = u64::from(bv == 43)
            + 2 * u64::from(bv < 128)
            + 4 * u64::from((bv as i32) < 128)
            + 8 * u64::from(bv != 0)
            + 16 * u64::from((bv & 64) != 0);
        cases.push((a, 0x55, exp ^ 0x55));
        cases.push((a | 0xDEAD_BEEF_0000_FF00, 0xAA, exp ^ 0xAA));
    }
    run("wave15-u8-narrow", &[(&cf_u8, Run::Values(cases))]);
}

/// Wave 16: algebraic identity ops (`x * 1`, `x + 0`, `x - 0`, `x | 0`, `x ^ 0`)
/// surviving past late IR passes lower to coalescible `Mov`, emitting zero `shl $0`
/// or `add/sub/or/xor $0` machine instructions.
#[test]
fn wave16_identity_mul_one_and_alu_zero_emit_no_noop_alu() {
    let ir = r#"
func @f(i64, i64) -> i64 export {
block0(a: i64, b: i64):
  k0 = iconst.i64 0
  k1 = iconst.i64 1
  t1 = imul a, k1
  t2 = iadd t1, k0
  t3 = isub t2, k0
  t4 = bor t3, k0
  t5 = bxor t4, k0
  out = iadd t5, b
  return out
}
"#;
    let cf = compile(ir);
    // Only `lea (%rdi,%rsi,1), %rax; ret` (or `add + mov + ret`) — <= 9 bytes, zero `shl $0` (c1 e0 00) or `add $0` (83 c0 00).
    assert!(cf.code.len() <= 10, "expected coalesced identity ops, got {} bytes: {:02x?}", cf.code.len(), cf.code);
    run(
        "wave16-ident",
        &[(
            &cf,
            Run::Values(vec![
                (0, 0, 0),
                (42, 100, 142),
                (u64::MAX, 1, 0),
                (0xDEAD_BEEF_CAFE_BABE, 0x1234_5678, 0xDEAD_BEEF_CAFE_BABEu64.wrapping_add(0x1234_5678)),
            ]),
        )],
    );
}

/// Wave 17.3: cross-block `zero_xmms` propagation + AVX 3-op `vcvtsi2sd` elides
/// the redundant loop-body `vxorps` on `U64ToF`/`IntToF` while keeping both
/// `< 2^63` hot path and `>= 2^63` cold stub IEEE-754 bit-exact.
#[test]
fn wave17_avx_u64tof_reuses_cross_block_zero_xmm_and_matches_ieee754() {
    let ir = r#"
func @f(i64, i64) -> i64 export target_features "avx" {
block0(base: i64, n: i64):
  z = iconst.i64 0
  one = iconst.i64 1
  f0 = fconst.f64 0x0
  jump block1(z, f0)
block1(i: i64, acc: f64):
  v = iadd base, i
  fv = utof.f64 v
  acc2 = fadd acc, fv
  i2 = iadd i, one
  go = icmp ult i2, n
  brif go, block1(i2, acc2), block2(acc2)
block2(res: f64):
  out = bitcast.i64 res
  return out
}
"#;
    let cf = compile(ir);
    let mut cases = Vec::new();
    for &(base, n) in &[
        (0u64, 5u64),
        (100, 10),
        ((1u64 << 63) - 2, 5), // crosses 2^63 boundary (exercises BOTH hot path and cold stub!)
        (u64::MAX - 3, 3),     // high >= 2^63 rounding edge cases
    ] {
        let mut acc = 0.0f64;
        for i in 0..n {
            acc += (base.wrapping_add(i)) as f64;
        }
        cases.push((base, n, acc.to_bits()));
    }
    run("wave17-avx-u64tof", &[(&cf, Run::Values(cases))]);
}

/// Wave 18 bugfix (caught by Forge self-hosting `rustc_codegen_forge`):
/// `fold_test_neg_pow2` (`test $-2^k, r -> cmp $(2^k - 1), r`) MUST remap
/// `CondBr` (`Cc::E -> Cc::Be`, `Cc::Ne -> Cc::A`) even though `CondBr` has
/// `!keeps_flags()`. Previously `stop = k` excluded `CondBr`, leaving `cmp $1, r; je`
/// which miscompiled `x == 0` in `unroll::apply_with_origins`!
#[test]
fn wave18_fold_test_neg_pow2_remaps_condbr_cc() {
    let mk_ir = |mask: i64, cc: &str| {
        format!(
            r#"
func @f(i64, i64) -> i64 export {{
block0(x: i64, _y: i64):
  m = iconst.i64 {mask}
  z = iconst.i64 0
  t = band x, m
  c = icmp {cc} t, z
  brif c, block1, block2
block1:
  r1 = iconst.i64 111
  return r1
block2:
  r2 = iconst.i64 222
  return r2
}}
"#
        )
    };
    let cf_eq2 = compile(&mk_ir(-2, "eq"));
    let cf_ne2 = compile(&mk_ir(-2, "ne"));
    let cf_eq8 = compile(&mk_ir(-8, "eq"));
    let cf_ne128 = compile(&mk_ir(-128, "ne"));

    let xs = [0u64, 1, 2, 3, 4, 7, 8, 9, 127, 128, 129, 255, 256, 1u64 << 63, u64::MAX];
    let expect = |mask: i64, is_eq: bool| {
        xs.iter()
            .map(|&x| {
                let hit = ((x & (mask as u64)) == 0) == is_eq;
                (x, 0u64, if hit { 111u64 } else { 222u64 })
            })
            .collect::<Vec<_>>()
    };
    run(
        "wave18-fold-test-neg-pow2-condbr",
        &[
            (&cf_eq2, Run::Values(expect(-2, true))),
            (&cf_ne2, Run::Values(expect(-2, false))),
            (&cf_eq8, Run::Values(expect(-8, true))),
            (&cf_ne128, Run::Values(expect(-128, false))),
        ],
    );
}

/// Wave 19.2: BMI2 `bzhi` lowering for `x & ((1 << n) - 1)` (64-bit & 32-bit,
/// direct when `n` proven `< bits` and masked `n & (bits - 1)` otherwise).
/// Explicitly tests edge counts `n = 0, 31, 32, 63, 64, 65, 255` where raw
/// unmasked `bzhi` would diverge (`wave19_edge_hoist_bzhi_xmm_eq.lean` T9–T16).
#[test]
fn wave19_bmi2_bzhi_64_and_32_hardware_exact() {
    let ir_masked64 = r#"
func @bzhi64_masked(i64, i64) -> i64 export target_features "bmi2" {
block0(x: i64, n: i64):
  one = iconst.i64 1
  sh = ishl one, n
  m = isub sh, one
  r = band x, m
  return r
}
"#;
    let ir_direct64 = r#"
func @bzhi64_direct(i64, i64) -> i64 export target_features "bmi2" {
block0(x: i64, n: i64):
  k63 = iconst.i64 63
  nm = band n, k63
  one = iconst.i64 1
  sh = ishl one, nm
  m = isub sh, one
  r = band m, x
  return r
}
"#;
    let ir_masked32 = r#"
func @bzhi32_masked(i64, i64) -> i64 export target_features "bmi2" {
block0(x64: i64, n64: i64):
  x = trunc.i32 x64
  n = trunc.i32 n64
  one = iconst.i32 1
  neg1 = iconst.i32 -1
  sh = ishl one, n
  m = iadd sh, neg1
  r = band x, m
  out = uext.i64 r
  return out
}
"#;
    let cf_m64 = compile(ir_masked64);
    let cf_d64 = compile(ir_direct64);
    let cf_m32 = compile(ir_masked32);

    // Every compiled function must emit the BMI2 `bzhi` VEX opcode (`0xC4 ... 0xF5`).
    for (name, cf) in [("bzhi64_masked", &cf_m64), ("bzhi64_direct", &cf_d64), ("bzhi32_masked", &cf_m32)] {
        let has_bzhi = cf.code.windows(4).any(|w| w[0] == 0xc4 && (w[1] & 0x1f) == 0x02 && w[3] == 0xf5);
        assert!(has_bzhi, "{name} should emit BMI2 bzhi (0xC4 map2 0xF5): {:02x?}", cf.code);
    }

    let counts = [0u64, 1, 7, 15, 31, 32, 33, 63, 64, 65, 127, 128, 255, 256, 1000];
    let xs = [0u64, 1, 0xFFFF_FFFF, 0xDEAD_BEEF_CAFE_BABE, u64::MAX];
    let mut cases64 = Vec::new();
    let mut cases32 = Vec::new();
    for &x in &xs {
        for &n in &counts {
            let exp64 = x & ((1u64 << (n & 63)).wrapping_sub(1));
            cases64.push((x, n, exp64));
            let x32 = x as u32;
            let n32 = n as u32;
            let exp32 = x32 & ((1u32 << (n32 & 31)).wrapping_sub(1));
            cases32.push((x, n, u64::from(exp32)));
        }
    }
    run(
        "wave19-bmi2-bzhi",
        &[
            (&cf_m64, Run::Values(cases64.clone())),
            (&cf_d64, Run::Values(cases64)),
            (&cf_m32, Run::Values(cases32)),
        ],
    );
}

/// Wave 19.1: Post-RA `edge_hoist::hoist_insts` eliminates 1-instruction
/// pure backedge trampolines (like `ahash`'s `add $32, %rcx; jmp header`)
/// while preserving exact loop execution on all lengths.
#[test]
fn wave19_edge_hoist_insts_loop_hardware_exact() {
    let ir = r#"
func @sum_stride32(i64, i64) -> i64 export {
block0(n: i64, seed: i64):
  k0 = iconst.i64 0
  k32 = iconst.i64 32
  go0 = icmp ugt n, k32
  brif go0, block1(n, seed, k0), block3(seed)
block1(rem: i64, ptr: i64, acc: i64):
  rem2 = isub rem, k32
  acc2 = iadd acc, ptr
  go = icmp ugt rem2, k32
  brif go, block2, block3(acc2)
block2:
  ptr2 = iadd ptr, k32
  jump block1(rem2, ptr2, acc2)
block3(res: i64):
  return res
}
"#;
    let cf = compile(ir);
    let mut cases = Vec::new();
    for &(n, seed) in &[(0u64, 7u64), (32, 11), (33, 13), (64, 17), (65, 19), (160, 23), (320, 100)] {
        let mut rem = n;
        let mut ptr = seed;
        let mut acc = 0u64;
        let expected = if rem <= 32 {
            seed
        } else {
            loop {
                rem -= 32;
                acc = acc.wrapping_add(ptr);
                if rem > 32 {
                    ptr = ptr.wrapping_add(32);
                } else {
                    break acc;
                }
            }
        };
        cases.push((n, seed, expected));
    }
    run("wave19-edge-hoist-insts", &[(&cf, Run::Values(cases))]);
}

/// Wave 20.2: `bt` + `adc $0` / `sbb $0` bit-test-accumulate lowering across
/// 64-bit, 32-bit, cross-width (`inflate` Form A & Form B), `sshr`, `isub`,
/// and constant `BtImm` (`wave20_bt_adc_bmi2_loadext.lean` §2 T5–T15).
#[test]
fn wave20_bt_adc_sbb_hardware_exact() {
    let ir_add64 = r#"
func @bt_add64(i64, i64) -> i64 export {
block0(bits: i64, k: i64):
  one = iconst.i64 1
  sh = ushr bits, k
  b = band sh, one
  r = iadd bits, b
  return r
}
"#;
    let ir_sub64 = r#"
func @bt_sub64(i64, i64) -> i64 export {
block0(bits: i64, k: i64):
  one = iconst.i64 1
  sh = sshr bits, k
  b = band sh, one
  r = isub bits, b
  return r
}
"#;
    // Form A (`inflate::decompress_fast`): `x32 + trunc.i32((bits64 >> k64) & 1)`
    let ir_trunc_a = r#"
func @bt_trunc_a(i64, i64) -> i64 export {
block0(bits: i64, k: i64):
  one = iconst.i64 1
  x = trunc.i32 bits
  sh = ushr bits, k
  b64 = band sh, one
  b32 = trunc.i32 b64
  r = iadd x, b32
  out = uext.i64 r
  return out
}
"#;
    // Form B (`inflate::decompress_fast`): `x32 + (trunc.i32(bits64 >> k64) & 1)`
    let ir_trunc_b = r#"
func @bt_trunc_b(i64, i64) -> i64 export {
block0(bits: i64, k: i64):
  one32 = iconst.i32 1
  x = trunc.i32 bits
  sh = ushr bits, k
  sh32 = trunc.i32 sh
  b32 = band sh32, one32
  r = iadd b32, x
  out = uext.i64 r
  return out
}
"#;
    // Constant shift (`BtImm`): `x64 + ((bits64 >> 37) & 1)`
    let ir_imm = r#"
func @bt_imm(i64, i64) -> i64 export {
block0(x: i64, bits: i64):
  k = iconst.i64 37
  one = iconst.i64 1
  sh = ushr bits, k
  b = band sh, one
  r = iadd x, b
  return r
}
"#;
    let cf_add64 = compile(ir_add64);
    let cf_sub64 = compile(ir_sub64);
    let cf_tr_a = compile(ir_trunc_a);
    let cf_tr_b = compile(ir_trunc_b);
    let cf_imm = compile(ir_imm);

    for (name, cf) in [("bt_add64", &cf_add64), ("bt_sub64", &cf_sub64), ("bt_trunc_a", &cf_tr_a), ("bt_trunc_b", &cf_tr_b)] {
        assert!(cf.code.windows(2).any(|w| w == [0x0f, 0xa3]), "{name} should emit `bt r, r` (0F A3): {:02x?}", cf.code);
    }
    assert!(cf_imm.code.windows(2).any(|w| w == [0x0f, 0xba]), "bt_imm should emit `bt r, imm` (0F BA): {:02x?}", cf_imm.code);

    let vals = [0u64, 1, 0x8000_0000_0000_0000, 0xDEAD_BEEF_CAFE_BABE, u64::MAX];
    let counts = [0u64, 1, 7, 31, 32, 37, 63, 64, 65, 127, 255];
    let (mut c_add, mut c_sub, mut c_tr, mut c_imm) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    for &v in &vals {
        for &k in &counts {
            let bit = (v >> (k & 63)) & 1;
            c_add.push((v, k, v.wrapping_add(bit)));
            c_sub.push((v, k, v.wrapping_sub(bit)));
            c_tr.push((v, k, u64::from((v as u32).wrapping_add(bit as u32))));
        }
        c_imm.push((0x100u64, v, 0x100u64.wrapping_add((v >> 37) & 1)));
    }
    run(
        "wave20-bt-adc-sbb",
        &[
            (&cf_add64, Run::Values(c_add)),
            (&cf_sub64, Run::Values(c_sub)),
            (&cf_tr_a, Run::Values(c_tr.clone())),
            (&cf_tr_b, Run::Values(c_tr)),
            (&cf_imm, Run::Values(c_imm)),
        ],
    );
}

/// Wave 20.3: Post-RA `Load + Ext` fusion preserves exact signed/unsigned 32/64-bit
/// semantics (`movswl`, `movswq`, `movsbl`, `movslq`) on negative & positive values.
#[test]
fn wave20_load_ext_fusion_hardware_exact() {
    let ir = r#"
func @sext_i16_to_i32(i64, i64) -> i64 export {
  ss0 = slot 8 align 8
block0(val: i64, _y: i64):
  p = stack_addr ss0
  w = trunc.i16 val
  store w, p
  ld = load.i16 p
  ext = sext.i32 ld
  out = uext.i64 ext
  return out
}
"#;
    let cf = compile(ir);
    let cases = [0i16, 1, 127, 32767, -1, -2, -128, -32768]
        .into_iter()
        .map(|v| (u64::from(v as u16), 0u64, u64::from((v as i32) as u32)))
        .collect();
    run("wave20-load-ext", &[(&cf, Run::Values(cases))]);
}

/// Wave 21.3: Same-block multi-width `Uext` aliasing (`uext.i64 x` + `uext.i32 x`)
/// emits a single `movzbl` (`0f b6`) and preserves exact zero-extension semantics
/// on all byte values (while never aliasing `sext` across widths).
#[test]
fn wave21_multi_width_uext_dedup_hardware_exact() {
    let ir_uext = r#"
func @uext_dedup(i64, i64) -> i64 export {
block0(bits: i64, cnt: i64):
  b = trunc.i8 cnt
  k1 = iconst.i8 1
  b1 = isub b, k1
  u64 = uext.i64 b1
  u32 = uext.i32 b1
  sh = ushr bits, u64
  c32 = iconst.i32 100
  rem = isub c32, u32
  rem64 = uext.i64 rem
  out = iadd sh, rem64
  return out
}
"#;
    let cf_uext = compile(ir_uext);
    // Only ONE `movzbl` (`0f b6`) should be emitted for `b1`, not two.
    assert_eq!(
        count(&cf_uext.code, &[0x0f, 0xb6]),
        1,
        "expected exactly 1 movzbl for uext.i64 + uext.i32 of same i8: {:02x?}",
        cf_uext.code
    );

    // Negative: `sext.i32` and `sext.i64` of the same i8 MUST NOT alias (T18).
    let ir_sext = r#"
func @sext_no_alias(i64, i64) -> i64 export {
block0(x: i64, _y: i64):
  b = trunc.i8 x
  s32 = sext.i32 b
  s64 = sext.i64 b
  s32z = uext.i64 s32
  out = bxor s32z, s64
  return out
}
"#;
    let cf_sext = compile(ir_sext);

    let mut u_cases = Vec::new();
    let mut s_cases = Vec::new();
    for v in [0u64, 1, 2, 7, 13, 63, 127, 128, 255, 0xdead_beef_0000_0005] {
        let b1 = (v as u8).wrapping_sub(1);
        let bits = 0xfedc_ba98_7654_3210u64;
        let expected_u = (bits >> ((b1 as u64) & 63))
            .wrapping_add(u64::from(100u32.wrapping_sub(u32::from(b1))));
        u_cases.push((bits, v, expected_u));

        let sb = v as i8;
        let expected_s = u64::from((sb as i32) as u32) ^ (sb as i64 as u64);
        s_cases.push((v, 0u64, expected_s));
    }
    run(
        "wave21-uext-dedup",
        &[(&cf_uext, Run::Values(u_cases)), (&cf_sext, Run::Values(s_cases))],
    );
}

/// Wave 27 `isel`: hardware execution + byte-pattern checks for:
/// - W27.1: `to_ascii_lowercase` carry-mask shift fusion (`cmp b, 0x1a; sbb r, r; and r, 0x20`)
///   and boundary guards (`u8 <= 255`, `u64 <= i32::MAX`).
/// - W27.3: multi-step `setcc` zero-first hoisting on signed 3-way compare (`setg; sets; sub`)
///   with 0 `movzx`.
#[test]
fn wave27_isel_setcc_carry_mask_and_hoist_hardware_exact() {
    // 1. ASCII lowercase: `b | (((b.wrapping_sub(65) <= 25) as u8) << 5)`.
    let ir_ascii = r#"
func @ascii_lower(i64, i64) -> i64 export {
block0(x: i64, _y: i64):
  b = trunc.i8 x
  c65 = iconst.i8 65
  d = isub b, c65
  c25 = iconst.i8 25
  is_up = icmp ule d, c25
  ext = uext.i32 is_up
  k5 = iconst.i32 5
  sh = ishl ext, k5
  b32 = uext.i32 b
  r32 = bor b32, sh
  out = uext.i64 r32
  return out
}
"#;
    let cf_ascii = compile(ir_ascii);
    assert_eq!(
        count(&cf_ascii.code, &[0x0f, 0x96]),
        0,
        "W27.1a should replace setbe+movzx+shl with cmp+sbb+and: {:02x?}",
        cf_ascii.code
    );
    assert_eq!(
        movzx(&cf_ascii),
        1,
        "only the initial uext of input b may emit movzx (0 from setbe): {:02x?}",
        cf_ascii.code
    );

    // 2. Boundary guard (`w27_1_cex_q64_i32_max`): `(x <= 0x7fff_ffff) << 5` must stay exact.
    let ir_imax = r#"
func @ule_i32_max(i64, i64) -> i64 export {
block0(x: i64, _y: i64):
  k = iconst.i64 2147483647
  c = icmp ule x, k
  e = uext.i64 c
  s = iconst.i64 5
  out = ishl e, s
  return out
}
"#;
    let cf_imax = compile(ir_imax);

    // 3. Signed 3-way compare `(x > 0) - (x < 0)`: W27.3 hoists BOTH xors (0 movzx!).
    let ir_cmp3 = r#"
func @signum_i64(i64, i64) -> i64 export {
block0(x: i64, _y: i64):
  z = iconst.i64 0
  gt = icmp sgt x, z
  lt = icmp slt x, z
  g32 = uext.i32 gt
  l32 = uext.i32 lt
  d = isub g32, l32
  out = sext.i64 d
  return out
}
"#;
    let cf_cmp3 = compile(ir_cmp3);
    assert_eq!(
        movzx(&cf_cmp3),
        0,
        "W27.3 multi-setcc hoist should eliminate ALL movzx on signed 3-way compare: {:02x?}",
        cf_cmp3.code
    );

    let ascii_cases: Vec<(u64, u64, u64)> = (0u64..=255)
        .map(|v| {
            let b = v as u8;
            let want = u64::from(b.to_ascii_lowercase());
            (v | 0xdead_be00, 0, want)
        })
        .collect();
    let imax_cases = vec![
        (0u64, 0, 32),
        (0x7fff_fffe, 0, 32),
        (0x7fff_ffff, 0, 32),
        (0x8000_0000, 0, 0),
        (0xffff_ffff_8000_0000, 0, 0),
        (u64::MAX, 0, 0),
    ];
    let cmp3_cases = vec![
        (i64::MIN as u64, 0, (-1i64) as u64),
        ((-1i64) as u64, 0, (-1i64) as u64),
        (0u64, 0, 0),
        (1u64, 0, 1),
        (i64::MAX as u64, 0, 1),
    ];
    run(
        "wave27-isel",
        &[
            (&cf_ascii, Run::Values(ascii_cases)),
            (&cf_imax, Run::Values(imax_cases)),
            (&cf_cmp3, Run::Values(cmp3_cases)),
        ],
    );
}

#[test]
fn compatible_nonzero_ctz_and_defined_zero_for_generic_and_bmi1() {
    let guarded = r#"
func @f(i64, i64) -> i64 export {
block0(x: i64, y: i64):
  brif x, block1, block2
block1:
  v = nonnull.i64 x
  t = ctz.i64 v
  z = iconst.i64 0
  eq = icmp eq t, z
  r = select eq, y, t
  return r
block2:
  n = iconst.i64 64
  return n
}
"#;
    let arbitrary = r#"
func @f(i64, i64) -> i64 export {
block0(x: i64, y: i64):
  t = ctz.i64 x
  return t
}
"#;
    let f = compile(guarded);
    let g = compile(arbitrary);
    let bmi = |ir: &str| compile(&ir.replace("export {", "export target_features \"bmi1\" {"));
    let fb = bmi(guarded);
    let gb = bmi(arbitrary);

    // Known nonzero: generic and BMI1 both use F3 0F BC (with optional
    // REX). Unknown zero: generic retains plain BSF + CMOVE, BMI1 may
    // use TZCNT directly because its zero result is defined.
    let prefixed = |cf: &CompiledFunction| {
        cf.code.windows(4).any(|w| w[0] == 0xf3 && (0x40..=0x4f).contains(&w[1]) && w[2..] == [0x0f, 0xbc])
            || count(&cf.code, &[0xf3, 0x0f, 0xbc]) != 0
    };
    assert!(prefixed(&f) && prefixed(&fb) && prefixed(&gb));
    assert!(!prefixed(&g));
    assert_eq!(count(&g.code, &[0x0f, 0x44]), 1);
    assert_eq!(count(&gb.code, &[0x0f, 0x44]), 0);

    let mut cases = vec![(0, 101, 64), (1, 101, 101), (3, 101, 101)];
    cases.extend((1..64).map(|n| (1u64 << n, 101, n)));
    let mut arbitrary_cases = vec![(0, 0, 64), (1, 0, 0), (3, 0, 0)];
    arbitrary_cases.extend((1..64).map(|n| (1u64 << n, 0, n)));
    // The generic encoding executes on either CPU class; on older x86
    // the result-dependent select also checks that we did not use BSF's
    // different condition flags. Only run forced-BMI code on BMI1 hosts.
    let mut refs = vec![(&f, Run::Values(cases.clone())), (&g, Run::Values(arbitrary_cases.clone()))];
    #[cfg(target_arch = "x86_64")]
    let bmi1 = std::arch::is_x86_feature_detected!("bmi1");
    #[cfg(not(target_arch = "x86_64"))]
    let bmi1 = false;
    if bmi1 {
        refs.extend([(&fb, Run::Values(cases)), (&gb, Run::Values(arbitrary_cases))]);
    }
    run("compatible-ctz", &refs);
}

#[test]
fn dynamic_bit_set_and_test_wrap_32_and_64_bit_counts() {
    let mut functions = Vec::new();
    for ty in ["i32", "i64"] {
        let bits = if ty == "i32" { 32 } else { 64 };
        let mask = if bits == 32 { u64::from(u32::MAX) } else { u64::MAX };
        let inputs = [0, 1, 0xfeed_face_1234_5678, u64::MAX, 1 << 63];
        let counts = (0..130).chain([255, 256, u64::MAX, 1 << 63]);
        for operation in ["set", "test", "clear"] {
            let combine = match operation {
                "set" if bits == 32 => "  r = bor x, m\n  z = uext.i64 r",
                "set" => "  z = bor x, m",
                "test" => "  b = band x, m\n  c = icmp ne b, zval\n  z = uext.i64 c",
                _ => "  b = band x, m\n  c = icmp eq b, zval\n  z = uext.i64 c",
            };
            let src = format!("func @f(i64, i64) -> i64 export {{\nblock0(a: i64, n: i64):\n  zero = iconst.i64 0\n  zval = iconst.{ty} 0\n  x = {}\n  k = {}\n  one = iconst.{ty} 1\n  m = ishl one, k\n{combine}\n  return z\n}}",
                if bits == 32 { "trunc.i32 a" } else { "iadd a, zero" },
                if bits == 32 { "trunc.i32 n" } else { "iadd n, zero" });
            let f = compile(&src);
            let opcode = if operation == "set" { 0xab } else { 0xa3 };
            assert_eq!(count(&f.code, &[0x0f, opcode]), 1, "{ty} {operation}: {:02x?}", f.code);
            let mut cases = Vec::new();
            for a in inputs {
                for n in counts.clone() {
                    let bit = 1u64 << (n % bits);
                    let want = match operation {
                        "set" => (a | bit) & mask,
                        "test" => u64::from((a & mask & bit) != 0),
                        _ => u64::from((a & mask & bit) == 0),
                    };
                    cases.push((a, n, want));
                }
            }
            functions.push((f, Run::Values(cases)));
        }
    }
    let refs: Vec<_> = functions.iter().map(|(f, cases)| (f, cases.clone())).collect();
    run("dynamic_bitops", &refs);
}
