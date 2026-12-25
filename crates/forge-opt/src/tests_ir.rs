//! Pass unit tests on hand-written IR shaped like rustc's lowering output.
//! Each test checks the optimized text (substring checks) and runs the
//! program before/after in the interpreter.

use forge_interp::{Val, check_refines, run_outcome};
use forge_ir::parse::parse_module;
use forge_ir::print::function_to_string;
use forge_ir::verify::verify_module;

use crate::*;

fn parse(src: &str) -> Module {
    let m = parse_module(src).unwrap_or_else(|e| panic!("parse: {e}\n{src}"));
    verify_module(&m).unwrap_or_else(|e| panic!("input does not verify: {e}"));
    m
}

fn text(m: &Module, name: &str) -> String {
    let id = m.decls.func_by_name(name).unwrap();
    match m.body(id) {
        Some(f) => function_to_string(f, Some(&m.decls)),
        None => String::from("<removed>"),
    }
}

/// [`text`] with the half `fastpath` moved out of the function, if any:
/// what the function does, wherever a frame is needed for it.
fn whole(m: &Module, name: &str) -> String {
    let slow = format!("{name}.slow");
    let mut t = text(m, name);
    if m.decls.func_by_name(&slow).is_some() {
        t += &text(m, &slow);
    }
    t
}

/// Optimizes a copy at `level` and checks it against the original on `runs`.
fn opt(src: &str, level: OptLevel, runs: &[(&str, Vec<Val>)]) -> Module {
    let orig = parse(src);
    let mut m = orig.clone();
    optimize_module(&mut m, level);
    verify_module(&m).unwrap_or_else(|e| panic!("{e}\n{m}"));
    for (name, args) in runs {
        let id = orig.decls.func_by_name(name).unwrap();
        let a = run_outcome(&orig, id, args, 1_000_000);
        let b = run_outcome(&m, id, args, 1_000_000);
        check_refines(&a, &b).unwrap_or_else(|e| panic!("{name}({args:?}): {e}\n{m}"));
    }
    m
}

/// Checks a transformed module against the original source on `runs`.
fn check_runs(src: &str, m: &Module, runs: &[(&str, Vec<Val>)]) {
    let orig = parse(src);
    for (name, args) in runs {
        let id = orig.decls.func_by_name(name).unwrap();
        let a = run_outcome(&orig, id, args, 1_000_000);
        let b = run_outcome(m, id, args, 1_000_000);
        check_refines(&a, &b).unwrap_or_else(|e| panic!("{name}({args:?}): {e}\n{m}"));
    }
}

/// Applies a list of passes to every function.
fn passes(src: &str, list: &[&str]) -> Module {
    passes_at(src, list, OptLevel::O2)
}

fn passes_at(src: &str, list: &[&str], level: OptLevel) -> Module {
    let mut m = parse(src);
    let decls = m.decls.clone();
    let cx = PassCtx { decls: &decls, level, attrs: None };
    for b in m.bodies.iter_mut().flatten() {
        for p in list {
            run_pass(p, b, &cx);
            forge_ir::verify::verify_function(b, Some(&decls)).unwrap_or_else(|e| panic!("{p}: {e}\n{b}"));
            // What `FORGE_VERIFY_EACH_PASS` checks as well.
            if let Some((blk, i, v)) = crate::util::find_aliased_operand(b) {
                panic!("{p}: aliased operand {v} in {i} ({blk})\n{b}");
            }
        }
    }
    m
}

fn has(t: &str, s: &str) -> bool {
    t.contains(s)
}

#[track_caller]
fn assert_has(t: &str, s: &str) {
    assert!(has(t, s), "expected `{s}` in:\n{t}");
}

#[track_caller]
fn assert_not(t: &str, s: &str) {
    assert!(!has(t, s), "unexpected `{s}` in:\n{t}");
}

fn count(t: &str, s: &str) -> usize {
    t.matches(s).count()
}

#[test]
fn struct_copy_by_memcpy_is_scalarized() {
    // fn get_y(p: &Point3) -> i64 { let q = *p; q.y }
    let src = r#"
func @get_y(i64) -> i64 export {
  ss0 = slot 24 align 8
block0(v0: i64):
  v1 = stack_addr ss0
  v2 = iconst.i64 24
  memcpy v1, v0, v2
  v3 = load.i64 v1+8
  return v3
}
"#;
    let m = opt(src, OptLevel::O2, &[]);
    let t = text(&m, "get_y");
    assert_not(&t, "memcpy");
    assert_not(&t, "stack_addr");
    assert_not(&t, "slot");
    assert_has(&t, "load.i64 notrap v0+8");
    assert_eq!(count(&t, "load"), 1, "{t}");
}

#[test]
fn two_adjacent_half_loads_joined_are_one_word_load() {
    // lo | hi << 32 of two 4-byte loads next to each other: one 8-byte load.
    let src = r#"
func @word(i64) -> i64 export {
block0(v0: i64):
  v1 = load.i32 notrap aligned v0+8
  v2 = load.i32 notrap aligned v0+12
  v3 = uext.i64 v1
  v4 = uext.i64 v2
  v5 = iconst.i64 32
  v6 = ishl v4, v5
  v7 = bor v3, v6
  return v7
}
"#;
    let m = opt(src, OptLevel::O2, &[]);
    let t = text(&m, "word");
    assert_not(&t, "ishl");
    assert_not(&t, "bor");
    assert_eq!(count(&t, "load"), 1, "{t}");
    assert_has(&t, "load.i64 notrap v0+8");
}

#[test]
fn half_loads_with_a_store_in_between_stay_apart() {
    let src = r#"
func @word(i64, i64) -> i64 export {
block0(v0: i64, v8: i64):
  v1 = load.i32 notrap aligned v0+8
  v2 = load.i32 notrap aligned v0+12
  v9 = iconst.i32 7
  store notrap v9, v8
  v3 = uext.i64 v1
  v4 = uext.i64 v2
  v5 = iconst.i64 32
  v6 = ishl v4, v5
  v7 = bor v3, v6
  return v7
}
"#;
    let m = opt(src, OptLevel::O2, &[]);
    let t = text(&m, "word");
    assert_eq!(count(&t, "load.i32"), 2, "{t}");
}

#[test]
fn word_split_in_halves_and_rejoined_is_the_word() {
    let src = r#"
func @same(i64) -> i64 export {
block0(v0: i64):
  v1 = trunc.i32 v0
  v2 = iconst.i64 32
  v3 = ushr v0, v2
  v4 = trunc.i32 v3
  v5 = uext.i64 v1
  v6 = uext.i64 v4
  v7 = ishl v6, v2
  v8 = bor v5, v7
  return v8
}
"#;
    let m = opt(src, OptLevel::O2, &[]);
    let t = text(&m, "same");
    assert_not(&t, "bor");
    assert_not(&t, "ushr");
    assert_has(&t, "return v0");
}

#[test]
fn words_shifted_by_half_and_back_are_the_words() {
    // Two words copied through a place 4 bytes off and back: each word is
    // its own halves again.
    let src = r#"
func @back(i64, i64, i64) -> i64 export {
block0(v0: i64, v1: i64, v2: i64):
  v3 = iconst.i64 32
  v4 = ushr v0, v3
  v5 = ishl v1, v3
  v6 = bor v4, v5
  v7 = ushr v1, v3
  v8 = ishl v2, v3
  v9 = bor v7, v8
  v10 = ushr v6, v3
  v11 = ishl v9, v3
  v12 = bor v10, v11
  v13 = trunc.i32 v0
  v14 = uext.i64 v13
  v15 = ishl v6, v3
  v16 = bor v14, v15
  v17 = bxor v12, v16
  return v17
}
"#;
    let m = opt(src, OptLevel::O2, &[("back", vec![Val::i64(0x1122334455667788), Val::i64(0x99aabbccddeeff00u64 as i64), Val::i64(5)])]);
    let t = text(&m, "back");
    assert_not(&t, "bor");
    assert_not(&t, "ushr");
    assert_has(&t, "bxor v0, v1");
}

#[test]
fn vector_load_of_a_two_word_copy_is_one_load() {
    // vld1q_u8(p) arriving as a copy of two words into the vector's slot:
    // one unaligned 16-byte load, no slot.
    let src = r#"
func @mask(i64) -> i32 export {
  ss0 = slot 16 align 16
block0(v0: i64):
  v1 = load.i64 notrap v0+3
  v2 = load.i64 notrap aligned v0+11
  v3 = stack_addr ss0
  store notrap stack v2, v3+8
  store notrap stack v1, v3
  v4 = load.v128 notrap stack v3
  v5 = vconst 0x0, 0x0
  v6 = vicmp.i8x16 slt v4, v5
  v7 = vbitmask.i8x16 v6
  return v7
}
"#;
    let m = opt(src, OptLevel::O2, &[]);
    let t = text(&m, "mask");
    assert_not(&t, "slot");
    assert_not(&t, "store");
    assert_eq!(count(&t, "load.v128 notrap v0+3"), 1, "{t}");
    assert_eq!(count(&t, "load"), 1, "{t}");
    // A write between the word loads and the copy: the words are what the
    // vector must hold, not the 16 bytes now at `p`.
    let src = src.replace("  v3 = stack_addr ss0\n", "  v3 = stack_addr ss0\n  store notrap v0, v0+8\n");
    let m = passes(&src, &["instcombine"]);
    let t = text(&m, "mask");
    assert_has(&t, "load.v128 notrap stack v3");
    assert_eq!(count(&t, "load.v128"), 1, "{t}");
    // Words that are not adjacent.
    let src = src.replace("  store notrap v0, v0+8\n", "").replace("v0+11", "v0+12");
    let m = passes(&src, &["instcombine"]);
    assert_has(&text(&m, "mask"), "load.v128 notrap stack v3");
}

#[test]
fn widened_readonly_loads_respect_each_words_lifetime() {
    let src = r#"
data @pair local data align 16 zero 16
func @read(i64) -> i32 local alwaysinline {
block0(v0: i64):
  v1 = load.i64 notrap readonly v0
  v2 = load.i64 notrap readonly scoped v0+8
  v3 = splat.i64x2 v1
  v4 = insertlane.i64x2 v3, v2, 1
  v5 = vbitmask.i8x16 v4
  return v5
}
func @change(i64) local noinline {
block0(v0: i64):
  v1 = iconst.i64 -1
  store v1, v0+8
  return
}
func @f() -> i32 export {
block0:
  v0 = symbol_addr @pair
  v1 = call @read(v0)
  call @change(v0)
  v2 = call @read(v0)
  v3 = isub v2, v1
  return v3
}
"#;
    // A library may have widened its loads before whole-program inlining.
    let mut m = passes(src, &["instcombine", "dce"]);
    assert_has(&text(&m, "read"), "load.v128");
    optimize_module(&mut m, OptLevel::O3);
    check_runs(src, &m, &[("f", vec![])]);
}

#[test]
fn words_read_before_a_branch_can_supply_a_later_vector() {
    let src = r#"
func @mask(i64, i8) -> i32 export {
block0(v0: i64, v1: i8):
  v2 = load.i64 notrap v0+3
  v3 = load.i64 notrap v0+11
  brif v1, block1, block2
block1:
  v4 = splat.i64x2 v2
  v5 = insertlane.i64x2 v4, v3, 1
  v6 = vbitmask.i8x16 v5
  return v6
block2:
  v7 = iconst.i32 0
  return v7
}
"#;
    let promoted = text(&passes(src, &["instcombine", "dce"]), "mask");
    assert_has(&promoted, "load.v128 notrap v0+3");
    assert_not(&promoted, "insertlane");
    for blocked in [
        src.replace("  v3 = load", "  store v0, v0+8\n  v3 = load"),
        src.replace("load.i64 notrap v0+11", "load.i64 volatile v0+11"),
        src.replace("v0+11", "v0+12"),
    ] {
        let t = text(&passes(&blocked, &["instcombine", "dce"]), "mask");
        assert_not(&t, "load.v128");
    }
}

#[test]
fn vector_copy_by_memcpy_is_one_load() {
    // _mm_movemask_epi8(_mm_loadu_si128(p)): the copy into the vector's slot
    // is one 16-byte load (not two 8-byte moves that keep the slot in
    // memory), and the sign bits of `x < 0` are those of `x`.
    let src = r#"
func @mask(i64) -> i32 export {
  ss0 = slot 16 align 16
block0(v0: i64):
  v1 = stack_addr ss0
  v2 = iconst.i64 16
  memcpy v1, v0, v2
  v3 = load.v128 v1
  v4 = vconst 0x0, 0x0
  v5 = vicmp.i8x16 slt v3, v4
  v6 = vbitmask.i8x16 v5
  return v6
}
"#;
    let m = opt(src, OptLevel::O2, &[]);
    let t = text(&m, "mask");
    assert_not(&t, "memcpy");
    assert_not(&t, "slot");
    assert_not(&t, "vicmp");
    assert_has(&t, "vbitmask.i8x16");
    assert_eq!(count(&t, "load.v128"), 1, "{t}");
    assert_eq!(count(&t, "load"), 1, "{t}");
}

#[test]
fn enum_tag_switch_folds() {
    // let x: Option<u32> = Some(v); match x { Some(y) => y + 1, None => 0 }
    let src = r#"
func @f(i32) -> i32 export {
  ss0 = slot 8 align 4
block0(v0: i32):
  v1 = stack_addr ss0
  v2 = iconst.i32 1
  store v2, v1
  store v0, v1+4
  v3 = load.i32 v1
  switch v3, block2 [0: block1, 1: block3]
block1:
  v4 = iconst.i32 0
  return v4
block2:
  trap 0
block3:
  v5 = load.i32 v1+4
  v6 = iconst.i32 1
  v7 = iadd v5, v6
  return v7
}
"#;
    let m = opt(src, OptLevel::O2, &[("f", vec![Val::i32(41)])]);
    let t = text(&m, "f");
    assert_not(&t, "switch");
    assert_not(&t, "load");
    assert_not(&t, "trap 0");
    assert_eq!(t.lines().filter(|l| l.starts_with("block")).count(), 1, "{t}");
}

#[test]
fn bounds_check_in_counted_loop_is_removed() {
    // Scalar pipeline (the vectorized loop adds guard compares).
    VECTORIZE_OVERRIDE.with(|o| o.set(Some(false)));
    // for i in 0..len { acc += a[i] }   (a: &[i64], len == a.len())
    let src = r#"
decl @panic_bounds(i64, i64) import cold noreturn
func @sum(i64, i64) -> i64 export {
block0(v0: i64, v1: i64):
  v2 = iconst.i64 0
  jump block1(v2, v2)
block1(v3: i64, v4: i64):
  v5 = icmp ult v3, v1
  brif v5, block2, block4
block2:
  v6 = icmp ult v3, v1
  brif v6, block3, block5
block3:
  v7 = iconst.i64 8
  v8 = imul v3, v7
  v9 = iadd v0, v8
  v10 = load.i64 notrap aligned v9
  v11 = iadd v4, v10
  v12 = iconst.i64 1
  v13 = iadd v3, v12
  jump block1(v13, v11)
block4:
  return v4
block5: cold
  call @panic_bounds(v3, v1)
  trap 1
}
"#;
    let m = opt(src, OptLevel::O2, &[]);
    let t = text(&m, "sum");
    assert_not(&t, "panic_bounds(");
    assert_not(&t, "trap 1");
    assert_eq!(count(&t, "icmp"), 1, "{t}");
    assert_has(&t, "ishl");
}

#[test]
fn masked_index_bounds_check_is_removed() {
    // let a: [u8; 16]; a[i & 15]
    let src = r#"
decl @panic_bounds(i64, i64) import cold noreturn
func @f(i64, i64) -> i8 export {
block0(v0: i64, v1: i64):
  v2 = iconst.i64 15
  v3 = band v1, v2
  v4 = iconst.i64 16
  v5 = icmp ult v3, v4
  brif v5, block1, block2
block1:
  v6 = iadd v0, v3
  v7 = load.i8 v6
  return v7
block2: cold
  call @panic_bounds(v3, v4)
  trap 1
}
"#;
    let m = opt(src, OptLevel::O1, &[]);
    let t = text(&m, "f");
    assert_not(&t, "panic_bounds(");
    assert_not(&t, "icmp");
}

#[test]
fn small_helpers_are_inlined_and_removed() {
    let src = r#"
func @add1(i64) -> i64 local {
block0(v0: i64):
  v1 = iconst.i64 1
  v2 = iadd v0, v1
  return v2
}
func @twice(i64) -> i64 local inlinehint {
block0(v0: i64):
  v1 = call @add1(v0)
  v2 = call @add1(v1)
  return v2
}
func @main(i64) -> i64 export {
block0(v0: i64):
  v1 = call @twice(v0)
  v2 = call @twice(v1)
  return v2
}
"#;
    let m = opt(src, OptLevel::O2, &[("main", vec![Val::i64(5)])]);
    let t = text(&m, "main");
    assert_not(&t, "call");
    assert_has(&t, "iconst.i64 4");
    assert_eq!(count(&t, "iadd"), 1, "{t}");
    assert_eq!(text(&m, "add1"), "<removed>");
    assert_eq!(text(&m, "twice"), "<removed>");
}

#[test]
fn inliner_respects_noinline_recursion_and_cold() {
    let src = r#"
func @rec(i64) -> i64 local {
block0(v0: i64):
  v1 = iconst.i64 0
  v2 = icmp eq v0, v1
  brif v2, block1, block2
block1:
  return v0
block2:
  v3 = iconst.i64 1
  v4 = isub v0, v3
  v5 = call @rec(v4)
  v6 = isub v0, v5
  return v6
}
func @never(i64) -> i64 local noinline {
block0(v0: i64):
  return v0
}
func @coldfn(i64) -> i64 local cold {
block0(v0: i64):
  return v0
}
func @main(i64) -> i64 export {
block0(v0: i64):
  v1 = call @rec(v0)
  v2 = call @never(v1)
  v3 = call @coldfn(v2)
  return v3
}
"#;
    let m = opt(src, OptLevel::O3, &[("main", vec![Val::i64(5)])]);
    let t = text(&m, "main");
    assert_has(&t, "call @never");
    assert_has(&t, "call @coldfn");
    assert_ne!(text(&m, "rec"), "<removed>");
}

#[test]
fn tiny_callees_are_inlined_where_the_first_round_left_them() {
    // `name` costs less than its call: the call in the cold block (never
    // looked at by the cost model) takes its body and the function goes.
    // `wide` is as small but has too many call sites left for its size:
    // it stays out of line there.
    let mut src = String::from(
        r#"
func @name() -> i64 local {
block0:
  v0 = iconst.i64 7
  return v0
}
func @wide(i64) -> i64 local {
block0(v0: i64):
  v1 = load.i64 notrap aligned v0
  v2 = load.i64 notrap aligned v0+8
  v3 = iadd v1, v2
  v4 = load.i64 notrap aligned v0+16
  v5 = iadd v3, v4
  v6 = load.i64 notrap aligned v0+24
  v7 = iadd v5, v6
  v8 = load.i64 notrap aligned v0+32
  v9 = iadd v7, v8
  return v9
}
func @main(i64) -> i64 export {
block0(v0: i64):
  brif v0, block1, block2
block1:
  return v0
block2: cold
  v1 = call @name()
  v2 = iadd v1, v0
  return v2
}
"#,
    );
    for k in 0..12 {
        src.push_str(&format!(
            "func @user{k}(i64, i64) -> i64 export {{\nblock0(v0: i64, v1: i64):\n  brif v1, block1, block2\nblock1:\n  return v1\nblock2: cold\n  v2 = call @wide(v0)\n  return v2\n}}\n"
        ));
    }
    let m = opt(&src, OptLevel::O2, &[("main", vec![Val::i64(0)]), ("main", vec![Val::i64(5)])]);
    let t = text(&m, "main");
    assert_not(&t, "call");
    assert_has(&t, "iconst.i64 7");
    assert_eq!(text(&m, "name"), "<removed>");
    assert_has(&whole(&m, "user3"), "call @wide");
    assert_ne!(text(&m, "wide"), "<removed>");
}

#[test]
fn single_call_site_member_of_a_recursive_cycle_is_inlined() {
    // `walk -> body -> walk`, all large: `body` is local and called from
    // one place, so it is not cut out of the cycle for its size (the
    // cycle is cut at `walk`, its caller): `walk` takes it and it
    // disappears. `shared` (two call sites) stays out of line.
    let stores = |src: &mut String| {
        for k in 0..50 {
            src.push_str(&format!("  store v1, v0+{}\n", 8 * k));
        }
    };
    let mut src = String::from("func @body(i64, i64) -> i64 local {\nblock0(v0: i64, v1: i64):\n");
    stores(&mut src);
    src.push_str("  v2 = iconst.i64 1\n  v3 = isub v1, v2\n  v4 = call @walk(v0, v3)\n  v5 = call @shared(v0, v4)\n  return v5\n}\n");
    src.push_str("func @shared(i64, i64) -> i64 local {\nblock0(v0: i64, v1: i64):\n");
    stores(&mut src);
    src.push_str("  v2 = iconst.i64 2\n  v3 = isub v1, v2\n  v4 = call @walk(v0, v3)\n  return v4\n}\n");
    src.push_str("func @walk(i64, i64) -> i64 export {\nblock0(v0: i64, v1: i64):\n  v2 = iconst.i64 3\n  v3 = icmp ult v1, v2\n  brif v3, block2, block1\nblock1:\n");
    stores(&mut src);
    src.push_str("  v4 = call @body(v0, v1)\n  v5 = call @shared(v0, v4)\n  return v5\nblock2:\n  return v1\n}\n");
    let m = opt(&src, OptLevel::O2, &[]);
    assert_eq!(text(&m, "body"), "<removed>");
    assert_ne!(text(&m, "shared"), "<removed>");
    assert_not(&text(&m, "walk"), "call @body");
}

#[test]
fn rarely_executed_call_sites_take_small_callees_only() {
    // `helper` (cost 60) is inlined at O3 where the function starts, not
    // behind three enum tests (one call of `late` in eight gets there, by
    // the estimate); `small` is inlined in both places.
    let mut src = String::from("func @helper(i64, i64) -> i64 local {\nblock0(v0: i64, v1: i64):\n");
    for k in 0..60 {
        src.push_str(&format!("  store v1, v0+{}\n", 8 * k));
    }
    src.push_str("  return v1\n}\n");
    src.push_str(
        r#"func @small(i64, i64) -> i64 local {
block0(v0: i64, v1: i64):
  store v1, v0+800
  store v1, v0+808
  store v1, v0+816
  store v1, v0+824
  store v1, v0+832
  store v1, v0+840
  store v1, v0+848
  store v1, v0+856
  return v1
}
func @early(i64, i64) -> i64 export {
block0(v0: i64, v1: i64):
  v2 = call @helper(v0, v1)
  v3 = call @small(v0, v2)
  return v3
}
func @late(i64, i64, i64, i64) -> i64 export {
block0(v0: i64, v1: i64, v2: i64, v3: i64):
  switch v1, block1 [0: block9]
block1:
  switch v2, block2 [0: block9]
block2:
  switch v3, block3 [0: block9]
block3:
  v4 = call @helper(v0, v1)
  v5 = call @small(v0, v4)
  return v5
block9:
  return v1
}
"#,
    );
    let m = opt(&src, OptLevel::O3, &[]);
    assert_not(&text(&m, "early"), "call");
    let t = whole(&m, "late");
    assert_has(&t, "call @helper");
    assert_not(&t, "call @small");
    // O2 inlines neither `helper` call: its threshold is the rare one.
    let m = opt(&src, OptLevel::O2, &[]);
    assert_has(&whole(&m, "late"), "call @helper");
}

#[test]
fn closure_env_slot_disappears_after_inlining() {
    // let k = 3; v.map(|x| x * k) -- the closure takes a pointer to its env.
    let src = r#"
func @closure(i64, i64) -> i64 local {
block0(v0: i64, v1: i64):
  v2 = load.i64 notrap aligned v0
  v3 = imul v1, v2
  return v3
}
func @apply(i64) -> i64 export {
  ss0 = slot 8 align 8
block0(v0: i64):
  v1 = stack_addr ss0
  v2 = iconst.i64 3
  store v2, v1
  v3 = call @closure(v1, v0)
  return v3
}
"#;
    let m = opt(src, OptLevel::O2, &[("apply", vec![Val::i64(7)])]);
    let t = text(&m, "apply");
    assert_not(&t, "call");
    assert_not(&t, "slot");
    assert_not(&t, "load");
    assert_has(&t, "imul");
}

#[test]
fn division_by_constants_is_strength_reduced() {
    let src = r#"
func @f(i64, i32, i8, i64) -> i64, i32, i8, i64, i64 export {
block0(v0: i64, v1: i32, v2: i8, v3: i64):
  v4 = iconst.i64 10
  v5 = udiv v0, v4
  v6 = iconst.i32 7
  v7 = sdiv v1, v6
  v8 = iconst.i8 3
  v9 = urem v2, v8
  v10 = iconst.i64 16
  v11 = sdiv v3, v10
  v12 = iconst.i64 -1000
  v13 = srem v3, v12
  return v5, v7, v9, v11, v13
}
"#;
    let mut runs = Vec::new();
    for &(a, b, c, d) in &[(0i64, 0i32, 0i8, 0i64), (12345, -7, -1, -17), (i64::MAX, i32::MIN, 127, i64::MIN), (-1, 99, -128, 99999)] {
        runs.push(("f", vec![Val::i64(a), Val::i32(b), Val::i8(c), Val::i64(d)]));
    }
    let m = opt(src, OptLevel::O2, &runs);
    let t = text(&m, "f");
    for op in ["udiv", "sdiv", "urem", "srem"] {
        assert_not(&t, &format!("= {op} "));
    }
    assert_has(&t, "umulhi");
    assert_has(&t, "smulhi");
}

#[test]
fn wide_division_by_constants_is_strength_reduced() {
    let src = r#"
func @f(i128, i128) -> i128, i128 export {
block0(v0: i128, v1: i128):
  v2 = iconst.i128 10
  v3 = udiv v0, v2
  v4 = iconst.i128 7
  v5 = urem v1, v4
  return v3, v5
}
"#;
    let runs = [
        ("f", vec![Val::i128(0), Val::i128(0)]),
        ("f", vec![Val::i128(123456789012345678901234567890), Val::i128(-7)]),
        ("f", vec![Val::i128(-1), Val::i128(i128::MIN)]),
        ("f", vec![Val::i128(i128::MAX), Val::i128(i128::MAX)]),
    ];
    let m = opt(src, OptLevel::O2, &runs);
    let t = text(&m, "f");
    assert_not(&t, "= udiv ");
    assert_not(&t, "= urem ");
    assert_has(&t, "umulhi");
}

#[test]
fn licm_hoists_invariant_computation() {
    let src = r#"
decl @sink(i64) import
func @f(i64, i64, i64) export {
block0(v0: i64, v1: i64, v2: i64):
  v3 = iconst.i64 0
  jump block1(v3)
block1(v4: i64):
  v5 = icmp ult v4, v0
  brif v5, block2, block3
block2:
  v6 = imul v1, v2
  v7 = iconst.i64 12
  v8 = udiv v6, v7
  v9 = iadd v8, v4
  call @sink(v9)
  v10 = iconst.i64 1
  v11 = iadd v4, v10
  jump block1(v11)
block3:
  return
}
"#;
    let m = passes(src, &["licm"]);
    let t = text(&m, "f");
    // imul and the (safe) udiv by 12 now precede the loop header.
    let header = t.find("block1(").unwrap();
    let imul = t.find("imul").unwrap();
    let udiv = t.find("udiv").unwrap();
    assert!(imul < header && udiv < header, "{t}");
    let _ = opt(src, OptLevel::O2, &[("f", vec![Val::i64(3), Val::i64(5), Val::i64(7)])]);
}

/// Every call of the local `@g` passes 3 for its first parameter: its
/// compare gets the constant; `@h`'s second call passes another value.
#[test]
fn ipcp_propagates_a_constant_every_call_passes() {
    let src = r#"
func @g(i64, i64) -> i64 local {
block0(v0: i64, v1: i64):
  v2 = iconst.i64 3
  v3 = icmp eq v0, v2
  brif v3, block1, block2
block1:
  return v1
block2:
  return v0
}
func @h(i64) -> i64 local {
block0(v0: i64):
  v1 = iconst.i64 0
  v2 = icmp eq v0, v1
  brif v2, block1, block2
block1:
  return v0
block2:
  return v1
}
func @f(i64) -> i64 export {
block0(v0: i64):
  v1 = iconst.i64 3
  v2 = call @g(v1, v0)
  v3 = call @g(v1, v2)
  v4 = call @h(v1)
  v5 = call @h(v0)
  v6 = iadd v3, v4
  v7 = iadd v6, v5
  return v7
}
"#;
    let mut m = parse(src);
    assert_eq!(crate::ipcp::propagate_constant_args(&mut m), 1);
    let g = text(&m, "g");
    assert!(g.contains("icmp eq v4, v2") || !g.contains("icmp eq v0"), "{g}");
    assert!(text(&m, "h").contains("icmp eq v0"));
    let _ = opt(src, OptLevel::O2, &[("f", vec![Val::i64(5)])]);
}

/// A vtable entry behind `Option<&dyn T>` (`readonly notrap` where it is
/// read, after the test) stays in the loop: `None` passes a null vtable.
/// The cli_errors corpus case crashed in url's `parse_query` with LTO.
#[test]
fn licm_keeps_guarded_vtable_loads_in_the_loop() {
    let src = r#"
decl @sink(i64) import
func @f(i64, i64, i64) export {
block0(v0: i64, v1: i64, v2: i64):
  v3 = iconst.i64 0
  brif v1, block5, block6
block5:
  jump block7(v2)
block6:
  jump block7(v3)
block7(v30: i64):
  jump block1(v3)
block1(v4: i64):
  v5 = icmp ult v4, v0
  brif v5, block2, block3
block2:
  brif v1, block4, block8
block4:
  v6 = load.i64 readonly notrap aligned v30+40
  call @sink(v6)
  jump block8
block8:
  v10 = iconst.i64 1
  v11 = iadd v4, v10
  jump block1(v11)
block3:
  return
}
"#;
    let m = passes(src, &["licm"]);
    let t = text(&m, "f");
    let header = t.find("icmp ult").unwrap();
    assert!(t.find("load").unwrap() > header, "{t}");
}

#[test]
fn licm_does_not_hoist_unsafe_division_or_plain_loads() {
    let src = r#"
func @f(i64, i64, i64) -> i64 export {
block0(v0: i64, v1: i64, v2: i64):
  v3 = iconst.i64 0
  jump block1(v3, v3)
block1(v4: i64, v20: i64):
  v5 = icmp ult v4, v0
  brif v5, block2, block3
block2:
  v6 = udiv v1, v2
  v7 = load.i64 v1
  v8 = iadd v6, v7
  v9 = iadd v20, v8
  v10 = iconst.i64 1
  v11 = iadd v4, v10
  jump block1(v11, v9)
block3:
  return v20
}
"#;
    let m = passes(src, &["licm"]);
    let t = text(&m, "f");
    let header = t.find("block1(").unwrap();
    assert!(t.find("udiv").unwrap() > header, "{t}");
    assert!(t.find("load").unwrap() > header, "{t}");
}

#[test]
fn store_to_load_forwarding_and_dse() {
    let src = r#"
decl @g(i64) import
func @f(i64, i64, i64) -> i64 export {
block0(v0: i64, v1: i64, v2: i64):
  store v1, v0
  store v2, v0+8
  v3 = load.i64 v0
  store v3, v0
  v4 = load.i64 v0+8
  v5 = iadd v3, v4
  store v5, v0+16
  store v4, v0+16
  return v5
}
"#;
    let m = passes(src, &["cse", "dse", "dce"]);
    let t = text(&m, "f");
    assert_not(&t, "load");
    // `store v3, v0` and the first store to v0+16 are dead.
    assert_eq!(count(&t, "store"), 3, "{t}");
    let _ = opt(src, OptLevel::O2, &[("f", vec![Val::i64(0x3_0000_0100), Val::i64(1), Val::i64(2)])]);
}

#[test]
fn calls_block_forwarding_of_escaped_memory_only() {
    let src = r#"
decl @ext(i64) import
func @f(i64, i64) -> i64 export {
  ss0 = slot 8 align 8
  ss1 = slot 8 align 8
block0(v0: i64, v1: i64):
  v2 = stack_addr ss0
  store v1, v2
  v3 = stack_addr ss1
  store v1, v3
  store v1, v0
  call @ext(v3)
  v4 = load.i64 v2
  v5 = load.i64 v3
  v6 = load.i64 v0
  v7 = iadd v4, v5
  v8 = iadd v7, v6
  return v8
}
"#;
    let m = passes(src, &["cse", "dce"]);
    let t = text(&m, "f");
    // ss0 does not escape: its load is forwarded; ss1 escapes; v0 may alias.
    assert_eq!(count(&t, "load"), 2, "{t}");
}

#[test]
fn if_conversion_forms_select() {
    // fn max(a, b) { if a > b { a } else { b } }  plus a triangle.
    let src = r#"
func @max(i64, i64) -> i64 export {
block0(v0: i64, v1: i64):
  v2 = icmp sgt v0, v1
  brif v2, block1, block2
block1:
  jump block3(v0)
block2:
  jump block3(v1)
block3(v3: i64):
  return v3
}
func @clamp_add(i64, i64) -> i64 export {
block0(v0: i64, v1: i64):
  v2 = icmp slt v0, v1
  brif v2, block1, block2(v0)
block1:
  v3 = iconst.i64 3
  v4 = iadd v0, v3
  jump block2(v4)
block2(v5: i64):
  return v5
}
"#;
    let m = opt(src, OptLevel::O2, &[("max", vec![Val::i64(3), Val::i64(-4)]), ("clamp_add", vec![Val::i64(1), Val::i64(9)])]);
    for f in ["max", "clamp_add"] {
        let t = text(&m, f);
        assert_has(&t, "select");
        assert_not(&t, "brif");
    }
}

#[test]
fn constant_trip_loop_is_fully_unrolled_at_o3() {
    let src = r#"
func @dot4(i64, i64) -> i64 export {
block0(v0: i64, v1: i64):
  v2 = iconst.i64 0
  jump block1(v2, v2)
block1(v3: i64, v4: i64):
  v5 = iconst.i64 4
  v6 = icmp ult v3, v5
  brif v6, block2, block3
block2:
  v7 = iconst.i64 3
  v8 = ishl v3, v7
  v9 = iadd v0, v8
  v10 = load.i64 v9
  v11 = iadd v1, v8
  v12 = load.i64 v11
  v13 = imul v10, v12
  v14 = iadd v4, v13
  v15 = iconst.i64 1
  v16 = iadd v3, v15
  jump block1(v16, v14)
block3:
  return v4
}
"#;
    let m = opt(src, OptLevel::O3, &[]);
    let t = text(&m, "dot4");
    assert_not(&t, "brif");
    assert_eq!(count(&t, "imul"), 4, "{t}");
    assert_eq!(count(&t, "load"), 8, "{t}");
    // O2 keeps the loop.
    let m2 = opt(src, OptLevel::O2, &[]);
    assert_has(&text(&m2, "dot4"), "brif");
}

/// Runs `unroll` (all its rounds, with the O3 limits) on every function.
fn unroll_o3(src: &str) -> Module {
    let mut m = parse(src);
    let decls = m.decls.clone();
    let cx = PassCtx { decls: &decls, level: OptLevel::O3, attrs: None };
    for b in m.bodies.iter_mut().flatten() {
        run_pass("unroll", b, &cx);
        forge_ir::verify::verify_function(b, Some(&decls)).unwrap_or_else(|e| panic!("unroll: {e}\n{b}"));
    }
    m
}

/// One round of unrolling under `lim` on every function.
fn unroll_once(src: &str, lim: &crate::unroll::Limits) -> Module {
    let mut m = parse(src);
    let decls = m.decls.clone();
    for b in m.bodies.iter_mut().flatten() {
        crate::unroll::unroll(b, &decls, lim);
        forge_ir::verify::verify_function(b, Some(&decls)).unwrap_or_else(|e| panic!("unroll: {e}\n{b}"));
    }
    m
}

/// The O3 limits without the call, nesting and cold rules (what
/// `FORGE_UNROLL=legacy` gives).
const UNROLL_LEGACY: crate::unroll::Limits =
    crate::unroll::Limits { max_trips: 16, budget: 400, call_budget: usize::MAX, nest: false, cold: false, stack_cursor: false };

/// Four trips over a body that calls `@use`: copies would repeat the call to
/// save three loop tests. They are made when the whole unrolled loop is
/// tiny (`tiny`), when the only call is on a cold path (`rare`), and for
/// one trip (`once`); a cold loop is not copied (`coldloop`).
const UNROLL_CALLS: &str = r#"
decl @use(i64) import
decl @slow(i64) import cold
func @hot(i64) export {
block0(v0: i64):
  v1 = iconst.i64 0
  jump block1(v1)
block1(v2: i64):
  v3 = iconst.i64 4
  v4 = icmp ult v2, v3
  brif v4, block2, block3
block2:
  v5 = iconst.i64 3
  v6 = ishl v2, v5
  v7 = iadd v0, v6
  v8 = load.i64 v7
  v9 = imul v8, v8
  v10 = iadd v9, v8
  v11 = bxor v10, v2
  v12 = imul v11, v9
  v13 = iadd v12, v10
  call @use(v13)
  v14 = iconst.i64 1
  v15 = iadd v2, v14
  jump block1(v15)
block3:
  return
}
func @tiny(i64) export {
block0(v0: i64):
  v1 = iconst.i64 0
  jump block1(v1)
block1(v2: i64):
  v3 = iconst.i64 2
  v4 = icmp ult v2, v3
  brif v4, block2, block3
block2:
  v5 = iadd v0, v2
  call @use(v5)
  v6 = iconst.i64 1
  v7 = iadd v2, v6
  jump block1(v7)
block3:
  return
}
func @rare(i64) export {
block0(v0: i64):
  v1 = iconst.i64 0
  jump block1(v1)
block1(v2: i64):
  v3 = iconst.i64 4
  v4 = icmp ult v2, v3
  brif v4, block2, block5
block2:
  v5 = iconst.i64 3
  v6 = ishl v2, v5
  v7 = iadd v0, v6
  v8 = load.i64 v7
  v9 = imul v8, v8
  v10 = iadd v9, v8
  v11 = bxor v10, v2
  v12 = imul v11, v9
  v13 = iadd v12, v10
  store v13, v7
  brif v13, block4, block3
block3: cold
  call @slow(v13)
  jump block4
block4:
  v14 = iconst.i64 1
  v15 = iadd v2, v14
  jump block1(v15)
block5:
  return
}
func @once(i64) export {
block0(v0: i64):
  v1 = iconst.i64 0
  jump block1(v1)
block1(v2: i64):
  v3 = iconst.i64 1
  v4 = icmp ult v2, v3
  brif v4, block2, block3
block2:
  call @use(v0)
  v5 = iconst.i64 1
  v6 = iadd v2, v5
  jump block1(v6)
block3:
  return
}
func @coldloop(i64) export {
block0(v0: i64):
  v1 = iconst.i64 0
  jump block1(v1)
block1(v2: i64): cold
  v3 = iconst.i64 4
  v4 = icmp ult v2, v3
  brif v4, block2, block3
block2: cold
  v5 = iadd v0, v2
  store v5, v0
  v6 = iconst.i64 1
  v7 = iadd v2, v6
  jump block1(v7)
block3:
  return
}
"#;

#[test]
fn loops_with_hot_calls_or_cold_headers_keep_their_loop() {
    let m = unroll_o3(UNROLL_CALLS);
    let t = text(&m, "coldloop");
    assert_has(&t, "brif");
    assert_eq!(count(&t, "store"), 1, "{t}");
    let t = text(&m, "once");
    assert_not(&t, "brif");
    assert_eq!(count(&t, "call @use"), 1, "{t}");
    // With an explicit call budget, large hot-call loops stay loops while
    // tiny, cold-call and single-trip loops still unroll.
    let mut lim = crate::unroll::limits(OptLevel::O3);
    lim.call_budget = 64;
    let m = unroll_once(UNROLL_CALLS, &lim);
    let t = text(&m, "hot");
    assert_has(&t, "brif");
    assert_eq!(count(&t, "call @use"), 1, "{t}");
    let t = text(&m, "tiny");
    assert_not(&t, "brif");
    assert_eq!(count(&t, "call @use"), 2, "{t}");
    let t = text(&m, "rare");
    assert_eq!(count(&t, "call @slow"), 4, "{t}");
    assert_eq!(count(&t, "load"), 4, "{t}");
    // The old limits copied all of them.
    let m = unroll_once(UNROLL_CALLS, &UNROLL_LEGACY);
    assert_eq!(count(&text(&m, "hot"), "call @use"), 4);
    assert_eq!(count(&text(&m, "coldloop"), "store"), 4);
}

/// `for ((p, f), (x, y)) in phase.iter_mut().zip(freqs).zip(a.iter().zip(b))`,
/// before SROA: the iterators live in a stack slot that the by-value
/// `freqs` keeps there (it is read at a variable index), and the end of
/// the first one is loaded in the header.
/// The body is a three-way `if`/`else` (`blep`) and `cut.clamp(20.0,
/// 21600.0)` as rustc gives it, two branches that only pick a value. The
/// end has to be known for the trip count: CSE finds the preheader's store
/// through the blocks every arm goes up through (#1248), and O3 unrolls the
/// loop.
const UNROLL_ZIP_CLAMP: &str = r#"
func @osc(i64, f32, f32) -> f32 export {
  ss0 = slot 72 align 8
block0(v: i64, cut: f32, dt: f32):
  s = stack_addr ss0
  eight = iconst.i64 8
  end = iadd v, eight
  izero = iconst.i64 0
  two = iconst.i64 2
  store v, s
  store end, s+8
  store izero, s+16
  store two, s+24
  store izero, s+32
  store two, s+40
  store dt, s+48
  half = fconst.f32 0x3f000000
  dt2 = fmul dt, half
  store dt2, s+52
  store izero, s+56
  store two, s+64
  zero = fconst.f32 0x0
  jump block1(zero)
block1(acc: f32):
  p = load.i64 s
  e = load.i64 s+8
  done = icmp eq p, e
  brif done, block11, block2
block2:
  four = iconst.i64 4
  p2 = iadd p, four
  store p2, s
  i = load.i64 s+16
  n = load.i64 s+24
  more = icmp ult i, n
  brif more, block12, block11
block12:
  ione = iconst.i64 1
  i2 = iadd i, ione
  store i2, s+16
  sh = iconst.i64 2
  fo = ishl i, sh
  fa = stack_addr ss0+48
  fp = iadd fa, fo
  d = load.f32 fp
  j = load.i64 s+32
  m = load.i64 s+40
  more2 = icmp ult j, m
  brif more2, block13, block11
block13:
  j2 = iadd j, ione
  store j2, s+32
  h = load.i64 s+56
  hn = load.i64 s+64
  more3 = icmp ult h, hn
  brif more3, block15, block11
block15:
  h2 = iadd h, ione
  store h2, s+56
  jump block14
block14:
  x = load.f32 p
  one = fconst.f32 0x3f800000
  c1 = fcmp lt x, d
  brif c1, block3, block4
block3:
  t3 = fdiv x, d
  u3 = fsub t3, one
  jump block6(u3)
block4:
  hi = fsub one, d
  c2 = fcmp gt x, hi
  brif c2, block5, block6(zero)
block5:
  t5 = fsub x, one
  u5 = fdiv t5, d
  jump block6(u5)
block6(bl: f32):
  y = fadd x, d
  z = ftrunc.f32 y
  w = fsub y, z
  store w, p
  lo = fconst.f32 0x41a00000
  top = fconst.f32 0x46a8c000
  k1 = fcmp lt cut, lo
  brif k1, block7(lo), block7(cut)
block7(f1: f32):
  k2 = fcmp gt f1, top
  brif k2, block8(top), block8(f1)
block8(fc: f32):
  r = fmul bl, fc
  a = fadd acc, r
  jump block1(a)
block11:
  return acc
}
func @main(f32, f32) -> f32 export {
  ss0 = slot 8 align 4
block0(cut: f32, dt: f32):
  s = stack_addr ss0
  a = fconst.f32 0x3ccccccd
  b = fconst.f32 0x3f733333
  store a, s
  store b, s+4
  r = call @osc(s, cut, dt)
  x = load.f32 s
  y = load.f32 s+4
  t = fadd r, x
  u = fadd t, y
  return u
}
"#;

#[test]
fn zip_loop_with_branches_that_pick_a_value_is_unrolled() {
    let runs: Vec<(&str, Vec<Val>)> = [(1200.0f32, 0.15f32), (5.0, 0.95), (1e9, 0.5), (-0.0, 0.0), (f32::NAN, 0.25)]
        .into_iter()
        .map(|(cut, dt)| ("main", vec![Val::f32(cut), Val::f32(dt)]))
        .collect();
    let m = opt(UNROLL_ZIP_CLAMP, OptLevel::O3, &runs);
    let id = m.decls.func_by_name("osc").unwrap();
    let f = m.body(id).unwrap();
    let cfg = forge_ir::analysis::Cfg::compute(f);
    let dt = forge_ir::analysis::DomTree::compute(f, &cfg);
    let li = forge_ir::analysis::LoopInfo::compute(f, &cfg, &dt);
    let t = text(&m, "osc");
    assert!(li.loops.is_empty(), "the two trips are not unrolled:\n{t}");
    assert_not(&t, "load.i64");
    // The clamp does not depend on the element: one copy is left.
    assert_eq!(count(&t, "fcmp gt"), 3, "{t}");
}

/// `for i in 0..3 { for j in i..4 { acc = acc * j + j } }`: unrolling the
/// outer loop gives every inner loop constant bounds, which the next round
/// unrolls (`tri`). An inner loop that walks a list stays a loop, so the
/// outer loop is not copied around it (`chase`).
const UNROLL_NESTED: &str = r#"
func @tri(i64) -> i64 export {
block0(v0: i64):
  v1 = iconst.i64 0
  jump block1(v1, v0)
block1(v2: i64, v3: i64):
  v4 = iconst.i64 3
  v5 = icmp ult v2, v4
  brif v5, block2, block6
block2:
  jump block3(v2, v3)
block3(v6: i64, v7: i64):
  v8 = iconst.i64 4
  v9 = icmp ult v6, v8
  brif v9, block4, block5
block4:
  v10 = imul v7, v6
  v11 = iadd v10, v6
  v12 = iconst.i64 1
  v13 = iadd v6, v12
  jump block3(v13, v11)
block5:
  v14 = iconst.i64 1
  v15 = iadd v2, v14
  jump block1(v15, v7)
block6:
  return v3
}
func @chase(i64, i64) -> i64 export {
block0(v0: i64, v1: i64):
  v2 = iconst.i64 0
  jump block1(v2, v1)
block1(v3: i64, v4: i64):
  v5 = iconst.i64 3
  v6 = icmp ult v3, v5
  brif v6, block2, block6
block2:
  jump block3(v0)
block3(v7: i64):
  brif v7, block4, block5
block4:
  v8 = load.i64 v7
  jump block3(v8)
block5:
  v9 = iadd v4, v3
  v10 = iconst.i64 1
  v11 = iadd v3, v10
  jump block1(v11, v9)
block6:
  return v4
}
"#;

#[test]
fn outer_loops_unroll_only_when_their_inner_loops_fold() {
    use forge_interp::Val;
    let m = unroll_o3(UNROLL_NESTED);
    let t = text(&m, "tri");
    assert_not(&t, "brif");
    check_runs(UNROLL_NESTED, &m, &[("tri", vec![Val::i64(3)]), ("tri", vec![Val::i64(-7)])]);
    let t = text(&m, "chase");
    assert_eq!(count(&t, "brif"), 2, "{t}");
    assert_eq!(count(&t, "load"), 1, "{t}");
    // The old limits copied the list walk three times.
    let m = unroll_once(UNROLL_NESTED, &UNROLL_LEGACY);
    assert_eq!(count(&text(&m, "chase"), "load"), 3);
}

#[test]
fn instcombine_identities_and_folding() {
    let src = r#"
func @f(i64, i32) -> i64, i32, i8, i64 export {
block0(v0: i64, v1: i32):
  v2 = iconst.i64 0
  v3 = iadd v0, v2
  v4 = iconst.i64 1
  v5 = imul v3, v4
  v6 = isub v5, v5
  v7 = bor v6, v0
  v8 = iconst.i64 5
  v9 = iadd v7, v8
  v10 = iconst.i64 7
  v11 = iadd v9, v10
  v12 = uext.i64 v1
  v13 = trunc.i32 v12
  v14 = icmp eq v0, v0
  v15 = iconst.i64 8
  v16 = imul v0, v15
  return v11, v13, v14, v16
}
"#;
    let m = passes(src, &["instcombine", "dce"]);
    let t = text(&m, "f");
    assert_has(&t, "iconst.i64 12");
    assert_eq!(count(&t, "iadd"), 1, "{t}");
    assert_not(&t, "uext");
    assert_not(&t, "trunc");
    assert_not(&t, "icmp");
    assert_has(&t, "ishl");
    assert_not(&t, "imul");
}

#[test]
fn cfg_simplify_threads_and_merges() {
    let src = r#"
func @f(i64) -> i64 export {
block0(v0: i64):
  v1 = iconst.i8 1
  brif v1, block1, block2
block1:
  jump block3
block2:
  v2 = iconst.i64 9
  jump block4(v2)
block3:
  jump block4(v0)
block4(v3: i64):
  v4 = iconst.i64 1
  v5 = iadd v3, v4
  return v5
}
"#;
    let m = passes(src, &["cfg_simplify"]);
    let t = text(&m, "f");
    assert_eq!(t.lines().filter(|l| l.starts_with("block")).count(), 1, "{t}");
    assert_not(&t, "brif");
}

/// A test duplicated into a predecessor that passes a constant compares
/// two constants (through the `trunc` of the test): the branch is a jump.
#[test]
fn cfg_simplify_folds_a_compare_of_constants() {
    let src = r#"
func @f(i64) -> i64 export {
block0(v0: i64):
  v1 = iconst.i64 4294967295
  v2 = trunc.i32 v1
  v3 = iconst.i32 4294967295
  v4 = icmp ne v2, v3
  brif v4, block1, block2
block1:
  v5 = iconst.i64 9
  v6 = imul v0, v5
  return v6
block2:
  v7 = iconst.i64 3
  v8 = iconst.i64 5
  v9 = icmp ult v7, v8
  brif v9, block3, block1
block3:
  v10 = iconst.i64 1
  v11 = iadd v0, v10
  return v11
}
"#;
    let m = passes(src, &["cfg_simplify", "dce"]);
    let t = text(&m, "f");
    assert_not(&t, "brif");
    assert_not(&t, "imul");
    assert_has(&t, "iadd");
    check_runs(src, &m, &[("f", vec![Val::i64(41)])]);
}

/// `match a.cmp(&b)` left as a switch of fewer than four cases: its
/// branches compare `a` and `b`, not the three-way value.
#[test]
fn switch_on_a_three_way_comparison_compares_the_operands() {
    let src = r#"
func @f(i64, i64) -> i64 export {
block0(v0: i64, v1: i64):
  v2 = icmp ugt v0, v1
  v3 = icmp ult v0, v1
  v4 = isub v2, v3
  switch v4, block3 [1: block1, 255: block2]
block1:
  v5 = iconst.i64 10
  return v5
block2:
  v6 = iconst.i64 20
  return v6
block3:
  v7 = iconst.i64 30
  return v7
}
"#;
    let m = passes(src, &["switch_branches", "dce"]);
    let t = text(&m, "f");
    assert_not(&t, "switch");
    assert_not(&t, "isub");
    assert_has(&t, "icmp ugt v0, v1");
    assert_has(&t, "icmp ult v0, v1");
    check_runs(src, &m, &[("f", vec![Val::i64(3), Val::i64(2)]), ("f", vec![Val::i64(2), Val::i64(3)]), ("f", vec![Val::i64(2), Val::i64(2)])]);
}

/// `a.partial_cmp(&b) == Some(Less)` on pairs, after inlining: the tests
/// of the `Option<Ordering>` are in a block whose parameter only receives
/// three-way comparisons (never `None`'s tag, 254), with the constants on
/// the left as the passes after the last `instcombine` leave them.
#[test]
fn tests_of_an_ordering_parameter_fold() {
    let src = r#"
func @lt(i64, i64, i64, i64) -> i64 export {
block0(v0: i64, v1: i64, v2: i64, v3: i64):
  v4 = icmp ugt v0, v1
  v5 = icmp ult v0, v1
  v6 = isub v4, v5
  v7 = icmp ne v0, v1
  brif v7, block2(v6), block1
block1:
  v8 = icmp ugt v2, v3
  v9 = icmp ult v2, v3
  v10 = isub v8, v9
  jump block2(v10)
block2(v11: i8):
  v12 = iconst.i8 254
  v13 = icmp ne v12, v11
  brif v13, block3, block4
block3:
  v14 = iconst.i8 0
  v15 = icmp sgt v14, v11
  v16 = uext.i64 v15
  return v16
block4:
  v17 = iconst.i64 7
  return v17
}
func @sel(i64, i64) -> i64 export {
block0(v0: i64, v1: i64):
  v2 = icmp sgt v0, v1
  v3 = icmp slt v0, v1
  v4 = isub v2, v3
  v5 = iconst.i8 254
  v6 = icmp ne v5, v4
  v7 = iconst.i8 0
  v8 = icmp sgt v7, v4
  v9 = select v6, v8, v7
  v10 = uext.i64 v9
  return v10
}
"#;
    let m = passes(src, &["switch_branches", "dce"]);
    let t = text(&m, "lt");
    assert_not(&t, "254");
    assert_not(&t, "block4");
    let t = text(&m, "sel");
    assert_not(&t, "select");
    assert_not(&t, "isub");
    assert_has(&t, "icmp slt v0, v1");
    let i = Val::i64;
    let runs: Vec<(&str, Vec<Val>)> = vec![
        ("lt", vec![i(1), i(2), i(5), i(5)]),
        ("lt", vec![i(2), i(1), i(0), i(9)]),
        ("lt", vec![i(3), i(3), i(1), i(2)]),
        ("lt", vec![i(3), i(3), i(2), i(1)]),
        ("lt", vec![i(3), i(3), i(2), i(2)]),
        ("sel", vec![i(-1), i(2)]),
        ("sel", vec![i(2), i(-1)]),
        ("sel", vec![i(2), i(2)]),
    ];
    check_runs(src, &m, &runs);
}

#[test]
fn dce_removes_dead_loop_carried_values() {
    let src = r#"
func @f(i64) -> i64 export {
block0(v0: i64):
  v1 = iconst.i64 0
  jump block1(v1, v1)
block1(v2: i64, v3: i64):
  v4 = icmp ult v2, v0
  brif v4, block2, block3
block2:
  v5 = imul v3, v3
  v6 = iconst.i64 1
  v7 = iadd v2, v6
  jump block1(v7, v5)
block3:
  return v2
}
"#;
    let m = passes(src, &["dce"]);
    let t = text(&m, "f");
    assert_not(&t, "imul");
    assert_has(&t, "block1(v2: i64):");
}

#[test]
fn sroa_mixed_size_accesses() {
    // store i64, read back the halves and a byte; partial overwrite.
    let src = r#"
func @f(i64, i8) -> i32, i32, i8, i64 export {
  ss0 = slot 8 align 8
block0(v0: i64, v1: i8):
  v2 = stack_addr ss0
  store v0, v2
  v3 = load.i32 v2
  v4 = load.i32 v2+4
  store v1, v2+2
  v5 = load.i8 v2+3
  v6 = load.i64 v2
  return v3, v4, v5, v6
}
"#;
    let runs = vec![("f", vec![Val::i64(0x1122_3344_5566_7788), Val::i8(-1)]), ("f", vec![Val::i64(-2), Val::i8(5)])];
    let m = opt(src, OptLevel::O1, &runs);
    let t = text(&m, "f");
    assert_not(&t, "load");
    assert_not(&t, "store");
}

/// `let mut l = *p; for _ in 0..n { ... } *p = l;` for `LocalVars {
/// bit_buf: u64, num_bits: u32, dist: u32, counter: u32, num_extra: u8 }`
/// (miniz_oxide's inflate state), copied in and out a word at a time.
const WORD_COPIED_STRUCT: &str = r#"
func @step(i64, i32, i64) export {
  ss0 = slot 24 align 8
block0(v0: i64, v1: i32, v20: i64):
  v2 = load.i64 notrap aligned v0
  v3 = stack_addr ss0
  store notrap aligned stack v2, v3
  v4 = load.i64 notrap aligned v0+8
  store notrap aligned stack v4, v3+8
  v5 = load.i64 notrap aligned v0+16
  store notrap aligned stack v5, v3+16
  v21 = iconst.i64 0
  jump block1(v21)
block1(v22: i64):
  v6 = load.i32 notrap stack v3+8
  v7 = iadd v6, v1
  store notrap stack v7, v3+8
  v8 = load.i32 notrap stack v3+12
  v9 = load.i32 notrap stack v3+16
  v10 = iadd v8, v9
  store notrap stack v10, v3+12
  v11 = load.i8 notrap stack v3+20
  v12 = iconst.i8 1
  v13 = iadd v11, v12
  store notrap stack v13, v3+20
  v23 = iconst.i64 1
  v24 = iadd v22, v23
  v25 = icmp ult v24, v20
  brif v25, block1(v24), block2
block2:
  v14 = load.i64 notrap aligned stack v3
  store notrap aligned v14, v0
  v15 = load.i64 notrap aligned stack v3+8
  store notrap aligned v15, v0+8
  v16 = load.i64 notrap aligned stack v3+16
  store notrap aligned v16, v0+16
  return
}
func @main(i64, i64, i64, i32, i64) -> i64, i64, i64 export {
  ss0 = slot 24 align 8
block0(v0: i64, v1: i64, v2: i64, v3: i32, v8: i64):
  v4 = stack_addr ss0
  store v0, v4
  store v1, v4+8
  store v2, v4+16
  call @step(v4, v3, v8)
  v5 = load.i64 v4
  v6 = load.i64 v4+8
  v7 = load.i64 v4+16
  return v5, v6, v7
}
"#;

fn word_copied_struct_runs() -> Vec<(&'static str, Vec<Val>)> {
    vec![
        ("main", vec![Val::i64(1), Val::i64(0x0000_0007_0000_0005), Val::i64(0x7766_55fe_0000_0009), Val::i32(3), Val::i64(1)]),
        ("main", vec![Val::i64(-1), Val::i64(-1), Val::i64(-1), Val::i32(-1), Val::i64(3)]),
    ]
}

/// [`WORD_COPIED_STRUCT`] with the fields updated once, as often as the
/// copies run.
fn word_copied_struct_once() -> String {
    WORD_COPIED_STRUCT
        .replace("  v21 = iconst.i64 0\n  jump block1(v21)\nblock1(v22: i64):\n", "")
        .replace("  v23 = iconst.i64 1\n  v24 = iadd v22, v23\n  v25 = icmp ult v24, v20\n  brif v25, block1(v24), block2\nblock2:\n", "")
}

#[test]
fn sroa_splits_a_word_copy_at_the_fields_a_loop_uses() {
    let m = passes(WORD_COPIED_STRUCT, &["sroa"]);
    check_runs(WORD_COPIED_STRUCT, &m, &word_copied_struct_runs());
    let t = text(&m, "step");
    // Each u32 field is its own value, with no shifts.
    assert_not(&t, "stack_addr");
    assert_not(&t, "ishl");
    assert_not(&t, "ushr");
    assert_has(&t, "load.i32 notrap aligned v0+8");
    assert_has(&t, "load.i32 notrap aligned v0+12");
    assert_eq!(t.lines().filter(|l| l.trim_start().starts_with("store") && l.ends_with(", v0+12")).count(), 1, "{t}");
    // `num_extra` is a byte of its own; the padding after it moves apart.
    assert_has(&t, "load.i8 notrap aligned v0+20");
    assert_has(&t, "load.i8 notrap aligned v0+21");
    assert_has(&t, "load.i16 notrap aligned v0+22");
    assert_not(&t, "load.i32 notrap aligned v0+20");
    assert_eq!(count(&t, "load."), 7, "{t}");
    let m = opt(WORD_COPIED_STRUCT, OptLevel::O2, &word_copied_struct_runs());
    assert_not(&text(&m, "step"), "ishl");
}

#[test]
fn sroa_keeps_a_word_copy_its_fields_use_no_more_often() {
    // Without the loop the fields run once per copy: splitting would only
    // add loads and stores (and, inlined, cut the copied memory into more
    // fields than it has).
    let src = word_copied_struct_once();
    assert!(!src.contains("block1"), "{src}");
    let m = passes(&src, &["sroa"]);
    check_runs(&src, &m, &word_copied_struct_runs());
    let t = text(&m, "step");
    assert_has(&t, "load.i64 notrap aligned v0+8");
    assert_not(&t, "load.i32 notrap aligned v0+12");
}

#[test]
fn sroa_keeps_a_word_copy_whose_value_has_other_uses() {
    // The loaded word is also returned: the copy stays one word.
    let src = WORD_COPIED_STRUCT
        .replace("func @step(i64, i32, i64) export {", "func @step(i64, i32, i64) -> i64 export {")
        .replace("  store notrap aligned v16, v0+16\n  return\n", "  store notrap aligned v16, v0+16\n  return v4\n")
        .replace("  call @step(v4, v3, v8)\n", "  v9 = call @step(v4, v3, v8)\n");
    assert!(src.contains("return v4"), "{src}");
    let m = passes(&src, &["sroa"]);
    check_runs(&src, &m, &word_copied_struct_runs());
    assert_has(&text(&m, "step"), "load.i64 notrap aligned v0+8");
}

#[test]
fn sroa_promotes_across_loops_and_diamonds() {
    // let mut s = (0, 0); for i in 0..n { if i & 1 { s.0 += i } else { s.1 += i } }
    let src = r#"
func @f(i64) -> i64 export {
  ss0 = slot 16 align 8
block0(v0: i64):
  v1 = stack_addr ss0
  v2 = iconst.i64 0
  store v2, v1
  store v2, v1+8
  jump block1(v2)
block1(v3: i64):
  v4 = icmp ult v3, v0
  brif v4, block2, block5
block2:
  v5 = iconst.i64 1
  v6 = band v3, v5
  brif v6, block3, block4
block3:
  v7 = load.i64 v1
  v8 = iadd v7, v3
  store v8, v1
  jump block6
block4:
  v9 = load.i64 v1+8
  v10 = iadd v9, v3
  store v10, v1+8
  jump block6
block6:
  v11 = iconst.i64 1
  v12 = iadd v3, v11
  jump block1(v12)
block5:
  v13 = load.i64 v1
  v14 = load.i64 v1+8
  v15 = imul v13, v14
  return v15
}
"#;
    let m = opt(src, OptLevel::O2, &[("f", vec![Val::i64(10)]), ("f", vec![Val::i64(0)])]);
    let t = text(&m, "f");
    assert_not(&t, "load");
    assert_not(&t, "store");
    assert_not(&t, "slot");
}

#[test]
fn escaping_slot_is_not_promoted() {
    let src = r#"
decl @ext(i64) import
func @f(i64) -> i64 export {
  ss0 = slot 8 align 8
block0(v0: i64):
  v1 = stack_addr ss0
  store v0, v1
  call @ext(v1)
  v2 = load.i64 v1
  return v2
}
"#;
    let m = opt(src, OptLevel::O2, &[]);
    let t = text(&m, "f");
    assert_has(&t, "load");
    assert_has(&t, "call @ext");
}

#[test]
fn pipeline_dce_keeps_the_definition_of_an_aliased_operand() {
    let mut m = parse(r#"
func @f() -> i64 export {
block0:
  a = iconst.i64 1
  b = iconst.i64 2
  return b
}
"#);
    let cx = PassCtx { decls: &m.decls, level: OptLevel::O2, attrs: None };
    let f = m.bodies.iter_mut().flatten().next().unwrap();
    let entry = f.entry_block().unwrap();
    let &[a_inst, b_inst, ret] = f.block_insts(entry) else { panic!("expected two constants and a return") };
    let a = f.first_result(a_inst);
    let b = f.first_result(b_inst);
    f.replace_uses(b, a);

    run_passes(&["dce"], f, &cx);

    assert_eq!(f.block_insts(entry), &[a_inst, ret]);
    let forge_ir::InstData::Return { args } = *f.inst(ret) else { panic!("expected return") };
    assert_eq!(f.list(args), &[a]);
    forge_ir::verify::verify_function(f, Some(cx.decls)).unwrap();
}

#[test]
fn pipeline_cse_uses_the_cfg_after_layout_reorders_a_diamond() {
    let mut m = parse(r#"
func @f(i8, i64) -> i64 export {
block0(cond: i8, x: i64):
  brif cond, block1, block2
block2:
  jump block3
block1:
  jump block3
block3:
  y = iadd x, x
  return y
}
"#);
    let cx = PassCtx { decls: &m.decls, level: OptLevel::O2, attrs: None };
    let f = m.bodies.iter_mut().flatten().next().unwrap();
    let &[entry, else_block, then_block, join] = f.layout.as_slice() else { panic!("expected a diamond") };

    let layout_idx = PASSES.iter().position(|p| p.name == "layout").unwrap();
    assert!(!options().steps[layout_idx].cfg_preserving);

    run_passes(&["layout", "cse"], f, &cx);

    assert_eq!(f.layout, [entry, then_block, else_block, join]);
    forge_ir::verify::verify_function(f, Some(cx.decls)).unwrap();
}

#[test]
fn layout_moves_cold_blocks_last() {
    let src = r#"
decl @panic() import cold noreturn
func @f(i64) -> i64 export {
block0(v0: i64):
  v1 = iconst.i64 100
  v2 = icmp ult v0, v1
  brif v2, block1, block2
block2:
  call @panic()
  trap 0
block1:
  v3 = iconst.i64 1
  v4 = iadd v0, v3
  return v4
}
"#;
    let m = passes(src, &["layout"]);
    let t = text(&m, "f");
    let p = t.find("call @panic").unwrap();
    let r = t.find("return").unwrap();
    assert!(r < p, "{t}");
    assert_has(&t, ": cold");
}

#[test]
fn dead_local_functions_are_removed() {
    let src = r#"
func @unused(i64) -> i64 local {
block0(v0: i64):
  return v0
}
func @used_by_ptr(i64) -> i64 local {
block0(v0: i64):
  return v0
}
func @main(i64) -> i64 export {
block0(v0: i64):
  v1 = symbol_addr @used_by_ptr
  v2 = iadd v1, v0
  return v2
}
"#;
    let m = opt(src, OptLevel::O1, &[]);
    assert_eq!(text(&m, "unused"), "<removed>");
    assert_ne!(text(&m, "used_by_ptr"), "<removed>");
}

#[test]
fn indirect_call_to_known_function_is_devirtualized() {
    let src = r#"
func @callee(i64) -> i64 local {
block0(v0: i64):
  v1 = iconst.i64 2
  v2 = imul v0, v1
  return v2
}
func @main(i64) -> i64 export {
  sig0 = (i64) -> i64
block0(v0: i64):
  v1 = symbol_addr @callee
  v2 = call_indirect sig0, v1(v0)
  return v2
}
"#;
    let m = opt(src, OptLevel::O2, &[("main", vec![Val::i64(21)])]);
    let t = text(&m, "main");
    assert_not(&t, "call");
    assert_has(&t, "ishl");
}

#[test]
fn volatile_and_atomics_are_preserved() {
    let src = r#"
func @f(i64, i64) -> i64 export {
block0(v0: i64, v1: i64):
  store volatile v1, v0
  store volatile v1, v0
  v2 = load.i64 volatile v0
  v3 = load.i64 volatile v0
  v4 = atomic_rmw.i64 add seqcst v0, v1
  v5 = atomic_load.i64 acquire v0
  v6 = iadd v2, v3
  v7 = iadd v6, v5
  return v7
}
"#;
    let m = opt(src, OptLevel::O3, &[]);
    let t = text(&m, "f");
    assert_eq!(count(&t, "store volatile"), 2, "{t}");
    assert_eq!(count(&t, "load.i64 volatile"), 2, "{t}");
    assert_has(&t, "atomic_rmw");
    assert_has(&t, "atomic_load");
}

#[test]
fn o0_is_identity() {
    let src = r#"
func @f(i64) -> i64 export {
block0(v0: i64):
  v1 = iconst.i64 0
  v2 = iadd v0, v1
  return v2
}
"#;
    let orig = parse(src);
    let mut m = orig.clone();
    optimize_module(&mut m, OptLevel::O0);
    assert_eq!(format!("{orig}"), format!("{m}"));
}

#[test]
fn jump_threading_through_option_tag() {
    // Scalar pipeline (the vectorized loop adds guard compares).
    VECTORIZE_OVERRIDE.with(|o| o.set(Some(false)));
    // while let Some(x) = it.next() { acc += x }  with Range::next inlined.
    let src = r#"
func @f(i64) -> i64 export {
block0(v0: i64):
  v1 = iconst.i64 0
  jump block1(v1, v1)
block1(v2: i64, v3: i64):
  v4 = icmp ult v2, v0
  brif v4, block2, block3
block2:
  v5 = iconst.i64 1
  v6 = iadd v2, v5
  v7 = iconst.i8 1
  jump block4(v7, v2, v6)
block3:
  v8 = iconst.i8 0
  v9 = iconst.i64 0
  jump block4(v8, v9, v2)
block4(v10: i8, v11: i64, v12: i64):
  switch v10, block7 [0: block5, 1: block6]
block5:
  return v3
block6:
  v13 = iadd v3, v11
  jump block1(v12, v13)
block7:
  trap 0
}
"#;
    let m = opt(src, OptLevel::O2, &[("f", vec![Val::i64(10)]), ("f", vec![Val::i64(0)])]);
    let t = text(&m, "f");
    assert_not(&t, "switch");
    assert_not(&t, "i8");
    // Closed-form SCEV folds the threaded `(0..n).sum()` loop to branchless O(1) (`0` icmps).
    assert!(count(&t, "icmp") <= 1, "{t}");
    let m = passes(src, &["jump_thread", "cfg_simplify", "dce"]);
    let t = text(&m, "f");
    assert_not(&t, "switch");
}

#[test]
fn loads_from_rodata_fold_and_switch_on_bools() {
    let src = r#"
decl @ext() import
data @layout local rodata align 8 = "\08\00\00\00\00\00\00\00\10\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00" reloc 16 @ext+4
func @f(i64) -> i64, i64, i64 export {
block0(v0: i64):
  v1 = symbol_addr @layout
  v2 = load.i64 notrap v1
  v3 = load.i32 notrap v1+8
  v4 = uext.i64 v3
  v5 = load.i64 notrap v1+16
  v6 = select v0, v2, v4
  v7 = iconst.i64 1
  v8 = iconst.i64 0
  v9 = select v0, v7, v8
  switch v9, block3 [0: block1, 1: block2]
block1:
  return v6, v5, v8
block2:
  return v6, v5, v7
block3:
  trap 0
}
"#;
    let m = opt(src, OptLevel::O2, &[("f", vec![Val::i64(0)]), ("f", vec![Val::i64(5)])]);
    let t = text(&m, "f");
    assert_not(&t, "load");
    assert_not(&t, "switch");
    assert_has(&t, "symbol_addr @ext+4");
}

/// 256- and 512-bit loads of zero or all-ones read-only bytes fold to a
/// `splat` of that 64-bit constant. Other bytes, bytes a relocation writes,
/// and data the linker may replace stay loads.
#[test]
fn wide_vector_loads_of_uniform_rodata_fold_to_splats() {
    let bytes = |b: &str, n: usize| b.repeat(n);
    let src = format!(
        r#"
decl @ext() import
data @zeros local rodata align 64 = "{z64}"
data @ones hidden rodata align 32 = "{f32}"
data @mixed local rodata align 32 = "{z31}\01"
data @reloc local rodata align 32 = "{z32}" reloc 8 @ext
data @shared export rodata align 32 = "{z32}"
func @f(i64) -> i64 export {{
block0(v0: i64):
  v1 = symbol_addr @zeros
  v2 = load.v256 notrap v1+32
  v3 = load.v512 notrap v1
  v4 = symbol_addr @ones
  v5 = load.v256 notrap v4
  v6 = symbol_addr @mixed
  v7 = load.v256 notrap v6
  v8 = symbol_addr @reloc
  v9 = load.v256 notrap v8
  v10 = symbol_addr @shared
  v11 = load.v256 notrap v10
  v12 = vhalf.lo v3
  v13 = vhalf.hi v12
  v14 = extractlane.i64x2 v13, 1
  v20 = vhalf.hi v2
  v21 = extractlane.i64x2 v20, 0
  v22 = vhalf.hi v5
  v23 = extractlane.i64x2 v22, 1
  v24 = vhalf.hi v7
  v25 = extractlane.i64x2 v24, 1
  v26 = vhalf.lo v11
  v27 = extractlane.i64x2 v26, 0
  v28 = iadd v14, v21
  v29 = iadd v28, v23
  v30 = iadd v29, v25
  v31 = iadd v30, v27
  v32 = iadd v31, v0
  return v32
}}
"#,
        z64 = bytes("\\00", 64),
        f32 = bytes("\\ff", 32),
        z31 = bytes("\\00", 31),
        z32 = bytes("\\00", 32),
    );
    let m = passes(&src, &["instcombine"]);
    let t = text(&m, "f");
    assert_eq!(count(&t, "load"), 3, "{t}");
    assert_eq!(count(&t, "splat.i64x4"), 2, "{t}");
    assert_eq!(count(&t, "splat.i64x8"), 1, "{t}");
    for name in ["@mixed", "@reloc", "@shared"] {
        assert_has(&t, name);
    }
    check_runs(&src, &m, &[("f", vec![Val::i64(5)])]);
}

/// The identities of a 256-bit operation with a `splat` constant hold as
/// those with a 128-bit constant do: `x + 0`, `0 + x`, `x & !0`, `x * 1`
/// and `x | !0` fold. A splat of other lanes folds only where its lane
/// value is the operation's: `x * splat.i64x4 1` multiplies `i32x8` lanes by
/// 1 and 0.
#[test]
fn wide_vector_identities_with_splat_constants() {
    let src = r#"
func @f(i64) -> i64 export {
block0(v0: i64):
  v1 = splat.i64x4 v0
  v2 = iconst.i64 0
  v3 = splat.i64x4 v2
  v4 = viadd.i64x4 v1, v3
  v5 = viadd.i64x4 v3, v4
  v6 = iconst.i32 -1
  v7 = splat.i32x8 v6
  v8 = vband.i64x4 v5, v7
  v9 = iconst.i64 1
  v10 = splat.i64x4 v9
  v11 = vimul.i64x4 v8, v10
  v12 = vimul.i32x8 v11, v10
  v13 = vbor.i64x4 v12, v7
  v14 = vhalf.lo v12
  v15 = extractlane.i64x2 v14, 0
  v16 = vhalf.hi v13
  v17 = extractlane.i64x2 v16, 1
  v18 = iadd v15, v17
  return v18
}
"#;
    let m = passes(src, &["instcombine", "dce"]);
    let t = text(&m, "f");
    assert_not(&t, "viadd");
    assert_not(&t, "vband");
    assert_not(&t, "vbor");
    assert_eq!(count(&t, "vimul"), 1, "{t}");
    assert_has(&t, "vimul.i32x8 v1, v10");
    check_runs(src, &m, &[("f", vec![Val::i64(0x1234_5678_9abc_def1)]), ("f", vec![Val::i64(-3)])]);
}

#[test]
fn large_memmove_becomes_a_copy_only_between_distinct_slots() {
    let src = r#"
func @shift(i8) -> i8 export {
  ss0 = slot 128 align 1
  ss1 = slot 129 align 1
block0(x: i8):
  a = stack_addr ss0
  b = stack_addr ss1
  c = stack_addr ss1+1
  n = iconst.i64 128
  memset a, x, n
  memmove b, a, n
  memmove c, b, n
  v = load.i8 b+128
  return v
}
"#;
    let m = passes(src, &["instcombine"]);
    let t = text(&m, "shift");
    assert_has(&t, "memcpy v2, v1, v4");
    assert_has(&t, "memmove v3, v2, v4");
    let runs = [("shift", vec![Val::i8(42)])];
    check_runs(src, &m, &runs);
    let _ = opt(src, OptLevel::O2, &runs);
}

#[test]
fn dse_keeps_store_read_by_overlapping_memmove() {
    // Regression (fuzz seed 609042): the memmove reads the stored bytes
    // before overwriting part of them.
    let src = r#"
decl @sink_mem(i64, i64) import
func @f(i64) -> i64 export {
  ss0 = slot 24 align 8
block0(v0: i64):
  v1 = stack_addr ss0
  v2 = iconst.i8 204
  v3 = iconst.i64 24
  memset v1, v2, v3
  store v0, v1+8
  v4 = stack_addr ss0+5
  v5 = stack_addr ss0+10
  v6 = iconst.i64 14
  memmove v4, v5, v6
  call @sink_mem(v1, v3)
  return v0
}
"#;
    let m = passes(src, &["dse"]);
    assert_has(&text(&m, "f"), "store v0");
    let _ = opt(src, OptLevel::O2, &[("f", vec![Val::i64(0x1122334455667788)])]);
}

#[test]
fn row_slice_length_folds_and_bounds_check_goes() {
    // let row = &v[i*n..(i+1)*n]; for j in 0..n { row[j] }
    let src = r#"
decl @panic_bounds(i64, i64) import cold noreturn
func @f(i64, i64, i64) -> i64 export {
block0(v0: i64, v1: i64, v2: i64):
  v3 = iconst.i64 1
  v4 = iadd v2, v3
  v5 = imul v4, v1
  v6 = imul v2, v1
  v7 = isub v5, v6
  v8 = iconst.i64 3
  v9 = ishl v6, v8
  v10 = iadd v0, v9
  v11 = iconst.i64 0
  jump block1(v11, v11)
block1(v12: i64, v13: i64):
  v14 = icmp ult v12, v1
  brif v14, block2, block4
block2:
  v15 = icmp ult v12, v7
  brif v15, block3, block5
block3:
  v16 = ishl v12, v8
  v17 = iadd v10, v16
  v18 = load.i64 v17
  v19 = iadd v13, v18
  v20 = iadd v12, v3
  jump block1(v20, v19)
block4:
  return v13
block5: cold
  call @panic_bounds(v12, v7)
  trap 1
}
"#;
    let m = opt(src, OptLevel::O2, &[]);
    let t = text(&m, "f");
    assert_not(&t, "panic_bounds(");
    assert_not(&t, "isub");
}

#[test]
fn sroa_promotes_before_late_escape() {
    // let mut sum = 0; for i in 0..n { sum += i } ; print(&sum)
    let src = r#"
decl @sink_mem(i64, i64) import
func @f(i64, i64) -> i64 export {
  ss0 = slot 8 align 8
block0(v0: i64, v1: i64):
  v2 = stack_addr ss0
  v3 = iconst.i64 0
  brif v1, block5, block6
block5:
  store v3, v2
  jump block1(v3)
block6:
  v20 = iconst.i64 7
  store v20, v2
  jump block1(v3)
block1(v4: i64):
  v5 = icmp ult v4, v0
  brif v5, block2, block3
block2:
  v6 = load.i64 v2
  v7 = iadd v6, v4
  store v7, v2
  v8 = iconst.i64 1
  v9 = iadd v4, v8
  jump block1(v9)
block3:
  v10 = iconst.i64 8
  call @sink_mem(v2, v10)
  v11 = load.i64 v2
  return v11
}
"#;
    let runs = vec![("f", vec![Val::i64(10), Val::i64(0)]), ("f", vec![Val::i64(3), Val::i64(1)]), ("f", vec![Val::i64(0), Val::i64(0)])];
    let m = opt(src, OptLevel::O2, &runs);
    let t = text(&m, "f");
    // The loop body has no memory traffic; one store-back before the call.
    assert_eq!(count(&t, "store"), 1, "{t}");
    assert_eq!(count(&t, "load"), 1, "{t}");
}

#[test]
fn sroa_keeps_fields_in_ssa_across_a_nocapture_call_in_a_loop() {
    // The call may read and write the slot, but it does not keep its
    // address: when the loop accesses the slot enough to outweigh the sync
    // traffic, the fields are stored before the call and loaded after it, and
    // the loop carries them in SSA instead of keeping the whole loop in memory.
    let src = r#"
func @touch(i64) local noinline {
block0(p: i64):
  v = load.i64 notrap p
  one = iconst.i64 1
  n = iadd v, one
  store notrap n, p
  return
}
func @f(i64) -> i64 export {
  ss0 = slot 8 align 8
block0(n: i64):
  p = stack_addr ss0
  z = iconst.i64 0
  store notrap z, p
  jump block1(z)
block1(i: i64):
  c = icmp ult i, n
  brif c, block2, block3
block2:
  cur = load.i64 notrap p
  next = iadd cur, i
  store notrap next, p
  call @touch(p)
  one = iconst.i64 1
  ni = iadd i, one
  jump block1(ni)
block3:
  r = load.i64 notrap p
  return r
}
"#;
    let m = attr_passes(src, &["sroa"]);
    check_runs(src, &m, &[("f", vec![Val::i64(5)])]);
    let t = text(&m, "f");
    let header = block_text(&t, "block1");
    assert_eq!(count(header, ": i64"), 2, "the loop carries the slot value:\n{t}");
    assert_not(block_text(&t, "block3"), "load.i64");
}

#[test]
fn sroa_nocapture_callee_written_bits_preserved_in_i64_and_v128() {
    // Item 1a: partial i32 store -> nocapture callee writes high 32 bits ->
    // partial i32 store -> i64 load must preserve the callee-written high bits.
    let src_i64 = r#"
func @hi(i64) local noinline {
block0(p: i64):
  v = iconst.i32 0x12345678
  store notrap v, p+4
  return
}
func @f() -> i64 export {
  ss0 = slot 8 align 8
block0:
  p = stack_addr ss0
  c1 = iconst.i32 1
  store notrap c1, p
  call @hi(p)
  c9 = iconst.i32 9
  store notrap c9, p
  r = load.i64 notrap p
  return r
}
"#;
    let m = attr_passes(src_i64, &["sroa"]);
    check_runs(src_i64, &m, &[("f", vec![])]);
    let id = m.decls.func_by_name("f").unwrap();
    assert_eq!(run_outcome(&m, id, &[], 100_000).result, Ok(vec![Val::i64(0x1234_5678_0000_0009)]));
    let m_o2 = opt(src_i64, OptLevel::O2, &[("f", vec![])]);
    assert_eq!(run_outcome(&m_o2, id, &[], 100_000).result, Ok(vec![Val::i64(0x1234_5678_0000_0009)]));

    // Item 1b: V128 lane variant: only lane 0 is stored in the caller while
    // the nocapture callee writes lanes 1..3.
    let src_v128 = r#"
func @hi_lanes(i64) local noinline {
block0(p: i64):
  v1 = iconst.i32 0x11111111
  v2 = iconst.i32 0x22222222
  v3 = iconst.i32 0x33333333
  store notrap v1, p+4
  store notrap v2, p+8
  store notrap v3, p+12
  return
}
func @f() -> i64, i64 export {
  ss0 = slot 16 align 16
block0:
  p = stack_addr ss0
  c1 = iconst.i32 1
  store notrap c1, p
  call @hi_lanes(p)
  c9 = iconst.i32 9
  store notrap c9, p
  v = load.v128 notrap p
  lo = extractlane.i64x2 v, 0
  hi = extractlane.i64x2 v, 1
  return lo, hi
}
"#;
    let mv = attr_passes(src_v128, &["sroa"]);
    check_runs(src_v128, &mv, &[("f", vec![])]);
    let idv = mv.decls.func_by_name("f").unwrap();
    let expected = vec![Val::i64(0x1111_1111_0000_0009), Val::i64(0x3333_3333_2222_2222)];
    assert_eq!(run_outcome(&mv, idv, &[], 100_000).result, Ok(expected.clone()));
    let mv_o2 = opt(src_v128, OptLevel::O2, &[("f", vec![])]);
    assert_eq!(run_outcome(&mv_o2, idv, &[], 100_000).result, Ok(expected));
}

#[test]
fn sroa_wide_copy_coalescing_respects_nocapture_clobber_calls() {
    // Item 2a: 4x i64 loads from ss0, then a nocapture call clobbering ss0,
    // then 4x i64 stores into a v256 slot ss1 must not sink the loads past the call.
    let src_sink = r#"
func @clobber(i64) local noinline {
block0(p: i64):
  neg = iconst.i64 -1
  store notrap neg, p
  store notrap neg, p+8
  store notrap neg, p+16
  store notrap neg, p+24
  return
}
func @f() -> i64, i64, i64, i64 export {
  ss0 = slot 32 align 32
  ss1 = slot 32 align 32
block0:
  s = stack_addr ss0
  d = stack_addr ss1
  k1 = iconst.i64 1
  k2 = iconst.i64 2
  k3 = iconst.i64 3
  k4 = iconst.i64 4
  store notrap aligned k1, s
  store notrap aligned k2, s+8
  store notrap aligned k3, s+16
  store notrap aligned k4, s+24
  a0 = load.i64 notrap aligned s
  a1 = load.i64 notrap aligned s+8
  a2 = load.i64 notrap aligned s+16
  a3 = load.i64 notrap aligned s+24
  call @clobber(s)
  store notrap aligned a0, d
  store notrap aligned a1, d+8
  store notrap aligned a2, d+16
  store notrap aligned a3, d+24
  v = load.v256 notrap aligned d
  lo = vhalf.lo v
  hi = vhalf.hi v
  r0 = extractlane.i64x2 lo, 0
  r1 = extractlane.i64x2 lo, 1
  r2 = extractlane.i64x2 hi, 0
  r3 = extractlane.i64x2 hi, 1
  return r0, r1, r2, r3
}
"#;
    let expected = vec![Val::i64(1), Val::i64(2), Val::i64(3), Val::i64(4)];
    let m = attr_passes(src_sink, &["sroa"]);
    check_runs(src_sink, &m, &[("f", vec![])]);
    let id = m.decls.func_by_name("f").unwrap();
    assert_eq!(run_outcome(&m, id, &[], 100_000).result, Ok(expected.clone()));
    let m_o2 = opt(src_sink, OptLevel::O2, &[("f", vec![])]);
    assert_eq!(run_outcome(&m_o2, id, &[], 100_000).result, Ok(expected));

    // Item 2b: live_v256 must be invalidated across a nocapture clobber call.
    let src_live = r#"
func @clobber(i64) local noinline {
block0(p: i64):
  v = iconst.i64 99
  store notrap v, p+8
  return
}
func @f(i64) -> i64, i64, i64, i64 export {
  ss0 = slot 32 align 32
  ss1 = slot 32 align 32
block0(x: i64):
  s = stack_addr ss0
  d = stack_addr ss1
  v0 = splat.i64x4 x
  store notrap aligned v0, s
  call @clobber(s)
  a0 = load.i64 notrap aligned s
  a1 = load.i64 notrap aligned s+8
  a2 = load.i64 notrap aligned s+16
  a3 = load.i64 notrap aligned s+24
  store notrap aligned a0, d
  store notrap aligned a1, d+8
  store notrap aligned a2, d+16
  store notrap aligned a3, d+24
  v = load.v256 notrap aligned d
  lo = vhalf.lo v
  hi = vhalf.hi v
  r0 = extractlane.i64x2 lo, 0
  r1 = extractlane.i64x2 lo, 1
  r2 = extractlane.i64x2 hi, 0
  r3 = extractlane.i64x2 hi, 1
  return r0, r1, r2, r3
}
"#;
    let expected_live = vec![Val::i64(7), Val::i64(99), Val::i64(7), Val::i64(7)];
    let ml = attr_passes(src_live, &["sroa"]);
    check_runs(src_live, &ml, &[("f", vec![Val::i64(7)])]);
    let idl = ml.decls.func_by_name("f").unwrap();
    assert_eq!(run_outcome(&ml, idl, &[Val::i64(7)], 100_000).result, Ok(expected_live.clone()));
    let ml_o2 = opt(src_live, OptLevel::O2, &[("f", vec![Val::i64(7)])]);
    assert_eq!(run_outcome(&ml_o2, idl, &[Val::i64(7)], 100_000).result, Ok(expected_live));

    // Item 2c: slot_only_written_in_entry must not treat a slot clobbered by a
    // nocapture call in a loop as loop-invariant.
    let src_entry = r#"
func @bump(i64) local noinline {
block0(p: i64):
  v = load.i64 notrap p
  one = iconst.i64 1
  n = iadd v, one
  store notrap n, p
  return
}
func @f(i64) -> i64 export {
  ss0 = slot 32 align 32
  ss1 = slot 32 align 32
block0(n: i64):
  s = stack_addr ss0
  d = stack_addr ss1
  z = iconst.i64 0
  v0 = splat.i64x4 z
  store notrap aligned v0, s
  a0 = load.i64 notrap aligned s
  a1 = load.i64 notrap aligned s+8
  a2 = load.i64 notrap aligned s+16
  a3 = load.i64 notrap aligned s+24
  jump block1(z, z)
block1(i: i64, acc: i64):
  c = icmp ult i, n
  brif c, block2, block3
block2:
  call @bump(s)
  store notrap aligned a0, d
  store notrap aligned a1, d+8
  store notrap aligned a2, d+16
  store notrap aligned a3, d+24
  v = load.v256 notrap aligned d
  lo = vhalf.lo v
  x = extractlane.i64x2 lo, 0
  nacc = iadd acc, x
  one = iconst.i64 1
  ni = iadd i, one
  jump block1(ni, nacc)
block3:
  return acc
}
"#;
    let me = attr_passes(src_entry, &["sroa"]);
    check_runs(src_entry, &me, &[("f", vec![Val::i64(4)])]);
    let ide = me.decls.func_by_name("f").unwrap();
    assert_eq!(run_outcome(&me, ide, &[Val::i64(4)], 100_000).result, Ok(vec![Val::i64(0)]));
    let me_o2 = opt(src_entry, OptLevel::O2, &[("f", vec![Val::i64(4)])]);
    assert_eq!(run_outcome(&me_o2, ide, &[Val::i64(4)], 100_000).result, Ok(vec![Val::i64(0)]));
}

#[test]
fn sroa_keeps_declared_alignment_for_nocapture_callee() {
    // Item 3: a slot with align 32 passed to a nocapture callee that may issue
    // aligned 32-byte accesses must keep align 32 even when the caller only
    // accesses it with i64 loads and stores.
    let src = r#"
func @read_aligned_v256(i64) -> i64 local noinline {
block0(p: i64):
  v = load.v256 notrap aligned p
  lo = vhalf.lo v
  r = extractlane.i64x2 lo, 0
  return r
}
func @f(i64) -> i64 export {
  ss0 = slot 32 align 32
block0(x: i64):
  p = stack_addr ss0
  store notrap x, p
  store notrap x, p+8
  store notrap x, p+16
  store notrap x, p+24
  r = call @read_aligned_v256(p)
  return r
}
"#;
    let m = attr_passes(src, &["sroa"]);
    check_runs(src, &m, &[("f", vec![Val::i64(42)])]);
    let id = m.decls.func_by_name("f").unwrap();
    let f = m.body(id).unwrap();
    assert_eq!(f.slots[0].align, 32, "alignment must not shrink for nocapture callee:\n{f}");
    assert_eq!(run_outcome(&m, id, &[Val::i64(42)], 100_000).result, Ok(vec![Val::i64(42)]));
}

#[test]
fn sroa_partial_store_before_reading_nocapture_call_not_zero_seeded() {
    // Item 4: in a loop body that overwrites all bytes of a slot around a
    // reading nocapture call (partial store low -> call -> partial store high),
    // the upward-exposed kill scan must treat the call as a read so the first
    // partial store is not zero-seeded and the prior high 32 bits survive.
    let src_ro = r#"
func @read_both(i64) -> i64 local noinline {
block0(p: i64):
  v = load.i64 notrap p
  return v
}
func @f(i64) -> i64 export {
  ss0 = slot 8 align 8
block0(n: i64):
  p = stack_addr ss0
  init = iconst.i64 0x0000000100000000
  store notrap init, p
  z = iconst.i64 0
  jump block1(z, z)
block1(i: i64, acc: i64):
  c = icmp ult i, n
  brif c, block2, block3
block2:
  lo = trunc.i32 i
  store notrap lo, p
  seen = call @read_both(p)
  one32 = iconst.i32 1
  hi = iadd lo, one32
  store notrap hi, p+4
  nacc = iadd acc, seen
  one = iconst.i64 1
  ni = iadd i, one
  jump block1(ni, nacc)
block3:
  r = load.i64 notrap p
  out = iadd acc, r
  return out
}
"#;
    // Iter 0: store lo=0, read_both sees (1<<32)|0, store hi=1
    // Iter 1: store lo=1, read_both sees (1<<32)|1, store hi=2
    // Iter 2: store lo=2, read_both sees (2<<32)|2, store hi=3
    // Exit:   r = (3<<32)|2
    // Sum:    (1+1+2+3)<<32 + (0+1+2+2) = 0x0000_0007_0000_0005
    let expected_ro = vec![Val::i64(0x0000_0007_0000_0005)];
    let m_ro = attr_passes(src_ro, &["sroa"]);
    check_runs(src_ro, &m_ro, &[("f", vec![Val::i64(3)])]);
    let id_ro = m_ro.decls.func_by_name("f").unwrap();
    assert_eq!(run_outcome(&m_ro, id_ro, &[Val::i64(3)], 100_000).result, Ok(expected_ro.clone()));
    let m_ro_o2 = opt(src_ro, OptLevel::O2, &[("f", vec![Val::i64(3)])]);
    assert_eq!(run_outcome(&m_ro_o2, id_ro, &[Val::i64(3)], 100_000).result, Ok(expected_ro));

    // Same pattern with a writable nocapture callee (reads full i64 and bumps high half).
    let src_rw = r#"
func @bump_hi(i64) -> i64 local noinline {
block0(p: i64):
  v = load.i64 notrap p
  hi = load.i32 notrap p+4
  ten = iconst.i32 10
  nhi = iadd hi, ten
  store notrap nhi, p+4
  return v
}
func @f(i64) -> i64 export {
  ss0 = slot 8 align 8
block0(n: i64):
  p = stack_addr ss0
  init = iconst.i64 0x0000000500000000
  store notrap init, p
  z = iconst.i64 0
  jump block1(z, z)
block1(i: i64, acc: i64):
  c = icmp ult i, n
  brif c, block2, block3
block2:
  lo = trunc.i32 i
  store notrap lo, p
  seen = call @bump_hi(p)
  store notrap lo, p+4
  nacc = iadd acc, seen
  one = iconst.i64 1
  ni = iadd i, one
  jump block1(ni, nacc)
block3:
  r = load.i64 notrap p
  out = iadd acc, r
  return out
}
"#;
    // Iter 0: store lo=0, bump_hi sees (5<<32)|0, then caller stores hi=0
    // Iter 1: store lo=1, bump_hi sees (0<<32)|1, then caller stores hi=1
    // Iter 2: store lo=2, bump_hi sees (1<<32)|2, then caller stores hi=2
    // Exit:   r = (2<<32)|2
    // Sum:    (5+0+1+2)<<32 + (0+1+2+2) = 0x0000_0008_0000_0005
    let expected_rw = vec![Val::i64(0x0000_0008_0000_0005)];
    let m_rw = attr_passes(src_rw, &["sroa"]);
    check_runs(src_rw, &m_rw, &[("f", vec![Val::i64(3)])]);
    let id_rw = m_rw.decls.func_by_name("f").unwrap();
    assert_eq!(run_outcome(&m_rw, id_rw, &[Val::i64(3)], 100_000).result, Ok(expected_rw.clone()));
    let m_rw_o2 = opt(src_rw, OptLevel::O2, &[("f", vec![Val::i64(3)])]);
    assert_eq!(run_outcome(&m_rw_o2, id_rw, &[Val::i64(3)], 100_000).result, Ok(expected_rw));
}

#[test]
fn sroa_nocapture_readonly_skips_reload_and_3byte_field_stays_in_bounds() {
    // A readonly nocapture call stores fields before the call and keeps the
    // SSA value live after it without emitting a redundant reload.
    let src_ro = r#"
func @peek(i64) -> i64 local noinline {
block0(p: i64):
  v = load.i64 notrap p
  return v
}
func @f(i64) -> i64 export {
  ss0 = slot 8 align 8
block0(x: i64):
  p = stack_addr ss0
  store notrap x, p
  a = call @peek(p)
  b = load.i64 notrap p
  r = iadd a, b
  return r
}
"#;
    let m_ro = attr_passes(src_ro, &["sroa"]);
    check_runs(src_ro, &m_ro, &[("f", vec![Val::i64(21)])]);
    let t = text(&m_ro, "f");
    assert_eq!(count(&t, "load.i64"), 0, "readonly nocapture call should not reload:\n{t}");

    // A 3-byte overlapping group in a 3-byte slot passed to a nocapture call
    // must not be rounded up to an out-of-bounds 4-byte sync store/load.
    let src_3b = r#"
func @bump_b2(i64) local noinline {
block0(p: i64):
  b = load.i8 notrap p+2
  one = iconst.i8 1
  nb = iadd b, one
  store notrap nb, p+2
  return
}
func @f() -> i32 export {
  ss0 = slot 3 align 2
block0:
  p = stack_addr ss0
  lo = iconst.i16 0x0201
  hi = iconst.i16 0x0302
  store notrap lo, p
  store notrap hi, p+1
  call @bump_b2(p)
  a = load.i16 notrap p
  b = load.i8 notrap p+2
  au = uext.i32 a
  bu = uext.i32 b
  sh = iconst.i32 16
  bs = ishl bu, sh
  r = bor au, bs
  return r
}
"#;
    let m_3b = attr_passes(src_3b, &["sroa"]);
    check_runs(src_3b, &m_3b, &[("f", vec![])]);
    let id_3b = m_3b.decls.func_by_name("f").unwrap();
    assert_eq!(run_outcome(&m_3b, id_3b, &[], 100_000).result, Ok(vec![Val::i32(0x0004_0201)]));
}

#[test]
fn sroa_store_back_merges_values_from_both_paths() {
    // The slot is written on two paths that join before it escapes, and it is
    // never loaded before: the store-back must see the merged value.
    let src = r#"
decl @sink(i64) import
decl @sink_mem(i64, i64) import
func @f(i64, i64) -> i64 export {
  ss0 = slot 16 align 8
block0(v0: i64, v1: i64):
  v2 = stack_addr ss0
  brif v1, block1, block2
block1:
  store v0, v2
  store v1, v2+8
  jump block3
block2:
  v3 = iconst.i64 42
  store v3, v2
  store v3, v2+8
  jump block3
block3:
  call @sink(v0)
  jump block4
block4:
  v4 = iconst.i64 16
  call @sink_mem(v2, v4)
  return v0
}
"#;
    let runs = vec![("f", vec![Val::i64(5), Val::i64(0)]), ("f", vec![Val::i64(5), Val::i64(9)])];
    let m = passes(src, &["sroa"]);
    let t = text(&m, "f");
    assert_eq!(count(&t, "store"), 2, "{t}");
    check_runs(src, &m, &runs);
    let _ = opt(src, OptLevel::O2, &runs);
}

#[test]
fn sroa_store_back_skips_never_written_fields() {
    // One path writes the slot and never lets it escape; on the other the
    // slot is an out-parameter, still uninitialized when it escapes: no
    // store-back of the (undefined) promoted fields on that edge.
    let src = r#"
decl @fill(i64) import
func @f(i64, i64) -> i64 export {
  ss0 = slot 16 align 8
block0(v0: i64, v1: i64):
  v2 = stack_addr ss0
  brif v1, block1, block2
block1:
  store v0, v2
  store v1, v2+8
  v3 = load.i64 v2+8
  return v3
block2:
  call @fill(v2)
  v4 = load.i64 v2+8
  return v4
}
"#;
    let m = passes(src, &["sroa"]);
    let t = text(&m, "f");
    assert_eq!(count(&t, "store"), 0, "{t}");
}

/// A memory operation whose operand is derived near `i64::MIN` must not
/// overflow the cut positions the memop expansion computes from the slot's
/// accesses: the copied range is far outside them.
#[test]
fn sroa_memop_expand_huge_derived_offset_does_not_overflow() {
    let src = r#"
func @f() -> i64 export {
  ss0 = slot 64 align 8
  ss1 = slot 64 align 8
block0:
  a0 = stack_addr ss0
  a1 = stack_addr ss1
  c = iconst.i64 1
  store c, a0
  min = iconst.i64 -9223372036854775808
  s = iadd a0, min
  k = iconst.i64 64
  memcpy a1, s, k
  r = load.i64 a0
  return r
}
"#;
    let m = passes(src, &["sroa"]);
    let t = text(&m, "f");
    assert_not(&t, "memcpy");
}

/// The same derived-offset overflow through a vector access: the vector
/// cut position is also computed from the access offset and the derived
/// offset of the copy operand.
#[test]
fn sroa_memop_expand_huge_derived_offset_vector_access_does_not_overflow() {
    let src = r#"
func @f(v128) -> v128 export {
  ss0 = slot 64 align 16
  ss1 = slot 64 align 16
block0(v0: v128):
  a0 = stack_addr ss0
  a1 = stack_addr ss1
  store v0, a0
  min = iconst.i64 -9223372036854775808
  s = iadd a0, min
  k = iconst.i64 64
  memcpy a1, s, k
  r = load.v128 a0
  return r
}
"#;
    let m = passes(src, &["sroa"]);
    let t = text(&m, "f");
    assert_not(&t, "memcpy");
}

#[test]
fn overflow_check_on_loop_counter_is_removed() {
    // debug-style `i += 1` with overflow check inside `while i < n`
    let src = r#"
decl @panic_overflow() import cold noreturn
func @f(i64, i32) -> i64, i32 export {
block0(v0: i64, v1: i32):
  v2 = iconst.i64 0
  v20 = iconst.i32 0
  jump block1(v2, v20)
block1(v3: i64, v21: i32):
  v4 = icmp ult v3, v0
  brif v4, block2, block4
block2:
  v5 = iconst.i64 1
  v6, v7 = uadd_overflow v3, v5
  brif v7, block5, block3
block3:
  v22 = iconst.i32 100
  v23 = icmp slt v21, v22
  v24 = iconst.i32 1
  v25, v26 = sadd_overflow v21, v24
  v27 = select v23, v25, v21
  v28 = select v23, v26, v26
  brif v28, block5, block6
block6:
  jump block1(v6, v27)
block4:
  return v3, v21
block5: cold
  call @panic_overflow()
  trap 1
}
"#;
    let m = opt(src, OptLevel::O2, &[("f", vec![Val::i64(5), Val::i32(0)]), ("f", vec![Val::i64(1000), Val::i32(0)])]);
    let t = text(&m, "f");
    assert_not(&t, "uadd_overflow");
    // The signed counter is not guarded on every path: its check stays.
    assert_has(&t, "sadd_overflow");
}

/// `len.checked_mul(16)`, `Layout::array::<T>(len)`: an unsigned
/// multiplication by a power of two with its overflow flag is a shift and
/// a test of the bits that leave at the top.
#[test]
fn overflow_checked_multiplication_by_a_power_of_two_is_a_shift() {
    let src = r#"
func @f(i64, i32) -> i64, i8, i32, i8, i64, i8, i64, i8 export {
block0(v0: i64, v1: i32):
  v2 = iconst.i64 16
  v3, v4 = umul_overflow v0, v2
  v5 = iconst.i32 8
  v6, v7 = umul_overflow v5, v1
  v8 = iconst.i64 24
  v9, v10 = umul_overflow v0, v8
  v11, v12 = smul_overflow v0, v2
  return v3, v4, v6, v7, v9, v10, v11, v12
}
"#;
    let w = |x: u32| Val::new(forge_ir::Type::I32, x as u128);
    let runs: Vec<_> = [0u64, 1, 5, (1 << 60) - 1, 1 << 60, u64::MAX / 16, u64::MAX / 16 + 1, u64::MAX, u64::MAX / 24, u64::MAX / 24 + 1, 1 << 63]
        .iter()
        .flat_map(|&a| [0u32, 3, (1 << 29) - 1, 1 << 29, u32::MAX].map(move |b| ("f", vec![Val::u64(a), w(b)])))
        .collect();
    let m = passes(src, &["instcombine", "dce"]);
    let t = text(&m, "f");
    check_runs(src, &m, &runs);
    // The two unsigned ones by 16 and 8; 24 and the signed one stay.
    assert_eq!(count(&t, "umul_overflow"), 1, "{t}");
    assert_eq!(count(&t, "smul_overflow"), 1, "{t}");
    assert_eq!(count(&t, "ishl"), 2, "{t}");
    assert_eq!(count(&t, "ushr"), 2, "{t}");
    opt(src, OptLevel::O3, &runs);
}

#[test]
fn overflow_facts_respect_signedness_and_strictness() {
    // x <s 5 says nothing about unsigned overflow of x + 1 (x = -1);
    // x <=u y says nothing about x + 1 (x = y = MAX).
    let src = r#"
decl @sink(i64) import
func @f(i64, i64) -> i64 export {
block0(v0: i64, v1: i64):
  v2 = iconst.i64 5
  v3 = icmp slt v0, v2
  brif v3, block1, block2
block1:
  v4 = iconst.i64 1
  v5, v6 = uadd_overflow v0, v4
  v7 = uext.i64 v6
  call @sink(v7)
  v8 = icmp ule v0, v1
  brif v8, block3, block2
block3:
  v9, v10 = uadd_overflow v0, v4
  v11 = uext.i64 v10
  call @sink(v11)
  v12, v13 = sadd_overflow v0, v4
  v14 = uext.i64 v13
  call @sink(v14)
  jump block2
block2:
  return v0
}
"#;
    let runs = vec![
        ("f", vec![Val::i64(-1), Val::i64(-1)]),
        ("f", vec![Val::i64(i64::MAX), Val::i64(-1)]),
        ("f", vec![Val::i64(3), Val::i64(4)]),
    ];
    let m = passes(src, &["cse", "dce"]);
    check_runs(src, &m, &runs);
    let _ = opt(src, OptLevel::O2, &runs);
}

// ------------------------------------------------------------------ vectors

#[test]
fn vector_constant_folding() {
    // Every vector op on constants folds; the result is a scalar constant.
    let src = r#"
func @v() -> i64, f64, i32, i64, i32 export {
block0:
  v0 = iconst.i64 10
  v1 = fconst.f64 0x4008000000000000
  v2 = splat.i64x2 v0
  v3 = vconst 0x5, 0xfffffffffffffffd
  v4 = viadd.i64x2 v2, v3
  v5 = extractlane.i64x2 v4, 1
  v6 = splat.f64x2 v1
  v7 = vfmul.f64x2 v6, v6
  v8 = insertlane.f64x2 v7, v1, 0
  v9 = vreduce_fadd.f64x2 v8
  v10 = vconst 0x200000001, 0x400000003
  v11 = vicmp.i32x4 ugt v10, v10
  v12 = vbnot.i32x4 v11
  v13 = vselect v12, v10, v11
  v14 = shuffle v13, v13, [12, 13, 14, 15, 8, 9, 10, 11, 4, 5, 6, 7, 0, 1, 2, 3]
  v15 = vreduce_umax.i32x4 v14
  v16 = extractlane.i32x4 v14, 0
  v17 = vstof.f64x2 v4
  v18 = vftos_sat.i64x2 v17
  v19 = vreduce_iadd.i64x2 v18
  v20 = vfcmp.f64x2 lt v6, v7
  return v5, v9, v16, v19, v15
}
"#;
    let m = opt(src, OptLevel::O2, &[("v", vec![])]);
    let t = text(&m, "v");
    for op in ["splat", "vconst", "extractlane", "insertlane", "vreduce", "shuffle", "vselect", "vicmp", "vfmul", "viadd"] {
        assert_not(&t, op);
    }
}

#[test]
fn vector_identities() {
    let src = r#"
func @v(i64, f64, v128, v128) -> i64, f64, i64, v128, v128, v128, i64 export {
block0(v0: i64, v1: f64, v2: v128, v3: v128):
  v4 = splat.i64x2 v0
  v5 = extractlane.i64x2 v4, 1
  v6 = insertlane.f64x2 v2, v1, 1
  v7 = extractlane.f64x2 v6, 1
  v8 = extractlane.i64x2 v6, 0
  v9 = vconst 0x0, 0x0
  v10 = viadd.i32x4 v3, v9
  v11 = vbxor.i64x2 v2, v2
  v12 = vconst 0xffffffffffffffff, 0xffffffffffffffff
  v13 = vselect v12, v10, v11
  v14 = shuffle v2, v3, [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15]
  v15 = shuffle v2, v3, [16, 17, 18, 19, 20, 21, 22, 23, 8, 9, 10, 11, 12, 13, 14, 15]
  v16 = extractlane.i64x2 v15, 0
  return v5, v7, v8, v13, v14, v11, v16
}
"#;
    let args = vec![Val::i64(7), Val::f64(2.5), Val::new(forge_ir::Type::V128, 0x1111_2222_3333_4444_5555_6666_7777_8888), Val::new(forge_ir::Type::V128, 0x9999)];
    let m = opt(src, OptLevel::O2, &[("v", args)]);
    let t = text(&m, "v");
    assert_not(&t, "splat");
    assert_not(&t, "insertlane");
    assert_not(&t, "viadd");
    assert_not(&t, "vselect");
    assert_not(&t, "shuffle");
    assert_not(&t, "vbxor");
    // extractlane(v15, 0) reads bytes 16..24 = lane 0 of v3.
    assert_has(&t, "extractlane.i64x2 v3, 0");
}

// ------------------------------------------------------- loop vectorizer

/// Runs `drive(args)` before/after for every argument tuple.
fn check_all(src: &str, m: &Module, func: &str, cases: &[Vec<Val>]) {
    let runs: Vec<(&str, Vec<Val>)> = cases.iter().map(|a| (func, a.clone())).collect();
    check_runs(src, m, &runs);
}

/// Trip counts around the vector width (VF = 2, 4, 16; UF = 2) and offsets
/// (in elements) of the two pointers, overlapping in both directions.
fn trip_offset_cases(max_off: i64) -> Vec<Vec<Val>> {
    let mut v = Vec::new();
    for n in [0i64, 1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 65, 100] {
        for (a, b) in [(0, 200), (200, 0), (0, 0), (10, 11), (11, 10), (10, 13), (13, 10), (10, 30), (30, 10), (0, 1), (1, 0)] {
            if a.max(b) + n <= max_off {
                v.push(vec![Val::i64(n), Val::i64(a), Val::i64(b)]);
            }
        }
    }
    v
}

/// The matmul inner loop as emitted by the frontend + scalar pipeline:
/// `c[j] += aik * b[j]`, plus a driver that lays out `c` and `b` in one
/// buffer at the given element offsets.
const MATMUL_LOOP: &str = r#"
decl @malloc(i64) -> i64 import

func @kern(i64, i64, f64, i64) local {
block0(v0: i64, v1: i64, v2: f64, v3: i64):
  v4 = iconst.i64 0
  v5 = iconst.i64 1
  v6 = iconst.i64 3
  jump block1(v4)
block1(v10: i64):
  v11 = icmp ult v10, v3
  brif v11, block2, block3
block2:
  v12 = iadd v5, v10
  v13 = ishl v10, v6
  v14 = iadd v1, v13
  v15 = load.f64 notrap v14
  v16 = fmul v2, v15
  v17 = iadd v0, v13
  v18 = load.f64 notrap v17
  v19 = fadd v18, v16
  store notrap v19, v17
  jump block1(v12)
block3:
  return
}

func @drive(i64, i64, i64) -> i64 export {
block0(v0: i64, v1: i64, v2: i64):
  v3 = iconst.i64 4096
  v4 = call @malloc(v3)
  v5 = iconst.i64 0
  v6 = iconst.i64 1
  v7 = iconst.i64 3
  v8 = iconst.i64 512
  v9 = fconst.f64 0x3fe0000000000000
  jump block1(v5)
block1(v10: i64):
  v11 = icmp ult v10, v8
  brif v11, block2, block3
block2:
  v12 = ishl v10, v7
  v13 = iadd v4, v12
  v14 = utof.f64 v10
  v15 = fmul v14, v9
  store v15, v13
  v16 = iadd v10, v6
  jump block1(v16)
block3:
  v20 = ishl v1, v7
  v21 = iadd v4, v20
  v22 = ishl v2, v7
  v23 = iadd v4, v22
  v24 = fconst.f64 0x3ff8000000000000
  call @kern(v21, v23, v24, v0)
  return v4
}
"#;

#[test]
fn loop_vectorize_matmul_inner_loop() {
    let m = passes(MATMUL_LOOP, &["loop_vectorize"]);
    let t = text(&m, "kern");
    assert_has(&t, "load.v128 notrap");
    assert_has(&t, "vfmul.f64x2");
    assert_has(&t, "vfadd.f64x2");
    assert_has(&t, "store notrap");
    assert_has(&t, "splat.f64x2 v2");
    // Interleaved by 2: offsets 0 and 16.
    assert_has(&t, "+16");
    // The driver's init loop (utof of the induction) is vectorized too.
    assert_has(&text(&m, "drive"), "vutof.f64x2");
    check_all(MATMUL_LOOP, &m, "drive", &trip_offset_cases(500));
    // Full pipeline with the vectorizer.
    for level in [OptLevel::O2, OptLevel::O3] {
        let orig = parse(MATMUL_LOOP);
        let mut m = orig.clone();
        optimize_module(&mut m, level);
        verify_module(&m).unwrap_or_else(|e| panic!("{e}\n{m}"));
        let t = text(&m, "drive");
        assert_has(&t, "vfmul.f64x2");
        check_all(MATMUL_LOOP, &m, "drive", &trip_offset_cases(500));
    }
}

/// Driver shared by the integer kernels: a 4 KiB buffer filled with
/// pseudo-random bytes, `kern(buf + a*ESZ, buf + b*ESZ, n)`, result returned.
fn int_driver(kern: &str, esz_log: u32, ret: &str) -> String {
    format!(
        r#"
decl @malloc(i64) -> i64 import
{kern}
func @drive(i64, i64, i64) -> {ret} export {{
block0(v0: i64, v1: i64, v2: i64):
  v3 = iconst.i64 4096
  v4 = call @malloc(v3)
  v5 = iconst.i64 0
  v6 = iconst.i64 1
  v7 = iconst.i64 {esz_log}
  v8 = iconst.i64 512
  v9 = iconst.i64 -7046029254386353131
  v30 = iconst.i64 29
  jump block1(v5)
block1(v10: i64):
  v11 = icmp ult v10, v8
  brif v11, block2, block3
block2:
  v12 = iconst.i64 3
  v13 = ishl v10, v12
  v14 = iadd v4, v13
  v15 = iadd v10, v6
  v16 = imul v15, v9
  v17 = ushr v16, v30
  v18 = bxor v16, v17
  store v18, v14
  jump block1(v15)
block3:
  v20 = ishl v1, v7
  v21 = iadd v4, v20
  v22 = ishl v2, v7
  v23 = iadd v4, v22
  v24 = call @kern(v21, v23, v0)
  return v24
}}
"#
    )
}

#[track_caller]
fn check_vectorized(src: &str, expect: &[&str], cases: &[Vec<Val>]) -> Module {
    let m = passes(src, &["loop_vectorize"]);
    let t = text(&m, "kern");
    for e in expect {
        assert_has(&t, e);
    }
    check_all(src, &m, "drive", cases);
    // And through the whole pipeline.
    for level in [OptLevel::O2, OptLevel::O3] {
        let mut o = parse(src);
        optimize_module(&mut o, level);
        verify_module(&o).unwrap_or_else(|e| panic!("{e}\n{o}"));
        check_all(src, &o, "drive", cases);
    }
    m
}

#[test]
fn loop_vectorize_int_reductions() {
    // s = sum(a[i]) (wrapping), mn = smin(a[i]), mx = umax(a[i]), d = d - a[i];
    // also b[i] = a[i] ^ 5 in the same loop.
    let kern = r#"
func @kern(i64, i64, i64) -> i32 local {
block0(v0: i64, v1: i64, v2: i64):
  v3 = iconst.i64 0
  v4 = iconst.i32 7
  v5 = iconst.i32 2147483647
  v6 = iconst.i32 0
  v7 = iconst.i32 100
  jump block1(v3, v4, v5, v6, v7)
block1(v10: i64, v11: i32, v12: i32, v13: i32, v14: i32):
  v15 = icmp slt v10, v2
  brif v15, block2, block3
block2:
  v16 = iconst.i64 2
  v17 = ishl v10, v16
  v18 = iadd v0, v17
  v19 = load.i32 v18
  v20 = iadd v11, v19
  v21 = smin v19, v12
  v22 = umax v13, v19
  v23 = isub v14, v19
  v24 = iconst.i32 5
  v25 = bxor v19, v24
  v26 = iadd v1, v17
  store v25, v26
  v27 = iconst.i64 1
  v28 = iadd v10, v27
  jump block1(v28, v20, v21, v22, v23)
block3:
  v30 = bxor v11, v12
  v31 = imul v13, v14
  v32 = iadd v30, v31
  return v32
}
"#;
    let src = int_driver(kern, 2, "i32");
    check_vectorized(&src, &["vreduce_iadd.i32x4", "vreduce_smin.i32x4", "vreduce_umax.i32x4", "visub.i32x4", "vbxor.i32x4"], &trip_offset_cases(900));
}

#[test]
fn loop_vectorize_bytes_and_select() {
    // b[i] = max(a[i] + 3, 10) as bytes (i8x16), via icmp + select.
    let kern = r#"
func @kern(i64, i64, i64) -> i64 local {
block0(v0: i64, v1: i64, v2: i64):
  v3 = iconst.i64 0
  jump block1(v3)
block1(v10: i64):
  v11 = icmp ult v10, v2
  brif v11, block2, block3(v10)
block2:
  v12 = iadd v0, v10
  v13 = load.i8 notrap v12
  v14 = iconst.i8 3
  v15 = iadd v13, v14
  v16 = iconst.i8 10
  v17 = icmp sgt v15, v16
  v18 = select v17, v15, v16
  v19 = iadd v1, v10
  store notrap v18, v19
  v20 = iconst.i64 1
  v21 = iadd v10, v20
  jump block1(v21)
block3(v30: i64):
  return v30
}
"#;
    let src = int_driver(kern, 0, "i64");
    check_vectorized(&src, &["load.v128", "viadd.i8x16", "vicmp.i8x16 sgt", "vselect"], &trip_offset_cases(4000));
}

#[test]
fn loop_vectorize_clones_both_results_of_an_invariant_overflow_check() {
    // b[i] = a[i] + (n as u8).saturating_sub(5), the saturating subtraction
    // computed in the loop as `usub_overflow` + `select` on its flag.
    let kern = r#"
func @kern(i64, i64, i64) -> i64 local {
block0(v0: i64, v1: i64, v2: i64):
  v3 = iconst.i64 0
  jump block1(v3)
block1(v10: i64):
  v11 = icmp ult v10, v2
  brif v11, block2, block3(v10)
block2:
  v12 = iadd v0, v10
  v13 = load.i8 notrap v12
  v14 = trunc.i8 v2
  v15 = iconst.i8 5
  v16, v17 = usub_overflow v14, v15
  v18 = iconst.i8 0
  v19 = select v17, v18, v16
  v20 = iadd v13, v19
  v21 = iadd v1, v10
  store notrap v20, v21
  v22 = iconst.i64 1
  v23 = iadd v10, v22
  jump block1(v23)
block3(v30: i64):
  return v30
}
"#;
    let src = int_driver(kern, 0, "i64");
    check_vectorized(&src, &["viadd.i8x16"], &trip_offset_cases(4000));
}

#[test]
fn loop_vectorize_pointer_induction_and_iv_data() {
    // for (p, q) in zip(src, dst): *q = (*p as f64 bits) ... with pointer IVs
    // `p != end` (step 8), and dst2[i] = i * 3 (induction used as data).
    let kern = r#"
func @kern(i64, i64, i64) -> i64 local {
block0(v0: i64, v1: i64, v2: i64):
  v3 = iconst.i64 3
  v4 = ishl v2, v3
  v5 = iadd v0, v4
  v6 = iconst.i64 0
  jump block1(v0, v1, v6)
block1(v10: i64, v11: i64, v12: i64):
  v13 = icmp eq v10, v5
  brif v13, block3, block2
block2:
  v14 = load.i64 notrap v10
  v15 = iconst.i64 3
  v16 = imul v12, v15
  v17 = iadd v14, v16
  store notrap v17, v11
  v18 = iconst.i64 8
  v19 = iadd v10, v18
  v20 = iadd v11, v18
  v21 = iconst.i64 1
  v22 = iadd v12, v21
  jump block1(v19, v20, v22)
block3:
  return v12
}
"#;
    let src = int_driver(kern, 3, "i64");
    check_vectorized(&src, &["load.v128 notrap", "viadd.i64x2"], &trip_offset_cases(500));
}

#[test]
fn loop_vectorize_rejects_float_reductions() {
    // s += a[i] (f64): sequential order must be kept.
    let src = r#"
func @kern(i64, i64) -> f64 export {
block0(v0: i64, v1: i64):
  v2 = iconst.i64 0
  v3 = fconst.f64 0x0
  jump block1(v2, v3)
block1(v10: i64, v11: f64):
  v12 = icmp ult v10, v1
  brif v12, block2, block3
block2:
  v13 = iconst.i64 3
  v14 = ishl v10, v13
  v15 = iadd v0, v14
  v16 = load.f64 v15
  v17 = fadd v11, v16
  v18 = iconst.i64 1
  v19 = iadd v10, v18
  jump block1(v19, v17)
block3:
  return v11
}
"#;
    let m = passes(src, &["loop_vectorize"]);
    assert_not(&text(&m, "kern"), "v128");
}

#[test]
fn loop_vectorize_recurrence_falls_back() {
    // a[i+1] = a[i] + 1 through two pointers into the same buffer: the
    // runtime check sends overlapping calls to the scalar loop.
    let kern = r#"
func @kern(i64, i64, i64) -> i64 local {
block0(v0: i64, v1: i64, v2: i64):
  v3 = iconst.i64 0
  jump block1(v3)
block1(v10: i64):
  v11 = icmp ne v10, v2
  brif v11, block2, block3
block2:
  v12 = iconst.i64 3
  v13 = ishl v10, v12
  v14 = iadd v0, v13
  v15 = load.i64 v14
  v16 = iconst.i64 1
  v17 = iadd v15, v16
  v18 = iadd v1, v13
  store v17, v18
  v19 = iadd v10, v16
  jump block1(v19)
block3:
  return v10
}
"#;
    let src = int_driver(kern, 3, "i64");
    check_vectorized(&src, &["load.v128", "viadd.i64x2"], &trip_offset_cases(500));
}

// ------------------------------------------------------------------- SLP

/// `p[0..2] = a[0..2] * k + b[0..2]` (f64) as straight-line code, in two
/// orders: grouped (all loads first) and interleaved (lane 0 stored before
/// lane 1 is loaded, so the vector load moves above a store).
fn slp_pair_src(interleaved: bool) -> String {
    let body = if interleaved {
        r#"
  v10 = load.f64 v1
  v11 = fmul v10, v3
  v12 = load.f64 v2
  v13 = fadd v11, v12
  store v13, v0
  v14 = load.f64 v1+8
  v15 = fmul v14, v3
  v16 = load.f64 v2+8
  v17 = fadd v15, v16
  store v17, v0+8"#
    } else {
        r#"
  v10 = load.f64 v1
  v14 = load.f64 v1+8
  v12 = load.f64 v2
  v16 = load.f64 v2+8
  v11 = fmul v10, v3
  v15 = fmul v14, v3
  v13 = fadd v11, v12
  v17 = fadd v15, v16
  store v13, v0
  store v17, v0+8"#
    };
    format!(
        r#"
decl @malloc(i64) -> i64 import

func @kern(i64, i64, i64, f64) -> f64 local {{
block0(v0: i64, v1: i64, v2: i64, v3: f64):{body}
  v18 = fsub v13, v17
  return v18
}}

func @drive(i64, i64, i64) -> f64 export {{
block0(v0: i64, v1: i64, v2: i64):
  v3 = iconst.i64 512
  v4 = call @malloc(v3)
  v5 = iconst.i64 0
  v6 = iconst.i64 1
  v7 = iconst.i64 3
  v8 = iconst.i64 64
  jump block1(v5)
block1(v10: i64):
  v11 = icmp ult v10, v8
  brif v11, block2, block3
block2:
  v12 = ishl v10, v7
  v13 = iadd v4, v12
  v14 = imul v10, v10
  v15 = utof.f64 v14
  store v15, v13
  v16 = iadd v10, v6
  jump block1(v16)
block3:
  v20 = ishl v0, v7
  v21 = iadd v4, v20
  v22 = ishl v1, v7
  v23 = iadd v4, v22
  v24 = ishl v2, v7
  v25 = iadd v4, v24
  v26 = fconst.f64 0x3ff8000000000000
  v27 = call @kern(v21, v23, v25, v26)
  return v27
}}
"#
    )
}

fn slp_offset_cases() -> Vec<Vec<Val>> {
    let mut v = Vec::new();
    for p in 0..6i64 {
        for a in 0..6i64 {
            for b in [0i64, 3, 10] {
                v.push(vec![Val::i64(p + 10), Val::i64(a + 10), Val::i64(b + 10)]);
            }
        }
    }
    v.push(vec![Val::i64(1), Val::i64(20), Val::i64(40)]);
    v
}

#[test]
fn slp_store_pairs() {
    for interleaved in [false, true] {
        let src = slp_pair_src(interleaved);
        let m = passes(&src, &["slp", "dce"]);
        let t = text(&m, "kern");
        if interleaved {
            // The lane-1 load cannot move above the lane-0 store (may alias):
            // stays scalar.
            assert_not(&t, "vfmul");
        } else {
            assert_has(&t, "load.v128 v1");
            assert_has(&t, "vfmul.f64x2");
            assert_has(&t, "vfadd.f64x2");
            assert_has(&t, "store v");
            // The scalar results are still needed by the fsub: extracts.
            assert_has(&t, "extractlane.f64x2");
        }
        check_all(&src, &m, "drive", &slp_offset_cases());
            for level in [OptLevel::O2, OptLevel::O3] {
            let mut o = parse(&src);
            optimize_module(&mut o, level);
            verify_module(&o).unwrap_or_else(|e| panic!("{e}\n{o}"));
            check_all(&src, &o, "drive", &slp_offset_cases());
        }
    }
}

#[test]
fn slp_requires_access_guarantees_on_every_lane() {
    let src = slp_pair_src(false)
        .replace("load.f64 v1\n", "load.f64 notrap readonly v1\n")
        .replace("load.f64 v1+8", "load.f64 readonly scoped v1+8")
        .replace("store v13, v0", "store notrap v13, v0");
    let m = passes(&src, &["slp", "dce"]);
    let t = text(&m, "kern");
    assert_has(&t, "load.v128 v1");
    assert_has(&t, "store v");
    assert_not(&t, "notrap");
    assert_not(&t, "readonly");
}

#[test]
fn slp_i32_quads_and_aliasing_store_between() {
    // q[0..4] = (a[0..4] ^ 7) + c; a store to r[0] between the loads may
    // alias a[2]: the vector load would move above it, so no packing when
    // r is not provably distinct; runs check both outcomes.
    let src = r#"
decl @malloc(i64) -> i64 import

func @kern(i64, i64, i64, i32) local {
block0(v0: i64, v1: i64, v2: i64, v3: i32):
  v4 = iconst.i32 7
  v10 = load.i32 v1
  v11 = load.i32 v1+4
  v12 = load.i32 v1+8
  v13 = load.i32 v1+12
  v20 = bxor v10, v4
  v21 = bxor v11, v4
  v22 = bxor v12, v4
  v23 = bxor v13, v4
  v30 = iadd v20, v3
  v31 = iadd v21, v3
  v32 = iadd v22, v3
  v33 = iadd v23, v3
  store v30, v0
  store v31, v0+4
  store v32, v0+8
  store v33, v0+12
  return
}

func @kern2(i64, i64, i64, i32) local {
block0(v0: i64, v1: i64, v2: i64, v3: i32):
  v4 = iconst.i32 7
  v10 = load.i32 v1
  v11 = load.i32 v1+4
  store v3, v2
  v12 = load.i32 v1+8
  v13 = load.i32 v1+12
  v20 = bxor v10, v4
  v21 = bxor v11, v4
  v22 = bxor v12, v4
  v23 = bxor v13, v4
  store v20, v0
  store v21, v0+4
  store v22, v0+8
  store v23, v0+12
  return
}

func @drive(i64, i64, i64) -> i64 export {
block0(v0: i64, v1: i64, v2: i64):
  v3 = iconst.i64 512
  v4 = call @malloc(v3)
  v5 = iconst.i64 0
  v6 = iconst.i64 1
  v7 = iconst.i64 2
  v8 = iconst.i64 128
  jump block1(v5)
block1(v10: i64):
  v11 = icmp ult v10, v8
  brif v11, block2, block3
block2:
  v12 = ishl v10, v7
  v13 = iadd v4, v12
  v14 = imul v10, v10
  v15 = trunc.i32 v14
  store v15, v13
  v16 = iadd v10, v6
  jump block1(v16)
block3:
  v20 = ishl v0, v7
  v21 = iadd v4, v20
  v22 = ishl v1, v7
  v23 = iadd v4, v22
  v24 = ishl v2, v7
  v25 = iadd v4, v24
  v26 = iconst.i32 1000
  call @kern(v21, v23, v25, v26)
  call @kern2(v23, v25, v21, v26)
  return v4
}
"#;
    let m = passes(src, &["slp", "dce"]);
    let t = text(&m, "kern");
    assert_has(&t, "vbxor.i32x4");
    assert_has(&t, "viadd.i32x4");
    assert_has(&t, "splat.i32x4 v3");
    assert_not(&t, "extractlane");
    assert_not(&text(&m, "kern2"), "load.v128");
    check_all(src, &m, "drive", &slp_offset_cases());
}

#[test]
fn slp_does_not_move_a_load_above_an_atomic_store() {
    // The atomic store writes p+4 between the scalar loads, so packing them
    // into one vector load would move it above the store. p is a private
    // stack slot, which must not make the atomic look like a call that
    // cannot touch it.
    let src = r#"
func @f(i32) -> i32, i32, i32, i32 export {
  ss0 = slot 16 align 16
  ss1 = slot 16 align 16
block0(c: i32):
  p = stack_addr ss0
  q = stack_addr ss1
  one = iconst.i32 1
  two = iconst.i32 2
  three = iconst.i32 3
  four = iconst.i32 4
  four64 = iconst.i64 4
  seven = iconst.i32 7
  store one, p
  store two, p+4
  store three, p+8
  store four, p+12
  p4 = iadd p, four64
  x0 = load.i32 p
  atomic_store relaxed seven, p4
  x1 = load.i32 p+4
  x2 = load.i32 p+8
  x3 = load.i32 p+12
  y0 = iadd x0, c
  y1 = iadd x1, c
  y2 = iadd x2, c
  y3 = iadd x3, c
  store y0, q
  store y1, q+4
  store y2, q+8
  store y3, q+12
  return y0, y1, y2, y3
}
"#;
    let m = passes(src, &["slp", "dce"]);
    assert_has(&text(&m, "f"), "atomic_store");
    check_all(src, &m, "f", &[vec![Val::i32(10)]]);
}

#[test]
fn slp_does_not_sink_a_store_below_a_relaxed_atomic_load() {
    // A relaxed atomic_load is not a sync barrier, yet it can still read a
    // private stack slot. Treating non-call opaque memory ops as calls would
    // let SLP sink the packed store past the atomic_load.
    let src = r#"
func @f(i32) -> i32 export {
  ss0 = slot 16 align 16
  ss1 = slot 16 align 16
block0(c: i32):
  p = stack_addr ss0
  q = stack_addr ss1
  zero = iconst.i32 0
  one = iconst.i32 1
  two = iconst.i32 2
  three = iconst.i32 3
  four = iconst.i32 4
  four64 = iconst.i64 4
  store one, p
  store two, p+4
  store three, p+8
  store four, p+12
  store zero, q
  store zero, q+4
  store zero, q+8
  store zero, q+12
  x0 = load.i32 p
  x1 = load.i32 p+4
  x2 = load.i32 p+8
  x3 = load.i32 p+12
  y0 = iadd x0, c
  y1 = iadd x1, c
  y2 = iadd x2, c
  y3 = iadd x3, c
  q4 = iadd q, four64
  store y0, q
  store y1, q+4
  r = atomic_load.i32 relaxed q4
  store y2, q+8
  store y3, q+12
  return r
}
"#;
    let m = passes(src, &["slp", "dce"]);
    assert_has(&text(&m, "f"), "atomic_load");
    check_all(src, &m, "f", &[vec![Val::i32(10)]]);
}

#[test]
fn slp_does_not_sink_a_store_below_a_memcpy() {
    // memcpy reads a private stack slot, so SLP must not treat it like a call
    // that cannot touch non-escaping stack slots and sink packed stores past it.
    let src = r#"
func @f(i32) -> i32, i32 export {
  ss0 = slot 16 align 16
  ss1 = slot 16 align 16
  ss2 = slot 16 align 16
block0(c: i32):
  p = stack_addr ss0
  q = stack_addr ss1
  dst = stack_addr ss2
  zero = iconst.i32 0
  one = iconst.i32 1
  two = iconst.i32 2
  three = iconst.i32 3
  four = iconst.i32 4
  n = iconst.i64 16
  store one, p
  store two, p+4
  store three, p+8
  store four, p+12
  store zero, q
  store zero, q+4
  store zero, q+8
  store zero, q+12
  x0 = load.i32 p
  x1 = load.i32 p+4
  x2 = load.i32 p+8
  x3 = load.i32 p+12
  y0 = iadd x0, c
  y1 = iadd x1, c
  y2 = iadd x2, c
  y3 = iadd x3, c
  store y0, q
  store y1, q+4
  memcpy dst, q, n
  store y2, q+8
  store y3, q+12
  r0 = load.i32 dst
  r1 = load.i32 dst+4
  return r0, r1
}
"#;
    let m = passes(src, &["slp", "dce"]);
    assert_has(&text(&m, "f"), "memcpy");
    check_all(src, &m, "f", &[vec![Val::i32(10)]]);
}

/// An n-body-like time loop whose state lives in loop-carried params:
/// positions (x, y, z) as i64 bits, velocities as f64, one pairwise force.
const SLP_LOOP: &str = r#"
func @sim(i64, f64, f64, f64, f64) -> f64 export {
block0(v0: i64, v1: f64, v2: f64, v3: f64, v4: f64):
  v5 = iconst.i64 0
  v6 = bitcast.i64 v1
  v7 = bitcast.i64 v2
  v8 = fconst.f64 0x3ff0000000000000
  v9 = fconst.f64 0x0
  jump block1(v5, v6, v7, v9, v3, v4, v8, v9)
block1(v10: i64, v11: i64, v12: i64, v13: f64, v14: f64, v15: f64, v16: f64, v17: f64):
  v18 = icmp ult v10, v0
  brif v18, block2, block3
block2:
  v20 = fconst.f64 0x3f847ae147ae147b
  v21 = bitcast.f64 v11
  v22 = bitcast.f64 v12
  v23 = fsub v21, v16
  v24 = fsub v22, v17
  v25 = fmul v23, v23
  v26 = fmul v24, v24
  v27 = fadd v25, v26
  v28 = sqrt.f64 v27
  v29 = fadd v28, v8
  v30 = fdiv v20, v29
  v31 = fmul v23, v30
  v32 = fmul v24, v30
  v33 = fsub v14, v31
  v34 = fsub v15, v32
  v35 = fmul v20, v33
  v36 = fmul v20, v34
  v37 = fadd v21, v35
  v38 = fadd v22, v36
  v39 = bitcast.i64 v37
  v40 = bitcast.i64 v38
  v41 = fadd v13, v29
  v42 = iconst.i64 1
  v43 = iadd v10, v42
  jump block1(v43, v39, v40, v41, v33, v34, v16, v17)
block3:
  v50 = bitcast.f64 v11
  v51 = fmul v50, v14
  v52 = fadd v51, v13
  v53 = bitcast.f64 v12
  v54 = fadd v52, v53
  v55 = fadd v54, v15
  return v55
}
"#;

#[test]
fn slp_loop_carried_pairs() {
    let m = passes(SLP_LOOP, &["slp", "dce"]);
    let t = text(&m, "sim");
    assert_has(&t, "v128");
    assert_has(&t, "vfsub.f64x2");
    assert_has(&t, "vreduce_fadd.f64x2");
    assert_has(&t, "vfmul.f64x2");
    // The scalar pairs (and their int<->float moves) are gone from the loop body.
    let body = &t[t.find("block2:").unwrap()..t.find("block3:").unwrap()];
    assert_eq!(count(body, "bitcast"), 0, "{t}");
    assert_eq!(count(body, "extractlane"), 0, "{t}");
    let mut cases = Vec::new();
    for n in [0i64, 1, 2, 3, 10, 57] {
        for (x, y) in [(1.0f64, 2.0f64), (-3.5, 0.25), (f64::NAN, 1.0), (0.0, -0.0), (1e300, -1e-300)] {
            cases.push(vec![Val::i64(n), Val::f64(x), Val::f64(y), Val::f64(0.5), Val::f64(-1.5)]);
        }
    }
    check_all(SLP_LOOP, &m, "sim", &cases);
    for level in [OptLevel::O2, OptLevel::O3] {
        let mut o = parse(SLP_LOOP);
        optimize_module(&mut o, level);
        verify_module(&o).unwrap_or_else(|e| panic!("{e}\n{o}"));
        assert_has(&text(&o, "sim"), "vreduce_fadd.f64x2");
        check_all(SLP_LOOP, &o, "sim", &cases);
    }
}

#[test]
fn slp_pairs_leaves_the_block_when_no_pair_packs() {
    // Two similar divisions that hoist, with nothing profitable to pack
    // around them: the pair is formed, `c` moves above `s`, and the cost
    // model then rejects the pack. A pass that reports no change must leave
    // the function as it was: `run_pass_indices` skips it later assuming it.
    let src = r#"
func @kern(f64, f64) -> f64 export {
block0(x: f64, y: f64):
  a = fdiv x, y
  s = fmul x, x
  c = fdiv x, y
  r = fadd a, s
  t = fadd r, c
  return t
}
"#;
    let orig = parse(src);
    let mut m = orig.clone();
    let id = m.decls.func_by_name("kern").unwrap();
    let decls = m.decls.clone();
    let cx = PassCtx { decls: &decls, level: OptLevel::O3, attrs: None };
    let changed = run_pass("slp_pairs", m.bodies[id.index()].as_mut().unwrap(), &cx);
    verify_module(&m).unwrap_or_else(|e| panic!("{e}\n{m}"));
    let ir_changed = text(&m, "kern") != text(&orig, "kern");
    assert!(
        changed || !ir_changed,
        "slp_pairs hoisted code but reported no change:\nbefore:\n{}after:\n{}",
        text(&orig, "kern"),
        text(&m, "kern")
    );
    check_runs(src, &m, &[("kern", vec![Val::f64(3.0), Val::f64(2.0)]), ("kern", vec![Val::f64(0.0), Val::f64(0.0)])]);
}

#[test]
fn licm_hoists_invariant_splats_and_vector_constants() {
    // for i in 0..n { p[i] = p[i] * splat(k) + vconst } with v128 accesses.
    let src = r#"
func @f(i64, i64, f64) export {
block0(v0: i64, v1: i64, v2: f64):
  v3 = iconst.i64 0
  jump block1(v3)
block1(v4: i64):
  v5 = icmp ult v4, v1
  brif v5, block2, block3
block2:
  v6 = splat.f64x2 v2
  v7 = vconst 0x3ff0000000000000, 0x4000000000000000
  v8 = iconst.i64 4
  v9 = ishl v4, v8
  v10 = iadd v0, v9
  v11 = load.v128 v10
  v12 = vfmul.f64x2 v11, v6
  v13 = vfadd.f64x2 v12, v7
  store v13, v10
  v14 = iconst.i64 1
  v15 = iadd v4, v14
  jump block1(v15)
block3:
  return
}
"#;
    let m = passes(src, &["licm"]);
    let t = text(&m, "f");
    let body = &t[t.find("block2:").unwrap()..];
    assert_not(body, "splat");
    assert_not(body, "vconst");
    assert_has(&t, "splat.f64x2 v2");
}

/// `s == "abstract"` (str equality): a length check, then `memcmp` of
/// `s.len()` bytes. Equality propagation makes the length constant and the
/// memcmp becomes loads.
const STR_EQ: &str = r#"
data @kw local rodata align 1 = "abstract"
data @s1 local rodata align 1 = "abstract"
data @s2 local rodata align 1 = "abstracx"
decl @memcmp(i64, i64, i64) -> i32 import
func @eq(i64, i64) -> i8 export {
block0(v0: i64, v1: i64):
  v10 = symbol_addr @s1
  v11 = symbol_addr @s2
  v12 = iconst.i64 0
  v13 = icmp eq v0, v12
  v14 = select v13, v10, v11
  v2 = iconst.i64 8
  v3 = icmp ne v1, v2
  brif v3, block2, block1
block1:
  v4 = symbol_addr @kw
  v5 = call @memcmp(v14, v4, v1)
  brif v5, block2, block4
block4:
  v7 = iconst.i8 1
  jump block3(v7)
block2:
  v8 = iconst.i8 0
  jump block3(v8)
block3(v9: i8):
  return v9
}
"#;

#[test]
fn str_eq_memcmp_is_expanded() {
    use forge_interp::Val;
    let runs = [
        ("eq", vec![Val::u64(0), Val::u64(8)]),
        ("eq", vec![Val::u64(1), Val::u64(8)]),
        ("eq", vec![Val::u64(0), Val::u64(7)]),
    ];
    let m = opt(STR_EQ, OptLevel::O2, &runs);
    let t = text(&m, "eq");
    assert_not(&t, "memcmp");
    assert_has(&t, "load.i64");
}

/// A loop whose bound is arithmetic on constants that nothing folded yet
/// (`len - (len & 7)` with `len = 8`, as in an inlined `Hasher::write`): one
/// trip, the loop goes away.
const UNFOLDED_BOUND: &str = r#"
func @f(i64) -> i64 export {
block0(v0: i64):
  v1 = iconst.i64 8
  v2 = iconst.i64 0
  v3 = isub v1, v2
  v4 = iconst.i64 7
  v5 = band v3, v4
  v6 = isub v3, v5
  jump block1(v2, v0)
block1(v7: i64, v8: i64):
  v9 = icmp ult v7, v6
  brif v9, block2, block3
block2:
  v10 = iadd v8, v7
  v11 = imul v10, v10
  v12 = iadd v7, v1
  jump block1(v12, v11)
block3:
  return v8
}
"#;

#[test]
fn loop_with_unfolded_constant_bound_is_unrolled() {
    use forge_interp::Val;
    let m = passes(UNFOLDED_BOUND, &["unroll", "cfg_simplify"]);
    let t = text(&m, "f");
    assert_not(&t, "brif");
    assert_has(&t, "imul");
    check_runs(UNFOLDED_BOUND, &m, &[("f", vec![Val::u64(3)]), ("f", vec![Val::u64(u64::MAX)])]);
}

/// A slot nothing writes, copied into another one (the uninitialized
/// scratch array of `driftsort_main`, moved into its `AlignedStorage`): the
/// copy goes. A slot that is written keeps its copy (or is built in place).
#[test]
fn copy_of_an_unwritten_slot_is_removed() {
    let src = r#"
decl @use(i64) import
func @f() export {
  ss0 = slot 4096 align 8
  ss1 = slot 4096 align 1
block0:
  v0 = stack_addr ss0
  v1 = stack_addr ss1
  v2 = iconst.i64 4096
  memcpy v0, v1, v2
  call @use(v0)
  return
}
func @g(i64) export {
  ss0 = slot 64 align 8
  ss1 = slot 64 align 8
block0(v9: i64):
  v0 = stack_addr ss0
  v1 = stack_addr ss1
  v2 = iconst.i64 64
  memcpy v1, v9, v2
  memcpy v0, v1, v2
  call @use(v0)
  return
}
"#;
    let m = passes(src, &["memcpyopt", "dce"]);
    assert_not(&text(&m, "f"), "memcpy");
    assert_has(&text(&m, "g"), "memcpy");
}

/// `memcmp` of a constant length whose sign is used (`[u8; N]: Ord`).
/// Rows of 24 bytes; they differ in the first byte, the middle, the last
/// byte of a 16-byte key, with bytes over 0x7f (the order is unsigned).
const MEMCMP_ORDER: &str = r#"
data @rows local rodata align 1 = "abcdefghijklmnopqrstuvwxabcdefghijklmnoqqrstuvwxabcdefg\ffijklmnopqrstuvwx\80bcdefghijklmnopqrstuvwxabcdefghijkl\7fnopqrstuvwxabcdefghi\81klmnopqrstuvwx"
decl @memcmp(i64, i64, i64) -> i32 import
func @c1(i64, i64) -> i8 export {
block0(v0: i64, v1: i64):
  v2 = iconst.i64 24
  v3 = imul v0, v2
  v4 = imul v1, v2
  v5 = symbol_addr @rows
  v6 = iadd v5, v3
  v7 = iadd v5, v4
  v8 = iconst.i64 1
  v9 = call @memcmp(v6, v7, v8)
  v10 = iconst.i32 0
  v11 = icmp slt v9, v10
  v12 = icmp sgt v9, v10
  v13 = iconst.i8 1
  v14 = ishl v12, v13
  v15 = bor v14, v11
  return v15
}
func @c2(i64, i64) -> i8 export {
block0(v0: i64, v1: i64):
  v2 = iconst.i64 24
  v3 = imul v0, v2
  v4 = imul v1, v2
  v5 = symbol_addr @rows
  v6 = iadd v5, v3
  v7 = iadd v5, v4
  v8 = iconst.i64 2
  v9 = call @memcmp(v6, v7, v8)
  v10 = iconst.i32 0
  v11 = icmp slt v9, v10
  v12 = icmp sgt v9, v10
  v13 = iconst.i8 1
  v14 = ishl v12, v13
  v15 = bor v14, v11
  return v15
}
func @c3(i64, i64) -> i8 export {
block0(v0: i64, v1: i64):
  v2 = iconst.i64 24
  v3 = imul v0, v2
  v4 = imul v1, v2
  v5 = symbol_addr @rows
  v6 = iadd v5, v3
  v7 = iadd v5, v4
  v8 = iconst.i64 3
  v9 = call @memcmp(v6, v7, v8)
  v10 = iconst.i32 0
  v11 = icmp slt v9, v10
  v12 = icmp sgt v9, v10
  v13 = iconst.i8 1
  v14 = ishl v12, v13
  v15 = bor v14, v11
  return v15
}
func @c5(i64, i64) -> i8 export {
block0(v0: i64, v1: i64):
  v2 = iconst.i64 24
  v3 = imul v0, v2
  v4 = imul v1, v2
  v5 = symbol_addr @rows
  v6 = iadd v5, v3
  v7 = iadd v5, v4
  v8 = iconst.i64 5
  v9 = call @memcmp(v6, v7, v8)
  v10 = iconst.i32 0
  v11 = icmp slt v9, v10
  v12 = icmp sgt v9, v10
  v13 = iconst.i8 1
  v14 = ishl v12, v13
  v15 = bor v14, v11
  return v15
}
func @c7(i64, i64) -> i8 export {
block0(v0: i64, v1: i64):
  v2 = iconst.i64 24
  v3 = imul v0, v2
  v4 = imul v1, v2
  v5 = symbol_addr @rows
  v6 = iadd v5, v3
  v7 = iadd v5, v4
  v8 = iconst.i64 7
  v9 = call @memcmp(v6, v7, v8)
  v10 = iconst.i32 0
  v11 = icmp slt v9, v10
  v12 = icmp sgt v9, v10
  v13 = iconst.i8 1
  v14 = ishl v12, v13
  v15 = bor v14, v11
  return v15
}
func @c8(i64, i64) -> i8 export {
block0(v0: i64, v1: i64):
  v2 = iconst.i64 24
  v3 = imul v0, v2
  v4 = imul v1, v2
  v5 = symbol_addr @rows
  v6 = iadd v5, v3
  v7 = iadd v5, v4
  v8 = iconst.i64 8
  v9 = call @memcmp(v6, v7, v8)
  v10 = iconst.i32 0
  v11 = icmp slt v9, v10
  v12 = icmp sgt v9, v10
  v13 = iconst.i8 1
  v14 = ishl v12, v13
  v15 = bor v14, v11
  return v15
}
func @c9(i64, i64) -> i8 export {
block0(v0: i64, v1: i64):
  v2 = iconst.i64 24
  v3 = imul v0, v2
  v4 = imul v1, v2
  v5 = symbol_addr @rows
  v6 = iadd v5, v3
  v7 = iadd v5, v4
  v8 = iconst.i64 9
  v9 = call @memcmp(v6, v7, v8)
  v10 = iconst.i32 0
  v11 = icmp slt v9, v10
  v12 = icmp sgt v9, v10
  v13 = iconst.i8 1
  v14 = ishl v12, v13
  v15 = bor v14, v11
  return v15
}
func @c12(i64, i64) -> i8 export {
block0(v0: i64, v1: i64):
  v2 = iconst.i64 24
  v3 = imul v0, v2
  v4 = imul v1, v2
  v5 = symbol_addr @rows
  v6 = iadd v5, v3
  v7 = iadd v5, v4
  v8 = iconst.i64 12
  v9 = call @memcmp(v6, v7, v8)
  v10 = iconst.i32 0
  v11 = icmp slt v9, v10
  v12 = icmp sgt v9, v10
  v13 = iconst.i8 1
  v14 = ishl v12, v13
  v15 = bor v14, v11
  return v15
}
func @c15(i64, i64) -> i8 export {
block0(v0: i64, v1: i64):
  v2 = iconst.i64 24
  v3 = imul v0, v2
  v4 = imul v1, v2
  v5 = symbol_addr @rows
  v6 = iadd v5, v3
  v7 = iadd v5, v4
  v8 = iconst.i64 15
  v9 = call @memcmp(v6, v7, v8)
  v10 = iconst.i32 0
  v11 = icmp slt v9, v10
  v12 = icmp sgt v9, v10
  v13 = iconst.i8 1
  v14 = ishl v12, v13
  v15 = bor v14, v11
  return v15
}
func @c16(i64, i64) -> i8 export {
block0(v0: i64, v1: i64):
  v2 = iconst.i64 24
  v3 = imul v0, v2
  v4 = imul v1, v2
  v5 = symbol_addr @rows
  v6 = iadd v5, v3
  v7 = iadd v5, v4
  v8 = iconst.i64 16
  v9 = call @memcmp(v6, v7, v8)
  v10 = iconst.i32 0
  v11 = icmp slt v9, v10
  v12 = icmp sgt v9, v10
  v13 = iconst.i8 1
  v14 = ishl v12, v13
  v15 = bor v14, v11
  return v15
}
"#;

#[test]
fn memcmp_order_of_constant_length_is_expanded() {
    use forge_interp::Val;
    let mut runs = Vec::new();
    for f in ["c1", "c2", "c3", "c5", "c7", "c8", "c9", "c12", "c15", "c16"] {
        for a in 0..6u64 {
            for b in 0..6u64 {
                runs.push((f, vec![Val::u64(a), Val::u64(b)]));
            }
        }
    }
    let m = opt(MEMCMP_ORDER, OptLevel::O2, &runs);
    for f in ["c1", "c2", "c3", "c5", "c7", "c8", "c9", "c12", "c15", "c16"] {
        assert_not(&text(&m, f), "memcmp");
    }
    assert_has(&text(&m, "c16"), "bswap");
}

/// `["ab", "xyz", "q"].iter().any(|p| s.starts_with(p))`: a pointer loop
/// over a rodata table with an early exit. Unrolled, every entry's pointer
/// and length are constants and the memcmps become loads.
const STR_TABLE_ANY: &str = r#"
data @a local rodata align 1 = "ab"
data @b local rodata align 1 = "xyz"
data @c local rodata align 1 = "q"
data @tab local rodata align 8 = "\00\00\00\00\00\00\00\00\02\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\03\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\01\00\00\00\00\00\00\00" reloc 0 @a reloc 16 @b reloc 32 @c
data @s1 local rodata align 1 = "xyzw"
data @s2 local rodata align 1 = "xyw!"
decl @memcmp(i64, i64, i64) -> i32 import
func @f(i64, i64) -> i8 export {
block0(v0: i64, v1: i64):
  v20 = symbol_addr @s1
  v21 = symbol_addr @s2
  v22 = iconst.i64 0
  v23 = icmp eq v0, v22
  v2 = select v23, v20, v21
  v3 = symbol_addr @tab
  v4 = iconst.i64 16
  v5 = symbol_addr @tab+48
  jump block1(v3)
block1(v6: i64):
  v7 = nonnull.i64 v6
  v8 = icmp eq v5, v7
  brif v8, block2, block3
block2:
  v9 = iconst.i8 0
  return v9
block3:
  v10 = iadd v4, v7
  v11 = load.i64 notrap v6
  v12 = load.i64 notrap v6+8
  v13 = nonnull.i64 v11
  v14 = icmp uge v1, v12
  brif v14, block4, block1(v10)
block4:
  v15 = call @memcmp(v13, v2, v12)
  brif v15, block1(v10), block5
block5:
  v16 = iconst.i8 1
  return v16
}
"#;

#[test]
fn any_over_constant_str_table_is_unrolled() {
    use forge_interp::Val;
    let src = STR_TABLE_ANY;
    let runs = [
        ("f", vec![Val::u64(0), Val::u64(4)]),
        ("f", vec![Val::u64(1), Val::u64(4)]),
        ("f", vec![Val::u64(0), Val::u64(2)]),
        ("f", vec![Val::u64(1), Val::u64(1)]),
    ];
    let m = opt(src, OptLevel::O3, &runs);
    let t = text(&m, "f");
    assert_not(&t, "memcmp");
    assert_not(&t, "@tab");
    // The early exit uses a loop value directly (the matched length): each
    // copy hands its own to the exit block as an argument of its exit edge.
    let src2 = src.replace("  v16 = iconst.i8 1\n  return v16", "  v16 = trunc.i8 v12\n  return v16");
    let runs2 = [
        ("f", vec![Val::u64(0), Val::u64(4)]),
        ("f", vec![Val::u64(1), Val::u64(4)]),
        ("f", vec![Val::u64(0), Val::u64(2)]),
        ("f", vec![Val::u64(1), Val::u64(1)]),
    ];
    let m = opt(&src2, OptLevel::O3, &runs2);
    let t = text(&m, "f");
    assert_not(&t, "memcmp");
    assert_not(&t, "@tab");
}

/// The table loop of [`STR_TABLE_ANY`] with a body too large for the call
/// budget: its `memcmp` takes a length read from the table, a constant in
/// each copy, so it is not a call the copies repeat, and the loop unrolls.
/// Any other callee keeps the loop.
#[test]
fn memcmp_of_a_table_entry_length_is_not_a_hot_call() {
    use forge_interp::Val;
    let padded = STR_TABLE_ANY
        .replace(
            "decl @memcmp(i64, i64, i64) -> i32 import\n",
            "decl @memcmp(i64, i64, i64) -> i32 import\ndecl @othercmp(i64, i64, i64) -> i32 import\n",
        )
        .replace(
            "  v13 = nonnull.i64 v11\n",
            "  v13 = nonnull.i64 v11\n  v30 = imul v1, v12\n  v31 = iadd v30, v12\n  v32 = imul v31, v31\n  v33 = iadd v32, v1\n  v34 = imul v33, v33\n  v35 = iadd v34, v12\n  v36 = imul v35, v35\n",
        );
    let loops = |m: &Module| crate::util::may_have_loops(m.body(m.decls.func_by_name("f").unwrap()).unwrap());
    let mut lim = crate::unroll::limits(OptLevel::O3);
    lim.call_budget = 64;
    let m = unroll_once(&padded, &lim);
    assert!(!loops(&m), "{}", text(&m, "f"));
    let runs = [
        ("f", vec![Val::u64(0), Val::u64(4)]),
        ("f", vec![Val::u64(1), Val::u64(4)]),
        ("f", vec![Val::u64(0), Val::u64(2)]),
        ("f", vec![Val::u64(1), Val::u64(1)]),
    ];
    check_runs(&padded, &m, &runs);
    let other = padded.replace("call @memcmp(", "call @othercmp(");
    let m = unroll_once(&other, &lim);
    assert!(loops(&m), "{}", text(&m, "f"));
}

#[test]
fn long_memcmp_with_ordering_use_is_kept() {
    // `a.cmp(b)` needs memcmp's sign: over 16 bytes, no expansion.
    let src = r#"
data @s1 local rodata align 1 = "abcdefghijklmnopqrstuvwxabc"
data @s2 local rodata align 1 = "abcdefghijklmnopqrstuvwxabd"
decl @memcmp(i64, i64, i64) -> i32 import
func @lt() -> i8 export {
block0:
  v0 = symbol_addr @s1
  v1 = symbol_addr @s2
  v2 = iconst.i64 27
  v3 = call @memcmp(v0, v1, v2)
  v4 = iconst.i32 0
  v5 = icmp slt v3, v4
  return v5
}
"#;
    let m = opt(src, OptLevel::O2, &[("lt", vec![])]);
    assert_has(&text(&m, "lt"), "memcmp");
}

#[test]
fn memcmp_value_use_keeps_the_call() {
    // The three-way expansion of a memcmp computes its sign (-1, 0 or 1);
    // memcmp returns the difference of the first differing bytes. A use
    // that reads the value (an addition here) keeps the call.
    let src = r#"
decl @memcmp(i64, i64, i64) -> i32 import
func @exact(i64, i64) -> i32 export {
  ss0 = slot 8 align 8
  ss1 = slot 8 align 8
block0(a: i64, b: i64):
  p = stack_addr ss0
  q = stack_addr ss1
  store a, p
  store b, q
  n = iconst.i64 4
  r = call @memcmp(p, q, n)
  one = iconst.i32 1
  v = iadd r, one
  return v
}
"#;
    let runs = [
        ("exact", vec![Val::u64(2), Val::u64(0)]),
        ("exact", vec![Val::u64(0), Val::u64(2)]),
        ("exact", vec![Val::u64(7), Val::u64(7)]),
    ];
    let m = opt(src, OptLevel::O2, &runs);
    assert_has(&text(&m, "exact"), "call @memcmp");
}

#[test]
fn eqprop_uses_switch_cases() {
    // match tag { 3 => tag * 10, _ => 0 }  ->  case 3 returns 30.
    let src = r#"
func @f(i64) -> i64 export {
block0(v0: i64):
  switch v0, block2 [3: block1]
block1:
  v1 = iconst.i64 10
  v2 = imul v0, v1
  return v2
block2:
  v3 = iconst.i64 0
  return v3
}
"#;
    let m = passes(src, &["eqprop", "instcombine", "dce"]);
    let t = text(&m, "f");
    assert_not(&t, "imul");
    assert_has(&t, "iconst.i64 30");
    check_runs(src, &m, &[("f", vec![forge_interp::Val::u64(3)]), ("f", vec![forge_interp::Val::u64(4)])]);
}

#[test]
fn niche_discriminant_test_folds() {
    // Option-like niche decoding: d = if tag - 2 <= 3 { tag - 1 } else { 0 };
    // `d != 0` is just the range check.
    let src = r#"
func @f(i32) -> i8 export {
block0(v0: i32):
  v1 = iconst.i32 4294967294
  v2 = iadd v0, v1
  v3 = uext.i64 v2
  v4 = iconst.i32 3
  v5 = icmp ule v2, v4
  v6 = iconst.i64 1
  v7 = iadd v3, v6
  v8 = iconst.i64 0
  v9 = select v5, v7, v8
  brif v9, block1, block2
block1:
  v10 = iconst.i8 1
  return v10
block2:
  v11 = iconst.i8 0
  return v11
}
"#;
    let runs: Vec<(&str, Vec<forge_interp::Val>)> = [0u64, 1, 2, 5, 6, 0xffff_ffff].iter().map(|&k| ("f", vec![forge_interp::Val::new(forge_ir::Type::I32, k as u128)])).collect();
    let m = opt(src, OptLevel::O2, &runs);
    let t = text(&m, "f");
    assert_not(&t, "select");
    assert_not(&t, "uext");
}

#[test]
fn niche_discriminant_compare_folds() {
    // d = if tag - 2 <= 3 { (tag - 2) + 1 } else { 0 };  d == 4  <=>  tag == 5
    let src = r#"
func @f(i32) -> i8 export {
block0(v0: i32):
  v1 = iconst.i32 4294967294
  v2 = iadd v0, v1
  v3 = uext.i64 v2
  v4 = iconst.i32 3
  v5 = icmp ule v2, v4
  v6 = iconst.i64 1
  v7 = iadd v3, v6
  v8 = iconst.i64 0
  v9 = select v5, v7, v8
  v10 = iconst.i64 4
  v11 = icmp eq v9, v10
  return v11
}
"#;
    let runs: Vec<(&str, Vec<forge_interp::Val>)> = [0u64, 1, 2, 4, 5, 6, 0xffff_ffff].iter().map(|&k| ("f", vec![forge_interp::Val::new(forge_ir::Type::I32, k as u128)])).collect();
    let m = opt(src, OptLevel::O2, &runs);
    let t = text(&m, "f");
    assert_not(&t, "select");
    assert_eq!(count(&t, "icmp"), 1, "{t}");
    assert_has(&t, "iconst.i32 5");
}

#[test]
fn tuple_compare_with_covering_copy_is_if_converted() {
    // (a.0, a.1) < (p.0, p.1) where `a` is then copied as a whole: the
    // `a.1` / `p.1` loads may run early (p is a stack copy).
    let src = r#"
func @f(i64, i64) -> i64 export {
  ss0 = slot 8 align 4
block0(v0: i64, v1: i64):
  v20 = stack_addr ss0
  v21 = load.i64 notrap v1
  store v21, v20
  v2 = load.i32 notrap v0
  v3 = load.i32 notrap v20
  v4 = icmp eq v2, v3
  brif v4, block1, block2
block1:
  v5 = load.i32 notrap v0+4
  v6 = load.i32 notrap v20+4
  v7 = icmp ult v5, v6
  jump block3(v7)
block2:
  v8 = icmp ult v2, v3
  jump block3(v8)
block3(v9: i8):
  v10 = load.i64 v0
  v11 = uext.i64 v9
  v12 = iadd v10, v11
  return v12
}
"#;
    let m = passes(src, &["ifconv", "dce", "cfg_simplify"]);
    let t = text(&m, "f");
    assert_not(&t, "brif");
    assert_has(&t, "select");
}

#[test]
fn scoped_readonly_loads_lose_readonly_when_inlined() {
    // `get` reads through a `&T` argument (readonly inside `get` only); the
    // caller writes the memory between two inlined calls.
    let src = r#"
func @get(i64) -> i64 local {
block0(v0: i64):
  v1 = load.i64 notrap readonly scoped v0
  return v1
}
decl @clobber(i64) import
func @f(i64) -> i64 export {
block0(v0: i64):
  v1 = call @get(v0)
  call @clobber(v0)
  v2 = call @get(v0)
  v3 = isub v2, v1
  return v3
}
"#;
    let m = opt(src, OptLevel::O3, &[]);
    let t = text(&m, "f");
    assert_eq!(count(&t, "load"), 2, "{t}");
    assert_not(&t, "readonly");
}

#[test]
fn unaligned_overlapping_fields_round_trip() {
    // A packed layout: i32 at 0, i64 at 4, i32 at 12, read back with
    // loads that straddle the stored fields, through a slot (SROA) and
    // through memory the callee writes (`p`).
    use forge_interp::Val;
    let src = r#"
func @slot(i32, i64, i32) -> i64, i64, i32, i64 export {
  ss0 = slot 16 align 8
block0(v0: i32, v1: i64, v2: i32):
  v3 = stack_addr ss0
  store v0, v3
  store v1, v3+4
  store v2, v3+12
  v4 = load.i64 v3
  v5 = load.i64 v3+8
  v6 = load.i32 v3+4
  v7 = load.i64 v3+4
  return v4, v5, v6, v7
}
func @mem(i64, i32, i64, i32) -> i64, i64, i32, i64 export {
  ss0 = slot 16 align 8
block0(v9: i64, v0: i32, v1: i64, v2: i32):
  v3 = stack_addr ss0
  store v0, v3
  store v1, v3+4
  store v2, v3+12
  v8 = iconst.i64 16
  memcpy v9, v3, v8
  v4 = load.i64 v9
  v5 = load.i64 v9+8
  v6 = load.i32 v9+4
  v7 = load.i64 v9+4
  return v4, v5, v6, v7
}
"#;
    let a = [Val::i32(0x11223344), Val::u64(0x5566778899aabbcc), Val::i32(0x5deeff01)];
    let runs = [("slot", a.to_vec())];
    let _ = opt(src, OptLevel::O3, &runs);
    let m = passes(src, &["memcpyopt", "instcombine", "cse", "dse", "sroa", "instcombine", "cse"]);
    let _ = m;
}

#[test]
fn memcpy_chain_is_forwarded_and_built_in_place() {
    // `Box::new(e)` through temporaries, and a result built in a temporary
    // then moved to the return slot.
    use forge_interp::Val;
    let src = r#"
decl @__rust_alloc(i64, i64) -> i64 import
decl @use(i64) import
func @f(i64, i64) -> i64 export {
  ss0 = slot 64 align 8
  ss1 = slot 64 align 8
  ss2 = slot 64 align 8
  ss3 = slot 64 align 8
block0(v0: i64, v1: i64):
  v2 = stack_addr ss0
  store v1, v2
  store v1, v2+56
  v3 = iconst.i64 64
  v4 = stack_addr ss1
  memcpy v4, v2, v3
  v5 = stack_addr ss2
  memcpy v5, v4, v3
  v6 = iconst.i64 8
  v7 = call @__rust_alloc(v3, v6)
  memcpy v7, v5, v3
  call @use(v7)
  v8 = stack_addr ss3
  store v1, v8
  v9 = iconst.i64 7
  store v9, v8+8
  memcpy v0, v8, v3
  v10 = load.i64 v0+8
  return v10
}
"#;
    let m = passes(src, &["memcpyopt", "dse", "dce"]);
    let t = text(&m, "f");
    // The temporaries are one slot (slot merging), which is then built in
    // the allocation.
    assert_eq!(count(&t, "memcpy"), 0, "{t}");
    assert_has(&t, "store v1, v7+56");
    assert_has(&t, "store v9, v0+8");
    let _ = Val::i64(0);
}

#[test]
fn memcpy_forwarding_stops_at_source_writes() {
    // The source changes between the two copies: the second copy must keep
    // reading the intermediate slot.
    let src = r#"
decl @use(i64) import
func @f(i64, i64) export {
  ss0 = slot 32 align 8
  ss1 = slot 32 align 8
block0(v0: i64, v1: i64):
  v2 = stack_addr ss0
  store v1, v2
  v3 = iconst.i64 32
  v4 = stack_addr ss1
  memcpy v4, v2, v3
  store v3, v2
  call @use(v2)
  memcpy v0, v4, v3
  return
}
"#;
    let m = passes(src, &["memcpyopt"]);
    let t = text(&m, "f");
    assert_has(&t, "memcpy v0, v4");
}

#[test]
fn wrapper_temporaries_merge_into_the_final_slot() {
    // `Outer { h, inner: Inner { h, value } }` built through one temporary
    // per level, as `Arc::new(Mutex::new(v))` is: the value is copied once
    // into its final place, then once out. The load through `v1` and the
    // early exit sit between the temporaries' writes and their copies.
    let src = r#"
func @f(i64, i64) -> i64 export {
  ss0 = slot 32 align 8
  ss1 = slot 48 align 8
  ss2 = slot 64 align 8
block0(v0: i64, v1: i64):
  v2 = stack_addr ss0
  v3 = iconst.i64 32
  memcpy v2, v1, v3
  v4 = stack_addr ss1
  store v0, v4
  v20 = iconst.i64 9
  store v20, v4+8
  v5 = stack_addr ss1+16
  memcpy v5, v2, v3
  v6 = load.i64 v1+8
  v21 = iconst.i64 0
  v22 = icmp eq v6, v21
  brif v22, block2, block1
block1:
  v7 = stack_addr ss2
  store v6, v7
  store v6, v7+8
  v8 = stack_addr ss2+16
  v9 = iconst.i64 48
  memcpy v8, v4, v9
  v10 = iconst.i64 64
  memcpy v0, v7, v10
  v11 = load.i64 v0+40
  return v11
block2:
  return v21
}
"#;
    let m = passes(src, &["memcpyopt"]);
    let t = text(&m, "f");
    assert_eq!(count(&t, "memcpy"), 2, "{t}");
    assert_has(&t, "stack_addr ss2+32");
}

#[test]
fn slot_merge_keeps_what_the_destination_holds_until_the_copy() {
    // The destination is read (`sum`) or written (`over`) between the
    // temporary's first write and the copy, or read on a path that leaves
    // before the copy (`early`): the temporary stays.
    let src = r#"
func @sum(i64, i64) -> i64 export {
  ss0 = slot 16 align 8
  ss1 = slot 16 align 8
block0(v0: i64, v1: i64):
  v2 = stack_addr ss1
  store v0, v2
  store v0, v2+8
  v3 = stack_addr ss0
  v9 = iconst.i64 8
  memcpy v3, v2, v9
  v4 = load.i64 v2
  v10 = iadd v4, v1
  store v10, v3+8
  v5 = iconst.i64 16
  memcpy v2, v3, v5
  v6 = load.i64 v2+8
  return v6
}
func @over(i64, i64) -> i64 export {
  ss0 = slot 16 align 8
  ss1 = slot 16 align 8
block0(v0: i64, v1: i64):
  v2 = stack_addr ss1
  v3 = stack_addr ss0
  v9 = iconst.i64 8
  store v0, v3
  store v1, v2
  v8 = stack_addr ss0+8
  memcpy v8, v2, v9
  store v0, v2+8
  v5 = iconst.i64 16
  memcpy v2, v3, v5
  v6 = load.i64 v2+8
  return v6
}
func @early(i64, i64) -> i64 export {
  ss0 = slot 16 align 8
  ss1 = slot 16 align 8
block0(v0: i64, v1: i64):
  v2 = stack_addr ss1
  store v0, v2
  store v0, v2+8
  v3 = stack_addr ss0
  v9 = iconst.i64 8
  v8 = stack_addr ss0+8
  v12 = iconst.i8 7
  memset v3, v12, v9
  memset v8, v12, v9
  v4 = iconst.i64 0
  v7 = icmp eq v1, v4
  brif v7, block2, block1
block1:
  v5 = iconst.i64 16
  memcpy v2, v3, v5
  v6 = load.i64 v2+8
  return v6
block2:
  v11 = load.i64 v2+8
  return v11
}
"#;
    let m = passes(src, &["memcpyopt", "dse", "dce"]);
    for name in ["sum", "over", "early"] {
        check_runs(src, &m, &[(name, vec![Val::i64(3), Val::i64(4)]), (name, vec![Val::i64(5), Val::i64(0)])]);
    }
    let m = passes(src, &["memcpyopt"]);
    for name in ["sum", "over", "early"] {
        assert_eq!(count(&text(&m, name), "memcpy v2, v3"), 1, "{name}");
    }
}

#[test]
fn slot_merge_looks_through_an_escape_that_comes_later() {
    // The destination's address is given to a call after the copy, and to
    // the cleanup of that call: neither can run before the temporary is
    // written, so the load through `v1` in between cannot read it.
    let src = r#"
decl @use(i64) import
func @f(i64, i64) -> i64 export {
  ss0 = slot 32 align 8
  ss1 = slot 40 align 8
block0(v0: i64, v1: i64):
  v2 = stack_addr ss0
  v3 = iconst.i64 32
  memcpy v2, v1, v3
  v4 = load.i64 v1+8
  v5 = stack_addr ss1
  store v4, v5
  v6 = stack_addr ss1+8
  memcpy v6, v2, v3
  call @use(v5)
  v7 = load.i64 v5+16
  return v7
}
func @g(i64, i64) -> i64 export {
  ss0 = slot 32 align 8
  ss1 = slot 40 align 8
block0(v0: i64, v1: i64):
  v5 = stack_addr ss1
  call @use(v5)
  v2 = stack_addr ss0
  v3 = iconst.i64 32
  memcpy v2, v1, v3
  v4 = load.i64 v1+8
  store v4, v5
  v6 = stack_addr ss1+8
  memcpy v6, v2, v3
  v7 = load.i64 v5+16
  return v7
}
"#;
    let m = passes(src, &["memcpyopt"]);
    let t = text(&m, "f");
    assert_eq!(count(&t, "memcpy"), 1, "{t}");
    // `g` gave the address away first: `v1` may point into the slot.
    let t = text(&m, "g");
    assert_eq!(count(&t, "memcpy"), 2, "{t}");
}

#[test]
fn threading_folds_the_constants_it_passes() {
    // The compare of a param with a constant moves to the incoming edges
    // (`sink_ord_compares`), which pass constants here: no `instcombine`
    // runs after the last `jump_thread` of the pipeline to fold them.
    let src = r#"
func @f(i64) -> i64 export {
block0(v0: i64):
  v1 = iconst.i64 3
  v2 = iconst.i64 0
  v3 = icmp eq v0, v2
  brif v3, block1(v1), block2
block2:
  v4 = iconst.i64 9
  jump block1(v4)
block1(v5: i64):
  v6 = iconst.i64 9
  v7 = icmp eq v5, v6
  v8 = uext.i64 v7
  v9 = iadd v8, v0
  return v9
}
"#;
    let m = passes(src, &["jump_thread"]);
    check_runs(src, &m, &[("f", vec![Val::i64(0)]), ("f", vec![Val::i64(7)])]);
    let t = text(&m, "f");
    assert_eq!(count(&t, "icmp"), 1, "{t}");
}

const DEAD_WALK: &str = r#"
func @f(i64, i64, i64) -> i64 export {
block0(v0: i64, v1: i64, v2: i64):
  jump block1(v0)
block1(v3: i64):
  v4 = load.i32 notrap v3
  v5 = iconst.i32 5
  v6 = icmp eq v4, v5
  brif v6, block2, block4(v2)
block2:
  v7 = icmp eq v3, v1
  brif v7, block4(v2), block3
block3:
  v8 = iconst.i64 32
  v9 = iadd v3, v8
  STEP
  jump block1(v9)
block4(v10: i64):
  return v10
}
"#;

#[test]
fn dead_pointer_walk_is_removed() {
    // `Cursor` skipping `None` groups whose result is dropped.
    let src = DEAD_WALK.replace("  STEP\n", "");
    let m = passes(&src, &["deadloop", "cfg_simplify"]);
    let t = text(&m, "f");
    assert_not(&t, "load");
}

#[test]
fn loops_with_effects_or_no_progress_are_kept() {
    let with_store = DEAD_WALK.replace("  STEP\n", "  store v4, v2\n");
    let t = text(&passes(&with_store, &["deadloop"]), "f");
    assert_has(&t, "load");
    // Without a strided pointer the loop may spin forever (defined in Rust).
    let no_progress = DEAD_WALK.replace("  STEP\n", "").replace("jump block1(v9)", "jump block1(v3)");
    let t = text(&passes(&no_progress, &["deadloop"]), "f");
    assert_has(&t, "load");
}

const CLONE_CMP_DROP: &str = r#"
decl @__rust_no_alloc_shim_is_unstable_v2() import
decl @__rust_alloc(i64, i64) -> i64 import
decl @__rust_dealloc(i64, i64, i64) import
decl @handle_alloc_error(i64, i64) import cold noreturn
decl @memcmp(i64, i64, i64) -> i32 import
data @kw local rodata align 1 = "abc"
data @s1 local rodata align 1 = "abc"
data @s2 local rodata align 1 = "abd"
func @f(i64, i64) -> i8 export {
  ss0 = slot 16 align 8
block0(v0: i64, v1: i64):
  v2 = stack_addr ss0
  v3 = symbol_addr @s1
  v4 = symbol_addr @s2
  v5 = iconst.i64 0
  v6 = icmp eq v0, v5
  v7 = select v6, v3, v4
  store v7, v2
  store v1, v2+8
  v31 = load.i64 notrap v2
  v32 = load.i64 notrap v2+8
  v33 = nonnull.i64 v31
  v12 = iconst.i64 1
  brif v32, block12, block13(v12)
block12:
  call @__rust_no_alloc_shim_is_unstable_v2()
  v34 = call @__rust_alloc(v32, v12)
  brif v34, block13(v34), block43
block13(v35: i64):
  memcpy v35, v33, v32
  brif v35, block14, block43
block14:
  v36 = nonnull.i64 v35
  v40 = iconst.i64 3
  v41 = icmp eq v32, v40
  brif v41, block25, block26
block25:
  v42 = symbol_addr @kw
  v58 = call @memcmp(v36, v42, v32)
  v57 = iconst.i32 0
  v59 = icmp eq v58, v57
  jump block27(v59)
block26:
  v61 = iconst.i8 0
  jump block27(v61)
block27(v62: i8):
  brif v32, block28, block29
block28:
  call @__rust_dealloc(v36, v32, v12)
  return v62
block29:
  return v62
block43: cold
  call @handle_alloc_error(v12, v32)
  trap 1
}
"#;

#[test]
fn heap_clone_compared_then_dropped_is_not_copied() {
    use forge_interp::Val;
    let runs = [
        ("f", vec![Val::u64(0), Val::u64(3)]),
        ("f", vec![Val::u64(1), Val::u64(3)]),
        ("f", vec![Val::u64(0), Val::u64(0)]),
        ("f", vec![Val::u64(0), Val::u64(2)]),
    ];
    let m = passes(CLONE_CMP_DROP, &["heapfwd"]);
    let t = text(&m, "f");
    assert_not(&t, "__rust_alloc");
    assert_not(&t, "__rust_dealloc");
    assert_not(&t, "memcpy");
    check_runs(CLONE_CMP_DROP, &m, &runs);
}

#[test]
fn heap_clone_keeps_source_local_to_nonempty_branch() {
    // A clone joins a constant empty pointer. Its source exists only on
    // the nonempty arm, so it cannot replace the joined pointer's users.
    let src = r#"
decl @__rust_alloc(i64, i64) -> i64 import
decl @__rust_dealloc(i64, i64, i64) import
decl @memcmp(i64, i64, i64) -> i32 import
func @f(i64, i64) -> i32 export {
block0(v0: i64, v1: i64):
  v2 = iconst.i64 1
  brif v1, block1, block2(v2)
block1:
  v3 = nonnull.i64 v0
  v4 = call @__rust_alloc(v1, v2)
  memcpy v4, v3, v1
  jump block2(v4)
block2(v5: i64):
  v6 = nonnull.i64 v5
  v7 = call @memcmp(v6, v0, v1)
  return v7
}
"#;
    let m = passes(src, &["heapfwd"]);
    assert_has(&text(&m, "f"), "__rust_alloc");
}

#[test]
fn heap_clone_source_parameter_must_dominate_allocation() {
    // The copy source is a later block parameter, not an instruction result.
    let src = r#"
decl @__rust_alloc(i64, i64) -> i64 import
decl @memcmp(i64, i64, i64) -> i32 import
func @f(i64, i64) -> i32 export {
block0(v0: i64, v1: i64):
  v2 = iconst.i64 1
  v3 = call @__rust_alloc(v1, v2)
  v4 = nonnull.i64 v3
  jump block1(v0)
block1(v5: i64):
  memcpy v4, v5, v1
  v6 = call @memcmp(v4, v0, v1)
  return v6
}
"#;
    let m = passes(src, &["heapfwd"]);
    assert_has(&text(&m, "f"), "__rust_alloc");
}

#[test]
fn str_match_chain_skips_known_length_tests() {
    // match s { "_" | "as" | "fn" | "abstract" => 0, _ => 1 }: after a
    // failed content compare the length is known; later length tests on
    // that edge are decided.
    use forge_interp::Val;
    let src = r#"
func @f(i64, i64) -> i64 export {
block0(v0: i64, v1: i64):
  v3 = iconst.i64 1
  v13 = icmp eq v3, v1
  brif v13, block2, block3
block2:
  v14 = load.i8 v0
  v15 = iconst.i8 95
  v16 = bxor v14, v15
  brif v16, block3, block9
block3:
  v17 = iconst.i64 2
  v18 = icmp eq v1, v17
  brif v18, block4, block5
block4:
  v19 = load.i16 v0
  v20 = iconst.i16 29537
  v21 = bxor v19, v20
  brif v21, block5, block9
block5:
  v22 = iconst.i64 2
  v23 = icmp eq v1, v22
  brif v23, block6, block7
block6:
  v24 = load.i16 v0
  v25 = iconst.i16 28262
  v26 = bxor v24, v25
  brif v26, block7, block9
block7:
  v27 = iconst.i64 8
  v28 = icmp eq v1, v27
  brif v28, block8, block10
block8:
  v29 = load.i64 v0
  v30 = iconst.i64 8386654075301880417
  v31 = bxor v29, v30
  brif v31, block10, block9
block9:
  v40 = iconst.i64 0
  return v40
block10:
  v41 = iconst.i64 1
  return v41
}
"#;
    let m = passes(src, &["jump_thread"]);
    let t = text(&m, "f");
    // block2's failure (len == 1) skips both len == 2 tests and the len == 8
    // test: straight to the default (printed by index: block9 = block10).
    assert_has(&t, "brif v16, block9, block3");
    let data = [0u8; 0];
    let _ = data;
    let runs: Vec<(&str, Vec<Val>)> = vec![("f", vec![Val::u64(0), Val::u64(3)]), ("f", vec![Val::u64(0), Val::u64(5)])];
    check_runs(src, &m, &runs);
}

#[test]
fn range_checks_merge_into_one_compare() {
    use forge_interp::Val;
    // Each case: (first test, branch order a, second test, branch order b).
    let cases = [
        ("icmp uge v0, v1", "block1, block3", "icmp ule v0, v2", "block2, block3", "48", "57"),
        ("icmp ult v0, v1", "block3, block1", "icmp ugt v0, v2", "block3, block2", "48", "57"),
        ("icmp ule v0, v2", "block1, block3", "icmp uge v0, v1", "block2, block3", "48", "57"),
        ("icmp sge v0, v1", "block1, block3", "icmp sle v0, v2", "block2, block3", "-5", "9"),
        ("icmp sgt v1, v0", "block3, block1", "icmp slt v0, v2", "block2, block3", "-128", "-100"),
        ("icmp ugt v0, v1", "block1, block3", "icmp ult v0, v2", "block2, block3", "250", "255"),
    ];
    for (c1, o1, c2, o2, lo, hi) in cases {
        let src = format!(
            "func @f(i8) -> i8 export {{\nblock0(v0: i8):\n  v1 = iconst.i8 {lo}\n  v2 = iconst.i8 {hi}\n  v3 = {c1}\n  brif v3, {o1}\nblock1:\n  v4 = {c2}\n  brif v4, {o2}\nblock2:\n  v5 = iconst.i8 1\n  return v5\nblock3:\n  v6 = iconst.i8 0\n  return v6\n}}\n"
        );
        let m = passes(&src, &["jump_thread"]);
        let t = text(&m, "f");
        assert_eq!(count(&t, "brif"), 1, "{src}\n{t}");
        let runs: Vec<(&str, Vec<Val>)> = (-128i32..128).map(|x| ("f", vec![Val::i8(x as i8)])).collect();
        check_runs(&src, &m, &runs);
    }
}

#[test]
fn heap_clone_is_kept_when_the_source_changes_or_a_call_intervenes() {
    // A store into the source between the copy and the compare: the copy
    // holds the old bytes, the source the new ones.
    let store = CLONE_CMP_DROP.replace(
        "  v36 = nonnull.i64 v35\n",
        "  v36 = nonnull.i64 v35\n  v70 = iconst.i8 120\n  store v70, v33\n",
    );
    let t = text(&passes(&store, &["heapfwd"]), "f");
    assert_has(&t, "__rust_alloc");
    // Any call on the way (it could free or change the source).
    let call = CLONE_CMP_DROP
        .replace("decl @memcmp(i64, i64, i64) -> i32 import\n", "decl @memcmp(i64, i64, i64) -> i32 import\ndecl @opaque() import\n")
        .replace("  v36 = nonnull.i64 v35\n", "  v36 = nonnull.i64 v35\n  call @opaque()\n");
    let t = text(&passes(&call, &["heapfwd"]), "f");
    assert_has(&t, "__rust_alloc");
    // A write through the copy.
    let write = CLONE_CMP_DROP.replace("  v36 = nonnull.i64 v35\n", "  v36 = nonnull.i64 v35\n  v71 = iconst.i8 0\n  store v71, v36\n");
    let t = text(&passes(&write, &["heapfwd"]), "f");
    assert_has(&t, "__rust_alloc");
}

#[test]
fn heap_clone_is_kept_across_a_sync_barrier() {
    // An acquire load (or a fence) may make the writes of another thread
    // visible: reads of the copy cannot become reads of the source after it.
    for barrier in ["atomic_load.i64 acquire", "atomic_load.i64 seqcst"] {
        let src = CLONE_CMP_DROP.replace(
            "  v36 = nonnull.i64 v35\n",
            &format!("  v36 = nonnull.i64 v35\n  v70 = {barrier} v33\n"),
        );
        let t = text(&passes(&src, &["heapfwd"]), "f");
        assert_has(&t, "__rust_alloc");
    }
}

#[test]
fn heap_clone_is_kept_when_source_changes_after_read_in_copy_block() {
    let src = r#"
decl @__rust_alloc(i64, i64) -> i64 import
decl @__rust_dealloc(i64, i64, i64) import
decl @memcmp(i64, i64, i64) -> i32 import
func @f(i64, i64, i64, i64) -> i32 export {
block0(v0: i64, v1: i64, v2: i64, v3: i64):
  v4 = iconst.i64 1
  v5 = call @__rust_alloc(v1, v4)
  memcpy v5, v0, v1
  v6 = load.i8 notrap v5
  v7 = iconst.i8 99
  store v7, v0
  brif v3, block1, block2
block1:
  v8 = call @memcmp(v5, v2, v1)
  call @__rust_dealloc(v5, v1, v4)
  return v8
block2:
  v9 = uext.i32 v6
  call @__rust_dealloc(v5, v1, v4)
  return v9
}
"#;
    let t = text(&passes(src, &["heapfwd"]), "f");
    assert_has(&t, "__rust_alloc");
}

fn heapfwd_with_attrs(src: &str) -> Module {
    let mut m = parse(src);
    let table = crate::fnattr::solve_module(&m.bodies, &m.decls).unwrap();
    let decls = m.decls.clone();
    let cx = PassCtx { decls: &decls, level: OptLevel::O3, attrs: Some(crate::fnattr::AttrView { table: &table, hidden: None }) };
    for b in m.bodies.iter_mut().flatten() {
        run_pass("heapfwd", b, &cx);
        forge_ir::verify::verify_function(b, Some(&decls)).unwrap_or_else(|e| panic!("{e}\n{b}"));
        if let Some((blk, i, v)) = crate::util::find_aliased_operand(b) {
            panic!("aliased operand {v} in {i} ({blk})\n{b}");
        }
    }
    m
}

fn eval_with_alloc(m: &Module, name: &str, args: &[forge_interp::Val]) -> Vec<u128> {
    let mut it = forge_interp::Interpreter::new(m);
    it.step_limit = 1_000_000;
    it.register_host("__rust_alloc", |mem, a| mem.malloc(a[0].bits as u64).map(|p| vec![forge_interp::Val::u64(p)]));
    it.register_host("__rust_dealloc", |_, _| Ok(vec![]));
    let id = m.decls.func_by_name(name).unwrap();
    it.call(id, args).unwrap_or_else(|e| panic!("eval {name}({args:?}) failed: {e:?}")).iter().map(|x| x.bits).collect()
}

fn check_heapfwd_and_o3(src: &str, expect_forwarded: bool, runs: &[(&str, Vec<forge_interp::Val>)]) {
    let orig = parse(src);
    let m_hf = heapfwd_with_attrs(src);
    let t = text(&m_hf, "f");
    if expect_forwarded {
        assert_not(&t, "__rust_alloc");
        assert_not(&t, "__rust_dealloc");
        assert_not(&t, "memcpy");
    } else {
        assert_has(&t, "__rust_alloc");
    }
    let mut m_o3 = parse(src);
    optimize_module(&mut m_o3, OptLevel::O3);
    forge_ir::verify::verify_module(&m_o3).unwrap();
    for (name, args) in runs {
        let want = eval_with_alloc(&orig, name, args);
        let got_hf = eval_with_alloc(&m_hf, name, args);
        let got_o3 = eval_with_alloc(&m_o3, name, args);
        assert_eq!(got_hf, want, "heapfwd miscompiled {name}({args:?}):\n{t}");
        assert_eq!(got_o3, want, "O3 miscompiled {name}({args:?}):\n{}", text(&m_o3, name));
    }
}

#[test]
fn heap_clone_does_not_merge_null_constant_param() {
    // Option<Box<[u8]>> / Option<Vec<u8>> niche: the None edge passes 0 (null)
    // and the Some edge passes __rust_alloc + memcpy. A later `brif` tests the
    // niche discriminant; replacing the param with the non-null `src` would
    // make the None path branch into Some (expected 448, miscompiled as 97).
    use forge_interp::Val;
    let src = r#"
decl @__rust_alloc(i64, i64) -> i64 import
decl @__rust_dealloc(i64, i64, i64) import
decl @memcmp(i64, i64, i64) -> i32 import
data @src_bytes local rodata align 1 = "abc"
data @kw_bytes local rodata align 1 = "abc"
func @f(i64, i64) -> i64 export {
block0(v0: i64, v1: i64):
  v2 = symbol_addr @src_bytes
  v3 = iconst.i64 0
  v4 = iconst.i64 1
  brif v0, block1, block2(v3)
block1:
  v5 = call @__rust_alloc(v1, v4)
  brif v5, block1b, block_oom
block1b:
  memcpy v5, v2, v1
  jump block2(v5)
block2(v6: i64):
  brif v6, block_some, block_none
block_some:
  v7 = symbol_addr @kw_bytes
  v8 = call @memcmp(v6, v7, v1)
  v9 = load.i8 notrap v6
  call @__rust_dealloc(v6, v1, v4)
  v10 = uext.i64 v9
  v11 = sext.i64 v8
  v12 = iadd v10, v11
  return v12
block_none:
  v13 = iconst.i64 448
  return v13
block_oom: cold
  trap 1
}
"#;
    check_heapfwd_and_o3(
        src,
        false,
        &[
            ("f", vec![Val::u64(0), Val::u64(3)]),
            ("f", vec![Val::u64(1), Val::u64(3)]),
            ("f", vec![Val::u64(1), Val::u64(2)]),
        ],
    );
}

#[test]
fn heap_clone_forwards_nonzero_dangling_const_param() {
    // Non-zero dangling pointer constant (e.g. align = 1 for an empty slice)
    // is still forwarded, and `brif` on the copy pointer folds to true so even
    // a nullable `src` (0 when len == 0) does not spuriously take the else edge
    // (expected 5, would return 999 without brif folding).
    use forge_interp::Val;
    let src_nullsrc = r#"
decl @__rust_alloc(i64, i64) -> i64 import
decl @__rust_dealloc(i64, i64, i64) import
data @s1 local rodata align 1 = "abc"
func @f(i64, i64) -> i64 export {
block0(v0: i64, v1: i64):
  v2 = symbol_addr @s1
  v3 = iconst.i64 0
  v4 = select v0, v2, v3
  v5 = iconst.i64 1
  brif v1, block1, block2(v5)
block1:
  v6 = call @__rust_alloc(v1, v5)
  memcpy v6, v4, v1
  jump block2(v6)
block2(v7: i64):
  brif v7, block3, block9
block3:
  brif v1, block4, block5
block4:
  v9 = load.i8 notrap v7
  call @__rust_dealloc(v7, v1, v5)
  v10 = uext.i64 v9
  return v10
block5:
  v11 = iconst.i64 5
  return v11
block9:
  v12 = iconst.i64 999
  return v12
}
"#;
    check_heapfwd_and_o3(
        src_nullsrc,
        true,
        &[
            ("f", vec![Val::u64(0), Val::u64(0)]),
            ("f", vec![Val::u64(1), Val::u64(3)]),
            ("f", vec![Val::u64(1), Val::u64(0)]),
        ],
    );

    // `brif` passing `pv` on both edges + `memcmp(p, p, n)` + `ptr32` `brif` folding.
    let src_both = r#"
decl @__rust_alloc(i64, i64) -> i64 import
decl @__rust_dealloc(i64, i64, i64) import
decl @memcmp(i64, i64, i64) -> i32 import
data @s local rodata align 1 = "abc"
func @f(i64) -> i64 export {
block0(v1: i64):
  v2 = symbol_addr @s
  v4 = iconst.i64 1
  brif v1, block1, block2(v4)
block1:
  v5 = call @__rust_alloc(v1, v4)
  memcpy v5, v2, v1
  jump block2(v5)
block2(v6: i64):
  brif v6, block3(v6), block4(v6)
block3(v7: i64):
  brif v1, block5, block6
block5:
  v8 = call @memcmp(v7, v7, v1)
  v9 = load.i8 notrap v7
  call @__rust_dealloc(v7, v1, v4)
  v10 = uext.i64 v9
  v11 = sext.i64 v8
  v12 = iadd v10, v11
  return v12
block6:
  v13 = iconst.i64 7
  return v13
block4(v14: i64):
  v15 = iconst.i64 999
  return v15
}
"#;
    check_heapfwd_and_o3(src_both, true, &[("f", vec![Val::u64(3)]), ("f", vec![Val::u64(0)])]);

    let src_ptr32 = r#"
ptr32
decl @__rust_alloc(i32, i32) -> i32 import
decl @__rust_dealloc(i32, i32, i32) import
data @s local rodata align 1 = "abc"
func @f(i32) -> i32 export {
block0(v1: i32):
  v2 = symbol_addr @s
  v4 = iconst.i32 1
  brif v1, block1, block2(v4)
block1:
  v5 = call @__rust_alloc(v1, v4)
  brif v5, block1b, block9
block1b:
  memcpy v5, v2, v1
  jump block2(v5)
block2(v6: i32):
  brif v6, block3, block9
block3:
  brif v1, block5, block6
block5:
  v9 = load.i8 notrap v6
  call @__rust_dealloc(v6, v1, v4)
  v10 = uext.i32 v9
  return v10
block6:
  v13 = iconst.i32 7
  return v13
block9:
  v14 = iconst.i32 999
  return v14
}
"#;
    let m_ptr32 = heapfwd_with_attrs(src_ptr32);
    let t_ptr32 = text(&m_ptr32, "f");
    assert_not(&t_ptr32, "__rust_alloc");
    assert_has(&t_ptr32, "iconst.i32 1");
    check_heapfwd_and_o3(src_ptr32, true, &[("f", vec![Val::i32(0)])]);
}

#[test]
fn heap_clone_is_kept_when_src_redefined_across_loop() {
    // `pv` carries the copy across a loop header that redefines `src` on the
    // backedge (`s0` -> `s1`). Run with real `fnattr` summaries (where
    // `__rust_alloc` is `no_write`) and a real allocator so the loop check
    // itself is exercised (without it, both cases miscompile 97 -> 120).
    use forge_interp::Val;
    let src_param = r#"
decl @__rust_alloc(i64, i64) -> i64 import
decl @__rust_dealloc(i64, i64, i64) import
data @s0 local rodata align 1 = "abc"
data @s1 local rodata align 1 = "xyz"
func @f(i64) -> i64 export {
block0(v0: i64):
  v1 = iconst.i64 0
  v2 = iconst.i64 1
  v3 = symbol_addr @s0
  v4 = symbol_addr @s1
  jump block1(v1, v2, v3)
block1(v5: i64, v6: i64, v7: i64):
  brif v5, block3, block2
block2:
  v8 = call @__rust_alloc(v0, v2)
  memcpy v8, v7, v0
  jump block1(v2, v8, v4)
block3:
  v9 = load.i8 notrap v6
  call @__rust_dealloc(v6, v0, v2)
  v10 = uext.i64 v9
  return v10
}
"#;
    check_heapfwd_and_o3(src_param, false, &[("f", vec![Val::u64(3)])]);

    // `src` is a result in a body block strictly dominated by the loop header
    // owning `pv`, read via `nonnull(pv)`.
    let src_result = r#"
decl @__rust_alloc(i64, i64) -> i64 import
decl @__rust_dealloc(i64, i64, i64) import
data @s0 local rodata align 1 = "abc"
data @s1 local rodata align 1 = "xyz"
func @f(i64) -> i64 export {
block0(v0: i64):
  v1 = iconst.i64 0
  v2 = iconst.i64 1
  v3 = symbol_addr @s0
  v4 = symbol_addr @s1
  jump block1(v1, v2)
block1(v5: i64, v6: i64):
  jump block2
block2:
  v12 = select v5, v4, v3
  brif v5, block4, block3
block3:
  v8 = call @__rust_alloc(v0, v2)
  memcpy v8, v12, v0
  jump block1(v2, v8)
block4:
  v15 = nonnull.i64 v6
  v9 = load.i8 notrap v15
  call @__rust_dealloc(v15, v0, v2)
  v14 = uext.i64 v9
  return v14
}
"#;
    check_heapfwd_and_o3(src_result, false, &[("f", vec![Val::u64(3)])]);
}

#[test]
fn heap_clone_clears_aligned_and_readonly_flags_and_keeps_volatile() {
    // Rewriting a load from an aligned heap copy onto an unaligned or later-
    // mutated `src` must drop `aligned` and `readonly` flags; volatile loads
    // must not be forwarded at all.
    let src_flags = r#"
decl @__rust_alloc(i64, i64) -> i64 import
decl @__rust_dealloc(i64, i64, i64) import
func @f(i64) -> i64 export {
block0(v0: i64):
  v1 = iconst.i64 8
  v2 = call @__rust_alloc(v1, v1)
  memcpy v2, v0, v1
  v3 = load.i64 notrap aligned readonly v2
  call @__rust_dealloc(v2, v1, v1)
  return v3
}
"#;
    let t = text(&heapfwd_with_attrs(src_flags), "f");
    assert_not(&t, "__rust_alloc");
    assert_not(&t, "aligned");
    assert_not(&t, "readonly");
    assert_has(&t, "load.i64 notrap v0");

    let src_vol = src_flags.replace("load.i64 notrap aligned readonly v2", "load.i64 volatile v2");
    let t = text(&heapfwd_with_attrs(&src_vol), "f");
    assert_has(&t, "__rust_alloc");
}

#[test]
fn heap_clone_is_kept_when_alloc_size_is_in_copy_set() {
    // If a loop param in the copy-pointer set is also passed as `__rust_alloc`'s
    // size argument, `i == ai` must reject the candidate instead of skipping it.
    // Branch on `v5` itself so the `Brif` use is accepted and execution actually
    // reaches the `i == ai` check.
    let src = r#"
decl @__rust_alloc(i64, i64) -> i64 import
func @f(i64) -> i8 export {
block0(v0: i64):
  v2 = iconst.i64 8
  jump block1(v2)
block1(v3: i64):
  v4 = iconst.i64 1
  v5 = call @__rust_alloc(v3, v4)
  memcpy v5, v0, v3
  v6 = load.i8 notrap v5
  brif v5, block1(v5), block2
block2:
  return v6
}
"#;
    let t = text(&heapfwd_with_attrs(src), "f");
    assert_has(&t, "__rust_alloc");
}

#[test]
fn tag_split_keeps_semantics() {
    // An inlined Option<enum>: the tag is constant on two of three edges
    // and tested twice below the merge.
    use forge_interp::Val;
    let src = r#"
func @f(i64, i64) -> i64 export {
block0(v0: i64, v1: i64):
  v2 = iconst.i64 0
  v3 = icmp eq v0, v2
  brif v3, block1, block2
block1:
  v4 = iconst.i64 255
  jump block4(v4, v1)
block2:
  v5 = iconst.i64 1
  v6 = icmp eq v0, v5
  brif v6, block3, block5
block3:
  v7 = iconst.i64 2
  jump block4(v7, v1)
block5:
  v8 = iconst.i64 1
  v9 = band v1, v8
  jump block4(v9, v0)
block4(v10: i64, v11: i64):
  v12 = iconst.i64 255
  v13 = icmp eq v10, v12
  brif v13, block6, block7
block6:
  return v2
block7:
  v14 = iconst.i64 2
  v15 = icmp eq v10, v14
  brif v15, block8, block9
block8:
  v16 = iadd v11, v11
  return v16
block9:
  v17 = iadd v11, v10
  return v17
}
"#;
    let runs: Vec<(&str, Vec<Val>)> = [(0, 5), (1, 5), (2, 6), (3, 7), (7, 0)].iter().map(|&(a, b)| ("f", vec![Val::u64(a), Val::u64(b)])).collect();
    let m = opt(src, OptLevel::O3, &runs);
    let _ = m;
}

#[test]
fn loop_over_constant_str_chars_is_peeled_away() {
    // for ch in "ab".chars() { if ch != input[i] { return 0 } } return 1,
    // with a data-dependent step (UTF-8 width).
    use forge_interp::Val;
    let src = r#"
data @tok local rodata align 1 = "ab"
func @f(i64) -> i64 export {
block0(v0: i64):
  v1 = symbol_addr @tok
  v2 = symbol_addr @tok+2
  v3 = iconst.i64 0
  jump block1(v1, v3)
block1(v4: i64, v5: i64):
  v6 = icmp eq v4, v2
  brif v6, block5, block2
block2:
  v7 = load.i8 notrap v4
  v8 = iconst.i8 128
  v9 = icmp ult v7, v8
  v10 = iconst.i64 1
  v11 = iconst.i64 2
  v12 = select v9, v10, v11
  v13 = iadd v0, v5
  v14 = load.i8 notrap v13
  v15 = icmp ne v7, v14
  brif v15, block4, block3
block3:
  v16 = iadd v4, v12
  v17 = iadd v5, v10
  jump block1(v16, v17)
block4:
  return v3
block5:
  v18 = iconst.i64 1
  return v18
}
"#;
    let m = passes(src, &["peel", "dce"]);
    let t = text(&m, "f");
    assert_not(&t, "@tok");
    let _ = Val::i64(0);
}

/// A partition loop: compares each element of `v` (param 0) with the pivot
/// `v[k]` (read once before the loop) and writes into `scratch` (param 1).
const PARTITION: &str = r#"
decl @opaque() import
func @f(i64, i64, i64, i64) -> i64 export {
block0(v0: i64, v1: i64, v2: i64, v3: i64):
  v4 = iconst.i64 3
  v5 = ishl v3, v4
  v6 = iadd v0, v5
  v7 = load.i64 notrap v6
  v8 = iconst.i64 0
  jump block1(v8, v8)
block1(v9: i64, v10: i64):
  v11 = icmp ult v9, v2
  brif v11, block2, block3
block2:
  v12 = ishl v9, v4
  v13 = iadd v0, v12
  v14 = load.i64 notrap v13
  v15 = load.i64 notrap v6
  v16 = icmp ult v14, v15
  v17 = uext.i64 v16
  v18 = ishl v10, v4
  v19 = iadd DST, v18
  store v14, v19
  CALL
  v20 = iadd v10, v17
  v21 = iconst.i64 1
  v22 = iadd v9, v21
  jump block1(v22, v20)
block3:
  v23 = iadd v10, v7
  return v23
}
"#;

fn partition(dst: &str, call: bool, noalias: &[u32]) -> String {
    let src = PARTITION.replace("DST", dst).replace("  CALL\n", if call { "  call @opaque()\n" } else { "" });
    let mut m = parse(&src);
    for b in m.bodies.iter_mut().flatten() {
        b.noalias_args = noalias.to_vec();
    }
    let decls = m.decls.clone();
    let cx = PassCtx { decls: &decls, level: OptLevel::O2, attrs: None };
    for b in m.bodies.iter_mut().flatten() {
        run_pass("licm", b, &cx);
        forge_ir::verify::verify_function(b, Some(&decls)).unwrap();
    }
    text(&m, "f")
}

#[test]
fn licm_hoists_pivot_load_past_stores_to_another_noalias_slice() {
    // The pivot load `v15` leaves the loop: stores go through param 1.
    let t = partition("v1", false, &[0, 1]);
    let body = t.split("block2:").nth(1).unwrap().split("block3:").next().unwrap();
    assert!(!body.contains("load.i64 notrap v6"), "{t}");
}

#[test]
fn licm_keeps_pivot_load_without_noalias_or_with_a_call() {
    for (dst, call, na) in [("v1", false, &[][..]), ("v0", false, &[0, 1][..]), ("v1", true, &[][..]), ("v0", true, &[0, 1][..])] {
        let t = partition(dst, call, na);
        let body = t.split("block2:").nth(1).unwrap().split("block3:").next().unwrap();
        assert!(body.contains("load.i64 notrap v6"), "{dst} {call} {na:?}\n{t}");
    }
}

/// A call in the loop that is handed neither slice cannot write the pivot:
/// what a `noalias` param points to is only reached through that param.
#[test]
fn licm_hoists_pivot_load_past_a_call_not_given_the_noalias_slice() {
    let t = partition("v1", true, &[0, 1]);
    let body = t.split("block2:").nth(1).unwrap().split("block3:").next().unwrap();
    assert!(!body.contains("load.i64 notrap v6"), "{t}");
}


/// std's cyclic Lomuto partition shape: the pivot `v[0]`, a counter `v10`
/// (from 0, `+= is_less`) indexing `v[1..]`, and a pointer `v9` from
/// `v + 16` up by 16 that writes `v9 - 8`. START / STEP / BASE vary.
const LOMUTO: &str = r#"
func @f(i64, i64) -> i64 export {
block0(v0: i64, v1: i64):
  v2 = load.i64 notrap v0
  v3 = iconst.i64 3
  v4 = iconst.i64 START
  v5 = iadd v0, v4
  v6 = iconst.i64 0
  v7 = iconst.i64 BASE
  v8 = iadd v0, v7
  jump block1(v5, v6)
block1(v9: i64, v10: i64):
  v11 = icmp ult v9, v1
  brif v11, block2, block3
block2:
  v12 = load.i64 notrap v0
  v13 = load.i64 notrap v9
  v14 = icmp ult v13, v12
  v15 = ishl v10, v3
  v16 = iadd v8, v15
  v17 = load.i64 v16
  store v17, v9-8
  store v13, v16
  v18 = uext.i64 v14
  v19 = iadd v10, v18
  v20 = iconst.i64 STEP
  v21 = iadd v9, v20
  jump block1(v21, v19)
block3:
  return v10
}
"#;

fn lomuto(start: i64, step: i64, base: i64) -> String {
    let src = LOMUTO.replace("START", &start.to_string()).replace("STEP", &step.to_string()).replace("BASE", &base.to_string());
    let m = passes(&src, &["licm"]);
    text(&m, "f")
}

#[test]
fn licm_hoists_pivot_load_past_stores_above_it() {
    // Every store is at or above v0 + 8: the load of v0 leaves the loop.
    let t = lomuto(16, 16, 8);
    let body = t.split("block2:").nth(1).unwrap().split("block3:").next().unwrap();
    assert!(!body.contains("load.i64 notrap v0"), "{t}");
}

#[test]
fn licm_keeps_pivot_load_when_a_store_may_reach_it() {
    // A store at v9 - 8 = v0 + 0 on the first turn, a pointer going down,
    // or a counter-indexed store from v0 itself.
    for (start, step, base) in [(8, 16, 8), (16, -16, 8), (16, 16, 0)] {
        let t = lomuto(start, step, base);
        let body = t.split("block2:").nth(1).unwrap().split("block3:").next().unwrap();
        assert!(body.contains("load.i64 notrap v0"), "{start} {step} {base}\n{t}");
    }
}

#[test]
fn reversed_index_bounds_check_is_removed() {
    // for i in 0..n { a[n - 1 - i] }: the check `n - 1 - i < n` follows
    // from `i < n`.
    use forge_interp::Val;
    let src = r#"
decl @panic() import cold noreturn
func @f(i64) -> i64 export {
block0(v0: i64):
  v1 = iconst.i64 0
  jump block1(v1, v1)
block1(v2: i64, v3: i64):
  v4 = icmp ult v2, v0
  brif v4, block2, block5
block2:
  v5 = iconst.i64 -1
  v6 = iadd v0, v5
  v7 = isub v6, v2
  v8 = icmp ugt v0, v7
  brif v8, block3, block4
block3:
  v9 = iadd v3, v7
  v10 = iconst.i64 1
  v11 = iadd v2, v10
  jump block1(v11, v9)
block4: cold
  call @panic()
  trap 1
block5:
  return v3
}
"#;
    let runs = [("f", vec![Val::u64(0)]), ("f", vec![Val::u64(5)])];
    let m = opt(src, OptLevel::O2, &runs);
    assert_not(&text(&m, "f"), "@panic");
}

#[test]
fn runtime_unrolling_with_split_accumulators_keeps_results() {
    // count and sum over i in 0..n (top-tested), and a bottom-tested loop.
    use forge_interp::Val;
    let top = r#"
func @f(i64) -> i64 export {
block0(v0: i64):
  v1 = iconst.i64 0
  jump block1(v1, v1, v1)
block1(v2: i64, v3: i64, v4: i64):
  v5 = icmp ne v2, v0
  brif v5, block2, block3
block2:
  v6 = iconst.i64 3
  v7 = band v2, v6
  v8 = iconst.i64 0
  v9 = icmp eq v7, v8
  v10 = uext.i64 v9
  v11 = iadd v3, v10
  v12 = imul v2, v2
  v13 = iadd v4, v12
  v14 = iconst.i64 1
  v15 = iadd v2, v14
  jump block1(v15, v11, v13)
block3:
  v16 = iconst.i64 1000
  v17 = imul v3, v16
  v18 = iadd v17, v4
  return v18
}
"#;
    let bottom = r#"
func @f(i64) -> i64 export {
block0(v0: i64):
  v1 = iconst.i64 0
  v20 = icmp eq v0, v1
  brif v20, block3(v1), block1(v1, v1)
block1(v2: i64, v4: i64):
  v12 = imul v2, v2
  v13 = iadd v4, v12
  v14 = iconst.i64 1
  v15 = iadd v2, v14
  v5 = icmp ne v15, v0
  brif v5, block1(v15, v13), block3(v13)
block3(v18: i64):
  return v18
}
"#;
    for src in [top, bottom] {
        let runs: Vec<(&str, Vec<Val>)> = (0..12).map(|n| ("f", vec![Val::u64(n)])).collect();
        let m = passes(src, &["runroll", "cfg_simplify", "instcombine", "dce"]);
        let t = text(&m, "f");
        assert!(t.matches("imul").count() >= 4, "not unrolled:\n{t}");
        check_runs(src, &m, &runs);
    }
}

#[test]
fn runtime_unrolling_of_down_counting_loops_tests_the_distance_to_the_end() {
    // p runs from 9n down to n in steps of -8 (a reversed slice iterator):
    // the unrolled copies may run only while p - end >= 32. Testing
    // `end - p uge -32` let them run past `end` (found by self-hosting:
    // `Vec::extend(xs.iter().rev())` in forge-aarch64 wrote out of bounds).
    use forge_interp::Val;
    let top = r#"
func @f(i64) -> i64 export {
block0(v0: i64):
  v1 = iconst.i64 0
  v30 = iconst.i64 3
  v32 = ishl v0, v30
  v31 = iadd v32, v0
  jump block1(v31, v1)
block1(v2: i64, v4: i64):
  v5 = icmp ne v2, v0
  brif v5, block2, block3
block2:
  v12 = imul v2, v2
  v13 = iadd v4, v12
  v14 = iconst.i64 -8
  v15 = iadd v2, v14
  jump block1(v15, v13)
block3:
  return v4
}
"#;
    let bottom = r#"
func @f(i64) -> i64 export {
block0(v0: i64):
  v1 = iconst.i64 0
  v30 = iconst.i64 3
  v32 = ishl v0, v30
  v31 = iadd v32, v0
  v20 = icmp eq v0, v1
  brif v20, block3(v1), block1(v31, v1)
block1(v2: i64, v4: i64):
  v12 = imul v2, v2
  v13 = iadd v4, v12
  v14 = iconst.i64 -8
  v15 = iadd v2, v14
  v5 = icmp ne v15, v0
  brif v5, block1(v15, v13), block3(v13)
block3(v18: i64):
  return v18
}
"#;
    for src in [top, bottom] {
        let runs: Vec<(&str, Vec<Val>)> = (0..14).map(|n| ("f", vec![Val::u64(n)])).collect();
        let m = passes(src, &["runroll", "cfg_simplify", "instcombine", "dce"]);
        let t = text(&m, "f");
        assert!(t.matches("imul").count() >= 4, "not unrolled:\n{t}");
        check_runs(src, &m, &runs);
    }
    // A step whose fourfold wraps (2^62 * 4 = 0) has no usable guard.
    let wraps = top.replace("iconst.i64 -8", "iconst.i64 4611686018427387904");
    let m = passes(&wraps, &["runroll", "cfg_simplify", "instcombine", "dce"]);
    assert_eq!(text(&m, "f").matches("imul").count(), 1);
}

#[test]
fn whitespace_tests_become_a_bit_test_and_decoded_chars_skip_the_none_check() {
    // f(c) = is ascii whitespace (c == 32 || c - 9 <= 4) ? 1 : 0, after a
    // join whose incoming values are bounded (never the -1 "None" niche).
    use forge_interp::Val;
    let src = r#"
func @f(i32, i8) -> i64 export {
block0(v0: i32, v1: i8):
  brif v1, block1, block2
block1:
  v2 = iconst.i32 127
  v3 = band v0, v2
  jump block3(v3)
block2:
  v4 = iconst.i32 63
  v5 = band v0, v4
  v6 = iconst.i32 6
  v7 = ishl v5, v6
  jump block3(v7)
block3(v8: i32):
  v9 = iconst.i32 4294967295
  v10 = icmp ne v8, v9
  brif v10, block4, block7
block4:
  v11 = iconst.i32 32
  v12 = icmp eq v8, v11
  brif v12, block6, block5
block5:
  v13 = iconst.i32 4294967287
  v14 = iadd v8, v13
  v15 = iconst.i32 4
  v16 = icmp ule v14, v15
  brif v16, block6, block7
block6:
  v17 = iconst.i64 1
  return v17
block7:
  v18 = iconst.i64 0
  return v18
}
"#;
    let mut runs = Vec::new();
    for c in [0u32, 8, 9, 10, 13, 14, 31, 32, 33, 64, 127, 200, 0xffff_ffff] {
        for k in [0u8, 1] {
            runs.push(("f", vec![Val::new(forge_ir::Type::I32, c as u128), Val::new(forge_ir::Type::I8, k as u128)]));
        }
    }
    let m = passes(src, &["jump_thread"]);
    check_runs(src, &m, &runs);
    let t = text(&m, "f");
    assert_not(&t, "4294967295");
    assert!(t.contains("ushr"), "{t}");
}

#[test]
fn a_constant_used_below_a_block_does_not_stop_its_threading() {
    // block3 switches on a param that is a constant on both edges; its
    // `1` is used in several successors and past their join.
    use forge_interp::Val;
    let src = r#"
func @f(i64, i64) -> i64 export {
block0(v0: i64, v1: i64):
  v2 = iconst.i64 0
  v3 = icmp eq v0, v2
  brif v3, block1, block2
block1:
  v4 = iconst.i8 0
  jump block3(v4)
block2:
  v5 = iconst.i8 1
  jump block3(v5)
block3(v6: i8):
  v7 = iconst.i64 1
  switch v6, block6 [0: block4, 1: block5]
block4:
  v8 = iadd v1, v7
  jump block7(v8)
block5:
  v9 = isub v1, v7
  jump block7(v9)
block6:
  jump block7(v1)
block7(v10: i64):
  v11 = iadd v10, v7
  return v11
}
"#;
    let runs: Vec<_> = [0u64, 1, 7].iter().map(|&a| ("f", vec![Val::u64(a), Val::u64(40)])).collect();
    let m = passes(src, &["jump_thread"]);
    check_runs(src, &m, &runs);
    assert_not(&text(&m, "f"), "switch");
}

#[test]
fn threading_folds_cleanup_parameters_before_the_invoking_call() {
    // Both edge transformations must materialize their replacement values
    // before a call that can transfer directly to this cleanup.
    for expr in ["v6 = trunc.i8 v4", "v7 = iconst.i64 150\n  v6 = icmp ult v4, v7"] {
        let src = format!(r#"
unwind
decl @may_unwind() import
func @f(i8) -> i8 export {{
block0(v0: i8):
  brif v0, block1, block2
block1:
  v1 = iconst.i64 101
  call @may_unwind()
  invoke block3, unwind block4(v1)
block2:
  v2 = iconst.i64 202
  call @may_unwind()
  invoke block3, unwind block4(v2)
block3:
  v3 = iconst.i8 0
  return v3
block4(v4: i64): cold
  v5 = landingpad
  {expr}
  return v6
}}
"#);
        let m = passes(&src, &["jump_thread"]);
        assert_not(&text(&m, "f"), "trunc.i8");
        let f = m.body(m.decls.func_by_name("f").unwrap()).unwrap();
        assert!(!forge_ir::unwind::has_invoke_tail(f));
    }
}

#[test]
fn threading_lifts_cleanup_constants_before_the_entry_invoke() {
    // A constant shared below a threaded cleanup must be available even
    // when the entry call unwinds. Putting it just before `invoke` would
    // make split_invoke_tails move it onto the normal edge only.
    let src = r#"
unwind
decl @may_unwind() import
func @f(i64) -> i64 export {
block0(v0: i64):
  call @may_unwind()
  invoke block1, unwind block2
block1:
  return v0
block2: cold
  v1 = landingpad
  v2 = iconst.i8 0
  jump block3(v2)
block3(v3: i8): cold
  v4 = iconst.i64 1
  switch v3, block6 [0: block4, 1: block5]
block4: cold
  v5 = iadd v0, v4
  jump block7(v5)
block5: cold
  v6 = isub v0, v4
  jump block7(v6)
block6: cold
  jump block7(v0)
block7(v7: i64): cold
  v8 = iadd v7, v4
  return v8
}
"#;
    let m = passes(src, &["jump_thread"]);
    assert_not(&text(&m, "f"), "switch");
    let f = m.body(m.decls.func_by_name("f").unwrap()).unwrap();
    assert!(!forge_ir::unwind::has_invoke_tail(f));
}

#[test]
fn single_store_slot_bytes_are_forwarded_past_memcmp() {
    // A searcher-like slot: the needle (offset 0) goes to memcmp, its
    // length (offset 8) is written once; the loop reloads the length.
    use forge_interp::Val;
    let src = r#"
decl @memcmp(i64, i64, i64) -> i32 import
func @f(i64, i64) -> i64 export {
  ss0 = slot 16 align 8
block0(v0: i64, v1: i64):
  v2 = stack_addr ss0
  v3 = iconst.i64 59
  store notrap aligned v3, v2
  v4 = iconst.i64 1
  store notrap aligned v4, v2+8
  v5 = iconst.i64 0
  jump block1(v5, v5)
block1(v6: i64, v7: i64):
  v8 = icmp ult v6, v1
  brif v8, block2, block3
block2:
  v9 = load.i8 notrap v2+8
  v10 = uext.i64 v9
  v11 = iadd v0, v6
  v12 = call @memcmp(v11, v2, v10)
  v20 = iconst.i32 0
  v13 = icmp eq v12, v20
  v14 = uext.i64 v13
  v15 = iadd v7, v14
  v16 = iadd v6, v10
  jump block1(v16, v15)
block3:
  return v7
}
"#;
    let m = passes(src, &["sroa", "instcombine", "dce"]);
    let t = text(&m, "f");
    assert_not(&t, "memcmp");
    assert_not(&t, "v2+8");
    let _ = Val::u64(0);
}

#[test]
fn slot_written_through_an_unknown_offset_is_not_forwarded() {
    let src = r#"
func @f(i64) -> i64 export {
  ss0 = slot 16 align 8
block0(v0: i64):
  v1 = stack_addr ss0
  v2 = iconst.i64 1
  store notrap aligned v2, v1+8
  v3 = iadd v1, v0
  v4 = iconst.i8 7
  store notrap v4, v3
  v5 = load.i8 notrap v1+8
  v6 = uext.i64 v5
  return v6
}
"#;
    let m = passes(src, &["sroa"]);
    assert_has(&text(&m, "f"), "load.i8");
}

#[test]
fn inlined_resumes_forward_to_handlers_with_prefixes_and_parameters() {
    for catch in [false, true] {
        let edge = if catch { "catch" } else { "unwind" };
        let finish = if catch { "return v3" } else { "call @_Unwind_Resume(v4)\n  trap 1" };
        let src = format!(r#"
unwind
decl @__forge_test_throw(i64) import cold
decl @_Unwind_Resume(ptr) import cold
decl @sink(i64) import nounwind
func @f(i64) -> i64 export {{
block0(v0: i64):
  v10 = iconst.i64 1
  v11 = band v0, v10
  call @__forge_test_throw(v11)
  invoke block1, {edge} block2
block1:
  v12 = iconst.i64 2
  v13 = band v0, v12
  v14 = ushr v13, v10
  call @__forge_test_throw(v14)
  invoke block7, {edge} block6
block6: cold
  v5 = landingpad
  call @_Unwind_Resume(v5)
  invoke block3, {edge} block4(v0)
block7:
  v15 = iconst.i64 4
  v16 = band v0, v15
  v17 = ushr v16, v12
  call @__forge_test_throw(v17)
  invoke block5, {edge} block4(v0)
block5:
  return v0
block2: cold
  v1 = landingpad
  call @_Unwind_Resume(v1)
  invoke block3, {edge} block4(v0)
block3: cold
  trap 1
block4(v2: i64): cold
  v3 = iadd v2, v2
  v4 = landingpad
  call @sink(v3)
  {finish}
}}
"#);
        let m = passes(&src, &["chain_resumes"]);
        let runs: Vec<_> = (0..9).map(|x| ("f", vec![Val::i64(x)])).collect();
        check_runs(&src, &m, &runs);
        assert_eq!(text(&m, "f").matches("call @_Unwind_Resume").count(), usize::from(!catch));
        // Repeating the pass must neither split again nor lose parameters.
        let mut again = m.clone();
        let cx = PassCtx { decls: &m.decls, level: OptLevel::O2, attrs: None };
        assert!(!crate::cfg_simplify::chain_resumes(again.bodies.iter_mut().flatten().next().unwrap(), &cx));
    }
}

#[test]
fn fsched_keeps_cleanup_values_before_the_invoking_call() {
    let src = r#"
unwind
decl @may_unwind(i64) import
func @f(i64) -> i64 export {
block0(v0: i64):
  v1 = iconst.i64 1
  v2 = iadd v0, v1
  call @may_unwind(v0)
  invoke block1, unwind block2
block1:
  return v2
block2: cold
  v3 = landingpad
  return v2
}
"#;
    let m = passes(src, &["fsched"]);
    let f = m.body(m.decls.func_by_name("f").unwrap()).unwrap();
    assert!(!forge_ir::unwind::has_invoke_tail(f));
}

#[test]
fn fsched_pressure_does_not_schedule_the_invoke_before_cleanup_values() {
    let src = r#"
unwind
decl @may_unwind(f64, f64, f64, f64, f64, f64) import
func @f(i64, f64) -> i64 export {
block0(v0: i64, v1: f64):
  v2 = iadd v0, v0
  v3 = fdiv v1, v1
  v4 = fdiv v1, v1
  v5 = fdiv v1, v1
  v6 = fdiv v1, v1
  v7 = fdiv v1, v1
  v8 = fdiv v1, v1
  call @may_unwind(v3, v4, v5, v6, v7, v8)
  invoke block1, unwind block2
block1:
  return v2
block2: cold
  v9 = landingpad
  return v2
}
"#;
    let m = passes(src, &["fsched"]);
    let f = m.body(m.decls.func_by_name("f").unwrap()).unwrap();
    assert!(!forge_ir::unwind::has_invoke_tail(f));
}

#[test]
fn fsched_moves_division_chains_first_and_keeps_results() {
    // Two independent dt / (d * sqrt(d)) chains with stores between: the
    // second chain moves up, memory order and results stay.
    use forge_interp::Val;
    let src = r#"
func @f(i64, f64, f64) -> f64 export {
block0(v0: i64, v1: f64, v2: f64):
  v3 = fmul v1, v1
  v4 = sqrt.f64 v3
  v5 = fmul v3, v4
  v6 = fdiv v2, v5
  v7 = fmul v6, v1
  store v7, v0
  v8 = load.f64 v0+8
  v9 = fadd v8, v7
  store v9, v0+8
  v10 = fadd v1, v2
  v11 = fmul v10, v10
  v12 = sqrt.f64 v11
  v13 = fmul v11, v12
  v14 = fdiv v2, v13
  v15 = fmul v14, v9
  store v15, v0+16
  v16 = fadd v15, v7
  return v16
}
"#;
    let m = passes(src, &["fsched"]);
    let t = text(&m, "f");
    // The second chain's square root now precedes the first store.
    assert!(t.find("v12 = sqrt").unwrap() < t.find("store v7").unwrap(), "{t}");
    // Memory operations keep their order.
    let (s1, l, s2, s3) = (t.find("store v7").unwrap(), t.find("load.f64").unwrap(), t.find("store v9").unwrap(), t.find("store v15").unwrap());
    assert!(s1 < l && l < s2 && s2 < s3, "{t}");
    let _ = Val::u64(0);
}

#[test]
fn fsched_starts_every_division_chain_before_the_updates() {
    // Three n-body pairs: each pair's differences stay live until its
    // velocity updates. Past the pressure cap the third pair used to wait
    // for the first pairs' updates; a ready chain to the divider now goes
    // first.
    use forge_interp::Val;
    let src = r#"
func @f(i64, f64, f64, f64, f64, f64, f64, f64, f64, f64, f64, f64, f64, f64) -> f64 export {
block0(v0: i64, v1: f64, v2: f64, v3: f64, v4: f64, v5: f64, v6: f64, v7: f64, v8: f64, v9: f64, v10: f64, v11: f64, v12: f64, v13: f64):
  v14 = fsub v1, v2
  v15 = fsub v2, v3
  v16 = fsub v3, v1
  v17 = fmul v14, v14
  v18 = fmul v15, v15
  v19 = fadd v17, v18
  v20 = fmul v16, v16
  v21 = fadd v19, v20
  v22 = sqrt.f64 v21
  v23 = fmul v21, v22
  v24 = fdiv v7, v23
  v25 = fmul v14, v24
  v26 = fsub v8, v25
  v27 = fmul v15, v24
  v28 = fsub v9, v27
  v29 = fmul v16, v24
  v30 = fsub v10, v29
  v31 = fsub v1, v4
  v32 = fsub v4, v6
  v33 = fsub v6, v1
  v34 = fmul v31, v31
  v35 = fmul v32, v32
  v36 = fadd v34, v35
  v37 = fmul v33, v33
  v38 = fadd v36, v37
  v39 = sqrt.f64 v38
  v40 = fmul v38, v39
  v41 = fdiv v7, v40
  v42 = fmul v31, v41
  v43 = fsub v11, v42
  v44 = fmul v32, v41
  v45 = fsub v12, v44
  v46 = fmul v33, v41
  v47 = fsub v13, v46
  v48 = fsub v4, v5
  v49 = fsub v5, v6
  v50 = fsub v6, v4
  v51 = fmul v48, v48
  v52 = fmul v49, v49
  v53 = fadd v51, v52
  v54 = fmul v50, v50
  v55 = fadd v53, v54
  v56 = sqrt.f64 v55
  v57 = fmul v55, v56
  v58 = fdiv v7, v57
  v59 = fmul v48, v58
  v60 = fsub v26, v59
  v61 = fmul v49, v58
  v62 = fsub v28, v61
  v63 = fmul v50, v58
  v64 = fsub v30, v63
  store v60, v0
  store v62, v0+8
  store v64, v0+16
  store v43, v0+24
  store v45, v0+32
  store v47, v0+40
  return v58
}
func @main(f64, f64, f64, f64, f64, f64, f64) -> f64, f64, f64, f64 export {
  ss0 = slot 48 align 8
block0(v0: f64, v1: f64, v2: f64, v3: f64, v4: f64, v5: f64, v6: f64):
  v7 = stack_addr ss0
  v8 = call @f(v7, v0, v1, v2, v3, v4, v5, v6, v1, v2, v3, v4, v5, v0)
  v9 = load.f64 v7
  v10 = load.f64 v7+16
  v11 = load.f64 v7+40
  return v8, v9, v10, v11
}
"#;
    let m = passes(src, &["fsched"]);
    let t = text(&m, "f");
    let first_update = t.find("fsub v8,").unwrap();
    let roots: Vec<usize> = t.match_indices("= sqrt").map(|(at, _)| at).collect();
    assert_eq!(roots.len(), 3, "{t}");
    assert!(roots.iter().all(|&at| at < first_update), "a square root after the first update:\n{t}");
    let args = [1.5, -0.25, 3.0, 0.75, 2.0, -1.0, 0.01].map(Val::f64).to_vec();
    check_runs(src, &m, &[("main", args)]);
}

#[test]
fn fsched_orders_a_recurrence_by_its_steady_state() {
    // Mandelbrot's inner loop as written: the escape test's sum and
    // `tr - ti` come before `zr * zi`, which starts the longest chain to
    // the next turn (`zi`, then its square). In the steady state it starts
    // first.
    use forge_interp::Val;
    let src = r#"
func @f(f64, f64) -> i32 export {
block0(v0: f64, v1: f64):
  v2 = fconst.f64 0x0000000000000000
  v3 = iconst.i32 0
  jump block1(v2, v2, v2, v2, v3)
block1(v10: f64, v11: f64, v12: f64, v13: f64, v14: i32):
  v15 = fadd v12, v13
  v16 = fsub v12, v13
  v17 = fmul v10, v11
  v18 = fadd v17, v17
  v19 = fadd v18, v1
  v20 = fadd v16, v0
  v21 = fmul v20, v20
  v22 = fmul v19, v19
  v23 = iconst.i32 1
  v24 = iadd v14, v23
  v25 = fconst.f64 0x4010000000000000
  v26 = fcmp le v15, v25
  v27 = iconst.i32 50
  v28 = icmp ult v24, v27
  v29 = band v26, v28
  brif v29, block1(v20, v19, v21, v22, v24), block2
block2:
  return v24
}
"#;
    let m = passes(src, &["fsched"]);
    let t = text(&m, "f");
    // The printer numbers the values in their order in the source: the
    // block's params are v4 to v8.
    let at = |s: &str| t.find(s).unwrap_or_else(|| panic!("{s}:\n{t}"));
    let first = t[at("\nblock1(") + 1..].lines().nth(1).unwrap();
    assert!(first.ends_with("= fmul v4, v5"), "{t}");
    assert!(at("= fmul v4, v5") < at("= fadd v6, v7") && at("= fmul v4, v5") < at("= fsub v6, v7"), "{t}");
    let runs: Vec<_> = [(-0.5, 0.5), (0.3, 0.6), (-1.5, 0.0), (2.0, 2.0)].iter().map(|&(x, y)| ("f", vec![Val::f64(x), Val::f64(y)])).collect();
    check_runs(src, &m, &runs);
}

#[test]
fn ordering_compares_fold_to_operand_compares() {
    // (a, b) < (c, d): cmp chains merge their Orderings, then test Less.
    use forge_interp::Val;
    let src = r#"
func @f(i64, i64, i32, i32) -> i8 export {
block0(v0: i64, v1: i64, v2: i32, v3: i32):
  v4 = icmp ugt v0, v1
  v5 = icmp ult v0, v1
  v6 = isub v4, v5
  brif v6, block2(v6), block1
block1:
  v9 = icmp sgt v2, v3
  v10 = icmp slt v2, v3
  v11 = isub v9, v10
  jump block2(v11)
block2(v12: i8):
  v13 = iconst.i8 255
  v14 = icmp eq v12, v13
  v15 = iconst.i8 254
  v16 = icmp eq v12, v15
  v17 = bor v14, v16
  return v17
}
"#;
    let mut runs = Vec::new();
    for (a, b) in [(1u64, 2u64), (2, 1), (5, 5)] {
        for (c, d) in [(-1i32, 3i32), (3, -1), (7, 7)] {
            runs.push(("f", vec![Val::u64(a), Val::u64(b), Val::new(forge_ir::Type::I32, c as u32 as u128), Val::new(forge_ir::Type::I32, d as u32 as u128)]));
        }
    }
    let m = opt(src, OptLevel::O2, &runs);
    let t = text(&m, "f");
    assert_not(&t, "isub");
}

#[test]
fn i128_bitmap_tests_use_one_64_bit_half() {
    // (C & (1 << x)) != 0 on a 128-bit ASCII class bitmap (C = hi << 64 | lo).
    use forge_interp::Val;
    let src = r#"
func @f(i32) -> i8 export {
block0(v0: i32):
  v3 = uext.i128 v0
  v4 = iconst.i128 1
  v5 = ishl v4, v3
  v6 = iconst.i128 287948901175001088
  v7 = iconst.i128 576460745995190270
  v8 = iconst.i128 64
  v9 = ishl v7, v8
  v10 = bor v6, v9
  v11 = band v5, v10
  v12 = iconst.i128 0
  v13 = icmp ne v11, v12
  return v13
}
"#;
    let runs: Vec<(&str, Vec<Val>)> = [0u32, 1, 47, 48, 57, 58, 63, 64, 65, 95, 97, 122, 123, 127, 128, 175, 200, 255]
        .iter()
        .map(|&x| ("f", vec![Val::new(forge_ir::Type::I32, x as u128)]))
        .collect();
    let m = opt(src, OptLevel::O2, &runs);
    assert_not(&text(&m, "f"), "i128");
}

#[test]
fn partial_inlining_keeps_the_slow_side_out_of_line() {
    // g's fast side (x < 128) is inlined; the big side stays a call of g.
    use forge_interp::Val;
    let src = r#"
func @g(i64) -> i64 local {
block0(v0: i64):
  v1 = iconst.i64 128
  v2 = icmp ult v0, v1
  brif v2, block1, block2
block1:
  v3 = iconst.i64 7
  v4 = iadd v0, v3
  return v4
block2:
  v100 = iconst.i64 3
  v200 = iconst.i64 5
  v101 = imul v100, v0
  v201 = iadd v101, v200
  v102 = imul v101, v0
  v202 = iadd v102, v201
  v103 = imul v102, v0
  v203 = iadd v103, v202
  v104 = imul v103, v0
  v204 = iadd v104, v203
  v105 = imul v104, v0
  v205 = iadd v105, v204
  v106 = imul v105, v0
  v206 = iadd v106, v205
  v107 = imul v106, v0
  v207 = iadd v107, v206
  v108 = imul v107, v0
  v208 = iadd v108, v207
  v109 = imul v108, v0
  v209 = iadd v109, v208
  v110 = imul v109, v0
  v210 = iadd v110, v209
  v111 = imul v110, v0
  v211 = iadd v111, v210
  v112 = imul v111, v0
  v212 = iadd v112, v211
  v113 = imul v112, v0
  v213 = iadd v113, v212
  v114 = imul v113, v0
  v214 = iadd v114, v213
  v115 = imul v114, v0
  v215 = iadd v115, v214
  v116 = imul v115, v0
  v216 = iadd v116, v215
  v117 = imul v116, v0
  v217 = iadd v117, v216
  v118 = imul v117, v0
  v218 = iadd v118, v217
  v119 = imul v118, v0
  v219 = iadd v119, v218
  v120 = imul v119, v0
  v220 = iadd v120, v219
  v121 = imul v120, v0
  v221 = iadd v121, v220
  v122 = imul v121, v0
  v222 = iadd v122, v221
  v123 = imul v122, v0
  v223 = iadd v123, v222
  v124 = imul v123, v0
  v224 = iadd v124, v223
  v125 = imul v124, v0
  v225 = iadd v125, v224
  v126 = imul v125, v0
  v226 = iadd v126, v225
  v127 = imul v126, v0
  v227 = iadd v127, v226
  v128 = imul v127, v0
  v228 = iadd v128, v227
  v129 = imul v128, v0
  v229 = iadd v129, v228
  v130 = imul v129, v0
  v230 = iadd v130, v229
  v131 = imul v130, v0
  v231 = iadd v131, v230
  v132 = imul v131, v0
  v232 = iadd v132, v231
  v133 = imul v132, v0
  v233 = iadd v133, v232
  v134 = imul v133, v0
  v234 = iadd v134, v233
  v135 = imul v134, v0
  v235 = iadd v135, v234
  v136 = imul v135, v0
  v236 = iadd v136, v235
  v137 = imul v136, v0
  v237 = iadd v137, v236
  v138 = imul v137, v0
  v238 = iadd v138, v237
  v139 = imul v138, v0
  v239 = iadd v139, v238
  v140 = imul v139, v0
  v240 = iadd v140, v239
  v141 = imul v140, v0
  v241 = iadd v141, v240
  v142 = imul v141, v0
  v242 = iadd v142, v241
  v143 = imul v142, v0
  v243 = iadd v143, v242
  v144 = imul v143, v0
  v244 = iadd v144, v243
  v145 = imul v144, v0
  v245 = iadd v145, v244
  v146 = imul v145, v0
  v246 = iadd v146, v245
  v147 = imul v146, v0
  v247 = iadd v147, v246
  v148 = imul v147, v0
  v248 = iadd v148, v247
  v149 = imul v148, v0
  v249 = iadd v149, v248
  v150 = imul v149, v0
  v250 = iadd v150, v249
  v151 = imul v150, v0
  v251 = iadd v151, v250
  v152 = imul v151, v0
  v252 = iadd v152, v251
  v153 = imul v152, v0
  v253 = iadd v153, v252
  v154 = imul v153, v0
  v254 = iadd v154, v253
  v155 = imul v154, v0
  v255 = iadd v155, v254
  v156 = imul v155, v0
  v256 = iadd v156, v255
  v157 = imul v156, v0
  v257 = iadd v157, v256
  v158 = imul v157, v0
  v258 = iadd v158, v257
  v159 = imul v158, v0
  v259 = iadd v159, v258
  v160 = imul v159, v0
  v260 = iadd v160, v259
  v161 = imul v160, v0
  v261 = iadd v161, v260
  v162 = imul v161, v0
  v262 = iadd v162, v261
  v163 = imul v162, v0
  v263 = iadd v163, v262
  v164 = imul v163, v0
  v264 = iadd v164, v263
  v165 = imul v164, v0
  v265 = iadd v165, v264
  v166 = imul v165, v0
  v266 = iadd v166, v265
  v167 = imul v166, v0
  v267 = iadd v167, v266
  v168 = imul v167, v0
  v268 = iadd v168, v267
  v169 = imul v168, v0
  v269 = iadd v169, v268
  v170 = imul v169, v0
  v270 = iadd v170, v269
  v171 = imul v170, v0
  v271 = iadd v171, v270
  v172 = imul v171, v0
  v272 = iadd v172, v271
  v173 = imul v172, v0
  v273 = iadd v173, v272
  v174 = imul v173, v0
  v274 = iadd v174, v273
  v175 = imul v174, v0
  v275 = iadd v175, v274
  v176 = imul v175, v0
  v276 = iadd v176, v275
  v177 = imul v176, v0
  v277 = iadd v177, v276
  v178 = imul v177, v0
  v278 = iadd v178, v277
  v179 = imul v178, v0
  v279 = iadd v179, v278
  return v279
}
func @f(i64, i64) -> i64 export {
block0(v0: i64, v1: i64):
  v2 = call @g(v0)
  v3 = call @g(v1)
  v4 = iadd v2, v3
  return v4
}
"#;
    let runs: Vec<(&str, Vec<Val>)> = [(1u64, 2u64), (127, 128), (300, 5), (1000, 2000)]
        .iter()
        .map(|&(a, b)| ("f", vec![Val::u64(a), Val::u64(b)]))
        .collect();
    let m = opt(src, OptLevel::O2, &runs);
    let t = text(&m, "f");
    assert_has(&t, "call @g");
    assert_has(&t, "icmp ult");
}

#[test]
fn byte_fill_loops_become_memset() {
    let src = r#"
func @f(i64, i64, i64) -> i64 export {
block0(v0: i64, v1: i64, v2: i64):
  v3 = iconst.i8 1
  v4 = iconst.i64 1
  jump block1(v2)
block1(v5: i64):
  v6 = icmp ult v5, v1
  brif v6, block2, block3
block2:
  v7 = iadd v0, v5
  store notrap v3, v7
  v8 = iadd v5, v4
  jump block1(v8)
block3:
  return v1
}
"#;
    let m = passes(src, &["loop_idiom"]);
    let t = text(&m, "f");
    assert_has(&t, "memset");
    assert_not(&t, "store");
}

#[test]
fn word_fill_loops_of_a_repeated_byte_become_memset() {
    // `repeat(0u32).take(n)`: 4-byte stores at base + (p << 2) + 8.
    let fill = |k: &str| {
        format!(
            r#"
func @f(i64, i64, i64) -> i64 export {{
block0(v0: i64, v1: i64, v2: i64):
  v3 = iconst.i32 {k}
  v9 = iconst.i64 2
  jump block1(v2)
block1(v5: i64):
  v6 = icmp ugt v1, v5
  brif v6, block2, block3
block2:
  v10 = ishl v5, v9
  v7 = iadd v0, v10
  v4 = iconst.i64 1
  store notrap aligned v3, v7+8
  v8 = iadd v5, v4
  jump block1(v8)
block3:
  return v1
}}
"#
        )
    };
    for k in ["0", "-1", "16843009"] {
        let m = passes(&fill(k), &["loop_idiom"]);
        let t = text(&m, "f");
        assert_has(&t, "memset");
        assert_has(&t, "ishl");
        assert_not(&t, "store");
    }
    // Bytes differ: not a memset.
    let m = passes(&fill("1"), &["loop_idiom"]);
    let t = text(&m, "f");
    assert_not(&t, "memset");
    assert_has(&t, "store");
    // A 4-byte store every 8 bytes leaves gaps.
    let m = passes(&fill("0").replace("iconst.i64 2", "iconst.i64 3"), &["loop_idiom"]);
    assert_not(&text(&m, "f"), "memset");
}

#[test]
fn countdown_fill_loops_become_memset() {
    // `v.extend(repeat(0u64).take(n))`: the store runs `c + 1` times and the
    // new length (`i + 1`) is used after the loop.
    let src = r#"
func @f(i64, i64) -> i64 export {
  ss0 = slot 128 align 8
block0(v0: i64, v1: i64):
  v2 = stack_addr ss0
  v3 = iconst.i64 0
  v4 = iconst.i64 1
  v5 = iconst.i64 -1
  v6 = iconst.i64 3
  v20 = iconst.i64 7
  v21 = iconst.i64 9
  store notrap aligned v20, v2+8
  store notrap aligned v21, v2+24
  jump block1(v0, v1)
block1(v7: i64, v8: i64):
  v9 = ishl v8, v6
  v10 = iadd v2, v9
  store notrap v3, v10
  v11 = iadd v8, v4
  brif v7, block2, block3
block2:
  v12 = iadd v7, v5
  jump block1(v12, v11)
block3:
  v13 = load.i64 notrap v2+8
  v14 = load.i64 notrap v2+24
  v15 = iadd v13, v14
  v16 = iadd v15, v11
  return v16
}
"#;
    let runs = [("f", vec![Val::i64(0), Val::i64(1)]), ("f", vec![Val::i64(2), Val::i64(1)]), ("f", vec![Val::i64(1), Val::i64(4)]), ("f", vec![Val::i64(15), Val::i64(0)])];
    let m = passes(src, &["loop_idiom"]);
    check_runs(src, &m, &runs);
    let t = text(&m, "f");
    assert_has(&t, "memset");
    assert_not(&t, "brif");
    // The counter may be tested explicitly.
    let tested = src.replace("  brif v7, block2, block3", "  v30 = icmp eq v7, v3\n  brif v30, block3, block2");
    let m = passes(&tested, &["loop_idiom"]);
    check_runs(&tested, &m, &runs);
    assert_has(&text(&m, "f"), "memset");
    // A store that may trap bounds the trip count: left alone. So is a
    // counter that steps by two, and a loop whose counter is used later.
    for (from, to) in [("store notrap v3, v10", "store v3, v10"), ("v5 = iconst.i64 -1", "v5 = iconst.i64 -2"), ("v16 = iadd v15, v11", "v16 = iadd v15, v7")] {
        let other = src.replace(from, to);
        assert_ne!(other, src);
        assert_not(&text(&passes(&other, &["loop_idiom"]), "f"), "memset");
    }
}

#[test]
fn licm_hoists_loads_of_dereferenceable_arguments() {
    // for i in 0..n { self.table[i] += 1 }: `self.table`'s pointer is read
    // only inside the loop, which may not run; `self` is dereferenceable,
    // and the element stores go through another pointer.
    let src = r#"
func @f(i64, i64) -> i64 export {
block0(v0: i64, v1: i64):
  v2 = iconst.i64 0
  v3 = iconst.i64 1
  v4 = iconst.i64 3
  jump block1(v2)
block1(v5: i64):
  v6 = icmp ult v5, v1
  brif v6, block2, block3
block2:
  v7 = load.i64 notrap v0+32
  v8 = ishl v5, v4
  v9 = iadd v7, v8
  v10 = load.i64 notrap v9
  v11 = iadd v10, v3
  store notrap v11, v9
  v12 = iadd v5, v3
  jump block1(v12)
block3:
  return v2
}
"#;
    let licm = |deref: &[(u32, u32)]| {
        let mut m = parse(src);
        let decls = m.decls.clone();
        let cx = PassCtx { decls: &decls, level: OptLevel::O2, attrs: None };
        for b in m.bodies.iter_mut().flatten() {
            b.noalias_args = vec![0];
            b.deref_args = deref.to_vec();
            run_pass("licm", b, &cx);
            forge_ir::verify::verify_function(b, Some(&decls)).unwrap_or_else(|e| panic!("licm: {e}\n{b}"));
        }
        let t = text(&m, "f");
        t.find("load.i64 notrap v0+32").unwrap() < t.find("block1(").unwrap()
    };
    assert!(licm(&[(0, 48)]));
    // Unknown or too few dereferenceable bytes: the load could fault.
    assert!(!licm(&[]));
    assert!(!licm(&[(0, 36)]));
    assert!(!licm(&[(1, 48)]));
}

#[test]
fn bitfield_words_are_rebuilt_with_one_mask() {
    // Transition::set_state_id: new(self.match_wins(), sid, self.epsilons())
    // keeps bit 42 (through a bool) and the low 42 bits, and replaces the
    // 21 bits above: x & (2^43 - 1) | sid << 43.
    let src = r#"
func @f(i64, i64) -> i64 export {
block0(v0: i64, v1: i64):
  v2 = iconst.i64 42
  v3 = ushr v0, v2
  v4 = iconst.i64 1
  v5 = band v3, v4
  v6 = icmp eq v5, v4
  v7 = iconst.i64 4398046511104
  v8 = iconst.i64 0
  v9 = select v6, v7, v8
  v10 = iconst.i64 4398046511103
  v11 = band v0, v10
  v12 = iconst.i64 43
  v13 = ishl v1, v12
  v14 = bor v13, v9
  v15 = bor v11, v14
  return v15
}
"#;
    let mut runs = Vec::new();
    for x in [0i64, -1, 1 << 42, (1 << 42) - 1, 0x1234_5678_9abc_def0, !(1 << 42), 1 << 43] {
        for y in [0i64, 5, 0x1f_ffff] {
            runs.push(("f", vec![Val::i64(x), Val::i64(y)]));
        }
    }
    let m = opt(src, OptLevel::O2, &runs);
    let t = text(&m, "f");
    assert_not(&t, "select");
    assert_not(&t, "ushr");
    assert_eq!(count(&t, "band"), 1, "{t}");
    assert_has(&t, "iconst.i64 8796093022207");
    // Another bit than the one tested, or another word: not a mask.
    for (from, to) in [("v2 = iconst.i64 42", "v2 = iconst.i64 41"), ("v3 = ushr v0, v2", "v3 = ushr v1, v2")] {
        let other = src.replace(from, to);
        assert_ne!(other, src);
        let m = opt(&other, OptLevel::O2, &runs);
        assert_not(&text(&m, "f"), "iconst.i64 8796093022207");
    }
}

#[test]
fn packed_tag_and_byte_are_read_back() {
    // A two-byte enum packed into a word (tag 0, payload in byte 1) and
    // taken apart again: the tag is 0 and the payload is the byte.
    let src = r#"
func @tag(i8) -> i8 export {
block0(v0: i8):
  v1 = uext.i32 v0
  v2 = iconst.i32 8
  v3 = ishl v1, v2
  v4 = iconst.i32 4294967040
  v5 = band v3, v4
  v6 = trunc.i8 v5
  return v6
}
func @payload(i8) -> i8 export {
block0(v0: i8):
  v1 = uext.i32 v0
  v2 = iconst.i32 8
  v3 = ishl v1, v2
  v4 = iconst.i32 4294967040
  v5 = band v3, v4
  v6 = ushr v5, v2
  v7 = trunc.i8 v6
  return v7
}
"#;
    let runs: Vec<(&str, Vec<Val>)> = [0i8, 1, -1, 77].iter().flat_map(|&x| [("tag", vec![Val::i8(x)]), ("payload", vec![Val::i8(x)])]).collect();
    let m = opt(src, OptLevel::O2, &runs);
    let t = text(&m, "tag");
    assert_not(&t, "ishl");
    assert_not(&t, "band");
    assert_has(&t, "iconst.i8 0");
    let t = text(&m, "payload");
    assert_not(&t, "ishl");
    assert_not(&t, "band");
    assert_has(&t, "return v0");
}

#[test]
fn constants_sink_to_their_rare_uses() {
    use forge_interp::Val;
    let src = r#"
func @f(i64, i64) -> i64 export {
block0(v0: i64, v1: i64):
  v2 = iconst.i64 0
  jump block1(v2, v2)
block1(v3: i64, v4: i64):
  v5 = iconst.i64 12345
  v6 = icmp ult v3, v0
  brif v6, block2, block5(v4)
block2:
  v7 = icmp eq v3, v1
  brif v7, block3, block4(v4)
block3:
  v8 = iadd v4, v5
  jump block4(v8)
block4(v9: i64):
  v10 = iconst.i64 1
  v11 = iadd v3, v10
  jump block1(v11, v9)
block5(v12: i64):
  return v12
}
"#;
    let runs = vec![("f", vec![Val::u64(10), Val::u64(3)]), ("f", vec![Val::u64(2), Val::u64(5)])];
    let m = passes(src, &["fsched"]);
    check_runs(src, &m, &runs);
    let t = text(&m, "f");
    assert!(t.find("block3").unwrap() < t.find("iconst.i64 12345").unwrap(), "{t}");
}

#[test]
fn is_val_statically_known_folds_on_constants() {
    let src = r#"
decl @__forge_is_constant_i8(i8) -> i8 import
func @f(i8) -> i8 export {
block0(v0: i8):
  v1 = iconst.i8 1
  v2 = call @__forge_is_constant_i8(v1)
  v3 = call @__forge_is_constant_i8(v0)
  v4 = band v2, v3
  return v2
}
"#;
    let m = passes(src, &["instcombine", "dce"]);
    let t = text(&m, "f");
    assert!(t.matches("__forge_is_constant").count() == 1, "{t}");
}

/// `fill` writes a 16-byte enum through its out-pointer; `f` moves it to a
/// second slot and reads fields of the copy (tag, a field straddling the
/// two copied words, a field inside the second word).
const MOVED_ENUM: &str = r#"
func @fill(i64, i64) local {
block0(v0: i64, v1: i64):
  v2 = iconst.i64 -8070450532247928832
  v3 = bor v1, v2
  store v3, v0
  v4 = iconst.i64 1311768467463790320
  v5 = bxor v1, v4
  store v5, v0+8
  return
}
func @f(i64) -> i64 export {
  ss0 = slot 16 align 8
  ss1 = slot 16 align 8
block0(v0: i64):
  v1 = stack_addr ss0
  call @fill(v1, v0)
  v2 = load.i64 notrap aligned stack v1
  v3 = load.i64 notrap aligned stack v1+8
  v4 = stack_addr ss1
  store notrap aligned stack v2, v4
  store notrap aligned stack v3, v4+8
  v5 = load.i32 notrap stack v4
  v6 = load.i64 notrap stack v4+4
  v7 = load.i32 notrap stack v4+12
  v8 = load.i8 notrap stack v4+9
  v9 = uext.i64 v5
  v10 = uext.i64 v7
  v11 = uext.i64 v8
  v12 = iadd v9, v6
  v13 = imul v12, v10
  v14 = bxor v13, v11
  return v14
}
"#;

#[test]
fn fields_of_a_moved_value_are_read_from_the_moved_words() {
    use forge_interp::Val;
    let runs: Vec<(&str, Vec<Val>)> = [0u64, 1, 0x1234_5678_9abc_def0, u64::MAX].iter().map(|&x| ("f", vec![Val::u64(x)])).collect();
    let m = passes(MOVED_ENUM, &["cse", "dse", "dce"]);
    check_runs(MOVED_ENUM, &m, &runs);
    let t = text(&m, "f");
    // Only the two word loads of the call's buffer remain; the copy is gone.
    assert_eq!(t.matches("load.").count(), 2, "{t}");
    assert_not(&t, "store");
    assert_has(&t, "trunc.i32");
    assert_has(&t, "ushr");
}

#[test]
fn local_slot_contents_are_known_past_a_conditional_call() {
    // `if len == cap { grow() }` between building a value in a slot and
    // copying it out: the call cannot touch the slot. Bytes 16..24 are
    // never written (padding): any value will do for them.
    use forge_interp::Val;
    let src = r#"
func @grow(i64) local {
block0(v0: i64):
  v1 = load.i64 v0
  v2 = iconst.i64 1
  v3 = iadd v1, v2
  store v3, v0
  return
}
func @f(i64, i64, i64) -> i64 export {
  ss0 = slot 24 align 8
  ss1 = slot 24 align 8
  ss2 = slot 8 align 8
block0(v0: i64, v1: i64, v2: i64):
  v3 = stack_addr ss0
  v4 = iconst.i32 3
  store notrap stack v4, v3
  store notrap stack v0, v3+4
  v21 = trunc.i32 v1
  store notrap stack v21, v3+12
  v20 = stack_addr ss2
  store notrap aligned stack v1, v20
  brif v2, block1, block2
block1:
  call @grow(v20)
  jump block2
block2:
  v5 = load.i64 notrap aligned stack v3
  v6 = load.i64 notrap aligned stack v3+8
  v22 = load.i64 notrap aligned stack v3+16
  v7 = stack_addr ss1
  store notrap aligned stack v5, v7
  store notrap aligned stack v6, v7+8
  store notrap aligned stack v22, v7+16
  v8 = load.i64 notrap aligned stack v7
  v9 = load.i64 notrap aligned stack v7+8
  v11 = bxor v8, v9
  v12 = load.i64 notrap aligned stack v20
  v13 = iadd v11, v12
  return v13
}
"#;
    let runs: Vec<(&str, Vec<Val>)> = [(5u64, 7u64, 0u64), (0x1122_3344_5566_7788, 9, 1), (u64::MAX, 0, 1)]
        .iter()
        .map(|&(a, b, c)| ("f", vec![Val::u64(a), Val::u64(b), Val::u64(c)]))
        .collect();
    let m = passes(src, &["sroa", "cse", "dse", "dce"]);
    check_runs(src, &m, &runs);
    let t = text(&m, "f");
    // Only the escaped counter slot is still read.
    assert_eq!(t.matches("load.").count(), 1, "{t}");
    assert_not(&t, "stack_addr ss0");
    assert_not(&t, "stack_addr ss1");
}

#[test]
fn local_slot_contents_are_not_known_past_a_conditional_store() {
    use forge_interp::Val;
    let src = r#"
func @f(i64, i64) -> i64 export {
  ss0 = slot 8 align 8
block0(v0: i64, v1: i64):
  v2 = stack_addr ss0
  store notrap aligned stack v0, v2
  brif v1, block1, block2
block1:
  v3 = iconst.i8 7
  store notrap stack v3, v2+3
  jump block2
block2:
  v4 = load.i32 notrap stack v2+2
  v5 = uext.i64 v4
  return v5
}
"#;
    let runs: Vec<(&str, Vec<Val>)> =
        [(0x1122_3344_5566_7788u64, 0u64), (0x1122_3344_5566_7788, 1)].iter().map(|&(a, b)| ("f", vec![Val::u64(a), Val::u64(b)])).collect();
    let m = passes(src, &["cse", "dse", "dce"]);
    check_runs(src, &m, &runs);
    assert_has(&text(&m, "f"), "load.i32");
}

#[test]
fn partial_store_covering_every_written_bit_does_not_merge_with_old_contents() {
    // A 4-byte tag written into an 8-byte word that is then copied whole
    // (tag + padding), in a loop: the padding is never written, so the
    // word is just the zero-extended tag; nothing is carried around the
    // loop. The second slot has two partial writers and still merges.
    use forge_interp::Val;
    let src = r#"
func @f(i64, i64) -> i64 export {
  ss0 = slot 8 align 8
  ss1 = slot 8 align 8
block0(v0: i64, v1: i64):
  v2 = iconst.i64 0
  v3 = stack_addr ss0
  v4 = stack_addr ss1
  store notrap aligned stack v1, v4
  jump block1(v2, v2)
block1(v5: i64, v6: i64):
  v7 = icmp ult v5, v0
  brif v7, block2, block3
block2:
  v8 = trunc.i32 v5
  store notrap aligned stack v8, v3
  v9 = load.i64 notrap aligned stack v3
  v10 = trunc.i16 v5
  store notrap aligned stack v10, v4+2
  v11 = load.i64 notrap aligned stack v4
  v12 = iadd v6, v9
  v13 = bxor v12, v11
  v14 = iconst.i64 1
  v15 = iadd v5, v14
  jump block1(v15, v13)
block3:
  return v6
}
"#;
    let runs: Vec<(&str, Vec<Val>)> =
        [(0u64, 5u64), (1, 0x1122_3344_5566_7788), (9, u64::MAX)].iter().map(|&(a, b)| ("f", vec![Val::u64(a), Val::u64(b)])).collect();
    let m = passes(src, &["sroa", "instcombine", "dce"]);
    check_runs(src, &m, &runs);
    let t = text(&m, "f");
    assert_not(&t, "stack_addr");
    // One merge (the i16 into ss1's word), and one extra loop-carried value for it.
    assert_eq!(t.matches("band").count(), 1, "{t}");
    assert_has(&t, "block1(v5: i64, v6: i64, v");
    assert_eq!(t.lines().find(|l| l.starts_with("block1(")).unwrap().matches(": i64").count(), 3, "{t}");
}

#[test]
fn none_tag_merged_into_a_kept_word_is_threaded_to_the_exit() {
    // An inlined `next()` returning a 4-byte `None` tag in the low half of
    // a word whose other bits keep their old contents (block3), tested
    // after the merge (block4) by a `trunc` that later blocks use again.
    // The known low bits decide the test on that edge; once it goes
    // straight to the exit, the old word is no longer carried around the
    // loop.
    use forge_interp::Val;
    let src = r#"
func @f(i64, i64) -> i64 export {
block0(v0: i64, v1: i64):
  v2 = iconst.i64 0
  jump block1(v2, v2, v2)
block1(v3: i64, v4: i64, v20: i64):
  v5 = icmp ult v3, v0
  brif v5, block2, block3
block2:
  v6 = imul v3, v1
  jump block4(v6)
block3:
  v8 = iconst.i64 4294967295
  v9 = iconst.i64 -4294967296
  v10 = band v20, v9
  v11 = bor v10, v8
  jump block4(v11)
block4(v12: i64):
  v13 = trunc.i32 v12
  v14 = iconst.i32 4294967295
  v15 = icmp ne v13, v14
  brif v15, block5, block6
block5:
  v16 = uext.i64 v13
  v17 = iadd v4, v16
  v18 = iconst.i64 1
  v19 = iadd v3, v18
  jump block1(v19, v17, v12)
block6:
  return v4
}
"#;
    let runs: Vec<(&str, Vec<Val>)> = [(0u64, 5u64), (3, 7), (9, 0x1_0000_0003), (5, 0xffff_ffff), (4, 0x7fff_ffff_ffff_ffff)]
        .iter()
        .map(|&(a, b)| ("f", vec![Val::u64(a), Val::u64(b)]))
        .collect();
    let m = passes(src, &["jump_thread", "dce", "cfg_simplify"]);
    check_runs(src, &m, &runs);
    let t = text(&m, "f");
    assert_not(&t, "band");
    assert_not(&t, "bor");
    let header = t.lines().find(|l| l.starts_with("block1(")).unwrap();
    assert_eq!(header.matches(": i64").count(), 2, "{t}");
    // The whole pipeline agrees.
    opt(src, OptLevel::O3, &runs);
}

#[test]
fn unknown_tag_bits_are_not_threaded() {
    // Same shape, but the `None` edge only sets 16 of the 32 tested bits.
    use forge_interp::Val;
    let src = r#"
func @f(i64, i64) -> i64 export {
block0(v0: i64, v1: i64):
  brif v0, block2, block3
block2:
  jump block4(v1)
block3:
  v8 = iconst.i64 65535
  v11 = bor v1, v8
  jump block4(v11)
block4(v12: i64):
  v13 = trunc.i32 v12
  v14 = iconst.i32 4294967295
  v15 = icmp ne v13, v14
  brif v15, block5, block6
block5:
  v16 = uext.i64 v13
  return v16
block6:
  v17 = iconst.i64 77
  return v17
}
"#;
    let runs: Vec<(&str, Vec<Val>)> = [(0u64, 5u64), (1, 5), (0, 0xffff_0000), (1, 0xffff_0000), (0, u64::MAX), (1, u64::MAX)]
        .iter()
        .map(|&(a, b)| ("f", vec![Val::u64(a), Val::u64(b)]))
        .collect();
    let m = passes(src, &["jump_thread", "dce", "cfg_simplify"]);
    check_runs(src, &m, &runs);
    assert_has(&text(&m, "f"), "icmp ne");
}

#[test]
fn low_bits_of_a_slot_address_are_known() {
    // `fmt::Arguments::new` tests bit 0 of the pointer to its argument
    // array (a tag); for an 8-aligned slot it is 0, and so is the branch.
    use forge_interp::Val;
    let src = r#"
func @f(i64) -> i64 export {
  ss0 = slot 16 align 8
block0(v0: i64):
  v1 = stack_addr ss0
  store notrap aligned stack v0, v1
  v2 = iconst.i64 1
  v3 = band v1, v2
  v4 = icmp eq v3, v2
  brif v4, block1, block2
block1:
  v5 = ushr v1, v2
  return v5
block2:
  v6 = stack_addr ss0+4
  v7 = iconst.i64 7
  v8 = band v6, v7
  v9 = load.i64 notrap aligned stack v1
  v10 = iadd v8, v9
  return v10
}
func @g(i64) -> i64 export {
  ss0 = slot 4 align 1
block0(v0: i64):
  v1 = stack_addr ss0
  v2 = iconst.i64 1
  v3 = band v1, v2
  return v3
}
"#;
    let runs = [("f", vec![Val::u64(5)]), ("f", vec![Val::u64(u64::MAX)])];
    let m = passes(src, &["instcombine", "cfg_simplify", "dce"]);
    check_runs(src, &m, &runs);
    let t = text(&m, "f");
    assert_not(&t, "brif");
    assert_not(&t, "ushr");
    assert_has(&t, "iconst.i64 4");
    assert_not(&t, "band");
    // A 1-aligned slot's address keeps its test.
    assert_has(&text(&m, "g"), "band");
}

#[test]
fn parts_of_an_assembled_word_are_its_pieces() {
    // lo | hi << 32 (a load forwarded from two 4-byte stores) read back
    // in halves: the word is not built.
    use forge_interp::Val;
    let src = r#"
func @f(i64, i64) -> i64 export {
block0(v0: i64, v1: i64):
  v2 = trunc.i32 v0
  v3 = trunc.i32 v1
  v4 = uext.i64 v2
  v5 = uext.i64 v3
  v6 = iconst.i64 32
  v7 = ishl v5, v6
  v8 = bor v4, v7
  v9 = trunc.i32 v8
  v10 = ushr v8, v6
  v11 = trunc.i32 v10
  v12 = iconst.i32 43
  v13 = icmp eq v9, v12
  v14 = uext.i64 v11
  v15 = uext.i64 v13
  v16 = iadd v14, v15
  return v16
}
func @g(i64, i64) -> i64 export {
block0(v0: i64, v1: i64):
  v6 = iconst.i64 32
  v7 = ishl v1, v6
  v8 = bor v0, v7
  v10 = ushr v8, v6
  v11 = trunc.i32 v10
  v14 = uext.i64 v11
  return v14
}
"#;
    let vals = [0u64, 43, 0x1_0000_002b, 0xdead_beef_0000_002b, u64::MAX];
    let mut runs: Vec<(&str, Vec<Val>)> = Vec::new();
    for &a in &vals {
        for &b in &vals {
            runs.push(("f", vec![Val::u64(a), Val::u64(b)]));
            runs.push(("g", vec![Val::u64(a), Val::u64(b)]));
        }
    }
    let m = passes(src, &["instcombine", "dce"]);
    check_runs(src, &m, &runs);
    let t = text(&m, "f");
    assert_not(&t, "bor");
    assert_not(&t, "ishl");
    assert_not(&t, "ushr");
    // In `g` the low operand may have high bits: the shift stays.
    assert_has(&text(&m, "g"), "ushr");
}

#[test]
fn switch_range_tests_from_zero_do_not_subtract() {
    use forge_interp::Val;
    let src = r#"
func @f(i8) -> i64 export {
block0(v0: i8):
  switch v0, block3 [0: block1, 1: block1, 2: block1, 3: block2]
block1:
  v1 = iconst.i64 10
  return v1
block2:
  v2 = iconst.i64 20
  return v2
block3:
  v3 = iconst.i64 30
  return v3
}
"#;
    let runs: Vec<(&str, Vec<Val>)> = (0u64..6).map(|x| ("f", vec![Val::u64(x)])).collect();
    let m = passes(src, &["switch_branches"]);
    check_runs(src, &m, &runs);
    let t = text(&m, "f");
    assert_not(&t, "switch");
    assert_not(&t, "isub");
}

#[test]
fn threading_keeps_two_result_body_values_used_later() {
    // The merge block computes a checked add whose sum a successor uses:
    // such a body value is not recomputed in the successor (the block is
    // left alone), and the result stays valid.
    use forge_interp::Val;
    let src = r#"
func @f(i64, i64) -> i64 export {
block0(v0: i64, v1: i64):
  brif v0, block1, block2
block1:
  v2 = iconst.i64 7
  jump block3(v2)
block2:
  jump block3(v1)
block3(v3: i64):
  v4 = iconst.i64 1
  v5, v6 = uadd_overflow v3, v4
  v7 = iconst.i64 8
  v8 = icmp eq v5, v7
  brif v8, block4, block5
block4:
  v9 = uext.i64 v6
  v10 = iadd v5, v9
  return v10
block5:
  v11 = iadd v5, v3
  return v11
}
"#;
    let runs: Vec<(&str, Vec<Val>)> =
        [(1u64, 0u64), (0, 7), (0, 9), (0, u64::MAX), (1, u64::MAX)].iter().map(|&(a, b)| ("f", vec![Val::u64(a), Val::u64(b)])).collect();
    let m = passes(src, &["jump_thread", "dce", "cfg_simplify"]);
    check_runs(src, &m, &runs);
    opt(src, OptLevel::O3, &runs);
}

/// syn's `peek_punct(cursor, "^=")`: the string iterator's `next()` returns
/// an `Option<&u8>` (block2's first param: the pointer or 0), the entry is
/// read at the cursor, and `rest` comes from a walk over skipped entries.
const PEEK_PUNCT: &str = r#"
data @tok local rodata align 1 = "^="
data @ents local rodata align 1 = "\05^\05\05=\00^=\00\05\05^\00\00\00"
func @f(i64) -> i64 export {
block0(v0: i64):
  v1 = symbol_addr @tok
  v2 = symbol_addr @tok+2
  v3 = iconst.i64 0
  v30 = symbol_addr @ents
  v31 = iadd v30, v0
  jump block1(v1, v3, v31)
block1(v4: i64, v5: i64, v20: i64):
  v6 = nonnull.i64 v4
  v7 = icmp eq v6, v2
  brif v7, block2(v3, v4), block3
block3:
  v8 = iconst.i64 1
  v9 = iadd v6, v8
  jump block2(v6, v9)
block2(v10: i64, v11: i64):
  brif v10, block4, block7
block4:
  v12 = load.i8 notrap v10
  v13 = load.i8 notrap v20
  v15 = iconst.i64 1
  v40 = iadd v20, v15
  jump block9(v40)
block9(v41: i64):
  v42 = load.i8 notrap v41
  v43 = iconst.i8 5
  v44 = icmp eq v42, v43
  brif v44, block10, block11
block10:
  v45 = iadd v41, v15
  jump block9(v45)
block11:
  v14 = icmp ne v12, v13
  brif v14, block7, block5
block5:
  v16 = icmp eq v5, v15
  brif v16, block6, block8
block8:
  v17 = iadd v5, v15
  jump block1(v11, v17, v41)
block6:
  return v15
block7:
  return v3
}
"#;

#[test]
fn peel_follows_the_iterator_option_and_drops_the_last_walk() {
    use forge_interp::Val;
    let m = passes(PEEK_PUNCT, &["peel", "dce"]);
    let t = text(&m, "f");
    // The string is gone: both characters were decoded at compile time.
    assert_not(&t, "@tok");
    // Entry and walk of the first character, entry of the second: the walk
    // after the last character computed a `rest` nobody reads.
    assert_eq!(count(&t, "load"), 3, "{t}");
    let runs: Vec<(&str, Vec<Val>)> = [1, 4, 6, 11].iter().map(|&k| ("f", vec![Val::u64(k)])).collect();
    check_runs(PEEK_PUNCT, &m, &runs);
}

#[test]
fn trunc_of_a_value_assembled_from_halves_reads_the_low_half() {
    use forge_interp::Val;
    // An SROA'd `(u32, u32)` slot: `lo | hi << 32`, then the `None` niche
    // written over the low half only.
    let src = r#"
func @f(i32, i32) -> i32 export {
block0(v0: i32, v1: i32):
  v2 = uext.i64 v0
  v3 = uext.i64 v1
  v4 = iconst.i64 32
  v5 = ishl v3, v4
  v6 = bor v2, v5
  v7 = trunc.i32 v6
  return v7
}
func @g(i64) -> i32 export {
block0(v0: i64):
  v1 = iconst.i64 -4294967296
  v2 = band v0, v1
  v3 = iconst.i64 4294967295
  v4 = bor v3, v2
  v5 = trunc.i32 v4
  return v5
}
func @h(i32, i32) -> i16 export {
block0(v0: i32, v1: i32):
  v2 = uext.i64 v0
  v3 = uext.i64 v1
  v4 = iconst.i64 8
  v5 = ishl v3, v4
  v6 = bor v2, v5
  v7 = trunc.i16 v6
  return v7
}
"#;
    let m = passes(src, &["instcombine", "dce"]);
    assert_has(&text(&m, "f"), "return v0");
    assert_has(&text(&m, "g"), "iconst.i32 4294967295");
    assert_not(&text(&m, "g"), "band");
    // A shift by less than the kept width mixes the halves.
    assert_has(&text(&m, "h"), "ishl");
    let runs = vec![
        ("f", vec![Val::i32(0x1234_5678), Val::i32(-7)]),
        ("g", vec![Val::u64(0x1122_3344_5566_7788)]),
        ("h", vec![Val::i32(0x1234_5678), Val::i32(0x0bad_cafe)]),
    ];
    check_runs(src, &m, &runs);
}

/// `Option<(Punct, Cursor)>` as an i64 block param: `ch | span << 32` or the
/// niche 0xFFFF_FFFF over the low half, then `ch != NONE`, `ch == '='`.
const NICHE_PARAM: &str = r#"
func @f(i32, i32, i64, i8) -> i8 export {
block0(v0: i32, v1: i32, v2: i64, v3: i8):
  brif v3, block1, block2
block1:
  v4 = iconst.i32 39
  v5 = icmp eq v0, v4
  brif v5, block7, block5
block5:
  v6 = uext.i64 v0
  v7 = uext.i64 v1
  v8 = iconst.i64 32
  v9 = ishl v7, v8
  v10 = bor v6, v9
  jump block3(v10)
block2:
  v11 = iconst.i64 -4294967296
  v12 = band v2, v11
  v13 = iconst.i64 4294967295
  v14 = bor v13, v12
  jump block3(v14)
block3(v15: i64):
  v16 = trunc.i32 v15
  v17 = iconst.i32 4294967295
  v18 = icmp ne v16, v17
  brif v18, block4, block7
block4:
  v19 = iconst.i32 61
  v20 = icmp ne v16, v19
  brif v20, block7, block6
block6:
  v21 = iconst.i8 1
  return v21
block7:
  v22 = iconst.i8 0
  return v22
}
"#;

#[test]
fn niche_half_of_a_wide_param_threads_and_single_value_tests_merge() {
    use forge_interp::Val;
    let m = passes(NICHE_PARAM, &["jump_thread", "instcombine", "dce", "jump_thread", "cfg_simplify", "jump_thread", "dce"]);
    let t = text(&m, "f");
    // The param is narrowed to the half that is tested, the `None` edge is
    // threaded to the failure, and `ch != '\''`, `ch != NONE`, `ch == '='`
    // are one compare.
    assert_not(&t, "trunc");
    assert_not(&t, "ishl");
    assert_not(&t, "iconst.i32 39");
    assert_not(&t, "iconst.i32 4294967295");
    assert_eq!(count(&t, "icmp"), 1, "{t}");
    let mut runs: Vec<(&str, Vec<Val>)> = Vec::new();
    for ch in [61i32, 39, -1, 0, 94] {
        for some in [0i8, 1] {
            runs.push(("f", vec![Val::i32(ch), Val::i32(7), Val::u64(0x55_0000_003d), Val::i8(some)]));
        }
    }
    check_runs(NICHE_PARAM, &m, &runs);
}

#[test]
fn excluded_value_then_single_value_test_is_one_compare() {
    use forge_interp::Val;
    // (first test, its branch order, second test, its branch order, merges)
    let cases = [
        ("icmp eq v0, v1", "block3, block1", "icmp eq v0, v2", "block2, block3", true),
        ("icmp ne v0, v1", "block1, block3", "icmp ne v0, v2", "block3, block2", true),
        // 255 is the niche: all values but an end of the range.
        ("icmp ne v0, v3", "block1, block3", "icmp eq v0, v2", "block2, block3", true),
        ("icmp ne v0, v4", "block1, block3", "icmp ule v0, v2", "block2, block3", true),
        // The second test accepts the value the first one rejects: correlated
        // jump threading proves the second branch is always false and bypasses block1.
        ("icmp eq v0, v2", "block3, block1", "icmp eq v0, v2", "block2, block3", true),
        // Two values pass the second test; the first one removes neither end.
        ("icmp ne v0, v1", "block1, block3", "icmp ule v0, v2", "block2, block3", false),
    ];
    for (c1, o1, c2, o2, merges) in cases {
        let src = format!(
            "func @f(i8) -> i8 export {{\nblock0(v0: i8):\n  v1 = iconst.i8 39\n  v2 = iconst.i8 61\n  v3 = iconst.i8 255\n  v4 = iconst.i8 0\n  v5 = {c1}\n  brif v5, {o1}\nblock1:\n  v6 = {c2}\n  brif v6, {o2}\nblock2:\n  v7 = iconst.i8 1\n  return v7\nblock3:\n  v8 = iconst.i8 0\n  return v8\n}}\n"
        );
        let m = passes(&src, &["jump_thread"]);
        let t = text(&m, "f");
        assert_eq!(count(&t, "brif"), if merges { 1 } else { 2 }, "{src}\n{t}");
        let runs: Vec<(&str, Vec<Val>)> = (-128i32..128).map(|x| ("f", vec![Val::i8(x as i8)])).collect();
        check_runs(&src, &m, &runs);
    }
}

#[test]
fn switch_cluster_starting_at_zero_needs_no_subtraction() {
    use forge_interp::Val;
    let src = r#"
func @f(i8) -> i8 export {
block0(v0: i8):
  switch v0, block3 [0: block1, 1: block1, 2: block1, 3: block2]
block1:
  v1 = iconst.i8 10
  return v1
block2:
  v2 = iconst.i8 20
  return v2
block3:
  v3 = iconst.i8 30
  return v3
}
"#;
    let m = passes(src, &["switch_branches"]);
    let t = text(&m, "f");
    assert_not(&t, "switch");
    assert_not(&t, "isub");
    let runs: Vec<(&str, Vec<Val>)> = (0..6).map(|x| ("f", vec![Val::i8(x)])).collect();
    check_runs(src, &m, &runs);
}

/// Two inlined `peek`s of one cursor: each walks over the entries equal to
/// 5 from the same start (`@ents + v0`), then tests the entry it stops at.
const TWO_WALKS: &str = r#"
data @ents local rodata align 1 = "\05\05+\00\05-\00*\00\05\05\05\00"
func @f(i64) -> i64 export {
  ss0 = slot 8 align 8
block0(v0: i64):
  v1 = symbol_addr @ents
  v20 = iadd v1, v0
  jump block1(v20)
block1(v2: i64):
  v3 = load.i8 notrap v2
  v4 = iconst.i8 5
  v5 = icmp eq v3, v4
  brif v5, block2, block3
block2:
  v6 = iconst.i64 1
  v7 = iadd v2, v6
  jump block1(v7)
block3:
  v8 = iconst.i8 43
  v9 = icmp eq v3, v8
  brif v9, block9, block4
block4:
  BETWEEN
  jump block5(v20)
block5(v10: i64):
  v11 = load.i8 notrap v10
  v12 = iconst.i8 5
  v13 = icmp eq v12, v11
  brif v13, block6, block7
block6:
  v14 = iconst.i64 1
  v15 = iadd v14, v10
  jump block5(v15)
block7:
  v16 = iconst.i8 45
  v17 = icmp eq v11, v16
  brif v17, block10, block8
block8:
  v18 = iconst.i64 0
  return v18
block9:
  v19 = iconst.i64 1
  return v19
block10:
  v21 = iconst.i64 2
  return v21
}
"#;

#[test]
fn repeated_walk_from_the_same_start_reuses_the_first_one() {
    use forge_interp::Val;
    let src = TWO_WALKS.replace("  BETWEEN\n", "");
    let m = passes(&src, &["rewalk", "cfg_simplify", "dce"]);
    let t = text(&m, "f");
    // The second walk is gone (one load, one loop); its test reads the entry
    // the first walk stopped at.
    assert_eq!(count(&t, "load"), 1, "{t}");
    assert_eq!(count(&t, "iadd"), 2, "{t}");
    let runs: Vec<(&str, Vec<Val>)> = [0, 1, 2, 4, 5, 7, 9, 12].iter().map(|&k| ("f", vec![Val::u64(k)])).collect();
    check_runs(&src, &m, &runs);
}

#[test]
fn walk_is_repeated_after_a_memory_write_or_from_another_start() {
    // A store between the walks: the entries may have changed.
    let store = TWO_WALKS.replace("  BETWEEN\n", "  v30 = stack_addr ss0\n  store v0, v30\n");
    let t = text(&passes(&store, &["rewalk", "cfg_simplify", "dce"]), "f");
    assert_eq!(count(&t, "load"), 2, "{t}");
    // Another start.
    let other = TWO_WALKS.replace("  BETWEEN\n", "").replace("jump block5(v20)", "jump block5(v1)");
    let t = text(&passes(&other, &["rewalk", "cfg_simplify", "dce"]), "f");
    assert_eq!(count(&t, "load"), 2, "{t}");
    // Another step.
    let step = TWO_WALKS.replace("  BETWEEN\n", "").replace("v14 = iconst.i64 1", "v14 = iconst.i64 2");
    let t = text(&passes(&step, &["rewalk", "cfg_simplify", "dce"]), "f");
    assert_eq!(count(&t, "load"), 2, "{t}");
}

#[test]
fn branch_on_a_condition_decided_above_is_threaded() {
    use forge_interp::Val;
    let src = r#"
func @f(i64, i64) -> i64 export {
block0(v0: i64, v1: i64):
  v2 = iconst.i64 10
  v3 = icmp ult v0, v2
  brif v3, block1, block2
block1:
  v4 = icmp eq v1, v2
  brif v4, block3, block4
block2:
  v5 = icmp ugt v1, v2
  brif v5, block3, block4
block3:
  return v0
block4:
  brif v3, block5, block6
block5:
  v6 = iconst.i64 100
  return v6
block6:
  v7 = iconst.i64 200
  return v7
}
"#;
    let mut m = parse(src);
    let id = m.decls.func_by_name("f").unwrap();
    assert!(crate::thread::fact_thread(m.bodies[id.index()].as_mut().unwrap()));
    verify_module(&m).unwrap_or_else(|e| panic!("{e}\n{m}"));
    let t = text(&m, "f");
    // block1 knows v3, block2 knows it is false: block4's test is skipped.
    assert_eq!(count(&t, "brif v3"), 1, "{t}");
    let runs: Vec<(&str, Vec<Val>)> =
        [(3, 10), (3, 11), (30, 10), (30, 11), (30, 9)].iter().map(|&(a, b)| ("f", vec![Val::u64(a), Val::u64(b)])).collect();
    check_runs(src, &m, &runs);
}

#[test]
fn load_is_reused_below_a_long_write_free_region() {
    use forge_interp::Val;
    // block0 stores, then one side is a chain of 40 blocks; the merge block
    // loads what was stored. `WRITE` goes into the middle of the chain.
    let mut src = String::from(
        "data @d local rodata align 8 = \"\\07\\00\\00\\00\\00\\00\\00\\00\"\nfunc @f(i64) -> i64 export {\n  ss0 = slot 8 align 8\nblock0(v0: i64):\n  v1 = symbol_addr @d\n  v2 = stack_addr ss0\n  store v0, v2\n  v3 = load.i64 v2\n  brif v0, block1, block50\n",
    );
    for k in 1..=40 {
        let w = if k == 20 { "WRITE" } else { "" };
        src.push_str(&format!("block{k}:\n{w}  jump block{}\n", if k == 40 { 50 } else { k + 1 }));
    }
    src.push_str("block50:\n  v4 = load.i64 v2\n  v5 = iadd v3, v4\n  return v5\n}\n");
    let clean = src.replace("WRITE", "");
    let m = passes(&clean, &["cse"]);
    assert_eq!(count(&text(&m, "f"), "load"), 0, "{}", text(&m, "f"));
    check_runs(&clean, &m, &[("f", vec![Val::u64(0)]), ("f", vec![Val::u64(5)])]);
    let dirty = src.replace("WRITE", "  v9 = iconst.i64 1\n  store v9, v2\n");
    let m = passes(&dirty, &["cse"]);
    assert_eq!(count(&text(&m, "f"), "load"), 1, "{}", text(&m, "f"));
    check_runs(&dirty, &m, &[("f", vec![Val::u64(0)]), ("f", vec![Val::u64(5)])]);
}

#[test]
fn reversed_index_bounds_check_fold_leaves_no_aliased_operand() {
    use forge_interp::Val;
    // `slice::reverse`'s `revswap`: inside `i < n`, `n - 1 - i < n` is true.
    // The folded compare is used by the `brif` below it: that operand must
    // be rewritten (`FORGE_VERIFY_EACH_PASS` rejects aliased operands).
    let src = r#"
func @f(i64, i64) -> i64 export {
block0(v0: i64, v1: i64):
  v2 = icmp ult v0, v1
  brif v2, block1, block2
block1:
  v3 = iconst.i64 1
  v4 = isub v1, v3
  v5 = isub v4, v0
  v6 = icmp ult v5, v1
  brif v6, block3, block2
block2:
  v7 = iconst.i64 0
  return v7
block3:
  return v5
}
"#;
    let m = passes(src, &["eqprop"]);
    let id = m.decls.func_by_name("f").unwrap();
    let body = m.body(id).unwrap();
    assert!(crate::util::find_aliased_operand(body).is_none(), "{}", text(&m, "f"));
    assert_not(&text(&m, "f"), "icmp ult v5");
    let runs: Vec<(&str, Vec<Val>)> = [(0, 4), (3, 4), (4, 4), (9, 4), (0, 0)].iter().map(|&(a, b)| ("f", vec![Val::u64(a), Val::u64(b)])).collect();
    check_runs(src, &m, &runs);
}

#[test]
fn loop_test_decided_on_entry_moves_to_the_latch() {
    use forge_interp::Val;
    // while i < 50 && s < 1000 { s += i * a; i += 1 }; return s + i
    let src = r#"
func @f(i64) -> i64 export {
block0(v0: i64):
  v1 = iconst.i64 0
  jump block1(v1, v1)
block1(v2: i64, v3: i64):
  v4 = iconst.i64 50
  v5 = icmp ult v2, v4
  brif v5, block2, block4
block2:
  v6 = iconst.i64 1000
  v7 = icmp ult v3, v6
  brif v7, block3, block4
block3:
  v8 = imul v2, v0
  v9 = iadd v3, v8
  v10 = iconst.i64 1
  v11 = iadd v2, v10
  jump block1(v11, v9)
block4:
  v12 = iadd v2, v3
  return v12
}
func @g(i64) -> i64 export {
block0(v0: i64):
  v1 = iconst.i64 0
  jump block1(v0, v1)
block1(v2: i64, v3: i64):
  v4 = iconst.i64 50
  v5 = icmp ult v2, v4
  brif v5, block2, block3
block2:
  v6 = iadd v3, v2
  v7 = iconst.i64 1
  v8 = iadd v2, v7
  jump block1(v8, v6)
block3:
  return v3
}
"#;
    let m = passes(src, &["rotate"]);
    let t = text(&m, "f");
    // The header only enters the body; both tests sit below the body, on
    // the next iteration's values, which the exit uses too.
    assert!(t.contains("block1(v2: i64, v3: i64):\n  jump block"), "{t}");
    assert_eq!(count(&t, "icmp ult v11"), 1, "{t}");
    assert_eq!(count(&t, "icmp ult v9"), 1, "{t}");
    assert!(t.contains("iadd v11, v9"), "{t}");
    // Entered with an unknown value: the test stays where it is.
    let g = text(&m, "g");
    assert!(g.contains("icmp ult v2"), "{g}");
    let runs: Vec<(&str, Vec<Val>)> =
        [0u64, 1, 3, 7, 100, 5000].iter().flat_map(|&a| [("f", vec![Val::u64(a)]), ("g", vec![Val::u64(a)])]).collect();
    check_runs(src, &m, &runs);
    opt(src, OptLevel::O3, &runs);
}

#[test]
fn loop_entered_behind_a_copy_of_its_test_rotates() {
    use forge_interp::Val;
    // if a < b { while a < b { s += a; a += 1 } }; return s, with the
    // guard comparing what the header compares (`@f`), or equivalent swapped
    // (`@h`: `ugt v1, v0`), or not quite: `ule` (`@g`), wrong order (`@k`:
    // `ult v1, v0`).
    let f = r#"
func @f(i64, i64) -> i64 export {
block0(v0: i64, v1: i64):
  v2 = iconst.i64 0
  v3 = icmp ult v0, v1
  brif v3, block5, block4(v2)
block5:
  jump block1(v0, v2)
block1(v4: i64, v5: i64):
  v6 = icmp ult v4, v1
  brif v6, block2, block4(v5)
block2:
  v7 = iadd v5, v4
  v8 = iconst.i64 1
  v9 = iadd v4, v8
  jump block1(v9, v7)
block4(v10: i64):
  return v10
}
"#;
    let src = format!(
        "{f}{}{}{}",
        f.replace("@f", "@g").replace("v3 = icmp ult", "v3 = icmp ule"),
        f.replace("@f", "@h").replace("v3 = icmp ult v0, v1", "v3 = icmp ugt v1, v0"),
        f.replace("@f", "@k").replace("v3 = icmp ult v0, v1", "v3 = icmp ult v1, v0"),
    );
    let m = passes(&src, &["rotate"]);
    for r in ["f", "h"] {
        let t = text(&m, r);
        assert!(t.contains("(v4: i64, v5: i64):\n  jump block"), "{r}:\n{t}");
        assert_eq!(count(&t, "icmp ult v9, v1"), 1, "{r}:\n{t}");
    }
    for g in ["g", "k"] {
        let g = text(&m, g);
        assert!(g.contains("(v4: i64, v5: i64):\n  v6 = icmp ult v4, v1"), "{g}");
    }
    let runs: Vec<(&str, Vec<Val>)> = [(0u64, 0u64), (0, 5), (3, 10), (10, 3), (7, 7)]
        .iter()
        .flat_map(|&(a, b)| ["f", "g", "h", "k"].map(|n| (n, vec![Val::u64(a), Val::u64(b)])))
        .collect();
    check_runs(&src, &m, &runs);
    opt(&src, OptLevel::O3, &runs);
}

#[test]
fn loop_carried_steps_are_summed_before_the_loop() {
    use forge_interp::Val;
    // acc = (acc + k) + 7 a trip (`@f`), or the same on four i32 lanes
    // (`@g`): one addition a trip waits for the one before, of `k + 7`
    // summed in front of the loop. `@h` also returns `acc + k`, which stays.
    let src = r#"
func @f(i64, i64) -> i64 export {
block0(v0: i64, v1: i64):
  v2 = iconst.i64 0
  jump block1(v2, v2)
block1(v3: i64, v4: i64):
  v5 = iadd v4, v1
  v6 = iconst.i64 7
  v7 = iadd v5, v6
  v8 = iconst.i64 1
  v9 = iadd v3, v8
  v10 = icmp ult v9, v0
  brif v10, block1(v9, v7), block2(v7)
block2(v11: i64):
  return v11
}
func @g(i64, i64) -> i32 export {
block0(v0: i64, v1: i64):
  v2 = iconst.i64 0
  v20 = trunc.i32 v1
  v21 = splat.i32x4 v20
  v22 = vconst 0, 0
  jump block1(v2, v22)
block1(v3: i64, v4: v128):
  v5 = viadd.i32x4 v4, v21
  v7 = viadd.i32x4 v21, v5
  v8 = iconst.i64 1
  v9 = iadd v3, v8
  v10 = icmp ult v9, v0
  brif v10, block1(v9, v7), block2(v7)
block2(v11: v128):
  v12 = vreduce_iadd.i32x4 v11
  return v12
}
func @h(i64, i64) -> i64 export {
block0(v0: i64, v1: i64):
  v2 = iconst.i64 0
  jump block1(v2, v2)
block1(v3: i64, v4: i64):
  v5 = iadd v4, v1
  v6 = iconst.i64 7
  v7 = iadd v5, v6
  v8 = iconst.i64 1
  v9 = iadd v3, v8
  v10 = icmp ult v9, v0
  brif v10, block1(v9, v7), block2(v5)
block2(v11: i64):
  return v11
}
"#;
    let m = passes(src, &["reassoc"]);
    let entry = |t: &str| t[..t.find("block1(").unwrap()].to_string();
    let t = text(&m, "f");
    assert_eq!(count(&t, "iadd v4, v1\n"), 0, "{t}");
    assert_eq!(count(&t, "= iadd v4, "), 1, "{t}");
    assert!(entry(&t).contains("iadd v1, "), "{t}");
    let g = text(&m, "g");
    assert_eq!(count(&g, "viadd.i32x4"), 2, "{g}");
    assert_eq!(count(&entry(&g), "viadd.i32x4"), 1, "{g}");
    let h = text(&m, "h");
    assert_eq!(count(&h, "iadd v4, v1\n"), 1, "{h}");
    assert_eq!(count(&h, "= iadd v4, "), 2, "{h}");
    let runs: Vec<(&str, Vec<Val>)> = [(0u64, 3u64), (1, 5), (9, u64::MAX - 2), (100, 1 << 40)]
        .iter()
        .flat_map(|&(n, k)| ["f", "g", "h"].map(|name| (name, vec![Val::u64(n), Val::u64(k)])))
        .collect();
    check_runs(src, &m, &runs);
    opt(src, OptLevel::O3, &runs);
    // On x86-64 without AVX, lanes are summed only when the addition in
    // between goes: kept, it would cost a copy (`@g` with `v5` used again).
    let reused = src.replace("  brif v10, block1(v9, v7), block2(v7)\nblock2(v11: v128):\n  v12 = vreduce_iadd.i32x4 v11\n", "  brif v10, block1(v9, v7), block2(v5)\nblock2(v11: v128):\n  v12 = vreduce_iadd.i32x4 v11\n");
    assert!(reused.contains("block2(v5)\nblock2(v11: v128)"), "{reused}");
    for (x86, kept, summed) in [(false, false, true), (true, false, true), (false, true, true), (true, true, false)] {
        let mut m = forge_ir::parse::parse_module(if kept { &reused } else { src }).unwrap();
        m.decls.x86_64 = x86;
        let decls = m.decls.clone();
        let cx = crate::PassCtx { decls: &decls, level: OptLevel::O3, attrs: None };
        let id = m.decls.func_by_name("g").unwrap();
        crate::run_pass("reassoc", m.bodies[id.index()].as_mut().unwrap(), &cx);
        let g = text(&m, "g");
        assert_eq!(count(&entry(&g), "viadd.i32x4") == 1, summed, "x86 {x86} kept {kept}\n{g}");
    }
}

#[test]
fn insert_chains_that_cover_every_lane_start_from_a_splat() {
    use forge_interp::Val;
    // Four inserts into `splat(d)` cover every lane: the first becomes
    // `splat(a)`, and `d` is not read (`@f`). Three do not (`@g`), nor does
    // a chain whose middle has another use (`@h`); a constant base stays
    // (`@k`). Inserting `x` into `splat(x)` is the splat (`@s`).
    let f = r#"
func @f(i32, i32, i32, i32) -> i64 export {
block0(v0: i32, v1: i32, v2: i32, v3: i32):
  v4 = splat.i32x4 v3
  v5 = insertlane.i32x4 v4, v0, 0
  v6 = insertlane.i32x4 v5, v1, 1
  v7 = insertlane.i32x4 v6, v2, 2
  v8 = insertlane.i32x4 v7, v3, 3
  v9 = extractlane.i32x4 v8, 0
  v10 = extractlane.i32x4 v8, 2
  v11 = vreduce_iadd.i32x4 v8
  v12 = uext.i64 v9
  v13 = uext.i64 v10
  v14 = uext.i64 v11
  v15 = iconst.i64 20
  v16 = ishl v13, v15
  v17 = iconst.i64 40
  v18 = ishl v14, v17
  v19 = bxor v12, v16
  v20 = bxor v19, v18
  return v20
}
"#;
    let g = f.replace("@f", "@g").replace("  v8 = insertlane.i32x4 v7, v3, 3\n", "  v8 = insertlane.i32x4 v7, v3, 2\n");
    let h = f.replace("@f", "@h").replace("  v9 = extractlane.i32x4 v8, 0\n", "  v9 = extractlane.i32x4 v6, 3\n");
    let k = f.replace("@f", "@k").replace("  v4 = splat.i32x4 v3\n", "  v4 = vconst 0, 0\n");
    let s = f.replace("@f", "@s").replace("  v4 = splat.i32x4 v3\n  v5 = insertlane.i32x4 v4, v0, 0\n", "  v4 = splat.i32x4 v0\n  v5 = insertlane.i32x4 v4, v0, 0\n");
    let src = format!("{f}{g}{h}{k}{s}");
    let m = passes(&src, &["instcombine", "dce"]);
    let t = text(&m, "f");
    assert!(t.contains("splat.i32x4 v0"), "{t}");
    assert_eq!(count(&t, "splat.i32x4 v3"), 0, "{t}");
    for name in ["g", "h"] {
        let t = text(&m, name);
        assert!(t.contains("splat.i32x4 v3") && !t.contains("splat.i32x4 v0"), "{t}");
    }
    let t = text(&m, "k");
    assert!(!t.contains("splat"), "{t}");
    let t = text(&m, "s");
    assert_eq!(count(&t, "insertlane.i32x4 v4, v0"), 0, "{t}");
    let runs: Vec<(&str, Vec<Val>)> = [(1u32, 2u32, 3u32, 4u32), (0xdead, 7, 0xffff_ffff, 9)]
        .iter()
        .flat_map(|&(a, b, c, d)| ["f", "g", "h", "k", "s"].map(|n| (n, vec![Val::new(forge_ir::Type::I32, a.into()), Val::new(forge_ir::Type::I32, b.into()), Val::new(forge_ir::Type::I32, c.into()), Val::new(forge_ir::Type::I32, d.into())])))
        .collect();
    check_runs(&src, &m, &runs);
}

#[test]
fn value_both_sides_of_a_branch_compute_is_hoisted() {
    use forge_interp::Val;
    let src = r#"
func @f(i64, i64, i64) -> i64 export {
block0(v0: i64, v1: i64, v2: i64):
  v3 = iconst.i64 10
  v4 = icmp ult v0, v3
  brif v4, block1, block2
block1:
  v5 = imul v1, v2
  v6 = icmp ugt v5, v0
  brif v6, block3, block2
block2:
  v7 = imul v1, v2
  v8 = iadd v7, v0
  return v8
block3:
  return v5
}
"#;
    let m = passes(src, &["hoist"]);
    let t = text(&m, "f");
    assert_eq!(count(&t, "imul"), 1, "{t}");
    let b0 = &t[..t.find("block1").unwrap()];
    assert!(b0.contains("imul v1, v2"), "{t}");
    let runs: Vec<(&str, Vec<Val>)> = [(3u64, 2u64, 5u64), (3, 1, 2), (30, 4, 5), (9, 0, 0)]
        .iter()
        .map(|&(a, b, c)| ("f", vec![Val::u64(a), Val::u64(b), Val::u64(c)]))
        .collect();
    check_runs(src, &m, &runs);
}

#[test]
fn ifconv_does_not_count_the_constants_of_a_side_block() {
    use forge_interp::Val;
    // if c != 0 { sum = sum * 31 + c; c = 0 }
    let src = r#"
func @f(i64, i64) -> i64 export {
block0(v0: i64, v1: i64):
  v20 = iconst.i64 0
  v21 = icmp ne v1, v20
  brif v21, block1, block2(v0, v1)
block1:
  v2 = iconst.i64 31
  v3 = imul v0, v2
  v4 = iconst.i64 5
  v5 = bxor v1, v4
  v6 = iadd v3, v5
  v7 = iconst.i64 0
  jump block2(v6, v7)
block2(v8: i64, v9: i64):
  v10 = iadd v8, v9
  return v10
}
"#;
    let m = passes(src, &["ifconv"]);
    let t = text(&m, "f");
    assert_eq!(count(&t, "brif"), 0, "{t}");
    assert_eq!(count(&t, "select"), 2, "{t}");
    let runs: Vec<(&str, Vec<Val>)> =
        [(3u64, 0u64), (3, 1), (1 << 60, 7), (0, 0)].iter().map(|&(a, c)| ("f", vec![Val::u64(a), Val::u64(c)])).collect();
    check_runs(src, &m, &runs);
}

#[test]
fn ifconv_converts_the_diamond_around_a_converted_one() {
    use forge_interp::Val;
    // median of three: if x == y { if z ^ x { c } else { b } } else { a }
    let src = r#"
func @f(i64, i64, i64) -> i64 export {
block0(v0: i64, v1: i64, v2: i64):
  v3 = icmp ult v0, v1
  v4 = icmp ult v0, v2
  v5 = icmp eq v3, v4
  brif v5, block1, block2(v0)
block1:
  v6 = icmp ult v1, v2
  v7 = bxor v3, v6
  brif v7, block2(v2), block2(v1)
block2(v8: i64):
  return v8
}
"#;
    let m = passes(src, &["ifconv"]);
    let t = text(&m, "f");
    assert_eq!(count(&t, "brif"), 0, "{t}");
    assert_eq!(count(&t, "select"), 2, "{t}");
    let runs: Vec<(&str, Vec<Val>)> = [(1u64, 2u64, 3u64), (1, 3, 2), (2, 1, 3), (2, 3, 1), (3, 1, 2), (3, 2, 1), (5, 5, 5)]
        .iter()
        .map(|&(a, b, c)| ("f", vec![Val::u64(a), Val::u64(b), Val::u64(c)]))
        .collect();
    check_runs(src, &m, &runs);
}

#[test]
fn unsigned_lower_bound_decides_a_later_zero_test() {
    use forge_interp::Val;
    // if len < 2 { 0 } else if len != 0 { len } else { 99 }
    let src = r#"
func @f(i64) -> i64 export {
block0(v0: i64):
  v1 = iconst.i64 2
  v2 = icmp ugt v1, v0
  brif v2, block1, block2
block1:
  v3 = iconst.i64 0
  return v3
block2:
  brif v0, block3, block4
block3:
  return v0
block4:
  v4 = iconst.i64 99
  return v4
}
"#;
    let m = passes(src, &["cse"]);
    let t = text(&m, "f");
    assert_eq!(count(&t, "brif"), 1, "{t}");
    let runs: Vec<(&str, Vec<Val>)> = [0u64, 1, 2, 3, u64::MAX].iter().map(|&a| ("f", vec![Val::u64(a)])).collect();
    check_runs(src, &m, &runs);
}


// ------------------------------------------------- function attributes

/// Applies a list of passes to every function, with the function
/// attributes of the module ([`crate::fnattr`]).
fn attr_passes(src: &str, list: &[&str]) -> Module {
    let mut m = parse(src);
    let decls = m.decls.clone();
    let table = crate::fnattr::solve_module(&m.bodies, &decls).unwrap();
    let cx = PassCtx { decls: &decls, level: OptLevel::O2, attrs: Some(crate::fnattr::AttrView { table: &table, hidden: None }) };
    for b in m.bodies.iter_mut().flatten() {
        for p in list {
            run_pass(p, b, &cx);
            forge_ir::verify::verify_function(b, Some(&decls)).unwrap_or_else(|e| panic!("{p}: {e}\n{b}"));
            // What `FORGE_VERIFY_EACH_PASS` checks as well.
            if let Some((blk, i, v)) = crate::util::find_aliased_operand(b) {
                panic!("{p}: aliased operand {v} in {i} ({blk})\n{b}");
            }
        }
    }
    m
}

#[test]
fn fnattr_summaries_of_readers_writers_and_cycles() {
    let src = r#"
decl @panic(i64) import cold noreturn
func @a(i64, i64) -> i64 local noinline {
block0(v0: i64, v1: i64):
  v2 = load.i64 v0
  brif v1, block1, block2
block1:
  v3 = iconst.i64 1
  v4 = isub v1, v3
  v5 = call @b(v0, v4)
  return v5
block2:
  return v2
}
func @b(i64, i64) -> i64 local noinline {
block0(v0: i64, v1: i64):
  v2 = iconst.i64 8
  v3 = iadd v0, v2
  v4 = call @a(v3, v1)
  return v4
}
func @w(i64, i64) local noinline {
block0(v0: i64, v1: i64):
  store v1, v0+8
  return
}
func @k(i64, i64) local noinline {
block0(v0: i64, v1: i64):
  store v0, v1
  return
}
func @ret(i64) -> i64 local noinline {
block0(v0: i64):
  v1 = iconst.i64 8
  v2 = iadd v0, v1
  return v2
}
func @p(i64, i64) -> i64 local noinline {
  ss0 = slot 8 align 8
block0(v0: i64, v1: i64):
  v2 = stack_addr ss0
  store v1, v2
  v3 = load.i64 v0
  brif v3, block1, block2
block1:
  call @panic(v0)
  trap 0
block2:
  v4 = load.i64 v2
  return v4
}
func @rec(i64, i64) local noinline {
block0(v0: i64, v1: i64):
  brif v1, block1, block2
block1:
  v2 = iconst.i64 1
  v3 = isub v1, v2
  store v3, v0
  call @rec(v0, v3)
  return
block2:
  return
}
"#;
    let m = parse(src);
    let t = crate::fnattr::solve_module(&m.bodies, &m.decls).unwrap();
    let s = |n: &str| t.get(m.decls.func_by_name(n).unwrap()).unwrap();
    // A mutually recursive pair of readers.
    for n in ["a", "b"] {
        assert!(s(n).no_write && s(n).arg_nocapture(0) && s(n).arg_readonly(0), "{n}: {:?}", s(n));
    }
    // Writes through its argument, keeps nothing.
    assert!(!s("w").no_write && s("w").arg_nocapture(0) && !s("w").arg_readonly(0), "{:?}", s("w"));
    // Stores argument 0 into argument 1.
    assert!(!s("k").arg_nocapture(0) && s("k").arg_nocapture(1) && !s("k").arg_readonly(1), "{:?}", s("k"));
    // A returned pointer is kept by the caller.
    assert!(s("ret").no_write && !s("ret").arg_nocapture(0), "{:?}", s("ret"));
    // Own stack slots and a call that does not return are not writes.
    assert!(s("p").no_write && s("p").arg_readonly(0), "{:?}", s("p"));
    // Self-recursion: writes through argument 0, in every instance.
    assert!(!s("rec").no_write && s("rec").arg_nocapture(0) && !s("rec").arg_readonly(0), "{:?}", s("rec"));
}

#[test]
fn memory_facts_survive_calls_that_do_not_write() {
    let src = r#"
func @peek(i64) -> i64 local noinline {
block0(v0: i64):
  v1 = load.i64 v0+8
  return v1
}
func @poke(i64) -> i64 local noinline {
block0(v0: i64):
  v1 = load.i64 v0+8
  store v1, v0+16
  return v1
}
func @f(i64) -> i64 export {
block0(v0: i64):
  v1 = load.i64 v0
  v2 = call @peek(v0)
  v3 = load.i64 v0
  v4 = iadd v1, v3
  v5 = iadd v4, v2
  return v5
}
func @g(i64) -> i64 export {
block0(v0: i64):
  v1 = load.i64 v0
  v2 = call @poke(v0)
  v3 = load.i64 v0
  v4 = iadd v1, v3
  v5 = iadd v4, v2
  return v5
}
"#;
    let m = attr_passes(src, &["cse", "dce"]);
    // `peek` only reads: the second load of `f` is the first one.
    assert_eq!(count(&text(&m, "f"), "load"), 1, "{}", text(&m, "f"));
    assert_has(&text(&m, "f"), "call @peek");
    // `poke` writes: `g` reads again.
    assert_eq!(count(&text(&m, "g"), "load"), 2, "{}", text(&m, "g"));
    // Without module context every call writes.
    let m0 = passes(src, &["cse", "dce"]);
    assert_eq!(count(&text(&m0, "f"), "load"), 2);
    let runs = [("f", vec![Val::i64(0x3_0000_0100)]), ("g", vec![Val::i64(0x3_0000_0100)])];
    check_runs(src, &m, &runs);
    let _ = opt(src, OptLevel::O2, &runs);
    let _ = opt(src, OptLevel::O3, &runs);
}

#[test]
fn slot_passed_to_nocapture_callees_keeps_its_facts() {
    let src = r#"
func @fill(i64, i64) local noinline {
block0(v0: i64, v1: i64):
  store v1, v0
  return
}
func @get(i64) -> i64 local noinline {
block0(v0: i64):
  v1 = load.i64 v0
  return v1
}
func @other(i64) local noinline {
block0(v0: i64):
  v1 = iconst.i64 7
  store v1, v0+8
  return
}
func @keep(i64, i64) local noinline {
block0(v0: i64, v1: i64):
  store v0, v1+16
  return
}
func @f(i64, i64) -> i64 export {
  ss0 = slot 16 align 8
block0(v0: i64, v1: i64):
  v2 = stack_addr ss0
  call @fill(v2, v1)
  v3 = load.i64 v2
  store v1, v0
  call @other(v0)
  v4 = load.i64 v2
  v5 = call @get(v2)
  v6 = load.i64 v2
  v7 = iadd v3, v4
  v8 = iadd v7, v5
  v9 = iadd v8, v6
  return v9
}
func @g(i64, i64) -> i64 export {
  ss0 = slot 16 align 8
block0(v0: i64, v1: i64):
  v2 = stack_addr ss0
  call @fill(v2, v1)
  v3 = load.i64 v2
  call @fill(v2, v0)
  v4 = load.i64 v2
  v5 = iadd v3, v4
  return v5
}
func @h(i64, i64) -> i64 export {
  ss0 = slot 16 align 8
block0(v0: i64, v1: i64):
  v2 = stack_addr ss0
  call @fill(v2, v1)
  call @keep(v2, v0)
  v3 = load.i64 v2
  call @other(v0)
  v4 = load.i64 v2
  v5 = iadd v3, v4
  return v5
}
"#;
    let m = attr_passes(src, &["cse", "dce"]);
    // ss0 only goes to callees that keep no pointer to it: the store
    // through v0, `other` (not given ss0) and `get` (reads it) leave the
    // value `fill` wrote.
    assert_eq!(count(&text(&m, "f"), "load"), 1, "{}", text(&m, "f"));
    // A second `fill` writes it again.
    assert_eq!(count(&text(&m, "g"), "load"), 2, "{}", text(&m, "g"));
    // `keep` stores the address: any call may write the slot from then on.
    assert_eq!(count(&text(&m, "h"), "load"), 2, "{}", text(&m, "h"));
    let p = Val::i64(0x3_0000_0100);
    let runs = [("f", vec![p, Val::i64(5)]), ("g", vec![p, Val::i64(5)])];
    check_runs(src, &m, &runs);
    let _ = opt(src, OptLevel::O2, &runs);
    let _ = opt(src, OptLevel::O3, &runs);
}

#[test]
fn slot_facts_cross_merges_with_calls_that_do_not_get_the_slot() {
    let src = r#"
func @fill(i64, i64) local noinline {
block0(v0: i64, v1: i64):
  store v1, v0
  return
}
func @other(i64) local noinline {
block0(v0: i64):
  v1 = iconst.i64 7
  store v1, v0+8
  return
}
func @f(i64, i64) -> i64 export {
  ss0 = slot 16 align 8
  ss1 = slot 16 align 8
block0(v0: i64, v1: i64):
  v2 = stack_addr ss0
  v3 = stack_addr ss1
  call @fill(v2, v1)
  call @fill(v3, v1)
  v4 = load.i64 v2
  v5 = load.i64 v3
  brif v1, block1, block2
block1:
  call @other(v0)
  call @fill(v3, v0)
  jump block2
block2:
  v6 = load.i64 v2
  v7 = load.i64 v3
  v8 = iadd v4, v5
  v9 = iadd v6, v7
  v10 = iadd v8, v9
  return v10
}
"#;
    let m = attr_passes(src, &["cse", "dce"]);
    let t = text(&m, "f");
    // ss0 is not written on the way to block2; ss1 is, in block1, which
    // reloads it for block2 (a block param).
    assert_eq!(count(&t, "load"), 3, "{t}");
    assert_not(&t, "v6 = load");
    assert_not(&t, "v7 = load");
    assert_has(&t, "brif v1, block1, block2(v5)");
    let p = Val::i64(0x3_0000_0100);
    let runs = [("f", vec![p, Val::i64(5)]), ("f", vec![p, Val::i64(0)])];
    check_runs(src, &m, &runs);
    let _ = opt(src, OptLevel::O3, &runs);
}

#[test]
fn stores_to_slots_only_calls_see_die() {
    let src = r#"
func @get(i64) -> i64 local noinline {
block0(v0: i64):
  v1 = load.i64 v0
  return v1
}
func @other(i64) local noinline {
block0(v0: i64):
  v1 = iconst.i64 7
  store v1, v0+8
  return
}
func @f(i64, i64) -> i64 export {
  ss0 = slot 16 align 8
block0(v0: i64, v1: i64):
  v2 = stack_addr ss0
  store v1, v2
  call @other(v0)
  store v0, v2
  v3 = call @get(v2)
  store v1, v2+8
  return v3
}
func @g(i64, i64) -> i64 export {
  ss0 = slot 16 align 8
block0(v0: i64, v1: i64):
  v2 = stack_addr ss0
  store v1, v2
  v3 = call @get(v2)
  store v0, v2
  v4 = call @get(v2)
  v5 = iadd v3, v4
  return v5
}
"#;
    let m = attr_passes(src, &["dse"]);
    // `other` cannot read ss0, so the first store is overwritten unseen;
    // the last one is never read before the return.
    let t = text(&m, "f");
    assert_eq!(count(&t, "store"), 1, "{t}");
    assert_has(&t, "store v0, v2");
    // `get` reads what was stored before each call.
    assert_eq!(count(&text(&m, "g"), "store"), 2, "{}", text(&m, "g"));
    let p = Val::i64(0x3_0000_0100);
    let runs = [("f", vec![p, Val::i64(5)]), ("g", vec![p, Val::i64(5)])];
    check_runs(src, &m, &runs);
    let _ = opt(src, OptLevel::O3, &runs);
}

#[test]
fn abi_return_slot_and_byref_arguments_are_not_captured() {
    let src = r#"
decl @make(i64 sret, i64) import
decl @take(i64 byref) import
decl @ext(i64) import
func @f(i64, i64) -> i64 export {
  ss0 = slot 16 align 8
  ss1 = slot 16 align 8
block0(v0: i64, v1: i64):
  v2 = stack_addr ss0
  v3 = stack_addr ss1
  call @make(v2, v1)
  store v1, v3
  call @take(v3)
  v4 = load.i64 v2
  v5 = load.i64 v3
  call @ext(v0)
  v6 = load.i64 v2
  v7 = load.i64 v3
  v8 = iadd v4, v5
  v9 = iadd v6, v7
  v10 = iadd v8, v9
  return v10
}
func @g(i64, i64) -> i64 export {
  ss0 = slot 16 align 8
block0(v0: i64, v1: i64):
  v2 = stack_addr ss0
  call @ext(v2)
  v3 = load.i64 v2
  call @ext(v0)
  v4 = load.i64 v2
  v5 = iadd v3, v4
  return v5
}
"#;
    let m = attr_passes(src, &["cse", "dce"]);
    // The callees may write the slots they are given, and `take` may have
    // written ss1 (v5 is not the stored v1); `ext` cannot reach either.
    let t = text(&m, "f");
    assert_eq!(count(&t, "load"), 2, "{t}");
    assert_has(&t, "v5 = load");
    // An ordinary pointer argument of an unknown function is kept.
    assert_eq!(count(&text(&m, "g"), "load"), 2, "{}", text(&m, "g"));
}

#[test]
fn new_allocation_does_not_alias_older_pointers() {
    let src = r#"
decl @__rust_alloc(i64, i64) -> i64 import
func @f(i64, i64) -> i64 export {
block0(v0: i64, v1: i64):
  v2 = load.i64 v0
  v3 = iconst.i64 16
  v4 = iconst.i64 8
  v5 = call @__rust_alloc(v3, v4)
  store v2, v5
  v6 = load.i64 v0
  store v6, v5+8
  v7 = load.i64 v1
  v8 = call @__rust_alloc(v3, v4)
  store v7, v8
  v9 = load.i64 v5
  v10 = load.i64 v1
  v11 = iadd v9, v10
  store v11, v5
  return v5
}
func @g(i64) -> i64 export {
block0(v0: i64):
  v1 = iconst.i64 16
  v2 = iconst.i64 8
  v3 = call @__rust_alloc(v1, v2)
  v4 = load.i64 v0+8
  v5 = load.i64 v4
  store v1, v3
  v6 = load.i64 v4
  v7 = iadd v5, v6
  return v7
}
"#;
    let m = attr_passes(src, &["cse", "dce"]);
    // The allocation calls write nothing, and stores into the new blocks
    // leave what v0/v1 (older) and the other block point to.
    let t = text(&m, "f");
    assert_eq!(count(&t, "load"), 2, "{t}");
    // v4 was loaded after the allocation: it may point into the block.
    let t = text(&m, "g");
    assert_has(&t, "v6 = load");
}

/// hashbrown's `find_inner(.., eq: &mut dyn FnMut(usize) -> bool)`: `@inner`
/// calls through a vtable. Inlined into `@find`, the early pipeline reads
/// the function out of the constant vtable; that direct call is inlined
/// after the first round, in `@find` and in `@outer`, which took `@find`'s
/// body, call included (or would have, had `@find` been larger).
const LATE_CALL: &str = r#"
data @vtable local rodata align 8 = "\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00" reloc 8 @eq
data @key local rodata align 8 = "\08\00\00\00\00\00\00\00\18\00\00\00\00\00\00\00"
func @eq(i64, i64) -> i8 local {
block0(v0: i64, v1: i64):
  v2 = load.i64 v0
  v3 = load.i64 v2
  v4 = load.i64 v2+8
  v5 = iconst.i64 3
  v6 = ishl v1, v5
  v7 = iadd v6, v3
  v8 = bxor v7, v4
  v9 = iconst.i64 255
  v10 = band v8, v9
  v11 = iconst.i64 0
  v12 = icmp eq v10, v11
  return v12
}
func @inner(i64, i64, i64) -> i64 local {
  sig0 = (i64, i64) -> i8
block0(v0: i64, v1: i64, v2: i64):
  v3 = iconst.i64 0
  jump block1(v3, v3)
block1(v4: i64, v5: i64):
  v6 = icmp ult v4, v2
  brif v6, block2, block3
block2:
  v7 = load.i64 v1+8
  v8 = call_indirect sig0, v7(v0, v4)
  v9 = uext.i64 v8
  v10 = iadd v5, v9
  v11 = iconst.i64 1
  v12 = iadd v4, v11
  jump block1(v12, v10)
block3:
  return v5
}
func @find(i64, i64) -> i64 local {
  ss0 = slot 8 align 8
block0(v0: i64, v1: i64):
  v2 = stack_addr ss0
  store v0, v2
  v3 = symbol_addr @vtable
  v4 = call @inner(v2, v3, v1)
  return v4
}
func @outer(i64) -> i64 export {
block0(v1: i64):
  v0 = symbol_addr @key
  v2 = call @find(v0, v1)
  v3 = call @find(v0, v2)
  v4 = iadd v2, v3
  return v4
}
"#;

#[test]
fn call_resolved_by_the_early_pipeline_is_inlined() {
    use forge_interp::Val;
    let runs = [("outer", vec![Val::u64(0)]), ("outer", vec![Val::u64(7)]), ("outer", vec![Val::u64(200)])];
    for level in [OptLevel::O2, OptLevel::O3] {
        let m = opt(LATE_CALL, level, &runs);
        let t = text(&m, "outer");
        assert_not(&t, "call");
    }
}

/// [`LATE_CALL`] with a key comparison of `2 * n` more instructions, and
/// the same lookup without a loop (`@once`: one candidate).
fn late_call_with_eq_of(n: usize) -> String {
    let mut body = String::new();
    for k in 0..n {
        body += &format!("  v{} = iadd v{}, v1\n  v{} = bxor v{}, v3\n", 20 + 2 * k, if k == 0 { 10 } else { 19 + 2 * k }, 21 + 2 * k, 20 + 2 * k);
    }
    let last = 19 + 2 * n;
    let eq = format!("{body}  v11 = iconst.i64 0\n  v12 = icmp eq v{last}, v11\n  return v12\n");
    let src = LATE_CALL.replace("  v11 = iconst.i64 0\n  v12 = icmp eq v10, v11\n  return v12\n", &eq);
    assert_ne!(src, LATE_CALL);
    src + r#"
func @first(i64, i64, i64) -> i64 local {
  sig0 = (i64, i64) -> i8
block0(v0: i64, v1: i64, v2: i64):
  v7 = load.i64 v1+8
  v8 = call_indirect sig0, v7(v0, v2)
  v9 = uext.i64 v8
  return v9
}
func @once(i64) -> i64 export {
  ss0 = slot 8 align 8
block0(v1: i64):
  v0 = symbol_addr @key
  v2 = stack_addr ss0
  store v0, v2
  v3 = symbol_addr @vtable
  v4 = call @first(v2, v3, v1)
  v5 = call @first(v2, v3, v4)
  v6 = iadd v4, v5
  return v6
}
"#
}

/// The comparison of a hash table's keys is often larger than what a call
/// resolved late may take (an enum of two indices, a `ContainerID`): it
/// is still inlined where it runs once per candidate bucket, in the probe
/// loop, and stays a call elsewhere.
#[test]
fn call_resolved_late_takes_a_larger_callee_in_a_loop() {
    use forge_interp::Val;
    let runs = [("outer", vec![Val::u64(0)]), ("outer", vec![Val::u64(7)]), ("once", vec![Val::u64(5)]), ("once", vec![Val::u64(200)])];
    // 9 + 2 * 16 instructions: over the limit outside loops, under the one in them.
    let src = late_call_with_eq_of(16);
    for level in [OptLevel::O2, OptLevel::O3] {
        let m = opt(&src, level, &runs);
        assert_not(&text(&m, "outer"), "call");
        let t = text(&m, "once");
        assert_eq!(count(&t, "call @eq"), 2, "{t}");
    }
    // Too large for a loop as well.
    let src = late_call_with_eq_of(30);
    let m = opt(&src, OptLevel::O3, &runs);
    assert_has(&text(&m, "outer"), "call @eq");
}

#[test]
fn devirtualized_call_is_a_call_graph_edge() {
    // The caller comes first in the module. The indirect call becomes a
    // direct one before the call graph is built, so the callee is finished
    // (and inlined) first whatever the order or the thread timing.
    let src = r#"
func @main(i64) -> i64 export {
  sig0 = (i64) -> i64
block0(v0: i64):
  v1 = symbol_addr @callee
  v2 = call_indirect sig0, v1(v0)
  return v2
}
func @callee(i64) -> i64 local {
block0(v0: i64):
  v1 = iconst.i64 2
  v2 = imul v0, v1
  return v2
}
"#;
    let m = opt(src, OptLevel::O2, &[("main", vec![Val::i64(21)])]);
    let t = text(&m, "main");
    assert_not(&t, "call");
    assert_has(&t, "ishl");
}

const HEAP_TEMPS: &str = r#"
decl @__rust_no_alloc_shim_is_unstable_v2() import
decl @__rust_alloc(i64, i64) -> i64 import
decl @__rust_dealloc(i64, i64, i64) import
decl @__rust_realloc(i64, i64, i64, i64) -> i64 import
decl @handle_alloc_error(i64, i64) import cold noreturn
decl @sink(i64) import
data @msg local rodata align 1 = "expected literal"
data @cell local data align 8 = "\00\00\00\00\00\00\00\00"
func @boxed(i64) -> i64 export {
block0(v0: i64):
  v1 = iconst.i64 40
  v2 = iconst.i64 8
  call @__rust_no_alloc_shim_is_unstable_v2()
  v3 = call @__rust_alloc(v1, v2)
  brif v3, block1, block2
block1:
  v4 = nonnull.i64 v3
  store v0, v4+8
  v5 = load.i64 v4+8
  v6 = iconst.i64 1
  v7 = iadd v5, v6
  call @__rust_dealloc(v4, v1, v2)
  return v7
block2: cold
  call @handle_alloc_error(v2, v1)
  trap 1
}
func @message(i64) -> i64 export {
block0(v0: i64):
  v2 = iconst.i64 1
  v9 = symbol_addr @msg
  brif v0, block1, block3
block1:
  call @__rust_no_alloc_shim_is_unstable_v2()
  v3 = call @__rust_alloc(v0, v2)
  brif v3, block2, block4
block2:
  memcpy v3, v9, v0
  call @__rust_dealloc(v3, v0, v2)
  jump block3
block3:
  return v0
block4: cold
  call @handle_alloc_error(v2, v0)
  trap 1
}
func @maybe_empty(i64) -> i64 export {
block0(v0: i64):
  v2 = iconst.i64 1
  v9 = symbol_addr @msg
  brif v0, block1, block2(v2)
block1:
  v3 = call @__rust_alloc(v0, v2)
  brif v3, block2(v3), block4
block2(v4: i64):
  memcpy v4, v9, v0
  brif v0, block5, block3
block5:
  call @__rust_dealloc(v4, v0, v2)
  jump block3
block3:
  return v0
block4: cold
  call @handle_alloc_error(v2, v0)
  trap 1
}
func @in_loop(i64) -> i64 export {
block0(v0: i64):
  v1 = iconst.i64 16
  v2 = iconst.i64 8
  v3 = iconst.i64 0
  jump block1(v3, v3)
block1(v4: i64, v5: i64):
  v6 = icmp eq v4, v0
  brif v6, block3, block2
block2:
  v7 = call @__rust_alloc(v1, v2)
  store v4, v7
  store v5, v7+8
  v8 = load.i64 v7
  v9 = load.i64 v7+8
  v10 = iadd v8, v9
  call @__rust_dealloc(v7, v1, v2)
  v11 = iconst.i64 1
  v12 = iadd v4, v11
  jump block1(v12, v10)
block3:
  return v5
}
func @two_paths(i64, i64) -> i64 export {
block0(v0: i64, v1: i64):
  v2 = iconst.i64 24
  v3 = iconst.i64 8
  brif v0, block1, block2
block1:
  v4 = call @__rust_alloc(v2, v3)
  store v1, v4+8
  jump block3(v4)
block2:
  v5 = call @__rust_alloc(v2, v3)
  v6 = iconst.i64 7
  store v6, v5+8
  jump block3(v5)
block3(v7: i64):
  v8 = load.i64 v7+8
  call @__rust_dealloc(v7, v2, v3)
  return v8
}
func @two_live(i64, i64) -> i64 export {
block0(v0: i64, v1: i64):
  v2 = iconst.i64 24
  v3 = iconst.i64 8
  v4 = call @__rust_alloc(v2, v3)
  store v1, v4+8
  v5 = call @__rust_alloc(v2, v3)
  v6 = iconst.i64 7
  store v6, v5+8
  brif v0, block3(v4), block3(v5)
block3(v7: i64):
  v8 = load.i64 v7+8
  v9 = load.i64 v4+8
  v10 = iadd v8, v9
  return v10
}
func @returned(i64) -> i64 export {
block0(v0: i64):
  v1 = iconst.i64 16
  v2 = iconst.i64 8
  v3 = call @__rust_alloc(v1, v2)
  store v0, v3
  return v3
}
func @stored(i64) -> i64 export {
block0(v0: i64):
  v1 = iconst.i64 16
  v2 = iconst.i64 8
  v3 = call @__rust_alloc(v1, v2)
  store v0, v3
  v4 = symbol_addr @cell
  store v3, v4
  v5 = load.i64 v3
  return v5
}
func @passed(i64) -> i64 export {
block0(v0: i64):
  v1 = iconst.i64 16
  v2 = iconst.i64 8
  v3 = call @__rust_alloc(v1, v2)
  store v0, v3
  call @sink(v3)
  v5 = load.i64 v3
  call @__rust_dealloc(v3, v1, v2)
  return v5
}
func @grown(i64) -> i64 export {
block0(v0: i64):
  v1 = iconst.i64 16
  v2 = iconst.i64 8
  v3 = call @__rust_alloc(v1, v2)
  store v0, v3
  v4 = iconst.i64 64
  v5 = call @__rust_realloc(v3, v1, v2, v4)
  v6 = load.i64 v5
  call @__rust_dealloc(v5, v4, v2)
  return v6
}
func @large(i64) -> i64 export {
block0(v0: i64):
  v1 = iconst.i64 8192
  v2 = iconst.i64 8
  v3 = call @__rust_alloc(v1, v2)
  store v0, v3+4096
  v5 = load.i64 v3+4096
  call @__rust_dealloc(v3, v1, v2)
  return v5
}
func @merged(i64, i64) -> i64 export {
block0(v0: i64, v1: i64):
  v2 = iconst.i64 16
  v3 = iconst.i64 8
  v4 = call @__rust_alloc(v2, v3)
  store v0, v4
  brif v0, block1(v4), block1(v1)
block1(v5: i64):
  v6 = load.i64 v5
  return v6
}
"#;

#[test]
fn private_heap_allocations_leave_the_heap() {
    use forge_interp::Val;
    let m = passes(HEAP_TEMPS, &["heap2stack"]);
    // A box that is written, read and freed: a stack slot, then a scalar.
    let t = text(&m, "boxed");
    assert_not(&t, "__rust_alloc");
    assert_not(&t, "__rust_dealloc");
    assert_not(&t, "handle_alloc_error");
    assert_not(&t, "store");
    // A message copied to the heap and dropped unread, of unknown length.
    let t = text(&m, "message");
    assert_not(&t, "__rust_alloc");
    assert_not(&t, "__rust_dealloc");
    assert_not(&t, "memcpy");
    // ... also when the empty case skips the allocation.
    let t = text(&m, "maybe_empty");
    assert_not(&t, "__rust_alloc");
    assert_not(&t, "__rust_dealloc");
    // One slot serves every iteration.
    let t = text(&m, "in_loop");
    assert_not(&t, "__rust_alloc");
    assert_not(&t, "__rust_dealloc");
    // Two allocations dropped by the same code share the slot...
    let t = text(&m, "two_paths");
    assert_not(&t, "__rust_alloc");
    assert_not(&t, "__rust_dealloc");
    // ... unless both exist at once.
    assert_eq!(count(&text(&m, "two_live"), "call @__rust_alloc"), 2);
    // Returned, stored, handed to an unknown callee, reallocated, too
    // large for the stack, or merged with another pointer: unchanged.
    for name in ["returned", "stored", "passed", "grown", "large", "merged"] {
        assert_has(&text(&m, name), "call @__rust_alloc");
    }
    assert_has(&text(&m, "passed"), "call @__rust_dealloc");
    let runs = [
        ("boxed", vec![Val::u64(41)]),
        ("message", vec![Val::u64(0)]),
        ("message", vec![Val::u64(16)]),
        ("maybe_empty", vec![Val::u64(0)]),
        ("maybe_empty", vec![Val::u64(9)]),
        ("in_loop", vec![Val::u64(0)]),
        ("in_loop", vec![Val::u64(7)]),
        ("large", vec![Val::u64(3)]),
        ("two_paths", vec![Val::u64(0), Val::u64(5)]),
        ("two_paths", vec![Val::u64(1), Val::u64(5)]),
        ("two_live", vec![Val::u64(0), Val::u64(5)]),
        ("two_live", vec![Val::u64(1), Val::u64(5)]),
        ("grown", vec![Val::u64(9)]),
    ];
    check_runs(HEAP_TEMPS, &m, &runs);
    // The pipeline: also through the module driver.
    let m = opt(HEAP_TEMPS, OptLevel::O3, &runs);
    assert_not(&text(&m, "boxed"), "__rust_alloc");
    assert_not(&text(&m, "in_loop"), "__rust_alloc");
}

/// The promotion itself, before the cleanup passes `heap2stack` runs: a
/// block param that carried the allocation is the slot's address now, and
/// is neither left in the param list as an alias (invalid IR, caught by
/// `FORGE_VERIFY_EACH_PASS` in the nested `sroa`) nor passed on the edges.
#[test]
fn heap2stack_removes_the_params_it_replaces() {
    let mut m = parse(HEAP_TEMPS);
    let decls = m.decls.clone();
    let cx = PassCtx { decls: &decls, level: OptLevel::O2, attrs: None };
    for b in m.bodies.iter_mut().flatten() {
        crate::heap2stack::run_once(b, &cx);
        forge_ir::verify::verify_function(b, Some(&decls)).unwrap_or_else(|e| panic!("{e}\n{b}"));
        assert!(crate::util::find_aliased_operand(b).is_none(), "{b}");
    }
    let t = text(&m, "two_paths");
    assert_not(&t, "__rust_alloc");
    assert_has(&t, "stack_addr");
    assert_not(&t, "jump block3(");
}

#[test]
fn allocator_shim_marker_call_is_dropped() {
    let src = r#"
decl @__rust_no_alloc_shim_is_unstable_v2() import
decl @_RNvCsc4aNUjb6LIV_7___rustc35___rust_no_alloc_shim_is_unstable_v2() import
decl @__rust_alloc(i64, i64) -> i64 import
func @f(i64) -> i64 export {
block0(v0: i64):
  v1 = iconst.i64 8
  call @__rust_no_alloc_shim_is_unstable_v2()
  call @_RNvCsc4aNUjb6LIV_7___rustc35___rust_no_alloc_shim_is_unstable_v2()
  v2 = call @__rust_alloc(v0, v1)
  return v2
}
"#;
    let t = text(&passes(src, &["instcombine"]), "f");
    assert_not(&t, "no_alloc_shim");
    assert_has(&t, "call @__rust_alloc");
}

#[test]
fn short_copies_of_unknown_length_are_inline() {
    use forge_interp::Val;
    let src = r#"
func @f(i64, i64, i64) -> i64 export {
  ss0 = slot 32 align 8
  ss1 = slot 32 align 8
block0(v0: i64, v1: i64, v2: i64):
  v3 = stack_addr ss0
  v4 = stack_addr ss1
  v5 = iconst.i64 -7046029254386353131
  v6 = imul v1, v5
  v7 = imul v6, v5
  v8 = imul v7, v5
  store v1, v3
  store v6, v3+8
  store v7, v3+16
  store v8, v3+24
  v9 = iconst.i64 0
  store v9, v4
  store v9, v4+8
  store v9, v4+16
  store v9, v4+24
  v10 = iadd v3, v2
  v11 = iadd v4, v2
  MEMOP v11, v10, v0
  v12 = load.i64 v4
  v13 = load.i64 v4+8
  v14 = load.i64 v4+16
  v15 = load.i64 v4+24
  v16 = imul v12, v5
  v17 = bxor v16, v13
  v18 = imul v17, v5
  v19 = bxor v18, v14
  v20 = imul v19, v5
  v21 = bxor v20, v15
  return v21
}
func @rows(i64, i64, i64) export {
block0(v0: i64, v1: i64, v2: i64):
  v3 = iconst.i64 5
  v4 = ishl v2, v3
  memcpy v0, v1, v4
  return
}
"#;
    for op in ["memcpy", "memmove"] {
        let src = src.replace("MEMOP", op);
        let m = passes(&src, &["small_copy"]);
        let t = text(&m, "f");
        assert_eq!(count(&t, op), 1, "{t}");
        assert_eq!(count(&t, "icmp ugt"), 1, "{t}");
        assert_has(&t, "load.i8");
        assert_has(&t, "load.i32");
        // len * 32: never short unless empty.
        assert_not(&text(&m, "rows"), "icmp");
        let mut runs = Vec::new();
        for n in 0..=20u64 {
            for off in [0u64, 3] {
                runs.push(("f", vec![Val::u64(n), Val::u64(0x0123_4567_89ab_cdef + n), Val::u64(off)]));
            }
        }
        check_runs(&src, &m, &runs);
        opt(&src, OptLevel::O3, &runs);
    }
}

#[test]
fn callee_whose_result_is_dropped_at_once_is_inlined() {
    // `peek` asks a parser for a value only to see whether there is one:
    // the error the parser allocates is freed at once. The parser is far
    // above the inlining threshold and has another caller; it is inlined
    // into `peek` all the same, and the allocation disappears there.
    use forge_interp::Val;
    let mut chain = String::new();
    for k in 0..500 {
        chain.push_str(&format!("  v{} = imul v{}, v9\n  v{} = iadd v{}, v1\n", 20 + 2 * k, 18 + 2 * k + 1, 21 + 2 * k, 20 + 2 * k));
    }
    let last = 21 + 2 * 499;
    let src = format!(
        r#"
decl @__rust_alloc(i64, i64) -> i64 import
decl @__rust_dealloc(i64, i64, i64) import
func @make(i64, i64) local {{
block0(v0: i64, v1: i64):
  v9 = iconst.i64 31
  v19 = iadd v1, v9
  brif v1, block1, block2
block1:
{chain}  v2 = iconst.i64 0
  store v2, v0
  store v{last}, v0+8
  return
block2:
  v3 = iconst.i64 24
  v4 = iconst.i64 8
  v5 = call @__rust_alloc(v3, v4)
  store v9, v5
  v6 = iconst.i64 1
  store v6, v0
  store v5, v0+8
  return
}}
func @peek(i64) -> i64 export {{
  ss0 = slot 16 align 8
block0(v0: i64):
  v1 = stack_addr ss0
  call @make(v1, v0)
  v2 = load.i64 v1
  brif v2, block1, block2
block1:
  v3 = load.i64 v1+8
  v4 = iconst.i64 24
  v5 = iconst.i64 8
  call @__rust_dealloc(v3, v4, v5)
  v6 = iconst.i64 0
  return v6
block2:
  v7 = load.i64 v1+8
  return v7
}}
func @keep(i64, i64) export {{
block0(v0: i64, v1: i64):
  call @make(v0, v1)
  return
}}
"#
    );
    let runs = [("peek", vec![Val::u64(0)]), ("peek", vec![Val::u64(5)])];
    let m = opt(&src, OptLevel::O3, &runs);
    let t = text(&m, "peek");
    assert_not(&t, "call @make");
    assert_not(&t, "__rust_alloc");
    assert_not(&t, "__rust_dealloc");
    // The other caller keeps the call: the result is its own caller's.
    assert_has(&text(&m, "keep"), "call @make");
}

/// `peek` drops what `make` hands back at once. `make` is far above the
/// inlining threshold and has `callers` other callers; it allocates what
/// `peek` frees itself, or (`own` false) gets it from `fresh`.
fn dropped_result_src(own: bool, callers: usize) -> String {
    let mut chain = String::new();
    for k in 0..500 {
        chain.push_str(&format!("  v{} = imul v{}, v9\n  v{} = iadd v{}, v1\n", 20 + 2 * k, 18 + 2 * k + 1, 21 + 2 * k, 20 + 2 * k));
    }
    let last = 21 + 2 * 499;
    let alloc = if own { "v5 = call @__rust_alloc(v3, v4)" } else { "v5 = call @fresh(v3, v4)" };
    let mut src = format!(
        r#"
decl @__rust_alloc(i64, i64) -> i64 import
decl @__rust_dealloc(i64, i64, i64) import
func @fresh(i64, i64) -> i64 local noinline {{
block0(v0: i64, v1: i64):
  v2 = call @__rust_alloc(v0, v1)
  return v2
}}
func @make(i64, i64) local {{
block0(v0: i64, v1: i64):
  v9 = iconst.i64 31
  v19 = iadd v1, v9
  brif v1, block1, block2
block1:
{chain}  v2 = iconst.i64 0
  store v2, v0
  store v{last}, v0+8
  return
block2:
  v3 = iconst.i64 24
  v4 = iconst.i64 8
  {alloc}
  store v9, v5
  v6 = iconst.i64 1
  store v6, v0
  store v5, v0+8
  return
}}
func @peek(i64) -> i64 export {{
  ss0 = slot 16 align 8
block0(v0: i64):
  v1 = stack_addr ss0
  call @make(v1, v0)
  v2 = load.i64 v1
  brif v2, block1, block2
block1:
  v3 = load.i64 v1+8
  v4 = iconst.i64 24
  v5 = iconst.i64 8
  call @__rust_dealloc(v3, v4, v5)
  v6 = iconst.i64 0
  return v6
block2:
  v7 = load.i64 v1+8
  return v7
}}
"#
    );
    for k in 0..callers {
        src.push_str(&format!("func @keep{k}(i64, i64) export {{\nblock0(v0: i64, v1: i64):\n  call @make(v0, v1)\n  return\n}}\n"));
    }
    src
}

#[test]
fn dropped_result_callee_that_does_not_allocate_stays_a_call() {
    // What `peek` frees was not built by `make` (`map.insert` handing back
    // the old value): no allocation meets its release with `make` inlined.
    use forge_interp::Val;
    let runs = [("peek", vec![Val::u64(0)]), ("peek", vec![Val::u64(5)])];
    let m = opt(&dropped_result_src(false, 1), OptLevel::O3, &runs);
    assert_has(&text(&m, "peek"), "call @make");
    // The same with the allocation in `make`: inlined, and removed.
    let m = opt(&dropped_result_src(true, 1), OptLevel::O3, &runs);
    let t = text(&m, "peek");
    assert_not(&t, "call @make");
    assert_not(&t, "__rust_alloc");
}

#[test]
fn hinted_callee_with_many_call_sites_stays_a_call_above_the_plain_threshold() {
    // `mid` costs 300: `inlinehint` brings it into its three callers, not
    // into sixteen.
    use forge_interp::Val;
    let module = |callers: usize| {
        let mut chain = String::new();
        for k in 0..150 {
            chain.push_str(&format!("  v{} = imul v{}, v0\n  v{} = iadd v{}, v1\n", 20 + 2 * k, 18 + 2 * k + 1, 21 + 2 * k, 20 + 2 * k));
        }
        let last = 21 + 2 * 149;
        let mut src = format!("func @mid(i64, i64) -> i64 local inlinehint {{\nblock0(v0: i64, v1: i64):\n  v19 = iadd v0, v1\n{chain}  return v{last}\n}}\n");
        for k in 0..callers {
            src.push_str(&format!("func @c{k}(i64, i64) -> i64 export {{\nblock0(v0: i64, v1: i64):\n  v2 = iconst.i64 {k}\n  v3 = iadd v1, v2\n  v4 = call @mid(v0, v3)\n  return v4\n}}\n"));
        }
        src
    };
    let runs = [("c0", vec![Val::u64(3), Val::u64(7)]), ("c2", vec![Val::u64(5), Val::u64(1)])];
    let m = opt(&module(3), OptLevel::O3, &runs);
    assert_not(&text(&m, "c0"), "call @mid");
    let m = opt(&module(16), OptLevel::O3, &runs);
    assert_has(&text(&m, "c0"), "call @mid");
    assert_has(&text(&m, "c15"), "call @mid");
}

#[test]
fn fresh_allocation_meeting_unknown_pointers_gets_its_own_drop() {
    // m(p, len): frees p. One edge brings a fresh allocation with a
    // constant length, the other a pointer of unknown origin: the region is
    // split, and the fresh copy needs neither allocation nor free.
    use forge_interp::Val;
    let src = r#"
decl @__rust_alloc(i64, i64) -> i64 import
decl @__rust_dealloc(i64, i64, i64) import
func @f(i64, i64, i64) -> i64 export {
block0(v0: i64, v1: i64, v2: i64):
  v3 = iconst.i64 16
  v4 = iconst.i64 8
  brif v0, block1, block2
block1:
  v5 = call @__rust_alloc(v3, v4)
  store v2, v5
  v6 = iconst.i64 1
  jump block3(v5, v6)
block2:
  v7 = load.i64 v1
  v8 = load.i64 v1+8
  jump block3(v7, v8)
block3(v9: i64, v10: i64):
  v11 = load.i64 v9
  brif v10, block4, block5
block4:
  call @__rust_dealloc(v9, v3, v4)
  jump block5
block5:
  return v11
}
"#;
    let m = passes(src, &["tagsplit", "heap2stack"]);
    let t = text(&m, "f");
    assert_not(&t, "__rust_alloc");
    assert_eq!(count(&t, "call @__rust_dealloc"), 1, "{t}");
    check_runs(src, &m, &[("f", vec![Val::u64(1), Val::u64(0), Val::u64(42)])]);
}

#[test]
fn cold_exit_computation_sinks_out_of_the_loop() {
    // bytes.split_at(i) / split_first() in a scan loop: the rest of the
    // slice is only needed by the exit that handles a special byte.
    let src = r#"
func @scan(i64, i64) -> i64 export {
block0(v0: i64, v1: i64):
  v2 = iconst.i64 0
  v3 = iconst.i64 1
  jump block1(v2)
block1(v4: i64):
  v5 = icmp ult v4, v1
  brif v5, block2, block4
block2:
  v6 = isub v1, v4
  brif v6, block3, block5
block3:
  v7 = isub v6, v3
  v8 = iadd v0, v4
  v9 = iadd v8, v3
  v10 = load.i8 notrap v8
  v11 = iadd v4, v3
  brif v10, block6, block1(v11)
block4:
  return v2
block5: cold
  trap 1
block6:
  v12 = iadd v9, v7
  return v12
}
"#;
    let m = passes(src, &["cse", "cfg_simplify", "sink", "dce"]);
    let t = text(&m, "scan");
    // `len - i` is not zero inside `i < len`.
    assert_not(&t, "trap 1");
    // The remainder is computed on the exit, not in the loop.
    let exit = t.split("block6:").nth(1).unwrap_or_else(|| panic!("{t}"));
    assert_eq!(count(exit, "isub"), 2, "{t}");
    assert_eq!(count(&t, "isub"), 2, "{t}");
    let mut mem = vec![7u8, 9, 0, 3];
    let p = mem.as_mut_ptr() as i64;
    check_runs(src, &m, &[("scan", vec![Val::i64(p), Val::i64(4)]), ("scan", vec![Val::i64(p), Val::i64(0)])]);
}

/// `for x in &table { if x.key == key { .. x .. } }`: the iterator bumps
/// its pointer before the element is looked at.
const BUMPED_SCAN: &str = r#"
data @tab local rodata align 8 = "\01\00\00\00\00\00\00\00\07\00\00\00\00\00\00\00\02\00\00\00\00\00\00\00\09\00\00\00\00\00\00\00\03\00\00\00\00\00\00\00\07\00\00\00\00\00\00\00"
func @scan(i64) -> i64 export {
block0(v0: i64):
  v1 = symbol_addr @tab
  v2 = iconst.i64 48
  v3 = iadd v1, v2
  v20 = iconst.i64 0
  jump block1(v1, v20)
block1(v4: i64, v5: i64):
  v6 = icmp eq v4, v3
  brif v6, block4, block2
block2:
  v7 = iconst.i64 16
  v8 = iadd v4, v7
  v9 = nonnull.i64 v4
  v10 = load.i64 v9+8
  v11 = icmp ne v10, v0
  brif v11, block1(v8, v5), block3
block3:
  v12 = load.i64 v4
  v13 = isub v9, v1
  v14 = iadd v12, v13
  v15 = iadd v5, v14
  jump block1(v8, v15)
block4:
  return v5
}
"#;

#[test]
fn uses_after_a_pointer_increment_read_through_it() {
    let runs = [("scan", vec![Val::i64(7)]), ("scan", vec![Val::i64(9)]), ("scan", vec![Val::i64(4)])];
    let m = passes(BUMPED_SCAN, &["bump", "sink", "dce"]);
    let t = text(&m, "scan");
    check_runs(BUMPED_SCAN, &m, &runs);
    // (Printed values are renumbered: the blocks are told apart by their
    // place between the branches.)
    let parts: Vec<&str> = t.split("brif").collect();
    assert_eq!(parts.len(), 3, "{t}");
    let (body, found) = (parts[1], parts[2]);
    // The key is read from the new pointer; the old one ends at the
    // increment, the only addition of the block.
    assert_eq!(count(body, "iadd"), 1, "{t}");
    assert_has(body, "-8\n");
    assert_not(body, "nonnull");
    // The element too; the address itself is only computed for the one
    // that matches.
    assert_has(found, "-16\n");
    assert_eq!(count(found, "iadd"), 3, "{t}");
    assert_not(&t, "nonnull");
    assert_not(&t, "+8\n");
    // And through the whole pipeline.
    opt(BUMPED_SCAN, OptLevel::O3, &runs);
}

/// `v.iter().position(|x| x.key == key)`: the loop leaves with the
/// counter's value from before its increment.
#[test]
fn a_counter_left_with_on_an_exit_is_recomputed_on_that_edge() {
    let src = r#"
data @tab local rodata align 8 = "\01\00\00\00\00\00\00\00\07\00\00\00\00\00\00\00\02\00\00\00\00\00\00\00\09\00\00\00\00\00\00\00\03\00\00\00\00\00\00\00\07\00\00\00\00\00\00\00"
func @find(i64) -> i64 export {
block0(v0: i64):
  v1 = symbol_addr @tab
  v2 = iconst.i64 48
  v3 = iadd v1, v2
  v20 = iconst.i64 0
  jump block1(v1, v20)
block1(v4: i64, v5: i64):
  v6 = icmp eq v4, v3
  brif v6, block3(v5), block2
block2:
  v7 = iconst.i64 16
  v8 = iadd v4, v7
  v9 = iconst.i64 1
  v10 = iadd v5, v9
  v11 = load.i64 v4+8
  v12 = icmp eq v11, v0
  brif v12, block3(v5), block1(v8, v10)
block3(v13: i64):
  return v13
}
"#;
    let runs = [("find", vec![Val::i64(7)]), ("find", vec![Val::i64(9)]), ("find", vec![Val::i64(5)])];
    let m = passes(src, &["bump", "sink", "dce"]);
    let t = text(&m, "find");
    check_runs(src, &m, &runs);
    // The exit that passed the old counter goes through a block that
    // computes it; the loop itself only has the two increments.
    assert_eq!(count(&t, "jump"), 2, "{t}");
    assert_has(&t, "iconst.i64 -1\n");
    let body = t.split("brif").nth(1).unwrap();
    assert_eq!(count(body, "iadd"), 2, "{t}");
    assert_has(body, "-8\n");
    opt(src, OptLevel::O3, &runs);
}

/// A node search that leaves with the counter where the key is found and
/// where it is passed, in two blocks out of the loop: each computes the
/// old value from the new one, and the loop keeps one counter.
#[test]
fn a_counter_used_at_two_exits_is_recomputed_at_each() {
    let src = r#"
data @tab local rodata align 8 = "\01\00\00\00\00\00\00\00\07\00\00\00\00\00\00\00\02\00\00\00\00\00\00\00\09\00\00\00\00\00\00\00\03\00\00\00\00\00\00\00\0b\00\00\00\00\00\00\00"
func @find(i64, i64) -> i64 export {
block0(v0: i64, v30: i64):
  v1 = symbol_addr @tab
  v2 = iconst.i64 48
  v3 = iadd v1, v2
  v20 = iconst.i64 0
  jump block1(v1, v20)
block1(v4: i64, v5: i64):
  v6 = icmp eq v4, v3
  brif v6, block5, block2
block2:
  v7 = iconst.i64 16
  v8 = iadd v4, v7
  v9 = iconst.i64 1
  v10 = iadd v5, v9
  v11 = load.i64 v4+8
  v12 = icmp eq v11, v0
  brif v12, block3, block6
block6:
  v14 = icmp ugt v11, v0
  brif v14, block4, block1(v8, v10)
block3:
  v15 = iadd v30, v5
  return v15
block4:
  v16 = iconst.i64 3
  v17 = imul v30, v16
  v18 = iadd v17, v5
  return v18
block5:
  v19 = iconst.i64 -7
  return v19
}
"#;
    let runs: Vec<_> = [7, 9, 11, 5, 8, 10, 100].iter().map(|&k| ("find", vec![Val::i64(k), Val::i64(1000)])).collect();
    let before = passes(src, &[]);
    let m = passes(src, &["bump", "sink", "dce"]);
    let t = text(&m, "find");
    check_runs(src, &m, &runs);
    // The old counter is only read by its increment (and the old pointer
    // by its own): the exits take the new one, less one.
    // The old counter (v7) is only read by its increment now: the exits
    // take the new one, less one, and the loop computes nothing more.
    assert_eq!(count(&text(&before, "find"), "v7"), 4, "{t}");
    assert_eq!(count(&t, "v7"), 2, "{t}");
    assert_eq!(count(&t, "iconst.i64 -1\n"), 2, "{t}");
    let body = t.split("block4:").next().unwrap();
    assert_not(body, "iconst.i64 -1\n");
    assert_eq!(count(body, "iadd"), 3, "{t}");
    opt(src, OptLevel::O3, &runs);
}

/// `(a, b).cmp(&(c, d))` matched on: the `Ordering` of each field goes to
/// a block that only switches on it. Each way in compares and branches
/// instead, and the one that already knows the first fields differ does
/// not ask whether they are equal.
#[test]
fn a_switch_on_an_ordering_becomes_compares_on_each_way_in() {
    let src = r#"
func @f(i64, i64, i32, i32) -> i64 export {
block0(v0: i64, v1: i64, v2: i32, v3: i32):
  v4 = icmp ugt v0, v1
  v5 = icmp ult v0, v1
  v6 = isub v4, v5
  v7 = icmp ne v0, v1
  brif v7, block2(v6), block1
block1:
  v8 = icmp sgt v2, v3
  v9 = icmp slt v2, v3
  v10 = isub v8, v9
  jump block2(v10)
block2(v11: i8):
  switch v11, block6 [255: block3, 0: block4, 1: block5]
block3:
  v12 = iconst.i64 10
  return v12
block4:
  v13 = iconst.i64 20
  return v13
block5:
  v14 = iconst.i64 30
  return v14
block6: cold
  trap 1
}
"#;
    let run = |a: i64, b: i64, c: i32, d: i32| ("f", vec![Val::i64(a), Val::i64(b), Val::new(forge_ir::Type::I32, c as u32 as u128), Val::new(forge_ir::Type::I32, d as u32 as u128)]);
    let runs = [run(1, 2, 0, 0), run(2, 1, 0, 0), run(-1, 2, 0, 0), run(5, 5, -1, 3), run(5, 5, 3, 3), run(5, 5, 4, -2), run(5, 5, i32::MIN, i32::MAX)];
    let m = passes(src, &["jump_thread", "dce"]);
    let t = text(&m, "f");
    check_runs(src, &m, &runs);
    assert_not(&t, "switch");
    assert_not(&t, "isub");
    assert_not(&t, "trap");
    // `ne` and `ult` for the first field, `eq` and `slt` for the second.
    assert_eq!(count(&t, "icmp"), 4, "{t}");
    assert_eq!(count(&t, "icmp eq"), 1, "{t}");
    assert_has(&t, "icmp ult v0, v1");
    assert_has(&t, "icmp slt v2, v3");
    opt(src, OptLevel::O3, &runs);
}

/// `a.cmp(b).then_with(|| c.cmp(d)).then_with(|| e.cmp(f))` matched on:
/// the first two orderings meet in a block that asks whether they are
/// Equal (then the third field decides) and otherwise switches on them.
/// Both ways in know which of Less and Greater it is from one compare.
#[test]
fn a_then_with_chain_matched_on_compares_and_branches() {
    let src = r#"
func @f(i64, i64, i32, i32, i64, i64) -> i64 export {
block0(v0: i64, v1: i64, v2: i32, v3: i32, v20: i64, v21: i64):
  v4 = icmp ugt v0, v1
  v5 = icmp ult v0, v1
  v6 = isub v4, v5
  v7 = icmp ne v0, v1
  brif v7, block2(v6), block1
block1:
  v8 = icmp sgt v2, v3
  v9 = icmp slt v2, v3
  v10 = isub v8, v9
  v22 = icmp ne v2, v3
  brif v22, block2(v10), block7
block2(v11: i8):
  brif v11, block8, block7
block8:
  switch v11, block6 [255: block3, 0: block4, 1: block5]
block7:
  v23 = icmp ult v20, v21
  v24 = icmp eq v20, v21
  brif v24, block4, block9
block9:
  brif v23, block3, block5
block3:
  v12 = iconst.i64 10
  return v12
block4:
  v13 = iconst.i64 20
  return v13
block5:
  v14 = iconst.i64 30
  return v14
block6: cold
  trap 1
}
"#;
    let run = |a: i64, b: i64, c: i32, d: i32, e: i64, g: i64| {
        let w = |x: i32| Val::new(forge_ir::Type::I32, x as u32 as u128);
        ("f", vec![Val::i64(a), Val::i64(b), w(c), w(d), Val::i64(e), Val::i64(g)])
    };
    let runs = [run(1, 2, 0, 0, 0, 0), run(2, 1, 0, 0, 0, 0), run(5, 5, -1, 3, 0, 0), run(5, 5, 4, -2, 0, 0), run(5, 5, 3, 3, 1, 2), run(5, 5, 3, 3, 2, 2), run(5, 5, 3, 3, 9, 2)];
    let m = passes(src, &["jump_thread", "dce"]);
    let t = text(&m, "f");
    check_runs(src, &m, &runs);
    assert_not(&t, "switch");
    assert_not(&t, "isub");
    // One compare more than the tests for equality that were there.
    assert_eq!(count(&t, "icmp"), 6, "{t}");
    opt(src, OptLevel::O3, &runs);
}

/// The `Ordering` is read again past the switch (`o => return o as i64`):
/// a predecessor that went straight to that target would leave it without
/// the value. The switch stays.
#[test]
fn a_switch_on_an_ordering_that_is_read_again_stays() {
    let src = r#"
func @f(i64, i64, i32, i32) -> i64 export {
block0(v0: i64, v1: i64, v2: i32, v3: i32):
  v4 = icmp ugt v0, v1
  v5 = icmp ult v0, v1
  v6 = isub v4, v5
  v7 = icmp ne v0, v1
  brif v7, block2(v6), block1
block1:
  v8 = icmp sgt v2, v3
  v9 = icmp slt v2, v3
  v10 = isub v8, v9
  jump block2(v10)
block2(v11: i8):
  switch v11, block6 [255: block3, 0: block4, 1: block5]
block3:
  v12 = sext.i64 v11
  return v12
block4:
  v13 = iconst.i64 20
  return v13
block5:
  v14 = iconst.i64 30
  return v14
block6: cold
  trap 1
}
"#;
    let run = |a: i64, b: i64, c: i32, d: i32| ("f", vec![Val::i64(a), Val::i64(b), Val::new(forge_ir::Type::I32, c as u32 as u128), Val::new(forge_ir::Type::I32, d as u32 as u128)]);
    let runs = [run(1, 2, 0, 0), run(2, 1, 0, 0), run(5, 5, -1, 3), run(5, 5, 3, 3), run(5, 5, 4, -2)];
    let m = passes(src, &["jump_thread", "dce"]);
    check_runs(src, &m, &runs);
    assert_has(&text(&m, "f"), "switch");
    opt(src, OptLevel::O3, &runs);
}

/// The address is needed in the block of the increment (it is stored on
/// every turn): both pointers are live there whatever is done.
#[test]
fn a_pointer_needed_where_it_is_incremented_is_left_alone() {
    let src = BUMPED_SCAN.replace("  v11 = icmp ne v10, v0\n", "  v16 = stack_addr ss0\n  store v9, v16\n  v11 = icmp ne v10, v0\n").replace("block0(v0: i64):", "  ss0 = slot 8 align 8\nblock0(v0: i64):");
    assert_ne!(src, BUMPED_SCAN);
    let before = text(&parse(&src), "scan");
    let m = passes(&src, &["bump"]);
    assert_eq!(text(&m, "scan"), before);
}

#[test]
fn sink_keeps_values_used_on_both_paths() {
    let src = r#"
func @f(i64, i64) -> i64 export {
block0(v0: i64, v1: i64):
  v2 = iadd v0, v1
  v3 = imul v0, v1
  brif v0, block1, block2
block1:
  v4 = iadd v2, v3
  return v4
block2:
  return v2
}
"#;
    let m = passes(src, &["sink"]);
    let t = text(&m, "f");
    let entry = t.split("block1:").next().unwrap();
    assert_has(entry, "iadd v0, v1");
    assert_not(entry, "imul");
    check_runs(src, &m, &[("f", vec![Val::i64(3), Val::i64(5)]), ("f", vec![Val::i64(0), Val::i64(5)])]);
}

#[test]
fn loads_through_a_stored_vector_are_lanes() {
    // transmute::<int32x4_t, [i32; 4]>(v)[2], a zero vector built in memory,
    // and a 16-byte copy out of a vector's slot.
    let src = r#"
func @f(v128, i64) -> i32, v128 export {
  ss0 = slot 16 align 16
  ss1 = slot 16 align 16
  ss2 = slot 16 align 16
block0(v0: v128, v1: i64):
  v2 = stack_addr ss0
  store notrap stack v0, v2
  v3 = load.i32 notrap stack v2+8
  v4 = stack_addr ss1
  v5 = iconst.i64 0
  store notrap stack v5, v4
  store notrap stack v5, v4+8
  v6 = load.v128 notrap stack v4
  v7 = vicmp.i8x16 sgt v0, v6
  v8 = stack_addr ss2
  store notrap stack v7, v8
  v9 = load.i64 notrap stack v8
  store notrap v9, v1
  v10 = load.i64 notrap stack v8+8
  store notrap v10, v1+8
  return v3, v7
}
"#;
    let m = passes(src, &["cse", "dse", "dce"]);
    let t = text(&m, "f");
    assert_has(&t, "extractlane.i32x4 v0, 2");
    assert_has(&t, "vconst 0x0, 0x0");
    assert_not(&t, "load");
    assert_not(&t, "stack_addr");
    assert_eq!(count(&t, "store"), 1, "{t}");
    assert_has(&t, "store notrap v7, v1");
    let mut out = [0u8; 16];
    let v = Val::new(forge_ir::Type::V128, 0x8001_7f02_0003_0004_0005_0006_ff07_0108);
    check_runs(src, &m, &[("f", vec![v, Val::i64(out.as_mut_ptr() as i64)])]);
}

#[test]
fn eight_byte_vector_ops_do_not_resplat() {
    // 8-byte vectors live duplicated in a v128: the low half of a lane-wise
    // result of duplicated operands needs no new splat.
    let src = r#"
func @f(f64, f64) -> f64 export {
block0(v0: f64, v1: f64):
  v2 = splat.f64x2 v0
  v3 = splat.f64x2 v1
  v4 = vsqdmulh.i32x4 v2, v3
  v5 = extractlane.f64x2 v4, 0
  v6 = splat.f64x2 v5
  v7 = viadd.i32x4 v6, v2
  v8 = extractlane.f64x2 v7, 0
  return v8
}
"#;
    let m = passes(src, &["instcombine", "dce"]);
    let t = text(&m, "f");
    assert_eq!(count(&t, "splat"), 2, "{t}");
    assert_has(&t, "viadd.i32x4 v4, v2");
    let a = f64::from_bits(0x8000_0000_4000_0001);
    let b = f64::from_bits(0x8000_0000_7fff_ffff);
    check_runs(src, &m, &[("f", vec![Val::f64(a), Val::f64(b)]), ("f", vec![Val::f64(1.5), Val::f64(-2.25)])]);
}

#[test]
fn saturating_doubling_multiply_and_swizzle_fold() {
    let src = r#"
func @f() -> v128, v128, v128 export {
block0:
  v0 = vconst 0x7fff80004000c000, 0x0001ffff80008000
  v1 = vconst 0x7fff800040004000, 0x7fff7fff80007fff
  v2 = vsqdmulh.i16x8 v0, v1
  v3 = vsqrdmulh.i16x8 v0, v1
  v4 = vconst 0x0f0e0d0c0b0a0908, 0x10ff800001020304
  v5 = vswizzle.i8x16 v0, v4
  return v2, v3, v5
}
"#;
    let m = passes(src, &["instcombine", "dce"]);
    let t = text(&m, "f");
    assert_not(&t, "mulh");
    assert_not(&t, "swizzle");
    check_runs(src, &m, &[("f", vec![])]);
}

/// With unwinding, a `noreturn` callee (a panic) can still hand control
/// back to this function's cleanup code: what it may write or keep counts.
#[test]
fn fnattr_noreturn_calls_count_when_they_may_unwind() {
    let body = r#"
decl @panic(i64) import cold noreturn
func @p(i64, i64) -> i64 local noinline {
block0(v0: i64, v1: i64):
  v3 = load.i64 v0
  brif v3, block1, block2
block1:
  call @panic(v0)
  trap 0
block2:
  return v3
}
"#;
    for unwind in [false, true] {
        let src = if unwind { format!("unwind\n{body}") } else { body.to_string() };
        let m = parse(&src);
        assert_eq!(m.decls.unwind, unwind);
        let t = crate::fnattr::solve_module(&m.bodies, &m.decls).unwrap();
        let s = t.get(m.decls.func_by_name("p").unwrap()).unwrap();
        if unwind {
            assert!(!s.no_write && !s.arg_nocapture(0), "{s:?}");
        } else {
            assert!(s.no_write && s.arg_readonly(0), "{s:?}");
        }
    }
}

#[test]
fn unwinding_panic_names_do_not_imply_readonly_or_nocapture() {
    for name in ["_ZN4demo9panicking4save17h1234567890abcdefE",
        "_ZN4core9panicking9panic_fmt17h1234567890abcdefE"] {
        let m = parse(&format!("unwind\ndecl @{name}(i64) import noreturn\n\
            func @wrapper(i64) export {{\nblock0(v0: i64):\n  call @{name}(v0)\n  trap 0\n}}\n"));
        let table = crate::fnattr::solve_module(&m.bodies, &m.decls).unwrap();
        let summary = table.get(m.decls.func_by_name("wrapper").unwrap()).unwrap();
        assert!(!summary.no_write && !summary.arg_readonly(0) && !summary.arg_nocapture(0), "{name}: {summary:?}");
    }
}

/// [`attr_passes`] with entry params `noalias` of `func` marked `noalias`.
fn noalias_passes(src: &str, func: &str, noalias: &[u32], list: &[&str]) -> Module {
    let mut m = parse(src);
    let id = m.decls.func_by_name(func).unwrap();
    m.bodies[id.index()].as_mut().unwrap().noalias_args = noalias.to_vec();
    let decls = m.decls.clone();
    let table = crate::fnattr::solve_module(&m.bodies, &decls).unwrap();
    let cx = PassCtx { decls: &decls, level: OptLevel::O2, attrs: Some(crate::fnattr::AttrView { table: &table, hidden: None }) };
    for b in m.bodies.iter_mut().flatten() {
        for p in list {
            run_pass(p, b, &cx);
            forge_ir::verify::verify_function(b, Some(&decls)).unwrap_or_else(|e| panic!("{p}: {e}\n{b}"));
            // What `FORGE_VERIFY_EACH_PASS` checks as well.
            if let Some((blk, i, v)) = crate::util::find_aliased_operand(b) {
                panic!("{p}: aliased operand {v} in {i} ({blk})\n{b}");
            }
        }
    }
    m
}

/// Two `Vec::push`es through `v0: &mut Vec` (cap, ptr, len), the buffer
/// pointer read from the vector each time, `grow` on the cold side.
const TWO_PUSHES: &str = r#"
func @grow(i64) local noinline {
block0(v0: i64):
  v1 = load.i64 v0
  v2 = iconst.i64 4
  v3 = iadd v1, v2
  store v3, v0
  return
}
func @keep(i64, i64) local noinline {
block0(v0: i64, v1: i64):
  store v0, v1
  return
}
func @f(i64, i64, i64) -> i64 export {
block0(v0: i64, v1: i64, v2: i64):
  store v1, v0+8
  KEEP
  v3 = load.i64 v0+16
  v4 = load.i64 v0
  v5 = icmp eq v3, v4
  brif v5, block1, block2
block1:
  call @grow(v0)
  jump block2
block2:
  v6 = load.i64 v0+16
  v7 = load.i64 v0+8
  v8 = iadd v7, v6
  store.i8 v2, v8
  v9 = load.i64 v0+16
  v10 = iconst.i64 1
  v11 = iadd v9, v10
  store v11, v0+16
  v12 = load.i64 v0+16
  v13 = load.i64 v0
  v14 = icmp eq v12, v13
  brif v14, block3, block4
block3:
  call @grow(v0)
  jump block4
block4:
  v15 = load.i64 v0+16
  v16 = load.i64 v0+8
  v17 = iadd v16, v15
  store.i8 v2, v17
  v18 = load.i64 v0+16
  v19 = iadd v18, v10
  store v19, v0+16
  v20 = load.i64 v0+16
  return v20
}
"#;

#[test]
fn vec_len_stays_in_a_value_across_pushes_through_a_noalias_vec() {
    let src = TWO_PUSHES.replace("  KEEP\n", "");
    let m = noalias_passes(&src, "f", &[0], &["cse", "dce"]);
    let t = text(&m, "f");
    // The byte stores go through a pointer read from memory, which is not
    // based on the `noalias` v0: `len` is not reloaded after them, and the
    // one stored is the one the next push uses. Only the cold blocks
    // reload it (for a block param of the merge).
    for gone in ["v6 = load", "v9 = load", "v12 = load", "v15 = load", "v18 = load", "v20 = load"] {
        assert_not(&t, gone);
    }
    let cold = |n: &str| t.split(&format!("{n}:")).nth(1).unwrap().split("block").next().unwrap().to_string();
    assert_has(&cold("block1"), "load.i64 v0+16");
    assert_has(&cold("block3"), "load.i64 v0+16");
    let p = 0x3_0000_0100i64;
    let runs = [("f", vec![Val::i64(p), Val::i64(p + 0x40), Val::i64(0x61)])];
    check_runs(&src, &m, &runs);

    // Without `noalias`, the byte stores may write the vector itself; the
    // load at the merge still becomes a block param.
    let m = noalias_passes(&src, "f", &[], &["cse", "dce"]);
    let t = text(&m, "f");
    assert_not(&t, "v6 = load");
    assert_has(&t, "v9 = load");
    assert_has(&t, "v18 = load");
    check_runs(&src, &m, &runs);

    // A function that keeps a copy of v0 may reach the vector through
    // any pointer it reads back.
    let src = TWO_PUSHES.replace("KEEP", "call @keep(v0, v1)");
    let m = noalias_passes(&src, "f", &[0], &["cse", "dce"]);
    let t = text(&m, "f");
    assert_has(&t, "v9 = load");
    assert_has(&t, "v18 = load");
}

#[test]
fn calls_not_given_a_noalias_param_leave_its_memory() {
    let src = r#"
func @other(i64) local noinline {
block0(v0: i64):
  v1 = iconst.i64 7
  store v1, v0
  return
}
func @f(i64, i64) -> i64 export {
block0(v0: i64, v1: i64):
  v2 = load.i64 v0
  call @other(v1)
  v3 = load.i64 v0
  v4 = iconst.i64 9
  store v4, v0+8
  brif v2, block1, block2
block1:
  call @other(v1)
  jump block2
block2:
  v5 = load.i64 v0
  v6 = load.i64 v0+8
  call @other(v0)
  v7 = load.i64 v0
  v8 = iadd v2, v3
  v9 = iadd v5, v6
  v10 = iadd v8, v9
  v11 = iadd v10, v7
  return v11
}
"#;
    let m = noalias_passes(src, "f", &[0], &["cse", "dce"]);
    let t = text(&m, "f");
    // `other(v1)` has no pointer based on v0, in block0 or on the way to
    // block2; `other(v0)` does.
    assert_eq!(count(&t, "load"), 2, "{t}");
    assert_has(&t, "v2 = load");
    assert_has(&t, "v7 = load");
    assert_not(&t, "block2(");
    let p = 0x3_0000_0100i64;
    let runs = [("f", vec![Val::i64(p), Val::i64(p + 0x40)])];
    check_runs(src, &m, &runs);
    // Not `noalias`: every call may write it.
    let m = noalias_passes(src, "f", &[], &["cse", "dce"]);
    assert_eq!(count(&text(&m, "f"), "load"), 5, "{}", text(&m, "f"));
    check_runs(src, &m, &runs);
}

#[test]
fn a_block_param_fed_the_location_on_every_edge_is_its_value() {
    // `len` kept in a variable around the cold call and around a loop: the
    // param is what the memory holds, so the loads of it go.
    let src = r#"
func @grow(i64) local noinline {
block0(v0: i64):
  v1 = load.i64 v0
  v2 = iconst.i64 4
  v3 = iadd v1, v2
  store v3, v0
  return
}
func @f(i64, i64) -> i64 export {
block0(v0: i64, v1: i64):
  v2 = load.i64 v0+16
  brif v1, block1, block2(v2)
block1:
  call @grow(v0)
  v3 = load.i64 v0+16
  jump block2(v3)
block2(v4: i64):
  v5 = load.i64 v0+16
  v6 = iadd v4, v5
  jump block3(v5, v1)
block3(v7: i64, v8: i64):
  v9 = load.i64 v0+16
  v10 = iconst.i64 1
  v11 = iadd v9, v10
  store v11, v0+16
  v12 = isub v8, v10
  brif v12, block3(v11, v12), block4
block4:
  v13 = load.i64 v0+16
  v14 = iadd v13, v6
  return v14
}
"#;
    let m = attr_passes(src, &["cse", "dce"]);
    let t = text(&m, "f");
    assert_not(&t, "v5 = load");
    assert_not(&t, "v9 = load");
    assert_not(&t, "v13 = load");
    let p = 0x3_0000_0100i64;
    let runs = [("f", vec![Val::i64(p), Val::i64(3)]), ("f", vec![Val::i64(p), Val::i64(1)])];
    check_runs(src, &m, &runs);
}

#[test]
fn small_copy_into_a_new_allocation_inlines_up_to_eight_bytes() {
    // `String::from(s)`: the buffer is what the allocator just returned
    // (or the dangling pointer of an empty string, through a block param).
    let src = r#"
decl @alloc(i64) -> i64 import
func @f(i64, i64) -> i64 export {
block0(v0: i64, v1: i64):
  brif v1, block1, block2(v1)
block1:
  v2 = call @alloc(v1)
  jump block2(v2)
block2(v3: i64):
  memcpy v3, v0, v1
  return v3
}
func @g(i64, i64, i64) export {
block0(v0: i64, v1: i64, v2: i64):
  memcpy v0, v1, v2
  return
}
"#;
    let m = passes(src, &["small_copy"]);
    let (f, g) = (text(&m, "f"), text(&m, "g"));
    // The fresh buffer uses four-byte end copies up to eight bytes.
    assert_not(&f, "load.i64");
    assert_has(&g, "load.i64");
    assert_has(&f, "load.i32");
    assert_has(&f, "load.i8");
    assert_has(&g, "load.i8");
    assert_eq!(count(&f, "memcpy"), 1, "{f}");
}

#[test]
fn guarded_loop_carries_an_initialized_stack_counter() {
    let src = r#"
func @f(i64) -> i64 export {
  ss0 = slot 8 align 8
block0(v0: i64):
  v1 = stack_addr ss0
  v2 = iconst.i64 0
  store v2, v1
  jump block1(v0)
block1(v3: i64):
  brif v3, block2, block4
block2:
  v4 = load.i64 v1
  v5 = iconst.i64 1
  v6 = iadd v4, v5
  v7 = isub v3, v5
  jump block3
block3:
  store v6, v1
  jump block1(v7)
block4:
  v8 = load.i64 v1
  return v8
}
"#;
    let runs = [("f", vec![Val::i64(0)]), ("f", vec![Val::i64(9)])];
    let m = passes(src, &["cse", "dce"]);
    assert_not(&text(&m, "f"), "v4 = load");
    check_runs(src, &m, &runs);
    // A body write still supersedes the value carried by the header.
    let overwritten = src.replace("block2:\n", "block2:\n  store v3, v1\n");
    let m = passes(&overwritten, &["cse", "dce"]);
    check_runs(&overwritten, &m, &runs);
}

#[test]
fn block_params_a_constant_apart_are_one_param() {
    // The gap of a cyclic partition trails the scan pointer by one element:
    // it is the scan pointer minus 8, and the load is not repeated after the
    // store through it.
    let src = r#"
func @f(i64, i64) -> i64 export {
block0(v0: i64, v1: i64):
  v2 = iconst.i64 8
  v3 = iadd v0, v2
  v4 = iconst.i64 16
  v5 = iadd v0, v4
  v20 = nonnull.i64 v3
  jump block1(v20, v5)
block1(v6: i64, v7: i64):
  v8 = load.i64 v7
  v9 = load.i64 v0
  store v9, v6
  v10 = load.i64 v7
  store v10, v0
  v11 = iadd v7, v2
  v12 = icmp ult v11, v1
  brif v12, block1(v7, v11), block2
block2:
  v13 = iadd v8, v6
  return v13
}
func @g(i64, i64) -> i64 export {
block0(v0: i64, v1: i64):
  v2 = iconst.i64 8
  v3 = iadd v0, v2
  jump block1(v0, v3)
block1(v6: i64, v7: i64):
  v8 = load.i64 v7
  v11 = iadd v7, v2
  v12 = icmp ult v11, v1
  brif v12, block1(v8, v11), block2
block2:
  v13 = iadd v8, v6
  return v13
}
"#;
    let m = passes(src, &["coiv", "instcombine", "cse", "dce"]);
    let (f, g) = (text(&m, "f"), text(&m, "g"));
    // (The second param is the word at `v0`, which `cse` carries around
    // the loop: read once on entry, then the value the loop stores there.)
    assert_has(&f, "block1(v8: i64, v17: i64)");
    assert_eq!(count(&f, "load.i64"), 2, "{f}");
    // Unrelated params stay.
    assert_has(&g, "block1(v4: i64, v5: i64)");
}

#[test]
fn slot_holding_a_copy_of_constant_data_is_the_data() {
    // const WORD: [bool; 8]; fn is_word(b: u8) -> bool { WORD[(b & 7) as usize] }
    let src = r#"
data @table local rodata align 1 = "\00\01\01\00\01\00\00\01"
data @other local rodata align 1 = "\01\01\01\01\01\01\01\01"
func @is_word(i8) -> i8 export {
  ss0 = slot 8 align 1
block0(v0: i8):
  v1 = symbol_addr @table
  v2 = stack_addr ss0
  v3 = iconst.i64 8
  memcpy v2, v1, v3
  v4 = uext.i64 v0
  v5 = iconst.i64 7
  v6 = band v4, v5
  v7 = stack_addr ss0
  v8 = iadd v7, v6
  v9 = load.i8 notrap v8
  return v9
}
func @two_tables(i8, i8) -> i8 export {
  ss0 = slot 8 align 1
block0(v0: i8, v10: i8):
  v2 = stack_addr ss0
  v3 = iconst.i64 8
  brif v10, block1, block2
block1:
  v1 = symbol_addr @table
  memcpy v2, v1, v3
  jump block3
block2:
  v11 = symbol_addr @other
  memcpy v2, v11, v3
  jump block3
block3:
  v4 = uext.i64 v0
  v5 = iconst.i64 7
  v6 = band v4, v5
  v8 = iadd v2, v6
  v9 = load.i8 notrap v8
  return v9
}
func @written(i8) -> i8 export {
  ss0 = slot 8 align 1
block0(v0: i8):
  v1 = symbol_addr @table
  v2 = stack_addr ss0
  v3 = iconst.i64 8
  memcpy v2, v1, v3
  v4 = uext.i64 v0
  v5 = iconst.i64 7
  v6 = band v4, v5
  v8 = iadd v2, v6
  store notrap v0, v8
  v9 = load.i8 notrap v2+1
  return v9
}
"#;
    let runs: Vec<(&str, Vec<Val>)> = vec![
        ("is_word", vec![Val::i8(1)]),
        ("is_word", vec![Val::i8(3)]),
        ("is_word", vec![Val::i8(7)]),
        ("two_tables", vec![Val::i8(3), Val::i8(0)]),
        ("two_tables", vec![Val::i8(3), Val::i8(1)]),
        ("written", vec![Val::i8(1)]),
        ("written", vec![Val::i8(9)]),
    ];
    let m = passes(src, &["sroa", "dce"]);
    check_runs(src, &m, &runs);
    let t = text(&m, "is_word");
    assert_not(&t, "memcpy");
    assert_not(&t, "stack_addr");
    assert_has(&t, "symbol_addr @table");
    // Two different sources, or a store into the copy: the slot stays.
    assert_has(&text(&m, "two_tables"), "stack_addr");
    assert_has(&text(&m, "written"), "stack_addr");
    opt(src, OptLevel::O3, &runs);
}

#[test]
fn identical_noreturn_blocks_are_one_block() {
    let src = r#"
decl @fail(i64, i64) import cold noreturn
decl @other(i64, i64) import cold noreturn
func @f(i64, i64, i64) -> i64 export {
block0(v0: i64, v1: i64, v2: i64):
  v3 = iconst.i64 1
  v4 = icmp ult v0, v1
  brif v4, block1, block4
block1:
  v5 = icmp ult v2, v1
  brif v5, block2, block5
block2:
  v6 = icmp ult v0, v2
  brif v6, block3, block6
block3:
  v7 = iadd v0, v2
  brif v7, block7, block8
block4: cold
  call @fail(v3, v1)
  trap 1
block5: cold
  v8 = iconst.i64 1
  call @fail(v8, v1)
  trap 1
block6: cold
  v9 = iconst.i64 2
  call @fail(v9, v1)
  trap 1
block7: cold
  call @fail(v3, v7)
  trap 1
block8: cold
  call @other(v3, v1)
  trap 1
}
"#;
    let m = passes(src, &["merge_ends"]);
    let t = text(&m, "f");
    // block5 is block4 (the same constant, defined elsewhere: the block
    // that stays gets its own); a different
    // constant, value or callee keeps its block.
    assert_eq!(count(&t, "call @fail"), 3, "{t}");
    assert_eq!(count(&t, "call @other"), 1, "{t}");
    assert_not(&t, "v8 = iconst");
    assert_eq!(count(&t, "iconst.i64 1"), 2, "{t}");
}

#[test]
fn identical_noreturn_blocks_with_one_landing_pad_are_one_block() {
    let src = r#"
unwind
decl @fail(i64, i64) import cold
decl @_Unwind_Resume(i64) import cold
decl @sink(i64) import nounwind
func @f(i64, i64, i64) -> i64 export {
block0(v0: i64, v1: i64, v2: i64):
  v4 = icmp ult v0, v1
  brif v4, block1, block4
block1:
  v5 = icmp ult v2, v1
  brif v5, block2, block5
block2:
  v6 = icmp ult v0, v2
  brif v6, block3, block6
block3:
  v7 = iadd v0, v2
  return v7
block4: cold
  v10 = iconst.i64 1
  call @fail(v10, v1)
  invoke block7, unwind block10
block5: cold
  v11 = iconst.i64 1
  call @fail(v11, v1)
  invoke block8, unwind block10
block6: cold
  v12 = iconst.i64 1
  call @fail(v12, v1)
  invoke block9, unwind block11
block7:
  trap 1
block8:
  trap 1
block9:
  trap 1
block10: cold
  v20 = landingpad
  call @sink(v0)
  call @_Unwind_Resume(v20)
  trap 1
block11: cold
  v21 = landingpad
  call @sink(v1)
  call @_Unwind_Resume(v21)
  trap 1
}
func @g(i64, i64, i64) -> i64 export {
block0(v0: i64, v1: i64, v2: i64):
  v4 = icmp ult v0, v1
  brif v4, block1, block4
block1:
  v5 = icmp ult v2, v1
  brif v5, block2, block5
block2:
  v6 = icmp ult v0, v2
  brif v6, block3, block6
block3:
  v7 = iadd v0, v2
  return v7
block4: cold
  v10 = iconst.i64 1
  call @fail(v10, v1)
  invoke block7, unwind block10
block5: cold
  v11 = iconst.i64 1
  call @fail(v11, v1)
  invoke block8, unwind block11
block6: cold
  v12 = iconst.i64 1
  call @fail(v12, v1)
  invoke block9, unwind block12
block7:
  trap 1
block8:
  trap 1
block9:
  trap 1
block10: cold
  v20 = landingpad
  jump block13(v20, v0)
block11: cold
  v21 = landingpad
  jump block13(v21, v0)
block12: cold
  v22 = landingpad
  jump block13(v22, v1)
block13(v30: i64, v31: i64): cold
  call @sink(v31)
  call @_Unwind_Resume(v30)
  trap 1
}
"#;
    let m = passes(src, &["merge_ends"]);
    let t = text(&m, "f");
    // block5 is block4, and the block that trapped after it is gone; the
    // call that unwinds into another pad keeps its block.
    assert_eq!(count(&t, "call @fail"), 2, "{t}");
    assert_eq!(count(&t, "invoke block"), 2, "{t}");
    assert_eq!(count(&t, "landingpad"), 2, "{t}");
    assert_eq!(count(&t, "trap 1"), 4, "{t}");
    // Two pads that pass the same value to one cleanup are the same way
    // out: block5 and its pad are gone; the third passes another value.
    let t = text(&m, "g");
    assert_eq!(count(&t, "call @fail"), 2, "{t}");
    assert_eq!(count(&t, "landingpad"), 2, "{t}");
    assert_eq!(count(&t, "trap 1"), 3, "{t}");
}

#[test]
fn a_callee_is_inlined_twice_per_caller_unless_small() {
    // `fill` stores 60 words (cost 60), `tiny` two: four calls of each.
    let mut src = String::from("func @fill(i64, i64) local {\nblock0(v0: i64, v1: i64):\n");
    for k in 0..60 {
        src.push_str(&format!("  store v1, v0+{}\n", 8 * k));
    }
    src.push_str("  return\n}\n");
    src.push_str(
        r#"func @tiny(i64, i64) local {
block0(v0: i64, v1: i64):
  store v1, v0
  store v1, v0+8
  return
}
func @caller(i64, i64, i64, i64, i64) export {
block0(v0: i64, v1: i64, v2: i64, v3: i64, v4: i64):
  call @fill(v0, v4)
  call @fill(v1, v4)
  call @fill(v2, v4)
  call @fill(v3, v4)
  call @tiny(v0, v4)
  call @tiny(v1, v4)
  call @tiny(v2, v4)
  call @tiny(v3, v4)
  return
}
"#,
    );
    let m = opt(&src, OptLevel::O3, &[]);
    let t = text(&m, "caller");
    assert_eq!(count(&t, "call @fill"), 2, "{t}");
    assert_not(&t, "call @tiny");
}

#[test]
fn large_drop_glue_stays_a_call_outside_loops() {
    // `glue` stores 60 words (cost 60), `small_glue` two; `plain` is `glue`
    // without the attribute. Each is called at two places of `caller`,
    // and `glue` once more in its loop. Only the large glue outside the
    // loop stays a call; with one call site (`owner`) it moves.
    let body = (0..60).map(|k| format!("  store v1, v0+{}\n", 8 * k)).collect::<String>();
    let src = format!(
        r#"
func @glue(i64, i64) local dropglue {{
block0(v0: i64, v1: i64):
{body}  return
}}
func @plain(i64, i64) local {{
block0(v0: i64, v1: i64):
{body}  return
}}
func @small_glue(i64, i64) local dropglue {{
block0(v0: i64, v1: i64):
  store v1, v0
  store v1, v0+8
  return
}}
func @only(i64, i64) local dropglue {{
block0(v0: i64, v1: i64):
{body}  return
}}
func @caller(i64, i64, i64) export {{
block0(v0: i64, v1: i64, v2: i64):
  call @glue(v0, v2)
  call @plain(v0, v2)
  call @small_glue(v0, v2)
  brif v2, block1, block2
block1:
  call @glue(v1, v2)
  call @plain(v1, v2)
  call @small_glue(v1, v2)
  jump block2
block2:
  v3 = iconst.i64 0
  jump block3(v3)
block3(v4: i64):
  call @glue(v0, v4)
  v5 = iconst.i64 1
  v6 = iadd v4, v5
  v7 = icmp ult v6, v2
  brif v7, block3(v6), block4
block4:
  return
}}
func @owner(i64, i64) export {{
block0(v0: i64, v1: i64):
  call @only(v0, v1)
  return
}}
"#
    );
    let m = opt(&src, OptLevel::O3, &[]);
    let t = text(&m, "caller");
    assert_eq!(count(&t, "call @glue"), 2, "{t}");
    assert_not(&t, "call @plain");
    assert_not(&t, "call @small_glue");
    assert_not(&text(&m, "owner"), "call @only");
    // The attribute is part of the text (a library's module is read back
    // by the whole program).
    let printed = format!("{}", parse(&src));
    assert_has(&printed, "func @glue(i64, i64) local dropglue {");
    assert!(parse(&printed).decls.func(parse(&printed).decls.func_by_name("glue").unwrap()).drop_glue);
}

#[test]
fn a_large_caller_takes_small_callees_only_outside_its_loops() {
    // `helper` costs 220, `small` 8. `big` has 160 instructions of its own
    // before it calls them: only `small` is taken. `helper` is taken by a
    // small caller, in a loop of a large one, by a recursive one, by a
    // large one that the recursive one calls (`leaf`), and by a large one
    // that has a single call site (it moves into `outer`). The last two
    // call `helper2`, a body of the same size: each has at most
    // `O3_FEW_SITES`.
    let stores = |n: usize, base: usize| (0..n).map(|k| format!("  store v1, v0+{}\n", 8 * (base + k))).collect::<String>();
    let src = format!(
        r#"
func @helper(i64, i64) -> i64 local {{
block0(v0: i64, v1: i64):
{h}  return v1
}}
func @helper2(i64, i64) -> i64 local {{
block0(v0: i64, v1: i64):
{h2}  return v1
}}
func @small(i64, i64) -> i64 local {{
block0(v0: i64, v1: i64):
{s}  return v1
}}
func @little(i64, i64) -> i64 export {{
block0(v0: i64, v1: i64):
  v2 = call @helper(v0, v1)
  return v2
}}
func @big(i64, i64) -> i64 export {{
block0(v0: i64, v1: i64):
{b}  v2 = call @helper(v0, v1)
  v3 = call @small(v0, v2)
  return v3
}}
func @looped(i64, i64) -> i64 export {{
block0(v0: i64, v1: i64):
{b}  jump block1(v1)
block1(v2: i64):
  v3 = call @helper(v0, v2)
  v4 = iconst.i64 1
  v5 = isub v2, v4
  brif v5, block1(v5), block2
block2:
  return v3
}}
func @rec(i64, i64) -> i64 export {{
block0(v0: i64, v1: i64):
{b}  brif v1, block1, block2
block1:
  v2 = call @helper(v0, v1)
  v3 = iconst.i64 1
  v4 = isub v1, v3
  v5 = call @rec(v0, v4)
  v6 = call @leaf(v0, v5)
  return v6
block2:
  return v1
}}
func @leaf(i64, i64) -> i64 export {{
block0(v0: i64, v1: i64):
{b}  v2 = call @helper2(v0, v1)
  return v2
}}
func @once(i64, i64) -> i64 local {{
block0(v0: i64, v1: i64):
{b}  v2 = call @helper2(v0, v1)
  return v2
}}
func @outer(i64, i64) -> i64 export {{
block0(v0: i64, v1: i64):
  v2 = call @once(v0, v1)
  return v2
}}
func @outer_loop(i64, i64) -> i64 export {{
block0(v0: i64, v1: i64):
  v2 = iconst.i64 1
  jump block1(v1)
block1(v3: i64):
  v4 = call @outer(v0, v3)
  v5 = isub v3, v2
  brif v5, block1(v5), block2
block2:
  return v4
}}
"#,
        h = stores(180, 200),
        h2 = stores(180, 500),
        s = stores(8, 300),
        b = stores(160, 0)
    );
    let m = opt(&src, OptLevel::O3, &[]);
    assert_not(&text(&m, "little"), "call");
    let t = text(&m, "big");
    assert_has(&t, "call @helper");
    assert_not(&t, "call @small");
    assert_not(&text(&m, "looped"), "call @helper");
    let t = text(&m, "rec");
    assert_not(&t, "call @helper");
    assert_has(&t, "call @rec");
    assert_not(&text(&m, "leaf"), "call @helper");
    assert_not(&text(&m, "outer"), "call");
}

#[test]
fn a_large_caller_still_takes_the_ends_of_an_allocation() {
    // `mk` allocates and `fr` frees (both cost about 60). A large caller
    // takes `mk`; it takes `fr` when it allocates itself (`both`: the two
    // ends meet), not otherwise (`frees`).
    let stores = |n: usize, base: usize| (0..n).map(|k| format!("  store v1, v0+{}\n", 8 * (base + k))).collect::<String>();
    let src = format!(
        r#"
decl @__rust_alloc(i64, i64) -> i64 import
decl @__rust_dealloc(i64, i64, i64) import
func @mk(i64, i64) -> i64 local {{
block0(v0: i64, v1: i64):
{h}  v3 = iconst.i64 24
  v4 = iconst.i64 8
  v5 = call @__rust_alloc(v3, v4)
  store v1, v5
  return v5
}}
func @fr(i64, i64) local {{
block0(v0: i64, v1: i64):
{h}  v3 = iconst.i64 24
  v4 = iconst.i64 8
  call @__rust_dealloc(v1, v3, v4)
  return
}}
func @builds(i64, i64) -> i64 export {{
block0(v0: i64, v1: i64):
{b}  v2 = call @mk(v0, v1)
  return v2
}}
func @frees(i64, i64) export {{
block0(v0: i64, v1: i64):
{b}  call @fr(v0, v1)
  return
}}
func @both(i64, i64) export {{
block0(v0: i64, v1: i64):
{b}  v2 = call @mk(v0, v1)
  call @fr(v0, v2)
  return
}}
func @mk_big(i64, i64) -> i64 local inlinehint {{
block0(v0: i64, v1: i64):
{hb}  v3 = iconst.i64 24
  v4 = iconst.i64 8
  v5 = call @__rust_alloc(v3, v4)
  store v1, v5
  return v5
}}
func @builds_big(i64, i64) -> i64 export {{
block0(v0: i64, v1: i64):
{b}  v2 = call @mk_big(v0, v1)
  return v2
}}
func @builds_little(i64, i64) -> i64 export {{
block0(v0: i64, v1: i64):
  v2 = call @mk_big(v0, v1)
  return v2
}}
"#,
        h = stores(55, 200),
        hb = stores(150, 200),
        b = stores(160, 0)
    );
    let m = opt(&src, OptLevel::O3, &[]);
    assert_not(&text(&m, "builds"), "call @mk");
    assert_has(&text(&m, "frees"), "call @fr");
    let t = text(&m, "both");
    assert_not(&t, "call @mk");
    assert_not(&t, "call @fr");
    // An allocating callee that only its hint lets in (cost 155) is a
    // whole operation: a small caller takes it, a large one calls it.
    assert_has(&text(&m, "builds_big"), "call @mk_big");
    assert_not(&text(&m, "builds_little"), "call @mk_big");
}

#[test]
fn blocks_ending_the_same_way_share_their_tail() {
    // Two arms that differ only in a constant: the common suffix moves to
    // one block, the constant becomes its parameter.
    let src = r#"
func @f(i64) -> i64 export {
  ss0 = slot 32 align 8
block0(v1: i64):
  v0 = stack_addr ss0
  v2 = iconst.i64 3
  v12 = icmp ult v1, v2
  brif v12, block1, block2
block1:
  v3 = iconst.i64 7
  v4 = iadd v1, v3
  store v4, v0+8
  v5 = imul v4, v4
  store v5, v0+16
  store v4, v0+24
  jump block3(v5)
block2:
  v6 = iconst.i64 9
  v7 = iadd v1, v6
  store v7, v0+8
  v8 = imul v7, v7
  store v8, v0+16
  store v7, v0+24
  jump block3(v8)
block3(v9: i64):
  v10 = load.i64 v0+8
  v11 = iadd v9, v10
  return v11
}
"#;
    let m = passes(src, &["merge_tails"]);
    let t = text(&m, "f");
    assert_eq!(count(&t, "imul"), 1, "{t}");
    assert_eq!(count(&t, "store"), 3, "{t}");
    assert_has(&t, "iconst.i64 7");
    assert_has(&t, "iconst.i64 9");
    check_runs(src, &m, &[("f", vec![Val::i64(1)]), ("f", vec![Val::i64(5)])]);
}

#[test]
fn failure_paths_that_differ_in_an_operand_share_their_tail() {
    // The same calls before a trap, one operand apart: one copy, with
    // that operand as a parameter.
    let src = r#"
decl @log(i64) import
decl @fail(i64) import cold noreturn
func @g(i64, i64) export {
block0(v0: i64, v1: i64):
  v2 = icmp ult v0, v1
  brif v2, block1, block2
block1: cold
  call @log(v0)
  call @log(v1)
  call @fail(v0)
  trap 1
block2: cold
  call @log(v1)
  call @log(v1)
  call @fail(v1)
  trap 1
}
"#;
    let m = passes(src, &["merge_tails"]);
    let t = text(&m, "g");
    assert_eq!(count(&t, "call @fail"), 1, "{t}");
    assert_eq!(count(&t, "call @log"), 2, "{t}");
}

#[test]
fn a_lone_call_is_a_tail_but_a_lone_add_is_not() {
    // Three paths end with the same call and the same jump: one call
    // stays. Two others end with the same add: both stay (the extra jump
    // would cost as much as the copy).
    let src = r#"
decl @log(i64) import
func @h(i64, i64) -> i64 export {
block0(v0: i64, v1: i64):
  v2 = icmp ult v0, v1
  brif v2, block1, block5
block1:
  v3 = icmp eq v0, v1
  brif v3, block2, block3
block2:
  call @log(v0)
  jump block4
block3:
  call @log(v0)
  jump block4
block4:
  return v0
block5:
  v4 = icmp eq v1, v1
  brif v4, block6, block7
block6:
  v5 = iadd v0, v1
  jump block8(v5)
block7:
  v6 = iadd v0, v1
  jump block8(v6)
block8(v7: i64):
  return v7
}
"#;
    let m = passes(src, &["merge_tails"]);
    let t = text(&m, "h");
    assert_eq!(count(&t, "call @log"), 1, "{t}");
    assert_eq!(count(&t, "iadd"), 2, "{t}");
}

/// A function of `2 * n` instructions that nothing folds.
fn chain(name: &str, n: usize) -> String {
    let mut s = format!("func @{name}(i64) -> i64 hidden {{\nblock0(v0: i64):\n  v1 = iadd v0, v0\n");
    for k in 1..=n {
        s += &format!("  v{} = imul v{}, v{}\n  v{} = iadd v{}, v0\n", 2 * k, 2 * k - 1, 2 * k - 1, 2 * k + 1, 2 * k);
    }
    s + &format!("  return v{}\n}}\n", 2 * n + 1)
}

/// A library without native code stops between the two phases: the module
/// it wrote, read back and optimized, is the module the library would have
/// compiled itself.
#[test]
fn a_module_stopped_between_the_phases_goes_on_to_the_same_code() {
    let src = format!(
        "decl @ext(i64) -> i64 import\n{}{}func @api(i64) -> i64 export {{\nblock0(v0: i64):\n  v1 = call @single(v0)\n  v2 = call @twice(v1)\n  v3 = call @twice(v2)\n  v4 = call @ext(v3)\n  return v4\n}}\n",
        chain("single", 30),
        chain("twice", 16)
    );
    for level in [OptLevel::O1, OptLevel::O2, OptLevel::O3] {
        let mut whole = parse(&src);
        crate::optimize_module(&mut whole, level);
        let mut early = parse(&src);
        let mut text = String::new();
        crate::optimize_module_early(&mut early, level, &mut |m: &Module| text = forge_ir::print::module_to_string(m));
        assert!(!text.is_empty(), "the hook saw the module");
        let mut back = parse(&text);
        assert!(back.bodies.iter().flatten().all(|b| b.pre_opt), "{text}");
        crate::optimize_module(&mut back, level);
        // (The mark stays on a body that was read with it.)
        for b in back.bodies.iter_mut().flatten() {
            b.pre_opt = false;
        }
        assert_eq!(forge_ir::print::module_to_string(&back), forge_ir::print::module_to_string(&whole), "{level:?}");
    }
}

/// The whole-program mode: a library writes its module between the two
/// phases; in the executable, such a body takes the callee that became
/// local with one call site, and no other (each crate judged its calls).
#[test]
fn a_pre_optimized_body_only_takes_its_new_single_callee() {
    let between = |src: &str| {
        let mut m = parse(src);
        let mut text = String::new();
        crate::optimize_module_hooked(&mut m, OptLevel::O2, Some(&mut |m: &Module| text = forge_ir::print::module_to_string(m)));
        assert!(m.bodies.iter().flatten().all(|b| !b.pre_opt));
        let back = parse(&text);
        assert!(back.bodies.iter().flatten().all(|b| b.pre_opt), "{text}");
        assert_eq!(forge_ir::print::module_to_string(&back), text);
        back
    };
    let lib1 = format!(
        "decl @shared(i64) -> i64 import\n{}func @api(i64) -> i64 hidden {{\nblock0(v0: i64):\n  v1 = call @single(v0)\n  v2 = call @shared(v1)\n  v3 = call @shared(v2)\n  return v3\n}}\n",
        chain("single", 30)
    );
    let lib2 = chain("shared", 16);
    let exe = "decl @api(i64) -> i64 import\nfunc @main(i64) -> i64 export {\nblock0(v0: i64):\n  v1 = call @api(v0)\n  return v1\n}\n";
    let link = |parts: Vec<Module>| {
        let mut m = forge_ir::merge_modules(parts);
        for d in m.decls.funcs.iter_mut().filter(|d| d.name != "main") {
            d.linkage = forge_ir::Linkage::Local;
        }
        m.decls.whole_program = true;
        m
    };
    let orig = link(vec![parse(exe), parse(&lib1), parse(&lib2)]);
    let run = |m: &Module| run_outcome(m, m.decls.func_by_name("main").unwrap(), &[Val::i64(3)], 1_000_000);
    // Every body from scratch: `shared` is small enough for both calls.
    let mut raw = orig.clone();
    optimize_module(&mut raw, OptLevel::O2);
    check_refines(&run(&orig), &run(&raw)).unwrap();
    assert_not(&text(&raw, "main"), "call");
    // The libraries' own work is kept.
    let mut m = link(vec![parse(exe), between(&lib1), between(&lib2)]);
    optimize_module(&mut m, OptLevel::O2);
    verify_module(&m).unwrap_or_else(|e| panic!("{e}\n{m}"));
    check_refines(&run(&orig), &run(&m)).unwrap();
    let t = text(&m, "main");
    assert_eq!(count(&t, "call @shared"), 2, "{t}");
    assert_not(&t, "call @single");
    assert_eq!(text(&m, "api"), "<removed>");
    assert_eq!(text(&m, "single"), "<removed>");
}

#[test]
fn repeated_cold_blocks_share_code_and_keep_the_callers_stack() {
    let mut src = String::from("decl @panic_bounds(i64, i64) import cold\n");
    for n in 0..3 {
        src += &format!(r#"
func @cold{n}(i64, i64) -> i64 export {{
  ss0 = slot 16 align 8
block0(v0: i64, v1: i64):
  brif v0, block1, block2
block1:
  return v1
block2: cold
  v2 = stack_addr ss0
  v3 = iconst.i64 1
  store v0, v2
  store v3, v2+8
  v4 = load.i64 v2
  v5 = load.i64 v2+8
  v6 = iadd v4, v5
  v7 = iconst.i64 99
  v8 = imul v6, v7
  call @panic_bounds(v8, v1)
  trap 1
}}
"#);
    }
    let unwind = format!("unwind\ndecl @sink_mem(i64, i64) import nounwind\ndecl @_Unwind_Resume(i64) import cold\n{}", src)
        .replace("@panic_bounds", "@__forge_test_throw")
        .replace("  trap 1\n}", "  invoke block3, unwind block4\nblock3:\n  trap 1\nblock4: cold\n  v9 = landingpad\n  v10 = iconst.i64 16\n  call @sink_mem(v2, v10)\n  call @_Unwind_Resume(v9)\n  trap 1\n}");
    for (is_unwind, src) in [(false, &src), (true, &unwind)] {
        let mut m = parse(src);
        assert!(crate::cold_outline::run(&mut m));
        verify_module(&m).unwrap_or_else(|e| panic!("{e}\n{m}"));
        for n in 0..3 {
            let name = format!("cold{n}");
            let t = text(&m, &name);
            if is_unwind {
                assert_has(&t, "stack_addr");
            } else {
                assert_not(&t, "stack_addr");
            }
            assert_has(&t, "call @__forge_cold_");
            assert_not(&t, "call @panic_bounds");
            check_runs(src, &m, &[(&name, vec![Val::i64(0), Val::i64(17)]), (&name, vec![Val::i64(1), Val::i64(17)])]);
        }
        assert_eq!(m.defined_funcs().count(), 4);
        assert!(!crate::cold_outline::run(&mut m));
    }
}

/// In a whole program, a library's body calls a plain function of another
/// crate: its own crate only had the declaration. A callee no larger than
/// a few instructions moves in; of a check in front of a panic, the check
/// does, and the cold side calls the function, which does not come back.
/// A larger callee stays a call (it is one in every copy of the caller).
#[test]
fn a_pre_optimized_body_takes_what_its_crate_could_not_see() {
    use forge_interp::Val;
    let between = |src: &str| {
        let mut m = parse(src);
        let mut text = String::new();
        crate::optimize_module_hooked(&mut m, OptLevel::O2, Some(&mut |m: &Module| text = forge_ir::print::module_to_string(m)));
        parse(&text)
    };
    let lib1 = "decl @tiny(i64) -> i64 import\ndecl @check(i64) -> i64 import\ndecl @large(i64) -> i64 import\n\
        func @api(i64) -> i64 hidden {\nblock0(v0: i64):\n  v1 = call @tiny(v0)\n  v2 = call @check(v1)\n  v3 = call @large(v2)\n  v4 = call @tiny(v3)\n  v5 = call @check(v4)\n  v6 = call @large(v5)\n  return v6\n}\n\
        func @api2(i64) -> i64 hidden {\nblock0(v0: i64):\n  v1 = call @tiny(v0)\n  v2 = call @check(v1)\n  v3 = call @large(v2)\n  return v3\n}\n";
    let lib2 = format!(
        "decl @boom(i64, i64, i64) import\n{}{}\
         func @check(i64) -> i64 hidden {{\nblock0(v0: i64):\n  v1 = iconst.i64 1000000\n  v2 = icmp ugt v0, v1\n  brif v2, block1, block2\nblock1: cold\n  \
         call @boom(v0, v0, v0)\n  call @boom(v0, v1, v0)\n  call @boom(v1, v0, v0)\n  call @boom(v0, v0, v1)\n  trap 1\nblock2:\n  v3 = iconst.i64 3\n  v4 = bxor v0, v3\n  return v4\n}}\n",
        chain("tiny", 3),
        chain("large", 16)
    );
    // (Two callers each, so that nothing is a single call site.)
    let exe = "decl @api(i64) -> i64 import\ndecl @api2(i64) -> i64 import\nfunc @main(i64) -> i64 export {\nblock0(v0: i64):\n  v1 = call @api(v0)\n  v2 = call @api2(v1)\n  v3 = call @api2(v2)\n  v4 = call @api(v3)\n  return v4\n}\n";
    let link = |parts: Vec<Module>| {
        let mut m = forge_ir::merge_modules(parts);
        for d in m.decls.funcs.iter_mut().filter(|d| d.name != "main" && d.name != "boom") {
            d.linkage = forge_ir::Linkage::Local;
        }
        m.decls.whole_program = true;
        m
    };
    let orig = link(vec![parse(exe), parse(lib1), parse(&lib2)]);
    let run = |m: &Module| run_outcome(m, m.decls.func_by_name("main").unwrap(), &[Val::i64(0)], 1_000_000);
    let mut m = link(vec![parse(exe), between(lib1), between(&lib2)]);
    assert!(m.decls.from_another_module(m.decls.func_by_name("api").unwrap(), m.decls.func_by_name("check").unwrap()));
    assert!(!m.decls.from_another_module(m.decls.func_by_name("check").unwrap(), m.decls.func_by_name("tiny").unwrap()));
    optimize_module(&mut m, OptLevel::O2);
    verify_module(&m).unwrap_or_else(|e| panic!("{e}\n{m}"));
    check_refines(&run(&orig), &run(&m)).unwrap();
    for name in ["api", "api2"] {
        let t = whole(&m, name);
        if t == "<removed>" {
            continue;
        }
        assert_not(&t, "call @tiny");
        let n = if name == "api" { 2 } else { 1 };
        assert_eq!(count(&t, "call @large"), n, "{t}");
        // The test is in the caller; the call left is followed by a trap.
        assert_eq!(count(&t, "icmp ugt"), n, "{t}");
        assert_eq!(count(&t, "call @check"), count(&t, "trap 1"), "{t}");
        assert_not(&t, "call @boom");
    }
    assert_eq!(text(&m, "tiny"), "<removed>");
    assert_has(&whole(&m, "check"), "call @boom");
}

/// A cycle head is deliberately processed after its caller. Cross-module
/// cost limits must only inspect bodies already accepted for inlining.
#[test]
fn cross_crate_inline_keeps_an_unprocessed_cycle_head() {
    let caller = parse(r#"
decl @recur(i64) -> i64 import
decl @leaf(i64) -> i64 import
func @entry(i64) -> i64 export {
block0(n: i64):
  z = iconst.i64 0
  positive = icmp sgt n, z
  brif positive, block1, block2
block1:
  r = call @recur(n)
  return r
block2:
  v = call @leaf(n)
  return v
}
"#);
    // Make recur larger than entry so cycle breaking selects it as the
    // head. The leaf dependency makes entry enter the inlining walk.
    let callees = parse(r#"
decl @entry(i64) -> i64 import
func @recur(i64) -> i64 hidden {
block0(n: i64):
  one = iconst.i64 1
  a = isub n, one
  b = iadd a, one
  c = isub b, one
  d = iadd c, one
  e = isub d, one
  f = iadd e, one
  g = isub f, one
  r = call @entry(g)
  return r
}
func @leaf(i64) -> i64 hidden {
block0(n: i64):
  return n
}
"#);
    let orig = forge_ir::merge_modules(vec![caller, callees]);
    for level in [OptLevel::O2, OptLevel::O3] {
        let mut m = orig.clone();
        for body in m.bodies.iter_mut().flatten() {
            body.pre_opt = true;
        }
        crate::optimize_module_hooked(&mut m, level, Some(&mut |m: &Module| {
            assert_has(&text(m, "entry"), "call @recur");
            assert_not(&text(m, "entry"), "call @leaf");
        }));
        verify_module(&m).unwrap();
        let entry = m.decls.func_by_name("entry").unwrap();
        for n in [0, 1, 3] {
            let args = [Val::i64(n)];
            check_refines(&run_outcome(&orig, entry, &args, 10000), &run_outcome(&m, entry, &args, 10000)).unwrap();
        }
    }
}

/// In a whole program, the calls of functions nothing reaches do not count:
/// the callee has one call site, moves into its caller and disappears.
#[test]
fn a_whole_program_ignores_the_calls_of_unreachable_functions() {
    let src = format!(
        "{}func @dead(i64) -> i64 hidden {{\nblock0(v0: i64):\n  v1 = call @big(v0)\n  return v1\n}}\n\
         func @main(i64) -> i64 export {{\nblock0(v0: i64):\n  v1 = call @big(v0)\n  return v1\n}}\n",
        chain("big", 30)
    );
    let orig = parse(&src);
    let run = |m: &Module| run_outcome(m, m.decls.func_by_name("main").unwrap(), &[Val::i64(3)], 1_000_000);
    // A library: `dead` and `big` may be called from elsewhere.
    let mut lib = orig.clone();
    optimize_module(&mut lib, OptLevel::O2);
    assert_has(&text(&lib, "main"), "call @big");
    // The program: only `main` is.
    let mut m = orig.clone();
    for d in m.decls.funcs.iter_mut().filter(|d| d.name != "main") {
        d.linkage = forge_ir::Linkage::Local;
    }
    m.decls.whole_program = true;
    optimize_module(&mut m, OptLevel::O2);
    verify_module(&m).unwrap_or_else(|e| panic!("{e}\n{m}"));
    check_refines(&run(&orig), &run(&m)).unwrap();
    assert_not(&text(&m, "main"), "call");
    assert_eq!(text(&m, "big"), "<removed>");
    assert_eq!(text(&m, "dead"), "<removed>");
}

/// One function's text read back against the module's declarations
/// (`FORGE_IR_ROUNDTRIP_MID=1` does that to every body between the phases).
#[test]
fn a_function_reads_back_from_its_text() {
    let src = format!(
        "decl @ext(i64) -> i64 import\n{}func @api(i64) -> i64 hidden inlinehint {{\n  ro_args 0 8\nblock0(v0: i64):\n  v1 = call @single(v0)\n  v2 = call @ext(v1)\n  return v2\n}}\n",
        chain("single", 3)
    );
    let mut m = parse(&src);
    optimize_module(&mut m, OptLevel::O2);
    for (i, f) in m.bodies.iter().enumerate() {
        let Some(f) = f else { continue };
        let mut text = String::new();
        forge_ir::print::write_function(&mut text, f, Some(&m.decls), Some(forge_ir::FuncId::new(i))).unwrap();
        let back = forge_ir::parse::parse_function(&text, &m.decls).unwrap_or_else(|e| panic!("{e}\n{text}"));
        let mut again = String::new();
        forge_ir::print::write_function(&mut again, &back, Some(&m.decls), Some(forge_ir::FuncId::new(i))).unwrap();
        assert_eq!(text, again);
    }
    assert!(forge_ir::parse::parse_function("func @nope() local {\nblock0:\n  return\n}\n", &m.decls).is_err());
}

#[test]
fn bumped_counter_cleanup_argument_precedes_invoking_call() {
    let src = r#"
unwind
decl @__forge_test_throw(i64) import
func @f(i64, i8) -> i64 export {
block0(v0: i64, v1: i8):
  v2 = iconst.i64 0
  v3 = iconst.i64 1
  jump block1(v2)
block1(v4: i64):
  v6 = icmp eq v4, v0
  v5 = iadd v4, v3
  brif v6, block2, block3
block2:
  call @__forge_test_throw(v0)
  invoke block5, unwind block6(v4)
block3:
  brif v1, block4, block1(v5)
block4:
  return v4
block5:
  return v0
block6(v7: i64): cold
  v8 = landingpad
  return v7
}
"#;
    let m = passes(src, &["bump"]);
    assert_has(&text(&m, "f"), "iconst.i64 -1");
    let runs: Vec<_> = (0..8).flat_map(|n| [0, 1].map(move |early| ("f", vec![Val::u64(n), Val::i8(early)]))).collect();
    check_runs(src, &m, &runs);
    for level in [OptLevel::O1, OptLevel::O2, OptLevel::O3] {
        opt(src, level, &runs);
    }
}

#[test]
fn ifconv_keeps_vector_load_swaps_in_pointer_form() {
    // Hashbrown's x86 SSE probes use selected pointers to load both groups.
    // Scalar Select cannot represent a v128 value (use VSelect for vectors).
    let src = r#"
func @f(i64) -> i32 export {
  ss0 = slot 16 align 16
  ss1 = slot 16 align 16
block0(v0: i64):
  v1 = stack_addr ss0
  v2 = stack_addr ss1
  v3 = vconst 0x807f807f807f807f, 0xff00ff00ff00ff00
  v4 = vconst 0x0101010101010101, 0x8080808080808080
  store notrap stack v3, v1
  store notrap stack v4, v2
  v5 = iconst.i64 0
  v6 = icmp ne v0, v5
  v7 = select v6, v1, v2
  v8 = select v6, v2, v1
  v9 = load.v128 notrap v7
  v10 = load.v128 notrap v8
  v11 = vbitmask.i8x16 v9
  v12 = vbitmask.i8x16 v10
  v13 = iconst.i32 16
  v14 = ishl v11, v13
  v15 = bor v14, v12
  return v15
}
"#;
    let m = passes(src, &["ifconv"]);
    assert_eq!(count(&text(&m, "f"), "select"), 2);
    check_runs(src, &m, &[("f", vec![Val::u64(0)]), ("f", vec![Val::u64(1)]), ("f", vec![Val::u64(7)])]);

    // Scalar pairs remain eligible for the optimization.
    let scalar = r#"
func @f(i64, i64, i64) -> i64 export {
block0(v0: i64, v1: i64, v2: i64):
  v3 = iconst.i64 0
  v4 = icmp ne v0, v3
  v5 = select v4, v1, v2
  v6 = select v4, v2, v1
  v7 = load.i64 notrap v5
  v8 = load.i64 notrap v6
  v9 = isub v7, v8
  return v9
}
"#;
    let m = passes(scalar, &["ifconv"]);
    assert_eq!(count(&text(&m, "f"), "select"), 4);
    let mixed = scalar.replace("notrap v5", "notrap readonly v5").replace("notrap v6", "notrap readonly scoped v6");
    let m = passes(&mixed, &["ifconv", "dce"]);
    let t = text(&m, "f");
    assert_eq!(count(&t, "load.i64 notrap"), 2);
    assert_not(&t, "readonly");
}

#[test]
fn build_in_place_keeps_a_slot_with_an_atomic_access() {
    // `let n = AtomicU64::new(a); n.fetch_add(b, ..); *out = Wrapper { n, .. }`:
    // the update happens in the slot, between the stores and the copy. The
    // stores do not describe what the copy moves.
    let src = r#"
func @atomic(i64, i64, i64) local {
  ss0 = slot 32 align 8
block0(v0: i64, v1: i64, v2: i64):
  v3 = stack_addr ss0
  store v1, v3
  store v1, v3+8
  store v1, v3+16
  store v1, v3+24
  v5 = stack_addr ss0+8
  v6 = atomic_rmw.i64 add seqcst v5, v2
  v4 = iconst.i64 32
  memcpy v0, v3, v4
  return
}
func @run(i64, i64) -> i64 export {
  ss0 = slot 32 align 8
block0(v1: i64, v2: i64):
  v3 = stack_addr ss0
  call @atomic(v3, v1, v2)
  v6 = load.i64 v3+8
  v7 = load.i64 v3+24
  v8 = iconst.i64 1000
  v9 = imul v6, v8
  v10 = iadd v9, v7
  return v10
}
"#;
    let m = passes(src, &["memcpyopt"]);
    assert_eq!(count(&text(&m, "atomic"), "memcpy v0, v3"), 1);
    check_runs(src, &m, &[("run", vec![Val::i64(9), Val::i64(3)])]);
}

#[test]
fn build_in_place_takes_stores_from_dominating_blocks() {
    // `vec.push(Big { a, b, .. })`: the value is built before the vector
    // grows, on a path that forks (the call that grows it) and joins again
    // before the copy. The stores dominate the copy: they write the
    // element directly, after the call (which writes one of the fields
    // here). In `over`, the store of the dominated block is the one that
    // ran last.
    let src = r#"
func @grow(i64) local {
block0(v0: i64):
  v1 = iconst.i64 77
  store v1, v0+24
  return
}
func @push(i64, i64, i64) local {
  ss0 = slot 64 align 8
block0(v0: i64, v1: i64, v2: i64):
  v3 = stack_addr ss0
  store v1, v3+24
  store v1, v3+48
  store v2, v3+56
  brif v2, block1, block2
block1:
  call @grow(v0)
  jump block2
block2:
  v4 = iconst.i64 64
  memcpy v0, v3, v4
  return
}
func @over(i64, i64, i64) local {
  ss0 = slot 64 align 8
block0(v0: i64, v1: i64, v2: i64):
  v3 = stack_addr ss0
  store v1, v3+24
  store v1, v3+48
  store v1, v3+56
  brif v2, block1, block2
block1:
  call @grow(v0)
  jump block2
block2:
  store v2, v3+48
  jump block3
block3:
  v4 = iconst.i64 64
  memcpy v0, v3, v4
  return
}
func @run(i64, i64, i64) -> i64 export {
  ss0 = slot 64 align 8
block0(v0: i64, v1: i64, v2: i64):
  v3 = stack_addr ss0
  v4 = iconst.i64 5
  store v4, v3+24
  store v4, v3+48
  store v4, v3+56
  brif v0, block1, block2
block1:
  call @push(v3, v1, v2)
  jump block3
block2:
  call @over(v3, v1, v2)
  jump block3
block3:
  v5 = load.i64 v3+24
  v6 = load.i64 v3+48
  v7 = load.i64 v3+56
  v8 = iconst.i64 1000
  v9 = imul v5, v8
  v10 = iadd v9, v6
  v11 = imul v10, v8
  v12 = iadd v11, v7
  return v12
}
"#;
    let m = passes(src, &["memcpyopt"]);
    let t = text(&m, "push");
    assert_not(&t, "memcpy");
    assert_has(&t, "store v1, v0+48");
    assert_has(&t, "store v2, v0+56");
    let t = text(&m, "over");
    assert_not(&t, "memcpy");
    // In the order they ran: the dominated block's store last.
    let (a, b) = (t.find("store v1, v0+48").expect("first store"), t.find("store v2, v0+48").expect("second store"));
    assert!(a < b, "{t}");
    for c in [0, 1] {
        for x in [0, 3] {
            check_runs(src, &m, &[("run", vec![Val::i64(c), Val::i64(9), Val::i64(x)])]);
        }
    }
}

#[test]
fn build_in_place_needs_every_store_before_every_copy() {
    // A store on one side of a fork does not run before every copy; a
    // store after the copy, in a loop, changes what the next turn copies.
    // The copies stay.
    let src = r#"
func @cond(i64, i64, i64) local {
  ss0 = slot 32 align 8
block0(v0: i64, v1: i64, v2: i64):
  v3 = stack_addr ss0
  store v1, v3
  store v1, v3+8
  store v1, v3+16
  store v1, v3+24
  brif v2, block1, block2
block1:
  store v2, v3+8
  jump block2
block2:
  v4 = iconst.i64 32
  memcpy v0, v3, v4
  return
}
func @looped(i64, i64, i64) local {
  ss0 = slot 32 align 8
block0(v0: i64, v1: i64, v2: i64):
  v3 = stack_addr ss0
  store v1, v3
  store v1, v3+8
  store v1, v3+16
  store v1, v3+24
  v9 = iconst.i64 0
  jump block1(v9)
block1(v5: i64):
  v4 = iconst.i64 32
  memcpy v0, v3, v4
  v6 = load.i64 v0+8
  v7 = iadd v6, v5
  store v7, v3+8
  v8 = iconst.i64 1
  v10 = iadd v5, v8
  v11 = icmp ult v10, v2
  brif v11, block1(v10), block2
block2:
  return
}
func @run(i64, i64, i64) -> i64 export {
  ss0 = slot 32 align 8
block0(v0: i64, v1: i64, v2: i64):
  v3 = stack_addr ss0
  v4 = iconst.i64 1
  v5 = icmp eq v0, v4
  brif v5, block1, block2
block1:
  call @cond(v3, v1, v2)
  jump block5
block2:
  call @looped(v3, v1, v2)
  jump block5
block5:
  v6 = load.i64 v3+8
  v7 = load.i64 v3+24
  v8 = iconst.i64 1000
  v9 = imul v6, v8
  v10 = iadd v9, v7
  return v10
}
"#;
    let m = passes(src, &["memcpyopt"]);
    for name in ["cond", "looped"] {
        assert_eq!(count(&text(&m, name), "memcpy v0, v3"), 1, "{name}");
    }
    for c in [0, 1] {
        for x in [0, 3] {
            check_runs(src, &m, &[("run", vec![Val::i64(c), Val::i64(9), Val::i64(x)])]);
        }
    }
}

#[test]
fn copies_out_of_a_slot_leave_its_unwritten_bytes() {
    // An entry of an arena built around an empty inline vector: a tag and a
    // length in a slot of 368 bytes, moved into the wrapper that adds a
    // generation, on two paths, and from there into the arena. Only the
    // written ranges are copied; SROA and the next run then store the four
    // values where they go.
    let src = r#"
func @insert(i64, i64, i64) local {
  ss0 = slot 368 align 8
  ss1 = slot 376 align 8
  ss2 = slot 376 align 8
block0(v0: i64, v1: i64, v2: i64):
  v3 = stack_addr ss0
  store v1, v3
  store v2, v3+344
  store v1, v3+352
  v4 = iconst.i64 368
  v5 = iconst.i64 376
  brif v2, block1, block2
block1:
  v6 = stack_addr ss1
  memcpy v6, v3, v4
  store v2, v6+368
  memcpy v0, v6, v5
  return
block2:
  v7 = stack_addr ss2
  memcpy v7, v3, v4
  v8 = iconst.i64 1
  store v8, v7+368
  memcpy v0, v7, v5
  return
}
func @filled(i64, i64, i64) local {
  ss0 = slot 368 align 8
block0(v0: i64, v1: i64, v2: i64):
  v3 = stack_addr ss0
  v4 = iconst.i64 368
  v5 = iconst.i8 0
  memset v3, v5, v4
  store v1, v3
  brif v2, block1, block2
block1:
  memcpy v0, v3, v4
  return
block2:
  store v2, v3+8
  memcpy v0, v3, v4
  return
}
func @run(i64, i64, i64) -> i64 export {
  ss0 = slot 376 align 8
block0(v0: i64, v1: i64, v2: i64):
  v3 = stack_addr ss0
  v4 = iconst.i64 5
  store v4, v3+8
  store v4, v3+368
  brif v0, block1, block2
block1:
  call @insert(v3, v1, v2)
  jump block3
block2:
  call @filled(v3, v1, v2)
  jump block3
block3:
  v5 = load.i64 v3
  v6 = load.i64 v3+344
  v7 = load.i64 v3+352
  v8 = load.i64 v3+368
  v9 = iadd v5, v6
  v10 = iconst.i64 100
  v11 = imul v9, v10
  v12 = iadd v11, v7
  v13 = imul v12, v10
  v14 = iadd v13, v8
  return v14
}
"#;
    let m = passes(src, &["memcpyopt"]);
    let t = text(&m, "insert");
    // The two copies out of ss0 are each a copy of 8 and one of 16 bytes
    // (straight into the arena: the wrappers were built in place).
    assert_not(&t, "memcpy v6, v3, v4");
    assert_not(&t, "memcpy v7, v3, v4");
    assert_eq!(count(&t, "memcpy"), 4, "{t}");
    // A slot that is written everywhere keeps its copies whole.
    assert_eq!(count(&text(&m, "filled"), "memcpy v0, v3, v4"), 2);
    let all = ["memcpyopt", "sroa", "instcombine", "cse", "memcpyopt", "dse", "dce"];
    let m2 = passes(src, &all);
    let t = text(&m2, "insert");
    assert_not(&t, "memcpy");
    assert_not(&t, "stack_addr");
    assert_has(&t, "v2, v0+344");
    for m in [&m, &m2] {
        for c in [0, 1] {
            for x in [0, 3] {
                check_runs(src, m, &[("run", vec![Val::i64(c), Val::i64(9), Val::i64(x)])]);
            }
        }
    }
}

#[test]
fn unused_reader_calls_are_dead() {
    // The closure of a binary search over ranges of byte keys: the loop
    // only asks whether the first comparison says `Greater`, and the
    // second `memcmp` has no reader. A user's own `memcmp` (not the
    // import) and a call that writes stay.
    let src = r#"
decl @memcmp(i64, i64, i64) -> i32 import
decl @strlen(i64) -> i64 import
decl @touch(i64, i64, i64) -> i32 import
func @f(i64, i64, i64, i64) -> i32 export {
block0(v0: i64, v1: i64, v2: i64, v3: i64):
  v4 = call @memcmp(v0, v1, v3)
  v5 = iconst.i32 0
  v6 = icmp slt v4, v5
  brif v6, block1, block2
block1:
  return v5
block2:
  v7 = call @memcmp(v0, v2, v3)
  v8 = call @strlen(v2)
  v9 = call @touch(v0, v2, v3)
  v10 = iconst.i32 1
  return v10
}
"#;
    let m = passes(src, &["dce"]);
    let t = text(&m, "f");
    assert_eq!(count(&t, "call @memcmp"), 1, "{t}");
    assert_has(&t, "call @memcmp(v0, v1, v3)");
    assert_not(&t, "strlen");
    assert_has(&t, "call @touch");
    let local = src.replace("decl @memcmp(i64, i64, i64) -> i32 import", "func @memcmp(i64, i64, i64) -> i32 local {\nblock0(v0: i64, v1: i64, v2: i64):\n  store v2, v0\n  v3 = iconst.i32 0\n  return v3\n}");
    let m = passes(&local, &["dce"]);
    assert_eq!(count(&text(&m, "f"), "call @memcmp"), 2);
}

#[test]
fn build_in_place_takes_a_copy_into_the_temporary() {
    // `Entry { value, generation }` around a large value passed by
    // reference: the value is copied into a temporary, the generation is
    // stored behind it, and the temporary is copied into the arena. One
    // copy, from the argument, and one store. A store the copy overwrites
    // and one that overwrites a part of it keep their order.
    // `changed`: the argument is written between the two copies, which
    // then stay. `apart`: so do they when the destination may be the
    // source (the stores into it would run before the source is read).
    let src = r#"
func @wrap(i64, i64, i64) local {
  noalias_args 0 1
  ss0 = slot 40 align 8
block0(v0: i64, v1: i64, v2: i64):
  v3 = stack_addr ss0
  store v2, v3
  v4 = iconst.i64 32
  memcpy v3, v1, v4
  store v2, v3+8
  store v2, v3+32
  v5 = iconst.i64 40
  memcpy v0, v3, v5
  return
}
func @changed(i64, i64, i64) local {
  noalias_args 0 1
  ss0 = slot 40 align 8
block0(v0: i64, v1: i64, v2: i64):
  v3 = stack_addr ss0
  v4 = iconst.i64 32
  memcpy v3, v1, v4
  store v2, v1+16
  store v2, v3+32
  v5 = iconst.i64 40
  memcpy v0, v3, v5
  return
}
func @apart(i64, i64, i64) local {
  ss0 = slot 40 align 8
block0(v0: i64, v1: i64, v2: i64):
  v3 = stack_addr ss0
  v4 = iconst.i64 32
  memcpy v3, v1, v4
  store v2, v3+32
  v5 = iconst.i64 40
  memcpy v0, v3, v5
  return
}
func @run(i64, i64, i64) -> i64 export {
  ss0 = slot 40 align 8
  ss1 = slot 32 align 8
block0(v0: i64, v1: i64, v2: i64):
  v3 = stack_addr ss0
  v4 = stack_addr ss1
  v5 = iconst.i64 3
  v6 = imul v1, v5
  v7 = iadd v6, v5
  store v1, v4
  store v6, v4+8
  store v7, v4+16
  store v5, v4+24
  v8 = iconst.i64 1
  v9 = icmp eq v0, v8
  brif v9, block1, block2
block1:
  call @wrap(v3, v4, v2)
  jump block5
block2:
  brif v0, block3, block4
block3:
  call @changed(v3, v4, v2)
  jump block5
block4:
  call @apart(v3, v4, v2)
  jump block5
block5:
  v10 = load.i64 v3
  v11 = load.i64 v3+8
  v12 = load.i64 v3+16
  v13 = load.i64 v3+24
  v14 = load.i64 v3+32
  v15 = iconst.i64 100
  v16 = imul v10, v15
  v17 = iadd v16, v11
  v18 = imul v17, v15
  v19 = iadd v18, v12
  v20 = imul v19, v15
  v21 = iadd v20, v13
  v22 = imul v21, v15
  v23 = iadd v22, v14
  return v23
}
"#;
    let m = passes(src, &["memcpyopt"]);
    let t = text(&m, "wrap");
    assert_eq!(count(&t, "memcpy"), 1, "{t}");
    assert_has(&t, "memcpy v0, v1, v4");
    let (a, b, c) = (t.find("store v2, v0\n").expect("first"), t.find("memcpy v0, v1").unwrap(), t.find("store v2, v0+8").expect("second"));
    assert!(a < b && b < c, "{t}");
    assert_eq!(count(&text(&m, "changed"), "memcpy"), 2);
    assert_eq!(count(&text(&m, "apart"), "memcpy"), 2);
    for which in [0, 1, 2] {
        check_runs(src, &m, &[("run", vec![Val::i64(which), Val::i64(7), Val::i64(5)])]);
    }
}

#[test]
fn volatile_stores_into_a_temporary_stay_where_they_are() {
    // A volatile store is an access of its own address at its own moment.
    // It keeps a slot out of building in place, whether it sits in a
    // dominating block (`forked`) or next to a copy into the slot
    // (`wrapped`). A narrowed copy still moves the bytes it wrote, and the
    // store is left alone (`sparse`: two readers).
    let src = r#"
func @grow(i64) local {
block0(v0: i64):
  return
}
func @forked(i64, i64, i64) export {
  ss0 = slot 16 align 8
block0(v0: i64, v1: i64, v2: i64):
  v3 = stack_addr ss0
  store volatile v1, v3
  store v2, v3+8
  brif v2, block1, block2
block1:
  call @grow(v0)
  jump block2
block2:
  v4 = iconst.i64 16
  memcpy v0, v3, v4
  return
}
func @wrapped(i64, i64, i64) export {
  noalias_args 0 1
  ss0 = slot 40 align 8
block0(v0: i64, v1: i64, v2: i64):
  v3 = stack_addr ss0
  v4 = iconst.i64 32
  memcpy v3, v1, v4
  store volatile v2, v3+32
  v5 = iconst.i64 40
  memcpy v0, v3, v5
  return
}
func @sparse(i64, i64, i64) export {
  ss0 = slot 368 align 8
block0(v0: i64, v1: i64, v2: i64):
  v3 = stack_addr ss0
  store volatile v1, v3
  store v2, v3+344
  v4 = iconst.i64 368
  brif v2, block1, block2
block1:
  memcpy v0, v3, v4
  return
block2:
  memcpy v1, v3, v4
  return
}
"#;
    let m = passes(src, &["memcpyopt"]);
    let t = text(&m, "forked");
    assert_has(&t, "store volatile v1, v3");
    assert_has(&t, "memcpy v0, v3, v4");
    let t = text(&m, "wrapped");
    assert_has(&t, "store volatile v2, v3+32");
    assert_eq!(count(&t, "memcpy"), 2, "{t}");
    let t = text(&m, "sparse");
    assert_has(&t, "store volatile v1, v3");
    // Each copy is now the 8 bytes of the volatile store and the 8 of the
    // other one.
    assert_eq!(count(&t, "memcpy"), 4, "{t}");
    assert_not(&t, "v3, v4");
    assert_eq!(count(&t, "memcpy v0, v3, "), 1, "{t}");
    // What follows in the pipeline keeps the three stores as well.
    let m = passes(src, &["memcpyopt", "sroa", "instcombine", "cse", "memcpyopt", "dse", "dce"]);
    for name in ["forked", "wrapped", "sparse"] {
        assert_eq!(count(&text(&m, name), "store volatile"), 1, "{name}: {}", text(&m, name));
    }
}

#[test]
fn narrowed_copies_do_not_multiply_calls() {
    // Two written ranges of 96 bytes in a slot of 368: two copies that
    // stay calls for 176 bytes less is no gain, the copy stays whole. With
    // one of them short enough for loads and stores, it is split.
    let src = r#"
func @two_long(i64, i64) export {
  ss0 = slot 368 align 8
block0(v0: i64, v1: i64):
  v2 = stack_addr ss0
  v3 = iconst.i64 96
  memcpy v2, v1, v3
  v4 = stack_addr ss0+200
  memcpy v4, v1, v3
  v5 = iconst.i64 368
  brif v1, block1, block2
block1:
  memcpy v0, v2, v5
  return
block2:
  memcpy v1, v2, v5
  return
}
func @one_long(i64, i64) export {
  ss0 = slot 368 align 8
block0(v0: i64, v1: i64):
  v2 = stack_addr ss0
  v3 = iconst.i64 96
  memcpy v2, v1, v3
  store v1, v2+200
  v5 = iconst.i64 368
  brif v1, block1, block2
block1:
  memcpy v0, v2, v5
  return
block2:
  memcpy v1, v2, v5
  return
}
"#;
    let m = passes(src, &["memcpyopt"]);
    assert_eq!(count(&text(&m, "two_long"), "memcpy v0, v2, v5"), 1);
    // (Printed with the values renumbered: v4 is the 368 here.)
    let t = text(&m, "one_long");
    assert_not(&t, "memcpy v0, v2, v4");
    assert_eq!(count(&t, "memcpy"), 5, "{t}");
}

#[test]
fn a_tag_stored_on_one_edge_is_a_block_param() {
    // `match vec.pop() { Some(x) => .., None => .. }` with a large element:
    // one way in copies the element into the slot, the other stores the
    // `None` tag, and the merge reads the tag back. As a parameter that is
    // a constant on one edge, the tag lets threading take the merge apart.
    // `late`: a write of the slot between the top of the block and the
    // load, which then stays a load. `vol`: so does a volatile load.
    let src = r#"
func @pop(i64, i64) -> i64 export {
  ss0 = slot 32 align 8
block0(v0: i64, v1: i64):
  v2 = stack_addr ss0
  brif v1, block1, block2
block1:
  store v0, v2
  store v1, v2+8
  jump block3
block2:
  v3 = iconst.i64 0
  store v3, v2
  jump block3
block3:
  v4 = load.i64 v2
  brif v4, block4, block5
block4:
  v5 = load.i64 v2+8
  v6 = iadd v4, v5
  return v6
block5:
  v7 = iconst.i64 77
  return v7
}
func @late(i64, i64) -> i64 export {
  ss0 = slot 32 align 8
block0(v0: i64, v1: i64):
  v2 = stack_addr ss0
  brif v1, block1, block2
block1:
  store v0, v2
  jump block3
block2:
  v3 = iconst.i64 0
  store v3, v2
  jump block3
block3:
  store v1, v2
  v4 = load.i64 v2
  return v4
}
func @vol(i64, i64) -> i64 export {
  ss0 = slot 32 align 8
block0(v0: i64, v1: i64):
  v2 = stack_addr ss0
  brif v1, block1, block2
block1:
  store v0, v2
  jump block3
block2:
  v3 = iconst.i64 0
  store v3, v2
  jump block3
block3:
  v4 = load.i64 volatile v2
  return v4
}
func @copied(i64, i64) -> i64 export {
  ss0 = slot 32 align 8
block0(v0: i64, v1: i64):
  v2 = stack_addr ss0
  v8 = iconst.i64 9
  store v8, v0
  store v1, v0+8
  brif v1, block1, block2
block1:
  v9 = iconst.i64 16
  memcpy v2, v0, v9
  jump block3
block2:
  v3 = iconst.i64 0
  store v3, v2
  jump block3
block3:
  v4 = load.i64 v2
  brif v4, block4, block5
block4:
  v5 = load.i64 v2+8
  v6 = iadd v4, v5
  return v6
block5:
  v7 = iconst.i64 77
  return v7
}
func @run(i64, i64) -> i64 export {
  ss0 = slot 16 align 8
block0(v0: i64, v1: i64):
  v2 = stack_addr ss0
  v3 = call @pop(v0, v1)
  v4 = call @late(v0, v1)
  v5 = call @vol(v0, v1)
  v6 = call @copied(v2, v1)
  v7 = iconst.i64 100
  v8 = imul v3, v7
  v9 = iadd v8, v4
  v10 = imul v9, v7
  v11 = iadd v10, v5
  v12 = imul v11, v7
  v13 = iadd v12, v6
  return v13
}
"#;
    let m = passes(src, &["tagphi"]);
    let t = text(&m, "pop");
    // The stored value on one edge, the constant on the other.
    assert_has(&t, "jump block3(v0)");
    assert_has(&t, "jump block3(v3)");
    assert_not(&t, "load.i64 v2\n");
    assert_has(&text(&m, "late"), "= load.i64 v2");
    assert_has(&text(&m, "vol"), "load.i64 volatile v2");
    // After a copy into the slot the tag is reloaded at the end of that
    // block.
    let t = text(&m, "copied");
    assert_eq!(count(&t, "load.i64"), 2, "{t}");
    assert_has(&t, "block3(v");
    for a in [0, 5] {
        for b in [0, 3] {
            check_runs(src, &m, &[("run", vec![Val::i64(a), Val::i64(b)])]);
        }
    }
    let m = passes(src, &["tagphi", "jump_thread", "cfg_simplify", "instcombine", "dce", "cfg_simplify"]);
    for a in [0, 5] {
        for b in [0, 3] {
            check_runs(src, &m, &[("run", vec![Val::i64(a), Val::i64(b)])]);
        }
    }
}

#[test]
fn tagphi_reloads_through_a_pointer_of_the_target_width() {
    // On wasm32 a reload at the end of a predecessor takes the slot's
    // address as an `i32`; an `i64` `stack_addr` does not verify there
    // (`FORGE_VERIFY_EACH_PASS=1` on std for wasm32).
    let src = r#"ptr32
func @copied(i32, i32) -> i32 export {
  ss0 = slot 16 align 4
block0(v0: i32, v1: i32):
  v2 = stack_addr ss0
  brif v1, block1, block2
block1:
  v9 = iconst.i32 8
  memcpy v2, v0, v9
  jump block3
block2:
  v3 = iconst.i32 0
  store v3, v2
  jump block3
block3:
  v4 = load.i32 v2
  brif v4, block4, block5
block4:
  v5 = load.i32 v2+4
  return v5
block5:
  v7 = iconst.i32 77
  return v7
}
"#;
    let m = passes(src, &["tagphi"]);
    verify_module(&m).unwrap_or_else(|e| panic!("{e}\n{}", text(&m, "copied")));
    let t = text(&m, "copied");
    // The constant on one edge, a reload after the copy on the other.
    assert_has(&t, "store v4, v2\n  jump block3(v4)");
    assert_eq!(count(&t, "stack_addr ss0"), 2, "{t}");
}

#[test]
fn build_in_place_keeps_volatile_stores_at_their_original_address() {
    // The volatile access itself is observable, even when nobody reads
    // the temporary until the copy. Moving it to the copy changes its
    // address and moves it past the other volatile access.
    let src = r#"
func @volatile_move(i64, i64, i64) export {
  ss0 = slot 8 align 8
block0(v0: i64, v1: i64, v2: i64):
  v3 = stack_addr ss0
  store volatile v2, v3
  store volatile v2, v1
  v4 = iconst.i64 8
  memcpy v0, v3, v4
  return
}
"#;
    let m = passes(src, &["memcpyopt"]);
    let t = text(&m, "volatile_move");
    assert_has(&t, "store volatile v2, v3");
    assert_eq!(count(&t, "store volatile"), 2, "{t}");
    let (first, second) = (t.find("store volatile v2, v3").unwrap(), t.find("store volatile v2, v1").unwrap());
    assert!(first < second, "volatile accesses retain their order:\n{t}");
}

#[test]
fn dse_keeps_local_stores_observed_by_atomic_loads() {
    let src = r#"
func @f(i64, i64) -> i64, i64 export {
  ss0 = slot 16 align 8
block0(x: i64, y: i64):
  p = stack_addr ss0+8
  store x, p
  a = atomic_load.i64 acquire p
  store y, p
  b = atomic_load.i64 relaxed p
  return a, b
}
"#;
    let runs = [("f", vec![Val::i64(17), Val::i64(42)])];
    let m = passes(src, &["dse"]);
    check_runs(src, &m, &runs);
    for level in [OptLevel::O1, OptLevel::O2, OptLevel::O3] {
        opt(src, level, &runs);
    }
}

/// `*p = *p` around an `acquire` load (or a fence) is not a no-op: the
/// barrier may make another thread's store to `*p` visible, which the
/// store then overwrites with the old value.
#[test]
fn dse_keeps_a_store_back_across_an_acquire_load_or_fence() {
    for barrier in ["a = atomic_load.i8 acquire q", "a = atomic_load.i8 seqcst q", "fence acquire"] {
        let src = format!(r#"
func @f(i64, i64) export {{
block0(p: i64, q: i64):
  v = load.i64 p
  {barrier}
  store v, p
  return
}}
"#);
        let m = passes(&src, &["dse"]);
        let t = forge_ir::print::module_to_string(&m);
        assert_has(&t, "store");
    }
}

#[test]
fn repeated_dse_merges_lane_stores_after_removing_a_store_back() {
    let mut m = parse(r#"
func @f(i64, v128) export {
block0(p: i64, v: v128):
  old = load.i64 p+16
  lo = extractlane.i64x2 v, 0
  hi = extractlane.i64x2 v, 1
  store lo, p
  store old, p+16
  store hi, p+8
  return
}
"#);
    let cx = PassCtx { decls: &m.decls, level: OptLevel::O3, attrs: None };
    let f = m.bodies.iter_mut().flatten().next().unwrap();
    run_passes(&["dse", "dse"], f, &cx);
    let t = text(&m, "f");
    assert_eq!(count(&t, "store "), 1, "{t}");
}

/// `(n == 0 ? 5 : y) == 3` is `n != 0 && y == 3`: the select's condition
/// becomes `n` itself, a byte that is not 0 or 1, and anding it with the
/// compare would test its low bit only.
#[test]
fn select_on_a_byte_compared_with_a_constant_tests_the_byte_against_zero() {
    let src = r#"
func @f(i8, i64) -> i8 export {
block0(n: i8, y: i64):
  z = iconst.i8 0
  c = icmp eq n, z
  k5 = iconst.i64 5
  s = select c, k5, y
  k3 = iconst.i64 3
  e = icmp eq s, k3
  return e
}

func @g(i8, i64) -> i8 export {
block0(n: i8, y: i64):
  k5 = iconst.i64 5
  s = select n, y, k5
  k3 = iconst.i64 3
  e = icmp ne s, k3
  return e
}
"#;
    let mut runs = Vec::new();
    for name in ["f", "g"] {
        for n in [0, 1, 2, 3, 128, 255] {
            for y in [3, 5, 7] {
                runs.push((name, vec![Val::i8(n as u8 as i8), Val::i64(y)]));
            }
        }
    }
    let m = passes(src, &["instcombine", "instcombine"]);
    check_runs(src, &m, &runs);
    for level in [OptLevel::O1, OptLevel::O2, OptLevel::O3] {
        opt(src, level, &runs);
    }
}

/// `for b in bytes { sum.total += b }` through a pointer: the body loads
/// what the turn before stored. The test moves to the end of the body and
/// the value stays in a block param; a loop that does not run loads nothing.
#[test]
fn value_stored_by_each_turn_of_a_while_loop_stays_out_of_memory() {
    let src = r#"
func @fill(i64, i64, i64) -> i64 local noinline {
block0(v0: i64, v1: i64, v2: i64):
  v3 = iadd v1, v2
  jump block1(v1)
block1(v4: i64):
  v5 = icmp eq v4, v3
  brif v5, block2, block3
block2:
  v20 = isub v4, v1
  return v20
block3:
  v6 = load.i64 notrap v0+16
  v7 = load.i8 notrap v4
  v8 = uext.i64 v7
  v9 = iadd v6, v8
  store notrap v9, v0+16
  v10 = iconst.i64 1
  v11 = iadd v4, v10
  jump block1(v11)
}

func @main(i64) -> i64, i64 export {
  ss0 = slot 24 align 8
  ss1 = slot 16 align 8
block0(v0: i64):
  v1 = stack_addr ss0
  v2 = stack_addr ss1
  v3 = iconst.i64 1000
  store v3, v1+16
  v4 = iconst.i64 0x0807060504030201
  store v4, v2
  store v4, v2+8
  v5 = call @fill(v1, v2, v0)
  v6 = load.i64 v1+16
  return v5, v6
}

func @empty() -> i64 export {
block0:
  v0 = iconst.i64 0
  v1 = call @fill(v0, v0, v0)
  return v1
}
"#;
    let mut runs: Vec<(&str, Vec<Val>)> = [0, 1, 2, 7, 16].iter().map(|&n| ("main", vec![Val::i64(n)])).collect();
    runs.push(("empty", vec![]));
    let m = passes(src, &["loop_loads", "cse"]);
    check_runs(src, &m, &runs);
    let t = text(&m, "fill");
    assert_eq!(count(&t, "load.i64 notrap v0+16"), 1, "{t}");
    let (load, store) = (t.find("load.i64 notrap v0+16").unwrap(), t.find("store notrap").unwrap());
    let test = t.find("icmp eq").unwrap();
    assert!(test < load && load < store, "the load is behind the entry test, before the loop:\n{t}");
    for level in [OptLevel::O1, OptLevel::O2, OptLevel::O3] {
        opt(src, level, &runs);
    }
}

/// A header whose test only reads the induction variable is left alone
/// when the body carries nothing through memory.
#[test]
fn while_loop_without_a_carried_load_keeps_its_header_test() {
    let src = r#"
func @sum(i64, i64) -> i64 export {
block0(v0: i64, v1: i64):
  v2 = iconst.i64 0
  jump block1(v2, v2)
block1(v3: i64, v4: i64):
  v5 = icmp eq v3, v1
  brif v5, block2, block3
block2:
  return v4
block3:
  v6 = load.i64 notrap v0+16
  v7 = iadd v4, v6
  v8 = iconst.i64 1
  v9 = iadd v3, v8
  jump block1(v9, v7)
}
"#;
    let before = text(&parse(src), "sum");
    let m = passes(src, &["loop_loads"]);
    assert_eq!(text(&m, "sum"), before);
}

/// `fn run(w: &mut &mut W, n)` calling `w.touch()` in a loop: the callee is
/// handed `*w`, not `w`, so by `noalias` it cannot write the pointer `w`
/// points to, and the load of `*w` leaves the loop. Not when `w` itself
/// goes to the callee, and not without `noalias`.
#[test]
fn licm_hoists_a_load_through_a_noalias_arg_past_calls_not_given_it() {
    let src = |attrs: &str, arg: &str| {
        format!(
            r#"
func @touch(i64) local noinline {{
block0(v0: i64):
  v1 = load.i64 notrap v0
  v2 = iconst.i64 1
  v3 = iadd v1, v2
  store notrap v3, v0
  return
}}

func @run(i64, i64) -> i64 local noinline {{
{attrs}block0(v0: i64, v1: i64):
  v2 = iconst.i64 0
  jump block1(v2)
block1(v3: i64):
  v4 = icmp eq v3, v1
  brif v4, block2, block3
block2:
  return v3
block3:
  v5 = load.i64 notrap v0
  call @touch({arg})
  v6 = iconst.i64 1
  v7 = iadd v3, v6
  jump block1(v7)
}}

func @main(i64) -> i64, i64 export {{
  ss0 = slot 8 align 8
  ss1 = slot 8 align 8
block0(v0: i64):
  v1 = stack_addr ss0
  v2 = stack_addr ss1
  v3 = iconst.i64 40
  store v3, v1
  store v1, v2
  v4 = call @run(v2, v0)
  v5 = load.i64 v1
  return v4, v5
}}
"#
        )
    };
    let runs: Vec<(&str, Vec<Val>)> = [0, 1, 5].iter().map(|&n| ("main", vec![Val::i64(n)])).collect();
    let in_loop = |t: &str| t.find("load.i64").unwrap() > t.find("brif").unwrap();
    let hoisted = src("  deref_args 0 8\n  noalias_args 0\n", "v5");
    let m = passes(&hoisted, &["licm"]);
    check_runs(&hoisted, &m, &runs);
    let t = text(&m, "run");
    assert!(!in_loop(&t), "{t}");
    for level in [OptLevel::O1, OptLevel::O2, OptLevel::O3] {
        opt(&hoisted, level, &runs);
    }
    // The callee is given the argument itself (and here bumps the pointer).
    let given = src("  deref_args 0 8\n  noalias_args 0\n", "v0");
    let t = text(&passes(&given, &["licm"]), "run");
    assert!(in_loop(&t), "{t}");
    // Without `noalias`, the callee may hold another pointer to it.
    let plain = src("  deref_args 0 8\n", "v5");
    let t = text(&passes(&plain, &["licm"]), "run");
    assert!(in_loop(&t), "{t}");
}

/// The shapes `loop_loads` rotates or leaves: the test's sense, a body of
/// one block or several, header values used past the exit (directly, or
/// through the params of an exit other blocks reach too) and passed on the
/// edge into the body. Each one computes what the original does.
#[test]
fn rotated_while_loops_compute_the_same_in_every_shape() {
    let mut rotated = 0;
    for exit in 0..3 {
        for (flip, split, stay_arg) in (0..8).map(|k| (k & 1 != 0, k & 2 != 0, k & 4 != 0)) {
            let shared = exit == 2;
            let (exit_call, exit_head, exit_body) = match exit {
                0 => ("block2", "block2:", "  v21 = iconst.i64 5"),
                1 => ("block2", "block2:", "  v20 = isub v4, v1\n  v21 = iadd v20, v31"),
                _ => ("block2(v4, v31)", "block2(v50: i64, v51: i64):", "  v21 = iadd v50, v51"),
            };
            let early = if shared { "  v40 = iconst.i64 77\n  v41 = icmp eq v2, v40\n  brif v41, block2(v40, v40), block9\nblock9:\n" } else { "" };
            let (stay_call, stay_head, extra) = if stay_arg { ("block3(v31)", "block3(v60: i64):", "v60") } else { ("block3", "block3:", "v31") };
            let (cc, then_dest, else_dest) = if flip { ("ne", stay_call, exit_call) } else { ("eq", exit_call, stay_call) };
            let (tail, stored) = if split {
                ("  v70 = iconst.i64 1\n  v71 = band v8, v70\n  brif v71, block5, block6\nblock5:\n  v72 = iadd v9b, v70\n  jump block7(v72)\nblock6:\n  jump block7(v9b)\nblock7(v73: i64):\n", "v73")
            } else {
                ("", "v9b")
            };
            let src = format!(
                r#"
func @f(i64, i64, i64) -> i64 local noinline {{
block0(v0: i64, v1: i64, v2: i64):
  v3 = iadd v1, v2
{early}  jump block1(v1, v2)
block1(v4: i64, v30: i64):
  v5 = icmp {cc} v4, v3
  v31 = iadd v30, v30
  brif v5, {then_dest}, {else_dest}
{exit_head}
{exit_body}
  return v21
{stay_head}
  v6 = load.i64 notrap v0+16
  v7 = load.i8 notrap v4
  v8 = uext.i64 v7
  v9 = iadd v6, v8
  v9b = iadd v9, {extra}
{tail}  store notrap {stored}, v0+16
  v10 = iconst.i64 1
  v11 = iadd v4, v10
  v12 = isub v30, v10
  jump block1(v11, v12)
}}

func @main(i64) -> i64, i64 export {{
  ss0 = slot 24 align 8
  ss1 = slot 16 align 8
block0(v0: i64):
  v1 = stack_addr ss0
  v2 = stack_addr ss1
  v3 = iconst.i64 1000
  store v3, v1+16
  v4 = iconst.i64 0x0807060504030201
  store v4, v2
  store v4, v2+8
  v5 = call @f(v1, v2, v0)
  v6 = load.i64 v1+16
  return v5, v6
}}
"#
            );
            let runs: Vec<(&str, Vec<Val>)> = [0, 1, 2, 3, 7, 16, 77].iter().map(|&n| ("main", vec![Val::i64(n)])).collect();
            let m = passes(&src, &["loop_loads"]);
            check_runs(&src, &m, &runs);
            if text(&m, "f") != text(&parse(&src), "f") {
                rotated += 1;
                let m = passes(&src, &["loop_loads", "cse"]);
                check_runs(&src, &m, &runs);
                let t = text(&m, "f");
                assert_eq!(count(&t, "load.i64 notrap v0+16"), 1, "{t}");
            }
            let m = passes(&src, &["loop_loads", "cse", "dce", "cfg_simplify", "instcombine", "cse", "licm", "loop_loads", "cse"]);
            check_runs(&src, &m, &runs);
            for level in [OptLevel::O2, OptLevel::O3] {
                opt(&src, level, &runs);
            }
        }
    }
    assert_eq!(rotated, 24, "every shape is rotated");
}

/// `(a, b).cmp(&(c, d)) == Less` ends in `b != d ? b < d : false`, which is
/// `b < d`; with `true` for equal operands it is the compare that holds
/// then. A constant the compare does not give for equal operands stays.
#[test]
fn select_between_a_compare_and_its_value_for_equal_operands_is_the_compare() {
    let src = |eq: &str, cc: &str, k: u8, swap: bool| {
        let (t, e) = if (eq == "ne") != swap { ("v3", "v4") } else { ("v4", "v3") };
        let eq = if swap { if eq == "ne" { "eq" } else { "ne" } } else { eq };
        format!(
            r#"
func @f(i64, i64) -> i8 export {{
block0(v0: i64, v1: i64):
  v2 = icmp {eq} v1, v0
  v3 = icmp {cc} v0, v1
  v4 = iconst.i8 {k}
  v5 = select v2, {t}, {e}
  return v5
}}
"#
        )
    };
    let runs: Vec<(&str, Vec<Val>)> =
        [(1, 2), (2, 1), (5, 5), (-1, 0), (0, -1), (-3, -3)].iter().map(|&(a, b)| ("f", vec![Val::i64(a), Val::i64(b)])).collect();
    for cc in ["eq", "ne", "ult", "ule", "ugt", "uge", "slt", "sle", "sgt", "sge"] {
        for k in [0, 1] {
            for swap in [false, true] {
                let s = src("ne", cc, k, swap);
                let m = passes(&s, &["instcombine", "dce"]);
                check_runs(&s, &m, &runs);
                let folds = (k == 1) == matches!(cc, "eq" | "ule" | "uge" | "sle" | "sge") || matches!((cc, k), ("eq", 0) | ("ne", 1));
                assert_eq!(count(&text(&m, "f"), "select") == 0, folds, "{cc} {k} {swap}\n{}", text(&m, "f"));
                for level in [OptLevel::O1, OptLevel::O2, OptLevel::O3] {
                    opt(&s, level, &runs);
                }
            }
        }
    }
}

/// `x.overflowing_add(1)` on both sides of `if x < 100` in a loop: on the
/// side that knows the bound, cse makes the flag 0. licm then moves both
/// additions out of the loop, where a second cse finds them equal: the
/// addition of the other side does not take the 0 of the first with it
/// (255 + 1 overflows there).
#[test]
fn flag_folded_under_a_bound_is_not_the_flag_of_the_same_addition_elsewhere() {
    let src = r#"
func @f(i8, i64) -> i64 export {
block0(v0: i8, v1: i64):
  v2 = iconst.i64 0
  jump block1(v2, v2)
block1(v3: i64, v4: i64):
  v5 = icmp eq v3, v1
  brif v5, block6, block2
block2:
  v6 = iconst.i8 100
  v7 = icmp uge v0, v6
  brif v7, block4, block3
block3:
  v8 = iconst.i8 1
  v9, v10 = uadd_overflow v0, v8
  v11 = select v10, v3, v4
  v12 = uext.i64 v9
  v13 = iadd v11, v12
  jump block5(v13)
block4:
  v14 = iconst.i8 1
  v15, v16 = uadd_overflow v0, v14
  v17 = uext.i64 v16
  v18 = uext.i64 v15
  v19 = iadd v17, v18
  v20 = iconst.i64 1000
  v21 = imul v19, v20
  v22 = iadd v21, v4
  jump block5(v22)
block5(v23: i64):
  v24 = iconst.i64 1
  v25 = iadd v3, v24
  jump block1(v25, v23)
block6:
  return v4
}
"#;
    let runs: Vec<(&str, Vec<Val>)> =
        [(5, 0), (5, 3), (99, 2), (100, 4), (254, 2), (255, 1), (255, 3)].iter().map(|&(x, n)| ("f", vec![Val::i8(x as u8 as i8), Val::i64(n)])).collect();
    for list in [&["cse", "licm", "cse"][..], &["cse", "licm", "cse", "dce", "cse"], &["cse", "hoist", "licm", "cse", "sink", "cse"]] {
        let m = passes(src, list);
        verify_module(&m).unwrap_or_else(|e| panic!("{list:?}: {e}\n{m}"));
        check_runs(src, &m, &runs);
    }
    for level in [OptLevel::O1, OptLevel::O2, OptLevel::O3] {
        opt(src, level, &runs);
    }
}

/// The pass over a module, with a split's allowed cost (of which all may
/// be instructions both halves hold).
fn fastpath(src: &str, cost: usize) -> (Module, bool) {
    fastpath_within(src, crate::fastpath::Budget { cost, shared: cost })
}

fn fastpath_within(src: &str, budget: crate::fastpath::Budget) -> (Module, bool) {
    let mut m = parse(src);
    let changed = crate::fastpath::run_with(&mut m, OptLevel::O3, budget, false, true);
    verify_module(&m).unwrap_or_else(|e| panic!("{e}\n{m}"));
    (m, changed)
}

const FASTPATH_WORK: &str = "func @work(i64) -> i64 hidden {\nblock0(v0: i64):\n  v1 = iconst.i64 1000003\n  v2 = imul v0, v1\n  v3 = iconst.i64 17\n  v4 = bxor v2, v3\n  return v4\n}\n";

/// The way out that calls nothing stays in the function and loses its
/// frame: the rest is a copy the function ends in, called with what is
/// live there. The function's own parameters keep their places.
#[test]
fn fastpath_keeps_the_way_that_calls_nothing() {
    use forge_interp::Val;
    let src = format!(
        "{FASTPATH_WORK}func @get(i64, i64, i64) -> i64 export {{
block0(v0: i64, v1: i64, v2: i64):
  v3 = iconst.i64 3
  v4 = iadd v0, v3
  brif v0, block1, block2
block1:
  v5 = iadd v4, v1
  return v5
block2:
  v6 = call @work(v2)
  v7 = iadd v6, v4
  v8 = call @work(v7)
  v9 = iadd v8, v2
  return v9
}}
"
    );
    let (m, changed) = fastpath(&src, 8);
    assert!(changed);
    let (fast, slow) = (text(&m, "get"), text(&m, "get.slow"));
    assert_not(&fast, "call @work");
    // v1 and v2 where they are; v4 in the place of v0, which is dead there.
    assert_has(&fast, "call @get.slow(v4, v1, v2)");
    assert_has(&slow, "call @work");
    assert_not(&slow, "stack_addr");
    assert_eq!(m.decls.func(m.decls.func_by_name("get.slow").unwrap()).linkage, forge_ir::Linkage::Local);
    check_runs(&src, &m, &[("get", vec![Val::i64(5), Val::i64(7), Val::i64(9)]), ("get", vec![Val::i64(0), Val::i64(7), Val::i64(9)])]);
    // Once is enough.
    let mut again = m.clone();
    assert!(!crate::fastpath::run_with(&mut again, OptLevel::O3, crate::fastpath::Budget { cost: 8, shared: 8 }, false, true));
}

#[test]
fn fastpath_respects_explicit_win64_off_windows() {
    let src = r#"
decl @work(i64, i64, i64, i64, i64) -> i64 import
func @five_args(i64, i64, i64, i64, i64) -> i64 win64cc export {
block0(v0: i64, v1: i64, v2: i64, v3: i64, v4: i64):
  z = iconst.i64 0
  c = icmp eq v0, z
  brif c, block1, block2
block1:
  return v1
block2:
  r = call @work(v0, v1, v2, v3, v4)
  return r
}
"#;
    // On Linux (`win64 = false`, `shrink_wrap = true`), a 5-arg `win64cc` function
    // cannot tail-call a 5-arg `win64cc` `.slow` helper (Win64 only has 4 arg regs),
    // so fastpath must not split it.
    let mut m = forge_ir::parse::parse_module(src).unwrap();
    assert!(!crate::fastpath::run_with(&mut m, OptLevel::O3, crate::fastpath::Budget { cost: 8, shared: 8 }, false, true));
}

/// The rest comes back to the kept part (a loop whose refill calls): the
/// kept blocks of the loop are in both halves, and a value they define is
/// handed over and defined again in the copy. Not at the default cost.
#[test]
fn fastpath_copies_what_the_rest_comes_back_to() {
    use forge_interp::Val;
    let src = format!(
        "{FASTPATH_WORK}func @walk(i64, i64) -> i64 export {{
block0(v0: i64, v1: i64):
  v2 = iconst.i64 0
  v3 = iconst.i64 1
  v4 = iconst.i64 7
  jump block1(v2, v1)
block1(v5: i64, v6: i64):
  v7 = iadd v5, v3
  v8 = band v6, v4
  v9 = imul v6, v4
  brif v8, block2, block3
block2:
  v10 = icmp ult v7, v0
  brif v10, block1(v7, v9), block4
block3:
  v11 = call @work(v9)
  v12 = iadd v11, v7
  v13 = icmp ult v7, v0
  brif v13, block1(v7, v12), block4
block4:
  v14 = iadd v9, v7
  return v14
}}
"
    );
    assert!(!fastpath(&src, 8).1);
    let (m, changed) = fastpath(&src, 64);
    assert!(changed);
    let (fast, slow) = (text(&m, "walk"), text(&m, "walk.slow"));
    assert_not(&fast, "call @work");
    assert_has(&fast, "call @walk.slow");
    assert_has(&slow, "call @work");
    assert_not(&slow, "stack_addr");
    let runs: Vec<(&str, Vec<Val>)> = [(1, 3), (9, 3), (40, 8), (40, 1), (40, 56), (3, 0), (0, 5)].iter().map(|&(n, x)| ("walk", vec![Val::i64(n), Val::i64(x)])).collect();
    check_runs(&src, &m, &runs);
}

/// A loop whose body calls: the kept part is the loop that runs zero
/// times, and the copy would hold the loop's test again. Cheap enough, but
/// nothing of the kept part is copied by default.
#[test]
fn fastpath_leaves_a_loop_entry_test_alone() {
    use crate::fastpath::Budget;
    use forge_interp::Val;
    let src = format!(
        "{FASTPATH_WORK}func @sum(i64, i64) -> i64 export {{
block0(v0: i64, v1: i64):
  v2 = iconst.i64 0
  jump block1(v2, v1)
block1(v3: i64, v4: i64):
  v5 = icmp ult v3, v0
  brif v5, block2, block3
block2:
  v6 = call @work(v4)
  v7 = iconst.i64 1
  v8 = iadd v3, v7
  jump block1(v8, v6)
block3:
  return v4
}}
"
    );
    assert!(!fastpath_within(&src, Budget { cost: 8, shared: 0 }).1);
    let (m, changed) = fastpath_within(&src, Budget { cost: 8, shared: 3 });
    assert!(changed);
    assert_has(&text(&m, "sum"), "call @sum.slow");
    let runs: Vec<(&str, Vec<Val>)> = [(0, 3), (1, 3), (5, 9)].iter().map(|&(n, x)| ("sum", vec![Val::i64(n), Val::i64(x)])).collect();
    check_runs(&src, &m, &runs);
}

/// Several ways into the rest: a selector says which, each hands over
/// what is live there in the parameters the others use for their own
/// values, and a block param of the entered block travels too.
#[test]
fn fastpath_shares_parameters_between_the_ways_in() {
    use forge_interp::Val;
    let src = format!(
        "{FASTPATH_WORK}func @pick(i64, i64, i64) -> i64 export {{
block0(v0: i64, v1: i64, v2: i64):
  v3 = iconst.i64 1
  v4 = iconst.i64 2
  v5 = iconst.i64 3
  v6 = imul v1, v2
  v7 = isub v1, v2
  v8 = bxor v1, v2
  v9 = icmp eq v0, v3
  brif v9, block2, block1
block1:
  v10 = icmp eq v0, v4
  brif v10, block3, block5
block5:
  v11 = icmp eq v0, v5
  brif v11, block4(v8), block6
block6:
  v12 = iconst.i64 4
  v13 = icmp eq v0, v12
  brif v13, block4(v6), block7
block7:
  return v7
block2:
  v14 = call @work(v6)
  return v14
block3:
  v15 = call @work(v7)
  v16 = iadd v15, v8
  return v16
block4(v17: i64):
  v18 = call @work(v17)
  v19 = iadd v18, v0
  return v19
}}
"
    );
    let (m, changed) = fastpath(&src, 64);
    assert!(changed);
    let (fast, slow) = (text(&m, "pick"), text(&m, "pick.slow"));
    assert_not(&fast, "call @work");
    assert_has(&slow, "switch");
    // v0 in place, two shared parameters, the selector: not six values.
    let sig = &m.decls.func(m.decls.func_by_name("pick.slow").unwrap()).sig;
    assert!(sig.params.len() <= 6, "{slow}");
    let runs: Vec<(&str, Vec<Val>)> = (0..6).map(|k| ("pick", vec![Val::i64(k), Val::i64(100 + k), Val::i64(7)])).collect();
    check_runs(&src, &m, &runs);
}

/// The address of a stack slot the kept part only computes, or hands to a
/// block of the rest, is computed by the copy: the kept part has no stack
/// slot. A kept block that reads the slot is not kept.
#[test]
fn fastpath_leaves_the_stack_slots_to_the_rest() {
    use forge_interp::Val;
    let src = format!(
        "decl @sink_mem(i64, i64) import nounwind\n{FASTPATH_WORK}func @addr(i64, i64) -> i64 export {{
  ss0 = slot 16 align 8
  ss1 = slot 16 align 8
block0(v0: i64, v1: i64):
  v2 = stack_addr ss0
  v3 = stack_addr ss1
  v4 = iconst.i64 2
  v5 = icmp ult v0, v4
  brif v5, block1, block2
block1:
  brif v0, block3(v2), block4
block2:
  v6 = iconst.i64 5
  v7 = icmp eq v0, v6
  brif v7, block3(v3), block4
block3(v8: i64): cold
  store v1, v8
  store v0, v8+8
  v9 = iconst.i64 16
  call @sink_mem(v8, v9)
  v10 = load.i64 v8
  v11 = call @work(v10)
  return v11
block4:
  v12 = iadd v0, v1
  return v12
}}
"
    );
    let (m, changed) = fastpath(&src, 64);
    assert!(changed);
    let (fast, slow) = (text(&m, "addr"), text(&m, "addr.slow"));
    assert_not(&fast, "slot");
    assert_has(&slow, "stack_addr");
    let runs: Vec<(&str, Vec<Val>)> = [0, 1, 3, 5, 9].iter().map(|&k| ("addr", vec![Val::i64(k), Val::i64(77)])).collect();
    check_runs(&src, &m, &runs);
    // A slot the way out itself goes through keeps the function whole.
    let kept = src.replace("block4:\n  v12 = iadd v0, v1", "block4:\n  store v1, v2\n  v13 = load.i64 v2\n  v12 = iadd v0, v13");
    assert!(!fastpath(&kept, 64).1);
}

const FASTPATH_CLEANUP: &str = "unwind\ndecl @__forge_test_throw(i64, i64) import\ndecl @sink_mem(i64, i64) import nounwind\ndecl @_Unwind_Resume(i64) import cold\n\
func @guard(i64, i64) -> i64 export {
  ss0 = slot 16 align 8
block0(v0: i64, v1: i64):
  v2 = iconst.i64 40
  v3 = iadd v1, v2
  brif v0, block1, block2
block1:
  return v3
block2:
  v4 = stack_addr ss0
  store v3, v4
  store v1, v4+8
  call @__forge_test_throw(v3, v1)
  invoke block3, unwind block4
block3:
  return v1
block4: cold
  v5 = landingpad
  v6 = iconst.i64 16
  call @sink_mem(v4, v6)
  call @_Unwind_Resume(v5)
  trap 1
}
";

/// A call of the rest that unwinds leaves through the copy's landing pad;
/// the kept part has no call and no pad.
#[test]
fn fastpath_takes_the_cleanup_with_the_rest() {
    use forge_interp::Val;
    let src = FASTPATH_CLEANUP;
    let (m, changed) = fastpath(src, 8);
    assert!(changed);
    let (fast, slow) = (text(&m, "guard"), text(&m, "guard.slow"));
    assert_not(&fast, "invoke");
    assert_not(&fast, "slot");
    assert_has(&slow, "landingpad");
    check_runs(src, &m, &[("guard", vec![Val::i64(1), Val::i64(2)]), ("guard", vec![Val::i64(0), Val::i64(2)])]);
}

/// The same shape with every pass verified, as `FORGE_VERIFY_EACH_PASS=1`:
/// the fast half drops its frame while the slow arm's `stack_addr ss0` and
/// `invoke` are already off its layout but still in its instructions, and
/// the verifier checks every instruction's slot. Each cleanup pass before
/// `compact` must leave a valid body, which is also what the output is
/// with `compact` disabled.
#[test]
fn fastpath_cleanup_verifies_after_every_pass() {
    let _verify = crate::TestVerifyEach::set(true);
    let (m, changed) = fastpath(FASTPATH_CLEANUP, 8);
    assert!(changed);
    assert_not(&text(&m, "guard"), "slot");
}

#[test]
fn fastpath_keeps_invoking_call_before_invoke() {
    use forge_interp::Val;
    let src = "unwind\ndecl @__forge_test_throw(i64, i64) import\n\
func @guard(i64, i64, i64) -> i64 export {
block0(v0: i64, v1: i64, v11: i64):
  v2 = iconst.i64 40
  v3 = iadd v0, v2
  v5 = iconst.i64 99
  brif v0, block1, block2
block1:
  brif v11, block3, block_ret
block2:
  brif v11, block4, block_ret
block_ret:
  v4 = iadd v1, v3
  return v4
block3:
  call @__forge_test_throw(v3, v3)
  invoke block5(v5), unwind block6(v3)
block4:
  call @__forge_test_throw(v1, v0)
  invoke block5(v3), unwind block6(v1)
block5(v6: i64):
  v7 = iadd v6, v3
  return v7
block6(v8: i64): cold
  v9 = landingpad
  v10 = iadd v8, v9
  return v10
}
";
    let (m, changed) = fastpath(src, 16);
    assert!(changed);
    check_runs(
        src,
        &m,
        &[
            ("guard", vec![Val::i64(0), Val::i64(1), Val::i64(0)]),
            ("guard", vec![Val::i64(1), Val::i64(0), Val::i64(1)]),
            ("guard", vec![Val::i64(0), Val::i64(1), Val::i64(1)]),
            ("guard", vec![Val::i64(1), Val::i64(1), Val::i64(1)]),
        ],
    );
}

/// Nothing to keep: every way out calls, or the entry does.
#[test]
fn fastpath_leaves_a_function_without_a_free_way_out() {
    let src = format!(
        "{FASTPATH_WORK}func @all(i64, i64) -> i64 export {{
block0(v0: i64, v1: i64):
  brif v0, block1, block2
block1:
  v2 = call @work(v1)
  return v2
block2:
  v3 = call @work(v0)
  return v3
}}
func @first(i64) -> i64 export {{
block0(v0: i64):
  v1 = call @work(v0)
  brif v1, block1, block2
block1:
  return v0
block2:
  return v1
}}
"
    );
    assert!(!fastpath(&src, 64).1);
}

/// `checked_add` tests `add_with_overflow` and then adds unchecked: the
/// sum below the check is the check's own value (one `adds`), and so for a
/// difference and a product. A sum the check does not dominate stays.
#[test]
fn cse_takes_the_value_of_the_overflow_check_above() {
    use forge_interp::Val;
    let src = "func @f(i64, i64) -> i64 export {
block0(v0: i64, v1: i64):
  v2, v3 = uadd_overflow v0, v1
  brif v3, block1, block2
block1:
  v4 = iconst.i64 -1
  return v4
block2:
  v5 = iadd v1, v0
  v6, v7 = usub_overflow v5, v1
  brif v7, block1, block3
block3:
  v8 = isub v5, v1
  v9, v10 = smul_overflow v8, v1
  brif v10, block1, block4
block4:
  v11 = imul v1, v8
  v12 = isub v1, v5
  v13 = iadd v11, v12
  return v13
}
func @g(i64, i64) -> i64 export {
block0(v0: i64, v1: i64):
  brif v0, block1, block2
block1:
  v2, v3 = uadd_overflow v0, v1
  v4 = uext.i64 v3
  return v4
block2:
  v5 = iadd v0, v1
  return v5
}
";
    let m = passes(src, &["cse", "dce"]);
    let t = text(&m, "f");
    assert_not(&t, "iadd v1, v0");
    assert_not(&t, "= isub v5, v1");
    assert_not(&t, "imul");
    // Not the difference the other way round.
    assert_has(&t, "isub v1,");
    assert_has(&text(&m, "g"), "iadd v0, v1");
    let big = u64::MAX as i64;
    let runs: Vec<(&str, Vec<Val>)> = [(3, 4), (big, 2), (0, 0), (5, big), (-7, 9)].iter().flat_map(|&(a, b)| [("f", vec![Val::i64(a), Val::i64(b)]), ("g", vec![Val::i64(a), Val::i64(b)])]).collect();
    check_runs(src, &m, &runs);
}

/// `&s[len - 4..]` tests its start against `len`: `len - 4 > len` only
/// when the subtraction wraps, `len < 4`, and a test of `len` above
/// decides that. The wrap test of a sum stays as it is.
#[test]
fn a_difference_above_its_minuend_is_a_wrap_test() {
    use forge_interp::Val;
    let src = "func @tail(i64) -> i64 export {
block0(v0: i64):
  v1 = iconst.i64 4
  v2 = icmp ult v0, v1
  brif v2, block1, block2
block1:
  return v1
block2:
  v3 = iconst.i64 -4
  v4 = iadd v0, v3
  v5 = icmp ugt v4, v0
  brif v5, block3, block4
block3: cold
  trap 2
block4:
  v6 = icmp ule v4, v0
  v7 = uext.i64 v6
  v8 = iadd v4, v7
  return v8
}
func @raw(i64, i32) -> i64 export {
block0(v0: i64, v1: i32):
  v2 = iconst.i64 -9
  v3 = iadd v0, v2
  v4 = icmp ult v0, v3
  v5 = icmp uge v0, v3
  v6 = iconst.i32 -1
  v7 = iadd v1, v6
  v8 = icmp ule v7, v1
  v9 = iconst.i64 9
  v10 = iadd v0, v9
  v11 = icmp ult v10, v0
  v12 = uext.i64 v4
  v13 = uext.i64 v5
  v14 = uext.i64 v8
  v15 = uext.i64 v11
  v16 = iconst.i64 10
  v17 = imul v12, v16
  v18 = iadd v17, v13
  v19 = imul v18, v16
  v20 = iadd v19, v14
  v21 = imul v20, v16
  v22 = iadd v21, v15
  return v22
}
";
    let m = passes(src, &["instcombine", "cse", "dce", "cfg_simplify"]);
    let t = text(&m, "tail");
    assert_not(&t, "trap");
    assert_not(&t, "icmp ugt");
    let t = text(&m, "raw");
    assert_has(&t, "icmp ult v0, ");
    assert_has(&t, "icmp uge v0, ");
    // `v1 - 1 <= v1` unless `v1` is 0.
    assert_has(&t, "icmp ne v1, ");
    // The wrap test of the sum is kept.
    assert_has(&t, "icmp ugt v0, v10");
    let big = u64::MAX as i64;
    let mut runs: Vec<(&str, Vec<Val>)> = [0, 3, 4, 5, 8, 9, 10, big, big - 8, big - 9].iter().map(|&x| ("tail", vec![Val::i64(x)])).collect();
    for x in [0, 8, 9, 10, big - 8, big - 9, big] {
        for y in [0, 1, -1] {
            runs.push(("raw", vec![Val::i64(x), Val::i32(y)]));
        }
    }
    check_runs(src, &m, &runs);
}

/// Under the branch that decides a compare, what is computed from it is a
/// constant too: `cse` folds the operations its own facts made constant
/// (no `instcombine` follows it in the late pipeline).
#[test]
fn cse_folds_what_its_facts_made_constant() {
    use forge_interp::Val;
    let src = "func @f(i64, i64) -> i64 export {
block0(v0: i64, v1: i64):
  v2 = iconst.i64 0
  v3 = icmp eq v0, v2
  brif v3, block1, block2
block1:
  v4 = icmp eq v0, v2
  v5 = iconst.i8 1
  v6 = bxor v4, v5
  v7 = uext.i64 v6
  v8 = iadd v7, v1
  v9 = icmp ne v6, v5
  v10 = uext.i64 v9
  v11 = iadd v8, v10
  return v11
block2:
  return v1
}
";
    let m = passes(src, &["cse", "dce"]);
    let t = text(&m, "f");
    assert_not(&t, "bxor");
    assert_not(&t, "uext");
    assert_eq!(count(&t, "icmp"), 1, "{t}");
    check_runs(src, &m, &[("f", vec![Val::i64(0), Val::i64(5)]), ("f", vec![Val::i64(3), Val::i64(5)])]);
}

/// `&data[16..][..16]` after `data.len() >= 256`: the length left by the
/// first slice is `len - 16`, and its check against 16 is decided by the
/// range of `len`. A range that the subtraction wraps decides nothing. The
/// constant may be either operand of the `iadd`: a loop's length is a
/// block parameter numbered after it, and stays second.
#[test]
fn cse_carries_a_range_through_an_added_constant() {
    use forge_interp::Val;
    let src = |least: u64, cc: &str, bound: u64, sum: &str| {
        format!(
            "func @f(i64, i64) -> i64 export {{
block0(v10: i64, v1: i64):
  v4 = iconst.i64 -16
  jump block4(v10)
block4(v0: i64):
  v2 = iconst.i64 {least}
  v3 = icmp uge v0, v2
  brif v3, block1, block3
block1:
  v5 = iadd {sum}
  v6 = iconst.i64 {bound}
  v7 = icmp {cc} v5, v6
  brif v7, block2, block3
block2:
  v8 = iadd v1, v5
  return v8
block3:
  return v1
}}
"
        )
    };
    let runs = |m: &Module, src: &str| {
        let args = [0u64, 7, 8, 15, 16, 17, 31, 32, 33, 255, 256, 257, 271, 272, u64::MAX - 15, u64::MAX];
        let runs: Vec<_> = args.iter().map(|&a| ("f", vec![Val::u64(a), Val::u64(5)])).collect();
        check_runs(src, m, &runs);
    };
    // Decided: `len >= 256` leaves `len - 16` in `[240, MAX - 16]`.
    for sum in ["v0, v4", "v4, v0"] {
        for (cc, bound, taken) in [("ult", 16, false), ("uge", 16, true), ("ult", 240, false), ("uge", 240, true), ("ule", u64::MAX - 16, true), ("eq", 3, false)] {
            let src = src(256, cc, bound, sum);
            let m = passes(&src, &["cse", "cfg_simplify", "dce"]);
            let t = text(&m, "f");
            assert_eq!(count(&t, "icmp"), 1, "{cc} {bound} ({sum}):\n{t}");
            assert_eq!(has(&t, "iadd v1, "), taken, "{cc} {bound} ({sum}):\n{t}");
            runs(&m, &src);
        }
    }
    // Not decided: the range reaches either side of the bound, or `len`
    // below 16 wraps `len - 16` around to the top.
    for sum in ["v0, v4", "v4, v0"] {
        for (least, cc, bound) in [(256, "ult", 241), (256, "uge", 241), (256, "ugt", u64::MAX - 17), (8, "ult", 16), (8, "uge", 16), (0, "ult", 16), (16, "ult", 1), (16, "eq", 0)] {
            let src = src(least, cc, bound, sum);
            let m = passes(&src, &["cse", "cfg_simplify", "dce"]);
            let t = text(&m, "f");
            assert_eq!(count(&t, "icmp"), 2, "{least} {cc} {bound} ({sum}):\n{t}");
            runs(&m, &src);
        }
    }
}

/// More parameters than registers: the copy only gets the ones the rest
/// reads, and those are plain values there (a by-reference pointer keeps
/// no promise about parameters that stayed behind); a struct-return
/// pointer stays one.
#[test]
fn fastpath_trims_the_parameters_the_rest_does_not_read() {
    let src = format!(
        "{FASTPATH_WORK}func @many(i64 sret, i64 byref, i64, i64, i64, i64, i64, i64, i64, i64) export {{
block0(v0: i64, v1: i64, v2: i64, v3: i64, v4: i64, v5: i64, v6: i64, v7: i64, v8: i64, v9: i64):
  v10 = iadd v2, v3
  v11 = iadd v10, v4
  v12 = iadd v11, v5
  v13 = iadd v12, v6
  v14 = iadd v13, v7
  brif v8, block1, block2
block1:
  store v14, v0
  return
block2:
  v15 = load.i64 v1
  v16 = call @work(v15)
  v17 = iadd v16, v9
  store v17, v0
  return
}}
"
    );
    let (m, changed) = fastpath(&src, 8);
    assert!(changed);
    assert_not(&text(&m, "many"), "call @work");
    let sig = &m.decls.func(m.decls.func_by_name("many.slow").unwrap()).sig;
    let purposes: Vec<_> = sig.params.iter().map(|p| p.purpose).collect();
    assert_eq!(purposes, [forge_ir::ArgPurpose::StructReturn, forge_ir::ArgPurpose::Normal, forge_ir::ArgPurpose::Normal], "{sig:?}");
}

/// Trivial empty-input guards (`if len == 0 { return; }`, `if len < 2 { return false; }`,
/// `post.clear(); if len == 0 { return post; }`) before a non-cold body must not
/// banish the hot body into a distant `.slow` symbol; machine-level shrink-wrapping
/// already keeps the early return frameless in place.
#[test]
fn fastpath_skips_trivial_empty_guards_with_non_cold_body() {
    let void_guard = format!(
        "{FASTPATH_WORK}func @void_guard(i64, i64) export {{
block0(v0: i64, v1: i64):
  brif v0, block1, block2
block1:
  v2 = call @work(v1)
  v3 = call @work(v2)
  return
block2:
  return
}}
"
    );
    assert!(!fastpath(&void_guard, 8).1, "void early return guard must not split");

    let const_guard = format!(
        "{FASTPATH_WORK}func @const_guard(i64, i64) -> i8 export {{
block0(v0: i64, v1: i64):
  v2 = iconst.i64 2
  v3 = icmp ult v0, v2
  brif v3, block2, block1
block1:
  v4 = call @work(v1)
  v5 = icmp ne v4, v0
  return v5
block2:
  v6 = iconst.i8 0
  return v6
}}
"
    );
    assert!(!fastpath(&const_guard, 8).1, "constant early return guard must not split");

    let param_guard = format!(
        "{FASTPATH_WORK}func @param_guard(i64, i64) -> i64 export {{
block0(v0: i64, v1: i64):
  brif v0, block1, block2
block1:
  v2 = call @work(v1)
  v3 = iadd v2, v0
  return v3
block2:
  return v1
}}
"
    );
    assert!(!fastpath(&param_guard, 8).1, "unmodified param early return guard must not split");

    // `reverse_postorder_in`-like sret empty guard: clears `post.len` in entry,
    // copies unchanged `post` fields to `sret` when empty, otherwise runs a loop.
    let sret_loop_guard = format!(
        "{FASTPATH_WORK}func @rpo_like(i64 sret, i64, i64) export {{
block0(sret: i64, f_len: i64, post: i64):
  z = iconst.i64 0
  store z, post+16
  brif f_len, block_loop(z), block_ret
block_ret:
  p = load.i64 post
  c = load.i64 post+8
  store p, sret
  store c, sret+8
  store z, sret+16
  return
block_loop(i: i64):
  w = call @work(i)
  store w, post
  one = iconst.i64 1
  ni = iadd i, one
  cond = icmp ult ni, f_len
  brif cond, block_loop(ni), block_done
block_done:
  p2 = load.i64 post
  c2 = load.i64 post+8
  store p2, sret
  store c2, sret+8
  store f_len, sret+16
  return
}}
"
    );
    assert!(!fastpath(&sret_loop_guard, 8).1, "sret empty guard before loop body must not split");
}

/// Genuine fast-path/slow-path patterns still split: cold slow paths (like
/// `Vec::push`'s `grow_one`), fast paths that mutate memory, and fast paths
/// that load/compute a real result (like `HashMap::get`).
#[test]
fn fastpath_preserves_real_fastpaths_and_cold_slowpaths() {
    // 1. Vec::push-like: fast path stores element & updates len; slow path is cold.
    let vec_push = "decl @grow_one(i64) import cold\n\
func @push(i64, i64) export {
block0(v: i64, x: i64):
  len = load.i64 v+16
  cap = load.i64 v+8
  full = icmp eq len, cap
  brif full, block_grow, block_fast
block_grow: cold
  call @grow_one(v)
  return
block_fast:
  ptr = load.i64 v
  three = iconst.i64 3
  off = ishl len, three
  dst = iadd ptr, off
  store x, dst
  one = iconst.i64 1
  nlen = iadd len, one
  store nlen, v+16
  return
}
";
    assert!(fastpath(vec_push, 8).1, "Vec::push-like function must still split");

    // 2. Non-cold slow path where fast path stores to non-sret memory.
    let mutating_fast = format!(
        "{FASTPATH_WORK}func @mut_fast(i64, i64) export {{
block0(p: i64, x: i64):
  brif x, block_fast, block_slow
block_fast:
  store x, p
  return
block_slow:
  r = call @work(x)
  store r, p
  return
}}
"
    );
    assert!(fastpath(&mutating_fast, 8).1, "mutating fast path must still split");

    // 3. Non-cold slow path where fast path loads and returns a value from memory.
    let lookup_hit = format!(
        "{FASTPATH_WORK}func @cache_hit(i64, i64) -> i64 export {{
block0(p: i64, hit: i64):
  brif hit, block_hit, block_miss
block_hit:
  val = load.i64 p
  return val
block_miss:
  r = call @work(p)
  return r
}}
"
    );
    assert!(fastpath(&lookup_hit, 8).1, "memory-loading fast path must still split");

    // 4. Cold target with trivial early return still splits.
    let cold_target = "decl @cold_err(i64) import cold\n\
func @check_cold(i64) export {
block0(v0: i64):
  brif v0, block_err, block_ok
block_ok:
  return
block_err: cold
  call @cold_err(v0)
  return
}
";
    assert!(fastpath(cold_target, 8).1, "cold slow target must still split");
}

/// Targets and functions where machine-level shrink-wrapping is off (Windows
/// x64/ARM64, stack-protector functions, and `FORGE_NO_SHRINK_WRAP=1`) must
/// retain `.slow` outlining for trivial early-exit guards, while Unix
/// AArch64/x86-64 keep gating them.
#[test]
fn fastpath_trivial_guard_gate_respects_target_and_stack_protector() {
    let void_guard = "\
decl @work(i64) -> i64 import
func @void_guard(i64, i64) export {
block0(v0: i64, v1: i64):
  brif v0, block1, block2
block1:
  v2 = call @work(v1)
  v3 = call @work(v2)
  return
block2:
  return
}
";
    for unix_triple in [
        "aarch64-apple-darwin",
        "aarch64-unknown-linux-gnu",
        "x86_64-unknown-linux-gnu",
        "x86_64-apple-darwin",
    ] {
        let mut m = parse(void_guard);
        optimize_module_hooked_for_target(&mut m, OptLevel::O2, None, unix_triple, crate::InlinePolicy::Default);
        assert!(m.decls.func_by_name("void_guard.slow").is_none(), "{unix_triple}: void_guard must be gated when shrink-wrap is active");
    }
    for win_triple in [
        "x86_64-pc-windows-msvc",
        "x86_64-pc-windows-gnu",
        "aarch64-pc-windows-msvc",
    ] {
        let mut m = parse(void_guard);
        optimize_module_hooked_for_target(&mut m, OptLevel::O2, None, win_triple, crate::InlinePolicy::Default);
        assert!(m.decls.func_by_name("void_guard.slow").is_some(), "{win_triple}: void_guard must still split when shrink-wrap is off");
    }

    // Stack-protector functions disable shrink-wrapping, so trivial early-exit
    // guards still split even on Unix targets.
    let protected_all = "\
decl @work(i64) -> i64 import
func @void_guard_ssp_all(i64, i64) export {
  stack_protector all
block0(v0: i64, v1: i64):
  brif v0, block1, block2
block1:
  v2 = call @work(v1)
  v3 = call @work(v2)
  return
block2:
  return
}
";
    let mut m = parse(protected_all);
    optimize_module_hooked_for_target(&mut m, OptLevel::O2, None, "aarch64-apple-darwin", crate::InlinePolicy::Default);
    assert!(m.decls.func_by_name("void_guard_ssp_all.slow").is_some(), "stack_protector all must still split");

    let protected_strong = "\
decl @work(i64) -> i64 import
func @void_guard_ssp_strong(i64, i64) export {
  stack_protector strong
  ss0 = slot 16 align 8
block0(v0: i64, v1: i64):
  brif v0, block1, block2
block1:
  p = stack_addr ss0
  v2 = call @work(p)
  v3 = call @work(v2)
  return
block2:
  return
}
";
    let mut m = parse(protected_strong);
    optimize_module_hooked_for_target(&mut m, OptLevel::O2, None, "x86_64-unknown-linux-gnu", crate::InlinePolicy::Default);
    assert!(m.decls.func_by_name("void_guard_ssp_strong.slow").is_some(), "stack_protector strong with slot must still split");
}

#[test]
fn fastpath_trivial_guard_gate_respects_no_shrink_wrap_env() {
    const NAME: &str = "FORGE_NO_SHRINK_WRAP";
    if std::env::var_os("FORGE_FASTPATH_SW_EXPECT").is_none() {
        for (val, expect_split) in [("1", true), ("0", false)] {
            let out = std::process::Command::new(std::env::current_exe().unwrap())
                .args(["--exact", "tests_ir::fastpath_trivial_guard_gate_respects_no_shrink_wrap_env"])
                .env(NAME, val)
                .env("FORGE_FASTPATH_SW_EXPECT", if expect_split { "1" } else { "0" })
                .output()
                .unwrap();
            assert!(out.status.success() && String::from_utf8_lossy(&out.stdout).contains("1 passed"), "{val:?}: {out:?}");
        }
        return;
    }
    let expect_split = std::env::var("FORGE_FASTPATH_SW_EXPECT").as_deref() == Ok("1");
    assert_eq!(crate::fastpath::shrink_wrap_env_enabled(), !expect_split);
    let void_guard = "\
decl @work(i64) -> i64 import
func @void_guard(i64, i64) export {
block0(v0: i64, v1: i64):
  brif v0, block1, block2
block1:
  v2 = call @work(v1)
  v3 = call @work(v2)
  return
block2:
  return
}
";
    for triple in ["aarch64-apple-darwin", "x86_64-unknown-linux-gnu"] {
        let mut m = parse(void_guard);
        optimize_module_hooked_for_target(&mut m, OptLevel::O2, None, triple, crate::InlinePolicy::Default);
        assert_eq!(
            m.decls.func_by_name("void_guard.slow").is_some(),
            expect_split,
            "{triple}: expect_split={expect_split}"
        );
    }
}

#[test]
fn inline_byval_callee_modifies_only_its_copy() {
    let src = "
func @change(i64 byval 24 8, i64) -> i64 local {
block0(copy: i64, original: i64):
  ten = iconst.i64 10
  store ten, copy+16
  observed = load.i64 original+16
  return observed
}
func @test(i64) -> i64 export {
  ss0 = slot 24 align 8
block0(x: i64):
  object = stack_addr ss0
  store x, object+16
  result = call @change(object, object)
  return result
}";
    let m = opt(src, OptLevel::O2, &[("test", vec![Val::i64(37)])]);
    assert_not(&text(&m, "test"), "call @change");
}

#[test]
fn slice_compare_tests_first_byte_only_for_nonempty_prefix() {
    let src = r#"
decl @memcmp(i64, i64, i64) -> i32 import nounwind
func @compare(i64, i64, i64, i64) -> i32 export {
  ss0 = slot 8 align 8
  ss1 = slot 8 align 8
block0(v0: i64, v1: i64, v2: i64, v3: i64):
  v4 = stack_addr ss0
  v5 = stack_addr ss1
  store v0, v4
  store v1, v5
  v6 = icmp ult v2, v3
  v7 = select v6, v2, v3
  v8 = call @memcmp(v4, v5, v7)
  return v8
}
"#;
    let m = passes(src, &["slice_cmp"]);
    let t = text(&m, "compare");
    assert_has(&t, "brif v7");
    assert_eq!(count(&t, "load.i8"), 2);
    let mut runs = Vec::new();
    for (a, b) in [(0xff, 0), (0, 0xff), (0xff00, 0x0100), (0x1234, 0x1234)] {
        for (n, k) in [(0, 8), (8, 0), (1, 8), (8, 2), (8, 8)] {
            runs.push(("compare", vec![Val::u64(a), Val::u64(b), Val::u64(n), Val::u64(k)]));
        }
    }
    check_runs(src, &m, &runs);
}

#[test]
fn slice_order_uses_the_length_tie_break_only_on_equal_prefixes() {
    let src = r#"
decl @memcmp(i64, i64, i64) -> i32 import nounwind
func @order(i64, i64, i64, i64) -> i64 export {
  ss0 = slot 8 align 8
  ss1 = slot 8 align 8
block0(a: i64, b: i64, n: i64, k: i64):
  left = stack_addr ss0
  right = stack_addr ss1
  store a, left
  store b, right
  diff = isub n, k
  len = umin n, k
  raw = call @memcmp(left, right, len)
  wide = sext.i64 raw
  order = select wide, wide, diff
  return order
}"#;
    let mut runs = Vec::new();
    for (a, b) in [(0, 255), (255, 0), (0xaa55, 0x1155), (0xcafe, 0xcafe)] {
        for (n, k) in [(0, 0), (0, 8), (8, 0), (1, 8), (8, 2), (8, 8)] {
            runs.push(("order", vec![Val::u64(a), Val::u64(b), Val::u64(n), Val::u64(k)]));
        }
    }
    let live = src.replace("return order", "both = bxor wide, order\n  return both");
    for (source, folded) in [(src, true), (live.as_str(), false)] {
        let m = passes(source, &["slice_cmp"]);
        check_runs(source, &m, &runs);
        let f = m.body(m.decls.func_by_name("order").unwrap()).unwrap();
        let block_with = |op: &str| f.layout_insts().find(|&(_, i)| f.inst(i).opcode_name() == op).unwrap().0;
        assert_eq!(block_with("call") == block_with("select"), folded);
    }
}

#[test]
fn slice_order_compares_short_prefixes_without_memcmp_at_o3() {
    let src = r#"
decl @memcmp(i64, i64, i64) -> i32 import nounwind
func @order(i64, i64, i64, i64, i64, i64, i64, i64) -> i64 export {
  ss0 = slot 24 align 8
  ss1 = slot 24 align 8
block0(a0: i64, a1: i64, a2: i64, b0: i64, b1: i64, b2: i64, n: i64, k: i64):
  left = stack_addr ss0
  right = stack_addr ss1
  store a0, left
  store a1, left+8
  store a2, left+16
  store b0, right
  store b1, right+8
  store b2, right+16
  diff = isub n, k
  len = umin n, k
  raw = call @memcmp(left, right, len)
  wide = sext.i64 raw
  order = select wide, wide, diff
  zero = iconst.i64 0
  neg = icmp slt order, zero
  pos = icmp sgt order, zero
  neg64 = uext.i64 neg
  pos64 = uext.i64 pos
  result = isub pos64, neg64
  return result
}"#;
    let m = passes_at(src, &["slice_cmp"], OptLevel::O3);
    let t = text(&m, "order");
    assert_eq!(count(&t, "call @memcmp"), 1);
    assert_has(&t, "bswap");
    let words = |bytes: &[u8; 24]| [0, 8, 16].map(|o| u64::from_le_bytes(bytes[o..o + 8].try_into().unwrap()));
    let base: [u8; 24] = std::array::from_fn(|i| 0x40 + i as u8);
    let mut runs = Vec::new();
    for at in [None, Some(0), Some(2), Some(3), Some(5), Some(7), Some(8), Some(11), Some(15), Some(16), Some(20)] {
        for delta in [1u8, 0xff] {
            let mut other = base;
            if let Some(at) = at {
                other[at] = other[at].wrapping_add(delta);
            }
            let [a, b] = [words(&base), words(&other)];
            for (n, k) in [(0, 0), (1, 1), (3, 3), (4, 4), (5, 9), (7, 7), (8, 8), (9, 8), (12, 12), (15, 16), (16, 16), (17, 17), (24, 20)] {
                let mut args: Vec<Val> = a.iter().chain(&b).map(|&w| Val::u64(w)).collect();
                args.extend([Val::u64(n), Val::u64(k)]);
                runs.push(("order", args));
            }
        }
    }
    check_runs(src, &m, &runs);
    // O2 keeps the call on the fallback path.
    assert_not(&text(&passes(src, &["slice_cmp"]), "order"), "bswap");
}

#[test]
fn slice_compare_keeps_the_call_when_a_use_reads_the_result() {
    // The short-prefix expansion stands for memcmp's sign only: it may
    // replace the call (or the select that consumes it) only where every
    // use reads the result as a sign. An addition reads the value.
    let src = r#"
decl @memcmp(i64, i64, i64) -> i32 import nounwind
func @exact(i64, i64, i64, i64) -> i32 export {
  ss0 = slot 8 align 8
  ss1 = slot 8 align 8
block0(a: i64, b: i64, n: i64, k: i64):
  left = stack_addr ss0
  right = stack_addr ss1
  store a, left
  store b, right
  len = umin n, k
  raw = call @memcmp(left, right, len)
  one = iconst.i32 1
  bumped = iadd raw, one
  return bumped
}
func @tie(i64, i64, i64, i64) -> i64 export {
  ss0 = slot 8 align 8
  ss1 = slot 8 align 8
block0(a: i64, b: i64, n: i64, k: i64):
  left = stack_addr ss0
  right = stack_addr ss1
  store a, left
  store b, right
  len = umin n, k
  raw = call @memcmp(left, right, len)
  wide = sext.i64 raw
  diff = isub n, k
  order = select wide, wide, diff
  one = iconst.i64 1
  bumped = iadd order, one
  return bumped
}
"#;
    let m = passes_at(src, &["slice_cmp"], OptLevel::O3);
    assert_has(&text(&m, "exact"), "call @memcmp");
    assert_has(&text(&m, "tie"), "call @memcmp");
    let mut runs = Vec::new();
    for (a, b) in [(0x0200u64, 0u64), (0u64, 0x0200), (0xff01, 0x01ff), (0x1234, 0x1234)] {
        for (n, k) in [(8, 8), (2, 8), (0, 0)] {
            let args = vec![Val::u64(a), Val::u64(b), Val::u64(n), Val::u64(k)];
            runs.push(("exact", args.clone()));
            runs.push(("tie", args));
        }
    }
    check_runs(src, &m, &runs);
}

#[test]
fn cross_crate_scan_inlines_a_predicate_on_a_borrowed_key() {
    let scan = r#"
decl @matches(i64, i64) -> i8 import
func @scan(i64, i64, i64) -> i8 export {
  pre_opt 0
block0(v0: i64, v1: i64, v2: i64):
  jump block1(v1)
block1(v3: i64):
  v4 = call @matches(v0, v3)
  brif v4, block3, block2
block2:
  v5 = iconst.i64 32
  v6 = iadd v3, v5
  v7 = icmp ne v6, v2
  brif v7, block1(v6), block3
block3:
  return v4
}
func @preloaded(i64, i64, i64) -> i8 export {
  pre_opt 0
block0(key_addr: i64, start: i64, end: i64):
  key = load.i64 key_addr
  jump block1(start)
block1(element: i64):
  found = call @matches(key, element)
  brif found, block2, block3
block3:
  step = iconst.i64 32
  next = iadd element, step
  more = icmp ne next, end
  brif more, block1(next), block2
block2:
  return found
}
func @varying(i64, i64) -> i8 export {
  pre_opt 0
block0(start: i64, end: i64):
  jump block1(start)
block1(element: i64):
  key = load.i64 element
  found = call @matches(key, element)
  brif found, block2, block3
block3:
  step = iconst.i64 32
  next = iadd element, step
  more = icmp ne next, end
  brif more, block1(next), block2
block2:
  return found
}
func @predicate_address() -> i64 export {
block0:
  v0 = symbol_addr @matches
  return v0
}
func @once(i64, i64) -> i8 export {
  pre_opt 0
block0(v0: i64, v1: i64):
  v2 = call @matches(v0, v1)
  return v2
}
"#;
    let predicate = r#"
func @matches(i64, i64) -> i8 hidden {
  pre_opt 0
  ro_args 0 32 1 32
block0(v0: i64, v1: i64):
  v2 = load.i64 v0
  v3 = load.i64 v1
  v4 = bxor v2, v3
  v5 = load.i64 v0+8
  v6 = load.i64 v1+8
  v7 = bxor v5, v6
  v8 = bor v4, v7
  v9 = load.i64 v0+16
  v10 = load.i64 v1+16
  v11 = bxor v9, v10
  v12 = bor v8, v11
  v13 = iconst.i64 0
  v14 = icmp eq v12, v13
  return v14
}
"#;
    let mut m = forge_ir::merge_modules(vec![parse(scan), parse(predicate)]);
    m.decls.whole_program = true;
    optimize_module(&mut m, OptLevel::O2);
    verify_module(&m).unwrap();
    assert_not(&whole(&m, "scan"), "call @matches");
    assert_not(&whole(&m, "preloaded"), "call @matches");
    assert_has(&whole(&m, "varying"), "call @matches");
    assert_has(&whole(&m, "once"), "call @matches");
}

#[test]
fn opposite_constant_offsets_cancel_across_subtraction() {
    let src = r#"
func @remaining(i8, i8) -> i8 export {
block0(x: i8, index: i8):
  one = iconst.i8 1
  end = iadd x, one
  count = isub end, index
  result = isub count, one
  return result
}
func @offset_index(i8, i8) -> i8 export {
block0(x: i8, index: i8):
  one = iconst.i8 1
  next = iadd index, one
  count = isub x, next
  result = iadd count, one
  return result
}"#;
    let runs: Vec<_> = ["remaining", "offset_index"].into_iter()
        .flat_map(|f| [(0, 0), (0, 255), (255, 0), (128, 127), (17, 29)].map(|(x, y)| (f, vec![Val::i8(x as i8), Val::i8(y as i8)])))
        .collect();
    let m = opt(src, OptLevel::O2, &runs);
    for f in ["remaining", "offset_index"] {
        let ir = text(&m, f);
        assert_eq!(count(&ir, "isub"), 1, "{ir}");
        assert_not(&ir, "iadd");
    }
}

#[test]
fn short_record_shifts_preserve_overlapping_bytes() {
    // Read every word after sliding in each direction. Counts one through four
    // share inline copies. Zero, longer and wrapping counts use memmove.
    let init: String = (0..32).map(|n| format!(
        "  word{n} = iconst.i64 {}\n  store word{n}, base+{}\n", (n + 1) * 0x0102_0304_0506i64, n * 8
    )).collect();
    for (bytes, scale, factor) in [(16u64, "ishl", 4), (24, "imul", 24), (32, "ishl", 5)] {
        for step in [-1, 1, 2] {
            let src = format!("
func @shift(i64, i64, i64) -> i64 export {{
  ss0 = slot 256 align 16
block0(index: i64, count: i64, read: i64):
  base = stack_addr ss0
{init}  step = iconst.i64 {step}
  next = iadd index, step
  factor = iconst.i64 {factor}
  from = {scale} index, factor
  to = {scale} next, factor
  source = iadd base, from
  dest = iadd to, base
  len = {scale} count, factor
  memmove dest, source, len
  probe = iadd base, read
  word = load.i64 probe
  return word
}}");
            let m = passes(&src, &["small_copy"]);
            let f = m.body(m.decls.func_by_name("shift").unwrap()).unwrap();
            let cases: Vec<_> = f.switches.iter().flat_map(|t| t.cases.iter().map(|entry| entry.0)).collect();
            let expected: &[u64] = if step == 2 { &[] } else { &[1, 2, 3, 4] };
            assert_eq!(cases, expected);
            let mut runs = Vec::new();
            let wrap = 1u64 << (64 - bytes.trailing_zeros());
            for count in [0u64, 1, 2, 3, 4, 5, wrap, wrap + 1] {
                for offset in (0..256).step_by(8) {
                    runs.push(("shift", vec![Val::u64(1), Val::u64(count), Val::u64(offset)]));
                }
            }
            check_runs(&src, &m, &runs);
        }
    }
}

#[test]
fn slice_order_branches_directly_on_unequal_unsigned_bytes() {
    let src = r#"
decl @memcmp(i64, i64, i64) -> i32 import nounwind
func @compare(i64, i64, i64, i64) -> i64 export {
  ss0 = slot 8 align 8
  ss1 = slot 8 align 8
block0(a: i64, b: i64, n: i64, k: i64):
  left = stack_addr ss0
  right = stack_addr ss1
  store a, left
  store b, right
  diff = isub n, k
  len = umin n, k
  zero = iconst.i64 0
  raw = call @memcmp(left, right, len)
  wide = sext.i64 raw
  order = select wide, wide, diff
  pos = icmp slt zero, order
  neg = icmp sgt zero, order
  tag = isub pos, neg
  switch tag, block3 [255: block1(a), 0: block2, 1: block1(b)]
block1(v: i64):
  return v
block2:
  return zero
block3:
  trap 1
}"#;
    let mut runs = Vec::new();
    for (a, b) in [(0, 255), (255, 0), (0xaa55, 0x1155), (0xcafe, 0xcafe)] {
        for (n, k) in [(0, 0), (0, 8), (8, 0), (1, 8), (8, 2), (8, 8)] {
            runs.push(("compare", vec![Val::u64(a), Val::u64(b), Val::u64(n), Val::u64(k)]));
        }
    }
    let live = src.replace("block1(a)", "block1(order)");
    let reversed = src.replace("zero, order", "order, zero");
    for (source, direct) in [(src, true), (reversed.as_str(), true), (live.as_str(), false)] {
        let m = passes(source, &["slice_cmp"]);
        assert_eq!(text(&m, "compare").contains("icmp ult"), direct);
        check_runs(source, &m, &runs);
    }
}

#[test]
fn record_shift_indices_wrap_when_decomposing_a_stack_address() {
    // The index crosses i64::MAX when its stack offset is included.
    // Subtract the scaled index from the base so the move stays in the slot.
    let src = r#"
func @shift(i64) -> i64 export {
  ss0 = slot 64 align 16
block0(count: i64):
  buf = stack_addr ss0
  addr = stack_addr ss0+8
  max = iconst.i64 9223372036854775807
  index = iadd addr, max
  one = iconst.i64 1
  next = iadd index, one
  bits = iconst.i64 4
  from = ishl index, bits
  to = ishl next, bits
  base = isub buf, from
  source = iadd base, from
  dest = iadd base, to
  len = ishl count, bits
  value = iconst.i64 37
  zero = iconst.i64 0
  store value, buf
  store zero, buf+8
  store zero, buf+16
  memmove dest, source, len
  probe = load.i64 buf+16
  return probe
}"#;
    let m = passes(src, &["small_copy"]);
    assert_has(&text(&m, "shift"), "switch");
    check_runs(src, &m, &[("shift", vec![Val::u64(0)]), ("shift", vec![Val::u64(1)])]);
}

#[test]
fn address_offset_steps_do_not_overflow_i64() {
    // A step wider than i32 cannot move an i32 offset: it is rejected
    // before the addition, which used to overflow i64 and panic.
    let src = r#"
data @d local rodata align 8 = "0123456789abcdef"
func @huge(i64) -> i64 export {
  ss0 = slot 16 align 8
block0(v0: i64):
  p = stack_addr ss0+8
  max = iconst.i64 9223372036854775807
  q = iadd p, max
  s = symbol_addr @d
  r = iadd s, max
  t = iadd q, r
  return t
}
"#;
    let t = text(&passes(src, &["instcombine"]), "huge");
    assert_has(&t, "stack_addr ss0+8");
    assert_has(&t, "symbol_addr @d");
    // A step that fits still folds into the offset.
    let small = r#"
data @d local rodata align 8 = "0123456789abcdef"
func @small(i64) -> i64 export {
  ss0 = slot 16 align 8
block0(v0: i64):
  p = stack_addr ss0+8
  four = iconst.i64 4
  q = iadd p, four
  s = symbol_addr @d
  back = iconst.i64 -12
  r = iadd s, back
  t = iadd q, r
  return t
}
"#;
    let t = text(&passes(small, &["instcombine"]), "small");
    assert_has(&t, "stack_addr ss0+12");
    assert_has(&t, "symbol_addr @d-12");
}

#[test]
fn same_width_niche_test_uses_only_the_range_check() {
    // On the true edge, tag - 8 ranges from 1 to 3. When the range
    // includes tag 8 instead, zero is a real result of the true arm.
    for (start, expect_fold) in [(9u8, true), (8, false), (255, true)] {
        let src = format!("func @f(i8) -> i8 export {{
block0(v0: i8):
  v1 = iconst.i8 {}
  v2 = iadd v0, v1
  v3 = iconst.i8 2
  v4 = icmp ule v2, v3
  v5 = iconst.i8 248
  v6 = iadd v0, v5
  v7 = iconst.i8 0
  v8 = select v4, v6, v7
  brif v8, block1, block2
block1:
  v9 = iconst.i8 1
  return v9
block2:
  return v7
}}", start.wrapping_neg());
        let m = passes(&src, &["instcombine", "dce"]);
        let runs = (0..256).map(|k| ("f", vec![Val::new(forge_ir::Type::I8, k)])).collect::<Vec<_>>();
        check_runs(&src, &m, &runs);
        assert_eq!(!text(&m, "f").contains("select"), expect_fold);
    }
}

#[test]
fn switch_on_a_niche_tag_excludes_the_guarded_default() {
    let src = r#"
func @f(i8) -> i8 export {
block0(v0: i8):
  v1 = iconst.i8 -9
  v2 = iadd v0, v1
  v3 = iconst.i8 2
  v4 = icmp uge v3, v2
  v5 = iconst.i8 -8
  v6 = iadd v0, v5
  v7 = iconst.i8 0
  v8 = select v4, v6, v7
  switch v8, block1 [CASES]
block1:
  return v5
block2:
  return v3
block3:
  return v1
}
"#;
    for (cases, fold) in [("0: block2", true), ("1: block2, 3: block3", true), ("1: block2, 4: block3", false)] {
        let src = src.replace("CASES", cases);
        let m = passes(&src, &["instcombine", "dce"]);
        let runs = (0..256).map(|k| ("f", vec![Val::new(forge_ir::Type::I8, k)])).collect::<Vec<_>>();
        check_runs(&src, &m, &runs);
        assert_eq!(!text(&m, "f").contains("select"), fold);
    }
    let exhaustive = format!("unreachable_traps\n{}", src.replace("return v5", "trap 1")
        .replace("CASES", "0: block2, 1: block3, 2: block3, 3: block3"));
    let m = passes(&exhaustive, &["switch_branches", "dce"]);
    assert_not(&text(&m, "f"), "select");
    let runs = (0..256).map(|k| ("f", vec![Val::new(forge_ir::Type::I8, k)])).collect::<Vec<_>>();
    check_runs(&exhaustive, &m, &runs);

}

#[test]
fn a_strided_search_carries_the_address_of_its_tested_field() {
    let src = r#"
func @scan(i32) -> i32 export {
  ss0 = slot 192 align 8
block0(v0: i32):
  v1 = stack_addr ss0
  v2 = iconst.i64 192
  v3 = iadd v1, v2
  v4 = iconst.i32 1
  v5 = iconst.i32 2
  v6 = iconst.i32 3
  store v4, v1+56
  store v5, v1+120
  store v6, v1+184
  jump block1(v1)
block1(v7: i64):
  v8 = icmp eq v7, v3
  brif v8, block4, block2
block2:
  v9 = iconst.i64 64
  v10 = iadd v7, v9
  v11 = load.i32 v10-8
  v12 = icmp eq v0, v11
  brif v12, block3, block1(v10)
block3:
  v13 = iconst.i64 -8
  v14 = iadd v10, v13
  v15 = load.i32 v14
  return v15
block4:
  v16 = iconst.i32 0
  return v16
}
"#;
    let m = passes(src, &["field_cursor"]);
    assert_has(&text(&m, "scan"), "v10-64");
    let runs = (0..5).map(|k| ("scan", vec![Val::new(forge_ir::Type::I32, k)])).collect::<Vec<_>>();
    check_runs(src, &m, &runs);
    // An observable cursor value cannot be biased just because its load is.
    let escapes = src.replace("return v15", "store v10, v1\n  return v15");
    assert_not(&text(&passes(&escapes, &["field_cursor"]), "scan"), "v10-64");
    // An inequality does not survive translating both sides modulo 2^64.
    let unsigned = src.replace("icmp eq v7, v3", "icmp uge v7, v3");
    assert_not(&text(&passes(&unsigned, &["field_cursor"]), "scan"), "v10-64");
}

#[test]
fn bulk_byte_append_preserves_bounds_and_overlapping_copies() {
    let src = r#"
func @copy(i64, i64, i64, i64) -> i64 export {
  ss0 = slot 24 align 8
  ss1 = slot 24 align 8
block0(v0: i64, v1: i64, v2: i64, v3: i64):
  v4 = stack_addr ss0
  v5 = stack_addr ss1
  v6 = iconst.i64 0
  v7 = iconst.i64 1
  v8 = iconst.i64 -1
  v9 = iconst.i64 578437695752307201
  store v9, v5
  store v9, v5+8
  v10 = iadd v5, v0
  v11 = iadd v5, v1
  store v3, v4
  store v10, v4+8
  store v6, v4+16
  jump block1(v2, v6, v5)
block1(v12: i64, v13: i64, v14: i64):
  brif v12, block2, block5
block2:
  v15 = icmp eq v14, v11
  brif v15, block5, block3
block3:
  v16 = iadd v12, v8
  v17 = load.i8 v14
  v18 = iadd v14, v7
  v19 = load.i64 v4
  v20 = icmp eq v13, v19
  brif v20, block5, block4
block4:
  v21 = load.i64 v4+8
  v22 = iadd v21, v13
  store v17, v22
  v23 = iadd v13, v7
  store v23, v4+16
  jump block1(v16, v23, v18)
block5:
  v24 = load.i64 v4+16
  v25 = load.i64 v10
  v26 = bxor v24, v25
  return v26
}
"#;
    let m = passes(src, &["append_copy"]);
    assert_has(&text(&m, "copy"), "memmove");
    // `no_builtins` (`ModuleDecls::no_builtins`): no `memmove` call.
    let kept = passes(&format!("no_builtins\n{src}"), &["append_copy"]);
    assert!(!text(&kept, "copy").contains("memmove") && !text(&kept, "copy").contains("memcpy"), "{}", text(&kept, "copy"));
    let mut runs = vec![];
    for dst in [0, 1, 8] {
        for (available, count, cap) in [(8, 0, 8), (8, 8, 8), (5, 8, 8), (8, 8, 3)] {
            runs.push(("copy", [dst, available, count, cap].map(Val::i64).to_vec()));
        }
    }
    check_runs(src, &m, &runs);

    // The first byte overwrites the capacity with one. On the second
    // iteration the original loop must take its capacity branch.
    let aliases_fields = src.replace("v10 = iadd v5, v0", "v10 = iadd v4, v0");
    let with_guard = passes(&aliases_fields, &["append_copy"]);
    check_runs(&aliases_fields, &with_guard, &[("copy", [0, 8, 8, 8].map(Val::i64).to_vec())]);
}

#[test]
fn append_copy_four_param_countdown_bounded_loop() {
    let src = r#"
func @copy4(i64, i64, i64, i64) -> i64 export {
  ss0 = slot 24 align 8
  ss1 = slot 24 align 8
block0(v0: i64, v1: i64, v2: i64, v3: i64):
  v4 = stack_addr ss0
  v5 = stack_addr ss1
  v6 = iconst.i64 0
  v7 = iconst.i64 1
  v8 = iconst.i64 -1
  v9 = iconst.i64 578437695752307201
  store v9, v5
  store v9, v5+8
  v10 = iadd v5, v0
  store v3, v4
  store v10, v4+8
  store v6, v4+16
  jump block1(v2, v6, v5, v1)
block1(cnt: i64, len: i64, cur: i64, rem: i64):
  brif cnt, block2, block5
block2:
  brif rem, block3, block5
block3:
  cnt1 = iadd cnt, v8
  rem1 = iadd rem, v8
  b = load.i8 cur
  cur1 = iadd cur, v7
  cap = load.i64 v4
  full = icmp eq len, cap
  brif full, block5, block4
block4:
  ptr = load.i64 v4+8
  dst = iadd ptr, len
  store b, dst
  len1 = iadd len, v7
  store len1, v4+16
  jump block1(cnt1, len1, cur1, rem1)
block5:
  fin = load.i64 v4+16
  w = load.i64 v10
  r = bxor fin, w
  return r
}
"#;
    let m = passes(src, &["append_copy"]);
    assert_has(&text(&m, "copy4"), "memmove");
    let mut runs = vec![];
    for dst in [0, 1, 8] {
        for (rem, count, cap) in [(0, 8, 8), (8, 0, 8), (8, 8, 8), (5, 8, 8), (8, 5, 8), (8, 8, 3)] {
            runs.push(("copy4", [dst, rem, count, cap].map(Val::i64).to_vec()));
        }
    }
    check_runs(src, &m, &runs);
}

#[test]
fn reflected_crc_byte_uses_the_target_crc_or_one_nibble_table() {
    use std::fmt::Write;

    for poly in [0xedb8_8320u32, 0x82f6_3b78] {
        for wrong_bit in [false, true] {
            let mut src = format!("func @update(i32, i8) -> i32 export {{\nblock0(v0: i32, v1: i8):\n  v2 = uext.i32 v1\n  v3 = bxor v0, v2\n  v4 = iconst.i32 1\n  v5 = iconst.i32 {poly}\n");
            let mut state = 3;
            for i in 0..8 {
                let shift = 6 + i * 5;
                let tested = if wrong_bit && i == 3 { 0 } else { state };
                writeln!(src, "  v{shift} = ushr v{state}, v4").unwrap();
                writeln!(src, "  v{} = band v{tested}, v4", shift + 1).unwrap();
                writeln!(src, "  v{} = ineg.i32 v{}", shift + 2, shift + 1).unwrap();
                writeln!(src, "  v{} = band v5, v{}", shift + 3, shift + 2).unwrap();
                state = shift + 4;
                writeln!(src, "  v{state} = bxor v{shift}, v{}", shift + 3).unwrap();
            }
            writeln!(src, "  return v{state}\n}}").unwrap();
            let runs: Vec<_> = (0..=u8::MAX)
                .flat_map(|b| [0, -1, 0x1234_5678, (b as i32).wrapping_mul(0x1020_4081)].map(|state|
                    ("update", vec![Val::i32(state), Val::i8(b as i8)])))
                .collect();
            for target in ["x86_64-pc-windows-gnu", "aarch64-apple-darwin"] {
                let mut m = parse(&src);
                optimize_module_hooked_for_target(&mut m, OptLevel::O3, None, target, crate::InlinePolicy::Default);
                verify_module(&m).unwrap();
                assert_eq!(m.decls.datas.len(), usize::from(!wrong_bit && target.starts_with("x86_64")));
                check_runs(&src, &m, &runs);
            }
        }
    }
}

#[test]
fn assembled_loads_are_reused_until_a_write_invalidates_them() {
    let src = r#"
func @read(i64, i32) -> i64, i64, i64 export {
block0(p: i64, new: i32):
  low = load.i32 p
  high = load.i32 p+4
  first = load.i64 p
  second = load.i64 p
  store new, p+4
  third = load.i64 p
  return first, second, third
}
func @run(i32, i32, i32) -> i64, i64, i64 export {
  ss0 = slot 8 align 8
block0(a: i32, b: i32, c: i32):
  p = stack_addr ss0
  store a, p
  store b, p+4
  x, y, z = call @read(p, c)
  return x, y, z
}
"#;
    let m = passes(src, &["cse"]);
    let t = text(&m, "read");
    assert_eq!(count(&t, "bor "), 2, "{t}");
    for level in [OptLevel::O2, OptLevel::O3] {
        opt(src, level, &[("run", vec![Val::i32(0x12345678), Val::i32(0x31415926), Val::i32(-1)])]);
    }
}

#[test]
fn lookup_loops_keep_variant_field_loads_in_their_dispatch_arms() {
    use std::fmt::Write;
    let mut src = String::from("func @lookup(i64, i64) -> i64 export {\n  ss0 = slot 32 align 8\nblock0(tag: i64, count: i64):\n  p = stack_addr ss0\n  one = iconst.i64 1\n  two = iconst.i64 2\n  three = iconst.i64 3\n  four = iconst.i64 4\n  store one, p\n  store two, p+8\n  store three, p+16\n  store four, p+24\n  jump block1(count, one)\nblock1(left: i64, sum: i64):\n  brif left, block2, block7\nblock2:\n  switch tag, block3 [1: block4, 2: block5, 3: block6]\n");
    for k in 0..4 { writeln!(src,"block{}:\n  v{k} = load.i64 notrap readonly p+{}\n  jump block8(v{k})",k+3,k*8).unwrap(); }
    src.push_str("block7:\n  return sum\nblock8(v: i64):\n  next = isub left, one\n  total = iadd sum, v\n  jump block1(next, total)\n}\n");
    let m = passes(&src, &["licm"]);
    let f = m.body(m.decls.func_by_name("lookup").unwrap()).unwrap();
    let pre = f.block_insts(f.layout[0]);
    assert!(!pre.iter().any(|&i| matches!(f.inst(i), forge_ir::InstData::Load { .. })), "{}", text(&m,"lookup"));
    let runs = (0..4).flat_map(|tag| (0..4).map(move |n| ("lookup",vec![Val::u64(tag),Val::u64(n)]))).collect::<Vec<_>>();
    check_runs(&src,&m,&runs);
}

#[test]
fn signed_power_of_two_divisibility_uses_a_mask() {
    for divisor in [2, -8, -128] {
        for cc in ["eq", "ne"] {
            let src = format!("func @divisible(i8) -> i8 export {{\nblock0(x: i8):\n  d = iconst.i8 {divisor}\n  r = srem x, d\n  z = iconst.i8 0\n  result = icmp {cc} r, z\n  return result\n}}\n");
            let runs: Vec<_> = (0..256).map(|x| ("divisible", vec![Val::i8(x as i8)])).collect();
            let m = opt(&src, OptLevel::O2, &runs);
            let t = text(&m, "divisible");
            assert_has(&t, "band");
            for op in ["srem", "sdiv", "sshr", "isub"] { assert_not(&t, &format!("= {op} ")); }
        }
    }
}

#[test]
fn remainder_branch_keeps_its_signed_arithmetic_shape() {
    let src = "func @parity(i32) -> i32 export {\nblock0(x: i32):\n  two = iconst.i32 2\n  remainder = srem x, two\n  brif remainder, block2, block1\nblock1:\n  yes = iconst.i32 17\n  return yes\nblock2:\n  no = iconst.i32 23\n  return no\n}\n";
    let runs = [i32::MIN, i32::MIN+1, -3, -2, -1, 0, 1, 2, 3, i32::MAX].into_iter().map(|x| ("parity",vec![Val::i32(x)])).collect::<Vec<_>>();
    let m = opt(src, OptLevel::O2, &runs);
    let t = text(&m, "parity");
    assert_has(&t, "sshr");
}

#[test]
fn remainder_truth_does_not_change_edge_arguments() {
    let src = "func @forward(i8) -> i8 export {\nblock0(x: i8):\n  divisor = iconst.i8 8\n  remainder = srem x, divisor\n  brif remainder, block1(remainder), block2(remainder)\nblock1(a: i8):\n  one = iconst.i8 1\n  result = iadd a, one\n  return result\nblock2(b: i8):\n  return b\n}\n";
    let m = passes(src, &["instcombine"]);
    let runs = (0..256).map(|x| ("forward",vec![Val::i8(x as i8)])).collect::<Vec<_>>();
    check_runs(src, &m, &runs);
}

#[test]
fn overlapping_word_views_of_a_local_record_promote_to_scalars() {
    let src = r#"
func @views(i64, i64, i64) -> i64, i64 export {
  ss0 = slot 24 align 8
block0(a: i64, b: i64, c: i64):
  p = stack_addr ss0
  store a, p
  store b, p+8
  store c, p+16
  x = load.i64 p+4
  y = load.i64 p+12
  return x, y
}
"#;
    let runs: Vec<_> = [(0, 1, 2), (0x123456789abcdef0, 0xfedcba9876543210, u64::MAX), (u64::MAX, 0, 0x8000000000000000)].into_iter()
        .map(|(a,b,c)| ("views", vec![Val::u64(a), Val::u64(b), Val::u64(c)])).collect();
    let m = passes(src, &["sroa", "instcombine", "dce"]);
    assert_not(&whole(&m, "views"), "load");
    assert_not(&whole(&m, "views"), "store");
    check_runs(src, &m, &runs);
}

#[test]
fn equal_values_share_switch_facts_only_below_the_proven_edge() {
    let src = r#"
func @tags(i8, i8) -> i8 export {
block0(a: i8, b: i8):
  equal = icmp eq a, b
  brif equal, block1, block4
block1:
  switch a, block4 [2: block2]
block2:
  two = iconst.i8 2
  again = icmp eq b, two
  return again
block4:
  return b
}
func @not_equal(i8, i8) -> i8 export {
block0(a: i8, b: i8):
  different = icmp ne a, b
  brif different, block2, block1
block1:
  difference = bxor a, b
  return difference
block2:
  return b
}
func @join(i8, i8) -> i8 export {
block0(a: i8, b: i8):
  equal = icmp eq a, b
  brif equal, block1, block2
block1:
  jump block3
block2:
  jump block3
block3:
  return b
}
"#;
    for extension in [None, Some("uext"), Some("sext")] {
        let extended;
        let src = if let Some(op) = extension {
            extended = src.replace("equal = icmp eq a, b", &format!("wide_a = {op}.i64 a\n  wide_b = {op}.i64 b\n  equal = icmp eq wide_a, wide_b"));
            extended.as_str()
        } else { src };
        let m = passes(src, &["eqprop", "instcombine", "dce"]);
        let tags = whole(&m, "tags");
        assert_eq!(tags.matches("icmp eq").count(), 1);
        assert_has(&tags, "return v1");
        let ne = whole(&m, "not_equal");
        assert_has(&ne, "iconst.i8 0");
        assert_has(&ne, "return v1");
        assert_has(&whole(&m, "join"), "return v1");
        let runs: Vec<_> = ["tags", "not_equal", "join"].into_iter().flat_map(|name| {
            [0, 1, 2, 255].into_iter().flat_map(move |a| {
                [0, 1, 2, 255].into_iter().map(move |b| (name, vec![Val::new(forge_ir::Type::I8, a), Val::new(forge_ir::Type::I8, b)]))
            })
        }).collect();
        check_runs(src, &m, &runs);
    }
}

#[test]
fn equality_propagation_resolves_aliases_before_replacing_uses() {
    let src = "func @equal(i64, i64) -> i8 export {\nblock0(a: i64, b: i64):\n  zero = iconst.i64 0\n  alias = iadd b, zero\n  same = icmp eq a, b\n  brif same, block1, block2\nblock1:\n  difference = icmp ne a, alias\n  return difference\nblock2:\n  no = iconst.i8 0\n  return no\n}\n";
    let mut m = parse(src);
    let decls = m.decls.clone();
    let f = m.bodies.iter_mut().flatten().next().unwrap();
    let alias_inst = f.layout_insts().find(|(_, i)| matches!(f.inst(*i), forge_ir::InstData::Binary { op: forge_ir::BinaryOp::Iadd, .. })).unwrap().1;
    f.replace_uses(f.first_result(alias_inst), f.block_params(f.layout[0])[1]);
    let cx = PassCtx { decls: &decls, level: OptLevel::O2, attrs: None };
    crate::eqprop::run(f, &cx);
    let xor = f.layout_insts().find_map(|(_, i)| match *f.inst(i) {
        forge_ir::InstData::Icmp { cc: forge_ir::IntCC::Ne, args } => Some(args), _ => None,
    }).unwrap();
    assert_eq!(f.resolve(xor[0]), f.resolve(xor[1]));
    let runs = [(0,0),(7,7),(1,2),(u64::MAX,u64::MAX)].into_iter().map(|(a,b)| ("equal",vec![Val::u64(a),Val::u64(b)])).collect::<Vec<_>>();
    check_runs(src,&m,&runs);
}

#[test]
fn equality_propagation_keeps_arithmetic_live_ranges() {
    let mut m = parse("func @ranges(i64, i64) -> i64 export {\nblock0(x: i64, y: i64):\n  same = icmp eq x, y\n  brif same, block1, block2\nblock1:\n  one = iconst.i64 1\n  sum = iadd y, one\n  return sum\nblock2:\n  return x\n}\n");
    let id = m.decls.func_by_name("ranges").unwrap();
    let before = text(&m, "ranges");
    let decls = m.decls.clone();
    let cx = PassCtx { decls: &decls, level: OptLevel::O2, attrs: None };
    crate::eqprop::run(m.bodies[id.index()].as_mut().unwrap(), &cx);
    assert_eq!(text(&m, "ranges"), before);
}

#[test]
fn inlining_cost_uses_cleanup_after_equality_propagation() {
    use std::fmt::Write;
    let mut src = String::from("func @helper(i64, i64) -> i64 export {\nblock0(a: i64, b: i64):\n  same = icmp eq a, b\n  brif same, block1, block2\nblock1:\n  x0 = bxor a, b\n");
    for i in 1..100 { writeln!(src, "  x{i} = imul x{}, a", i - 1).unwrap(); }
    src.push_str("  return x99\nblock2:\n  return a\n}\nfunc @caller(i64, i64) -> i64 export {\nblock0(a: i64, b: i64):\n  r = call @helper(a, b)\n  return r\n}\n");
    let runs: Vec<_> = [(0, 0), (1, 1), (255, 255), (3, 7), (u64::MAX, 1)].into_iter()
        .map(|(a,b)| ("caller", vec![Val::u64(a), Val::u64(b)])).collect();
    let m = opt(&src, OptLevel::O2, &runs);
    assert_not(&whole(&m, "caller"), "call @helper");
}

#[test]
fn equality_facts_fold_values_computed_before_the_branch() {
    let src = r#"
func @hash(i8) -> i64 export {
block0(tag: i8):
  wide = uext.i64 tag
  multiplier = iconst.i64 17316035218449499589
  seed = imul wide, multiplier
  switch tag, block3 [1: block1, 2: block2]
block1:
  return seed
block2:
  return seed
block3:
  zero = iconst.i64 0
  return zero
}
"#;
    let m = passes(src, &["eqprop", "instcombine", "dce"]);
    assert_not(&whole(&m, "hash"), "imul");
    let runs: Vec<_> = (0..=255).map(|n| ("hash", vec![Val::new(forge_ir::Type::I8, n)])).collect();
    check_runs(src, &m, &runs);
    // The default does not inherit either case's fact.
    let fallback = src.replace("return zero", "return seed");
    let m = passes(&fallback, &["eqprop", "instcombine", "dce"]);
    assert_has(&whole(&m, "hash"), "imul");
    check_runs(&fallback, &m, &runs);
}

#[test]
fn dense_exhaustive_dispatch_preserves_its_unreachable_default() {
    let src = "unreachable_traps\nfunc @dispatch(i64) -> i64 export {\nblock0(tag: i64):\n  switch tag, block5 [0: block1, 1: block2, 2: block3, 3: block4]\nblock1:\n  a = iconst.i64 17\n  return a\nblock2:\n  b = iconst.i64 3\n  return b\nblock3:\n  c = iconst.i64 91\n  return c\nblock4:\n  d = iconst.i64 42\n  return d\nblock5:\n  trap 1\n}\n";
    let m = passes(src, &["switch_branches"]);
    assert_has(&text(&m, "dispatch"), "switch");
    let f = m.body(m.decls.func_by_name("dispatch").unwrap()).unwrap();
    let forge_ir::InstData::Switch { table, .. } = *f.inst(f.terminator(f.layout[0]).unwrap()) else { panic!("expected switch") };
    assert_eq!(f.switches[table.index()].cases.len(), 4);
    let runs = (0..4).map(|k| ("dispatch", vec![Val::new(forge_ir::Type::I64, k)])).collect::<Vec<_>>();
    check_runs(src, &m, &runs);
}

#[test]
fn inlining_does_not_charge_for_zero_extensions_of_word_loads() {
    use std::fmt::Write;
    let mut src = String::from("func @words(i64) -> i64 export {\nblock0(p: i64):\n");
    for i in 0..16 {
        writeln!(src, "  w{i} = load.i32 p+{}\n  x{i} = uext.i64 w{i}", i * 4).unwrap();
    }
    src.push_str("  s1 = bxor x0, x1\n");
    for i in 2..16 { writeln!(src, "  s{i} = bxor s{}, x{i}", i - 1).unwrap(); }
    src.push_str("  return s15\n}\nfunc @caller(i64) -> i64 export {\nblock0(p: i64):\n  r = call @words(p)\n  return r\n}\n");
    let m = opt(&src, OptLevel::O2, &[]);
    assert_not(&whole(&m, "caller"), "call @words");
}

#[test]
fn wide_readonly_predicate_inlines_without_charging_for_every_arm() {
    use std::fmt::Write;
    for (cases, volatile, inline) in [(24, "", true), (24, "volatile ", false), (96, "", false)] {
    let mut src = String::from("func @matches(i64, i64) -> i8 export {\n  ro_args 0 16 1 16\nblock0(a: i64, b: i64):\n  tag = load.i8 a\n  switch tag, block99 [");
    for i in 0..cases { if i != 0 { src.push_str(", "); } write!(src, "{}: block{}", 97 + i, i + 1).unwrap(); }
    src.push_str("]\n");
    for i in 0..cases {
        writeln!(src, "block{}:\n  a{i} = load.i64 {volatile}a+8\n  b{i} = load.i64 b+8\n  k{i} = iconst.i64 {}\n  x{i} = band a{i}, k{i}\n  y{i} = band b{i}, k{i}\n  e{i} = icmp eq x{i}, y{i}\n  return e{i}", i+1, i+1).unwrap();
    }
    src.push_str("block99:\n  trap 1\n}\nfunc @probe(i64, i64) -> i8 export {\nblock0(a: i64, b: i64):\n  r = call @matches(a, b)\n  return r\n}\ndata @left local rodata align 8 = \"a123456789abcdef\"\ndata @right local rodata align 8 = \"b123456788abcdef\"\nfunc @run() -> i8 export {\nblock0:\n  a = symbol_addr @left\n  b = symbol_addr @right\n  r = call @probe(a, b)\n  return r\n}\n");
    let m = opt(&src, OptLevel::O2, &[("run", vec![])]);
    if inline { assert_not(&whole(&m, "probe"), "call @matches"); }
    else { assert_has(&whole(&m, "probe"), "call @matches"); }
    }
}

#[test]
fn late_readonly_match_predicate_inlines_in_probe_loops() {
    use std::fmt::Write;
    for (cases, volatile, inlined, extra) in [(24, "", true, 0), (24, "", false, 64), (24, "", false, 100), (24, "volatile ", false, 0), (96, "", false, 0)] {
        // The mask leaves the switch a default to take: a switch that
        // covers its selector loses its dead cases.
        let mask = format!("  mask = iconst.i64 {}", (cases + 1usize).next_power_of_two() - 1);
        let mut predicate = format!("func @eq(i64, i64) -> i8 local {{\nblock0(env: i64, index: i64):\n  key = load.i64 env\n{mask}\n  tag = band index, mask\n  switch tag, block999 [");
        for i in 0..cases {
            if i != 0 { predicate.push_str(", "); }
            write!(predicate, "{i}: block{}", i + 1).unwrap();
        }
        predicate.push_str("]\n");
        for i in 0..cases {
            writeln!(predicate, "block{}:\n  a{i} = load.i64 {volatile}key\n  b{i} = load.i64 key+8\n  k{i} = iconst.i64 {}\n  x{i} = bxor a{i}, k{i}\n  y{i} = iadd b{i}, index\n  e{i} = icmp eq x{i}, y{i}\n  return e{i}", i + 1, i + 1).unwrap();
        }
        predicate.push_str("block999:\n  no = iconst.i8 0\n  return no\n}\n");
        let mut prefix = String::from("  mix0 = bxor env, index\n");
        for i in 1..=extra { writeln!(prefix, "  mix{i} = imul mix{}, index", i - 1).unwrap(); }
        if extra != 0 {
            predicate = predicate.replace(&mask, &(prefix + &mask));
            for i in 0..cases {
                predicate = predicate.replace(&format!("  x{i} = bxor a{i}, k{i}"), &format!("  mixa{i} = bxor a{i}, mix{extra}\n  x{i} = bxor mixa{i}, k{i}"));
            }
        }
        let src = late_call_with_eq_of(16);
        let start = src.find("func @eq(").unwrap();
        let end = src.find("func @inner(").unwrap();
        let src = format!("{}{}{}", &src[..start], predicate, &src[end..]);
        let runs = [("outer", vec![Val::u64(0)]), ("outer", vec![Val::u64(7)]), ("outer", vec![Val::u64(40)]), ("once", vec![Val::u64(5)])];
        for level in [OptLevel::O2, OptLevel::O3] {
            let m = opt(&src, level, &runs);
            if inlined { assert_not(&text(&m, "outer"), "call @eq"); }
            else { assert_has(&text(&m, "outer"), "call @eq"); }
            assert_has(&text(&m, "once"), "call @eq");
        }
    }
}

#[test]
fn o3_takes_a_mid_size_callee_only_from_few_call_sites() {
    // `mix` costs about 170 (below `FEW_BENEFIT_COST`). With at most four
    // call sites, O3 takes it outside loops and in a loop; with five it
    // stays a call at each of them, as it does at O2.
    use std::fmt::Write;
    let module = |callers: usize| {
        let mut src = String::from("func @mix(i64, i64) -> i64 export {\nblock0(x: i64, y: i64):\n  v0 = bxor x, y\n");
        for k in 0..84 {
            writeln!(src, "  a{k} = imul v{k}, y\n  v{} = iadd a{k}, x", k + 1).unwrap();
        }
        src.push_str("  return v84\n}\n");
        for k in 0..callers {
            writeln!(src, "func @c{k}(i64, i64) -> i64 export {{\nblock0(x: i64, y: i64):\n  k = iconst.i64 {k}\n  z = iadd y, k\n  r = call @mix(x, z)\n  return r\n}}").unwrap();
        }
        src.push_str("func @repeat(i64, i64) -> i64 export {\nblock0(x: i64, n: i64):\n  zero = iconst.i64 0\n  one = iconst.i64 1\n  jump block1(zero, x)\nblock1(i: i64, sum: i64):\n  more = icmp ult i, n\n  brif more, block2, block3\nblock2:\n  value = call @mix(sum, n)\n  next = iadd i, one\n  jump block1(next, value)\nblock3:\n  return sum\n}\n");
        src
    };
    let runs = [("c0", vec![Val::u64(7), Val::u64(3)]), ("c1", vec![Val::u64(5), Val::u64(2)]), ("repeat", vec![Val::u64(7), Val::u64(0)]), ("repeat", vec![Val::u64(7), Val::u64(2)])];
    let few = module(3);
    let low = opt(&few, OptLevel::O2, &runs);
    assert_has(&text(&low, "c0"), "call @mix");
    assert_has(&whole(&low, "repeat"), "call @mix");
    let high = opt(&few, OptLevel::O3, &runs);
    for k in 0..3 {
        assert_not(&text(&high, &format!("c{k}")), "call @mix");
    }
    assert_not(&whole(&high, "repeat"), "call @mix");
    let many = opt(&module(4), OptLevel::O3, &runs);
    for k in 0..4 {
        assert_has(&text(&many, &format!("c{k}")), "call @mix");
    }
    assert_has(&whole(&many, "repeat"), "call @mix");
}

#[test]
fn niche_equality_tests_raw_tags_when_the_collapsed_arm_requires_it() {
    let template = r#"
func @same(i32, i32) -> i8 export {
block0(a: i32, b: i32):
  bias = iconst.i32 -9
  limit = iconst.i32 5
  one = iconst.i64 1
  zero = iconst.i64 0
  ra = iadd a, bias
  rb = iadd b, bias
  ga = icmp ule ra, limit
  gb = icmp ule rb, limit
  wa = uext.i64 ra
  wb = uext.i64 rb
  ta = iadd wa, one
  tb = iadd wb, one
  da = select ga, ta, zero
  db = select gb, tb, zero
  equal = icmp eq da, db
  brif equal, block1, block5
block1:
  switch da, block4 [0: block2]
block2:
  brif gb, block4, block3
block3:
  aa = uext.i64 a
  bb = uext.i64 b
  raw_equal = icmp eq aa, bb
  RAW_BRANCH
block4:
  yes = iconst.i8 1
  return yes
block5:
  no = iconst.i8 0
  return no
}
"#;
    for (raw_test, reversed) in [(true, false), (true, true), (false, false), (false, true)] {
        let mut src = template.replace("RAW_BRANCH", if raw_test { "brif raw_equal, block4, block5" } else { "jump block4" });
        if reversed {
            src = src.replace("rb = iadd b, bias", "rb = iadd bias, b")
                .replace("gb = icmp ule rb, limit", "gb = icmp uge limit, rb")
                .replace("tb = iadd wb, one", "tb = iadd one, wb");
        }
        let m = passes(&src, &["eqprop"]);
        let f = m.body(m.decls.func_by_name("same").unwrap()).unwrap();
        let entry = f.layout[0];
        let forge_ir::InstData::Brif { cond, .. } = *f.inst(f.terminator(entry).unwrap()) else { panic!() };
        let forge_ir::InstData::Icmp { args, .. } = *f.value_inst_data(cond).unwrap() else { panic!() };
        assert_eq!(args.as_slice() == f.block_params(entry), raw_test, "{}", text(&m, "same"));
        let values = [0,1,7,8,9,10,11,14,15,16,255,u32::MAX as u128];
        let runs = values.iter().flat_map(|&a| values.iter().map(move |&b| ("same", vec![Val::new(forge_ir::Type::I32,a),Val::new(forge_ir::Type::I32,b)]))).collect::<Vec<_>>();
        check_runs(&src, &m, &runs);
    }
}

#[test]
fn niche_dispatch_switches_on_the_raw_tag() {
    let src = r#"
func @dispatch(i32) -> i64 export {
block0(raw: i32):
  offset = iconst.i32 4294967287
  relative = iadd raw, offset
  limit = iconst.i32 5
  inside = icmp ule relative, limit
  wide = uext.i64 relative
  one = iconst.i64 1
  tagged = iadd wide, one
  zero = iconst.i64 0
  tag = select inside, tagged, zero
  switch tag, block4 [0: block1, 1: block2, 3: block3]
block1:
  a = iconst.i64 17
  return a
block2:
  b = iconst.i64 23
  return b
block3:
  c = iconst.i64 41
  return c
block4:
  d = iconst.i64 99
  return d
}
"#;
    for src in [src.to_owned(), src.replace("4294967287", "2"), src.replace("zero = iconst.i64 0", "zero = iconst.i64 1")] {
        let m = passes(&src, &["eqprop", "dce"]);
        let result = whole(&m, "dispatch");
        assert_not(&result, "select");
        assert_has(&result, "switch v0");
        let runs: Vec<_> = (0..20).chain([u32::MAX - 8, u32::MAX]).map(|n| ("dispatch", vec![Val::new(forge_ir::Type::I32, n as u128)])).collect();
        check_runs(&src, &m, &runs);
    }
}

#[test]
fn dse_removes_stores_of_values_loaded_from_the_same_place() {
    // `*p = S { b: x, ..*p }`: the fields that are kept are loaded and
    // stored back. Only the store of `b` is left.
    let src = r#"
func @update(i64, i64) export {
block0(v0: i64, v1: i64):
  v2 = load.i64 notrap v0
  v3 = nonnull.i64 v2
  v4 = load.i64 notrap v0+8
  v5 = load.i64 notrap v0+16
  v6 = nonnull.i64 v5
  store notrap v3, v0
  store notrap v1, v0+8
  store notrap v6, v0+16
  return
}
func @read(i64) -> i64 export {
  ss0 = slot 24 align 8
block0(v0: i64):
  v1 = stack_addr ss0
  v2 = iconst.i64 5
  v3 = iconst.i64 7
  store v2, v1
  store v2, v1+8
  store v3, v1+16
  call @update(v1, v0)
  v4 = load.i64 v1
  v5 = load.i64 v1+8
  v6 = load.i64 v1+16
  v7 = imul v4, v5
  v8 = iadd v7, v6
  return v8
}
"#;
    let m = passes(src, &["dse", "dce"]);
    let t = text(&m, "update");
    assert_eq!(count(&t, "store"), 1, "{t}");
    assert_has(&t, "store notrap v1, v0+8");
    assert_not(&t, "load");
    check_runs(src, &m, &[("read", vec![Val::i64(11)])]);
}

#[test]
fn dse_keeps_a_store_back_after_a_possible_write() {
    // The place may have changed between the load and the store: through
    // another pointer, in a call, or by a store to the place itself.
    let src = r#"
decl @opaque(i64) import
func @other(i64, i64, i64) export {
block0(v0: i64, v1: i64, v2: i64):
  v3 = load.i64 notrap v0
  store notrap v2, v1
  store notrap v3, v0
  return
}
func @called(i64) export {
block0(v0: i64):
  v1 = load.i64 notrap v0
  call @opaque(v0)
  store notrap v1, v0
  return
}
func @restored(i64, i64) -> i64 export {
block0(v0: i64, v1: i64):
  v2 = load.i64 notrap v0
  store notrap v1, v0
  v3 = load.i64 notrap v0+8
  store notrap v2, v0
  return v3
}
func @narrow(i64) export {
block0(v0: i64):
  v1 = load.i64 notrap v0
  v2 = trunc.i32 v1
  store notrap v2, v0+4
  return
}
"#;
    let m = passes(src, &["dse"]);
    assert_has(&text(&m, "other"), "store notrap v3, v0");
    assert_has(&text(&m, "called"), "store notrap v1, v0");
    assert_has(&text(&m, "restored"), "store notrap v2, v0");
    assert_has(&text(&m, "narrow"), "store notrap v2, v0+4");
}

#[test]
fn a_callee_with_one_call_site_gets_room_past_the_growth_limit() {
    // Six local functions of about 800 with one call site each, in a
    // caller that may grow by 3 000: the limit is reached after three.
    // The next two still move into the caller, the sixth stays a call.
    use std::fmt::Write;
    let mut src = String::new();
    for p in 0..6 {
        writeln!(src, "func @p{p}(i64, i64) -> i64 local {{\nblock0(x: i64, y: i64):\n  k = iconst.i64 {}\n  v0 = bxor x, k", p + 3).unwrap();
        for k in 0..400 {
            writeln!(src, "  a{k} = imul v{k}, y\n  v{} = iadd a{k}, x", k + 1).unwrap();
        }
        src.push_str("  return v400\n}\n");
    }
    src.push_str("func @all(i64, i64) -> i64 export {\nblock0(x: i64, y: i64):\n  r0 = call @p0(x, y)\n");
    for p in 1..6 {
        writeln!(src, "  r{p} = call @p{p}(r{}, y)", p - 1).unwrap();
    }
    src.push_str("  return r5\n}\n");
    let m = opt(&src, OptLevel::O3, &[("all", vec![Val::u64(7), Val::u64(3)])]);
    assert_eq!(count(&text(&m, "all"), "call @p"), 1, "{}", text(&m, "all").lines().filter(|l| l.contains("call")).collect::<Vec<_>>().join("\n"));
}

#[test]
fn masks_of_bits_known_through_narrowing_extension_and_selects_go() {
    let src = r#"
func @field(i64) -> i32 export {
block0(v0: i64):
  v1 = iconst.i64 40
  v2 = ushr v0, v1
  v3 = trunc.i32 v2
  v4 = iconst.i32 16777215
  v5 = band v3, v4
  return v5
}
func @wider(i64) -> i32 export {
block0(v0: i64):
  v1 = iconst.i64 39
  v2 = ushr v0, v1
  v3 = trunc.i32 v2
  v4 = iconst.i32 16777215
  v5 = band v3, v4
  return v5
}
func @sx(i8) -> i64 export {
block0(v0: i8):
  v1 = iconst.i8 127
  v2 = band v0, v1
  v3 = sext.i64 v2
  v4 = iconst.i64 255
  v5 = band v3, v4
  return v5
}
func @sxneg(i8) -> i64 export {
block0(v0: i8):
  v1 = iconst.i8 -127
  v2 = band v0, v1
  v3 = sext.i64 v2
  v4 = iconst.i64 255
  v5 = band v3, v4
  return v5
}
func @sel(i8) -> i64 export {
block0(v0: i8):
  v1 = iconst.i64 16
  v2 = iconst.i64 1
  v3 = select v0, v1, v2
  v4 = iconst.i64 17
  v5 = band v3, v4
  v6 = iconst.i64 2
  v7 = icmp eq v3, v6
  v8 = uext.i64 v7
  v9 = iadd v5, v8
  return v9
}
"#;
    let mut runs: Vec<(&str, Vec<Val>)> = Vec::new();
    for x in [0i64, -1, 1 << 40, (1 << 40) - 1, 0x1234_5678_9abc_def0, i64::MIN] {
        runs.push(("field", vec![Val::i64(x)]));
        runs.push(("wider", vec![Val::i64(x)]));
    }
    for x in [0i8, 1, 127, -1, -128, -127, 0x55] {
        for name in ["sx", "sxneg", "sel"] {
            runs.push((name, vec![Val::i8(x)]));
        }
    }
    let m = passes(src, &["instcombine", "dce"]);
    check_runs(src, &m, &runs);
    assert_not(&text(&m, "field"), "band");
    assert_has(&text(&m, "wider"), "band");
    assert_eq!(count(&text(&m, "sx"), "band"), 1, "{}", text(&m, "sx"));
    assert_eq!(count(&text(&m, "sxneg"), "band"), 2, "{}", text(&m, "sxneg"));
    let t = text(&m, "sel");
    assert_not(&t, "band");
    assert_not(&t, "icmp");
}

/// A mask that keeps none of the bits an arithmetic shift fills with the
/// sign reads what a logical shift gives: `(x >> 8) & 0xff` on an `i64` is
/// one extract. Not when the mask reaches the filled bits.
#[test]
fn masked_arithmetic_shift_below_the_sign_bits_is_a_logical_shift() {
    let src = r#"
func @low(i64) -> i64 export {
block0(v0: i64):
  v1 = iconst.i64 8
  v2 = sshr v0, v1
  v3 = iconst.i64 255
  v4 = band v2, v3
  return v4
}
func @filled(i64) -> i64 export {
block0(v0: i64):
  v1 = iconst.i64 8
  v2 = sshr v0, v1
  v3 = iconst.i64 72057594037927936
  v4 = band v2, v3
  return v4
}
"#;
    let mut runs: Vec<(&str, Vec<Val>)> = Vec::new();
    for x in [0i64, -1, 0x7f00, 0x8000, i64::MIN, 0x1234_5678_9abc_def0, -0x1234_5678] {
        runs.push(("low", vec![Val::i64(x)]));
        runs.push(("filled", vec![Val::i64(x)]));
    }
    let m = passes(src, &["instcombine", "dce"]);
    check_runs(src, &m, &runs);
    let t = text(&m, "low");
    assert_not(&t, "sshr");
    assert_has(&t, "ushr");
    assert_has(&t, "band");
    assert_has(&text(&m, "filled"), "sshr");
}

/// Only the bits a shift keeps are read: a mask that keeps them all, or an
/// `or` operand without any of them, is left out (`(x & 0xff) << 56`,
/// `(lo | hi << 32) >> 32`), and `(x << 32) >> 32` is one mask. Not when
/// the mask clears bits the shift keeps.
#[test]
fn shifts_skip_operands_that_cannot_change_the_bits_they_keep() {
    let src = r#"
func @top(i64) -> i64 export {
block0(v0: i64):
  v1 = iconst.i64 255
  v2 = band v0, v1
  v3 = iconst.i64 56
  v4 = ishl v2, v3
  return v4
}
func @hi(i64, i32) -> i64 export {
block0(v0: i64, v1: i32):
  v2 = uext.i64 v1
  v3 = iconst.i64 32
  v4 = ishl v0, v3
  v5 = bor v2, v4
  v6 = ushr v5, v3
  return v6
}
func @lo(i64) -> i64 export {
block0(v0: i64):
  v1 = iconst.i64 32
  v2 = ishl v0, v1
  v3 = ushr v2, v1
  return v3
}
func @kept(i64) -> i64 export {
block0(v0: i64):
  v1 = iconst.i64 255
  v2 = band v0, v1
  v3 = iconst.i64 48
  v4 = ishl v2, v3
  return v4
}
"#;
    let mut runs: Vec<(&str, Vec<Val>)> = Vec::new();
    for x in [0i64, -1, 0x1234_5678_9abc_def0, i64::MIN, 0xff, 0x1ff] {
        for name in ["top", "lo", "kept"] {
            runs.push((name, vec![Val::i64(x)]));
        }
        for y in [0i32, -1, 0x7654_3210] {
            runs.push(("hi", vec![Val::i64(x), Val::i32(y)]));
        }
    }
    let m = passes(src, &["instcombine", "dce"]);
    check_runs(src, &m, &runs);
    let t = text(&m, "top");
    assert_not(&t, "band");
    assert_has(&t, "ishl v0");
    let t = text(&m, "hi");
    for op in ["bor", "ishl", "ushr"] {
        assert_not(&t, op);
    }
    assert_has(&t, "iconst.i64 4294967295");
    let t = text(&m, "lo");
    assert_not(&t, "ishl");
    assert_not(&t, "ushr");
    assert_has(&t, "iconst.i64 4294967295");
    let t = text(&m, "kept");
    assert_has(&t, "band");
    assert_has(&t, "ishl");
}

/// `callback` hands `each` the address of its closure's environment, a
/// slot holding `&mut acc`. The environment is the caller's own: `each`'s
/// param becomes `noalias` and dereferenceable (`argfacts`), so the store
/// to `acc` cannot change it; its load leaves the loop, the loop is
/// rotated, and `acc` lives in a register until the loop leaves. O1 too:
/// its late pipeline has the `licm` and `promote` the facts are for.
#[test]
fn a_closure_accumulator_behind_its_private_environment_leaves_the_loop() {
    let src = r#"
func @each(i64, i64) local noinline {
block0(v0: i64, v1: i64):
  v3 = iconst.i64 0
  jump block1(v3)
block1(v4: i64):
  v5 = icmp ugt v0, v4
  brif v5, block2, block3
block2:
  v6 = iconst.i64 1
  v7 = iadd v4, v6
  v8 = load.i64 notrap v1
  v9 = load.i64 notrap v8
  v10 = iconst.i64 3
  v11 = rotl v9, v10
  v12 = iconst.i64 -7046029254386353131
  v13 = imul v4, v12
  v14 = bxor v11, v13
  store notrap v14, v8
  jump block1(v7)
block3:
  return
}
func @callback(i64) -> i64 export {
  ss0 = slot 8 align 8
  ss1 = slot 8 align 8
block0(v0: i64):
  v1 = iconst.i64 0
  v2 = stack_addr ss0
  store notrap stack v1, v2
  v3 = stack_addr ss1
  store notrap stack v2, v3
  call @each(v0, v3)
  v5 = load.i64 notrap stack v2
  return v5
}
"#;
    for level in [OptLevel::O1, OptLevel::O2, OptLevel::O3] {
        let m = opt(src, level, &[("callback", vec![Val::i64(5)]), ("callback", vec![Val::i64(0)]), ("callback", vec![Val::i64(1)])]);
        let t = text(&m, "each");
        assert_has(&t, "noalias_args 1");
        let body = &t[t.find("rotl").unwrap()..];
        let body = &body[..body.find("\nblock").unwrap()];
        assert_not(body, "load");
        assert_not(body, "store");
        assert_eq!(count(&t, "store"), 1, "{t}");
    }
}

/// The same `each` at O1, but another caller hands it a pointer the module
/// does not own: no fact, so the store to `acc` may change the
/// environment, which is loaded again on every turn.
#[test]
fn a_closure_environment_from_an_unknown_caller_stays_in_the_loop_at_o1() {
    let src = r#"
func @each(i64, i64) local noinline {
block0(v0: i64, v1: i64):
  v3 = iconst.i64 0
  jump block1(v3)
block1(v4: i64):
  v5 = icmp ugt v0, v4
  brif v5, block2, block3
block2:
  v6 = iconst.i64 1
  v7 = iadd v4, v6
  v8 = load.i64 notrap v1
  v9 = load.i64 notrap v8
  v10 = iconst.i64 3
  v11 = rotl v9, v10
  store notrap v11, v8
  jump block1(v7)
block3:
  return
}
func @callback(i64) -> i64 export {
  ss0 = slot 8 align 8
  ss1 = slot 8 align 8
block0(v0: i64):
  v1 = iconst.i64 5
  v2 = stack_addr ss0
  store notrap stack v1, v2
  v3 = stack_addr ss1
  store notrap stack v2, v3
  call @each(v0, v3)
  v5 = load.i64 notrap stack v2
  return v5
}
func @other(i64, i64) export {
block0(v0: i64, v1: i64):
  call @each(v0, v1)
  return
}
"#;
    let m = opt(src, OptLevel::O1, &[("callback", vec![Val::i64(5)]), ("callback", vec![Val::i64(0)]), ("callback", vec![Val::i64(1)])]);
    let t = text(&m, "each");
    assert_not(&t, "noalias_args");
    let body = &t[t.find("rotl").map(|r| t[..r].rfind("\nblock").unwrap()).unwrap()..];
    let body = &body[..body[1..].find("\nblock").map_or(body.len(), |e| e + 1)];
    assert_eq!(count(body, "load"), 2, "{t}");
    assert_has(body, "store");
}

#[test]
fn threading_a_peeked_none_into_a_shared_successor() {
    // `while let Some(b @ (b' ' | b'\n')) = peek() { pos += 1 }` then
    // `match peek() { None => eof, Some(b'}') => .., Some(_) => .. }`: the
    // `None` edge of the peek skips the tag test into the block that the
    // value tests also reach.
    let src = r#"
func @f(i32, i32) -> i32 export {
block0(v0: i32, v1: i32):
  jump block1(v0)
block1(v7: i32):
  v10 = icmp ult v7, v1
  brif v10, block2, block3
block2:
  v12 = iconst.i8 1
  v14 = trunc.i8 v7
  jump block4(v12, v14)
block3:
  v15 = iconst.i8 0
  jump block4(v15, v15)
block4(v16: i8, v17: i8):
  brif v16, block5, block8
block5:
  v18 = iconst.i8 3
  v19 = icmp ule v17, v18
  brif v19, block7, block8
block7:
  v25 = iconst.i32 1
  v26 = iadd v7, v25
  jump block1(v26)
block8:
  switch v16, block9 [0: block10]
block9:
  v27 = uext.i32 v17
  return v27
block10:
  v28 = iconst.i32 99
  return v28
}
"#;
    let args: Vec<Vec<Val>> = vec![vec![Val::i32(0), Val::i32(10)], vec![Val::i32(0), Val::i32(2)], vec![Val::i32(5), Val::i32(5)]];
    let calls: Vec<(&str, Vec<Val>)> = args.iter().map(|a| ("f", a.clone())).collect();
    let m = passes(src, &["jump_thread", "cfg_simplify", "dce"]);
    let t = text(&m, "f");
    assert_not(&t, "switch");
    let _ = opt(src, OptLevel::O2, &calls);
}

#[test]
fn swar_byte_tests_share_one_not() {
    // serde_json's `skip_to_escape`: `(c - 0x20..) & !c | (q - 0x01..) & !q
    // | (b - 0x01..) & !b`, masked with 0x80.., with `q = c ^ 0x22..` and
    // `b = c ^ 0x5c..`: the tested bytes have no top bit, so `!q` and `!b`
    // are `!c` under the mask, and the three masks become one.
    let src = r#"
func @f(i64) -> i64 export {
block0(v0: i64):
  v1 = iconst.i64 -2314885530818453536
  v2 = iadd v0, v1
  v3 = bnot.i64 v0
  v4 = band v2, v3
  v5 = iconst.i64 2459565876494606882
  v6 = bxor v0, v5
  v7 = iconst.i64 -72340172838076673
  v8 = iadd v6, v7
  v9 = bnot.i64 v6
  v10 = band v8, v9
  v11 = iconst.i64 6655295901103053916
  v12 = bxor v0, v11
  v13 = iadd v12, v7
  v14 = bnot.i64 v12
  v15 = band v13, v14
  v16 = bor v4, v10
  v17 = bor v15, v16
  v18 = iconst.i64 -9187201950435737472
  v19 = band v17, v18
  return v19
}
"#;
    let inputs: Vec<i64> = vec![0, 0x4141_4141_4141_4141, 0x4122_4141_4141_4141, 0x415c_4141_4141_4141, 0x0141_4141_4141_4141, -1, 0x2223_5c5d_1f20_7f80];
    let calls: Vec<(&str, Vec<Val>)> = inputs.iter().map(|&x| ("f", vec![Val::i64(x)])).collect();
    let m = opt(src, OptLevel::O2, &calls);
    let t = text(&m, "f");
    assert_eq!(count(&t, "bnot"), 1, "{t}");
    assert_eq!(count(&t, "band"), 2, "{t}");
}

/// `@mix` costs about 52: above `REPEAT_COST`, so `REPEAT_MAX` counts its copies.
fn repeat_mix() -> String {
    use std::fmt::Write;
    let mut src = String::from("func @mix(i64, i64) -> i64 export {\nblock0(x: i64, y: i64):\n  v0 = bxor x, y\n");
    for k in 0..25 {
        writeln!(src, "  a{k} = imul v{k}, y\n  v{} = iadd a{k}, x", k + 1).unwrap();
    }
    src.push_str("  return v25\n}\n");
    src
}

fn repeat_runs() -> Vec<(&'static str, Vec<Val>)> {
    [(7, 0), (7, 3), (5, 9)].iter().map(|&(a, b)| ("f", vec![Val::u64(a), Val::u64(b)])).collect()
}

#[test]
fn repeat_max_copies_skip_call_sites_behind_a_constant_false_branch() {
    // std's partition: `if unroll_len == 2 { loop_body(); loop_body(); } else { ... }` with `unroll_len` 1.
    let src = repeat_mix() + r#"
func @f(i64, i64) -> i64 export {
block0(x: i64, n: i64):
  zero = iconst.i64 0
  one = iconst.i64 1
  two = iconst.i64 2
  jump block1(zero, x)
block1(i: i64, s: i64):
  more = icmp ult i, n
  brif more, block2, block5
block2:
  unroll = icmp eq one, two
  brif unroll, block3, block4
block3:
  a = call @mix(s, i)
  b = call @mix(a, i)
  next = iadd i, two
  jump block1(next, b)
block4:
  c = call @mix(s, i)
  d = call @mix(c, n)
  step = iadd i, one
  jump block1(step, d)
block5:
  return s
}
"#;
    for level in [OptLevel::O2, OptLevel::O3] {
        let m = opt(&src, level, &repeat_runs());
        assert_not(&whole(&m, "f"), "call @mix");
    }
}

#[test]
fn repeat_max_copies_skip_branches_a_constant_argument_kills_in_an_inlined_body() {
    // `@middle` spends its copies on the arm its caller's constant turns off; the caller copies the live calls.
    let src = repeat_mix() + r#"
func @middle(i64, i64, i8) -> i64 local {
block0(x: i64, n: i64, unroll: i8):
  zero = iconst.i64 0
  one = iconst.i64 1
  two = iconst.i64 2
  jump block1(zero, x)
block1(i: i64, s: i64):
  more = icmp ult i, n
  brif more, block2, block5
block2:
  brif unroll, block3, block4
block3:
  a = call @mix(s, i)
  b = call @mix(a, i)
  next = iadd i, two
  jump block1(next, b)
block4:
  c = call @mix(s, i)
  d = call @mix(c, n)
  step = iadd i, one
  jump block1(step, d)
block5:
  return s
}
func @f(i64, i64) -> i64 export {
block0(x: i64, n: i64):
  off = iconst.i8 0
  r = call @middle(x, n, off)
  return r
}
"#;
    for level in [OptLevel::O2, OptLevel::O3] {
        let m = opt(&src, level, &repeat_runs());
        assert_not(&whole(&m, "f"), "call @mix");
    }
}

#[test]
fn repeat_max_still_caps_live_copies_of_one_callee() {
    // Three live calls in a loop, each behind its own branch: two copies, one call.
    let calls = |guard: &str| repeat_mix() + &format!(r#"
func @middle(i64, i64, i8) -> i64 local {{
block0(x: i64, n: i64, g: i8):
  zero = iconst.i64 0
  one = iconst.i64 1
  jump block1(zero, x)
block1(i: i64, s: i64):
  more = icmp ult i, n
  brif more, block2, block4
block2:
  a = call @mix(s, i)
  odd = band n, one
  brif odd, block6, block7(a)
block6:
  b = call @mix(a, n)
  jump block7(b)
block7(t: i64):
  c = call @mix(t, i)
  brif g, block3, block5
block3:
  step = iadd i, one
  jump block1(step, c)
block5:
  return zero
block4:
  return s
}}
func @f(i64, i64) -> i64 export {{
block0(x: i64, n: i64):
  g = iconst.i8 {guard}
  r = call @middle(x, n, g)
  return r
}}
"#);
    // With `g` 1 the constant also kills a block of the inlined copy, which must not reopen the cap.
    for guard in ["1", "0"] {
        for level in [OptLevel::O2, OptLevel::O3] {
            let m = opt(&calls(guard), level, &repeat_runs());
            assert_eq!(count(&whole(&m, "f"), "call @mix"), 1, "guard {guard} at {level:?}:\n{}", whole(&m, "f"));
        }
    }
}

#[test]
fn repeat_max_takes_every_site_of_a_run_in_a_loop() {
    // Three calls that run one after the other on every iteration (in one
    // block, or in blocks that jumps alone join): a copy for two of them
    // leaves the iteration with a call, so each gets one.
    let calls = |split: &str| repeat_mix() + &format!(r#"
func @f(i64, i64) -> i64 export {{
block0(x: i64, n: i64):
  zero = iconst.i64 0
  one = iconst.i64 1
  jump block1(zero, x)
block1(i: i64, s: i64):
  more = icmp ult i, n
  brif more, block2, block4
block2:
  a = call @mix(s, i)
{split}  b = call @mix(a, n)
  c = call @mix(b, i)
  step = iadd i, one
  jump block1(step, c)
block4:
  return s
}}
"#);
    for split in ["", "  jump block3\nblock3:\n"] {
        for level in [OptLevel::O2, OptLevel::O3] {
            let m = opt(&calls(split), level, &repeat_runs());
            assert_not(&whole(&m, "f"), "call @mix");
        }
    }
}

#[test]
fn slp_loop_invoke_entry_keeps_invoking_call_before_invoke() {
    let retype_src = SLP_LOOP
        .replace(
            "func @sim",
            "unwind\nfunc @noop(i64) local {\nblock0(x: i64):\n  return\n}\nfunc @sim",
        )
        .replace(
            "  jump block1(v5, v6, v7, v9, v3, v4, v8, v9)",
            "  call @noop(v0)\n  invoke block4, unwind block1(v5, v5, v7, v9, v3, v4, v8, v9)",
        )
        .replace(
            "  return v55\n}",
            "  return v55\nblock4:\n  return v9\n}",
        );
    let m = passes(&retype_src, &["slp", "dce"]);
    let f = m.body(m.decls.func_by_name("sim").unwrap()).unwrap();
    assert!(f.invoking_call(f.entry_block().unwrap()).is_some());

    let pack_base = r#"
unwind
func @noop(i64) local {
block0(x: i64):
  return
}
func @pack_inv(i64, f64, f64, f64, f64) -> f64 local {
block0(n: i64, a0: f64, b0: f64, c0: f64, d0: f64):
  zero = iconst.i64 0
  call @noop(n)
  invoke block4, unwind block1(zero, a0, b0, c0, d0)
block1(i: i64, a: f64, b: f64, c: f64, d: f64):
  go = icmp ult i, n
  brif go, block2, block3
block2:
  a1 = fadd a, c
  b1 = fadd b, d
  a2 = fmul a1, c
  b2 = fmul b1, d
  a3 = fsub a2, c
  b3 = fsub b2, d
  one = iconst.i64 1
  ni = iadd i, one
  jump block1(ni, a3, b3, c, d)
block3:
  s = fadd a, b
  return s
block4:
  return a0
}
"#;
    for src in [
        pack_base.to_string(),
        pack_base.replace("invoke block4, unwind block1(zero, a0, b0, c0, d0)", "invoke block1(zero, a0, b0, c0, d0), unwind block4"),
    ] {
        let m = passes(&src, &["slp", "dce"]);
        let t = text(&m, "pack_inv");
        assert_has(&t, "vfadd.f64x2");
        let f = m.body(m.decls.func_by_name("pack_inv").unwrap()).unwrap();
        assert!(f.invoking_call(f.entry_block().unwrap()).is_some(), "{t}");
    }

    let post_call = pack_base
        .replace(
            "func @noop(i64) local {\nblock0(x: i64):\n  return\n}",
            "func @idf(f64) -> f64 local {\nblock0(x: f64):\n  return x\n}",
        )
        .replace(
            "  call @noop(n)\n  invoke block4, unwind block1(zero, a0, b0, c0, d0)",
            "  t = call @idf(a0)\n  a_post = fadd t, c0\n  invoke block1(zero, a_post, b0, c0, d0), unwind block4",
        );
    let mut m = forge_ir::parse::parse_module(&post_call).unwrap();
    let id = m.decls.func_by_name("pack_inv").unwrap();
    {
        let f = m.bodies[id.index()].as_mut().unwrap();
        let cx = PassCtx { decls: &m.decls, level: crate::OptLevel::O2, attrs: None };
        assert!(crate::run_pass("slp", f, &cx));
        forge_ir::unwind::split_invoke_tails(f);
        crate::run_pass("dce", f, &cx);
    }
    forge_ir::verify::verify_module(&m).unwrap();
    let t = text(&m, "pack_inv");
    assert_has(&t, "vfadd.f64x2");
    let f = m.body(id).unwrap();
    assert!(f.invoking_call(f.entry_block().unwrap()).is_some(), "{t}");
}

#[test]
fn msvc_cleanups_resume_into_catch_pads_and_handlers_still_jump() {
    // block2 is a cleanup that resumes into the catch pad block4; block5
    // is a handler (an inlined cleanup under a catching call) resuming
    // into the same pad. With MSVC funclets the cleanup keeps its resume.
    let src = r#"
unwind
decl @__forge_test_throw(i64) import cold
decl @_Unwind_Resume(ptr) import cold
decl @sink(i64) import nounwind
func @f(i64) -> i64 export {
block0(v0: i64):
  v10 = iconst.i64 1
  v11 = band v0, v10
  call @__forge_test_throw(v11)
  invoke block1, unwind block2
block1:
  v12 = iconst.i64 2
  v13 = band v0, v12
  call @__forge_test_throw(v13)
  invoke block6, catch block5
block6:
  return v0
block2: cold
  v1 = landingpad
  call @sink(v0)
  call @_Unwind_Resume(v1)
  invoke block3, catch block4
block5: cold
  v5 = landingpad
  call @sink(v13)
  call @_Unwind_Resume(v5)
  invoke block3, catch block4
block3: cold
  trap 1
block4: cold
  v2 = landingpad
  v3 = iconst.i64 -1
  return v3
}
"#;
    let runs: Vec<_> = (0..4).map(|x| ("f", vec![Val::i64(x)])).collect();
    for msvc in [false, true] {
        let mut m = parse(src);
        m.decls.msvc_eh = msvc;
        let decls = m.decls.clone();
        let cx = PassCtx { decls: &decls, level: OptLevel::O2, attrs: None };
        let f = m.bodies.iter_mut().flatten().next().unwrap();
        assert!(crate::cfg_simplify::chain_resumes(f, &cx));
        forge_ir::verify::verify_function(f, Some(&decls)).unwrap();
        check_runs(src, &m, &runs);
        let t = text(&m, "f");
        assert_eq!(t.matches("call @_Unwind_Resume").count(), usize::from(msvc), "msvc: {msvc}\n{t}");
    }
}

#[test]
fn wasm_cleanups_resume_into_catch_pads_and_still_jump_into_cleanups() {
    // block2 is a cleanup that resumes into the catch pad block4, and so
    // does block5, the cleanup of a body inlined under the catching call.
    // block7 resumes into the cleanup block9 under a call that does not
    // catch. With WebAssembly exception handling only block7 jumps: a
    // cleanup that continued in the handler would be entered as the
    // handler is, by Rust's exceptions only, and those of the embedder
    // would skip it.
    let src = r#"
unwind
decl @__forge_test_throw(i64) import cold
decl @_Unwind_Resume(ptr) import cold
decl @sink(i64) import nounwind
func @f(i64) -> i64 export {
block0(v0: i64):
  v10 = iconst.i64 1
  v11 = band v0, v10
  call @__forge_test_throw(v11)
  invoke block1, unwind block2
block1:
  v12 = iconst.i64 2
  v13 = band v0, v12
  call @__forge_test_throw(v13)
  invoke block6, catch block5
block6:
  v14 = iconst.i64 4
  v15 = band v0, v14
  call @__forge_test_throw(v15)
  invoke block8, unwind block7
block8:
  return v0
block2: cold
  v1 = landingpad
  call @sink(v0)
  call @_Unwind_Resume(v1)
  invoke block3, catch block4
block5: cold
  v5 = landingpad
  call @sink(v13)
  call @_Unwind_Resume(v5)
  invoke block3, catch block4
block7: cold
  v7 = landingpad
  call @sink(v15)
  call @_Unwind_Resume(v7)
  invoke block3, unwind block9
block3: cold
  trap 1
block4: cold
  v2 = landingpad
  v3 = iconst.i64 -1
  return v3
block9: cold
  v9 = landingpad
  call @sink(v10)
  call @_Unwind_Resume(v9)
  trap 1
}
"#;
    let runs: Vec<_> = (0..8).map(|x| ("f", vec![Val::i64(x)])).collect();
    for wasm_eh in [false, true] {
        let mut m = parse(src);
        m.decls.wasm_features.set(forge_ir::WasmFeatures::EXCEPTION_HANDLING, wasm_eh);
        let decls = m.decls.clone();
        let cx = PassCtx { decls: &decls, level: OptLevel::O2, attrs: None };
        let f = m.bodies.iter_mut().flatten().next().unwrap();
        assert!(crate::cfg_simplify::chain_resumes(f, &cx));
        forge_ir::verify::verify_function(f, Some(&decls)).unwrap();
        // Repeating the pass leaves the resumes it kept.
        assert!(!crate::cfg_simplify::chain_resumes(f, &cx));
        check_runs(src, &m, &runs);
        let t = text(&m, "f");
        // The resume that ends block9 stays; those into block4 stay with
        // the feature, each still under its catching call, next to the
        // one of block1. The unwind edge of block7 is gone either way.
        let kept = if wasm_eh { 2 } else { 0 };
        assert_eq!(t.matches("call @_Unwind_Resume").count(), 1 + kept, "wasm_eh: {wasm_eh}\n{t}");
        assert_eq!(t.matches(", catch block").count(), 1 + kept, "wasm_eh: {wasm_eh}\n{t}");
        assert_eq!(t.matches(", unwind block").count(), 2, "wasm_eh: {wasm_eh}\n{t}");
    }
}

#[test]
fn msvc_catching_bodies_stay_out_of_cleanup_code() {
    let src = r#"
unwind
decl @__forge_test_throw(i64) import cold
decl @_Unwind_Resume(ptr) import cold
decl @sink(i64) import nounwind
func @guard(i64) -> i64 local alwaysinline {
block0(v0: i64):
  call @__forge_test_throw(v0)
  invoke block1, catch block2
block1:
  return v0
block2: cold
  v1 = landingpad
  v2 = iconst.i64 -1
  return v2
}
func @f(i64) -> i64 export {
block0(v0: i64):
  v10 = iconst.i64 1
  v11 = band v0, v10
  call @__forge_test_throw(v11)
  invoke block1, unwind block2
block1:
  v4 = call @guard(v0)
  return v4
block2: cold
  v1 = landingpad
  v12 = iconst.i64 2
  v13 = band v0, v12
  v3 = call @guard(v13)
  call @sink(v3)
  call @_Unwind_Resume(v1)
  trap 1
}
"#;
    let runs: Vec<_> = (0..4).map(|x| ("f", vec![Val::i64(x)])).collect();
    for (triple, msvc) in [("x86_64-pc-windows-gnu", false), ("x86_64-pc-windows-msvc", true)] {
        let mut m = parse(src);
        crate::optimize_module_hooked_for_target(&mut m, OptLevel::O2, None, triple, crate::InlinePolicy::Default);
        assert_eq!(m.decls.msvc_eh, msvc);
        forge_ir::verify::verify_module(&m).unwrap();
        check_runs(src, &m, &runs);
        let t = text(&m, "f");
        // The call in normal code is inlined either way.
        assert_eq!(t.matches("call @guard").count(), usize::from(msvc), "msvc: {msvc}\n{t}");
    }
}

#[test]
fn msvc_cleanup_inside_catch_handler_resumes_into_nested_catch() {
    // block2 is a catch handler whose invoke unwinds to cleanup block4, which
    // resumes into a nested catch pad block6. With MSVC funclets the cleanup
    // keeps its resume through full optimization rather than jumping directly
    // into block6.
    let src = r#"
unwind
decl @__forge_test_throw(i64) import cold
decl @_Unwind_Resume(ptr) import cold
decl @sink(i64) import nounwind
func @f(i64) -> i64 export {
block0(v0: i64):
  v10 = iconst.i64 1
  v11 = band v0, v10
  call @__forge_test_throw(v11)
  invoke block1, catch block2
block1:
  return v0
block2: cold
  v1 = landingpad
  v12 = iconst.i64 2
  v13 = band v0, v12
  call @__forge_test_throw(v13)
  invoke block3, unwind block4
block3: cold
  v2 = iconst.i64 -1
  return v2
block4: cold
  v3 = landingpad
  call @sink(v0)
  call @_Unwind_Resume(v3)
  invoke block5, catch block6
block5: cold
  trap 1
block6: cold
  v4 = landingpad
  v5 = iconst.i64 -2
  return v5
}
"#;
    let runs: Vec<_> = (0..4).map(|x| ("f", vec![Val::i64(x)])).collect();
    for (triple, msvc) in [("x86_64-pc-windows-gnu", false), ("x86_64-pc-windows-msvc", true)] {
        let mut m = parse(src);
        crate::optimize_module_hooked_for_target(&mut m, OptLevel::O2, None, triple, crate::InlinePolicy::Default);
        assert_eq!(m.decls.msvc_eh, msvc);
        forge_ir::verify::verify_module(&m).unwrap();
        check_runs(src, &m, &runs);
        let t = text(&m, "f");
        assert_eq!(t.matches("call @_Unwind_Resume").count(), usize::from(msvc), "msvc: {msvc}\n{t}");
    }
}

#[test]
fn msvc_catching_bodies_stay_out_of_transitive_cleanup_code() {
    // @outer's cleanup calls @mid, which calls catching @guard. After @guard
    // inlines into @mid (or if @mid were inlined first), MSVC keeps the
    // catching call out of @outer's cleanup code.
    let src = r#"
unwind
decl @__forge_test_throw(i64) import cold
decl @_Unwind_Resume(ptr) import cold
decl @sink(i64) import nounwind
func @guard(i64) -> i64 local alwaysinline {
block0(v0: i64):
  call @__forge_test_throw(v0)
  invoke block1, catch block2
block1:
  return v0
block2: cold
  v1 = landingpad
  v2 = iconst.i64 -1
  return v2
}
func @mid(i64) -> i64 local alwaysinline {
block0(v0: i64):
  v1 = call @guard(v0)
  v2 = iconst.i64 1
  v3 = iadd v1, v2
  return v3
}
func @outer(i64) -> i64 export {
block0(v0: i64):
  v10 = iconst.i64 1
  v11 = band v0, v10
  call @__forge_test_throw(v11)
  invoke block1, unwind block2
block1:
  v4 = call @mid(v0)
  return v4
block2: cold
  v1 = landingpad
  v12 = iconst.i64 2
  v13 = band v0, v12
  v3 = call @mid(v13)
  call @sink(v3)
  call @_Unwind_Resume(v1)
  trap 1
}
"#;
    let runs: Vec<_> = (0..4).map(|x| ("outer", vec![Val::i64(x)])).collect();
    for (triple, msvc) in [("x86_64-pc-windows-gnu", false), ("x86_64-pc-windows-msvc", true)] {
        let mut m = parse(src);
        crate::optimize_module_hooked_for_target(&mut m, OptLevel::O2, None, triple, crate::InlinePolicy::Default);
        assert_eq!(m.decls.msvc_eh, msvc);
        forge_ir::verify::verify_module(&m).unwrap();
        check_runs(src, &m, &runs);
        let f = m.body(m.decls.func_by_name("outer").unwrap()).unwrap();
        let pad = forge_ir::unwind::cleanup_blocks(f);
        let catch_in_cleanup = f.layout.iter().any(|&b| {
            pad.get(b.index()).copied().unwrap_or(false)
                && f.terminator(b).is_some_and(|t| matches!(f.inst(t), InstData::Invoke { catch: true, .. }))
        });
        let t = text(&m, "outer");
        assert_eq!(catch_in_cleanup, !msvc, "msvc: {msvc}\n{t}");
        let kept_calls = t.matches("call @mid").count() + t.matches("call @guard").count();
        assert_eq!(kept_calls, usize::from(msvc), "msvc: {msvc}\n{t}");
    }
}

/// The bounds check of a promoted allocation adds a load/store offset to the
/// offset derived for its address. A derived offset near `i64::MAX` plus one
/// must not overflow: the access is outside the allocation, so nothing is
/// promoted.
#[test]
fn heap2stack_huge_derived_offset_does_not_overflow() {
    let src = r#"
decl @__rust_alloc(i64, i64) -> i64 import
decl @__rust_dealloc(i64, i64, i64) import
func @f(i64) -> i64 export {
block0(v0: i64):
  v1 = iconst.i64 8
  v2 = iconst.i64 8
  v3 = call @__rust_alloc(v1, v2)
  v4 = iconst.i64 9223372036854775807
  v5 = iadd v3, v4
  v6 = load.i64 v5+1
  call @__rust_dealloc(v3, v1, v2)
  return v6
}
"#;
    let m = passes(src, &["heap2stack"]);
    let t = text(&m, "f");
    assert_has(&t, "__rust_alloc");
}

/// A loop parameter carries `p + 2^31`; the access at `x - (2^31 - 8)` reads
/// `p + 8`, in bounds. Rewriting the parameter as a `stack_addr` must not
/// narrow that offset to `i32` (`2^31` as `i32` is `-2^31`: the load then
/// reads 4 GiB below the slot). The store in the loop keeps `cse` from
/// forwarding the load to the store before the loop.
#[test]
fn heap2stack_keeps_a_param_offset_that_does_not_fit_i32() {
    let src = r#"
decl @__rust_alloc(i64, i64) -> i64 import
decl @__rust_dealloc(i64, i64, i64) import
func @f(i8) -> i64 export {
block0(c: i8):
  sz = iconst.i64 24
  al = iconst.i64 8
  p = call @__rust_alloc(sz, al)
  seven = iconst.i64 7
  store seven, p+8
  big = iconst.i64 2147483648
  z = iconst.i64 0
  brif c, blockA, blockB
blockA:
  qa = iadd p, big
  jump block1(qa, z)
blockB:
  qb = iadd p, big
  jump block1(qb, z)
block1(x: i64, i: i64):
  v = load.i64 x-2147483640
  store i, p+8
  one = iconst.i64 1
  ni = iadd i, one
  cont = icmp ult ni, one
  brif cont, block1(x, ni), block2(v)
block2(r: i64):
  call @__rust_dealloc(p, sz, al)
  return r
}
"#;
    let orig = parse(src);
    let want = vec![7u128];
    assert_eq!(eval_with_alloc(&orig, "f", &[Val::i8(1)]), want);
    let m = passes(src, &["heap2stack"]);
    assert_eq!(eval_with_alloc(&m, "f", &[Val::i8(1)]), want, "heap2stack miscompiles:\n{}", text(&m, "f"));
    for level in [OptLevel::O2, OptLevel::O3] {
        let mut m = orig.clone();
        optimize_module(&mut m, level);
        verify_module(&m).unwrap();
        assert_eq!(eval_with_alloc(&m, "f", &[Val::i8(1)]), want, "{level:?} miscompiles:\n{}", text(&m, "f"));
    }
}

#[test]
fn merge_funcs_keeps_distinct_function_alignment() {
    let src = r#"
func @a(i64) -> i64 export align 4096 {
block0(v0: i64):
  v1 = iconst.i64 11
  v2 = iadd v0, v1
  v3 = iconst.i64 3
  v4 = imul v2, v3
  v5 = iconst.i64 7
  v6 = bxor v4, v5
  return v6
}
func @b(i64) -> i64 export {
block0(v0: i64):
  v1 = iconst.i64 11
  v2 = iadd v0, v1
  v3 = iconst.i64 3
  v4 = imul v2, v3
  v5 = iconst.i64 7
  v6 = bxor v4, v5
  return v6
}
"#;
    let mut m = parse(src);
    crate::optimize_module(&mut m, OptLevel::O2);
    forge_ir::verify::verify_module(&m).unwrap();
    let a = m.decls.func_by_name("a").unwrap();
    let b = m.decls.func_by_name("b").unwrap();
    assert_eq!(m.decls.func(a).align, 4096);
    assert_eq!(m.decls.func(b).align, 0);
}

/// A promoted heap allocation is remembered in `heap_promoted`, which the
/// text format now writes even when the body is not `pre_opt`: a body read
/// back must not get a second budget.
#[test]
fn heap_promoted_survives_the_opt_pipeline_text() {
    let m = passes(HEAP_TEMPS, &["heap2stack"]);
    let id = m.decls.func_by_name("boxed").unwrap();
    let f = m.body(id).unwrap();
    assert!(f.heap_promoted > 0, "expected a promotion\n{f}");
    let text = function_to_string(f, Some(&m.decls));
    assert!(text.contains("heap_promoted"), "{text}");
    let back = forge_ir::parse::parse_function(&text, &m.decls).unwrap();
    assert_eq!(back.heap_promoted, f.heap_promoted);
    assert!(!back.pre_opt);
}

/// A copy out of a slot whose address is derived near `i64::MIN` must not
/// overflow the range arithmetic of narrow copies: the copied range does not
/// meet the bytes written to the slot, so the copy goes.
#[test]
fn narrow_copy_huge_derived_offset_does_not_overflow() {
    let src = r#"
func @f() -> i64 export {
  ss0 = slot 64 align 8
  ss1 = slot 64 align 8
block0:
  a0 = stack_addr ss0
  a1 = stack_addr ss1
  c = iconst.i64 1
  store c, a0
  min = iconst.i64 -9223372036854775808
  s = iadd a0, min
  k = iconst.i64 64
  memcpy a1, s, k
  r = load.i64 a0
  return r
}
"#;
    let m = passes(src, &["memcpyopt"]);
    assert_not(&text(&m, "f"), "memcpy");
}

/// A copy destination derived near `i64::MAX` must not overflow the relative
/// offset merge computes for an access it would move: the access is outside
/// the destination slot, so the merge is skipped and the copy stays.
#[test]
fn merged_copy_huge_derived_offset_does_not_overflow() {
    let src = r#"
func @f() -> i64 export {
  ss0 = slot 64 align 8
  ss1 = slot 64 align 8
block0:
  a0 = stack_addr ss0
  a1 = stack_addr ss1
  c = iconst.i64 1
  store c, a0+8
  x = load.i64 a0
  max = iconst.i64 9223372036854775807
  d = iadd a1, max
  k = iconst.i64 64
  memcpy d, a0, k
  r = load.i64 a1
  return r
}
"#;
    let m = passes(src, &["memcpyopt"]);
    assert_has(&text(&m, "f"), "memcpy");
}

#[test]
fn heap2stack_keeps_volatile_accesses() {
    let src = r#"
decl @__rust_alloc(i64, i64) -> i64 import
decl @__rust_dealloc(i64, i64, i64) import
func @volatile_store(i64) export {
block0(v0: i64):
  v1 = iconst.i64 8
  v2 = iconst.i64 8
  v3 = call @__rust_alloc(v1, v2)
  store volatile v0, v3
  call @__rust_dealloc(v3, v1, v2)
  return
}
func @volatile_load(i64) -> i64 export {
block0(v0: i64):
  v1 = iconst.i64 8
  v2 = iconst.i64 8
  v3 = call @__rust_alloc(v1, v2)
  store v0, v3
  v4 = load.i64 volatile v3
  call @__rust_dealloc(v3, v1, v2)
  return v4
}
"#;
    let m = passes(src, &["heap2stack"]);
    let t = text(&m, "volatile_store");
    assert_has(&t, "store volatile");
    assert_has(&t, "call @__rust_alloc");
    let t = text(&m, "volatile_load");
    assert_has(&t, "load.i64 volatile");
    assert_has(&t, "call @__rust_alloc");
}

/// A `[u64; 4]` state filled word by word, updated two words at a time in
/// a loop and read back word by word (`xxh3`'s accumulators): `tail` runs
/// before the words are read back.
fn mixed_state(entry: &str, tail: &str) -> String {
    format!(
        r#"
func @bump(i64) local noinline {{
block0(v0: i64):
  v1 = load.i64 notrap v0+8
  v2 = iconst.i64 1000
  v3 = iadd v1, v2
  store notrap v3, v0+8
  return
}}
func @mix(v128, i64) -> i64 export {{
  ss0 = slot 32 align 16
block0(v0: v128, v1: i64):
  v2 = stack_addr ss0
  v3 = iconst.i64 11
  v4 = iconst.i64 22
  v5 = iconst.i64 33
  store notrap v3, v2
  store notrap v4, v2+8
  store notrap v5, v2+16
  store notrap v1, v2+24
{entry}  v7 = iconst.i64 0
  jump block1(v7)
block1(v8: i64):
  v9 = icmp ult v8, v1
  brif v9, block2, block3
block2:
  v14 = load.v128 notrap v2
  v15 = viadd.i64x2 v0, v14
  store notrap v15, v2
  v17 = load.v128 notrap v2+16
  v18 = viadd.i64x2 v15, v17
  store notrap v18, v2+16
  v19 = iconst.i64 1
  v20 = iadd v8, v19
  jump block1(v20)
block3:
{tail}  v21 = load.i64 notrap v2
  v22 = load.i64 notrap v2+8
  v23 = load.i64 notrap v2+16
  v24 = load.i64 notrap v2+24
  v25 = bxor v21, v22
  v26 = isub v25, v23
  v27 = iadd v26, v24
  return v27
}}
"#
    )
}

fn mixed_state_runs() -> Vec<(&'static str, Vec<Val>)> {
    let step = Val::new(forge_ir::Type::V128, 0x0123_4567_89ab_cdef_fedc_ba98_7654_3210);
    [0, 1, 2, 7].into_iter().map(|n| ("mix", vec![step, Val::i64(n)])).collect()
}

/// The text of block `name` of a printed function.
fn block_text<'a>(t: &'a str, name: &str) -> &'a str {
    let start = t.find(&format!("\n{name}")).unwrap_or_else(|| panic!("no {name} in:\n{t}")) + 1;
    let len = t[start..].find("\nblock").map_or(t.len() - start, |n| n + 1);
    &t[start..start + len]
}

#[test]
fn state_written_as_words_and_updated_as_vectors_leaves_the_stack() {
    let src = mixed_state("", "");
    let m = passes(&src, &["sroa"]);
    check_runs(&src, &m, &mixed_state_runs());
    let t = text(&m, "mix");
    assert_not(&t, "stack_addr");
    assert_not(&t, "load");
    assert_not(&t, "store");
    // The loop carries two vectors and neither extracts nor inserts.
    assert_eq!(count(block_text(&t, "block1"), ": v128"), 2, "{t}");
    assert_not(block_text(&t, "block2"), "lane");
    assert_eq!(count(block_text(&t, "block0"), "insertlane.i64x2"), 4, "{t}");
    assert_eq!(count(block_text(&t, "block3"), "extractlane.i64x2"), 4, "{t}");
    // The constant words fold into the vectors.
    let m = opt(&src, OptLevel::O2, &mixed_state_runs());
    let t = text(&m, "mix");
    assert_not(&t, "stack_addr");
    assert_has(&t, "vconst 0xb, 0x16");
}

#[test]
fn state_escaping_after_its_loop_is_stored_once_on_the_way_out() {
    let src = mixed_state("", "  call @bump(v2)\n");
    let m = passes(&src, &["sroa"]);
    check_runs(&src, &m, &mixed_state_runs());
    let t = text(&m, "mix");
    // The loop still runs on values. Both vectors are stored where the
    // address escapes, and the code after it reads memory.
    assert_not(block_text(&t, "block2"), "load");
    assert_not(block_text(&t, "block2"), "store");
    assert_eq!(count(&t, "store notrap aligned stack"), 2, "{t}");
    assert_eq!(count(block_text(&t, "block3"), "load.i64"), 4, "{t}");
}

#[test]
fn state_that_escapes_first_or_is_volatile_stays_in_memory() {
    let escaped = mixed_state("  call @bump(v2)\n", "");
    let m = passes(&escaped, &["sroa"]);
    check_runs(&escaped, &m, &mixed_state_runs());
    assert_eq!(count(&text(&m, "mix"), "load.v128"), 2);
    let volatile = mixed_state("", "").replace("v14 = load.v128 notrap v2", "v14 = load.v128 volatile v2");
    let m = passes(&volatile, &["sroa"]);
    let t = text(&m, "mix");
    assert_has(&t, "load.v128 volatile");
    assert_eq!(count(&t, "store"), 6, "{t}");
}

#[test]
fn a_word_across_two_lanes_keeps_its_vector_in_memory() {
    // The word at byte 4 is no lane of the vector at byte 0: those 16
    // bytes stay in the slot. The other vector is independent of them.
    let src = mixed_state("", "").replace("v21 = load.i64 notrap v2\n", "v21 = load.i64 notrap v2+4\n");
    let m = passes(&src, &["sroa"]);
    check_runs(&src, &m, &mixed_state_runs());
    let t = text(&m, "mix");
    assert_has(&t, "stack_addr");
    assert_eq!(count(&t, "load.v128"), 1, "{t}");
    assert_eq!(count(block_text(&t, "block1"), ": v128"), 1, "{t}");
}

#[test]
fn lanes_of_four_bytes_and_floats_are_extracted_and_inserted() {
    let src = r#"
func @lanes(i32, i32, f64, v128) -> f64, i32, v128 export {
  ss0 = slot 32 align 16
block0(v0: i32, v1: i32, v2: f64, v3: v128):
  v4 = stack_addr ss0
  store notrap v3, v4
  store notrap v0, v4+4
  store notrap v2, v4+8
  v5 = load.v128 notrap v4
  v6 = load.f64 notrap v4+8
  v7 = load.i32 notrap v4
  store notrap v1, v4+28
  v8 = load.v128 notrap v4+16
  return v6, v7, v8
}
"#;
    let m = passes(src, &["sroa"]);
    let runs = [("lanes", vec![Val::i32(-7), Val::i32(9), Val::new(forge_ir::Type::F64, 2.5f64.to_bits().into()), Val::new(forge_ir::Type::V128, u128::MAX / 3)])];
    check_runs(src, &m, &runs);
    let t = text(&m, "lanes");
    assert_not(&t, "stack_addr");
    assert_has(&t, "insertlane.i32x4");
    assert_has(&t, "insertlane.f64x2");
    assert_has(&t, "extractlane.f64x2");
    assert_has(&t, "extractlane.i32x4");
    // Only one lane of the second vector is ever written: it is inserted
    // into zeros, not into a value that was never stored.
    assert_has(&t, "vconst 0x0, 0x0");
    opt(src, OptLevel::O2, &runs);
}

#[test]
fn a_vector_slot_read_as_an_i128_and_as_words_converts_once() {
    let src = r#"
func @wide(v128, i64, i128) -> i128, i64, v128 export {
  ss0 = slot 16 align 16
block0(v0: v128, v1: i64, v2: i128):
  v3 = stack_addr ss0
  store notrap v0, v3
  store notrap v1, v3+8
  v4 = load.i128 notrap v3
  v5 = load.i64 notrap v3
  store notrap v2, v3
  v6 = load.v128 notrap v3
  return v4, v5, v6
}
"#;
    let runs = [("wide", vec![Val::new(forge_ir::Type::V128, u128::MAX / 5), Val::i64(-9), Val::i128(0x0123_4567_89ab_cdef_0fed_cba9_8765_4321)])];
    let m = passes(src, &["sroa"]);
    check_runs(src, &m, &runs);
    let t = text(&m, "wide");
    assert_not(&t, "stack_addr");
    assert_has(&t, "insertlane.i64x2 v0, v1, 1");
    assert_has(&t, "bitcast.i128");
    assert_has(&t, "bitcast.v128 v2");
    opt(src, OptLevel::O2, &runs);
}

#[test]
fn an_i128_taken_apart_or_built_through_a_slot_is_two_words() {
    let src = r#"
func @halves(i128) -> i64 export {
  ss0 = slot 16 align 16
block0(v0: i128):
  v1 = stack_addr ss0
  store notrap v0, v1
  v2 = load.i64 notrap v1
  v3 = load.i64 notrap v1+8
  v4 = isub v2, v3
  return v4
}
func @pair(i64, i64) -> i128 export {
  ss0 = slot 16 align 16
block0(v0: i64, v1: i64):
  v2 = stack_addr ss0
  store notrap v0, v2
  store notrap v1, v2+8
  v3 = load.i128 notrap v2
  return v3
}
func @quarter(i128) -> i32 export {
  ss0 = slot 16 align 16
block0(v0: i128):
  v1 = stack_addr ss0
  store notrap v0, v1
  v2 = load.i32 notrap v1+4
  return v2
}
"#;
    let x = Val::i128(0x0123_4567_89ab_cdef_0fed_cba9_8765_4321);
    let runs = [("halves", vec![x]), ("pair", vec![Val::i64(-2), Val::i64(77)]), ("quarter", vec![x])];
    let m = passes(src, &["sroa", "instcombine", "dce"]);
    check_runs(src, &m, &runs);
    for name in ["halves", "pair"] {
        let t = text(&m, name);
        assert_not(&t, "stack_addr");
        assert_not(&t, "load");
        assert_not(&t, "store");
    }
    // A read that is not one of the two words: the `i128` is not split.
    assert_has(&text(&m, "quarter"), "store notrap v0");
    opt(src, OptLevel::O2, &runs);
}

#[test]
fn two_adjacent_words_joined_for_a_vector_are_one_vector_load() {
    let src = r#"
data @bytes local rodata align 1 = "0123456789abcdefghijklmnopqrstuv"
func @block(i64) -> v128 export {
block0(v9: i64):
  v0 = symbol_addr @bytes
  v1 = load.i64 notrap v0+3
  v2 = load.i64 notrap v0+11
  v3 = uext.i128 v1
  v4 = uext.i128 v2
  v5 = iconst.i128 64
  v6 = ishl v4, v5
  v7 = bor v6, v3
  v8 = bitcast.v128 v7
  return v8
}
"#;
    let runs = [("block", vec![Val::i64(0)])];
    let m = passes(src, &["instcombine", "dce"]);
    check_runs(src, &m, &runs);
    let t = text(&m, "block");
    assert_has(&t, "load.v128 notrap");
    assert_eq!(count(&t, "load"), 1, "{t}");
    // Words that are not adjacent, or with a write between their loads.
    for changed in [
        src.replace("v0+11", "v0+12"),
        src.replace("  v2 = load", "  store notrap v9, v9\n  v2 = load"),
        src.replace("load.i64 notrap v0+11", "load.i64 volatile v0+11"),
    ] {
        let m = passes(&changed, &["instcombine", "dce"]);
        assert_not(&text(&m, "block"), "load.v128");
    }
}

/// A `u128` loop state updated by a vector add, as `ahash` keeps its keys.
const VECTOR_STATE: &str = r#"
func @keys(i128, v128, i64) -> i64 export {
block0(v0: i128, v1: v128, v2: i64):
  v3 = iconst.i64 0
  jump block1(v0, v3)
block1(v4: i128, v5: i64):
  v6 = icmp ult v5, v2
  brif v6, block2, block3
block2:
  v7 = bitcast.v128 v4
  v8 = viadd.i64x2 v7, v1
  v9 = bitcast.i128 v8
  v10 = iconst.i64 1
  v11 = iadd v5, v10
  jump block1(v9, v11)
block3:
  v12 = trunc.i64 v4
  v13 = iconst.i128 64
  v14 = ushr v4, v13
  v15 = trunc.i64 v14
  v16 = bxor v12, v15
  return v16
}
"#;

fn vector_state_runs() -> Vec<(&'static str, Vec<Val>)> {
    let step = Val::new(forge_ir::Type::V128, 0x0000_0000_0000_0003_ffff_ffff_ffff_fff0);
    [0, 1, 5].into_iter().map(|n| ("keys", vec![Val::i128(0x1111_2222_3333_4444_5555_6666_7777_8888), step, Val::i64(n)])).collect()
}

#[test]
fn an_i128_loop_state_used_as_a_vector_is_carried_as_one() {
    let m = passes(VECTOR_STATE, &["slp", "dce"]);
    check_runs(VECTOR_STATE, &m, &vector_state_runs());
    let t = text(&m, "keys");
    // One conversion on the way in and one on the way out, none in the loop.
    assert_has(block_text(&t, "block0"), "bitcast.v128 v0");
    assert_eq!(count(block_text(&t, "block1"), ": v128"), 1, "{t}");
    assert_not(block_text(&t, "block2"), "bitcast");
    assert_eq!(count(block_text(&t, "block3"), "bitcast.i128"), 1, "{t}");
    opt(VECTOR_STATE, OptLevel::O3, &vector_state_runs());
}

#[test]
fn an_i128_loop_state_that_comes_around_as_an_integer_stays_one() {
    // The next state is computed on the integer: retyping the param would
    // add a conversion on every iteration.
    let src = VECTOR_STATE.replace("  v9 = bitcast.i128 v8\n", "  v90 = bitcast.i128 v8\n  v9 = iadd v90, v4\n");
    let m = passes(&src, &["slp", "dce"]);
    check_runs(&src, &m, &vector_state_runs());
    assert_has(block_text(&text(&m, "keys"), "block1"), ": i128");
    // Read as an integer inside the loop too: that read converts back.
    let src = VECTOR_STATE.replace("  v11 = iadd v5, v10\n", "  v90 = trunc.i64 v4\n  v91 = band v90, v10\n  v11 = iadd v91, v10\n");
    let m = passes(&src, &["slp", "dce"]);
    check_runs(&src, &m, &vector_state_runs());
    let t = text(&m, "keys");
    assert_eq!(count(block_text(&t, "block1"), ": v128"), 1, "{t}");
    assert_eq!(count(block_text(&t, "block2"), "bitcast.i128"), 1, "{t}");
}

const TRE_FIB: &str = r#"
func @fib(i64) -> i64 export {
block0(v0: i64):
  v1 = iconst.i64 2
  v2 = icmp ult v0, v1
  brif v2, block1, block2
block1:
  return v0
block2:
  v3 = iconst.i64 1
  v4 = isub v0, v3
  v5 = call @fib(v4)
  v6 = isub v0, v1
  v7 = call @fib(v6)
  v8 = iadd v5, v7
  return v8
}
"#;

fn tre_runs(name: &'static str, xs: &[i64]) -> Vec<(&'static str, Vec<Val>)> {
    xs.iter().map(|&x| (name, vec![Val::i64(x)])).collect()
}

#[test]
fn tre_turns_the_last_call_of_a_sum_into_a_loop() {
    // `fib(n - 1) + fib(n - 2)`: the second call becomes a jump back with
    // `acc + fib(n - 1)`, the base case returns `acc + n`.
    let m = passes(TRE_FIB, &["tre"]);
    check_runs(TRE_FIB, &m, &tre_runs("fib", &[0, 1, 2, 3, 7, 12, 20]));
    let t = text(&m, "fib");
    assert_eq!(count(&t, "call @fib"), 1, "{t}");
    assert_eq!(count(&t, "iadd"), 2, "{t}");
    assert_has(&t, "iconst.i64 0");
    let m = opt(TRE_FIB, OptLevel::O1, &tre_runs("fib", &[0, 1, 5, 15]));
    assert_eq!(count(&text(&m, "fib"), "call @fib"), 1);
    let m = opt(TRE_FIB, OptLevel::O3, &tre_runs("fib", &[0, 1, 5, 15]));
    assert_eq!(count(&text(&m, "fib"), "call @fib"), 1);
}

#[test]
fn tre_bypasses_only_trivial_recursive_leaves() {
    let runs = tre_runs("fib", &[0, 1, 2, 3, 5, 11, 16]);
    for src in [
        TRE_FIB.to_owned(),
        TRE_FIB.replace("icmp ult", "icmp uge").replace("block1, block2", "block2, block1"),
    ] {
        let m = passes_at(&src, &["tre"], OptLevel::O3);
        check_runs(&src, &m, &runs);
        let t = text(&m, "fib");
        assert_eq!(count(&t, "brif"), 2, "{t}");
        assert_eq!(count(&t, "call @fib"), 1, "{t}");
    }
    // A nontrivial return and a call result also needed by the tail
    // arguments must not be bypassed.
    for src in [
        TRE_FIB.replace("return v0", "r = iadd v0, v1\n  return r"),
        TRE_FIB.replace("v6 = isub v0, v1", "extra = isub v5, v5\n  t = iadd extra, v0\n  v6 = isub t, v1"),
    ] {
        let m = passes_at(&src, &["tre"], OptLevel::O3);
        check_runs(&src, &m, &runs);
        assert_eq!(count(&text(&m, "fib"), "brif"), 1);
    }
}

#[test]
fn tre_bypass_leaf_direct_exit_eliminates_join_block() {
    // Direct-exit leaf bypass (`gap_closure_proofs.lean` §1):
    // For `fib` (`bound = 2, j = 1, k = 2`), the leaf arm exits directly with
    // `acc + 1` instead of jumping to a 2-predecessor join block.
    let m = passes_at(TRE_FIB, &["tre"], OptLevel::O3);
    check_runs(TRE_FIB, &m, &tre_runs("fib", &[0, 1, 2, 3, 4, 5, 10, 18]));
    let t = text(&m, "fib");
    assert_eq!(count(&t, "return"), 2, "base + direct leaf exit:\n{t}");
    assert_eq!(count(&t, "call @fib"), 1, "{t}");

    // Generalized `bound = 3, j = 1, k = 2` on `i32` (both `x = 3 -> (2, 1)` and
    // `x = 4 -> (3, 2)` must preserve exact semantics).
    let gen32 = r#"
func @rec3(i32) -> i32 export {
block0(v0: i32):
  v1 = iconst.i32 3
  v2 = icmp ult v0, v1
  brif v2, block1, block2
block1:
  return v0
block2:
  v3 = iconst.i32 1
  v4 = isub v0, v3
  v5 = call @rec3(v4)
  v6 = iconst.i32 2
  v7 = isub v0, v6
  v8 = call @rec3(v7)
  v9 = iadd v5, v8
  return v9
}
"#;
    let m32 = passes_at(gen32, &["tre"], OptLevel::O3);
    let runs32: Vec<(&'static str, Vec<Val>)> = [0, 1, 2, 3, 4, 5, 8, 12]
        .iter()
        .map(|&x| ("rec3", vec![Val::i32(x)]))
        .collect();
    check_runs(gen32, &m32, &runs32);
    assert_eq!(count(&text(&m32, "rec3"), "return"), 2, "{}", text(&m32, "rec3"));
}

#[test]
fn tre_loops_a_plain_tail_call_and_a_product() {
    // gcd: the call's result is returned as it is.
    let gcd = r#"
func @gcd(i64, i64) -> i64 export {
block0(v0: i64, v1: i64):
  v2 = iconst.i64 0
  v3 = icmp eq v1, v2
  brif v3, block1, block2
block1:
  return v0
block2:
  v4 = urem v0, v1
  v5 = call @gcd(v1, v4)
  return v5
}
"#;
    let m = passes(gcd, &["tre"]);
    let runs: Vec<(&str, Vec<Val>)> = [(48, 18), (17, 5), (0, 9), (9, 0), (1071, 462)].iter().map(|&(a, b)| ("gcd", vec![Val::i64(a), Val::i64(b)])).collect();
    check_runs(gcd, &m, &runs);
    assert_not(&text(&m, "gcd"), "call");
    // factorial: `n * fact(n - 1)` (the operand first), one multiply per return.
    let fact = r#"
func @fact(i32) -> i32 export {
block0(v0: i32):
  v1 = iconst.i32 1
  v2 = icmp ule v0, v1
  brif v2, block1, block2
block1:
  return v1
block2:
  v3 = isub v0, v1
  v4 = call @fact(v3)
  v5 = imul v0, v4
  return v5
}
"#;
    let m = passes(fact, &["tre"]);
    check_runs(fact, &m, &[0, 1, 2, 5, 12, 13, 40].iter().map(|&x| ("fact", vec![Val::new(forge_ir::Type::I32, x)])).collect::<Vec<_>>());
    let t = text(&m, "fact");
    assert_not(&t, "call");
    assert_has(&t, "iconst.i32 1");
}

#[test]
fn tre_leaves_what_it_cannot_reorder() {
    let shapes = [
        // Not associative.
        ("isub", "v8 = isub v5, v7"),
        // The result is used twice.
        ("twice", "v8 = iadd v7, v7"),
    ];
    for (what, line) in shapes {
        let src = TRE_FIB.replace("v8 = iadd v5, v7", line);
        let m = passes(&src, &["tre"]);
        assert_eq!(count(&text(&m, "fib"), "call @fib"), 2, "{what}: {}", text(&m, "fib"));
    }
    // A store after the call would run before the recursion's own.
    let store = TRE_FIB.replace("  v8 = iadd v5, v7\n", "  store v0, v0+0\n  v8 = iadd v5, v7\n");
    let m = passes(&store, &["tre"]);
    assert_eq!(count(&text(&m, "fib"), "call @fib"), 2);
    // A stack slot of the frame could be reachable from the callee.
    let slot = TRE_FIB.replace("block0(v0: i64):\n", "  ss0 = slot 8 align 8\nblock0(v0: i64):\n  v10 = stack_addr ss0\n  store v0, v10+0\n");
    let m = passes(&slot, &["tre"]);
    assert_eq!(count(&text(&m, "fib"), "call @fib"), 2);
    // Another definition may replace a weak one, its calls included.
    let weak = TRE_FIB.replace("export {", "weak {");
    let m = passes(&weak, &["tre"]);
    assert_eq!(count(&text(&m, "fib"), "call @fib"), 2);
}

/// A body shared by an `#[inline(always)]` and an `#[inline(never)]`
/// declaration must not be merged into one function: the call sites of the
/// `never` one would be retargeted to the `always` one and inlined by the
/// late/tiny pass, defeating the hint (and the other way around, an
/// `always` call site could lose its guarantee).
#[test]
fn whole_program_merge_keeps_inline_hints_apart() {
    let mut m = parse(r#"
func @always_callee(i64) -> i64 local alwaysinline {
block0(x: i64):
  y = iadd x, x
  return y
}
func @never_callee(i64) -> i64 local noinline {
block0(x: i64):
  y = iadd x, x
  return y
}
func @hold() -> ptr export {
block0:
  a = symbol_addr @always_callee
  return a
}
func @caller(i64) -> i64 export {
block0(x: i64):
  r = call @never_callee(x)
  return r
}
"#);
    m.decls.whole_program = true;
    let orig = m.clone();
    crate::inline::optimize_module_staged(&mut m, OptLevel::O3, None, false, InlinePolicy::Default);
    verify_module(&m).unwrap();
    let caller = m.body(m.decls.func_by_name("caller").unwrap()).unwrap();
    assert!(
        !caller.insts.iter().any(|i| matches!(i, InstData::Binary { .. })),
        "the #[inline(never)] body was copied into its caller:\n{}",
        function_to_string(caller, Some(&m.decls))
    );
    let id = orig.decls.func_by_name("caller").unwrap();
    let args = [Val::u64(7)];
    let before = run_outcome(&orig, id, &args, 10_000);
    assert!(before.result.is_ok(), "{before:?}");
    check_refines(&before, &run_outcome(&m, id, &args, 10_000)).unwrap();
}

#[test]
fn slot_merge_hoists_a_destination_started_after_the_source_was_built() {
    // `StorageLive(dst)` comes after the temporary is built: hoisting
    // `lifetime_start ss1` ahead of the first rewritten write avoids
    // scrambling them while keeping `lifetime_end ss1` intact for slot
    // coloring.
    let src = r#"
func @f(i64) -> i64 export {
  ss0 = slot 16 align 8
  ss1 = slot 16 align 8
block0(v0: i64):
  v1 = stack_addr ss0
  lifetime_start ss0
  store v0, v1
  store v0, v1+8
  v2 = stack_addr ss1
  lifetime_start ss1
  v3 = iconst.i64 16
  memcpy v2, v1, v3
  lifetime_end ss0
  v4 = load.i64 v2+8
  lifetime_end ss1
  return v4
}
"#;
    let m = passes(src, &["memcpyopt"]);
    let t = text(&m, "f");
    assert_not(&t, "memcpy");
    let start_pos = t.find("lifetime_start ss1").expect("expected hoisted lifetime_start ss1");
    let store_pos = t.find("store v0,").expect("expected rewritten store");
    assert!(start_pos < store_pos, "lifetime_start ss1 must precede rewritten store:\n{t}");
    assert!(t.contains("lifetime_end ss1"), "lifetime_end ss1 must be preserved:\n{t}");
    check_runs(src, &m, &[("f", vec![Val::i64(5)]), ("f", vec![Val::i64(-1)])]);
}

#[test]
fn copy_forwarding_reads_a_temporary_past_its_end_and_unscopes_it() {
    // `x = move t; StorageDead(t)`: reads of `x` read `t`, which then has
    // no markers (it would be dead there).
    let src = r#"
decl @clobber(i64, i64) import
func @f(i64) -> i64 export {
  ss0 = slot 64 align 8
  ss1 = slot 64 align 8
block0(v0: i64):
  v1 = stack_addr ss0
  v2 = iconst.i64 64
  lifetime_start ss0
  call @clobber(v1, v2)
  v3 = stack_addr ss1
  lifetime_start ss1
  memcpy v3, v1, v2
  lifetime_end ss0
  v4 = load.i64 v3+8
  lifetime_end ss1
  return v4
}
"#;
    let m = passes(src, &["memcpyopt"]);
    let t = text(&m, "f");
    assert!(t.contains("load.i64 v1+8"), "{t}");
    assert_not(&t, "lifetime_start ss0");
    assert_not(&t, "lifetime_end ss0");
    check_runs(src, &m, &[("f", vec![Val::i64(5)])]);
}

#[test]
fn build_in_place_reads_a_temporary_past_its_end_and_unscopes_it() {
    // `Some(t)` with `StorageDead(t)` before the wrapper is moved out: the
    // copy of `t` goes straight into the destination, past `t`'s end, and
    // `t` loses its markers.
    let src = r#"
decl @clobber(i64, i64) import
func @wrap(i64, i64) local {
  noalias_args 0
  ss0 = slot 64 align 8
  ss1 = slot 72 align 8
block0(v0: i64, v1: i64):
  v2 = stack_addr ss0
  v3 = iconst.i64 64
  lifetime_start ss0
  call @clobber(v2, v3)
  v4 = stack_addr ss1
  store v1, v4
  v5 = iconst.i64 8
  v6 = iadd v4, v5
  memcpy v6, v2, v3
  lifetime_end ss0
  v7 = iconst.i64 72
  memcpy v0, v4, v7
  return
}
func @run(i64) -> i64 export {
  ss0 = slot 72 align 8
block0(v0: i64):
  v1 = stack_addr ss0
  call @wrap(v1, v0)
  v2 = load.i64 v1
  v3 = load.i64 v1+16
  v4 = load.i64 v1+64
  v5 = iadd v2, v3
  v6 = iadd v5, v4
  return v6
}
"#;
    let m = passes(src, &["memcpyopt"]);
    let t = text(&m, "wrap");
    assert_eq!(count(&t, "memcpy"), 1, "{t}");
    assert_not(&t, "lifetime_start ss0");
    assert_not(&t, "lifetime_end ss0");
    check_runs(src, &m, &[("run", vec![Val::i64(5)])]);
}

#[test]
fn inlined_frames_get_scopes_and_merged_slots_lose_theirs() {
    // Each inlined activation's slot lives from the call to its return.
    let src = r#"
decl @sink_mem(i64, i64) import
decl @clobber(i64, i64) import
func @stage(i64) -> i64 local {
  ss0 = slot 64 align 8
block0(v0: i64):
  v1 = stack_addr ss0
  store v0, v1
  v2 = iconst.i64 64
  call @clobber(v1, v2)
  call @sink_mem(v1, v2)
  v3 = load.i64 v1+8
  return v3
}
func @hot(i64) -> i64 export {
block0(v0: i64):
  v1 = call @stage(v0)
  v2 = call @stage(v1)
  v3 = iadd v1, v2
  return v3
}
"#;
    let m = opt(src, OptLevel::O2, &[("hot", vec![Val::i64(3)])]);
    let t = text(&m, "hot");
    assert_not(&t, "call @stage");
    assert_eq!(count(&t, "lifetime_start"), 2, "{t}");
    assert_eq!(count(&t, "lifetime_end"), 2, "{t}");
    // Two arms' slots that `tailmerge` makes one: neither keeps a scope.
    let src = r#"
decl @sink_mem(i64, i64) import
func @f(i64) -> i64 export {
  ss0 = slot 16 align 8
  ss1 = slot 16 align 8
block0(v0: i64):
  v1 = iconst.i64 16
  brif v0, block1, block2
block1:
  v2 = stack_addr ss0
  lifetime_start ss0
  store v0, v2
  store v0, v2+8
  call @sink_mem(v2, v1)
  lifetime_end ss0
  jump block3
block2:
  v3 = stack_addr ss1
  lifetime_start ss1
  store v0, v3
  store v1, v3+8
  call @sink_mem(v3, v1)
  lifetime_end ss1
  jump block3
block3:
  return v0
}
"#;
    let m = passes(src, &["merge_tails"]);
    let t = text(&m, "f");
    assert_not(&t, "stack_addr ss1");
    assert_not(&t, "lifetime_");
    check_runs(src, &m, &[("f", vec![Val::i64(0)]), ("f", vec![Val::i64(3)])]);
}

/// `@main(n)` filling a 16-slot `i32` array with distinct values and
/// calling `@{callee}(out, a, n)`, `out` a 17-slot array: the shared
/// harness of the `carry_store` tests.
fn carry_harness(callee: &str) -> String {
    let mut s = String::from("func @main(i64) -> i32 export {\n  ss0 = slot 68 align 4\n  ss1 = slot 64 align 4\nblock0(v0: i64):\n  v1 = stack_addr ss0\n  v2 = stack_addr ss1\n");
    for k in 0..8u64 {
        let lo = 3 * k + 1;
        let hi = 5 * k + 2;
        s += &format!("  v{} = iconst.i64 {}\n  store v{}, v2+{}\n", 10 + k, (hi << 32) | lo, 10 + k, 8 * k);
    }
    s += &format!("  v3 = call @{callee}(v1, v2, v0)\n  return v3\n}}\n");
    s
}

/// `out[i + 1] = out[i] + a[i]` (prefix sums, or the row of a 2-row DP):
/// each trip loads what the one before stored. The value goes round in a
/// header parameter, from `out[0]`'s store before the loop, and the load
/// goes. Not when the loop writes anything else, when nothing before the
/// loop says what `out[0]` holds, when the store is not the next trip's
/// element, nor when it is volatile.
#[test]
fn carry_store_passes_the_stored_element_to_the_next_trip() {
    let scan = r#"
decl @touch() import
func @scan(i64, i64, i64) -> i32 export {
block0(v0: i64, v1: i64, v2: i64):
  v3 = iconst.i64 0
  v4 = iconst.i32 7
  store notrap v4, v0
  jump block1(v3)
block1(v5: i64):
  v6 = icmp eq v5, v2
  brif v6, block3, block2
block2:
  v7 = iconst.i64 2
  v8 = ishl v5, v7
  v9 = iadd v0, v8
  v10 = load.i32 notrap v9
  v11 = iadd v1, v8
  v12 = load.i32 notrap v11
  v13 = iadd v10, v12
  store notrap v13, v9+4
  v14 = iconst.i64 1
  v15 = iadd v5, v14
  jump block1(v15)
block3:
  v16 = iconst.i64 2
  v17 = ishl v2, v16
  v18 = iadd v0, v17
  v19 = load.i32 notrap v18
  return v19
}
"#;
    let src = format!("{scan}{}", carry_harness("scan"));
    let runs: Vec<(&str, Vec<Val>)> = [0, 1, 2, 5, 16].iter().map(|&n| ("main", vec![Val::i64(n)])).collect();
    let m = passes(&src, &["carry_store"]);
    check_runs(&src, &m, &runs);
    let t = text(&m, "scan");
    // The exit's load of `out[n]` stays; the loop's goes.
    assert_eq!(count(&t, "load.i32"), 2, "{t}");
    assert_has(&t, "jump block1(v3, v4)");
    assert_has(&t, "jump block1(v15, v13)");
    for level in [OptLevel::O2, OptLevel::O3] {
        opt(&src, level, &runs);
    }
    for (what, from, to) in [
        ("another store", "  store notrap v13, v9+4\n", "  store notrap v13, v9+4\n  store notrap v13, v11\n"),
        ("a call", "  store notrap v13, v9+4\n", "  store notrap v13, v9+4\n  call @touch()\n"),
        ("no first value", "  store notrap v4, v0\n", ""),
        ("another element", "  store notrap v13, v9+4\n", "  store notrap v13, v9+8\n"),
        ("a volatile store", "  store notrap v13, v9+4\n", "  store volatile notrap v13, v9+4\n"),
    ] {
        let s = src.replace(from, to);
        assert_ne!(s, src, "{what}");
        let before = text(&parse(&s), "scan");
        let m = passes(&s, &["carry_store"]);
        assert_eq!(text(&m, "scan"), before, "{what}");
    }
}

/// `while i != n { b[i] += a[i + 1]; i += 1 }`, both indexes checked
/// against lengths the loop's test does not bound: in front of the loop,
/// `1 <= alen && n <= alen - 1 && 0 <= blen && n <= blen` picks a copy of
/// it without the checks; otherwise the loop runs as it was and panics on
/// the same trip with the same index. A check of an index that does not
/// move by one, or a loop value used where the loop ends, leaves the loop
/// alone, as does an `i32` index whose sum has a shift by the width (the
/// shift amount wraps, it does not multiply).
#[test]
fn range_version_runs_a_check_free_copy_when_the_guard_proves_every_index() {
    let kernel = r#"
decl @panic_bounds(i64, i64) import cold noreturn
func @mix(i64, i64, i64, i64, i64) -> i64 export {
block0(v0: i64, v1: i64, v2: i64, v3: i64, v4: i64):
  v5 = iconst.i64 0
  jump block1(v5)
block1(v6: i64):
  v7 = icmp eq v6, v4
  brif v7, block6, block2
block2:
  v8 = iconst.i64 1
  v9 = iadd v6, v8
  v10 = icmp ult v9, v1
  brif v10, block3, block7
block3:
  v11 = icmp uge v6, v3
  brif v11, block8, block4
block4:
  v12 = iconst.i64 3
  v13 = ishl v9, v12
  v14 = iadd v0, v13
  v15 = load.i64 notrap v14
  v16 = ishl v6, v12
  v17 = iadd v2, v16
  v18 = load.i64 notrap v17
  v19 = iadd v18, v15
  store notrap v19, v17
  jump block1(v9)
block6:
  return v4
block7: cold
  call @panic_bounds(v9, v1)
  trap 1
block8: cold
  call @panic_bounds(v6, v3)
  trap 1
}
"#;
    let mut main = String::from(
        "func @main(i64, i64, i64) -> i64 export {\n  ss0 = slot 128 align 8\n  ss1 = slot 128 align 8\nblock0(v0: i64, v1: i64, v2: i64):\n  v3 = stack_addr ss0\n  v4 = stack_addr ss1\n",
    );
    for k in 0..16u64 {
        main += &format!("  v{} = iconst.i64 {}\n  store v{}, v3+{}\n  store v{}, v4+{}\n", 10 + k, k * k + 3, 10 + k, 8 * k, 10 + k, 8 * k);
    }
    main += "  v5 = call @mix(v3, v1, v4, v2, v0)\n  v6 = load.i64 v4\n  v7 = load.i64 v4+40\n  v8 = iadd v6, v7\n  v9 = load.i64 v4+64\n  v40 = iadd v8, v9\n  return v40\n}\n";
    let src = format!("{kernel}{main}");
    // (n, alen, blen): every index in range, `a[i + 1]` out at the last
    // trip, `b[i]` out midway, nothing run, and no room for `x0` but no trip.
    let cases = [(5, 6, 5), (9, 16, 16), (5, 5, 16), (8, 16, 3), (0, 0, 0), (0, 3, 0), (16, 16, 16), (1, 1, 1)];
    let runs: Vec<(&str, Vec<Val>)> = cases.iter().map(|&(n, a, b)| ("main", vec![Val::i64(n), Val::i64(a), Val::i64(b)])).collect();
    let m = passes_at(&src, &["range_version"], OptLevel::O3);
    check_runs(&src, &m, &runs);
    let t = text(&m, "mix");
    // The copy jumps where the checks were; the original keeps both.
    assert_eq!(count(&t, "icmp ult v9, v1"), 1, "{t}");
    assert_eq!(count(&t, "icmp uge v6, v3"), 1, "{t}");
    assert_eq!(count(&t, "call @panic_bounds"), 2, "{t}");
    assert_eq!(count(&t, "load.i64"), 4, "{t}");
    let entry = &t[..t.find("\nblock1(").unwrap()];
    // `b[i]` starts at 0 so its guard is a single `n <= blen`; `a[i + 1]` needs `1 <= alen && n <= alen - 1`.
    assert_eq!(count(entry, "icmp ule"), 3, "the guard: {t}");
    for level in [OptLevel::O2, OptLevel::O3] {
        opt(&src, level, &runs);
    }
    let stride2 = src.replace("  v10 = icmp ult v9, v1\n", "  v30 = iadd v9, v9\n  v10 = icmp ult v30, v1\n");
    let m2 = passes_at(&stride2, &["range_version"], OptLevel::O3);
    assert_ne!(text(&m2, "mix"), text(&parse(&stride2), "mix"), "stride 2 should version");
    check_runs(&stride2, &m2, &runs);
    let stride3 = src.replace("  v10 = icmp ult v9, v1\n", "  v30 = iconst.i64 3\n  v31 = imul v9, v30\n  v10 = icmp ult v31, v1\n");
    let m3 = passes_at(&stride3, &["range_version"], OptLevel::O3);
    assert_ne!(text(&m3, "mix"), text(&parse(&stride3), "mix"), "stride 3 should version");
    check_runs(&stride3, &m3, &runs);
    // Dynamic-trip loops with live-out header params now version soundly.
    let live_out = src.replace("block6:\n  return v4\n", "block6:\n  return v6\n");
    let m_lo = passes_at(&live_out, &["range_version"], OptLevel::O3);
    assert_ne!(text(&m_lo, "mix"), text(&parse(&live_out), "mix"), "dynamic live-out should version");
    check_runs(&live_out, &m_lo, &runs);
    // Negative non-unit stride (-2) must stay unversioned.
    let unchanged = |s: &str, what: &str| {
        let before = text(&parse(s), "mix");
        let m = passes_at(s, &["range_version"], OptLevel::O3);
        assert_eq!(text(&m, "mix"), before, "{what}");
        check_runs(s, &m, &runs);
    };
    unchanged(&src.replace("  v10 = icmp ult v9, v1\n", "  v30 = iconst.i64 -2\n  v31 = imul v9, v30\n  v10 = icmp ult v31, v1\n"), "negative stride -2");
    // `i32` indexes: `x = i + (k << 32)` is `i + k`, not `i`.
    let narrow = r#"
decl @panic_bounds(i32, i32) import cold noreturn
func @f(i32, i32, i32) -> i32 export {
block0(v0: i32, v1: i32, v2: i32):
  v3 = iconst.i32 0
  v20 = iconst.i32 32
  v21 = ishl v2, v20
  jump block1(v3)
block1(v4: i32):
  v5 = icmp eq v4, v0
  brif v5, block3, block2
block2:
  v6 = iadd v4, v21
  v7 = icmp ult v6, v1
  brif v7, block4, block5
block4:
  v8 = iconst.i32 1
  v9 = iadd v4, v8
  jump block1(v9)
block3:
  return v0
block5: cold
  call @panic_bounds(v6, v1)
  trap 1
}
"#;
    let nruns: Vec<(&str, Vec<Val>)> =
        [(4, 4, 0), (4, 4, 1), (4, 6, 3), (0, 0, 5)].iter().map(|&(n, l, k)| ("f", vec![Val::i32(n), Val::i32(l), Val::i32(k)])).collect();
    let m = passes_at(narrow, &["range_version"], OptLevel::O3);
    check_runs(narrow, &m, &nruns);
    opt(narrow, OptLevel::O3, &nruns);
}

/// `c' = min(min(c + 1, up + 1), diag)` (the Wagner-Fischer step): the
/// value carried round, `c + 1`, joins the tree last, so a trip waits on
/// one `umin` for it instead of two. Not when two leaves come from `c`.
#[test]
fn reassoc_puts_the_carried_leaf_of_a_min_tree_last() {
    let src = |op: &str| {
        format!(
            r#"
func @dp(i64, i64) -> i32 export {{
block0(v0: i64, v1: i64):
  v2 = iconst.i64 0
  v3 = iconst.i32 0
  jump block1(v2, v3)
block1(v4: i64, v5: i32):
  v6 = icmp eq v4, v1
  brif v6, block3, block2
block2:
  v7 = iconst.i64 2
  v8 = ishl v4, v7
  v9 = iadd v0, v8
  v10 = load.i32 notrap v9
  v11 = load.i32 notrap v9+4
  v12 = iconst.i32 1
  v13 = iadd v11, v12
  v14 = iadd v5, v12
  v15 = {op} v14, v13
  v16 = {op} v15, v10
  v17 = iconst.i64 1
  v18 = iadd v4, v17
  jump block1(v18, v16)
block3:
  return v5
}}
{}"#,
            "func @main(i64) -> i32 export {\n  ss0 = slot 68 align 4\nblock0(v0: i64):\n  v1 = stack_addr ss0\n".to_string()
                + &(0..17u32)
                    .map(|k| format!("  v{} = iconst.i32 {}\n  store v{}, v1+{}\n", 10 + k, (k * 7 + 3) % 11 + (k % 3) * 0x7fff_fff0, 10 + k, 4 * k))
                    .collect::<String>()
                + "  v2 = call @dp(v1, v0)\n  return v2\n}\n"
        )
    };
    let runs: Vec<(&str, Vec<Val>)> = [0, 1, 3, 16].iter().map(|&n| ("main", vec![Val::i64(n)])).collect();
    for op in ["umin", "umax", "smin", "smax"] {
        let s = src(op);
        let m = passes(&s, &["reassoc"]);
        check_runs(&s, &m, &runs);
        let t = text(&m, "dp");
        // What the latch passes is `op(op(v13, v10), v14)`.
        let latch = t.lines().find(|l| l.trim_start().starts_with("jump block1(v18, ")).unwrap();
        let root = latch.trim().trim_start_matches("jump block1(v18, ").trim_end_matches(')').to_string();
        let def = t.lines().find(|l| l.trim_start().starts_with(&format!("{root} = "))).unwrap_or_else(|| panic!("{op}: {t}"));
        assert!(def.contains(&format!("{op} ")) && def.contains("v14"), "{op}: {t}");
        assert_eq!(count(&t, &format!("{op} ")), 2, "{op}: {t}");
        for level in [OptLevel::O2, OptLevel::O3] {
            opt(&s, level, &runs);
        }
        // `up + 1` from `c` too: neither goes last for being carried (the
        // leaves keep the order of their depths, `v14` first).
        let two = s.replace("  v13 = iadd v11, v12\n", "  v13 = iadd v5, v11\n");
        let m = passes(&two, &["reassoc"]);
        check_runs(&two, &m, &runs);
        let t = text(&m, "dp");
        assert!(t.contains(&format!("{op} v14, v10")), "{op}: {t}");
    }
}

/// Random loops in the shapes `carry_store` and `range_version` look for,
/// each a few steps from qualifying (offsets, steps, types, the store's
/// block, the check's spelling, wrapping starts): each pass, and `O3`,
/// against the interpreter on random inputs.
#[test]
fn fuzz_carry_store_and_range_version_kernels() {
    let mut x = 0x2545_F491_4F6C_DD1Du64;
    let mut rnd = move |n: u64| {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        x % n
    };
    let n: usize = std::env::var("FORGE_FUZZ_SEEDS").ok().and_then(|s| s.parse().ok()).unwrap_or(300);
    let (mut carried, mut versioned) = (0, 0);
    for seed in 0..n {
        // carry_store: out[i + ls] = op(out[i + ll], a[i]) with a first
        // value stored (or loaded) before the loop, or not.
        let (ty, sz, sh) = [("i8", 1i64, 0), ("i16", 2, 1), ("i32", 4, 2), ("i64", 8, 3)][rnd(4) as usize];
        let step = [1i64, 1, 1, 2][rnd(4) as usize];
        let start = rnd(2) as i64;
        let ll = rnd(4) as i64 - 1;
        let ls = if rnd(3) > 0 { ll + step } else { rnd(5) as i64 - 1 };
        let op = ["iadd", "bxor", "umin", "isub"][rnd(4) as usize];
        let pre_ty = if rnd(5) > 0 { ty } else { ["i8", "i16", "i32", "i64"][rnd(4) as usize] };
        let pre_at = (start + ll + if rnd(5) > 0 { 0 } else { 1 }) * sz;
        let pre = match rnd(6) {
            0 => String::new(),
            1 => format!("  v30 = load.{ty} notrap v0+{pre_at}\n  v31 = bxor v30, v4\n  store notrap v31, v1\n"),
            _ => format!("  v30 = iconst.{pre_ty} {}\n  store notrap v30, v0+{pre_at}\n", rnd(300)),
        };
        // A store after it that may overlap it, from either side.
        let pre = match rnd(3) {
            0 => format!(
                "{pre}  v32 = iconst.{} {}\n  store notrap v32, v0+{}\n",
                ["i8", "i16", "i32", "i64"][rnd(4) as usize],
                rnd(1000),
                pre_at + rnd(17) as i64 - 8
            ),
            _ => pre,
        };
        let exit = if step == 1 && rnd(2) == 0 { "eq" } else { "uge" };
        let (cond_store, extra) = (rnd(5) == 0, rnd(6) == 0);
        let store = format!("  store notrap v13, v9+{}\n", ls * sz);
        let body = if cond_store {
            format!("  v20 = icmp ult v12, v4\n  brif v20, block4, block5\nblock4:\n{store}  jump block5\nblock5:\n")
        } else {
            store
        };
        let kernel = format!(
            "func @k(i64, i64, i64) -> {ty} export {{\nblock0(v0: i64, v1: i64, v2: i64):\n  v3 = iconst.i64 {start}\n  v4 = iconst.{ty} {}\n{pre}  jump block1(v3)\nblock1(v5: i64):\n  v6 = icmp {exit} v5, v2\n  brif v6, block3, block2\nblock2:\n  v7 = iconst.i64 {sh}\n  v8 = ishl v5, v7\n  v9 = iadd v0, v8\n  v10 = load.{ty} notrap v9+{}\n  v11 = iadd v1, v8\n  v12 = load.{ty} notrap v11\n  v13 = {op} v10, v12\n{body}{}  v14 = iconst.i64 {step}\n  v15 = iadd v5, v14\n  jump block1(v15)\nblock3:\n  v16 = load.{ty} notrap v0+{}\n  return v16\n}}\n",
            rnd(200),
            ll * sz,
            if extra { "  store notrap v12, v1+200\n" } else { "" },
            (rnd(6) as i64 - 1) * sz,
        );
        let mut main = format!(
            "func @main(i64) -> i64, {ty} export {{\n  ss0 = slot 256 align 8\n  ss1 = slot 256 align 8\nblock0(v0: i64):\n  v1 = stack_addr ss0\n  v2 = stack_addr ss1\n"
        );
        for k in 0..32u64 {
            let w = rnd(u64::MAX);
            main += &format!("  v{} = iconst.i64 {}\n  store v{}, v1+{}\n  store v{}, v2+{}\n", 100 + k, w as i64, 100 + k, 8 * k, 100 + k, 8 * k);
        }
        main += "  v3 = iconst.i64 64\n  v4 = iadd v1, v3\n  v5 = call @k(v4, v2, v0)\n  v6 = iconst.i64 0\n";
        let mut acc = 6;
        for k in 0..32u64 {
            main += &format!("  v{} = load.i64 v1+{}\n  v{} = iconst.i64 31\n  v{} = imul v{acc}, v{}\n  v{} = iadd v{}, v{}\n", 200 + 4 * k, 8 * k, 201 + 4 * k, 202 + 4 * k, 201 + 4 * k, 203 + 4 * k, 202 + 4 * k, 200 + 4 * k);
            acc = 203 + 4 * k;
        }
        main += &format!("  return v{acc}, v5\n}}\n");
        let src = format!("{kernel}{main}");
        let runs: Vec<(&str, Vec<Val>)> = [0, 1, 2, 3, 7, 10].iter().map(|&n| ("main", vec![Val::i64(n)])).collect();
        let before = text(&parse(&src), "k");
        let m = passes(&src, &["carry_store"]);
        check_runs(&src, &m, &runs);
        carried += usize::from(text(&m, "k") != before);
        if seed % 3 == 0 {
            opt(&src, OptLevel::O3, &runs);
        }

        // range_version: two checked indexes `i + o` against lengths, the
        // exit test in one of its spellings, `i32` starts near the wrap.
        let (ty, bits) = if rnd(2) == 0 { ("i64", 64) } else { ("i32", 32) };
        let (test, on_true, step) = match rnd(6) {
            0 => ("ne v5, v2", true, 1i64),
            1 => ("eq v5, v2", false, 1),
            2 => ("ult v5, v2", true, 1),
            3 => ("uge v5, v2", false, 1),
            4 => ("ne v5, v2", true, -1),
            _ => ("ugt v2, v5", true, if rnd(3) == 0 { 2 } else { 1 }),
        };
        let header = if on_true { "brif v6, block2, block5" } else { "brif v6, block5, block2" };
        let index = |v: &str, off: i64, r: u64| match r {
            0 => format!("  {v} = iadd v5, vo\n").replace("vo", &format!("{v}k")),
            1 => format!("  {v} = isub v5, vo\n").replace("vo", &format!("{v}k")),
            2 => format!("  {v} = iadd vo, v5\n").replace("vo", &format!("{v}k")),
            _ => format!("  {v}s = iadd v5, v5\n  {v} = iadd {v}s, {v}k\n"),
        }
        .replace(&format!("{v}k"), &format!("v{}", 40 + off + 2))
            + "";
        let consts: String = (-2..=2).map(|o| format!("  v{} = iconst.{ty} {o}\n", 40 + o + 2)).collect();
        let check = |x: &str, len: &str, fail: &str, next: &str, r: u64| match r {
            0 => format!("  vc = icmp ult {x}, {len}\n  brif vc, {next}, {fail}\n"),
            1 => format!("  vc = icmp ugt {len}, {x}\n  brif vc, {next}, {fail}\n"),
            2 => format!("  vc = icmp uge {x}, {len}\n  brif vc, {fail}, {next}\n"),
            _ => format!("  vc = icmp ule {len}, {x}\n  brif vc, {fail}, {next}\n"),
        };
        let (o1, o2) = (rnd(5) as i64 - 2, rnd(5) as i64 - 2);
        let r1 = if rnd(8) == 0 { 3 } else { rnd(3) };
        let r2 = if rnd(8) == 0 { 3 } else { rnd(3) };
        let kernel = format!(
            "decl @panic_bounds({ty}, {ty}) import cold noreturn\nfunc @k(i64, {ty}, {ty}, {ty}, {ty}) -> {ty} export {{\nblock0(v0: i64, v1: {ty}, v2: {ty}, v3: {ty}, v4: {ty}):\n{consts}  jump block1(v1)\nblock1(v5: {ty}):\n  v6 = icmp {test}\n  {header}\nblock2:\n{}{}block3:\n{}{}block4:\n  v13 = load.{ty} v0\n  v14 = iadd v13, v8\n  v15 = iadd v14, v11\n  store v15, v0\n  v17 = iconst.{ty} {step}\n  v18 = iadd v5, v17\n  jump block1(v18)\nblock5:\n  v19 = load.{ty} v0\n  return v19\nblock6: cold\n  call @panic_bounds(v8, v3)\n  trap 1\nblock7: cold\n  call @panic_bounds(v11, v4)\n  trap 1\n}}\n",
            index("v8", o1, r1),
            check("v8", "v3", "block6", "block3", rnd(4)).replace("vc", "v9"),
            index("v11", o2, r2),
            check("v11", "v4", "block7", "block4", rnd(4)).replace("vc", "v12"),
        );
        let main = format!(
            "func @main(i64, i64, i64, i64) -> {ty} export {{\n  ss0 = slot 8 align 8\nblock0(v0: i64, v1: i64, v2: i64, v3: i64):\n  v4 = stack_addr ss0\n  v5 = iconst.i64 0\n  store v5, v4\n  v6 = trunc.{ty} v0\n  v7 = trunc.{ty} v1\n  v8 = trunc.{ty} v2\n  v9 = trunc.{ty} v3\n  v10 = call @k(v4, v6, v7, v8, v9)\n  return v10\n}}\n"
        )
        .replace(&format!("trunc.{ty} v0\n"), if ty == "i64" { "iadd v0, v5\n" } else { "trunc.i32 v0\n" })
        .replace(&format!("trunc.{ty} v1\n"), if ty == "i64" { "iadd v1, v5\n" } else { "trunc.i32 v1\n" })
        .replace(&format!("trunc.{ty} v2\n"), if ty == "i64" { "iadd v2, v5\n" } else { "trunc.i32 v2\n" })
        .replace(&format!("trunc.{ty} v3\n"), if ty == "i64" { "iadd v3, v5\n" } else { "trunc.i32 v3\n" });
        let src = format!("{kernel}{main}");
        let wrap = |v: i64| if bits == 32 { v as u32 as u64 } else { v as u64 };
        let runs: Vec<(&str, Vec<Val>)> = (0..10)
            .map(|_| {
                let s = if rnd(4) == 0 { wrap(-(rnd(4) as i64)) } else { rnd(8) };
                let e = if step == -1 { s.wrapping_sub(rnd(8)) & wrap(-1) } else if rnd(6) == 0 { rnd(4) } else { s.wrapping_add(rnd(10)) & wrap(-1) };
                let (a, b) = (rnd(14), rnd(14));
                ("main", vec![Val::i64(s as i64), Val::i64(e as i64), Val::i64(a as i64), Val::i64(b as i64)])
            })
            .collect();
        let before = text(&parse(&src), "k");
        let m = passes_at(&src, &["range_version"], OptLevel::O3);
        check_runs(&src, &m, &runs);
        versioned += usize::from(text(&m, "k") != before);
        if seed % 3 == 0 {
            opt(&src, OptLevel::O3, &runs);
        }
    }
    // The shapes qualify often enough to test something.
    assert!(carried > n / 8, "carry_store changed {carried} of {n}");
    assert!(versioned > n / 5, "range_version changed {versioned} of {n}");
}

#[test]
fn bump_hoists_and_rebases_entry_tail_call_pointer() {
    let src = r#"
func @op_add(i64, i64, i64) -> i64 export {
  sig0 = (i64, i64, i64) -> i64
block0(pc: i64, acc: i64, k: i64):
  imm = load.i64 notrap pc+8
  step = iconst.i64 16
  next_pc = iadd pc, step
  target = load.i64 notrap next_pc
  nacc = iadd acc, imm
  r = call_indirect sig0, target(next_pc, nacc, k)
  return r
}
"#;
    let run_bump = |src: &str, x86_64: bool| {
        let mut m = parse(src);
        m.decls.x86_64 = x86_64;
        let decls = m.decls.clone();
        let cx = PassCtx { decls: &decls, level: OptLevel::O3, attrs: None };
        for b in m.bodies.iter_mut().flatten() {
            bump::run(b, &cx);
            forge_ir::verify::verify_function(b, Some(&decls)).unwrap_or_else(|e| panic!("{e}\n{b}"));
        }
        text(&m, "op_add")
    };
    // On x86-64, hoisting `next_pc` above `pc+8` lets `add rdi, 16` update in
    // place and rebase the load to `[rdi - 8]`.
    let t_x86 = run_bump(src, true);
    assert!(t_x86.contains("-8"), "x86-64: load at pc+8 should be rebased to next_pc-8:\n{t_x86}");
    assert!(!t_x86.contains("+8"), "x86-64: old pc+8 load must be rewritten:\n{t_x86}");

    // On AArch64 (`x86_64 == false`), keep `next_pc` after `pc+8` and do not
    // rebase `pc+16` onto `next_pc`, so the backend pairs `[x0, #8]`/`[x0, #16]`
    // into `ldp` or folds pre-indexed `ldr [x0, #16]!` without serializing the
    // loads behind `add`.
    let src_arm = r#"
func @op_add(i64, i64, i64) -> i64 export {
  sig0 = (i64, i64, i64) -> i64
block0(pc: i64, acc: i64, k: i64):
  imm = load.i64 notrap pc+8
  step = iconst.i64 16
  next_pc = iadd pc, step
  target = load.i64 notrap pc+16
  nacc = iadd acc, imm
  r = call_indirect sig0, target(next_pc, nacc, k)
  return r
}
"#;
    let t_arm = run_bump(src_arm, false);
    assert!(t_arm.contains("+8"), "aarch64: load at pc+8 should stay unrebased:\n{t_arm}");
    assert!(t_arm.contains("+16"), "aarch64: load at pc+16 should stay unrebased for ldp pairing:\n{t_arm}");
    assert!(!t_arm.contains("-8"), "aarch64: entry-block bump must not hoist above pc+8:\n{t_arm}");
}

/// Every signed i32 is exact in f64, so converting back to a signed i32 or
/// i64 cannot saturate: the round trip is the input or its sign extension.
/// Only the signed i32 source and the f64 intermediate allow this.
#[test]
fn instcombine_folds_exact_i32_f64_round_trips() {
    let src = r#"
func @widen(i32) -> i64 export {
block0(v0: i32):
  v1 = stof.f64 v0
  v2 = ftos_sat.i64 v1
  return v2
}

func @same(i32) -> i32 export {
block0(v0: i32):
  v1 = stof.f64 v0
  v2 = ftos_sat.i32 v1
  return v2
}

func @keep_i64(i64) -> i64 export {
block0(v0: i64):
  v1 = stof.f64 v0
  v2 = ftos_sat.i64 v1
  return v2
}

func @keep_f32(i32) -> i32 export {
block0(v0: i32):
  v1 = stof.f32 v0
  v2 = ftos_sat.i32 v1
  return v2
}

func @keep_u32(i32) -> i32 export {
block0(v0: i32):
  v1 = utof.f64 v0
  v2 = ftos_sat.i32 v1
  return v2
}
"#;
    let m = passes(src, &["instcombine", "dce"]);
    let widen = text(&m, "widen");
    assert_not(&widen, "stof");
    assert_not(&widen, "ftos_sat");
    assert_has(&widen, "sext.i64");
    let same = text(&m, "same");
    assert_not(&same, "stof");
    assert_not(&same, "ftos_sat");
    let keep_i64 = text(&m, "keep_i64");
    assert_has(&keep_i64, "stof");
    assert_has(&keep_i64, "ftos_sat");
    let keep_f32 = text(&m, "keep_f32");
    assert_has(&keep_f32, "stof.f32");
    assert_has(&keep_f32, "ftos_sat");
    let keep_u32 = text(&m, "keep_u32");
    assert_has(&keep_u32, "utof");
    assert_has(&keep_u32, "ftos_sat");
    let ints = [i32::MIN, i32::MAX, -1, 0, 1, 16777217, 123456789, -123456789];
    let widen_runs: Vec<(&str, Vec<Val>)> = ints.iter().map(|x| ("widen", vec![Val::i32(*x)])).collect();
    let same_runs: Vec<(&str, Vec<Val>)> = ints.iter().map(|x| ("same", vec![Val::i32(*x)])).collect();
    let mut runs = widen_runs;
    runs.extend(same_runs);
    check_runs(src, &m, &runs);
}

/// Thread-local address lookups are pure, so a repeated lookup in one block
/// reuses the first one.
#[test]
fn cse_deduplicates_tls_addr() {
    let src = r#"
data @ERRNO local tls align 4 zero 4
func @f() -> i32 export {
block0:
  p0 = tls_addr @ERRNO
  v0 = load.i32 p0
  p1 = tls_addr @ERRNO
  v1 = load.i32 p1
  r = iadd v0, v1
  return r
}
"#;
    let m = passes(src, &["cse", "dce"]);
    let t = text(&m, "f");
    assert_eq!(count(&t, "tls_addr"), 1, "{t}");
    check_runs(src, &m, &[("f", vec![])]);
}

#[test]
fn cloned_tls_addresses_fold_only_for_the_same_symbol() {
    let src = r#"
data @a local tls align 8 zero 8
data @b local tls align 8 zero 8
func @f(i8) -> i64 export {
block0(c: i8):
  brif c, block1, block2
block1:
  x = tls_addr @a
  jump block3(x)
block2:
  y = tls_addr @b
  jump block3(y)
block3(p: i64):
  v = load.i64 p
  return v
}
"#;
    for (input, expected) in [(src.to_owned(), 2), (src.replace("tls_addr @b", "tls_addr @a"), 1)] {
        let m = passes(&input, &["cfg_simplify", "dce"]);
        let t = text(&m, "f");
        assert_eq!(count(&t, "tls_addr"), expected, "{t}");
        check_runs(&input, &m, &[("f", vec![Val::i8(0)]), ("f", vec![Val::i8(1)])]);
    }
}

/// A thread-local lookup may lower to a runtime call, so LICM leaves it on
/// the path that uses it rather than speculating it to the loop preheader.
#[test]
fn licm_does_not_hoist_tls_addr() {
    let src = r#"
data @ERRNO local tls align 4 zero 4
func @f(i64) -> i32 export {
block0(n: i64):
  z = iconst.i64 0
  jump block1(z)
block1(i: i64):
  cond = icmp ult i, n
  brif cond, block2, block3
block2:
  p = tls_addr @ERRNO
  v = load.i32 p
  one = iconst.i64 1
  next = iadd i, one
  jump block1(next)
block3:
  r = iconst.i32 0
  return r
}
"#;
    let m = passes(src, &["licm"]);
    let t = text(&m, "f");
    let header = t.find("block1(").unwrap();
    let tls = t.find("tls_addr").unwrap();
    assert!(tls > header, "tls_addr was hoisted before the loop header:\n{t}");
}

/// An `alwaysinline` member of a recursive call cycle is not cut as a cycle
/// head; it can still be inlined into the other members while the non-always
/// member keeps the recursion.
#[test]
fn alwaysinline_member_of_cycle_still_inlines() {
    use std::fmt::Write as _;
    let mut src = String::new();
    for (name, callee, hint) in [("a", "b", " alwaysinline"), ("b", "a", "")] {
        writeln!(src, "func @{name}(i64) -> i64 local{hint} {{\nblock0(x: i64):\n  v0 = iadd x, x").unwrap();
        for k in 1..50 {
            writeln!(src, "  v{k} = imul v{}, x", k - 1).unwrap();
        }
        writeln!(src, "  r1 = call @{callee}(v49)\n  r2 = call @{callee}(v49)\n  r = iadd r1, r2\n  return r\n}}").unwrap();
    }
    src += "func @main(i64) -> i64 export {\nblock0(x: i64):\n  r = call @b(x)\n  return r\n}\n";
    let mut m = parse(&src);
    optimize_module_early(&mut m, OptLevel::O3, &mut |_| {});
    verify_module(&m).unwrap();
    let b = text(&m, "b");
    assert_not(&b, "call @a");
    assert_has(&b, "imul");
}

// ------------------------------------------- Wave 28: null-tested slot addresses

/// `Peekable<ChunksExact>`'s shape after inlining: the slot holds the
/// iterator (`[8]` remaining, `[16]` chunk size); `peek().is_none()` merges
/// `&self.peeked` (`ss0+8`) with null in a param that only `brif` reads.
/// `{carrier_use}` runs on the param's (`v12`) non-null path and defines the
/// next accumulator `v19`.
fn null_tested_slot_src(carrier_use: &str, addr: &str) -> String {
    format!(
        r#"
func @f(i64) -> i64 export {{
  ss0 = slot 24 align 8
block0(v0: i64):
  v2 = stack_addr ss0
  v3 = iconst.i64 0
  store v3, v2
  store v0, v2+8
  v4 = iconst.i64 4
  store v4, v2+16
  jump block1(v3)
block1(v5: i64):
  v6 = load.i64 v2+8
  v7 = load.i64 v2+16
  v8 = icmp uge v6, v7
  brif v8, block2, block3
block2:
  v9 = isub v6, v7
  store v9, v2+8
  v10 = {addr}
  v11 = icmp uge v9, v7
  brif v11, block4(v10), block4(v3)
block4(v12: i64):
  v13 = iadd v5, v7
  brif v12, block5, block6
block5:
{carrier_use}
  jump block1(v19)
block6:
  v14 = iconst.i64 1000
  v15 = iadd v13, v14
  return v15
block3:
  return v5
}}
"#
    )
}

/// The param is also read as an address.
const LOAD_USE: &str = "  v20 = load.i64 v12\n  v19 = iadd v13, v20";
/// The param is also compared with a value that is not zero.
const CMP_USE: &str = "  v20 = icmp eq v12, v13\n  v21 = uext.i64 v20\n  v19 = iadd v13, v21";
/// No other use of the param.
const NO_USE: &str = "  v19 = iadd v13, v3";

fn null_tested_runs() -> Vec<(&'static str, Vec<Val>)> {
    [0i64, 3, 4, 8, 10, 17].iter().map(|&n| ("f", vec![Val::i64(n)])).collect()
}

#[test]
fn sroa_promotes_a_slot_whose_address_is_only_null_tested() {
    let src = null_tested_slot_src(NO_USE, "stack_addr ss0+8");
    let m = passes(&src, &["sroa"]);
    check_runs(&src, &m, &null_tested_runs());
    let t = text(&m, "f");
    assert_eq!(count(&t, "load"), 0, "{t}");
    assert_eq!(count(&t, "store"), 0, "{t}");
}

#[test]
fn sroa_promotes_a_slot_compared_with_null_or_selected_for_a_test() {
    // `icmp ne addr, 0` and a `select` whose result only `brif` reads.
    let carrier = "  v20 = icmp ne v10, v3\n  v21 = uext.i64 v20\n  v19 = iadd v13, v21";
    let src = null_tested_slot_src(carrier, "stack_addr ss0+8");
    let m = passes(&src, &["sroa"]);
    check_runs(&src, &m, &null_tested_runs());
    assert_eq!(count(&text(&m, "f"), "load"), 0, "{}", text(&m, "f"));
    let src = null_selected_slot_src(NO_USE);
    let m = passes(&src, &["sroa"]);
    check_runs(&src, &m, &null_tested_runs());
    assert_eq!(count(&text(&m, "f"), "load"), 0, "{}", text(&m, "f"));
}

#[test]
fn sroa_keeps_a_slot_whose_null_tested_address_is_also_loaded() {
    // The param is also a load address: the slot escapes through it.
    let src = null_tested_slot_src(LOAD_USE, "stack_addr ss0+8");
    let m = passes(&src, &["sroa"]);
    check_runs(&src, &m, &null_tested_runs());
    let t = text(&m, "f");
    assert!(count(&t, "load") >= 2, "{t}");
}

#[test]
fn sroa_keeps_a_slot_whose_address_is_compared_with_another_value() {
    // Only a comparison with the constant zero is a null test.
    let src = null_tested_slot_src(NO_USE, "stack_addr ss0+8").replace(
        "  v11 = icmp uge v9, v7\n  brif v11, block4(v10), block4(v3)",
        "  v11 = icmp ne v10, v9\n  v40 = uext.i64 v11\n  brif v11, block4(v40), block4(v3)",
    );
    let m = passes(&src, &["sroa"]);
    check_runs(&src, &m, &null_tested_runs());
    let t = text(&m, "f");
    assert!(count(&t, "load") >= 1, "{t}");
}

/// The `select` variant of the shape: the merged address is a select result
/// that `brif` reads; `{carrier_use}` may read it too.
fn null_selected_slot_src(carrier_use: &str) -> String {
    null_tested_slot_src(carrier_use, "stack_addr ss0+8")
        .replace("  brif v11, block4(v10), block4(v3)", "  v30 = select v11, v10, v3\n  jump block4(v3)")
        .replace("  brif v12, block5, block6", "  brif v30, block5, block6")
}

#[test]
fn sroa_keeps_a_slot_whose_selected_address_is_also_loaded() {
    // The select result is also a load address: the slot escapes through it.
    let src = null_selected_slot_src("  v20 = load.i64 v30\n  v19 = iadd v13, v20");
    let m = passes(&src, &["sroa"]);
    check_runs(&src, &m, &null_tested_runs());
    let t = text(&m, "f");
    assert!(count(&t, "load") >= 2, "{t}");
}

#[test]
fn instcombine_gives_one_to_a_truth_only_param_for_a_stack_address() {
    let src = null_tested_slot_src(NO_USE, "stack_addr ss0+8");
    let m = passes(&src, &["instcombine", "dce"]);
    check_runs(&src, &m, &null_tested_runs());
    assert_not(&text(&m, "f"), "ss0+8");
    // Then the whole iterator is promoted.
    let m = passes(&src, &["instcombine", "sroa", "dce"]);
    check_runs(&src, &m, &null_tested_runs());
    assert_eq!(count(&text(&m, "f"), "stack_addr"), 0, "{}", text(&m, "f"));
}

#[test]
fn instcombine_keeps_the_address_of_a_param_read_for_more_than_truth() {
    // Read as an address, or compared with something other than zero.
    for carrier in [LOAD_USE, CMP_USE] {
        let src = null_tested_slot_src(carrier, "stack_addr ss0+8");
        let m = passes(&src, &["instcombine", "dce"]);
        check_runs(&src, &m, &null_tested_runs());
        assert_has(&text(&m, "f"), "ss0+8");
    }
}

#[test]
fn instcombine_keeps_a_selected_stack_address_read_for_more_than_truth() {
    let src = null_selected_slot_src("  v20 = load.i64 v30\n  v19 = iadd v13, v20");
    let m = passes(&src, &["instcombine", "dce"]);
    check_runs(&src, &m, &null_tested_runs());
    assert_has(&text(&m, "f"), "ss0+8");
    // Read only by `brif`, it becomes `1`.
    let src = null_selected_slot_src(NO_USE);
    let m = passes(&src, &["instcombine", "dce"]);
    check_runs(&src, &m, &null_tested_runs());
    assert_not(&text(&m, "f"), "ss0+8");
}

#[test]
fn instcombine_keeps_a_stack_address_past_its_slot() {
    // Only addresses from a slot's start to one past its end are known
    // never to be null.
    let src = null_tested_slot_src(NO_USE, "stack_addr ss0+32");
    let m = passes(&src, &["instcombine", "dce"]);
    assert_has(&text(&m, "f"), "ss0+32");
    let src = null_tested_slot_src(NO_USE, "stack_addr ss0-8");
    let m = passes(&src, &["instcombine", "dce"]);
    assert_has(&text(&m, "f"), "ss0-8");
}

fn select_null_src(other: &str, cc: &str) -> String {
    format!(
        r#"
func @g(i8) -> i8 export {{
  ss0 = slot 16 align 8
  ss1 = slot 8 align 8
block0(v0: i8):
  v2 = stack_addr ss0+8
  v3 = iconst.i64 0
  v9 = iconst.i64 {other}
  v4 = select v0, v2, v9
  v6 = stack_addr ss1
  store v4, v6
  v5 = icmp {cc} v4, v3
  return v5
}}
"#
    )
}

#[test]
fn instcombine_folds_a_null_test_of_a_select_of_a_stack_address() {
    for cc in ["eq", "ne"] {
        let src = select_null_src("0", cc);
        let m = passes(&src, &["instcombine"]);
        check_runs(&src, &m, &[("g", vec![Val::i8(0)]), ("g", vec![Val::i8(1)]), ("g", vec![Val::i8(2)])]);
        let t = text(&m, "g");
        // The test reads the condition, not the select.
        assert_not(&t, &format!("icmp {cc} v4"));
    }
}

#[test]
fn instcombine_keeps_a_null_test_of_a_select_with_a_nonzero_arm() {
    // `c ? addr : 7` is never null: not `c != 0`.
    for cc in ["eq", "ne"] {
        let src = select_null_src("7", cc);
        let m = passes(&src, &["instcombine"]);
        check_runs(&src, &m, &[("g", vec![Val::i8(0)]), ("g", vec![Val::i8(1)])]);
        assert_not(&text(&m, "g"), "icmp ne v0");
        assert_not(&text(&m, "g"), "icmp eq v0");
    }
}

#[test]
fn instcombine_selects_on_a_stack_address_take_the_first_arm() {
    let src = r#"
func @h(i64, i64) -> i64 export {
  ss0 = slot 16 align 8
block0(v0: i64, v1: i64):
  v2 = stack_addr ss0+16
  v3 = select v2, v0, v1
  return v3
}
"#;
    let m = passes(src, &["instcombine"]);
    check_runs(src, &m, &[("h", vec![Val::i64(3), Val::i64(4)])]);
    assert_not(&text(&m, "h"), "select");
}

/// A peeked `(ptr, len)` pair: `block7` gets `(1000, 4)` or `(0, 0)` and
/// passes it on to `block1`, whose `brif` on the pointer enters `block2`
/// with the length. `{edge}` replaces the `(0, 0)` edge.
fn implied_pair_src(edge: &str) -> String {
    format!(
        r#"
func @f(i64) -> i64 export {{
block0(v0: i64):
  v1 = iconst.i64 0
  v2 = iconst.i64 4
  v3 = iconst.i64 1000
  v5 = iconst.i64 5
  jump block6(v1, v0)
block6(v50: i64, v51: i64):
  v52 = icmp uge v51, v2
  brif v52, block7(v3, v2, v51), {edge}
block7(v70: i64, v71: i64, v72: i64):
  jump block1(v70, v71, v72, v50)
block1(v10: i64, v11: i64, v12: i64, v13: i64):
  brif v10, block2(v10, v11, v13), block4(v13)
block2(v20: i64, v21: i64, v22: i64):
  v23 = icmp ugt v21, v12
  brif v23, block5, block3
block5:
  v30 = iconst.i64 77
  return v30
block3:
  v24 = iadd v22, v21
  v26 = isub v12, v21
  v27 = icmp ult v26, v51
  brif v27, block6(v24, v26), block4(v24)
block4(v40: i64):
  return v40
}}
"#
    )
}

/// The edge arguments `(then, else)` of the `brif` on the first param of
/// the block that holds it.
fn brif_on_first_param_args(t: &str) -> (Vec<String>, Vec<String>) {
    let args = |e: &str| -> Vec<String> {
        e.split_once('(').map_or(Vec::new(), |(_, r)| r.trim_end_matches(')').split(", ").map(str::to_string).collect())
    };
    let mut first = String::new();
    for l in t.lines() {
        if l.starts_with("block") {
            first = l.split_once('(').and_then(|(_, r)| r.split(':').next()).unwrap_or("").to_string();
        } else if let Some(rest) = l.trim_start().strip_prefix("brif ")
            && let Some((c, edges)) = rest.split_once(", ")
            && !first.is_empty()
            && c == first
        {
            let (te, ee) = edges.split_once("), ").map_or((edges, ""), |(a, b)| (a, b));
            return (args(&format!("{te})")), args(ee));
        }
    }
    panic!("no brif on a first param in:\n{t}");
}

fn defined_by_iconst(t: &str, v: &str) -> bool {
    t.lines().any(|l| l.trim_start().starts_with(&format!("{v} = iconst")))
}

#[test]
fn instcombine_passes_the_implied_length_of_a_peeked_chunk() {
    // `v10 != 0` implies `v11 == 4`, through `block7`'s pair.
    let src = implied_pair_src("block7(v1, v1, v51)");
    let m = passes(&src, &["instcombine"]);
    check_runs(&src, &m, &null_tested_runs());
    let t = text(&m, "f");
    let (then_args, _) = brif_on_first_param_args(&t);
    assert!(defined_by_iconst(&t, &then_args[1]), "{t}");
}

#[test]
fn instcombine_keeps_a_length_some_edge_does_not_imply() {
    // One edge passes a non-null pointer with the length 5.
    let src = implied_pair_src("block7(v3, v5, v51)");
    let m = passes(&src, &["instcombine"]);
    check_runs(&src, &m, &null_tested_runs());
    let t = text(&m, "f");
    let (then_args, _) = brif_on_first_param_args(&t);
    assert!(!defined_by_iconst(&t, &then_args[1]), "{t}");
}

#[test]
fn instcombine_keeps_an_implied_length_off_the_non_null_edge() {
    // The null edge of the test learns nothing: `v11` reaches `block4`.
    let src = implied_pair_src("block7(v1, v1, v51)")
        .replace("brif v10, block2(v10, v11, v13), block4(v13)", "brif v10, block2(v10, v11, v13), block4(v11)");
    let m = passes(&src, &["instcombine"]);
    check_runs(&src, &m, &null_tested_runs());
    let t = text(&m, "f");
    let (then_args, else_args) = brif_on_first_param_args(&t);
    assert!(defined_by_iconst(&t, &then_args[1]), "{t}");
    assert!(!defined_by_iconst(&t, &else_args[0]), "{t}");
}

#[test]
fn instcombine_keeps_a_length_implied_with_another_constant() {
    // `block2` gets `(1000, 6)` or `block1`'s pair, whose length is 4.
    let src = r#"
func @g(i64) -> i64 export {
block0(v0: i64):
  v1 = iconst.i64 0
  v2 = iconst.i64 4
  v6 = iconst.i64 6
  v3 = iconst.i64 1000
  v4 = icmp uge v0, v2
  brif v4, block1(v3, v2), block1(v1, v1)
block1(v10: i64, v11: i64):
  v5 = icmp ugt v0, v6
  brif v5, block2(v3, v6), block2(v10, v11)
block2(v20: i64, v21: i64):
  brif v20, block3(v21), block4
block3(v30: i64):
  return v30
block4:
  return v1
}
"#;
    let m = passes(src, &["instcombine"]);
    let runs: Vec<(&str, Vec<Val>)> = [0i64, 3, 5, 9].iter().map(|&n| ("g", vec![Val::i64(n)])).collect();
    check_runs(src, &m, &runs);
    let t = text(&m, "g");
    let (then_args, _) = brif_on_first_param_args(&t);
    assert!(!defined_by_iconst(&t, &then_args[0]), "{t}");
}

/// An escaping 16-byte slot, then an 8-byte slot `ss1` whose declared
/// alignment (32) places it 16 bytes further out: `ss1+{off}` is compared
/// with null and the result added to what `ss1` holds.
fn null_tested_aligned_slot_src(off: &str) -> String {
    format!(
        r#"
func @f(i64) -> i64 export {{
  ss0 = slot 16 align 16
  ss1 = slot 8 align 32
block0(v0: i64):
  v1 = stack_addr ss0
  store v1, v1
  v2 = stack_addr ss1
  store v0, v2
  v3 = iconst.i64 {off}
  v4 = iadd v2, v3
  v5 = iconst.i64 0
  v6 = icmp eq v4, v5
  v7 = uext.i64 v6
  v8 = load.i64 v2
  v9 = iadd v8, v7
  return v9
}}
"#
    )
}

fn aligned_slot_runs() -> Vec<(&'static str, Vec<Val>)> {
    [0i64, 5, -3].iter().map(|&n| ("f", vec![Val::i64(n)])).collect()
}

#[test]
fn sroa_keeps_a_slot_null_tested_past_its_bounds() {
    // `ss1 - 0x2_0000_0010` is null exactly where the interpreter puts
    // `ss1` once its alignment drops to 16: promoting the slot (and relaxing
    // its alignment) would change the test. The same for any offset outside
    // `0..=8`.
    for off in ["-8589934608", "-8", "9"] {
        let src = null_tested_aligned_slot_src(off);
        let m = passes(&src, &["sroa"]);
        check_runs(&src, &m, &aligned_slot_runs());
        let t = text(&m, "f");
        assert_has(&t, "slot 8 align 32");
        assert!(count(&t, "load") >= 1, "{off}: {t}");
    }
}

#[test]
fn sroa_relaxes_the_alignment_of_a_slot_null_tested_in_bounds() {
    // `ss1+0` and one past its end are nonzero wherever `ss1` lands.
    for off in ["0", "8"] {
        let src = null_tested_aligned_slot_src(off);
        let m = passes(&src, &["sroa"]);
        check_runs(&src, &m, &aligned_slot_runs());
        let t = text(&m, "f");
        assert_has(&t, "slot 8 align 16");
        assert_eq!(count(&t, "load"), 0, "{off}: {t}");
    }
}

/// `select_null_src` with the stack address `addr` and the arms in the
/// order `arms` gives (`v2` the address, `v9` the constant).
fn select_null_src_at(addr: &str, arms: &str, cc: &str) -> String {
    select_null_src("0", cc)
        .replace("v2 = stack_addr ss0+8", &format!("v2 = {addr}"))
        .replace("v4 = select v0, v2, v9", &format!("v4 = select v0, {arms}"))
}

#[test]
fn instcombine_keeps_a_null_test_of_a_select_of_an_address_past_its_slot() {
    for addr in ["stack_addr ss0+32", "stack_addr ss0-8"] {
        for arms in ["v2, v9", "v9, v2"] {
            for cc in ["eq", "ne"] {
                let src = select_null_src_at(addr, arms, cc);
                let m = passes(&src, &["instcombine"]);
                check_runs(&src, &m, &[("g", vec![Val::i8(0)]), ("g", vec![Val::i8(1)])]);
                let t = text(&m, "g");
                assert_not(&t, "icmp ne v0");
                assert_not(&t, "icmp eq v0");
                assert_has(&t, &format!("icmp {cc}"));
            }
        }
    }
}

#[test]
fn instcombine_folds_a_null_test_of_a_select_with_the_address_second() {
    // `c ? 0 : addr` is null exactly when `c` is nonzero.
    for cc in ["eq", "ne"] {
        let src = select_null_src_at("stack_addr ss0+8", "v9, v2", cc);
        let m = passes(&src, &["instcombine"]);
        check_runs(&src, &m, &[("g", vec![Val::i8(0)]), ("g", vec![Val::i8(1)]), ("g", vec![Val::i8(2)])]);
        assert_not(&text(&m, "g"), &format!("icmp {cc} v4"));
    }
}

#[test]
fn instcombine_keeps_a_length_a_switch_edge_does_not_imply() {
    // `block7` gets `(0, 0)`, `(1000, 4)` or, on a `switch` edge, `(1000, 5)`.
    let src = implied_pair_src("block7(v1, v1, v51)").replace(
        "  v52 = icmp uge v51, v2\n  brif v52, block7(v3, v2, v51), block7(v1, v1, v51)",
        "  v53 = iconst.i64 3\n  v52 = urem v51, v53\n  switch v52, block7(v1, v1, v51) [1: block7(v3, v2, v51), 2: block7(v3, v5, v51)]",
    );
    assert!(src.contains("switch v52"), "{src}");
    let m = passes(&src, &["instcombine"]);
    let runs: Vec<(&str, Vec<Val>)> = [0i64, 2, 4, 5, 8, 11, 17, 23].iter().map(|&n| ("f", vec![Val::i64(n)])).collect();
    check_runs(&src, &m, &runs);
    let t = text(&m, "f");
    let (then_args, _) = brif_on_first_param_args(&t);
    assert!(!defined_by_iconst(&t, &then_args[1]), "{t}");
    // The same edges with the length 4 everywhere: the switch edge supports it.
    let src4 = src.replace("2: block7(v3, v5, v51)", "2: block7(v3, v2, v51)");
    let m = passes(&src4, &["instcombine"]);
    check_runs(&src4, &m, &runs);
    let t = text(&m, "f");
    let (then_args, _) = brif_on_first_param_args(&t);
    assert!(defined_by_iconst(&t, &then_args[1]), "{t}");
}

#[test]
fn null_tested_address_forwarded_by_a_switch_stays() {
    // `v12` is tested by `brif`, and also forwarded on a `switch` edge to a
    // param that is loaded through: neither pass may treat it as a test only.
    let carrier = "  v41 = icmp eq v13, v3\n  switch v41, block8(v12) [0: block8(v12)]\nblock8(v42: i64):\n  v43 = load.i64 v42\n  v19 = iadd v13, v43";
    let src = null_tested_slot_src(carrier, "stack_addr ss0+8");
    let m = passes(&src, &["instcombine", "dce"]);
    check_runs(&src, &m, &null_tested_runs());
    assert_has(&text(&m, "f"), "ss0+8");
    let m = passes(&src, &["sroa"]);
    check_runs(&src, &m, &null_tested_runs());
    assert!(count(&text(&m, "f"), "load") >= 2, "{}", text(&m, "f"));
}

/// `if test(x, lo1) || test(x, lo2) { x | 1 } else { x + y }` on `ty`, each test
/// written as `form` says, with the numbers counted from `lo` in it.
fn two_ranges(ty: &str, forms: [usize; 2], los: [u64; 2], len: u64) -> String {
    let mask = if ty == "i64" { u64::MAX } else { (1u64 << ty[1..].parse::<u32>().unwrap()) - 1 };
    let test = |at: usize, form: usize, lo: u64, hit: &str, miss: &str| {
        let [k, x, n, c] = [0, 1, 2, 3].map(|i| format!("v{at}{i}"));
        let neg = lo.wrapping_neg() & mask;
        let (count, cmp, swap) = match form {
            0 => (format!("iadd v0, {k}"), format!("icmp ule {x}, {n}"), false),
            1 => (format!("isub v0, {k}"), format!("icmp ugt {x}, {n}"), true),
            2 => (format!("iadd {k}, v0"), format!("icmp uge {n}, {x}"), false),
            _ => (format!("isub v0, {k}"), format!("icmp uge {x}, {n}"), true),
        };
        let from = if form == 1 || form == 3 { lo } else { neg };
        let last = if form == 3 { len + 1 } else { len };
        let (a, b) = if swap { (miss, hit) } else { (hit, miss) };
        format!("  {k} = iconst.{ty} {from}\n  {x} = {count}\n  {n} = iconst.{ty} {last}\n  {c} = {cmp}\n  brif {c}, {a}, {b}\n")
    };
    format!(
        "func @f({ty}, {ty}) -> {ty} export {{\nblock0(v0: {ty}, v1: {ty}):\n{}block1:\n{}block2(v2: {ty}):\n  v3 = iconst.{ty} 1\n  v4 = bor v0, v3\n  v5 = bxor v4, v2\n  return v5\nblock3:\n  v6 = iadd v0, v1\n  return v6\n}}\n",
        test(1, forms[0], los[0], "block2(v1)", "block1"),
        test(2, forms[1], los[1], "block2(v1)", "block3"),
    )
}

/// Two ranges as far apart as a power of two that is more than their length
/// are one test, whichever comes first and however they are written.
#[test]
fn ranges_a_power_of_two_apart_are_one_test() {
    let u8s: Vec<(&str, Vec<Val>)> = (0..256u128).map(|x| ("f", vec![Val::new(forge_ir::Type::I8, x), Val::new(forge_ir::Type::I8, 77)])).collect();
    for forms in [[0, 0], [1, 0], [0, 1], [2, 3], [3, 2], [1, 1]] {
        for (los, len, one) in [
            ([97, 65], 25, true),
            ([65, 97], 25, true),
            ([65, 97], 31, true),
            ([0, 128], 127, true),
            ([48, 56], 1, true),
            ([20, 21], 0, true),
            ([223, 239], 15, true),
            // The ranges meet the end of the type, the length or the distance.
            ([224, 240], 16, false),
            ([65, 97], 32, false),
            ([65, 98], 25, false),
            ([65, 89], 7, false),
            ([65, 65], 25, false),
        ] {
            let src = two_ranges("i8", forms, los, len);
            let m = passes(&src, &["twin_ranges"]);
            let t = text(&m, "f");
            assert_eq!(count(&t, "brif"), if one { 1 } else { 2 }, "{src}\n{t}");
            check_runs(&src, &m, &u8s);
        }
    }
    for (ty, it, bits) in [("i16", forge_ir::Type::I16, 16), ("i32", forge_ir::Type::I32, 32), ("i64", forge_ir::Type::I64, 64)] {
        let top = 1u64 << (bits - 1);
        for (los, len) in [([97, 65], 25), ([5, 5 + top], 1000), ([0x4e0, 0x5e0], 0xff)] {
            let src = two_ranges(ty, [0, 1], los, len);
            let m = passes(&src, &["twin_ranges"]);
            assert_eq!(count(&text(&m, "f"), "brif"), 1, "{src}");
            let edges = los.into_iter().flat_map(|lo| [lo.wrapping_sub(1), lo, lo + len / 2, lo + len, lo + len + 1]);
            let runs: Vec<(&str, Vec<Val>)> =
                edges.chain([0, top - 1, top, u64::MAX]).map(|x| ("f", vec![Val::new(it, u128::from(x) & ((1 << bits) - 1)), Val::new(it, 9)])).collect();
            check_runs(&src, &m, &runs);
        }
    }
}

/// The second test stays where something else needs it.
#[test]
fn ranges_with_more_than_a_test_between_them_stay_two() {
    let src = two_ranges("i32", [0, 0], [97, 65], 25);
    let runs: Vec<(&str, Vec<Val>)> = (40..140u128).map(|x| ("f", vec![Val::new(forge_ir::Type::I32, x), Val::new(forge_ir::Type::I32, 5)])).collect();
    let second = "block1:\n  v20 =";
    for (from, to) in [
        // Another destination or another argument, another value.
        ("v23, block2(v1), block3", "v23, block3, block2(v1)"),
        ("v23, block2(v1), block3", "v23, block2(v0), block3"),
        ("v21 = iadd v0, v20", "v21 = iadd v1, v20"),
        // Work that only the second test's way does.
        (second, "block1:\n  v31 = udiv v0, v1\n  v20 ="),
        // Another way to the second test.
        ("block0(v0: i32, v1: i32):\n", "block0(v0: i32, v1: i32):\n  v40 = iconst.i32 90\n  v41 = icmp ult v0, v40\n  brif v41, block1, block4\nblock4:\n"),
    ] {
        let edited = src.replacen(from, to, 1);
        assert_ne!(src, edited);
        let m = passes(&edited, &["twin_ranges"]);
        assert_eq!(count(&text(&m, "f"), "brif"), count(&edited, "brif"), "{edited}");
        check_runs(&edited, &m, &runs);
    }
    // A third range as far from the second as that is from the first: the
    // second test is gone, it does not take the third along.
    let third = "block4:\n  v50 = iconst.i32 4294967167\n  v51 = iadd v0, v50\n  v52 = iconst.i32 25\n  v53 = icmp ule v51, v52\n  brif v53, block2(v1), block3\nblock2(v2: i32):\n";
    let three = src.replace("v23, block2(v1), block3", "v23, block2(v1), block4").replace("block2(v2: i32):\n", third);
    let m = passes(&three, &["twin_ranges"]);
    assert_eq!(count(&text(&m, "f"), "brif"), 2);
    let runs: Vec<(&str, Vec<Val>)> = (0..260u128).map(|x| ("f", vec![Val::new(forge_ir::Type::I32, x), Val::new(forge_ir::Type::I32, 5)])).collect();
    check_runs(&three, &m, &runs);
    // A value of the second test that its other way reads still reaches it.
    let read = src.replace("v6 = iadd v0, v1", "v6 = iadd v21, v1");
    let m = passes(&read, &["twin_ranges"]);
    assert_eq!(count(&text(&m, "f"), "brif"), 1);
    check_runs(&read, &m, &runs);
}
