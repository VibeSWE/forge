//! Devirtualization through joins ([`crate::devirt`]) and helper
//! parameters ([`crate::ipcp`]): the calls that become direct, and the ones
//! that must not (tables that can change, tables that disagree, offsets
//! that are not constant or not a slot, signatures that differ). Every
//! case runs before and after in the interpreter.

use forge_interp::{Val, check_refines, run_outcome};
use forge_ir::parse::parse_module;
use forge_ir::print::function_to_string;
use forge_ir::verify::verify_module;

use crate::*;

fn parse(src: &str) -> Module {
    let m = parse_module(src).unwrap_or_else(|e| panic!("parse: {e}\n{src}"));
    verify_module(&m).unwrap_or_else(|e| panic!("input does not verify: {e}\n{src}"));
    m
}

fn text(m: &Module, name: &str) -> String {
    let id = m.decls.func_by_name(name).unwrap();
    m.body(id).map_or(String::from("<removed>"), |f| function_to_string(f, Some(&m.decls)))
}

/// [`text`] with the half `fastpath` moved out of the function, if any.
fn whole(m: &Module, name: &str) -> String {
    let slow = format!("{name}.slow");
    let mut t = text(m, name);
    if m.decls.func_by_name(&slow).is_some() {
        t += &text(m, &slow);
    }
    t
}

fn check(orig: &Module, m: &Module, runs: &[(&str, Vec<Val>)]) {
    verify_module(m).unwrap_or_else(|e| panic!("{e}\n{m}"));
    for (name, args) in runs {
        let id = orig.decls.func_by_name(name).unwrap();
        let a = run_outcome(orig, id, args, 1_000_000);
        // (An unwind out of the function is an outcome like another.)
        assert!(a.result.is_ok() || format!("{:?}", a.result).contains("Unwind"), "{name}({args:?}) fails before optimization: {:?}", a.result);
        let b = run_outcome(m, id, args, 1_000_000);
        check_refines(&a, &b).unwrap_or_else(|e| panic!("{name}({args:?}): {e}\n{m}"));
    }
}

/// `instcombine` alone on `@f`, checked on `runs`; the text of `@f`.
fn combine(src: &str, runs: &[Vec<Val>]) -> String {
    let orig = parse(src);
    let mut m = orig.clone();
    let id = m.decls.func_by_name("f").unwrap();
    let cx = PassCtx { decls: &m.decls, level: OptLevel::O2, attrs: None };
    run_pass("instcombine", m.bodies[id.index()].as_mut().unwrap(), &cx);
    let runs: Vec<(&str, Vec<Val>)> = runs.iter().map(|r| ("f", r.clone())).collect();
    check(&orig, &m, &runs);
    text(&m, "f")
}

/// The whole pipeline at O2 and O3, checked on `runs`; the O3 module.
fn opt(src: &str, runs: &[(&str, Vec<Val>)]) -> Module {
    let orig = parse(src);
    let mut last = orig.clone();
    for level in [OptLevel::O2, OptLevel::O3] {
        let mut m = orig.clone();
        optimize_module(&mut m, level);
        check(&orig, &m, runs);
        last = m;
    }
    last
}

fn u(xs: &[u64]) -> Vec<Val> {
    xs.iter().map(|&x| Val::u64(x)).collect()
}

/// A table of 8-byte slots: a number, or the address of a symbol.
fn table(name: &str, attrs: &str, slots: &[&str]) -> String {
    let mut bytes = String::new();
    let mut relocs = String::new();
    for (k, s) in slots.iter().enumerate() {
        match s.parse::<u64>() {
            Ok(n) => n.to_le_bytes().iter().for_each(|b| bytes += &format!("\\{b:02x}")),
            Err(_) => {
                bytes += &"\\00".repeat(8);
                relocs += &format!(" reloc {} {s}", 8 * k);
            }
        }
    }
    format!("data @{name} {attrs} align 8 = \"{bytes}\"{relocs}\n")
}

/// Three methods, and vtables in rustc's layout: drop, size, align, then
/// the methods. `@vt_a` and `@vt_a2` agree on the first method only.
fn prelude() -> String {
    let mut s = String::from(
        r#"
func @double(i64) -> i64 local noinline {
block0(v0: i64):
  v1 = iadd v0, v0
  return v1
}
func @triple(i64) -> i64 local noinline {
block0(v0: i64):
  v1 = iadd v0, v0
  v2 = iadd v1, v0
  return v2
}
func @square(i64) -> i64 local noinline {
block0(v0: i64):
  v1 = imul v0, v0
  return v1
}
func @add(i64, i64) -> i64 local noinline {
block0(v0: i64, v1: i64):
  v2 = iadd v0, v1
  return v2
}
"#,
    );
    s += &table("vt_a", "local rodata", &["0", "8", "8", "@double", "@triple"]);
    s += &table("vt_a2", "local rodata", &["0", "8", "8", "@double", "@square"]);
    s += &table("vt_b", "local rodata", &["@double", "16", "8", "@square", "@triple"]);
    s += &table("vt_rw", "local data", &["0", "8", "8", "@double", "@triple"]);
    s += &table("vt_weak", "weak rodata", &["0", "8", "8", "@double", "@triple"]);
    s
}

/// `@f(which, x)`: a `&dyn` made in two arms from tables `t1` and `t2`,
/// then `load`ed at `at` and called.
fn joined(t1: &str, t2: &str, load: &str) -> String {
    prelude()
        + &format!(
            r#"
func @f(i64, i64) -> i64 export {{
  sig0 = (i64) -> i64
block0(v0: i64, v1: i64):
  brif v0, block1, block2
block1:
  v2 = symbol_addr @{t1}
  jump block3(v2)
block2:
  v3 = symbol_addr @{t2}
  jump block3(v3)
block3(v4: i64):
  v5 = {load}
  v6 = call_indirect sig0, v5(v1)
  return v6
}}
"#
        )
}

const RUNS: &[&[u64]] = &[&[0, 5], &[1, 5], &[7, 11]];

fn runs() -> Vec<Vec<Val>> {
    RUNS.iter().map(|r| u(r)).collect()
}

#[test]
fn one_vtable_from_two_arms_calls_its_method() {
    let t = combine(&joined("vt_a", "vt_a", "load.i64 notrap aligned readonly v4+24"), &runs());
    assert!(t.contains("call @double(v1)") && !t.contains("call_indirect") && !t.contains("load"), "{t}");
    let t = combine(&joined("vt_a", "vt_a", "load.i64 v4+32"), &runs());
    assert!(t.contains("call @triple(v1)") && !t.contains("call_indirect"), "{t}");
}

/// Two vtables that hold the same function in the slot that is read: the
/// call is direct. In the slot where they differ it stays indirect.
#[test]
fn two_vtables_fold_only_where_they_agree() {
    let t = combine(&joined("vt_a", "vt_a2", "load.i64 notrap aligned readonly v4+24"), &runs());
    assert!(t.contains("call @double(v1)") && !t.contains("call_indirect"), "{t}");
    let t = combine(&joined("vt_a", "vt_a2", "load.i64 notrap aligned readonly v4+32"), &runs());
    assert!(t.contains("call_indirect") && t.contains("load.i64"), "{t}");
    let t = combine(&joined("vt_a", "vt_b", "load.i64 notrap aligned readonly v4+24"), &runs());
    assert!(t.contains("call_indirect") && t.contains("load.i64"), "{t}");
}

/// The size and the null drop slot of two tables that agree on them: the
/// loads are constants (the drop of a `Box<dyn T>` then tests a constant).
#[test]
fn equal_plain_slots_of_joined_tables_are_constants() {
    let src = prelude()
        + r#"
func @f(i64, i64) -> i64 export {
  sig0 = (i64) -> i64
block0(v0: i64, v1: i64):
  brif v0, block1, block2
block1:
  v2 = symbol_addr @vt_a
  jump block3(v2)
block2:
  v3 = symbol_addr @vt_a2
  jump block3(v3)
block3(v4: i64):
  v5 = load.i64 notrap aligned readonly v4
  v6 = load.i64 notrap aligned readonly v4+8
  v7 = load.i32 notrap readonly v4+16
  v8 = uext.i64 v7
  v9 = iadd v5, v6
  v10 = iadd v9, v8
  v12 = load.i64 notrap aligned readonly v4+24
  v13 = call_indirect sig0, v12(v1)
  v11 = iadd v10, v13
  return v11
}
"#;
    let t = combine(&src, &runs());
    assert!(!t.contains("load") && !t.contains("call_indirect") && t.contains("call @double"), "{t}");
    // Without a call: the loads fold all the same.
    let plain = src.replace("  v12 = load.i64 notrap aligned readonly v4+24\n  v13 = call_indirect sig0, v12(v1)\n  v11 = iadd v10, v13\n", "  v11 = iadd v10, v1\n");
    assert_ne!(plain, src);
    let t = combine(&plain, &runs());
    assert!(!t.contains("load"), "{t}");
    // A table with a drop function in slot 0 and another size, against
    // one without: only the alignments agree.
    let t = combine(&src.replace("@vt_a2", "@vt_b"), &runs());
    assert_eq!(t.matches("load.i64").count(), 3, "{t}");
    assert!(!t.contains("load.i32") && t.contains("call_indirect"), "{t}");
}

/// A join that is one address on every edge is that address for every
/// use: a call's argument, a store, a compare. The parameter goes away.
#[test]
fn join_of_one_address_is_that_address() {
    let src = prelude()
        + r#"
decl @sink(i64) import
func @f(i64, i64) -> i64 export {
  ss0 = slot 8 align 8
block0(v0: i64, v1: i64):
  brif v0, block1, block2
block1:
  v2 = symbol_addr @vt_a+8
  jump block3(v2, v1)
block2:
  v3 = symbol_addr @vt_a
  v4 = iconst.i64 8
  v5 = iadd v3, v4
  v6 = nonnull.i64 v5
  jump block3(v6, v0)
block3(v7: i64, v8: i64):
  v9 = stack_addr ss0
  store v7, v9
  v10 = load.i64 v9
  v11 = load.i64 v10
  v12 = iadd v11, v8
  return v12
}
"#;
    let t = combine(&src, &runs());
    assert!(t.contains("block3(v8: i64):") && t.contains("symbol_addr @vt_a+8\n  v9 = stack_addr"), "{t}");
    // Two addresses in one table are two values.
    let t = combine(&src.replace("symbol_addr @vt_a+8", "symbol_addr @vt_a+16"), &runs());
    assert!(t.contains("block3(v7: i64, v8: i64):"), "{t}");
    // A writable table has an address like any other.
    let t = combine(&src.replace("@vt_a", "@vt_rw"), &runs());
    assert!(t.contains("block3(v8: i64):") && t.contains("load.i64"), "{t}");
}

/// A table that can be written, replaced at link time, or is defined
/// elsewhere is never read at compile time.
#[test]
fn tables_that_can_change_are_not_read() {
    for (t1, t2) in [("vt_rw", "vt_rw"), ("vt_a", "vt_rw"), ("vt_weak", "vt_weak"), ("vt_a", "vt_weak")] {
        let t = combine(&joined(t1, t2, "load.i64 notrap aligned readonly v4+24"), &runs());
        assert!(t.contains("call_indirect") && t.contains("load.i64"), "{t1} {t2}: {t}");
    }
    let src = joined("vt_a", "vt_a", "load.i64 notrap aligned readonly v4+24")
        .replace("data @vt_a local rodata align 8 = ", "data @vt_a import rodata align 8 = ");
    let m = parse(&src);
    let mut o = m.clone();
    let id = o.decls.func_by_name("f").unwrap();
    let cx = PassCtx { decls: &o.decls, level: OptLevel::O2, attrs: None };
    run_pass("instcombine", o.bodies[id.index()].as_mut().unwrap(), &cx);
    verify_module(&o).unwrap();
    let t = text(&o, "f");
    assert!(t.contains("call_indirect") && t.contains("load.i64"), "{t}");
    // A volatile load is left alone whatever it reads.
    let t = combine(&joined("vt_a", "vt_a", "load.i64 volatile v4+24"), &runs());
    assert!(t.contains("call_indirect") && t.contains("volatile"), "{t}");
}

/// Past the end of the table, across a slot boundary, or at half a
/// pointer: not a slot.
#[test]
fn offsets_that_are_not_a_slot_are_not_read() {
    for load in ["load.i64 v4+40", "load.i64 v4+36", "load.i64 v4-8", "load.i64 v4+28", "load.i64 v4+20"] {
        let src = joined("vt_a", "vt_a", load);
        let orig = parse(&src);
        let mut m = orig.clone();
        let id = m.decls.func_by_name("f").unwrap();
        let cx = PassCtx { decls: &m.decls, level: OptLevel::O2, attrs: None };
        run_pass("instcombine", m.bodies[id.index()].as_mut().unwrap(), &cx);
        verify_module(&m).unwrap();
        let t = text(&m, "f");
        assert!(t.contains("call_indirect"), "{load}: {t}");
    }
    // Half of a relocated pointer is not a constant either.
    let src = joined("vt_a", "vt_a", "load.i64 notrap aligned readonly v4+24").replace(
        "  v5 = load.i64 notrap aligned readonly v4+24\n",
        "  v7 = load.i32 notrap readonly v4+24\n  v8 = uext.i64 v7\n  v9 = iadd v8, v4\n  v5 = load.i64 notrap aligned readonly v4+24\n",
    );
    let t = combine(&src, &runs());
    assert!(t.contains("load.i32") && t.contains("call @double"), "{t}");
}

/// An index that is not a constant picks its slot at run time.
#[test]
fn dynamic_offset_keeps_the_indirect_call() {
    let src = prelude()
        + r#"
func @f(i64, i64) -> i64 export {
  sig0 = (i64) -> i64
block0(v0: i64, v1: i64):
  v9 = iconst.i64 1
  v10 = band v0, v9
  brif v0, block1, block2
block1:
  v2 = symbol_addr @vt_a
  jump block3(v2)
block2:
  v3 = symbol_addr @vt_a
  jump block3(v3)
block3(v4: i64):
  v11 = iconst.i64 3
  v12 = ishl v10, v11
  v13 = iadd v4, v12
  v5 = load.i64 notrap aligned readonly v13+24
  v6 = call_indirect sig0, v5(v1)
  return v6
}
"#;
    let t = combine(&src, &runs());
    assert!(t.contains("call_indirect") && t.contains("load.i64"), "{t}");
}

/// One arm gets its table from the caller.
#[test]
fn unknown_table_on_one_edge_keeps_the_indirect_call() {
    let src = joined("vt_a", "vt_a", "load.i64 notrap aligned readonly v4+24").replace("  jump block3(v3)\n", "  jump block3(v1)\n");
    let m = parse(&src);
    let mut o = m.clone();
    let id = o.decls.func_by_name("f").unwrap();
    let cx = PassCtx { decls: &o.decls, level: OptLevel::O2, attrs: None };
    run_pass("instcombine", o.bodies[id.index()].as_mut().unwrap(), &cx);
    verify_module(&o).unwrap();
    let t = text(&o, "f");
    assert!(t.contains("call_indirect") && t.contains("load.i64"), "{t}");
}

fn pointers(a: &str, b: &str, sig: &str, args: &str) -> String {
    prelude()
        + &format!(
            r#"
func @f(i64, i64) -> i64 export {{
  sig0 = {sig}
block0(v0: i64, v1: i64):
  v2 = symbol_addr @{a}
  v3 = symbol_addr @{b}
  v4 = select v0, v2, v3
  v5 = nonnull.i64 v4
  v6 = call_indirect sig0, v5({args})
  return v6
}}
"#
        )
}

#[test]
fn function_pointer_through_select_and_nonnull() {
    let t = combine(&pointers("double", "double", "(i64) -> i64", "v1"), &runs());
    assert!(t.contains("call @double(v1)") && !t.contains("call_indirect"), "{t}");
    // Two functions: not this pass's.
    let t = combine(&pointers("double", "triple", "(i64) -> i64", "v1"), &runs());
    assert!(t.contains("call_indirect"), "{t}");
}

/// The call's signature is not the function's (a transmuted pointer): the
/// call stays as it was written.
#[test]
fn signature_mismatch_keeps_the_indirect_call() {
    let src = pointers("add", "add", "(i64) -> i64", "v1");
    let m = parse(&src);
    let mut o = m.clone();
    let id = o.decls.func_by_name("f").unwrap();
    let cx = PassCtx { decls: &o.decls, level: OptLevel::O2, attrs: None };
    run_pass("instcombine", o.bodies[id.index()].as_mut().unwrap(), &cx);
    verify_module(&o).unwrap();
    let t = text(&o, "f");
    assert!(t.contains("call_indirect") && !t.contains("call @add"), "{t}");
    // An address inside a function is not the function.
    let src = pointers("double", "double", "(i64) -> i64", "v1").replace("symbol_addr @double\n", "symbol_addr @double+4\n");
    let m = parse(&src);
    let mut o = m.clone();
    let cx = PassCtx { decls: &o.decls, level: OptLevel::O2, attrs: None };
    run_pass("instcombine", o.bodies[id.index()].as_mut().unwrap(), &cx);
    let t = text(&o, "f");
    assert!(t.contains("call_indirect"), "{t}");
}

/// `@f(n, x)`: the table is carried around a loop; `next` is what the
/// latch passes for it.
fn carried(next: &str) -> String {
    prelude()
        + &format!(
            r#"
func @f(i64, i64) -> i64 export {{
  sig0 = (i64) -> i64
block0(v0: i64, v1: i64):
  v2 = symbol_addr @vt_a
  v3 = iconst.i64 0
  jump block1(v2, v3, v3)
block1(v4: i64, v5: i64, v6: i64):
  v7 = icmp ult v5, v0
  brif v7, block2, block3
block2:
  v8 = load.i64 notrap aligned readonly v4+24
  v9 = call_indirect sig0, v8(v1)
  v10 = iadd v6, v9
  v11 = iconst.i64 1
  v12 = iadd v5, v11
  v13 = iconst.i64 8
  v14 = iadd v4, v13
  v15 = symbol_addr @vt_a2
  jump block1({next}, v12, v10)
block3:
  return v6
}}
"#
        )
}

#[test]
fn table_carried_around_a_loop() {
    let runs: Vec<Vec<Val>> = [[0, 5], [1, 5], [2, 7]].iter().map(|r| u(r)).collect();
    // The same table every turn.
    let t = combine(&carried("v4"), &runs);
    assert!(t.contains("call @double(v1)") && !t.contains("call_indirect"), "{t}");
    // Another table with the same method there.
    let t = combine(&carried("v15"), &runs);
    assert!(t.contains("call @double(v1)") && !t.contains("call_indirect"), "{t}");
    // A cursor that moves through the table: `double`, then `triple`.
    let t = combine(&carried("v14"), &runs);
    assert!(t.contains("call_indirect") && t.contains("load.i64"), "{t}");
}

/// Two nested loops carry the table: the inner header gets it from the
/// outer one and from itself, the outer one from the inner one. With
/// `step`, the outer latch moves it.
fn nested(back: &str) -> String {
    prelude()
        + &format!(
            r#"
func @f(i64, i64) -> i64 export {{
  sig0 = (i64) -> i64
block0(v0: i64, v1: i64):
  v2 = symbol_addr @vt_a
  v3 = iconst.i64 0
  jump block1(v2, v3, v3)
block1(v4: i64, v5: i64, v6: i64):
  v7 = icmp ult v5, v0
  brif v7, block2(v4, v3, v6), block5
block2(v8: i64, v9: i64, v10: i64):
  v11 = icmp ult v9, v0
  brif v11, block3, block4
block3:
  v12 = load.i64 notrap aligned readonly v8+24
  v13 = call_indirect sig0, v12(v1)
  v14 = iadd v10, v13
  v15 = iconst.i64 1
  v16 = iadd v9, v15
  jump block2(v8, v16, v14)
block4:
  v17 = iconst.i64 1
  v18 = iadd v5, v17
  v19 = iconst.i64 8
  v20 = iadd v8, v19
  jump block1({back}, v18, v10)
block5:
  return v6
}}
"#
        )
}

#[test]
fn table_carried_around_nested_loops() {
    let runs: Vec<Vec<Val>> = [[0, 5], [1, 5], [2, 7]].iter().map(|r| u(r)).collect();
    let t = combine(&nested("v8"), &runs);
    assert!(t.contains("call @double(v1)") && !t.contains("call_indirect"), "{t}");
    // The outer latch moves on to the next slot.
    let t = combine(&nested("v20"), &runs);
    assert!(t.contains("call_indirect") && t.contains("load.i64"), "{t}");
}

const UNWIND: &str = r#"
unwind
decl @__forge_test_throw(i64) import cold
decl @_Unwind_Resume(i64) import cold
decl @sink(i64) import nounwind
func @thrower(i64) -> i64 local noinline {
block0(v0: i64):
  v1 = iconst.i64 1
  v2 = band v0, v1
  brif v2, block1, block2
block1: cold
  call @__forge_test_throw(v0)
  trap 1
block2:
  v3 = iconst.i64 10
  v4 = iadd v0, v3
  return v4
}
data @vt local rodata align 8 = "\00\00\00\00\00\00\00\00\08\00\00\00\00\00\00\00\08\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00" reloc 24 @thrower
func @f(i64, i64) -> i64 export {
  sig0 = (i64) -> i64
block0(v0: i64, v1: i64):
  v20 = iconst.i64 100
  v21 = iadd v1, v20
  brif v0, block1, block2
block1:
  v2 = symbol_addr @vt
  jump block3(v2)
block2:
  v3 = symbol_addr @vt
  jump block3(v3)
block3(v4: i64):
  v5 = load.i64 notrap aligned readonly v4+24
  v6 = call_indirect sig0, v5(v1)
  invoke block4, unwind block5
block4:
  v7 = iadd v6, v21
  return v7
block5: cold
  v8 = landingpad
  call @sink(v21)
  call @_Unwind_Resume(v8)
  trap 1
}
"#;

/// An invoking call made direct keeps its unwind edge: the cleanup runs
/// when the callee throws, and the function unwinds on.
#[test]
fn invoking_call_keeps_its_unwind_edge() {
    let runs: Vec<Vec<Val>> = [[0, 4], [1, 4], [0, 5], [1, 5]].iter().map(|r| u(r)).collect();
    let t = combine(UNWIND, &runs);
    assert!(t.contains("call @thrower(v1)\n  invoke block4, unwind block5") && !t.contains("call_indirect"), "{t}");
    let runs: Vec<(&str, Vec<Val>)> = runs.into_iter().map(|r| ("f", r)).collect();
    let m = opt(UNWIND, &runs);
    let t = whole(&m, "f");
    assert!(t.contains("call @thrower") && t.contains("invoke") && t.contains("landingpad"), "{t}");
}

// ---------------------------------------------------------------- helpers

/// `@helper(data, vtable, n)` calls the first method `n` times; `@f` and
/// `@g` are its callers.
fn helper(linkage: &str, f_table: &str, g_table: &str, extra: &str) -> String {
    prelude()
        + &format!(
            r#"
func @helper(i64, i64, i64) -> i64 {linkage} noinline {{
  sig0 = (i64) -> i64
block0(v0: i64, v1: i64, v2: i64):
  v3 = iconst.i64 0
  jump block1(v3, v3)
block1(v4: i64, v5: i64):
  v6 = icmp ult v4, v2
  brif v6, block2, block3
block2:
  v7 = load.i64 notrap aligned readonly v1+24
  v8 = call_indirect sig0, v7(v0)
  v9 = iadd v5, v8
  v10 = iconst.i64 1
  v11 = iadd v4, v10
  jump block1(v11, v9)
block3:
  return v5
}}
func @relay(i64, i64, i64) -> i64 local noinline {{
block0(v0: i64, v1: i64, v2: i64):
  v3 = nonnull.i64 v1
  v4 = call @helper(v0, v3, v2)
  return v4
}}
func @f(i64, i64) -> i64 export {{
block0(v0: i64, v1: i64):
  v2 = symbol_addr @{f_table}
  v3 = call @relay(v0, v2, v1)
  return v3
}}
func @g(i64, i64) -> i64 export {{
block0(v0: i64, v1: i64):
  v2 = symbol_addr @{g_table}
  v3 = call @helper(v0, v2, v1)
  return v3
}}
{extra}
"#
        )
}

fn helper_runs() -> Vec<(&'static str, Vec<Val>)> {
    vec![("f", u(&[3, 0])), ("f", u(&[3, 4])), ("g", u(&[5, 1])), ("g", u(&[5, 3]))]
}

/// Every caller of the helper, one through a relay, gives it the same
/// vtable: the method is called directly, and here inlined (it is small,
/// and the call is in a loop).
#[test]
fn helper_given_one_vtable_calls_the_method() {
    let src = helper("local", "vt_a", "vt_a", "").replace("func @double(i64) -> i64 local noinline", "func @double(i64) -> i64 local");
    let m = opt(&src, &helper_runs());
    let t = whole(&m, "helper");
    assert!(!t.contains("call_indirect") && !t.contains("load") && !t.contains("call"), "{t}");
    // A method that is not inlined is called.
    let m = opt(&helper("local", "vt_a", "vt_a", ""), &helper_runs());
    let t = whole(&m, "helper");
    assert!(t.contains("call @double(v0)") && !t.contains("call_indirect") && !t.contains("load"), "{t}");
}

/// What keeps the helper's parameter unknown: another vtable at one call,
/// a caller outside the module, the helper's address in a table or in a
/// register, a table that can be written.
#[test]
fn helper_with_an_unknown_vtable_keeps_the_indirect_call() {
    let taken = r#"
func @address() -> i64 export {
block0:
  v0 = symbol_addr @helper
  return v0
}
"#;
    let reloc = table("fns", "local rodata", &["@helper"]) + "func @fns_addr() -> i64 export {\nblock0:\n  v0 = symbol_addr @fns\n  return v0\n}\n";
    for (what, src) in [
        ("two vtables", helper("local", "vt_a", "vt_b", "")),
        ("exported", helper("export", "vt_a", "vt_a", "")),
        ("address in a register", helper("local", "vt_a", "vt_a", taken)),
        ("address in a table", helper("local", "vt_a", "vt_a", &reloc)),
        ("writable table", helper("local", "vt_rw", "vt_rw", "")),
        ("weak table", helper("local", "vt_weak", "vt_weak", "")),
    ] {
        let m = opt(&src, &helper_runs());
        let t = whole(&m, "helper");
        assert!(t.contains("call_indirect") && t.contains("load.i64"), "{what}: {t}");
    }
    // Two vtables that agree on the slot are still two addresses.
    let m = opt(&helper("local", "vt_a", "vt_a2", ""), &helper_runs());
    assert!(whole(&m, "helper").contains("call_indirect"));
}

/// `@apply(f, x, n)` calls its function pointer; `sig` is the call's.
fn apply(sig: &str, f_fn: &str, g_fn: &str) -> String {
    prelude()
        + &format!(
            r#"
func @apply(i64, i64, i64) -> i64 local noinline {{
  sig0 = {sig}
block0(v0: i64, v1: i64, v2: i64):
  v3 = iconst.i64 0
  v9 = icmp eq v0, v3
  brif v9, block3(v3), block1(v3, v1)
block1(v4: i64, v5: i64):
  v6 = icmp ult v4, v2
  brif v6, block2, block3(v5)
block2:
  v7 = call_indirect sig0, v0(v5)
  v8 = iconst.i64 1
  v10 = iadd v4, v8
  jump block1(v10, v7)
block3(v11: i64):
  return v11
}}
func @f(i64, i64) -> i64 export {{
block0(v0: i64, v1: i64):
  v2 = symbol_addr @{f_fn}
  v3 = call @apply(v2, v0, v1)
  return v3
}}
func @g(i64, i64) -> i64 export {{
block0(v0: i64, v1: i64):
  v2 = symbol_addr @{g_fn}
  v3 = call @apply(v2, v0, v1)
  return v3
}}
"#
        )
}

/// A function pointer every caller passes: called directly, and its null
/// test is decided.
#[test]
fn helper_given_one_function_calls_it() {
    let m = opt(&apply("(i64) -> i64", "triple", "triple"), &helper_runs());
    let t = whole(&m, "apply");
    assert!(t.contains("call @triple") && !t.contains("call_indirect") && !t.contains("icmp eq"), "{t}");
    // Two functions.
    let m = opt(&apply("(i64) -> i64", "triple", "double"), &helper_runs());
    let t = whole(&m, "apply");
    assert!(t.contains("call_indirect"), "{t}");
}

/// The helper calls with another signature than the function's: the call
/// is left as written (and not run: the interpreter would refuse it).
#[test]
fn helper_with_another_signature_keeps_the_indirect_call() {
    let src = apply("(i64) -> i64", "add", "add");
    let mut m = parse(&src);
    optimize_module(&mut m, OptLevel::O2);
    verify_module(&m).unwrap();
    let t = whole(&m, "apply");
    assert!(t.contains("call_indirect") && !t.contains("call @add"), "{t}");
}

/// A helper that unwinds through its direct call: the caller's cleanup
/// still runs.
#[test]
fn helper_call_made_direct_keeps_its_unwind_edge() {
    let src = UNWIND.replace("func @f(i64, i64) -> i64 export {", "func @h(i64, i64) -> i64 local noinline {")
        .replace("  v2 = symbol_addr @vt\n  jump block3(v2)", "  jump block3(v0)")
        .replace("  v3 = symbol_addr @vt\n  jump block3(v3)", "  jump block3(v0)")
        + r#"
func @f(i64, i64) -> i64 export {
block0(v0: i64, v1: i64):
  v2 = symbol_addr @vt
  v3 = call @h(v2, v1)
  invoke block1, unwind block2
block1:
  return v3
block2: cold
  v4 = landingpad
  v5 = iconst.i64 7
  call @sink(v5)
  call @_Unwind_Resume(v4)
  trap 1
}
"#;
    let runs: Vec<(&str, Vec<Val>)> = [[0u64, 4], [0, 5], [1, 8], [1, 9]].iter().map(|r| ("f", u(r))).collect();
    let m = opt(&src, &runs);
    let t = whole(&m, "h");
    assert!(t.contains("call @thrower") && t.contains("invoke") && !t.contains("call_indirect"), "{t}");
}

/// `@make(k)` returns a boxed object (its address and its vtable) of
/// `tables` on its two paths; `@f` calls a method of what it returns.
fn factory(linkage: &str, t1: &str, t2: &str) -> String {
    prelude()
        + &format!(
            r#"
data @one local data align 8 = "\07\00\00\00\00\00\00\00"
func @make(i64) -> i64, i64 {linkage} noinline {{
block0(v0: i64):
  v1 = symbol_addr @one
  brif v0, block1, block2
block1:
  v2 = symbol_addr @{t1}
  return v1, v2
block2:
  v3 = symbol_addr @{t2}
  v4 = nonnull.i64 v3
  return v1, v4
}}
func @wrap(i64) -> i64, i64 local noinline {{
block0(v0: i64):
  v1, v2 = call @make(v0)
  return v1, v2
}}
func @f(i64, i64) -> i64 export {{
  sig0 = (i64) -> i64
block0(v0: i64, v1: i64):
  v2, v3 = call @wrap(v0)
  v4 = load.i64 notrap aligned readonly v3+24
  v5 = load.i64 v2
  v6 = iadd v5, v1
  v7 = call_indirect sig0, v4(v6)
  return v7
}}
"#
        )
}

/// The vtable a function returns on every path, through a wrapper: its
/// caller calls the method. Not when the paths differ, or when another
/// definition could take the function's place.
#[test]
fn returned_vtable_calls_the_method() {
    let runs: Vec<(&str, Vec<Val>)> = [[0u64, 1], [1, 2], [5, 9]].iter().map(|r| ("f", u(r))).collect();
    let m = opt(&factory("local", "vt_a", "vt_a"), &runs);
    let t = whole(&m, "f");
    assert!(t.contains("call @double") && !t.contains("call_indirect") && !t.contains("readonly"), "{t}");
    let m = opt(&factory("hidden", "vt_a", "vt_a"), &runs);
    assert!(!whole(&m, "f").contains("call_indirect"));
    for (what, src) in [
        ("two vtables", factory("local", "vt_a", "vt_a2")),
        ("exported", factory("export", "vt_a", "vt_a")),
        ("weak", factory("weak", "vt_a", "vt_a")),
        ("writable table", factory("local", "vt_rw", "vt_rw")),
    ] {
        let m = opt(&src, &runs);
        let t = whole(&m, "f");
        assert!(t.contains("call_indirect"), "{what}: {t}");
    }
}

/// A join in the caller gives the helper one vtable: the parameter of the
/// join becomes the address, which the helper's parameter then is.
#[test]
fn helper_given_a_joined_vtable_calls_the_method() {
    let src = helper("local", "vt_a", "vt_a", "").replace(
        "block0(v0: i64, v1: i64):\n  v2 = symbol_addr @vt_a\n  v3 = call @helper(v0, v2, v1)\n  return v3\n",
        "block0(v0: i64, v1: i64):\n  brif v1, block1, block2\nblock1:\n  v4 = symbol_addr @vt_a\n  jump block3(v4)\nblock2:\n  v5 = symbol_addr @vt_a\n  jump block3(v5)\nblock3(v2: i64):\n  v3 = call @helper(v0, v2, v1)\n  return v3\n",
    );
    assert_ne!(src, helper("local", "vt_a", "vt_a", ""));
    let m = opt(&src, &helper_runs());
    let t = whole(&m, "helper");
    assert!(t.contains("call @double(v0)") && !t.contains("call_indirect"), "{t}");
}

/// O1 follows the same addresses through helpers and results (one walk of
/// the module): a helper every caller gives one vtable or one function
/// calls it directly, and so does the caller of a function that returns
/// one vtable. What varies stays indirect.
#[test]
fn o1_calls_known_targets_of_helpers_and_results_directly() {
    let o1 = |src: &str, runs: &[(&str, Vec<Val>)]| {
        let orig = parse(src);
        let mut m = orig.clone();
        optimize_module(&mut m, OptLevel::O1);
        check(&orig, &m, runs);
        m
    };
    let m = o1(&helper("local", "vt_a", "vt_a", ""), &helper_runs());
    let t = whole(&m, "helper");
    assert!(t.contains("call @double(v0)") && !t.contains("call_indirect") && !t.contains("load"), "{t}");
    let m = o1(&apply("(i64) -> i64", "triple", "triple"), &helper_runs());
    let t = whole(&m, "apply");
    assert!(t.contains("call @triple") && !t.contains("call_indirect"), "{t}");
    let runs: Vec<(&str, Vec<Val>)> = [[0u64, 1], [1, 2], [5, 9]].iter().map(|r| ("f", u(r))).collect();
    let m = o1(&factory("local", "vt_a", "vt_a"), &runs);
    let t = whole(&m, "f");
    assert!(t.contains("call @double") && !t.contains("call_indirect"), "{t}");
    for (what, src) in [("two vtables", helper("local", "vt_a", "vt_b", "")), ("writable table", helper("local", "vt_rw", "vt_rw", ""))] {
        let m = o1(&src, &helper_runs());
        assert!(whole(&m, "helper").contains("call_indirect"), "{what}");
    }
    let m = o1(&apply("(i64) -> i64", "triple", "double"), &helper_runs());
    assert!(whole(&m, "apply").contains("call_indirect"));
}

/// Wave 17.1: a loop `call_indirect` whose closed target set is exactly two
/// small local methods (`join_two`) is guarded-devirtualized, inlined, and
/// path-specialized with zero remaining `call_indirect`.
#[test]
fn two_way_closed_loop_devirtualizes_and_inlines_both_methods() {
    let src = format!(
        r#"
func @sq_area(i64) -> i64 local {{
block0(p: i64):
  x = load.i64 notrap aligned p
  r = imul x, x
  return r
}}
func @rect_area(i64) -> i64 local {{
block0(p: i64):
  x = load.i64 notrap aligned p
  y = load.i64 notrap aligned p+8
  r = imul x, y
  return r
}}
{vt_sq}
{vt_rect}
data @sq_val local rodata align 8 = "0700000000000000"
data @rect_val local rodata align 8 = "05000000000000000900000000000000"
func @join_two(i64, i64, i64) -> i64 local noinline {{
  ro_args 0 8 1 16
  deref_args 0 8 1 16
  noalias_args 0 1
  sig0 = (i64) -> i64
block0(a: i64, b: i64, n: i64):
  z = iconst.i64 0
  jump block1(z, z)
block1(i: i64, acc: i64):
  go = icmp ugt n, i
  brif go, block5, block6
block2:
  v7 = symbol_addr @vt_sq
  jump block4(a, v7)
block3:
  v8 = symbol_addr @vt_rect
  jump block4(b, v8)
block4(obj: i64, vt: i64):
  m = load.i64 notrap aligned readonly vt+24
  val = call_indirect sig0, m(obj)
  t = iadd i, val
  acc2 = bxor acc, t
  jump block1(i2, acc2)
block5:
  one = iconst.i64 1
  i2 = iadd i, one
  mask = iconst.i64 3
  rem = band i, mask
  brif rem, block3, block2
block6:
  return acc
}}
func @drive(i64) -> i64 export {{
block0(n: i64):
  a = symbol_addr @sq_val
  b = symbol_addr @rect_val
  r = call @join_two(a, b, n)
  return r
}}
"#,
        vt_sq = table("vt_sq", "local rodata", &["0", "8", "8", "@sq_area"]),
        vt_rect = table("vt_rect", "local rodata", &["0", "16", "8", "@rect_area"]),
    );
    let runs: Vec<(&str, Vec<Val>)> = [0u64, 1, 2, 4, 5, 10].iter().map(|&n| ("drive", u(&[n]))).collect();
    let m = opt(&src, &runs);
    let t = whole(&m, "join_two");
    assert!(!t.contains("call_indirect"), "2-way loop call_indirect must devirtualize:\n{t}");
    assert!(!t.contains("call @"), "both tiny methods must inline into join_two:\n{t}");
}
