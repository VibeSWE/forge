//! Pool ownership (Wave 28 pools).
//!
//! * Creators: each pass that used to make two laid-out instructions share
//!   an operand list or a switch table is run directly (not through
//!   `run_pass`, which would repair or panic for it) on input without
//!   sharing; its output must pass the verifier's ownership check and no
//!   nested pass may have needed a repair ([`crate::POOL_REPAIRS`], counted
//!   in release builds too). Reverting a creator's fix fails its test.
//! * Repair net: the four traced shapes in which a pass handed shared
//!   entries rewrote both. Each test makes the sharing by hand, checks the
//!   verifier rejects it, gives the body owners the way every entry from
//!   outside does ([`crate::own_external_input`]; the `merge_funcs` shape
//!   goes through [`crate::optimize_module`]), runs the pass and checks the
//!   result in the interpreter. Without the repair (the controls on the
//!   unfixed code) each pass returns a wrong value or breaks dominance.
//!   (`wave28_pools_no_sharing.lean`: `edit_shared_changes_sibling`,
//!   `unshare_then_edit_is_local`.)

use forge_interp::{Interpreter, Val};
use forge_ir::Inst;
use forge_ir::parse::parse_module;
use forge_ir::verify::{verify_function, verify_module};

use crate::*;

fn body<'m>(m: &'m mut Module, name: &str) -> &'m mut Function {
    let id = m.decls.func_by_name(name).unwrap();
    m.bodies[id.index()].as_mut().unwrap()
}

/// The laid-out instructions of `name` matching `pred`, in layout order.
fn insts_where(m: &Module, name: &str, pred: impl Fn(&InstData) -> bool) -> Vec<Inst> {
    let f = m.body(m.decls.func_by_name(name).unwrap()).unwrap();
    f.layout_insts().map(|(_, i)| i).filter(|&i| pred(f.inst(i))).collect()
}

fn returns(m: &Module, name: &str) -> Vec<Inst> {
    insts_where(m, name, |d| matches!(d, InstData::Return { .. }))
}

fn call_i64(m: &Module, name: &str, args: &[Val]) -> i64 {
    let mut it = Interpreter::new(m);
    it.step_limit = 100_000;
    it.call(name, args).unwrap_or_else(|e| panic!("{name}{args:?}: {e:?}\n{m}"))[0].as_i64()
}

fn assert_rejected_as_shared(m: &Module, name: &str, what: &str) {
    let f = m.body(m.decls.func_by_name(name).unwrap()).unwrap();
    let e = verify_function(f, Some(&m.decls)).expect_err("a shared pool entry breaks pool ownership");
    assert!(e.msg.contains(what), "{e}");
}

/// Runs pass `name`'s body directly on `name`'s function of `m` (no
/// `run_pass` checks around it) and asserts it changed the function, left
/// every list and table with one owner, and needed no repair in a nested
/// pass (release builds repair instead of panicking).
fn run_creator(m: &mut Module, func: &str, pass: &str, level: OptLevel) {
    let decls = m.decls.clone();
    let cx = PassCtx { decls: &decls, level, attrs: None };
    let f = body(m, func);
    assert_eq!(f.first_shared_pool_entry(), None, "the input owns its lists");
    let before = POOL_REPAIRS.with(|c| c.get());
    assert!((pass_by_name(pass).unwrap().run)(f, &cx), "`{pass}` changed nothing\n{f}");
    assert_eq!(POOL_REPAIRS.with(|c| c.get()), before, "a pass inside `{pass}` was handed shared entries\n{f}");
    if let Err(e) = forge_ir::verify::check_pool_ownership(f) {
        panic!("`{pass}` left {e}\n{f}");
    }
    verify_module(m).unwrap_or_else(|e| panic!("{e}\n{m}"));
}

/// The repair every entry from outside gives a body.
fn owned(m: &Module, func: &str) -> Module {
    let mut m = m.clone();
    own_external_input(body(&mut m, func), "test input");
    assert_eq!(m.body(m.decls.func_by_name(func).unwrap()).unwrap().first_shared_pool_entry(), None);
    m
}

/// Shape 1 (`cse`, branch-local `select` facts): both returns read one
/// list `[v]` with `v = select c, x, y`. The arm where `c` is false
/// rewrote the list to `[y]`, so the arm where `c` is true returned `y`.
#[test]
fn cse_select_facts_stay_on_their_own_return() {
    let src = r#"
func @f(i8, i64, i64) -> i64 export {
block0(c: i8, x: i64, y: i64):
  v = select c, x, y
  brif c, block1, block2
block1:
  return v
block2:
  return v
}
"#;
    let mut m = parse_module(src).unwrap();
    let r = returns(&m, "f");
    let f = body(&mut m, "f");
    f.insts[r[1].index()] = f.insts[r[0].index()];
    let shared = m.clone();
    let cx = PassCtx { decls: &m.decls, level: OptLevel::O2, attrs: None };
    let mut opt = owned(&m, "f");
    assert!(run_passes_changed(&["cse"], body(&mut opt, "f"), &cx), "cse uses the select facts\n{opt}");
    verify_module(&opt).unwrap_or_else(|e| panic!("{e}\n{opt}"));
    for (c, want) in [(1, 7), (0, 9)] {
        assert_eq!(call_i64(&opt, "f", &[Val::i8(c), Val::i64(7), Val::i64(9)]), want, "c={c}\n{opt}");
    }
    assert_rejected_as_shared(&shared, "f", "shares value-list pool slot");
}

/// Shape 2 (`bump`, a counter's exit edge): the loop header's switch and
/// a switch the increment dominates share one table. Splitting the second
/// switch's exit edge (to pass `n - 1` there) redirected the header's
/// edge too, to a block that reads `n` where `n` does not dominate.
#[test]
fn bump_splits_only_its_own_switch_edge() {
    let src = r#"
func @f(i64, i64, i8) -> i64 export {
block0(start: i64, b: i64, c: i8):
  jump block1(start)
block1(p: i64):
  switch p, block4(p) [0: block2]
block2:
  one = iconst.i64 1
  n = iadd p, one
  brif c, block1(n), block3
block3:
  switch b, block4(p) [0: block2]
block4(r: i64):
  return r
}
"#;
    let mut m = parse_module(src).unwrap();
    let sw = insts_where(&m, "f", |d| matches!(d, InstData::Switch { .. }));
    let f = body(&mut m, "f");
    let InstData::Switch { table, .. } = f.insts[sw[0].index()] else { unreachable!() };
    let InstData::Switch { arg, .. } = f.insts[sw[1].index()] else { unreachable!() };
    f.insts[sw[1].index()] = InstData::Switch { arg, table };
    let shared = m.clone();
    let cx = PassCtx { decls: &m.decls, level: OptLevel::O3, attrs: None };
    let mut opt = owned(&m, "f");
    assert!(run_passes_changed(&["bump"], body(&mut opt, "f"), &cx), "{opt}");
    verify_module(&opt).unwrap_or_else(|e| panic!("{e}\n{opt}"));
    for (start, b, c) in [(0i64, 5i64, 1i8), (0, 5, 0), (5, 0, 1), (0, 3, 0)] {
        let args = [Val::i64(start), Val::i64(b), Val::i8(c)];
        assert_eq!(call_i64(&opt, "f", &args), call_i64(&shared, "f", &args), "{args:?}\n{opt}");
    }
    assert_rejected_as_shared(&shared, "f", "shares switch table");
}

/// Shape 3 (`search_vec` through `loop_vectorize`, external uses of the
/// index): the not-found exit passes `[i]` and the found block returns
/// the same list `[i]`. Rewriting the found block's use of `i` to the
/// vector loop's hit index rewrote the exit edge in the scalar loop too.
#[test]
fn search_vec_rewrites_only_the_found_blocks_list() {
    let src = r#"
func @f(i64, i64, i8) -> i64 export {
  ro_slices 0 1 1
block0(v0: i64, v1: i64, v2: i8):
  v3 = iconst.i64 0
  jump block1(v3)
block1(v4: i64):
  v5 = icmp ult v4, v1
  brif v5, block2, block3(v4)
block2:
  v6 = iadd v0, v4
  v7 = load.i8 v6
  v8 = icmp eq v7, v2
  v9 = iconst.i64 1
  v10 = iadd v4, v9
  brif v8, block4, block1(v10)
block3(v11: i64):
  return v11
block4:
  return v4
}
"#;
    let mut m = parse_module(src).unwrap();
    m.decls.x86_64 = true;
    let br = insts_where(&m, "f", |d| matches!(d, InstData::Brif { .. }));
    let r = returns(&m, "f");
    let f = body(&mut m, "f");
    let InstData::Brif { else_dest, .. } = f.insts[br[0].index()] else { unreachable!() };
    f.insts[r[1].index()] = InstData::Return { args: else_dest.args };
    let shared = m.clone();
    let cx = PassCtx { decls: &m.decls, level: OptLevel::O3, attrs: None };
    let mut opt = owned(&m, "f");
    assert!(run_passes_changed(&["loop_vectorize"], body(&mut opt, "f"), &cx), "{opt}");
    verify_module(&opt).unwrap_or_else(|e| panic!("{e}\n{opt}"));
    let eval = |m: &Module, buf: &[u8]| {
        let mut it = Interpreter::new(m);
        let p = it.mem.malloc(buf.len().max(1) as u64).unwrap();
        if !buf.is_empty() {
            it.mem.slice_mut(p, buf.len() as u64).unwrap().copy_from_slice(buf);
        }
        it.call("f", &[Val::u64(p), Val::u64(buf.len() as u64), Val::i8(b'Z' as i8)]).unwrap()[0].as_u64()
    };
    for len in [0usize, 1, 15, 16, 17, 33, 64] {
        for hit in [None, Some(0), Some(len / 2), Some(len.saturating_sub(1))] {
            let mut buf = vec![b'a'; len];
            if let Some(h) = hit.filter(|&h| h < len) {
                buf[h] = b'Z';
            }
            assert_eq!(eval(&opt, &buf), eval(&shared, &buf), "len={len} hit={hit:?}");
        }
    }
    assert_rejected_as_shared(&shared, "f", "shares value-list pool slot");
}

/// Shape 4 (`merge_funcs`, parameterized constants): the representative
/// returns one list `[7]` on both arms; the other member returns `[7]` and
/// `[9]`. Turning the second return's constant into a parameter in place
/// made the first return read the parameter too: both arms returned 9.
/// The per-function pipelines fold the representative's two returns into
/// one before `merge_funcs` runs, so [`optimize_module`] (which owns its
/// input first) checks the values only; the merge itself runs on what that
/// first step ([`own_module_input`]) makes of the shared module.
#[test]
fn merge_funcs_parameterizes_only_the_differing_return() {
    let member = |k: usize, other: i64| {
        format!(
            r#"
func @fmt{k}(i64) -> i64 local {{
block0(x: i64):
  kk = iconst.i64 {kk}
  a = iadd x, kk
  b = imul a, kk
  d = bxor b, x
  e = iadd d, kk
  g = imul e, x
  h = call @effect(g)
  s = iconst.i64 7
  t = iconst.i64 {other}
  lim = iconst.i64 100
  z = icmp ult x, lim
  brif z, block1, block2
block1:
  return s
block2:
  return t
}}
"#,
            kk = 3 + 7 * k
        )
    };
    let src = format!(
        "decl @effect(i64) -> i64 import\n{}{}func @driver(i64) -> i64 export cold {{\nblock0(x: i64):\n  r0 = call @fmt0(x)\n  r1 = call @fmt1(x)\n  s = iadd r0, r1\n  return s\n}}\n",
        member(0, 7),
        member(1, 9)
    );
    let mut m = parse_module(&src).unwrap();
    m.decls.whole_program = true;
    let r = returns(&m, "fmt0");
    let f = body(&mut m, "fmt0");
    f.insts[r[1].index()] = f.insts[r[0].index()];
    let shared = m.clone();
    assert_rejected_as_shared(&shared, "fmt0", "shares value-list pool slot");
    let trace = |m: &Module, x: i64| {
        let mut it = Interpreter::new(m);
        it.register_host("effect", |_, a| Ok(vec![Val::i64(a[0].bits as i64 ^ 5)]));
        it.call("driver", &[Val::i64(x)]).unwrap()[0].as_i64()
    };
    // The whole optimizer, from the shared module.
    for level in [OptLevel::O2, OptLevel::O3] {
        let mut opt = shared.clone();
        optimize_module(&mut opt, level);
        verify_module(&opt).unwrap_or_else(|e| panic!("{e}\n{opt}"));
        for (x, want) in [(0, 14), (200, 16)] {
            assert_eq!(trace(&opt, x), want, "{level:?} x={x}\n{opt}");
        }
    }
    // The merge on the shape, as the module input step hands it over.
    let mut opt = shared.clone();
    own_module_input(&mut opt);
    assert!(merge_funcs::merge_parameterized(&mut opt), "{opt}");
    verify_module(&opt).unwrap_or_else(|e| panic!("{e}\n{opt}"));
    for (x, want) in [(0, 14), (200, 16)] {
        assert_eq!(trace(&shared, x), want);
        assert_eq!(trace(&opt, x), want, "x={x}\n{opt}");
    }
}

/// `run_passes`, reporting whether any pass changed the function.
fn run_passes_changed(names: &[&str], f: &mut Function, cx: &PassCtx) -> bool {
    let before = forge_ir::print::function_to_string(f, Some(cx.decls));
    run_passes(names, f, cx);
    forge_ir::print::function_to_string(f, Some(cx.decls)) != before
}

/// Creator: unswitching gives the preheader's edges a list each, and a
/// switch table copy a list per edge.
#[test]
fn unswitching_leaves_no_shared_lists() {
    let src = r#"
func @kernel(i64, i8) -> i64 export {
block0(n: i64, sel: i8):
  zero = iconst.i64 0
  jump block1(zero, zero)
block1(i: i64, acc: i64):
  go = icmp ult i, n
  brif go, block2, block5
block2:
  switch sel, block3 [1: block4]
block3:
  two = iconst.i64 2
  a3 = iadd acc, two
  jump block6(a3)
block4:
  three = iconst.i64 3
  a4 = iadd acc, three
  jump block6(a4)
block6(a: i64):
  one = iconst.i64 1
  next = iadd i, one
  jump block1(next, a)
block5:
  return acc
}
"#;
    let orig = parse_module(src).unwrap();
    let mut m = orig.clone();
    run_creator(&mut m, "kernel", "loop_unswitch", OptLevel::O2);
    for (n, sel) in [(0i64, 0i8), (5, 0), (5, 1), (9, 2)] {
        let args = [Val::i64(n), Val::i8(sel)];
        assert_eq!(call_i64(&m, "kernel", &args), call_i64(&orig, "kernel", &args), "{args:?}");
    }
}

/// Creator: `search_vec` (through `loop_vectorize`) guards its vector loop
/// when the start is not known to be below the end (here a parameter), with
/// a pre-header `brif` naming one list on both edges; `Function::make_inst`
/// gives the second edge a copy.
#[test]
fn vectorized_search_preheader_gives_each_edge_its_own_list() {
    let src = r#"
func @f(i64, i64, i64, i8) -> i64 export {
  ro_slices 0 2 1
block0(v0: i64, s: i64, v1: i64, v2: i8):
  jump block1(s)
block1(v4: i64):
  v5 = icmp ult v4, v1
  brif v5, block2, block3(v4)
block2:
  v6 = iadd v0, v4
  v7 = load.i8 v6
  v8 = icmp eq v7, v2
  v9 = iconst.i64 1
  v10 = iadd v4, v9
  brif v8, block4, block1(v10)
block3(v11: i64):
  return v11
block4:
  return v4
}
"#;
    let orig = parse_module(src).unwrap();
    let mut m = orig.clone();
    m.decls.x86_64 = true;
    run_creator(&mut m, "f", "loop_vectorize", OptLevel::O3);
    let f = m.body(m.decls.func_by_name("f").unwrap()).unwrap();
    let guards = f.layout_insts().filter(|&(_, i)| matches!(f.inst(i), InstData::Brif { then_dest, else_dest, .. } if then_dest.block != else_dest.block && f.list(then_dest.args) == f.list(else_dest.args) && !f.list(then_dest.args).is_empty())).count();
    assert!(guards >= 1, "the guarded pre-header passes the same values both ways\n{f}");
    let eval = |m: &Module, buf: &[u8], s: u64| {
        let mut it = Interpreter::new(m);
        let p = it.mem.malloc(buf.len().max(1) as u64).unwrap();
        if !buf.is_empty() {
            it.mem.slice_mut(p, buf.len() as u64).unwrap().copy_from_slice(buf);
        }
        it.call("f", &[Val::u64(p), Val::u64(s), Val::u64(buf.len() as u64), Val::i8(b'Z' as i8)]).unwrap()[0].as_u64()
    };
    for len in [0usize, 1, 17, 64] {
        for s in [0u64, 1, 70] {
            let mut buf = vec![b'a'; len];
            if len > 3 {
                buf[len - 2] = b'Z';
            }
            assert_eq!(eval(&m, &buf, s), eval(&orig, &buf, s), "len={len} s={s}");
        }
    }
}

/// Creator: a switch on a compare (`umax <= 1`) whose two values both take
/// the default became `brif c, D(x), D(x)`, one list on both edges (and the
/// same for a `select` of two constants). Now a `jump`.
#[test]
fn instcombine_switch_with_one_destination_becomes_a_jump() {
    let src = r#"
func @cmp(i64, i64, i64) -> i64 export {
block0(a: i64, b: i64, x: i64):
  c = icmp ult a, b
  switch c, block1(x) [2: block2]
block1(r: i64):
  return r
block2:
  zero = iconst.i64 0
  return zero
}

func @sel(i8, i64) -> i64 export {
block0(c: i8, x: i64):
  k3 = iconst.i8 3
  k4 = iconst.i8 4
  s = select c, k3, k4
  switch s, block1(x) [5: block2]
block1(r: i64):
  return r
block2:
  zero = iconst.i64 0
  return zero
}
"#;
    let orig = parse_module(src).unwrap();
    let mut m = orig.clone();
    run_creator(&mut m, "cmp", "instcombine", OptLevel::O2);
    run_creator(&mut m, "sel", "instcombine", OptLevel::O2);
    for name in ["cmp", "sel"] {
        let f = m.body(m.decls.func_by_name(name).unwrap()).unwrap();
        let term = f.terminator(f.layout[0]).unwrap();
        assert!(matches!(f.inst(term), InstData::Jump { .. }), "{name}: {f}");
    }
    for (a, b) in [(1i64, 2i64), (2, 1)] {
        let args = [Val::i64(a), Val::i64(b), Val::i64(42)];
        assert_eq!(call_i64(&m, "cmp", &args), call_i64(&orig, "cmp", &args));
    }
    for c in [0i8, 1] {
        let args = [Val::i8(c), Val::i64(42)];
        assert_eq!(call_i64(&m, "sel", &args), call_i64(&orig, "sel", &args));
    }
}

/// Creator: absorbing a `brif` on the same `i8` into a dense switch's
/// default copied the `brif`'s edges into many cases (8..=15 here all took
/// `block1(b)`'s list). Now every case gets its own list.
#[test]
fn absorbed_u8_default_gives_each_case_its_own_list() {
    let src = r#"
func @f(i8, i64, i64, i64) -> i64 export {
block0(x: i8, a: i64, b: i64, c: i64):
  switch x, block9 [0: block1(a), 1: block1(a), 2: block1(a), 3: block1(a), 4: block1(a), 5: block1(a), 6: block1(a), 7: block1(a)]
block9:
  k = iconst.i8 16
  lt = icmp ult x, k
  brif lt, block1(b), block1(c)
block1(r: i64):
  return r
}
"#;
    let orig = parse_module(src).unwrap();
    let mut m = orig.clone();
    run_creator(&mut m, "f", "cfg_simplify", OptLevel::O3);
    let f = m.body(m.decls.func_by_name("f").unwrap()).unwrap();
    let term = f.terminator(f.layout[0]).unwrap();
    let InstData::Switch { table, .. } = *f.inst(term) else { panic!("{f}") };
    assert!(f.switches[table.index()].cases.len() >= 16, "the default's brif was absorbed\n{f}");
    for x in [0i8, 7, 8, 15, 16, 100, -1] {
        let args = [Val::i8(x), Val::i64(1), Val::i64(2), Val::i64(3)];
        assert_eq!(call_i64(&m, "f", &args), call_i64(&orig, "f", &args), "x={x}");
    }
}

/// Creator: `util::switch_mut` on a table two switches share gives the
/// switch it edits a copy of the table with lists of its own.
#[test]
fn switch_mut_copies_a_shared_table_with_its_lists() {
    let src = r#"
func @f(i8, i8, i64) -> i64 export {
block0(c: i8, s: i8, x: i64):
  brif c, block1, block2
block1:
  switch s, block3(x) [1: block4]
block2:
  switch s, block3(x) [1: block4]
block3(r: i64):
  return r
block4:
  return x
}
"#;
    let mut m = parse_module(src).unwrap();
    let sw = insts_where(&m, "f", |d| matches!(d, InstData::Switch { .. }));
    let f = body(&mut m, "f");
    let InstData::Switch { table, .. } = f.insts[sw[0].index()] else { unreachable!() };
    let InstData::Switch { arg, .. } = f.insts[sw[1].index()] else { unreachable!() };
    // The copy-on-write helper exists for tables that are shared for a
    // moment inside a pass.
    f.insts[sw[1].index()] = InstData::Switch { arg, table };
    crate::util::switch_mut(f, sw[1]).cases.clear();
    assert_eq!(f.first_shared_pool_entry(), None, "{f}");
    verify_module(&m).unwrap_or_else(|e| panic!("{e}\n{m}"));
}

/// `inline::optimize_module_staged` is a public entry as well: a body from
/// outside whose two returns share `[r]` gets owners there, before any
/// pipeline (whose input check panics on shared entries in debug builds)
/// sees it, and it keeps its results.
#[test]
fn staged_inline_entry_gives_outside_bodies_owners() {
    let mut m = parse_module(
        r#"
func @pick(i8, i64, i64) -> i64 export {
block0(c: i8, x: i64, y: i64):
  r = iadd x, y
  brif c, block1, block2
block1:
  return r
block2:
  return r
}
"#,
    )
    .unwrap();
    let rets = returns(&m, "pick");
    let f = body(&mut m, "pick");
    f.insts[rets[1].index()] = f.insts[rets[0].index()];
    assert_rejected_as_shared(&m, "pick", "shares value-list pool slot");
    for (level, policy) in [(OptLevel::O2, inline::InlinePolicy::Default), (OptLevel::O3, inline::InlinePolicy::MinSize)] {
        let mut out = m.clone();
        inline::optimize_module_staged(&mut out, level, None, false, policy);
        verify_module(&out).unwrap_or_else(|e| panic!("{e}\n{out}"));
        for c in [0, 1] {
            assert_eq!(call_i64(&out, "pick", &[Val::i8(c), Val::i64(5), Val::i64(7)]), 12);
        }
    }
}
