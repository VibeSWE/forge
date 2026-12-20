//! Pool ownership (Wave 28 pools): the four shapes in which a pass, handed
//! two instructions that share an operand list or a switch table, rewrote
//! both. Each test makes the sharing by hand (no pass leaves it: debug
//! builds panic in [`crate::own_pool_entries`] after a pass that does),
//! runs the pass and checks the result in the interpreter, then checks
//! that the verifier rejects the shared body. The pipeline entry
//! ([`crate::own_pipeline_input`]) gives every list and table an owner
//! before the first pass; the module-level `merge_funcs` test does that
//! step itself. Without it (the controls run on the unfixed code) each
//! pass returns a wrong value or breaks dominance.
//! (`wave28_pools_no_sharing.lean`: `edit_shared_changes_sibling`,
//! `unshare_then_edit_is_local`.)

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
    let mut opt = m.clone();
    run_passes(&["cse"], body(&mut opt, "f"), &cx);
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
    let mut opt = m.clone();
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
    let mut opt = m.clone();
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
    let trace = |m: &Module, x: i64| {
        let mut it = Interpreter::new(m);
        it.register_host("effect", |_, a| Ok(vec![Val::i64(a[0].bits as i64 ^ 5)]));
        it.call("driver", &[Val::i64(x)]).unwrap()[0].as_i64()
    };
    let mut opt = m.clone();
    // What the module phases before `merge_funcs` hand it.
    for f in opt.bodies.iter_mut().flatten() {
        own_pipeline_input(f, "test input");
    }
    assert!(merge_funcs::merge_parameterized(&mut opt), "{opt}");
    verify_module(&opt).unwrap_or_else(|e| panic!("{e}\n{opt}"));
    for (x, want) in [(0, 14), (200, 16)] {
        assert_eq!(trace(&shared, x), want);
        assert_eq!(trace(&opt, x), want, "x={x}\n{opt}");
    }
    assert_rejected_as_shared(&shared, "fmt0", "shares value-list pool slot");
}

/// `run_passes`, reporting whether any pass changed the function.
fn run_passes_changed(names: &[&str], f: &mut Function, cx: &PassCtx) -> bool {
    let before = forge_ir::print::function_to_string(f, Some(cx.decls));
    run_passes(names, f, cx);
    forge_ir::print::function_to_string(f, Some(cx.decls)) != before
}

/// Unswitching gives the preheader's edges a list each, and a switch
/// table copy a list per edge.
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
    let cx = PassCtx { decls: &orig.decls, level: OptLevel::O2, attrs: None };
    let f = body(&mut m, "kernel");
    assert!(run_pass("loop_unswitch", f, &cx), "{f}");
    assert_eq!(f.first_shared_pool_entry(), None, "{f}");
    verify_module(&m).unwrap_or_else(|e| panic!("{e}\n{m}"));
    for (n, sel) in [(0i64, 0i8), (5, 0), (5, 1), (9, 2)] {
        let args = [Val::i64(n), Val::i8(sel)];
        assert_eq!(call_i64(&m, "kernel", &args), call_i64(&orig, "kernel", &args), "{args:?}");
    }
}
